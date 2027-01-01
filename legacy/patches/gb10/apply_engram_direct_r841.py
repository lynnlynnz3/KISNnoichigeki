"""R841（GB10）：DeepSeek-V4.1 の Engram テーブル（engram_embd、約 64.5 GB）を
CPU グラフノード（ggml_get_rows）の逐次ページフォールトではなく、
set_input() 内で O_DIRECT + io_uring 並列リード + アプリ内キャッシュで読み込む
opt-in パス（LLAMA_ENGRAM_DIRECT=1）を src/models/deepseek41.cpp に追加する。

責務：
  - LLAMA_ENGRAM_DIRECT=1 が指定されたときのみ有効化（未指定なら従来経路と完全同一）。
  - engram_embd->data の mmap backing file / offset を /proc/self/maps から解決し、
    O_DIRECT + io_uring で全行を並列読み込みし、アプリ内キャッシュへ保持する。
  - LLAMA_ENGRAM_DIRECT_VERIFY=1 指定時は、元の mmap データと memcmp で
    全バイト一致を検証する（正しさの確認を速度測定に先行させる）。

扱わないこと：
  - GGUF ファイルやモデル重みの改変。
  - FFN ユニットストリーミング（unit_gpu_r841.cu の責務）。

使い方: python3 apply_engram_direct_r841.py SRC_DIR
"""
import sys
from pathlib import Path

MARK = ".r841-engram-patched"

INCLUDES_OLD = """#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
"""

INCLUDES_NEW = """#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <liburing.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
"""

ENGRAM_HELPER = r"""
// ============================================================================
// R841: Engram O_DIRECT + io_uring 並列読み込み＆アプリ内キャッシュ（opt-in）
// 責務：
//   - mmap された巨大な engram_embd（約 32 GB × 2 層）に対する ggml_get_rows の
//     直列ページフォールト・OS 先読み水増し・GPU<->CPU 同期（約 14-15 ms/token）を排除する。
//   - set_input() 時点で確定している n_cols * n_tokens 行を O_DIRECT + io_uring で
//     並列に読み込み、ggml_get_type_traits(type)->to_float で F32 展開して GPU へ送る。
// 所有権と同期：
//   - 各 Engram 層（eg = 0, 1）ごとに独立したキャッシュ・io_uring リングを mutex で保護する。
//   - 起動時に /proc/self/maps から backing file と offset を解決できない場合や
//     O_DIRECT / io_uring 初期化に失敗した場合は、従来の mmap メモリ読み出しへ安全にフォールバックする。
// ここでは扱わないこと：
//   - GGUF ファイルの書き換え、および FFN expert の読み込み。
// ============================================================================
namespace {

constexpr int      kEngramDirectMaxLayers       = 8;
constexpr int64_t  kEngramDirectAlignBytes      = 4096;
constexpr size_t   kEngramDirectBufBytes        = 16384;   // 1 行（84 B 等）が 4 KB 境界を跨いでも 8 KB 以内、余裕を見て 16 KB
constexpr unsigned kEngramDirectIoDepth         = 64;
constexpr int      kEngramDirectWays            = 2;       // 2-way set associative cache
constexpr int64_t  kEngramDirectDefaultCacheMB  = 256;     // 既定：全 Engram 層合計 256 MB（各層 128 MB）
constexpr int64_t  kEngramDirectMinSets         = 1024;
constexpr long long kEngramDirectDefaultReport  = 400;
constexpr int      kEngramDirectDefaultVerify   = 64;
constexpr double   kEngramDirectMsPerSecond     = 1000.0;
constexpr int64_t  kEngramDirectBytesPerMB      = 1024LL * 1024LL;

bool engram_direct_enabled() {
    static const bool enabled = []() {
        const char * v = std::getenv("LLAMA_ENGRAM_DIRECT");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return enabled;
}

int engram_direct_verify_budget() {
    static const int budget = []() {
        const char * v = std::getenv("LLAMA_ENGRAM_DIRECT_VERIFY");
        if (!v || std::atoi(v) == 0) {
            return 0;
        }
        const int n = std::atoi(v);
        return n > 1 ? n : kEngramDirectDefaultVerify;
    }();
    return budget;
}

struct engram_direct_table {
    std::mutex mu;
    bool initialized   = false;
    bool direct_io_ok  = false;
    int  fd            = -1;
    int64_t file_base  = 0;        // engram_embd->data 先頭のファイル内オフセット（バイト）
    int64_t row_bytes  = 0;        // 1 行の生バイト数（emb_table->nb[1]）
    int64_t key_len    = 0;        // 1 行の要素数（emb_table->ne[0]）
    int64_t n_rows     = 0;        // 行数（emb_table->ne[1]）
    ggml_type dtype    = GGML_TYPE_F32;
    const uint8_t * mmap_base = nullptr;

    // 2-way set associative キャッシュ（各 set に 2 エントリ、O(1) 検索・メモリ上限固定）
    int64_t n_sets     = 0;
    std::vector<int32_t> tag;      // [n_sets * kEngramDirectWays]、-1 は空き
    std::vector<uint8_t> victim;   // [n_sets]、次に追い出す way (0 or 1)
    std::vector<uint8_t> data;     // [n_sets * kEngramDirectWays * row_bytes]

#if defined(__linux__)
    bool uring_ok = false;
    struct io_uring ring {};
    std::vector<void *> rbuf;
#endif

    // 統計・検証カウンタ
    long long calls      = 0;
    long long rows_req   = 0;
    long long rows_miss  = 0;
    double    elapsed_s  = 0.0;
    int       verified   = 0;
};

engram_direct_table & get_engram_direct_table(int eg) {
    // プロセス終了時の破棄順問題を避けるためリーク意図でヒープ確保（unit_gpu_r822.cu と同方針）
    static engram_direct_table * tables = new engram_direct_table[kEngramDirectMaxLayers];
    GGML_ASSERT(eg >= 0 && eg < kEngramDirectMaxLayers);
    return tables[eg];
}

#if defined(__linux__)
// /proc/self/maps を走査し、指定仮想アドレスを含むファイルマップのパスとファイル内オフセットを解決する。
// 失敗時は false を返し、呼び出し側は mmap 経路へ安全にフォールバックする。
bool resolve_mmap_backing_file(const void * ptr, size_t byte_len, std::string & out_path, int64_t & out_file_off) {
    const uintptr_t target_begin = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t target_end   = target_begin + byte_len;
    FILE * f = std::fopen("/proc/self/maps", "r");
    if (!f) {
        return false;
    }
    char line[4096];
    bool found = false;
    while (std::fgets(line, sizeof(line), f)) {
        unsigned long long v_start = 0, v_end = 0, f_off = 0;
        char perms[16] = {};
        int path_pos = 0;
        if (std::sscanf(line, "%llx-%llx %15s %llx %*x:%*x %*u %n",
                        &v_start, &v_end, perms, &f_off, &path_pos) >= 4) {
            if (target_begin >= v_start && target_end <= v_end && path_pos > 0) {
                char * p = line + path_pos;
                while (*p == ' ' || *p == '\t') {
                    ++p;
                }
                size_t len = std::strlen(p);
                while (len > 0 && (p[len - 1] == '\n' || p[len - 1] == '\r')) {
                    p[--len] = '\0';
                }
                if (len > 0 && p[0] == '/') {
                    out_path.assign(p, len);
                    out_file_off = static_cast<int64_t>(f_off) + static_cast<int64_t>(target_begin - v_start);
                    found = true;
                    break;
                }
            }
        }
    }
    std::fclose(f);
    return found;
}
#endif

void init_engram_direct_table_locked(engram_direct_table & t, const ggml_tensor * emb_table, int eg) {
    t.initialized = true;
    t.dtype       = emb_table->type;
    t.key_len     = emb_table->ne[0];
    t.n_rows      = emb_table->ne[1];
    t.row_bytes   = static_cast<int64_t>(emb_table->nb[1]);
    t.mmap_base   = static_cast<const uint8_t *>(emb_table->data);

    // 1 行が kEngramDirectBufBytes - 2 * 4096 を超えないことを前提に O_DIRECT バッファを固定長化する
    const int64_t cache_total_mb = std::getenv("LLAMA_ENGRAM_CACHE_MB")
        ? std::max<int64_t>(16, std::atoll(std::getenv("LLAMA_ENGRAM_CACHE_MB")))
        : kEngramDirectDefaultCacheMB;
    // DeepSeek-V4.1 は 2 層なので半分ずつ割り当てる
    const int64_t per_layer_bytes = (cache_total_mb * kEngramDirectBytesPerMB) / 2;
    int64_t sets = per_layer_bytes / (std::max<int64_t>(1, t.row_bytes) * kEngramDirectWays);
    // 2 の冪に切り下げてビットマスクで高速索引する
    int64_t pow2_sets = kEngramDirectMinSets;
    while (pow2_sets * 2 <= sets) {
        pow2_sets *= 2;
    }
    t.n_sets = pow2_sets;
    t.tag.assign(static_cast<size_t>(t.n_sets * kEngramDirectWays), -1);
    t.victim.assign(static_cast<size_t>(t.n_sets), 0);
    t.data.resize(static_cast<size_t>(t.n_sets * kEngramDirectWays * t.row_bytes));

#if defined(__linux__)
    const size_t total_table_bytes = static_cast<size_t>(t.row_bytes) * static_cast<size_t>(t.n_rows);
    // 元の mmap 領域に対するカーネルの 128KB/2MB 先読みを止め、メモリ圧迫を防ぐ
    if (t.mmap_base != nullptr && total_table_bytes > 0) {
        const uintptr_t aligned_addr = reinterpret_cast<uintptr_t>(t.mmap_base) & ~static_cast<uintptr_t>(kEngramDirectAlignBytes - 1);
        const size_t aligned_len = total_table_bytes + (reinterpret_cast<uintptr_t>(t.mmap_base) - aligned_addr);
        (void) madvise(reinterpret_cast<void *>(aligned_addr), aligned_len, MADV_RANDOM);
    }

    std::string backing_path;
    int64_t backing_off = 0;
    const bool row_fits = (t.row_bytes > 0) && (static_cast<size_t>(t.row_bytes + 2 * kEngramDirectAlignBytes) <= kEngramDirectBufBytes);
    if (row_fits && t.mmap_base != nullptr && resolve_mmap_backing_file(t.mmap_base, total_table_bytes, backing_path, backing_off)) {
        const int fd = open(backing_path.c_str(), O_RDONLY | O_DIRECT);
        if (fd >= 0) {
            t.fd        = fd;
            t.file_base = backing_off;
            if (io_uring_queue_init(kEngramDirectIoDepth, &t.ring, 0) == 0) {
                t.rbuf.resize(kEngramDirectIoDepth, nullptr);
                bool alloc_ok = true;
                for (unsigned i = 0; i < kEngramDirectIoDepth; ++i) {
                    if (posix_memalign(&t.rbuf[i], kEngramDirectAlignBytes, kEngramDirectBufBytes) != 0) {
                        alloc_ok = false;
                        break;
                    }
                }
                if (alloc_ok) {
                    t.uring_ok     = true;
                    t.direct_io_ok = true;
                }
            }
            if (!t.direct_io_ok) {
                // io_uring 失敗時でも O_DIRECT pread に使えるため fd は維持して direct_io_ok とする
                t.direct_io_ok = true;
            }
        }
    }
    std::fprintf(stderr,
                 "R841 engram[%d]: type=%s key_len=%" PRId64 " n_rows=%" PRId64 " row_bytes=%" PRId64
                 " cache=%.1f MB (%" PRId64 " sets x %d) mode=%s\n",
                 eg, ggml_type_name(t.dtype), t.key_len, t.n_rows, t.row_bytes,
                 static_cast<double>(t.data.size()) / static_cast<double>(kEngramDirectBytesPerMB),
                 t.n_sets, kEngramDirectWays,
                 t.uring_ok ? "O_DIRECT+io_uring" : (t.direct_io_ok ? "O_DIRECT+pread" : "mmap-fallback"));
#endif
}

inline int64_t engram_set_index(int32_t row_id, int64_t n_sets_mask) {
    // 連続・偏りのある行番号でもキャッシュ競合を減らす簡易混合ハッシュ
    uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(row_id)) * 0x9e3779b97f4a7c15ULL;
    h ^= h >> 32;
    return static_cast<int64_t>(h) & n_sets_mask;
}

// 要求された row_ids の生バイトをキャッシュまたは SSD（O_DIRECT + io_uring）から収集し、
// F32 配列 out_f32（長さ row_ids.size() * key_len）へ変換して書き込む。
void fetch_engram_rows_f32(int eg,
                           const ggml_tensor * emb_table,
                           const std::vector<int32_t> & row_ids,
                           std::vector<float> & out_f32) {
    auto & t = get_engram_direct_table(eg);
    std::lock_guard<std::mutex> lock(t.mu);
    const auto t0 = std::chrono::steady_clock::now();

    if (!t.initialized) {
        init_engram_direct_table_locked(t, emb_table, eg);
    }

    const size_t n_req = row_ids.size();
    const int64_t row_bytes = t.row_bytes;
    const int64_t key_len   = t.key_len;
    const int64_t set_mask  = t.n_sets - 1;

    out_f32.resize(n_req * static_cast<size_t>(key_len));
    std::vector<const uint8_t *> row_ptrs(n_req, nullptr);

    struct miss_item {
        size_t  req_idx;
        int32_t row_id;
        int64_t cache_slot;
    };
    std::vector<miss_item> misses;
    misses.reserve(n_req);

    // 1. キャッシュ参照（O(1)）と miss 収集（同一リクエスト内の重複 row_id は 1 回だけ読む）
    for (size_t i = 0; i < n_req; ++i) {
        const int32_t rid = row_ids[i];
        GGML_ASSERT(rid >= 0 && rid < t.n_rows);
        const int64_t set = engram_set_index(rid, set_mask);
        const int64_t base_slot = set * kEngramDirectWays;
        int64_t hit_slot = -1;
        for (int w = 0; w < kEngramDirectWays; ++w) {
            if (t.tag[static_cast<size_t>(base_slot + w)] == rid) {
                hit_slot = base_slot + w;
                t.victim[static_cast<size_t>(set)] = static_cast<uint8_t>(1 - w);
                break;
            }
        }
        if (hit_slot >= 0) {
            row_ptrs[i] = t.data.data() + static_cast<size_t>(hit_slot * row_bytes);
        } else {
            // 新規スロットを割り当てて先にタグを登録することで、同一バッチ内の重複 row_id を 1 回の I/O にまとめる
            const uint8_t w = t.victim[static_cast<size_t>(set)];
            t.victim[static_cast<size_t>(set)] = static_cast<uint8_t>(1 - w);
            const int64_t slot = base_slot + w;
            t.tag[static_cast<size_t>(slot)] = rid;
            row_ptrs[i] = t.data.data() + static_cast<size_t>(slot * row_bytes);
            misses.push_back({ i, rid, slot });
        }
    }

    // 2. miss を一斉並列読み込み（O_DIRECT + io_uring）
    if (!misses.empty()) {
#if defined(__linux__)
        if (t.direct_io_ok && t.uring_ok) {
            size_t next = 0;
            size_t done = 0;
            const size_t total = misses.size();
            std::vector<int> free_buf;
            free_buf.reserve(kEngramDirectIoDepth);
            for (unsigned b = 0; b < kEngramDirectIoDepth; ++b) {
                free_buf.push_back(static_cast<int>(b));
            }
            struct inflight_entry {
                size_t  miss_idx;
                int64_t inner_off;
                int     expected_bytes;
            };
            std::vector<inflight_entry> inflight(kEngramDirectIoDepth);
            bool io_failed = false;

            while (done < total && !io_failed) {
                int queued = 0;
                while (next < total && !free_buf.empty()) {
                    const int bi = free_buf.back();
                    free_buf.pop_back();
                    const int64_t file_off = t.file_base + static_cast<int64_t>(misses[next].row_id) * row_bytes;
                    const int64_t abegin   = (file_off / kEngramDirectAlignBytes) * kEngramDirectAlignBytes;
                    const int64_t aend     = ((file_off + row_bytes + kEngramDirectAlignBytes - 1) / kEngramDirectAlignBytes) * kEngramDirectAlignBytes;
                    const int     read_len = static_cast<int>(aend - abegin);
                    GGML_ASSERT(static_cast<size_t>(read_len) <= kEngramDirectBufBytes);

                    struct io_uring_sqe * sqe = io_uring_get_sqe(&t.ring);
                    GGML_ASSERT(sqe != nullptr);
                    io_uring_prep_read(sqe, t.fd, t.rbuf[static_cast<size_t>(bi)], static_cast<unsigned>(read_len), abegin);
                    io_uring_sqe_set_data64(sqe, static_cast<uint64_t>(bi));
                    inflight[static_cast<size_t>(bi)] = { next, file_off - abegin, read_len };
                    ++next;
                    ++queued;
                }
                if (queued > 0) {
                    const int sr = io_uring_submit(&t.ring);
                    if (sr < 0) {
                        io_failed = true;
                        break;
                    }
                }
                struct io_uring_cqe * cqe = nullptr;
                if (io_uring_wait_cqe(&t.ring, &cqe) < 0) {
                    io_failed = true;
                    break;
                }
                unsigned head = 0;
                unsigned n_cqe = 0;
                io_uring_for_each_cqe(&t.ring, head, cqe) {
                    const int bi = static_cast<int>(io_uring_cqe_get_data64(cqe));
                    const auto & ent = inflight[static_cast<size_t>(bi)];
                    if (cqe->res != ent.expected_bytes) {
                        io_failed = true;
                    } else {
                        const auto & m = misses[ent.miss_idx];
                        std::memcpy(t.data.data() + static_cast<size_t>(m.cache_slot * row_bytes),
                                    static_cast<const uint8_t *>(t.rbuf[static_cast<size_t>(bi)]) + ent.inner_off,
                                    static_cast<size_t>(row_bytes));
                    }
                    free_buf.push_back(bi);
                    ++done;
                    ++n_cqe;
                }
                io_uring_cq_advance(&t.ring, n_cqe);
            }
            GGML_ASSERT(!io_failed && "R841: engram io_uring read failed");
        } else if (t.direct_io_ok) {
            void * tmp_buf = nullptr;
            GGML_ASSERT(posix_memalign(&tmp_buf, kEngramDirectAlignBytes, kEngramDirectBufBytes) == 0);
            for (const auto & m : misses) {
                const int64_t file_off = t.file_base + static_cast<int64_t>(m.row_id) * row_bytes;
                const int64_t abegin   = (file_off / kEngramDirectAlignBytes) * kEngramDirectAlignBytes;
                const int64_t aend     = ((file_off + row_bytes + kEngramDirectAlignBytes - 1) / kEngramDirectAlignBytes) * kEngramDirectAlignBytes;
                const ssize_t got      = pread(t.fd, tmp_buf, static_cast<size_t>(aend - abegin), abegin);
                GGML_ASSERT(got == static_cast<ssize_t>(aend - abegin));
                std::memcpy(t.data.data() + static_cast<size_t>(m.cache_slot * row_bytes),
                            static_cast<const uint8_t *>(tmp_buf) + (file_off - abegin),
                            static_cast<size_t>(row_bytes));
            }
            std::free(tmp_buf);
        } else
#endif
        {
            // Linux 以外または O_DIRECT 不可時の安全フォールバック（mmap から直接コピー）
            for (const auto & m : misses) {
                std::memcpy(t.data.data() + static_cast<size_t>(m.cache_slot * row_bytes),
                            t.mmap_base + static_cast<size_t>(m.row_id) * static_cast<size_t>(row_bytes),
                            static_cast<size_t>(row_bytes));
            }
        }
    }

    // 3. opt-in ビット同一検証（LLAMA_ENGRAM_DIRECT_VERIFY=1 指定時）
    const int verify_budget = engram_direct_verify_budget();
    if (verify_budget > 0 && t.verified < verify_budget && t.mmap_base != nullptr) {
        for (size_t i = 0; i < n_req; ++i) {
            const uint8_t * ref_ptr = t.mmap_base + static_cast<size_t>(row_ids[i]) * static_cast<size_t>(row_bytes);
            GGML_ASSERT(std::memcmp(row_ptrs[i], ref_ptr, static_cast<size_t>(row_bytes)) == 0 &&
                        "R841: engram O_DIRECT bytes differ from mmap reference");
        }
        ++t.verified;
        if (t.verified == verify_budget) {
            std::fprintf(stderr, "R841 engram[%d]: byte-exact verification PASSED (%d calls)\n", eg, t.verified);
        }
    }

    // 4. F32 展開（ggml_get_rows の CPU 実装と同一の to_float を使用するためビット同一）
    const ggml_type_traits * traits = ggml_get_type_traits(t.dtype);
    for (size_t i = 0; i < n_req; ++i) {
        float * dst = out_f32.data() + i * static_cast<size_t>(key_len);
        if (t.dtype == GGML_TYPE_F32) {
            std::memcpy(dst, row_ptrs[i], static_cast<size_t>(key_len) * sizeof(float));
        } else {
            GGML_ASSERT(traits != nullptr && traits->to_float != nullptr);
            traits->to_float(row_ptrs[i], dst, key_len);
        }
    }

    const double dt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ++t.calls;
    t.rows_req  += static_cast<long long>(n_req);
    t.rows_miss += static_cast<long long>(misses.size());
    t.elapsed_s += dt_s;

    static const long long report_every = std::getenv("LLAMA_ENGRAM_DIRECT_REPORT")
        ? std::max<long long>(1, std::atoll(std::getenv("LLAMA_ENGRAM_DIRECT_REPORT")))
        : kEngramDirectDefaultReport;
    if (t.calls % report_every == 0) {
        const double hit_rate = 1.0 - static_cast<double>(t.rows_miss) / std::max<double>(1.0, static_cast<double>(t.rows_req));
        std::fprintf(stderr,
                     "R841 engram[%d]: calls=%lld rows=%lld miss=%lld (hit=%.3f) avg=%.3f ms/call total=%.2f s\n",
                     eg, t.calls, t.rows_req, t.rows_miss, hit_rate,
                     (t.elapsed_s / static_cast<double>(t.calls)) * kEngramDirectMsPerSecond,
                     t.elapsed_s);
    }
}

} // namespace
"""

CLASS_OLD = """    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_kv_cache_dsv4_context *>(params.mctx)->get_raw();
        const int64_t n_cols = (pmodel.hparams.engram_max_ngram_size - 1) * pmodel.hparams.engram_n_head;
        return rows->ne[0] == n_cols * params.ubatch.n_tokens;
    }

    ggml_tensor * rows = nullptr;   // I32 [n_cols * n_tokens]

    const llama_model_deepseek41 & pmodel;"""

CLASS_NEW = """    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_kv_cache_dsv4_context *>(params.mctx)->get_raw();
        if (emb != nullptr) {
            return emb->ne[1] == params.ubatch.n_tokens;
        }
        const int64_t n_cols = (pmodel.hparams.engram_max_ngram_size - 1) * pmodel.hparams.engram_n_head;
        return rows->ne[0] == n_cols * params.ubatch.n_tokens;
    }

    ggml_tensor * rows = nullptr;             // I32 [n_cols * n_tokens]（従来経路）
    ggml_tensor * emb  = nullptr;             // F32 [key_len * n_cols, n_tokens]（R841 direct 経路）
    const ggml_tensor * emb_table = nullptr;  // 参照元の engram_embd テーブル（R841 direct 経路）
    std::vector<float> emb_f32;               // F32 変換用ワークバッファ（再利用）

    const llama_model_deepseek41 & pmodel;"""

SET_INPUT_END_OLD = """    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
}"""

SET_INPUT_END_NEW = """    if (emb != nullptr) {
        // R841: CPU グラフノード（ggml_get_rows）を使わず、O_DIRECT + io_uring で並列読み込みして GPU 入力へ直接送る
        GGML_ASSERT(emb_table != nullptr);
        fetch_engram_rows_f32(eg, emb_table, idx, emb_f32);
        ggml_backend_tensor_set(emb, emb_f32.data(), 0, emb_f32.size() * sizeof(float));
        return;
    }

    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
}"""

BUILD_INP_OLD = """    auto inp = std::make_unique<llm_graph_input_engram>(pmodel, mctx_cur->get_raw(), pmodel.engram_index(il));

    inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_cols * n_tokens);
    ggml_set_input(inp->rows);
    ggml_tensor * rows = inp->rows;
    res->add_input(std::move(inp));

    // gather then flatten, laying the buckets out slowest, as the reference does
    ggml_tensor * emb = ggml_get_rows(ctx0, model.layers[il].engram_embd, rows);
    emb = ggml_reshape_2d(ctx0, emb, key_len * n_cols, n_tokens);
    cb(emb, "engram_embd", il);

    return emb;"""

BUILD_INP_NEW = """    auto inp = std::make_unique<llm_graph_input_engram>(pmodel, mctx_cur->get_raw(), pmodel.engram_index(il));

    if (engram_direct_enabled() && model.layers[il].engram_embd != nullptr) {
        // R841: グラフ入力として F32 展開済みテンソルを直接受け取る（CPU バックエンド切替と同期ページフォールトを排除）
        inp->emb_table = model.layers[il].engram_embd;
        inp->emb = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, key_len * n_cols, n_tokens);
        ggml_set_input(inp->emb);
        ggml_tensor * emb = inp->emb;
        res->add_input(std::move(inp));
        cb(emb, "engram_embd", il);
        return emb;
    }

    inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_cols * n_tokens);
    ggml_set_input(inp->rows);
    ggml_tensor * rows = inp->rows;
    res->add_input(std::move(inp));

    // gather then flatten, laying the buckets out slowest, as the reference does
    ggml_tensor * emb = ggml_get_rows(ctx0, model.layers[il].engram_embd, rows);
    emb = ggml_reshape_2d(ctx0, emb, key_len * n_cols, n_tokens);
    cb(emb, "engram_embd", il);

    return emb;"""


def main():
    src = Path(sys.argv[1])
    mark = src / MARK
    if mark.exists():
        print("already patched (R841 engram)")
        return
    target = src / "src/models/deepseek41.cpp"
    text = target.read_text()

    replacements = [
        (INCLUDES_OLD, INCLUDES_NEW + "\n" + ENGRAM_HELPER),
        (CLASS_OLD, CLASS_NEW),
        (SET_INPUT_END_OLD, SET_INPUT_END_NEW),
        (BUILD_INP_OLD, BUILD_INP_NEW),
    ]
    for old, new in replacements:
        count = text.count(old)
        assert count == 1, f"expected 1 match, got {count} for:\n{old[:120]}"
        text = text.replace(old, new, 1)

    target.write_text(text)
    mark.write_text("r841-engram\n")
    print("patched", target)


if __name__ == "__main__":
    main()
