#!/usr/bin/env python3
"""KISNnoichigeki V6.1 — Idempotent Patcher for Apple Silicon Metal E2E (GGML_OP_UNIT_MOE + Remote Engram + Spine-Only).

責務 (Responsibility):
  - `src-r869-h64vq` ソースツリーへ以下の 5 つの最小・opt-in パッチを冪等に適用する:
    1. `ggml/src/ggml-metal/CMakeLists.txt`: `unit_metal_v6_h64vq_lru.mm` を `ggml-metal` へ組み込む。
    2. `ggml/src/ggml-metal/ggml-metal-device.h/.m`: `GGML_OP_UNIT_MOE` のサポートとエントリポイントを宣言する。
    3. `ggml/src/ggml-metal/ggml-metal-context.m`: `GGML_OP_UNIT_MOE` を含むグラフを自動検出し、
       区間ごとに `MTLCommandBuffer` を分割実行して `ggml_metal_unit_moe()` へゼロコピー接続する。
    4. `src/llama-graph.cpp`: `r801_out != nullptr` のときは未使用の `up_exps/gate_exps/down_exps` ノード構築をスキップし、
       Spine 専用 GGUF（`_exps` なし）でも安全にグラフ構築できるようにする。
    5. `src/models/deepseek41.cpp`: opt-in 環境変数 `LLAMA_SPINE_ONLY_LAZY=1` および
       `LLAMA_ENGRAM_REMOTE_HOST=ip:port` を追加し、64 GB Mac 上で `5.70 GiB` Spine GGUF +
       `100.46 GiB` H64-VQ + リモート Engram（256 MB 2-way キャッシュ付）による E2E 推論を可能にする。

ここでは扱わないこと (Out of Scope):
  - CMake ビルド実行・モデル変換・ベンチマーク実行。
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def patch_once(path: Path, marker: str, target: str, replacement: str) -> None:
    text = path.read_text(encoding="utf-8")
    if marker in text:
        print(f"[SKIP] {path.name}: already patched ({marker})")
        return
    count = text.count(target)
    if count != 1:
        raise RuntimeError(f"Expected 1 occurrence of target in {path}, found {count}")
    path.write_text(text.replace(target, replacement, 1), encoding="utf-8")
    print(f"[PATCHED] {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Apply V6.1 Metal E2E patches to src-r869-h64vq.")
    ap.add_argument("--src-dir", required=True, help="Path to src-r869-h64vq root")
    ap.add_argument("--metal-mm", required=True, help="Path to unit_metal_v6_h64vq_lru.mm")
    args = ap.parse_args()

    root = Path(args.src_dir)
    metal_dir = root / "ggml/src/ggml-metal"
    shutil.copy2(args.metal_mm, metal_dir / "unit_metal_v6_h64vq_lru.mm")
    print(f"[COPIED] {metal_dir / 'unit_metal_v6_h64vq_lru.mm'}")

    # 1) ggml/src/ggml-metal/CMakeLists.txt
    patch_once(
        metal_dir / "CMakeLists.txt",
        "unit_metal_v6_h64vq_lru.mm",
        """                         ggml-metal-ops.cpp
                         ggml-metal-tuning.cpp
                        )""",
        """                         ggml-metal-ops.cpp
                         ggml-metal-tuning.cpp
                         unit_metal_v6_h64vq_lru.mm
                        )""",
    )

    # 2) ggml/src/ggml-metal/ggml-metal-device.h
    patch_once(
        metal_dir / "ggml-metal-device.h",
        "ggml_metal_unit_moe(",
        """struct ggml_metal_buffer_id ggml_metal_buffer_get_id(ggml_metal_buffer_t buf, const struct ggml_tensor * t);

#ifdef __cplusplus""",
        """struct ggml_metal_buffer_id ggml_metal_buffer_get_id(ggml_metal_buffer_t buf, const struct ggml_tensor * t);

// KISN V6.1: Apple Silicon H64-VQ + CLOCK-LRU MoE op (returns retained id<MTLCommandBuffer> or NULL)
void * ggml_metal_unit_moe(ggml_metal_device_t dev, struct ggml_tensor * dst);

#ifdef __cplusplus""",
    )

    # 3) ggml/src/ggml-metal/ggml-metal-device.m
    patch_once(
        metal_dir / "ggml-metal-device.m",
        "case GGML_OP_UNIT_MOE:",
        """        case GGML_OP_SSM_SCAN:
            return has_simdgroup_reduction;""",
        """        case GGML_OP_UNIT_MOE:
            return has_simdgroup_reduction;
        case GGML_OP_SSM_SCAN:
            return has_simdgroup_reduction;""",
    )

    # 4) ggml/src/ggml-metal/ggml-metal-context.m
    patch_once(
        metal_dir / "ggml-metal-context.m",
        "KISN_V6_METAL_SEGMENTED_UNIT_MOE",
        """    // keep the memory wired
    ggml_metal_device_rsets_keep_alive(ctx->dev);

    // submit the ggml compute graph to the GPU by creating command buffers and encoding the ops in them""",
        """    // keep the memory wired
    ggml_metal_device_rsets_keep_alive(ctx->dev);

    // KISN_V6_METAL_SEGMENTED_UNIT_MOE:
    // グラフに GGML_OP_UNIT_MOE が含まれる場合、非 UNIT_MOE 区間ごとに MTLCommandBuffer を
    // 分割投入し、UNIT_MOE 直前で完了待機してルータ選択 ids を安全に読み出してから
    // ggml_metal_unit_moe() を同一 MTLCommandQueue 上へ連続投入する。
    bool has_unit_moe = false;
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (gf->nodes[i]->op == GGML_OP_UNIT_MOE) {
            has_unit_moe = true;
            break;
        }
    }
    if (has_unit_moe) {
        @autoreleasepool {
            // 先行する非同期処理・前回グラフの状態を安全に収束させてから開始する
            if (ctx->cmd_buf_last) {
                [ctx->cmd_buf_last waitUntilCompleted];
                ctx->cmd_buf_last = nil;
            }
            for (int cb_idx = 0; cb_idx <= ctx->n_cb; ++cb_idx) {
                if (ctx->cmd_bufs[cb_idx].obj) {
                    [ctx->cmd_bufs[cb_idx].obj release];
                    ctx->cmd_bufs[cb_idx].obj = nil;
                }
            }

            id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
            id<MTLCommandBuffer> pending_cb = nil;
            int pos = 0;
            while (pos < gf->n_nodes) {
                int u = pos;
                while (u < gf->n_nodes && gf->nodes[u]->op != GGML_OP_UNIT_MOE) {
                    ++u;
                }
                if (u > pos) {
                    id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
                    ggml_metal_op_t ctx_op = ggml_metal_op_init(
                        ctx->dev, cb, gf, ctx->finfo, pos, u,
                        ctx->use_concurrency, ctx->capture_compute, ctx->debug_graph);
                    for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ++idx) {
                        const int res = ggml_metal_op_encode(ctx_op, idx);
                        if (res == 0) {
                            break;
                        }
                        idx += res - 1;
                    }
                    ggml_metal_op_free(ctx_op);
                    [cb commit];
                    if (pending_cb) {
                        [pending_cb release];
                    }
                    pending_cb = [cb retain];
                }
                if (u < gf->n_nodes) {
                    // 直前のセグメント（ルータ top-k 出力 ids を生成）の完了を待ってから CPU 側 LRU を更新
                    if (pending_cb) {
                        [pending_cb waitUntilCompleted];
                        MTLCommandBufferStatus st = [pending_cb status];
                        if (st != MTLCommandBufferStatusCompleted) {
                            GGML_LOG_ERROR("%s: segmented cmd_buf failed status=%lu (%s)\\n",
                                           __func__, (unsigned long) st,
                                           st == MTLCommandBufferStatusError ? [[[pending_cb error] localizedDescription] UTF8String] : "");
                            [pending_cb release];
                            ctx->has_error = true;
                            return GGML_STATUS_FAILED;
                        }
                        [pending_cb release];
                        pending_cb = nil;
                    }
                    void * moe_cb_raw = ggml_metal_unit_moe(ctx->dev, gf->nodes[u]);
                    if (moe_cb_raw != NULL) {
                        pending_cb = (id<MTLCommandBuffer>) moe_cb_raw; // already retained (+1)
                    }
                }
                pos = u + 1;
            }
            if (pending_cb) {
                // ggml_metal_synchronize は cmd_bufs_ext の各要素を release + removeAllObjects する
                // ため、addObject(+1) と pending_cb の既存 retain(+1) で参照カウントが厳密に一致する。
                [ctx->cmd_bufs_ext addObject:pending_cb];
                ctx->cmd_buf_last = pending_cb;
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    // submit the ggml compute graph to the GPU by creating command buffers and encoding the ops in them""",
    )

    # 5) src/llama-graph.cpp: macOS compatibility for R801 fd flags + bypass dead *_exps when r801_out != nullptr
    patch_once(
        root / "src/llama-graph.cpp",
        "KISN_V6_MACOS_FADV_GUARD",
        """        // md1 の readahead は 2 MB。数 KB の pread ごとに 2 MB 読まれるのを止める（この fd だけ、ランダム読み扱い）
        else if (!getenv("LLAMA_UNIT_STREAM_READAHEAD")) posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
        if (fd >= 0 && fd < US_MAX_FDS && !getenv("LLAMA_UNIT_STREAM_BUFFERED")) g_us_direct_fd[fd] = open(p.c_str(), O_RDONLY | O_DIRECT);""",
        """        // KISN_V6_MACOS_FADV_GUARD: Linux の posix_fadvise/O_DIRECT と macOS の F_NOCACHE を分離
#if defined(__linux__)
        else if (!getenv("LLAMA_UNIT_STREAM_READAHEAD")) posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
        if (fd >= 0 && fd < US_MAX_FDS && !getenv("LLAMA_UNIT_STREAM_BUFFERED")) g_us_direct_fd[fd] = open(p.c_str(), O_RDONLY | O_DIRECT);
#elif defined(__APPLE__)
        else if (!getenv("LLAMA_UNIT_STREAM_BUFFERED")) fcntl(fd, F_NOCACHE, 1);
#endif""",
    )

    patch_once(
        root / "src/llama-graph.cpp",
        "KISN_V6_BYPASS_DEAD_EXPS",
        """    ggml_tensor * r801_out = llama_unit_stream_ffn(ctx0, gf, cur, selected_experts, weights, current_shexp_overlap, il,
                                                    il >= 0 ? hparams.swiglu_clamp_exp[il] : 0.0f);   // R801 / R842 / R845

    if (weight_before_ffn) {""",
        """    ggml_tensor * r801_out = llama_unit_stream_ffn(ctx0, gf, cur, selected_experts, weights, current_shexp_overlap, il,
                                                    il >= 0 ? hparams.swiglu_clamp_exp[il] : 0.0f);   // R801 / R842 / R845

    // KISN_V6_BYPASS_DEAD_EXPS: UNIT_MOE 経路が有効なときは未使用の GGUF *_exps グラフ構築を
    // 完全に省略し、Spine 専用 GGUF（up_exps/gate_exps/down_exps == nullptr）でも安全に実行する。
    ggml_tensor * experts = nullptr;
    ggml_tensor * experts_cold = nullptr;
    if (r801_out != nullptr) {
        experts = r801_out;
    } else {
    if (weight_before_ffn) {""",
    )

    patch_once(
        root / "src/llama-graph.cpp",
        "KISN_V6_BYPASS_DEAD_EXPS_END",
        """    // R755: hot/cold split. The cold experts run on their own tensors; the code below runs on the hot tensors.
    ggml_tensor * experts_cold = nullptr;""",
        """    // R755: hot/cold split. The cold experts run on their own tensors; the code below runs on the hot tensors.
    // (KISN_V6_BYPASS_DEAD_EXPS_END: experts_cold declared above)""",
    )

    patch_once(
        root / "src/llama-graph.cpp",
        "KISN_V6_BYPASS_DEAD_EXPS_DECL",
        """    ggml_tensor * up = nullptr;
    ggml_tensor * experts = nullptr;""",
        """    ggml_tensor * up = nullptr;
    // (KISN_V6_BYPASS_DEAD_EXPS_DECL: experts declared above)""",
    )

    patch_once(
        root / "src/llama-graph.cpp",
        "KISN_V6_BYPASS_DEAD_EXPS_CLOSE",
        """    experts = r801_out ? r801_out   // R801: unit streaming during generation
                       : build_lora_mm_id(down_exps, cur, selected_experts, down_exps_s); // [n_embd, n_expert_used, n_tokens]""",
        """    experts = build_lora_mm_id(down_exps, cur, selected_experts, down_exps_s); // [n_embd, n_expert_used, n_tokens]
    } // KISN_V6_BYPASS_DEAD_EXPS_CLOSE""",
    )

    # 6) src/models/deepseek41.cpp: Remote TCP Engram + Spine-Only Lazy Exps
    ds41_path = root / "src/models/deepseek41.cpp"
    patch_once(
        ds41_path,
        "KISN_V6_REMOTE_ENGRAM_INCLUDES",
        """#if defined(__linux__)
#include <fcntl.h>
#include <liburing.h>
#include <sys/mman.h>
#include <unistd.h>
#endif""",
        """#if defined(__linux__)
#include <fcntl.h>
#include <liburing.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
// KISN_V6_REMOTE_ENGRAM_INCLUDES
#include <arpa/inet.h>
#include <cerrno>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>""",
    )

    patch_once(
        ds41_path,
        "engram_remote_enabled()",
        """bool engram_direct_enabled() {
    static const bool enabled = []() {
        const char * v = std::getenv("LLAMA_ENGRAM_DIRECT");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return enabled;
}""",
        """const char * engram_remote_host_env() {
    static const char * val = std::getenv("LLAMA_ENGRAM_REMOTE_HOST");
    return (val != nullptr && val[0] != '\\0') ? val : nullptr;
}

bool engram_remote_enabled() {
    return engram_remote_host_env() != nullptr;
}

bool spine_only_lazy_enabled() {
    static const bool enabled = []() {
        const char * v = std::getenv("LLAMA_SPINE_ONLY_LAZY");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return enabled;
}

bool engram_direct_enabled() {
    static const bool enabled = []() {
        const char * v = std::getenv("LLAMA_ENGRAM_DIRECT");
        return (v != nullptr && std::atoi(v) != 0) || engram_remote_enabled();
    }();
    return enabled;
}

bool engram_tcp_send_all(int fd, const void * src, size_t n) {
    const uint8_t * p = static_cast<const uint8_t *>(src);
    size_t sent = 0;
    while (sent < n) {
        const ssize_t r = ::send(fd, p + sent, n - sent, 0);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
            std::fprintf(stderr, "[KISN_V6_ENGRAM] send(fd=%d, n=%zu, sent=%zu) failed: r=%zd errno=%d (%s)\\n",
                         fd, n, sent, r, errno, std::strerror(errno));
            return false;
        }
        sent += static_cast<size_t>(r);
    }
    return true;
}

bool engram_tcp_recv_all(int fd, void * dst, size_t n) {
    uint8_t * p = static_cast<uint8_t *>(dst);
    size_t got = 0;
    while (got < n) {
        const ssize_t r = ::recv(fd, p + got, n - got, 0);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
            std::fprintf(stderr, "[KISN_V6_ENGRAM] recv(fd=%d, n=%zu, got=%zu) failed: r=%zd errno=%d (%s)\\n",
                         fd, n, got, r, errno, std::strerror(errno));
            return false;
        }
        got += static_cast<size_t>(r);
    }
    return true;
}

int engram_tcp_connect(const char * host_port) {
    std::string hp(host_port);
    std::string host = hp;
    int port = 19897;
    const auto colon = hp.rfind(':');
    if (colon != std::string::npos) {
        host = hp.substr(0, colon);
        port = std::atoi(hp.substr(colon + 1).c_str());
    }
    const int sock = ::socket(AF_INET, SOCK_STREAM, 0);
    GGML_ASSERT(sock >= 0 && "KISN V6: engram remote socket() failed");
    int one = 1;
    ::setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
    ::setsockopt(sock, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    const bool ok_ip = (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) == 1);
    GGML_ASSERT(ok_ip && "KISN V6: invalid LLAMA_ENGRAM_REMOTE_HOST IP");
    const bool ok_conn = (::connect(sock, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0);
    if (!ok_conn) {
        std::fprintf(stderr, "[KISN_V6_ENGRAM] FATAL: failed to connect to %s:%d errno=%d (%s)\\n",
                     host.c_str(), port, errno, std::strerror(errno));
        std::abort();
    }
    return sock;
}""",
    )

    patch_once(
        ds41_path,
        "remote_sock",
        """    bool initialized   = false;
    bool direct_io_ok  = false;
    int  fd            = -1;""",
        """    bool initialized   = false;
    bool direct_io_ok  = false;
    bool remote_ok     = false;
    int  remote_sock   = -1;
    int  fd            = -1;""",
    )

    patch_once(
        ds41_path,
        "KISN_V6_REMOTE_ENGRAM_INIT",
        """void init_engram_direct_table_locked(engram_direct_table & t, const ggml_tensor * emb_table, int eg) {
    t.initialized = true;
    t.dtype       = emb_table->type;
    t.key_len     = emb_table->ne[0];
    t.n_rows      = emb_table->ne[1];
    t.row_bytes   = static_cast<int64_t>(emb_table->nb[1]);
    t.mmap_base   = static_cast<const uint8_t *>(emb_table->data);""",
        """void init_engram_direct_table_locked(engram_direct_table & t, const ggml_tensor * emb_table, int eg) {
    t.initialized = true;
    // KISN_V6_REMOTE_ENGRAM_INIT: リモート Engram サーバ（serve_engram_rows_v6.py）から
    // 型・行数・行バイト数を取得し、ローカル 256 MB 2-way キャッシュへ接続する。
    if (engram_remote_enabled()) {
        t.remote_sock = engram_tcp_connect(engram_remote_host_env());
        const uint8_t req[2] = { 0u, static_cast<uint8_t>(eg) };
        GGML_ASSERT(engram_tcp_send_all(t.remote_sock, req, sizeof(req)));
        struct __attribute__((packed)) InfoResp {
            uint32_t status;
            uint32_t ggml_type_id;
            uint32_t key_len;
            uint64_t n_rows;
            uint32_t row_bytes;
        } resp{};
        GGML_ASSERT(engram_tcp_recv_all(t.remote_sock, &resp, sizeof(resp)));
        GGML_ASSERT(resp.status == 0 && "KISN V6: remote engram INFO returned error");
        t.dtype     = static_cast<ggml_type>(resp.ggml_type_id);
        t.key_len   = static_cast<int64_t>(resp.key_len);
        t.n_rows    = static_cast<int64_t>(resp.n_rows);
        t.row_bytes = static_cast<int64_t>(resp.row_bytes);
        t.mmap_base = nullptr;
        t.remote_ok = true;
    } else {
        GGML_ASSERT(emb_table != nullptr);
        t.dtype       = emb_table->type;
        t.key_len     = emb_table->ne[0];
        t.n_rows      = emb_table->ne[1];
        t.row_bytes   = static_cast<int64_t>(emb_table->nb[1]);
        t.mmap_base   = static_cast<const uint8_t *>(emb_table->data);
    }""",
    )

    patch_once(
        ds41_path,
        "KISN_V6_REMOTE_ENGRAM_LOG",
        """    t.tag.assign(static_cast<size_t>(t.n_sets * kEngramDirectWays), -1);
    t.victim.assign(static_cast<size_t>(t.n_sets), 0);
    t.data.resize(static_cast<size_t>(t.n_sets * kEngramDirectWays * t.row_bytes));""",
        """    t.tag.assign(static_cast<size_t>(t.n_sets * kEngramDirectWays), -1);
    t.victim.assign(static_cast<size_t>(t.n_sets), 0);
    t.data.resize(static_cast<size_t>(t.n_sets * kEngramDirectWays * t.row_bytes));
    // KISN_V6_REMOTE_ENGRAM_LOG
    if (t.remote_ok) {
        std::fprintf(stderr,
                     "R841 engram[%d]: type=%s key_len=%" PRId64 " n_rows=%" PRId64 " row_bytes=%" PRId64
                     " cache=%.1f MB (%" PRId64 " sets x %d) mode=TCP-remote(%s)\\n",
                     eg, ggml_type_name(t.dtype), t.key_len, t.n_rows, t.row_bytes,
                     static_cast<double>(t.data.size()) / static_cast<double>(kEngramDirectBytesPerMB),
                     t.n_sets, kEngramDirectWays, engram_remote_host_env());
        return;
    }""",
    )

    patch_once(
        ds41_path,
        "KISN_V6_REMOTE_ENGRAM_FETCH",
        """    // 2. miss を一斉並列読み込み（O_DIRECT + io_uring）
    if (!misses.empty()) {""",
        """    // 2. miss を一斉並列読み込み（TCP リモート / O_DIRECT + io_uring）
    if (!misses.empty()) {
        if (t.remote_ok) {
            // KISN_V6_REMOTE_ENGRAM_FETCH: 単一バッチ TCP リクエストで全 miss 行を一括取得する
            const uint32_t n_miss = static_cast<uint32_t>(misses.size());
            std::vector<uint8_t> req_buf(6u + static_cast<size_t>(n_miss) * sizeof(int32_t));
            req_buf[0] = 1u;
            req_buf[1] = static_cast<uint8_t>(eg);
            std::memcpy(req_buf.data() + 2, &n_miss, sizeof(uint32_t));
            for (uint32_t mi = 0; mi < n_miss; ++mi) {
                const int32_t rid = misses[mi].row_id;
                std::memcpy(req_buf.data() + 6u + static_cast<size_t>(mi) * sizeof(int32_t), &rid, sizeof(int32_t));
            }
            if (!engram_tcp_send_all(t.remote_sock, req_buf.data(), req_buf.size())) {
                ::close(t.remote_sock);
                t.remote_sock = engram_tcp_connect(engram_remote_host_env());
                GGML_ASSERT(engram_tcp_send_all(t.remote_sock, req_buf.data(), req_buf.size()));
            }
            uint32_t hdr[2] = { 1u, 0u };
            if (!engram_tcp_recv_all(t.remote_sock, hdr, sizeof(hdr))) {
                ::close(t.remote_sock);
                t.remote_sock = engram_tcp_connect(engram_remote_host_env());
                GGML_ASSERT(engram_tcp_send_all(t.remote_sock, req_buf.data(), req_buf.size()));
                GGML_ASSERT(engram_tcp_recv_all(t.remote_sock, hdr, sizeof(hdr)));
            }
            GGML_ASSERT(hdr[0] == 0u && hdr[1] == n_miss && "KISN V6: remote engram GET_ROWS failed");
            std::vector<uint8_t> payload(static_cast<size_t>(n_miss) * static_cast<size_t>(row_bytes));
            GGML_ASSERT(engram_tcp_recv_all(t.remote_sock, payload.data(), payload.size()));
            for (uint32_t mi = 0; mi < n_miss; ++mi) {
                std::memcpy(t.data.data() + static_cast<size_t>(misses[mi].cache_slot * row_bytes),
                            payload.data() + static_cast<size_t>(mi) * static_cast<size_t>(row_bytes),
                            static_cast<size_t>(row_bytes));
            }
        } else""",
    )

    patch_once(
        ds41_path,
        "KISN_V6_SPINE_ONLY_EXPS",
        """        // R755: a split GGUF stores hot experts (+1 zero expert) here and the rest in *_exps_cold
        const ggml_tensor * cold_meta = ml.get_tensor_meta(tn(LLM_TENSOR_FFN_GATE_EXPS_COLD, "weight", i).str().c_str());
        const int64_t n_hot  = cold_meta ? ml.get_tensor_meta(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i).str().c_str())->ne[2] : n_expert;
        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd,   n_ff_exp, n_hot}, 0);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp, n_embd,   n_hot}, 0);
        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd,   n_ff_exp, n_hot}, 0);""",
        """        // R755 / KISN_V6_SPINE_ONLY_EXPS: Spine 専用 GGUF（H64-VQ 外部供給）では _exps を省略可にする
        const ggml_tensor * cold_meta = ml.get_tensor_meta(tn(LLM_TENSOR_FFN_GATE_EXPS_COLD, "weight", i).str().c_str());
        const int64_t n_hot  = cold_meta ? ml.get_tensor_meta(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i).str().c_str())->ne[2] : n_expert;
        const int exps_flags = spine_only_lazy_enabled() ? TENSOR_NOT_REQUIRED : 0;
        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd,   n_ff_exp, n_hot}, exps_flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp, n_embd,   n_hot}, exps_flags);
        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd,   n_ff_exp, n_hot}, exps_flags);""",
    )

    patch_once(
        ds41_path,
        "KISN_V6_SPINE_ONLY_ENGRAM",
        """            const std::string embd_name = tn(LLM_TENSOR_ENGRAM_EMBD, "weight", i).str();
            const auto * embd_w = ml.get_weight(embd_name.c_str());
            if (embd_w == nullptr) {
                throw std::runtime_error(format("%s is missing", embd_name.c_str()));
            }
            const int64_t n_rows = embd_w->tensor->ne[1];

            // a row index is a bucket offset plus a hash, so the last bucket has to end inside
            uint64_t max_row = 0;
            for (int64_t b = 0; b < n_cols; ++b) {
                const size_t k = (size_t) eg*n_cols + b;
                max_row = std::max(max_row, engram_offsets[k] + engram_primes[k]);
            }
            if ((int64_t) max_row > n_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the engram buckets (%" PRIu64 ")",
                                                embd_name.c_str(), n_rows, max_row));
            }

            layer.engram_embd = create_tensor(tn(LLM_TENSOR_ENGRAM_EMBD, "weight", i), {key_len, n_rows}, TENSOR_READ_LAZY);""",
        """            // KISN_V6_SPINE_ONLY_ENGRAM: リモート Engram 有効時はローカル巨大テーブル不在を許容する
            const std::string embd_name = tn(LLM_TENSOR_ENGRAM_EMBD, "weight", i).str();
            const auto * embd_w = ml.get_weight(embd_name.c_str());
            if (embd_w == nullptr) {
                if (!engram_remote_enabled()) {
                    throw std::runtime_error(format("%s is missing", embd_name.c_str()));
                }
                layer.engram_embd = nullptr;
            } else {
                const int64_t n_rows = embd_w->tensor->ne[1];

                // a row index is a bucket offset plus a hash, so the last bucket has to end inside
                uint64_t max_row = 0;
                for (int64_t b = 0; b < n_cols; ++b) {
                    const size_t k = (size_t) eg*n_cols + b;
                    max_row = std::max(max_row, engram_offsets[k] + engram_primes[k]);
                }
                if ((int64_t) max_row > n_rows) {
                    throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the engram buckets (%" PRIu64 ")",
                                                    embd_name.c_str(), n_rows, max_row));
                }

                layer.engram_embd = create_tensor(tn(LLM_TENSOR_ENGRAM_EMBD, "weight", i), {key_len, n_rows}, TENSOR_READ_LAZY);
            }""",
    )

    patch_once(
        ds41_path,
        "KISN_V6_REMOTE_ENGRAM_SETINPUT",
        """    if (emb != nullptr) {
        // R841: CPU グラフノード（ggml_get_rows）を使わず、O_DIRECT + io_uring で並列読み込みして GPU 入力へ直接送る
        GGML_ASSERT(emb_table != nullptr);""",
        """    if (emb != nullptr) {
        // R841 / KISN_V6_REMOTE_ENGRAM_SETINPUT: ローカル O_DIRECT またはリモート TCP 経由で F32 展開して GPU 入力へ送る
        GGML_ASSERT(emb_table != nullptr || engram_remote_enabled());""",
    )

    patch_once(
        ds41_path,
        "KISN_V6_REMOTE_ENGRAM_BUILDINP",
        """    if (engram_direct_enabled() && model.layers[il].engram_embd != nullptr) {""",
        """    // KISN_V6_REMOTE_ENGRAM_BUILDINP
    if (engram_direct_enabled() && (model.layers[il].engram_embd != nullptr || engram_remote_enabled())) {""",
    )

    print("[DONE] All V6.1 Metal E2E patches applied cleanly!")


if __name__ == "__main__":
    main()
