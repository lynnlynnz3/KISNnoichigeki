// SPDX-License-Identifier: MIT
// ============================================================================
// KISN KTR4 — Fast C++17 OpenMP DS41 GGUF -> Exact 8 KiB MXFP4 Pack Converter
//
// 責務 (Responsibility):
//   - 指定ディレクトリ (`<gguf_dir>/*.gguf`) から
//     `blk.{0..39}.ffn_{gate,up,down}_exps.weight` (`GGML_TYPE_MXFP4 = 39`) を読み、
//     `unit-gpu-r822.cu` 互換の 8,192 B/unit 整列パック `hot-{00..39}.bin`
//     (`7,247,757,312 B/layer`) を `<out_dir>/` へ生成する。
//   - `gate` / `up` は GGUF 内の MXFP4 (17 B/block) から scale[160] + qs[2560] へ
//     100% ビット同一で並べ替える（再量子化ゼロ）。
//   - `down` は行方向 MXFP4 を逆量子化→転置→列方向 MXFP4 (`repack_down_mxfp4_r844` 同一式)
//     へ再パックし、相対 L2 誤差ガード (< 0.06) を通った層のみ原子リネームで確定する。
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr int kNumLayers       = 40;
constexpr int kNumExperts      = 384;
constexpr int kNumFf           = 2304;
constexpr int kNumEmbd         = 5120;
constexpr int kMxfp4Block      = 32;
constexpr int kMxfp4BlockBytes = 17;  // 1 B E8M0 scale + 16 B packed E2M1 nibbles
constexpr int kRowBlocks       = kNumEmbd / kMxfp4Block;        // 160
constexpr int kDownRowBlocks   = kNumFf / kMxfp4Block;          // 72
constexpr int kRowBytes        = kRowBlocks * kMxfp4BlockBytes; // 2720
constexpr int kRecordBytes     = 8192;                          // 2720*3 + 32 pad
constexpr uint32_t kGgmlTypeMxfp4 = 39u;
constexpr float kFp4MaxVal     = 6.0f;
constexpr double kMaxRelL2Err  = 0.06;

constexpr float kFp4All[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// 正の FP4 値 {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} の中点しきい値 (argmin |v - FP4_POS| と完全一致)
inline uint8_t quantize_pos_fp4(float a) {
    if (a <= 0.25f) return 0u;
    if (a <= 0.75f) return 1u;
    if (a <= 1.25f) return 2u;
    if (a <= 1.75f) return 3u;
    if (a <= 2.50f) return 4u;
    if (a <= 3.50f) return 5u;
    if (a <= 5.00f) return 6u;
    return 7u;
}

inline float e8m0_to_f32(uint8_t e) {
    uint32_t u = (e == 0u) ? 0x00400000u : (e == 255u ? 0x7fc00000u : (static_cast<uint32_t>(e) << 23));
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

struct TensorLoc {
    std::string path;
    uint64_t    file_offset = 0u;
    uint32_t    ggml_type   = 0u;
    std::vector<uint64_t> dims;
};

struct BufReader {
    const uint8_t* data = nullptr;
    size_t         size = 0u;
    size_t         pos  = 0u;

    template <typename T>
    bool read_pod(T& out) {
        if (pos + sizeof(T) > size) return false;
        std::memcpy(&out, data + pos, sizeof(T));
        pos += sizeof(T);
        return true;
    }

    bool read_str(std::string& out) {
        uint64_t len = 0u;
        if (!read_pod(len) || pos + len > size) return false;
        out.assign(reinterpret_cast<const char*>(data + pos), static_cast<size_t>(len));
        pos += static_cast<size_t>(len);
        return true;
    }

    bool skip_val(uint32_t vtype) {
        switch (vtype) {
            case 0: case 1: case 7: pos += 1u; return pos <= size;  // U8, I8, BOOL
            case 2: case 3:         pos += 2u; return pos <= size;  // U16, I16
            case 4: case 5: case 6: pos += 4u; return pos <= size;  // U32, I32, F32
            case 10: case 11: case 12: pos += 8u; return pos <= size; // U64, I64, F64
            case 8: {  // STRING
                uint64_t len = 0u;
                if (!read_pod(len) || pos + len > size) return false;
                pos += static_cast<size_t>(len);
                return true;
            }
            case 9: {  // ARRAY
                uint32_t elem_type = 0u;
                uint64_t count = 0u;
                if (!read_pod(elem_type) || !read_pod(count)) return false;
                if (elem_type != 8u && elem_type != 9u) {
                    size_t esz = 0u;
                    if (elem_type == 0u || elem_type == 1u || elem_type == 7u) esz = 1u;
                    else if (elem_type == 2u || elem_type == 3u) esz = 2u;
                    else if (elem_type == 4u || elem_type == 5u || elem_type == 6u) esz = 4u;
                    else if (elem_type == 10u || elem_type == 11u || elem_type == 12u) esz = 8u;
                    else return false;
                    if (pos + count * esz > size) return false;
                    pos += static_cast<size_t>(count * esz);
                    return true;
                }
                for (uint64_t i = 0u; i < count; ++i) {
                    if (!skip_val(elem_type)) return false;
                }
                return true;
            }
            default:
                return false;
        }
    }
};

bool index_gguf_shard(const std::string& path, std::unordered_map<std::string, TensorLoc>& out_map) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0) { ::close(fd); return false; }

    // 32 MiB あれば tokenizer KV 含む全 GGUF ヘッダを確実に収容できる
    const size_t hdr_read = std::min<size_t>(static_cast<size_t>(st.st_size), 32ULL * 1024ULL * 1024ULL);
    std::vector<uint8_t> buf(hdr_read);
    size_t got = 0u;
    while (got < hdr_read) {
        const ssize_t r = ::pread(fd, buf.data() + got, hdr_read - got, static_cast<off_t>(got));
        if (r <= 0) break;
        got += static_cast<size_t>(r);
    }
    ::close(fd);

    BufReader rd{buf.data(), got, 0u};
    char magic[4] = {};
    uint32_t ver = 0u;
    uint64_t n_tensors = 0u, n_kv = 0u;
    if (!rd.read_pod(magic) || std::memcmp(magic, "GGUF", 4) != 0) return false;
    if (!rd.read_pod(ver) || !rd.read_pod(n_tensors) || !rd.read_pod(n_kv)) return false;

    uint64_t alignment = 32u;
    std::string arch;
    for (uint64_t i = 0u; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0u;
        if (!rd.read_str(key) || !rd.read_pod(vtype)) return false;
        if (key == "general.alignment" && vtype == 4u) {
            uint32_t al = 32u;
            if (!rd.read_pod(al)) return false;
            alignment = al;
        } else if (key == "general.architecture" && vtype == 8u) {
            if (!rd.read_str(arch)) return false;
        } else {
            if (!rd.skip_val(vtype)) return false;
        }
    }
    if (arch == "dflash" || arch == "clip" || arch == "mmproj") {
        std::fprintf(stderr, "[INDEX] WARN: skipping non-backbone GGUF (arch=%s): %s\n",
                     arch.c_str(), path.c_str());
        return true;
    }

    struct RawInfo {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t ggml_type = 0u;
        uint64_t rel_off   = 0u;
    };
    std::vector<RawInfo> infos;
    infos.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0u; i < n_tensors; ++i) {
        RawInfo ri{};
        uint32_t n_dims = 0u;
        if (!rd.read_str(ri.name) || !rd.read_pod(n_dims)) return false;
        ri.dims.resize(n_dims);
        for (uint32_t d = 0u; d < n_dims; ++d) {
            if (!rd.read_pod(ri.dims[d])) return false;
        }
        if (!rd.read_pod(ri.ggml_type) || !rd.read_pod(ri.rel_off)) return false;
        infos.push_back(std::move(ri));
    }

    const uint64_t data_base = ((rd.pos + alignment - 1u) / alignment) * alignment;
    for (const auto& ri : infos) {
        if (ri.name.find("ffn_gate_exps.weight") != std::string::npos ||
            ri.name.find("ffn_up_exps.weight")   != std::string::npos ||
            ri.name.find("ffn_down_exps.weight") != std::string::npos) {
            out_map[ri.name] = TensorLoc{path, data_base + ri.rel_off, ri.ggml_type, ri.dims};
        }
    }
    return true;
}

bool pread_all(int fd, uint8_t* dst, size_t n, uint64_t off) {
    size_t done = 0u;
    while (done < n) {
        const ssize_t r = ::pread(fd, dst + done, n - done, static_cast<off_t>(off + done));
        if (r <= 0) return false;
        done += static_cast<size_t>(r);
    }
    return true;
}

bool pwrite_all(int fd, const uint8_t* src, size_t n, uint64_t off) {
    size_t done = 0u;
    while (done < n) {
        const ssize_t w = ::pwrite(fd, src + done, n - done, static_cast<off_t>(off + done));
        if (w <= 0) return false;
        done += static_cast<size_t>(w);
    }
    return true;
}

// 1 行 [160 blocks x 17 B] (interleaved e8m0 + 16B qs) -> [160 B scales | 2560 B qs] (ビット完全一致)
inline void repack_gate_or_up_row(const uint8_t* src_row, uint8_t* dst_row) {
    uint8_t* dst_sc = dst_row;
    uint8_t* dst_qs = dst_row + kRowBlocks;
    for (int b = 0; b < kRowBlocks; ++b) {
        const uint8_t* blk = src_row + b * kMxfp4BlockBytes;
        dst_sc[b] = blk[0];
        std::memcpy(dst_qs + b * 16, blk + 1, 16u);
    }
}

bool convert_layer(
    int il,
    const TensorLoc& loc_g,
    const TensorLoc& loc_u,
    const TensorLoc& loc_d,
    const std::string& out_dir) {
    char dst_path[1024], tmp_path[1024];
    std::snprintf(dst_path, sizeof(dst_path), "%s/hot-%02d.bin", out_dir.c_str(), il);
    std::snprintf(tmp_path, sizeof(tmp_path), "%s/hot-%02d.bin.tmp", out_dir.c_str(), il);

    const uint64_t expected_out_bytes =
        static_cast<uint64_t>(kNumExperts) * static_cast<uint64_t>(kNumFf) * static_cast<uint64_t>(kRecordBytes);
    struct stat st{};
    if (::stat(dst_path, &st) == 0 && static_cast<uint64_t>(st.st_size) == expected_out_bytes) {
        std::printf("[L%02d] skip (already exists, %.2f GiB)\n", il, expected_out_bytes / (1024.0 * 1024.0 * 1024.0));
        std::fflush(stdout);
        return true;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const size_t exp_gu_bytes = static_cast<size_t>(kNumFf) * static_cast<size_t>(kRowBytes);
    const size_t exp_dn_bytes = static_cast<size_t>(kNumEmbd) * static_cast<size_t>(kDownRowBlocks * kMxfp4BlockBytes);
    const size_t exp_out_bytes = static_cast<size_t>(kNumFf) * static_cast<size_t>(kRecordBytes);

    const int fd_g = ::open(loc_g.path.c_str(), O_RDONLY);
    const int fd_u = ::open(loc_u.path.c_str(), O_RDONLY);
    const int fd_d = ::open(loc_d.path.c_str(), O_RDONLY);
    const int fd_o = ::open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd_g < 0 || fd_u < 0 || fd_d < 0 || fd_o < 0) {
        std::fprintf(stderr, "[L%02d] open failed\n", il);
        if (fd_g >= 0) ::close(fd_g);
        if (fd_u >= 0) ::close(fd_u);
        if (fd_d >= 0) ::close(fd_d);
        if (fd_o >= 0) ::close(fd_o);
        return false;
    }

    std::atomic<bool> ok{true};
    std::atomic<int> nonzero_experts{0};
    double sum_rel_err = 0.0;

#pragma omp parallel reduction(+:sum_rel_err)
    {
        std::vector<uint8_t> buf_g(exp_gu_bytes);
        std::vector<uint8_t> buf_u(exp_gu_bytes);
        std::vector<uint8_t> buf_d(exp_dn_bytes);
        std::vector<float>   dn_col(static_cast<size_t>(kNumFf) * static_cast<size_t>(kNumEmbd));
        std::vector<uint8_t> buf_out(exp_out_bytes);

#pragma omp for schedule(dynamic, 1)
        for (int e = 0; e < kNumExperts; ++e) {
            if (!ok.load(std::memory_order_relaxed)) continue;
            const uint64_t off_g = loc_g.file_offset + static_cast<uint64_t>(e) * exp_gu_bytes;
            const uint64_t off_u = loc_u.file_offset + static_cast<uint64_t>(e) * exp_gu_bytes;
            const uint64_t off_d = loc_d.file_offset + static_cast<uint64_t>(e) * exp_dn_bytes;
            if (!pread_all(fd_g, buf_g.data(), exp_gu_bytes, off_g) ||
                !pread_all(fd_u, buf_u.data(), exp_gu_bytes, off_u) ||
                !pread_all(fd_d, buf_d.data(), exp_dn_bytes, off_d)) {
                ok.store(false, std::memory_order_relaxed);
                continue;
            }

            // 1. Dequantize down [kNumEmbd=5120, kNumFf=2304] -> transposed dn_col [kNumFf=2304, kNumEmbd=5120]
            for (int r = 0; r < kNumEmbd; ++r) {
                const uint8_t* row_src = buf_d.data() + static_cast<size_t>(r) * (kDownRowBlocks * kMxfp4BlockBytes);
                for (int b = 0; b < kDownRowBlocks; ++b) {
                    const uint8_t* blk = row_src + b * kMxfp4BlockBytes;
                    const float sc = e8m0_to_f32(blk[0]);
                    const uint8_t* qs = blk + 1;
                    const int c_base = b * kMxfp4Block;
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t q = qs[j];
                        dn_col[static_cast<size_t>(c_base + j) * kNumEmbd + r]      = kFp4All[q & 0x0Fu] * sc;
                        dn_col[static_cast<size_t>(c_base + j + 16) * kNumEmbd + r] = kFp4All[(q >> 4) & 0x0Fu] * sc;
                    }
                }
            }

            // 2. Pack each neuron u = 0..2303 into 8192 B record
            double err_sq = 0.0;
            double ref_sq = 0.0;
            std::memset(buf_out.data(), 0, exp_out_bytes);
            for (int u = 0; u < kNumFf; ++u) {
                uint8_t* rec = buf_out.data() + static_cast<size_t>(u) * kRecordBytes;
                repack_gate_or_up_row(buf_g.data() + static_cast<size_t>(u) * kRowBytes, rec);
                repack_gate_or_up_row(buf_u.data() + static_cast<size_t>(u) * kRowBytes, rec + kRowBytes);

                // Column-wise MXFP4 pack of down[:, u] (5120 elements = 160 blocks x 32)
                const float* col = dn_col.data() + static_cast<size_t>(u) * kNumEmbd;
                uint8_t* d_sc = rec + 2 * kRowBytes;
                uint8_t* d_qs = d_sc + kRowBlocks;
                for (int b = 0; b < kRowBlocks; ++b) {
                    const float* x = col + b * kMxfp4Block;
                    float amax = 0.0f;
                    for (int i = 0; i < kMxfp4Block; ++i) {
                        const float av = std::fabs(x[i]);
                        if (av > amax) amax = av;
                    }
                    uint8_t exp_u8 = 0u;
                    float sc = 0.0f;
                    if (amax > 0.0f) {
                        float ef = std::ceil(std::log2(std::max(amax, 1e-30f) / kFp4MaxVal));
                        ef = std::max(-126.0f, std::min(127.0f, ef));
                        exp_u8 = static_cast<uint8_t>(ef + 127.0f);
                        sc = e8m0_to_f32(exp_u8);
                    }
                    d_sc[b] = exp_u8;
                    const float inv_sc = (amax > 0.0f && sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    uint8_t codes[32];
                    for (int i = 0; i < 32; ++i) {
                        const float v = x[i];
                        const float s = v * inv_sc;
                        const uint8_t m = quantize_pos_fp4(std::fabs(s));
                        const uint8_t c = (m == 0u) ? 0u : static_cast<uint8_t>(m | ((s < 0.0f) ? 8u : 0u));
                        codes[i] = c;
                        const float rec_v = (amax > 0.0f) ? (kFp4All[c] * sc) : 0.0f;
                        const double diff = static_cast<double>(rec_v - v);
                        err_sq += diff * diff;
                        ref_sq += static_cast<double>(v) * static_cast<double>(v);
                    }
                    uint8_t* qout = d_qs + b * 16;
                    for (int j = 0; j < 16; ++j) {
                        qout[j] = static_cast<uint8_t>(codes[j] | (codes[j + 16] << 4));
                    }
                }
            }
            if (ref_sq > 0.0) {
                nonzero_experts.fetch_add(1, std::memory_order_relaxed);
            }
            const double rel_err = std::sqrt(err_sq) / std::sqrt(std::max(ref_sq, 1e-24));
            sum_rel_err += rel_err;
            if (rel_err > kMaxRelL2Err) {
                std::fprintf(stderr, "[L%02d e=%d] rel_err=%.4f exceeds guard %.4f\n", il, e, rel_err, kMaxRelL2Err);
                ok.store(false, std::memory_order_relaxed);
                continue;
            }
            if (!pwrite_all(fd_o, buf_out.data(), exp_out_bytes, static_cast<uint64_t>(e) * exp_out_bytes)) {
                ok.store(false, std::memory_order_relaxed);
            }
        }
    }

    ::close(fd_g);
    ::close(fd_u);
    ::close(fd_d);
    ::close(fd_o);
    if (!ok.load()) {
        ::unlink(tmp_path);
        return false;
    }
    // 全エキスパートがゼロの場合、MoE テンソルを間引いた疎 GGUF (dense-only / hole-punched) を誤指定した可能性が高いため失敗扱いとする。
    if (nonzero_experts.load() == 0) {
        std::fprintf(stderr,
                     "[L%02d] ERROR: all %d experts have zero down weights — input GGUF appears to be dense-only or hole-punched.\n",
                     il, kNumExperts);
        ::unlink(tmp_path);
        return false;
    }
    if (::rename(tmp_path, dst_path) != 0) {
        std::perror("rename");
        return false;
    }
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[L%02d] DONE in %.2fs | mean_down_rel_l2=%.4f | %.2f GiB\n",
                il, dt, sum_rel_err / kNumExperts, expected_out_bytes / (1024.0 * 1024.0 * 1024.0));
    std::fflush(stdout);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <gguf_dir> <out_pack_dir> [start_layer] [end_layer_excl]\n", argv[0]);
        return 1;
    }
    const std::string gguf_dir = argv[1];
    const std::string out_dir  = argv[2];
    const int l_beg = (argc >= 4) ? std::atoi(argv[3]) : 0;
    const int l_end = (argc >= 5) ? std::atoi(argv[4]) : kNumLayers;

    ::mkdir(out_dir.c_str(), 0755);

    DIR* dp = ::opendir(gguf_dir.c_str());
    if (!dp) { std::perror("opendir"); return 1; }
    std::vector<std::string> shards;
    while (struct dirent* de = ::readdir(dp)) {
        const std::string name = de->d_name;
        if (name.size() > 5 && name.substr(name.size() - 5) == ".gguf") {
            shards.push_back(gguf_dir + "/" + name);
        }
    }
    ::closedir(dp);
    std::sort(shards.begin(), shards.end());

    std::unordered_map<std::string, TensorLoc> tmap;
    for (const auto& s : shards) {
        if (!index_gguf_shard(s, tmap)) {
            std::fprintf(stderr, "Failed to parse GGUF shard: %s\n", s.c_str());
            return 1;
        }
    }
    std::printf("[INDEX] Parsed %zu shards, located %zu MoE expert tensors\n", shards.size(), tmap.size());
    std::fflush(stdout);

    for (int il = l_beg; il < l_end; ++il) {
        char ng[64], nu[64], nd[64];
        std::snprintf(ng, sizeof(ng), "blk.%d.ffn_gate_exps.weight", il);
        std::snprintf(nu, sizeof(nu), "blk.%d.ffn_up_exps.weight", il);
        std::snprintf(nd, sizeof(nd), "blk.%d.ffn_down_exps.weight", il);
        if (!tmap.count(ng) || !tmap.count(nu) || !tmap.count(nd)) {
            std::fprintf(stderr, "Missing MoE tensors for layer %d\n", il);
            return 1;
        }
        const auto& lg = tmap[ng];
        const auto& lu = tmap[nu];
        const auto& ld = tmap[nd];
        if (lg.ggml_type != kGgmlTypeMxfp4 || lu.ggml_type != kGgmlTypeMxfp4 || ld.ggml_type != kGgmlTypeMxfp4) {
            std::fprintf(stderr, "Non-MXFP4 tensor type on layer %d: g=%u u=%u d=%u\n",
                         il, lg.ggml_type, lu.ggml_type, ld.ggml_type);
            return 1;
        }
        if (!convert_layer(il, lg, lu, ld, out_dir)) return 1;
    }
    std::printf("[ALL DONE] Converted layers [%d..%d) into %s\n", l_beg, l_end, out_dir.c_str());
    return 0;
}
