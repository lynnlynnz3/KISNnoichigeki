// 責務: F16/BF16/F32 の GGUF モデルから、Blackwell ネイティブ NVFP4 (GGML_TYPE_NVFP4)
//   GGUF ファイルをストリーミング生成する量子化ツール。
//   各 2D 行列に対してスカラー FP32 `.scale` テンソル、各 3D MoE エキスパート群に対して
//   エキスパート別 1D FP32 `.scale` テンソルを厳密計算して併記する。
// ここでは扱わないこと:
//   imatrix 学習、キャリブレーションによるアクティベーション量子化、モデル構造の改変。
//
// Streaming NVFP4 GGUF quantizer for Blackwell (SM_121a) native W4A4 MMA.
//
// For each eligible matmul weight tensor (ne[0] % 64 == 0), computes the exact
// two-level NVFP4 scale:
//   tensor_scale = amax / (kNvfp4MaxE2M1 * kNvfp4MaxUe4M3)
// where kNvfp4MaxE2M1 = 6.0 and kNvfp4MaxUe4M3 = 448.0, scales weights by
// 1 / tensor_scale so every 16-element UE4M3 sub-block uses full 8-bit dynamic
// range, quantizes via ggml_quantize_chunk(GGML_TYPE_NVFP4, ...), and emits
// both `<base>.weight` (NVFP4) and `<base>.scale` (F32).

#include "ggml.h"
#include "gguf.h"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <regex>
#include <string>
#include <vector>

namespace {

constexpr float kNvfp4MaxE2M1 = 6.0f;
constexpr float kNvfp4MaxUe4M3 = 448.0f;
constexpr float kNvfp4DynamicRangeMax = kNvfp4MaxE2M1 * kNvfp4MaxUe4M3;
constexpr int64_t kNvfp4BlockElements = 64;
constexpr int64_t kDefaultEmbChunkRows = 65536;
constexpr int kDefaultThreads = 16;

// NVFP4 対象とする行列乗算テンソル名パターン。
// ルータ (ffn_gate_inp)・正規化重み・バイアス・SSM conv/state・indexer は精度維持のため除外する。
const std::vector<std::regex> & nvfp4_target_patterns() {
    static const std::vector<std::regex> kPatterns = {
        std::regex(R"(.*_exps\.weight$)"),
        std::regex(R"(.*_shexp\.weight$)"),
        std::regex(R"(.*\.attn_(q|k|v|output|qkv_gate)\.weight$)"),
        std::regex(R"(.*\.ssm_(out|beta_alpha)\.weight$)"),
        std::regex(R"(.*\.hc_.*_(up|down|inject)\.weight$)"),
        std::regex(R"(^output_hc_(up|down)\.weight$)"),
        std::regex(R"(.*\.ple_(key|value)\.weight$)"),
        std::regex(R"(.*\.nextn\.(eh_proj|hc_head_up|hc_head_down)\.weight$)"),
        std::regex(R"(^output\.weight$)"),
    };
    return kPatterns;
}

bool should_quantize_nvfp4(const std::string & name, ggml_type src_type, const int64_t ne[4]) {
    if (src_type != GGML_TYPE_F16 && src_type != GGML_TYPE_BF16 && src_type != GGML_TYPE_F32) {
        return false;
    }
    if (ne[0] % kNvfp4BlockElements != 0 || ne[1] <= 1) {
        return false;
    }
    for (const auto & re : nvfp4_target_patterns()) {
        if (std::regex_match(name, re)) {
            return true;
        }
    }
    return false;
}

// `<base>.weight` から対応する `<base>.scale` 名を作る。
std::string make_scale_name(const std::string & weight_name) {
    const std::string suffix = ".weight";
    if (weight_name.size() > suffix.size() &&
        weight_name.compare(weight_name.size() - suffix.size(), suffix.size(), suffix) == 0) {
        return weight_name.substr(0, weight_name.size() - suffix.size()) + ".scale";
    }
    return weight_name + ".scale";
}

// 入力テンソルの指定バイトオフセットから `n_bytes` を厳密に読み出す。
bool read_exact_at(FILE * f, uint64_t offset, void * dst, size_t n_bytes) {
    if (fseeko(f, static_cast<off_t>(offset), SEEK_SET) != 0) {
        return false;
    }
    return fread(dst, 1, n_bytes, f) == n_bytes;
}

// GGUF アラインメント境界までゼロパディングしつつ出力ファイルへ書き込む。
bool write_aligned_tensor(FILE * fout, const void * data, size_t n_bytes, size_t alignment) {
    if (fwrite(data, 1, n_bytes, fout) != n_bytes) {
        return false;
    }
    const size_t rem = n_bytes % alignment;
    if (rem != 0) {
        const size_t pad = alignment - rem;
        std::vector<uint8_t> zeros(pad, 0);
        if (fwrite(zeros.data(), 1, pad, fout) != pad) {
            return false;
        }
    }
    return true;
}

// F16 / BF16 / F32 バッファを FP32 配列へ並列変換する。
void convert_to_f32_parallel(const void * src, ggml_type src_type, float * dst, int64_t n_elem) {
    if (src_type == GGML_TYPE_F32) {
        std::memcpy(dst, src, static_cast<size_t>(n_elem) * sizeof(float));
        return;
    }
    const auto * traits = ggml_get_type_traits(src_type);
    if (!traits || !traits->to_float) {
        std::fprintf(stderr, "Unsupported source type %s for to_float\n", ggml_type_name(src_type));
        std::exit(1);
    }
    constexpr int64_t kChunk = 65536;
    const size_t blck_size = static_cast<size_t>(ggml_blck_size(src_type));
    const size_t type_size = ggml_type_size(src_type);
    const auto * src_u8 = static_cast<const uint8_t *>(src);

#pragma omp parallel for schedule(static)
    for (int64_t off = 0; off < n_elem; off += kChunk) {
        const int64_t cnt = std::min<int64_t>(kChunk, n_elem - off);
        traits->to_float(src_u8 + (static_cast<size_t>(off) / blck_size) * type_size, dst + off, cnt);
    }
}

struct TensorPlan {
    int64_t src_idx = -1;
    std::string name;
    ggml_type src_type = GGML_TYPE_F32;
    ggml_type dst_type = GGML_TYPE_F32;
    int n_dims = 1;
    int64_t ne[4] = {1, 1, 1, 1};
    uint64_t src_file_offset = 0;
    size_t src_bytes = 0;
    bool emit_scale = false;
    std::string scale_name;
    int64_t scale_ne0 = 1;  // 2D はスカラー 1、3D MoE はエキスパート数 ne[2]
};

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(
            stderr,
            "Usage: %s <input_f16.gguf> <output_nvfp4.gguf> [threads=16] [keep_output_q8=0]\n",
            argv[0]);
        return 1;
    }
    const std::string in_path = argv[1];
    const std::string out_path = argv[2];
    const int threads = (argc >= 4) ? std::max(1, std::atoi(argv[3])) : kDefaultThreads;
    const bool keep_output_q8 = (argc >= 5) ? (std::atoi(argv[4]) != 0) : false;

    omp_set_num_threads(threads);

    ggml_context * meta_ctx = nullptr;
    gguf_init_params gparams{};
    gparams.no_alloc = true;
    gparams.ctx = &meta_ctx;
    gguf_context * ctx_in = gguf_init_from_file(in_path.c_str(), gparams);
    if (!ctx_in || !meta_ctx) {
        std::fprintf(stderr, "Failed to open input GGUF: %s\n", in_path.c_str());
        return 1;
    }

    const int64_t n_tensors_in = gguf_get_n_tensors(ctx_in);
    const size_t in_data_offset = gguf_get_data_offset(ctx_in);
    const size_t alignment = gguf_get_alignment(ctx_in);

    std::vector<TensorPlan> plans;
    plans.reserve(static_cast<size_t>(n_tensors_in));

    ggml_init_params out_meta_params{};
    out_meta_params.mem_size = ggml_tensor_overhead() * static_cast<size_t>(n_tensors_in * 2 + 64);
    out_meta_params.mem_buffer = nullptr;
    out_meta_params.no_alloc = true;
    ggml_context * out_meta_ctx = ggml_init(out_meta_params);

    gguf_context * ctx_out = gguf_init_empty();
    gguf_set_kv(ctx_out, ctx_in);

    int nvfp4_count = 0;
    for (int64_t i = 0; i < n_tensors_in; ++i) {
        const char * cname = gguf_get_tensor_name(ctx_in, i);
        ggml_tensor * t_in = ggml_get_tensor(meta_ctx, cname);
        if (!t_in) {
            std::fprintf(stderr, "Missing tensor metadata for %s\n", cname);
            return 1;
        }
        TensorPlan p{};
        p.src_idx = i;
        p.name = cname;
        p.src_type = t_in->type;
        p.n_dims = ggml_n_dims(t_in);
        for (int d = 0; d < 4; ++d) {
            p.ne[d] = t_in->ne[d];
        }
        p.src_file_offset = in_data_offset + gguf_get_tensor_offset(ctx_in, i);
        p.src_bytes = ggml_nbytes(t_in);

        if (p.name == "per_layer_token_embd.weight" && p.src_type != GGML_TYPE_Q4_0) {
            p.dst_type = GGML_TYPE_Q4_0;
        } else if (p.name == "token_embd.weight" && p.src_type != GGML_TYPE_Q4_K) {
            p.dst_type = GGML_TYPE_Q4_K;
        } else if (p.name == "output.weight" && keep_output_q8) {
            p.dst_type = GGML_TYPE_Q8_0;
        } else if (should_quantize_nvfp4(p.name, p.src_type, p.ne)) {
            p.dst_type = GGML_TYPE_NVFP4;
            p.emit_scale = true;
            p.scale_name = make_scale_name(p.name);
            p.scale_ne0 = (p.n_dims >= 3) ? p.ne[2] : 1;
            nvfp4_count++;
        } else {
            p.dst_type = p.src_type;
        }

        ggml_tensor * t_out = ggml_new_tensor(out_meta_ctx, p.dst_type, p.n_dims, p.ne);
        ggml_set_name(t_out, p.name.c_str());
        gguf_add_tensor(ctx_out, t_out);

        if (p.emit_scale) {
            int64_t sne[1] = {p.scale_ne0};
            ggml_tensor * t_sc = ggml_new_tensor(out_meta_ctx, GGML_TYPE_F32, 1, sne);
            ggml_set_name(t_sc, p.scale_name.c_str());
            gguf_add_tensor(ctx_out, t_sc);
        }
        plans.push_back(std::move(p));
    }

    FILE * fin = std::fopen(in_path.c_str(), "rb");
    FILE * fout = std::fopen(out_path.c_str(), "wb");
    if (!fin || !fout) {
        std::perror("fopen");
        return 1;
    }

    if (!gguf_write_to_file_ptr(ctx_out, fout, /*only_meta=*/true)) {
        std::fprintf(stderr, "Failed writing GGUF metadata header\n");
        return 1;
    }

    std::fprintf(
        stderr,
        "NVFP4_QUANT_START in=%s out=%s tensors_in=%lld nvfp4_tensors=%d threads=%d keep_output_q8=%d\n",
        in_path.c_str(),
        out_path.c_str(),
        static_cast<long long>(n_tensors_in),
        nvfp4_count,
        threads,
        keep_output_q8 ? 1 : 0);

    std::vector<uint8_t> raw_buf;
    std::vector<float> f32_buf;
    std::vector<uint8_t> quant_buf;

    for (size_t idx = 0; idx < plans.size(); ++idx) {
        const auto & p = plans[idx];
        const int64_t ne0 = p.ne[0];
        const int64_t ne1 = p.ne[1];
        const int64_t ne2 = p.ne[2];

        if (p.dst_type == p.src_type) {
            // 非対象テンソルはチャンクコピーでそのまま書き出す。
            constexpr size_t kCopyChunkBytes = 32ULL * 1024ULL * 1024ULL;
            raw_buf.resize(std::min(p.src_bytes, kCopyChunkBytes));
            if (fseeko(fin, static_cast<off_t>(p.src_file_offset), SEEK_SET) != 0) {
                std::perror("fseeko");
                return 1;
            }
            size_t rem = p.src_bytes;
            while (rem > 0) {
                const size_t chunk = std::min(rem, raw_buf.size());
                if (fread(raw_buf.data(), 1, chunk, fin) != chunk ||
                    fwrite(raw_buf.data(), 1, chunk, fout) != chunk) {
                    std::fprintf(stderr, "Stream copy failed on %s\n", p.name.c_str());
                    return 1;
                }
                rem -= chunk;
            }
            const size_t pad_rem = p.src_bytes % alignment;
            if (pad_rem != 0) {
                std::vector<uint8_t> zeros(alignment - pad_rem, 0);
                if (fwrite(zeros.data(), 1, zeros.size(), fout) != zeros.size()) {
                    return 1;
                }
            }
        } else if (!p.emit_scale) {
            // per_layer_token_embd (Q4_0) / token_embd (Q4_K) / output (Q8_0) を行チャンク単位で量子化。
            const int64_t total_rows = ne1 * ne2;
            const size_t src_row_bytes = ggml_row_size(p.src_type, ne0);
            const size_t dst_row_bytes = ggml_row_size(p.dst_type, ne0);
            const size_t total_dst_bytes = static_cast<size_t>(total_rows) * dst_row_bytes;

            for (int64_t r0 = 0; r0 < total_rows; r0 += kDefaultEmbChunkRows) {
                const int64_t nrows = std::min<int64_t>(kDefaultEmbChunkRows, total_rows - r0);
                const size_t in_chunk_bytes = static_cast<size_t>(nrows) * src_row_bytes;
                const size_t out_chunk_bytes = static_cast<size_t>(nrows) * dst_row_bytes;
                raw_buf.resize(in_chunk_bytes);
                f32_buf.resize(static_cast<size_t>(nrows) * static_cast<size_t>(ne0));
                quant_buf.resize(out_chunk_bytes);

                if (!read_exact_at(
                        fin, p.src_file_offset + static_cast<uint64_t>(r0) * src_row_bytes,
                        raw_buf.data(), in_chunk_bytes)) {
                    std::fprintf(stderr, "Read failed on %s\n", p.name.c_str());
                    return 1;
                }
                convert_to_f32_parallel(raw_buf.data(), p.src_type, f32_buf.data(), nrows * ne0);

#pragma omp parallel for schedule(static)
                for (int64_t r = 0; r < nrows; ++r) {
                    ggml_quantize_chunk(
                        p.dst_type,
                        f32_buf.data() + r * ne0,
                        quant_buf.data() + static_cast<size_t>(r) * dst_row_bytes,
                        0,
                        1,
                        ne0,
                        nullptr);
                }
                if (fwrite(quant_buf.data(), 1, out_chunk_bytes, fout) != out_chunk_bytes) {
                    std::fprintf(stderr, "Write failed on %s\n", p.name.c_str());
                    return 1;
                }
            }
            const size_t pad_rem = total_dst_bytes % alignment;
            if (pad_rem != 0) {
                std::vector<uint8_t> zeros(alignment - pad_rem, 0);
                if (fwrite(zeros.data(), 1, zeros.size(), fout) != zeros.size()) {
                    return 1;
                }
            }
        } else {
            // NVFP4 二段階スケーリング量子化:
            //   2D テンソルは全要素で1個、3D MoE テンソルはスライス(エキスパート)ごとに1個の
            //   FP32 tensor_scale = amax / (6.0 * 448.0) を算出し、w / tensor_scale を
            //   GGML_TYPE_NVFP4 へ量子化する。実行時は mmvq/mmq が自動で result *= scale を掛ける。
            const int64_t n_slices = p.scale_ne0;
            const int64_t rows_per_slice = ne1;
            const int64_t elems_per_slice = ne0 * rows_per_slice;
            const size_t src_slice_bytes = static_cast<size_t>(rows_per_slice) * ggml_row_size(p.src_type, ne0);
            const size_t dst_row_bytes = ggml_row_size(GGML_TYPE_NVFP4, ne0);
            const size_t dst_slice_bytes = static_cast<size_t>(rows_per_slice) * dst_row_bytes;
            const size_t total_dst_bytes = static_cast<size_t>(n_slices) * dst_slice_bytes;

            std::vector<float> scales(static_cast<size_t>(n_slices), 1.0f);
            raw_buf.resize(src_slice_bytes);
            f32_buf.resize(static_cast<size_t>(elems_per_slice));
            quant_buf.resize(dst_slice_bytes);

            for (int64_t s = 0; s < n_slices; ++s) {
                if (!read_exact_at(
                        fin, p.src_file_offset + static_cast<uint64_t>(s) * src_slice_bytes,
                        raw_buf.data(), src_slice_bytes)) {
                    std::fprintf(stderr, "Read failed on %s slice %lld\n", p.name.c_str(), static_cast<long long>(s));
                    return 1;
                }
                convert_to_f32_parallel(raw_buf.data(), p.src_type, f32_buf.data(), elems_per_slice);

                float amax = 0.0f;
#pragma omp parallel for reduction(max : amax) schedule(static)
                for (int64_t j = 0; j < elems_per_slice; ++j) {
                    const float a = std::fabs(f32_buf[static_cast<size_t>(j)]);
                    if (a > amax) {
                        amax = a;
                    }
                }
                const float tensor_scale = (amax > 0.0f) ? (amax / kNvfp4DynamicRangeMax) : 1.0f;
                const float inv_scale = (amax > 0.0f) ? (kNvfp4DynamicRangeMax / amax) : 1.0f;
                scales[static_cast<size_t>(s)] = tensor_scale;

#pragma omp parallel for schedule(static)
                for (int64_t j = 0; j < elems_per_slice; ++j) {
                    f32_buf[static_cast<size_t>(j)] *= inv_scale;
                }

#pragma omp parallel for schedule(static)
                for (int64_t r = 0; r < rows_per_slice; ++r) {
                    ggml_quantize_chunk(
                        GGML_TYPE_NVFP4,
                        f32_buf.data() + r * ne0,
                        quant_buf.data() + static_cast<size_t>(r) * dst_row_bytes,
                        0,
                        1,
                        ne0,
                        nullptr);
                }

                if (fwrite(quant_buf.data(), 1, dst_slice_bytes, fout) != dst_slice_bytes) {
                    std::fprintf(stderr, "Write failed on %s slice %lld\n", p.name.c_str(), static_cast<long long>(s));
                    return 1;
                }
            }
            const size_t pad_rem = total_dst_bytes % alignment;
            if (pad_rem != 0) {
                std::vector<uint8_t> zeros(alignment - pad_rem, 0);
                if (fwrite(zeros.data(), 1, zeros.size(), fout) != zeros.size()) {
                    return 1;
                }
            }
            if (!write_aligned_tensor(fout, scales.data(), scales.size() * sizeof(float), alignment)) {
                std::fprintf(stderr, "Write failed on scale tensor %s\n", p.scale_name.c_str());
                return 1;
            }
        }

        if ((idx + 1) % 100 == 0 || idx + 1 == plans.size()) {
            std::fprintf(
                stderr,
                "NVFP4_QUANT_PROGRESS %zu / %zu (%s -> %s)\n",
                idx + 1,
                plans.size(),
                p.name.c_str(),
                ggml_type_name(p.dst_type));
        }
    }

    std::fclose(fin);
    std::fclose(fout);
    gguf_free(ctx_out);
    ggml_free(out_meta_ctx);
    gguf_free(ctx_in);
    ggml_free(meta_ctx);

    std::fprintf(stderr, "NVFP4_QUANT_DONE out=%s\n", out_path.c_str());
    return 0;
}
