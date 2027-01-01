#pragma once
// ============================================================================
// [STRICTLY INTERNAL — DO NOT PUBLISH]
// KISNnoichigeki V7 — 2-Stage L2 Full-Rank Coordinate Addressing (1-bit / 2-bit)
// + Multi-Token Deduplicated Coalesced SSD Output-Stage Burst Planner & Reader
// ============================================================================
// 責務 (Responsibility):
//   - 実 Kimi-K3.1-Pro (2.78T) Layer 1 エキスパートの等方フルランク特性
//     (W_gate 3072x3584 有効ランク 1,916.6) に対応するため、低ランク SVD ではなく
//     GPU L2 (RTX 3090 6 MiB / GB10 24 MiB) へ丸ごと収容できるフルランク座標索引を定義する:
//       * Stage 1A: 1-bit Sign Coordinate Index (`2,712 KiB/exp` for 3072x3584 + 12 KiB norms)
//       * Stage 1B: 2-bit Lloyd-Max Coordinate Index (`5,400 KiB/exp` for 3072x3584 + 12 KiB norms)
//   - Stage 1 座標スコア (`g_hat`, `u_hat`, 厳密 `SiTU-GLU(beta1=4.0, beta2=25.0)` `a_hat`,
//     重要度 `|a_hat| * ||w_down||_2`) と決定的 Top-M 選択 (同点時は小さい neuron_id 優先)
//     の CPU FP64/FP32 地上真値参照を提供する。
//   - Stage 2 マルチトークン (`B = 1..8`) 重複排除・昇順ソート・連続スパン結合
//     (`merge_gap_bytes <= 16 KiB`) SSD バースト計画器 (`plan_dedup_coalesced_ssd_burst`) と、
//     mmap ページキャッシュ膨張を起こさない純粋 POSIX `pread` 読込器
//     (`execute_coalesced_ssd_burst_pread`) を提供する。
//   - 出力段 2 モードを同一インフラで統一支援する:
//       * `kSsdModeFull3Vec`  (`6,048 B/neuron`: 厳密 NVFP4 `w_gate + w_up + w_down`)
//       * `kSsdModeWdownOnly` (`2,016 B/neuron`: 厳密 NVFP4 `w_down` のみ、Stage 1 `a_hat` 再利用)
//   - 実 `KISNV7N4` ファイル (`kimi_l01_e128_nvfp4_unitpack.bin`) から指定エキスパートの
//     1-bit / 2-bit 座標索引を構築するビルダーを提供する。
//
// 所有権・同期・失敗条件 (Ownership / Sync / Failure Invariants):
//   - 本ヘッダの `pread` 読込はステートレスな `pread_exact_bytes` のみを使用し、
//     ファイルディスクリプタ `fd` の所有権は呼び出し側が保持する (本ヘッダ内で `close` しない)。
//   - `plan_dedup_coalesced_ssd_burst` は入力 `topm_ids` の範囲外 ID を拒否 (`false`) し、
//     出力 `unique_neurons` は厳密昇順・重複ゼロ、`spans` はファイルオフセット昇順・非重複。
//   - すべての Top-M 選択は `(imp_a > imp_b) || (imp_a == imp_b && idx_a < idx_b)` の
//     決定的タイブレークに従うため、CPU と GPU、および `B=1` と `B=8` で完全一致する。
//
// ここでは扱わないこと (Out of Scope):
//   - CUDA カーネル起動・VRAM 割当 (`kimi_v7_l2_neuron_automaton.cu` が担当)。
//   - `publish/KISNnoichigeki/` 向け公開コード。
// ============================================================================

#include "kimi_v7_nvfp4_format.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace kimi_v7 {
namespace coord_ssd {

// ---- 設計定数（単位付き） ----
constexpr int32_t kCoordDefaultNeurons           = kNvfp4FfnNeurons;  // 3,072 neurons/expert
constexpr int32_t kCoordDefaultLatentDim         = kNvfp4LatentDim;   // 3,584 latent dims
constexpr int32_t kCoord1BitWeightsPerWord       = 32;                // 32 x 1-bit / uint32_t
constexpr int32_t kCoord2BitWeightsPerWord       = 16;                // 16 x 2-bit / uint32_t
constexpr int32_t kCoord1BitWordsPerRowDefault   = kCoordDefaultLatentDim / kCoord1BitWeightsPerWord; // 112 words (448 B)
constexpr int32_t kCoord2BitWordsPerRowDefault   = kCoordDefaultLatentDim / kCoord2BitWeightsPerWord; // 224 words (896 B)

// 2-bit Gaussian Lloyd-Max 最適量子化セントロイド & 決定境界
constexpr float   kCoord2BitCentroid0            = -1.5104f;
constexpr float   kCoord2BitCentroid1            = -0.4528f;
constexpr float   kCoord2BitCentroid2            = +0.4528f;
constexpr float   kCoord2BitCentroid3            = +1.5104f;
constexpr float   kCoord2BitBoundaryAbs          = 0.9816f;           // (1.5104 + 0.4528) / 2
constexpr float   kCoordMinScaleEps              = 1e-8f;

// Stage 2 SSD バースト結合定数（単位付き）
constexpr size_t  kDefaultSsdMergeGapBytes       = 16384u;            // 16 KiB 以内のギャップを単一 pread へ結合
constexpr size_t  kDefaultSsdMaxSpanBytes        = 1048576u;          // 1 pread あたり最大 1 MiB
constexpr int32_t kCoordMaxBatchTokens           = 8;                 // B = 1..8 マルチトークン償却
constexpr int32_t kCoordMaxTopM                  = 512;               // M = 128 / 256 / 512

// Stage 2 出力段ペイロードモード
enum SsdOutputStageMode : uint8_t {
    kSsdModeFull3Vec  = 0u,  // 6,048 B/neuron: exact w_gate + w_up + w_down NVFP4
    kSsdModeWdownOnly = 1u,  // 2,016 B/neuron: exact w_down NVFP4 のみ (Stage-1 a_hat 再利用)
};

// ============================================================================
// 1-bit / 2-bit 復号ヘルパ (CPU / CUDA 共通ビット一致)
// ============================================================================
KIMI_V7_HD static inline float decode_coord_1bit_sign(uint32_t bit_val) {
    return (bit_val & 1u) ? 1.0f : -1.0f;
}

KIMI_V7_HD static inline float decode_coord_2bit_lloyd_max(uint32_t code) {
    const uint32_t c = code & 3u;
    return (c == 0u) ? kCoord2BitCentroid0
         : (c == 1u) ? kCoord2BitCentroid1
         : (c == 2u) ? kCoord2BitCentroid2
                     : kCoord2BitCentroid3;
}

KIMI_V7_HD static inline uint32_t quantize_coord_2bit_lloyd_max(float z_norm) {
    if (z_norm < -kCoord2BitBoundaryAbs) return 0u;
    if (z_norm < 0.0f)                   return 1u;
    if (z_norm < kCoord2BitBoundaryAbs)  return 2u;
    return 3u;
}

static inline int32_t coord_1bit_words_per_row(int32_t d_dim) {
    return d_dim / kCoord1BitWeightsPerWord;
}

static inline int32_t coord_2bit_words_per_row(int32_t d_dim) {
    return d_dim / kCoord2BitWeightsPerWord;
}

// ============================================================================
// Stage 1A: 1-bit Sign Coordinate Index (`2,712 KiB/exp` for 3072 x 3584)
//   - `w_gate_bits`, `w_up_bits`: [n_ff, d_dim / 32] uint32_t (bit=1 -> +1, bit=0 -> -1)
//   - `scale_gate`, `scale_up`:   [n_ff] FP32 row `mean(|w|)`
//   - `wdown_norm`:               [n_ff] FP32 row `||w_down||_2`
// ============================================================================
struct Coord1BitExpertIndex {
    int32_t n_ff = 0;
    int32_t d_dim = 0;
    int32_t words_per_row = 0;
    std::vector<uint32_t> w_gate_bits;
    std::vector<uint32_t> w_up_bits;
    std::vector<float>    scale_gate;
    std::vector<float>    scale_up;
    std::vector<float>    wdown_norm;

    size_t gate_up_index_bytes() const {
        return (w_gate_bits.size() + w_up_bits.size()) * sizeof(uint32_t)
             + (scale_gate.size() + scale_up.size()) * sizeof(float);
    }

    size_t total_l2_bytes() const {
        return gate_up_index_bytes() + wdown_norm.size() * sizeof(float);
    }
};

// ============================================================================
// Stage 1B: 2-bit Lloyd-Max Coordinate Index (`5,400 KiB/exp` for 3072 x 3584)
//   - `w_gate_codes`, `w_up_codes`: [n_ff, d_dim / 16] uint32_t (16 x 2-bit codes/word)
//   - `scale_gate`, `scale_up`:     [n_ff] FP32 row `std(w)`
//   - `wdown_norm`:                 [n_ff] FP32 row `||w_down||_2`
// ============================================================================
struct Coord2BitExpertIndex {
    int32_t n_ff = 0;
    int32_t d_dim = 0;
    int32_t words_per_row = 0;
    std::vector<uint32_t> w_gate_codes;
    std::vector<uint32_t> w_up_codes;
    std::vector<float>    scale_gate;
    std::vector<float>    scale_up;
    std::vector<float>    wdown_norm;

    size_t gate_up_index_bytes() const {
        return (w_gate_codes.size() + w_up_codes.size()) * sizeof(uint32_t)
             + (scale_gate.size() + scale_up.size()) * sizeof(float);
    }

    size_t total_l2_bytes() const {
        return gate_up_index_bytes() + wdown_norm.size() * sizeof(float);
    }
};

// ============================================================================
// 決定的 Top-M ペア & CPU 選択器 (同点時は小さい neuron_id を必ず優先)
// ============================================================================
struct NeuronScorePair {
    float   importance;
    int32_t neuron_id;
};

KIMI_V7_HD static inline bool neuron_score_better(const NeuronScorePair& a, const NeuronScorePair& b) {
    return (a.importance > b.importance) || (a.importance == b.importance && a.neuron_id < b.neuron_id);
}

static inline void select_top_m_deterministic(
    const float* importance,
    const float* a_hat,
    int32_t n_ff,
    int32_t top_m,
    int32_t* out_ids,
    float* out_ahat,
    float* out_imp = nullptr) {
    const int32_t m = std::max(0, std::min(top_m, n_ff));
    std::vector<NeuronScorePair> pairs(static_cast<size_t>(n_ff));
    for (int32_t u = 0; u < n_ff; ++u) {
        pairs[static_cast<size_t>(u)] = NeuronScorePair{importance[u], u};
    }
    std::partial_sort(pairs.begin(), pairs.begin() + m, pairs.end(), neuron_score_better);
    for (int32_t i = 0; i < m; ++i) {
        const int32_t uid = pairs[static_cast<size_t>(i)].neuron_id;
        out_ids[i] = uid;
        if (out_ahat) out_ahat[i] = a_hat[uid];
        if (out_imp)  out_imp[i]  = pairs[static_cast<size_t>(i)].importance;
    }
}

// ============================================================================
// Stage 1A / 1B ビットパック構築 (密 FP32 行列から 1-bit / 2-bit 索引を生成)
// ============================================================================
static inline void pack_row_1bit_sign(
    const float* row_w,
    int32_t d_dim,
    uint32_t* out_words,
    float* out_mean_abs_scale) {
    const int32_t words = coord_1bit_words_per_row(d_dim);
    double sum_abs = 0.0;
    for (int32_t w = 0; w < words; ++w) {
        uint32_t bits = 0u;
        const int32_t base = w * kCoord1BitWeightsPerWord;
        for (int32_t b = 0; b < kCoord1BitWeightsPerWord; ++b) {
            const float val = row_w[base + b];
            sum_abs += std::fabs(static_cast<double>(val));
            if (val >= 0.0f) {
                bits |= (1u << static_cast<uint32_t>(b));
            }
        }
        out_words[w] = bits;
    }
    *out_mean_abs_scale = static_cast<float>(sum_abs / static_cast<double>(std::max(1, d_dim)));
}

static inline void pack_row_2bit_lloyd_max(
    const float* row_w,
    int32_t d_dim,
    uint32_t* out_words,
    float* out_std_scale) {
    double sum = 0.0;
    double sum_sq = 0.0;
    for (int32_t d = 0; d < d_dim; ++d) {
        const double v = static_cast<double>(row_w[d]);
        sum += v;
        sum_sq += v * v;
    }
    const double inv_n = 1.0 / static_cast<double>(std::max(1, d_dim));
    const double mean = sum * inv_n;
    const double var = std::max(0.0, sum_sq * inv_n - mean * mean);
    const float std_v = static_cast<float>(std::sqrt(var));
    *out_std_scale = std_v;
    const float inv_std = (std_v > kCoordMinScaleEps) ? (1.0f / std_v) : 0.0f;

    const int32_t words = coord_2bit_words_per_row(d_dim);
    for (int32_t w = 0; w < words; ++w) {
        uint32_t packed = 0u;
        const int32_t base = w * kCoord2BitWeightsPerWord;
        for (int32_t i = 0; i < kCoord2BitWeightsPerWord; ++i) {
            const float z = row_w[base + i] * inv_std;
            const uint32_t code = quantize_coord_2bit_lloyd_max(z);
            packed |= (code << static_cast<uint32_t>(i * 2));
        }
        out_words[w] = packed;
    }
}

// 1 ニューロンの NVFP4 レコード (6,048 B) の指定ベクトル (0=w1, 1=w3, 2=w2) を FP32 復元
static inline void dequant_nvfp4_record_vec(
    const uint8_t* record_bytes,
    int32_t vec_idx,
    float scale2,
    const float fp8_lut[256],
    float* out_vec_f32) {
    const uint8_t* nib = record_bytes + static_cast<size_t>(vec_idx) * kNvfp4VecRecordBytes;
    const uint8_t* sc  = nib + kNvfp4NibblesPerVecBytes;
    for (int32_t blk = 0; blk < kNvfp4ScalesPerVecBytes; ++blk) {
        const float s = fp8_lut[sc[blk]] * scale2;
        const int32_t base = blk * kNvfp4BlockSizeElems;
        for (int32_t j = 0; j < 8; ++j) {
            const uint8_t packed = nib[blk * 8 + j];
            out_vec_f32[base + 2 * j + 0] = decode_nvfp4_e2m1(packed & 0x0F) * s;
            out_vec_f32[base + 2 * j + 1] = decode_nvfp4_e2m1(packed >> 4)   * s;
        }
    }
}

// 実 KISNV7N4 ファイルから指定エキスパートの 1-bit / 2-bit 座標索引を直接構築
static inline bool build_coord_indices_from_kisnv7n4_expert(
    int fd,
    const Nvfp4PackMeta& meta,
    uint32_t expert_idx,
    Coord1BitExpertIndex* out_1bit,
    Coord2BitExpertIndex* out_2bit) {
    if (fd < 0 || expert_idx >= meta.n_experts || meta.d_latent != static_cast<uint32_t>(kNvfp4LatentDim)) {
        return false;
    }
    const int32_t n_ff = static_cast<int32_t>(meta.n_ff);
    const int32_t d_dim = static_cast<int32_t>(meta.d_latent);
    const size_t exp_bytes = static_cast<size_t>(n_ff) * kNvfp4NeuronRecordBytes;
    const off_t exp_off = static_cast<off_t>(meta.data_offset_bytes + static_cast<size_t>(expert_idx) * exp_bytes);

    std::vector<uint8_t> exp_raw(exp_bytes);
    if (!pread_exact_bytes(fd, exp_raw.data(), exp_bytes, exp_off)) {
        return false;
    }

    float fp8_lut[256];
    for (int i = 0; i < 256; ++i) fp8_lut[i] = decode_nvfp4_fp8_e4m3fn(static_cast<uint8_t>(i));

    const float s2_w1 = meta.scales2[static_cast<size_t>(expert_idx) * 3u + 0u];
    const float s2_w3 = meta.scales2[static_cast<size_t>(expert_idx) * 3u + 1u];
    const float s2_w2 = meta.scales2[static_cast<size_t>(expert_idx) * 3u + 2u];

    const int32_t w1_words = coord_1bit_words_per_row(d_dim);
    const int32_t w2_words = coord_2bit_words_per_row(d_dim);

    if (out_1bit) {
        out_1bit->n_ff = n_ff;
        out_1bit->d_dim = d_dim;
        out_1bit->words_per_row = w1_words;
        out_1bit->w_gate_bits.resize(static_cast<size_t>(n_ff) * static_cast<size_t>(w1_words));
        out_1bit->w_up_bits.resize(static_cast<size_t>(n_ff) * static_cast<size_t>(w1_words));
        out_1bit->scale_gate.resize(static_cast<size_t>(n_ff));
        out_1bit->scale_up.resize(static_cast<size_t>(n_ff));
        out_1bit->wdown_norm.resize(static_cast<size_t>(n_ff));
    }
    if (out_2bit) {
        out_2bit->n_ff = n_ff;
        out_2bit->d_dim = d_dim;
        out_2bit->words_per_row = w2_words;
        out_2bit->w_gate_codes.resize(static_cast<size_t>(n_ff) * static_cast<size_t>(w2_words));
        out_2bit->w_up_codes.resize(static_cast<size_t>(n_ff) * static_cast<size_t>(w2_words));
        out_2bit->scale_gate.resize(static_cast<size_t>(n_ff));
        out_2bit->scale_up.resize(static_cast<size_t>(n_ff));
        out_2bit->wdown_norm.resize(static_cast<size_t>(n_ff));
    }

    std::vector<float> row_buf(static_cast<size_t>(d_dim));
    for (int32_t u = 0; u < n_ff; ++u) {
        const uint8_t* rec = exp_raw.data() + static_cast<size_t>(u) * kNvfp4NeuronRecordBytes;

        // W_gate (vec 0)
        dequant_nvfp4_record_vec(rec, 0, s2_w1, fp8_lut, row_buf.data());
        if (out_1bit) {
            pack_row_1bit_sign(row_buf.data(), d_dim,
                               out_1bit->w_gate_bits.data() + static_cast<size_t>(u) * w1_words,
                               &out_1bit->scale_gate[static_cast<size_t>(u)]);
        }
        if (out_2bit) {
            pack_row_2bit_lloyd_max(row_buf.data(), d_dim,
                                    out_2bit->w_gate_codes.data() + static_cast<size_t>(u) * w2_words,
                                    &out_2bit->scale_gate[static_cast<size_t>(u)]);
        }

        // W_up (vec 1)
        dequant_nvfp4_record_vec(rec, 1, s2_w3, fp8_lut, row_buf.data());
        if (out_1bit) {
            pack_row_1bit_sign(row_buf.data(), d_dim,
                               out_1bit->w_up_bits.data() + static_cast<size_t>(u) * w1_words,
                               &out_1bit->scale_up[static_cast<size_t>(u)]);
        }
        if (out_2bit) {
            pack_row_2bit_lloyd_max(row_buf.data(), d_dim,
                                    out_2bit->w_up_codes.data() + static_cast<size_t>(u) * w2_words,
                                    &out_2bit->scale_up[static_cast<size_t>(u)]);
        }

        // W_down (vec 2) L2 ノルム
        dequant_nvfp4_record_vec(rec, 2, s2_w2, fp8_lut, row_buf.data());
        double norm_sq = 0.0;
        for (int32_t d = 0; d < d_dim; ++d) {
            const double v = static_cast<double>(row_buf[static_cast<size_t>(d)]);
            norm_sq += v * v;
        }
        const float w2_norm = static_cast<float>(std::sqrt(norm_sq));
        if (out_1bit) out_1bit->wdown_norm[static_cast<size_t>(u)] = w2_norm;
        if (out_2bit) out_2bit->wdown_norm[static_cast<size_t>(u)] = w2_norm;
    }
    return true;
}

// ============================================================================
// Stage 1A / 1B 独立 FP64 地上真値参照 (Gate-1 Test 2A 用)
// ============================================================================
static inline void eval_coord_1bit_cpu_fp64_ref(
    const Coord1BitExpertIndex& idx,
    const float* x_in,       // [n_tokens, d_dim]
    int32_t n_tokens,
    double* out_ahat_f64,    // [n_tokens, n_ff]
    double* out_imp_f64) {   // [n_tokens, n_ff]
    for (int32_t t = 0; t < n_tokens; ++t) {
        const float* x_tok = x_in + static_cast<size_t>(t) * static_cast<size_t>(idx.d_dim);
        for (int32_t u = 0; u < idx.n_ff; ++u) {
            const uint32_t* wg = idx.w_gate_bits.data() + static_cast<size_t>(u) * idx.words_per_row;
            const uint32_t* wu = idx.w_up_bits.data()   + static_cast<size_t>(u) * idx.words_per_row;
            double dg = 0.0, du = 0.0;
            for (int32_t w = 0; w < idx.words_per_row; ++w) {
                const uint32_t bg = wg[w];
                const uint32_t bu = wu[w];
                const int32_t base = w * kCoord1BitWeightsPerWord;
                for (int32_t b = 0; b < kCoord1BitWeightsPerWord; ++b) {
                    const double xv = static_cast<double>(x_tok[base + b]);
                    dg += ((bg >> b) & 1u ? 1.0 : -1.0) * xv;
                    du += ((bu >> b) & 1u ? 1.0 : -1.0) * xv;
                }
            }
            const double g = dg * static_cast<double>(idx.scale_gate[static_cast<size_t>(u)]);
            const double up = du * static_cast<double>(idx.scale_up[static_cast<size_t>(u)]);
            const double gc = std::max(-40.0, std::min(40.0, g));
            const double sig_g = 1.0 / (1.0 + std::exp(-gc));
            const double a = (4.0 * std::tanh(g / 4.0)) * sig_g * (25.0 * std::tanh(up / 25.0));
            const size_t off = static_cast<size_t>(t) * static_cast<size_t>(idx.n_ff) + static_cast<size_t>(u);
            out_ahat_f64[off] = a;
            out_imp_f64[off]  = std::fabs(a) * static_cast<double>(idx.wdown_norm[static_cast<size_t>(u)]);
        }
    }
}

static inline void eval_coord_2bit_cpu_fp64_ref(
    const Coord2BitExpertIndex& idx,
    const float* x_in,       // [n_tokens, d_dim]
    int32_t n_tokens,
    double* out_ahat_f64,    // [n_tokens, n_ff]
    double* out_imp_f64) {   // [n_tokens, n_ff]
    for (int32_t t = 0; t < n_tokens; ++t) {
        const float* x_tok = x_in + static_cast<size_t>(t) * static_cast<size_t>(idx.d_dim);
        for (int32_t u = 0; u < idx.n_ff; ++u) {
            const uint32_t* wg = idx.w_gate_codes.data() + static_cast<size_t>(u) * idx.words_per_row;
            const uint32_t* wu = idx.w_up_codes.data()   + static_cast<size_t>(u) * idx.words_per_row;
            double dg = 0.0, du = 0.0;
            for (int32_t w = 0; w < idx.words_per_row; ++w) {
                const uint32_t cg = wg[w];
                const uint32_t cu = wu[w];
                const int32_t base = w * kCoord2BitWeightsPerWord;
                for (int32_t i = 0; i < kCoord2BitWeightsPerWord; ++i) {
                    const double xv = static_cast<double>(x_tok[base + i]);
                    dg += static_cast<double>(decode_coord_2bit_lloyd_max((cg >> (i * 2)) & 3u)) * xv;
                    du += static_cast<double>(decode_coord_2bit_lloyd_max((cu >> (i * 2)) & 3u)) * xv;
                }
            }
            const double g = dg * static_cast<double>(idx.scale_gate[static_cast<size_t>(u)]);
            const double up = du * static_cast<double>(idx.scale_up[static_cast<size_t>(u)]);
            const double gc = std::max(-40.0, std::min(40.0, g));
            const double sig_g = 1.0 / (1.0 + std::exp(-gc));
            const double a = (4.0 * std::tanh(g / 4.0)) * sig_g * (25.0 * std::tanh(up / 25.0));
            const size_t off = static_cast<size_t>(t) * static_cast<size_t>(idx.n_ff) + static_cast<size_t>(u);
            out_ahat_f64[off] = a;
            out_imp_f64[off]  = std::fabs(a) * static_cast<double>(idx.wdown_norm[static_cast<size_t>(u)]);
        }
    }
}

// ============================================================================
// Stage 2: マルチトークン (B = 1..8) 重複排除・昇順ソート・スパン結合 SSD バースト計画器
// ============================================================================
struct SsdLayoutSpec {
    SsdOutputStageMode mode = kSsdModeFull3Vec;
    size_t base_offset_bytes = 0u;              // ファイル先頭から対象エキスパートまでのオフセット
    size_t neuron_stride_bytes = kNvfp4NeuronRecordBytes;   // 6,048 B (KISNV7N4) or 2,016 B (Wdown-only file)
    size_t payload_offset_in_record_bytes = 0u; // 0 (Full3Vec / Wdown-only file) or 4,032 B (KISNV7N4 Wdown)
    size_t payload_bytes = kNvfp4NeuronRecordBytes;         // 6,048 B or 2,016 B
};

static inline SsdLayoutSpec make_kisnv7n4_full3vec_layout(size_t expert_base_offset_bytes) {
    return SsdLayoutSpec{kSsdModeFull3Vec, expert_base_offset_bytes, kNvfp4NeuronRecordBytes, 0u, kNvfp4NeuronRecordBytes};
}

static inline SsdLayoutSpec make_kisnv7n4_wdown_layout(size_t expert_base_offset_bytes) {
    return SsdLayoutSpec{kSsdModeWdownOnly, expert_base_offset_bytes, kNvfp4NeuronRecordBytes,
                         kNvfp4OffW2NibBytes, static_cast<size_t>(kNvfp4VecRecordBytes)};
}

static inline SsdLayoutSpec make_packed_wdown_only_layout(size_t expert_base_offset_bytes) {
    return SsdLayoutSpec{kSsdModeWdownOnly, expert_base_offset_bytes, static_cast<size_t>(kNvfp4VecRecordBytes),
                         0u, static_cast<size_t>(kNvfp4VecRecordBytes)};
}

struct SsdReadSpan {
    size_t  file_offset_bytes = 0u;
    size_t  read_bytes = 0u;
    int32_t first_unique_idx = 0;  // `unique_neurons` 内の開始インデックス
    int32_t unique_count = 0;      // この pread スパンに含まれるユニークニューロン数
};

struct SsdBurstPlan {
    SsdLayoutSpec layout{};
    int32_t batch_tokens = 0;
    int32_t top_m = 0;
    std::vector<int32_t> unique_neurons;        // 昇順・重複なし [U]
    std::vector<int32_t> token_to_unique_slot;  // [B * M] -> [0 .. U-1]
    std::vector<SsdReadSpan> spans;             // オフセット昇順・ギャップ結合済み pread スパン列
    size_t total_pread_bytes = 0u;
    size_t useful_payload_bytes = 0u;

    double dedup_ratio() const {
        if (unique_neurons.empty()) return 1.0;
        return static_cast<double>(batch_tokens * top_m) / static_cast<double>(unique_neurons.size());
    }
    double read_amplification() const {
        if (useful_payload_bytes == 0u) return 1.0;
        return static_cast<double>(total_pread_bytes) / static_cast<double>(useful_payload_bytes);
    }
    double effective_mib_per_token() const {
        if (batch_tokens <= 0) return 0.0;
        return static_cast<double>(total_pread_bytes) / (static_cast<double>(batch_tokens) * 1024.0 * 1024.0);
    }
};

static inline bool plan_dedup_coalesced_ssd_burst(
    const int32_t* topm_ids,      // [batch_tokens * top_m]
    int32_t batch_tokens,
    int32_t top_m,
    int32_t n_ff,
    const SsdLayoutSpec& layout,
    size_t merge_gap_bytes,
    size_t max_span_bytes,
    SsdBurstPlan* out_plan) {
    if (!topm_ids || !out_plan || batch_tokens <= 0 || top_m <= 0 || n_ff <= 0 ||
        layout.payload_bytes == 0u || layout.neuron_stride_bytes < layout.payload_bytes) {
        return false;
    }

    const size_t total_req = static_cast<size_t>(batch_tokens) * static_cast<size_t>(top_m);
    out_plan->layout = layout;
    out_plan->batch_tokens = batch_tokens;
    out_plan->top_m = top_m;
    out_plan->unique_neurons.clear();
    out_plan->unique_neurons.reserve(total_req);
    out_plan->spans.clear();
    out_plan->total_pread_bytes = 0u;
    out_plan->useful_payload_bytes = 0u;

    // 1) 全トークンの候補を集約し、昇順ソート + 重複排除 (NVMe シーケンシャル局所性を最大化)
    for (size_t i = 0; i < total_req; ++i) {
        const int32_t u = topm_ids[i];
        if (u < 0 || u >= n_ff) return false;
        out_plan->unique_neurons.push_back(u);
    }
    std::sort(out_plan->unique_neurons.begin(), out_plan->unique_neurons.end());
    out_plan->unique_neurons.erase(
        std::unique(out_plan->unique_neurons.begin(), out_plan->unique_neurons.end()),
        out_plan->unique_neurons.end());

    // 2) 各 (t, m) -> unique_slot [0..U-1] マップを構築
    out_plan->token_to_unique_slot.resize(total_req);
    for (size_t i = 0; i < total_req; ++i) {
        auto it = std::lower_bound(out_plan->unique_neurons.begin(),
                                   out_plan->unique_neurons.end(),
                                   topm_ids[i]);
        out_plan->token_to_unique_slot[i] = static_cast<int32_t>(it - out_plan->unique_neurons.begin());
    }

    // 3) 隣接レコード間ギャップ <= merge_gap_bytes かつ スパン長 <= max_span_bytes で結合
    const int32_t n_unique = static_cast<int32_t>(out_plan->unique_neurons.size());
    out_plan->useful_payload_bytes = static_cast<size_t>(n_unique) * layout.payload_bytes;

    auto neuron_file_off = [&](int32_t u) -> size_t {
        return layout.base_offset_bytes
             + static_cast<size_t>(u) * layout.neuron_stride_bytes
             + layout.payload_offset_in_record_bytes;
    };

    int32_t i = 0;
    while (i < n_unique) {
        const size_t span_beg = neuron_file_off(out_plan->unique_neurons[static_cast<size_t>(i)]);
        size_t span_end = span_beg + layout.payload_bytes;
        const int32_t first_idx = i;
        ++i;
        while (i < n_unique) {
            const size_t rec_beg = neuron_file_off(out_plan->unique_neurons[static_cast<size_t>(i)]);
            const size_t rec_end = rec_beg + layout.payload_bytes;
            const size_t gap = rec_beg - span_end;
            const size_t cand_len = rec_end - span_beg;
            if (gap <= merge_gap_bytes && cand_len <= max_span_bytes) {
                span_end = rec_end;
                ++i;
            } else {
                break;
            }
        }
        const size_t span_len = span_end - span_beg;
        out_plan->spans.push_back(SsdReadSpan{span_beg, span_len, first_idx, i - first_idx});
        out_plan->total_pread_bytes += span_len;
    }
    return true;
}

// 純粋 POSIX pread(2) で結合スパンを読込、ユニークニューロンの密ペイロード配列へ展開
static inline bool execute_coalesced_ssd_burst_pread(
    int fd,
    const SsdBurstPlan& plan,
    std::vector<uint8_t>* out_unique_payloads,
    std::vector<uint8_t>* reusable_span_scratch = nullptr) {
    if (fd < 0 || !out_unique_payloads) return false;
    const size_t n_unique = plan.unique_neurons.size();
    const size_t p_bytes = plan.layout.payload_bytes;
    out_unique_payloads->resize(n_unique * p_bytes);

    std::vector<uint8_t> local_scratch;
    std::vector<uint8_t>& scratch = reusable_span_scratch ? *reusable_span_scratch : local_scratch;

    for (const SsdReadSpan& sp : plan.spans) {
        if (scratch.size() < sp.read_bytes) {
            scratch.resize(sp.read_bytes);
        }
        if (!pread_exact_bytes(fd, scratch.data(), sp.read_bytes, static_cast<off_t>(sp.file_offset_bytes))) {
            return false;
        }
        for (int32_t k = 0; k < sp.unique_count; ++k) {
            const int32_t slot = sp.first_unique_idx + k;
            const int32_t u = plan.unique_neurons[static_cast<size_t>(slot)];
            const size_t rec_file_off = plan.layout.base_offset_bytes
                                      + static_cast<size_t>(u) * plan.layout.neuron_stride_bytes
                                      + plan.layout.payload_offset_in_record_bytes;
            const size_t rel_off = rec_file_off - sp.file_offset_bytes;
            std::memcpy(out_unique_payloads->data() + static_cast<size_t>(slot) * p_bytes,
                        scratch.data() + rel_off,
                        p_bytes);
        }
    }
    return true;
}

// ============================================================================
// Stage 2 独立 FP64 地上真値参照 (非結合直接 pread と同一結果であることを Gate-1 検証)
//   - 各トークン `t` の `top_m` 個の候補を `m = 0..top_m-1` 順に合算し、
//     `kSsdModeFull3Vec` では厳密 NVFP4 `w1/w3 -> SiTU-GLU -> w2`、
//     `kSsdModeWdownOnly` では Stage-1 `a_hat * w2` を計算する。
// ============================================================================
static inline bool eval_ssd_output_stage_direct_fp64_ref(
    int fd,
    const SsdLayoutSpec& layout,
    const float scales2[3],           // (w1_s2, w3_s2, w2_s2)
    const int32_t* topm_ids,          // [batch_tokens * top_m]
    const float* topm_ahat,           // [batch_tokens * top_m] (WdownOnly で使用)
    const float* x_in,                // [batch_tokens * d_dim] (Full3Vec で使用)
    int32_t batch_tokens,
    int32_t top_m,
    double* out_y_f64,                // [batch_tokens * kNvfp4LatentDim]
    const int32_t* per_token_counts = nullptr) {
    if (fd < 0 || !topm_ids || !out_y_f64) return false;
    float fp8_lut[256];
    for (int i = 0; i < 256; ++i) fp8_lut[i] = decode_nvfp4_fp8_e4m3fn(static_cast<uint8_t>(i));

    std::vector<uint8_t> rec(layout.payload_bytes);
    std::vector<float> w_vec(static_cast<size_t>(kNvfp4LatentDim));

    for (int32_t t = 0; t < batch_tokens; ++t) {
        double* y_tok = out_y_f64 + static_cast<size_t>(t) * kNvfp4LatentDim;
        std::fill(y_tok, y_tok + kNvfp4LatentDim, 0.0);
        const float* x_tok = x_in ? (x_in + static_cast<size_t>(t) * kNvfp4LatentDim) : nullptr;
        const int32_t m_lim = per_token_counts ? std::min(top_m, per_token_counts[t]) : top_m;

        for (int32_t m = 0; m < m_lim; ++m) {
            const int32_t u = topm_ids[static_cast<size_t>(t) * top_m + m];
            const off_t off = static_cast<off_t>(
                layout.base_offset_bytes + static_cast<size_t>(u) * layout.neuron_stride_bytes
                + layout.payload_offset_in_record_bytes);
            if (!pread_exact_bytes(fd, rec.data(), layout.payload_bytes, off)) {
                return false;
            }

            double act = 0.0;
            const uint8_t* w2_base = nullptr;
            if (layout.mode == kSsdModeFull3Vec) {
                // Exact NVFP4 w_gate (vec 0) & w_up (vec 1) -> exact SiTU-GLU
                dequant_nvfp4_record_vec(rec.data(), 0, scales2[0], fp8_lut, w_vec.data());
                double g = 0.0;
                for (int32_t d = 0; d < kNvfp4LatentDim; ++d) {
                    g += static_cast<double>(w_vec[static_cast<size_t>(d)]) * static_cast<double>(x_tok[d]);
                }
                dequant_nvfp4_record_vec(rec.data(), 1, scales2[1], fp8_lut, w_vec.data());
                double up = 0.0;
                for (int32_t d = 0; d < kNvfp4LatentDim; ++d) {
                    up += static_cast<double>(w_vec[static_cast<size_t>(d)]) * static_cast<double>(x_tok[d]);
                }
                const double gc = std::max(-40.0, std::min(40.0, g));
                const double sig_g = 1.0 / (1.0 + std::exp(-gc));
                act = (4.0 * std::tanh(g / 4.0)) * sig_g * (25.0 * std::tanh(up / 25.0));
                w2_base = rec.data() + kNvfp4OffW2NibBytes;
            } else {
                act = static_cast<double>(topm_ahat[static_cast<size_t>(t) * top_m + m]);
                w2_base = rec.data();
            }

            // Exact NVFP4 w_down (2,016 B = 1,792 B nibbles + 224 B scales)
            const uint8_t* w2_nib = w2_base;
            const uint8_t* w2_sc  = w2_base + kNvfp4NibblesPerVecBytes;
            const double eff = act * static_cast<double>(scales2[2]);
            for (int32_t blk = 0; blk < kNvfp4ScalesPerVecBytes; ++blk) {
                const double sc = static_cast<double>(fp8_lut[w2_sc[blk]]) * eff;
                const int32_t base = blk * kNvfp4BlockSizeElems;
                for (int32_t j = 0; j < 8; ++j) {
                    const uint8_t p = w2_nib[blk * 8 + j];
                    y_tok[base + 2 * j + 0] += sc * static_cast<double>(decode_nvfp4_e2m1(p & 0x0F));
                    y_tok[base + 2 * j + 1] += sc * static_cast<double>(decode_nvfp4_e2m1(p >> 4));
                }
            }
        }
    }
    return true;
}

// 結合済みバーストメモリから決定的 FP32 で出力段を計算 (CPU 参照検証用)
static inline void eval_ssd_output_stage_from_burst_f32(
    const SsdBurstPlan& plan,
    const uint8_t* unique_payloads,
    const float scales2[3],
    const float* topm_ahat,
    const float* x_in,
    float* out_y_f32,
    const int32_t* per_token_counts = nullptr) {
    float fp8_lut[256];
    for (int i = 0; i < 256; ++i) fp8_lut[i] = decode_nvfp4_fp8_e4m3fn(static_cast<uint8_t>(i));

    const size_t p_bytes = plan.layout.payload_bytes;
    for (int32_t t = 0; t < plan.batch_tokens; ++t) {
        float* y_tok = out_y_f32 + static_cast<size_t>(t) * kNvfp4LatentDim;
        std::fill(y_tok, y_tok + kNvfp4LatentDim, 0.0f);
        const float* x_tok = x_in ? (x_in + static_cast<size_t>(t) * kNvfp4LatentDim) : nullptr;
        const int32_t m_lim = per_token_counts ? std::min(plan.top_m, per_token_counts[t]) : plan.top_m;

        for (int32_t m = 0; m < m_lim; ++m) {
            const int32_t slot = plan.token_to_unique_slot[static_cast<size_t>(t) * plan.top_m + m];
            const uint8_t* rec = unique_payloads + static_cast<size_t>(slot) * p_bytes;

            float act = 0.0f;
            const uint8_t* w2_base = nullptr;
            if (plan.layout.mode == kSsdModeFull3Vec) {
                const uint8_t* w1_nib = rec + kNvfp4OffW1NibBytes;
                const uint8_t* w1_sc  = rec + kNvfp4OffW1ScBytes;
                const uint8_t* w3_nib = rec + kNvfp4OffW3NibBytes;
                const uint8_t* w3_sc  = rec + kNvfp4OffW3ScBytes;
                float sg = 0.0f, su = 0.0f;
                for (int32_t blk = 0; blk < kNvfp4ScalesPerVecBytes; ++blk) {
                    const float sc1 = fp8_lut[w1_sc[blk]];
                    const float sc3 = fp8_lut[w3_sc[blk]];
                    float d1 = 0.0f, d3 = 0.0f;
                    const int32_t base = blk * kNvfp4BlockSizeElems;
                    for (int32_t j = 0; j < 8; ++j) {
                        const uint8_t b1 = w1_nib[blk * 8 + j];
                        const uint8_t b3 = w3_nib[blk * 8 + j];
                        const float x0 = x_tok[base + 2 * j + 0];
                        const float x1 = x_tok[base + 2 * j + 1];
                        d1 = std::fma(decode_nvfp4_e2m1(b1 & 0x0F), x0, d1);
                        d1 = std::fma(decode_nvfp4_e2m1(b1 >> 4),   x1, d1);
                        d3 = std::fma(decode_nvfp4_e2m1(b3 & 0x0F), x0, d3);
                        d3 = std::fma(decode_nvfp4_e2m1(b3 >> 4),   x1, d3);
                    }
                    sg = std::fma(d1, sc1, sg);
                    su = std::fma(d3, sc3, su);
                }
                act = eval_nvfp4_situ_glu(sg * scales2[0], su * scales2[1]);
                w2_base = rec + kNvfp4OffW2NibBytes;
            } else {
                act = topm_ahat[static_cast<size_t>(t) * plan.top_m + m];
                w2_base = rec;
            }

            const uint8_t* w2_nib = w2_base;
            const uint8_t* w2_sc  = w2_base + kNvfp4NibblesPerVecBytes;
            const float eff = act * scales2[2];
            for (int32_t blk = 0; blk < kNvfp4ScalesPerVecBytes; ++blk) {
                const float sc = fp8_lut[w2_sc[blk]] * eff;
                const int32_t base = blk * kNvfp4BlockSizeElems;
                for (int32_t j = 0; j < 8; ++j) {
                    const uint8_t p = w2_nib[blk * 8 + j];
                    y_tok[base + 2 * j + 0] = std::fma(sc, decode_nvfp4_e2m1(p & 0x0F), y_tok[base + 2 * j + 0]);
                    y_tok[base + 2 * j + 1] = std::fma(sc, decode_nvfp4_e2m1(p >> 4),   y_tok[base + 2 * j + 1]);
                }
            }
        }
    }
}

// ============================================================================
// トップレベル L2-Only Chain -> Single Final Output-Stage Fetch Queue マージャ
//   - L2 チェーン (step 0..S-1) 中は SSD を 1 バイトも読まずに遅延 LTM 座標を蓄積し、
//     最終隠れ状態 `h_final` で L2 座標索引が選んだ Top-M 座標と統合して、
//     最終出力段で 1 回だけの結合 SSD バーストへ流し込む。
// ============================================================================
struct DeferredOutputFetchQueue {
    int32_t batch_tokens = 0;
    int32_t slots_per_token = 0;
    std::vector<int32_t> merged_ids;        // [batch_tokens * slots_per_token]
    std::vector<float>   merged_ahat;       // [batch_tokens * slots_per_token]
    std::vector<int32_t> per_token_counts;  // [batch_tokens] 各トークンの有効エントリ数
    int32_t deferred_ltm_added_total = 0;   // L2 チェーン中から遅延合流された件数
};

static inline bool merge_deferred_ltm_and_topm_queue(
    const int32_t* topm_ids,                // [batch_tokens, top_m]
    const float*   topm_ahat,               // [batch_tokens, top_m] (nullable)
    const int32_t* deferred_ltm_ids,        // [batch_tokens, deferred_stride] (nullable)
    const int32_t* deferred_ltm_counts,     // [batch_tokens] (nullable)
    int32_t deferred_stride,
    int32_t batch_tokens,
    int32_t top_m,
    int32_t n_ff,
    DeferredOutputFetchQueue* out_queue) {
    if (!topm_ids || !out_queue || batch_tokens <= 0 || top_m <= 0 || n_ff <= 0) {
        return false;
    }

    int32_t max_len = top_m;
    std::vector<std::vector<int32_t>> tok_ids(static_cast<size_t>(batch_tokens));
    std::vector<std::vector<float>>   tok_ah(static_cast<size_t>(batch_tokens));
    int32_t total_ltm_added = 0;

    for (int32_t t = 0; t < batch_tokens; ++t) {
        auto& ids = tok_ids[static_cast<size_t>(t)];
        auto& ah  = tok_ah[static_cast<size_t>(t)];
        ids.reserve(static_cast<size_t>(top_m) + 16u);
        ah.reserve(static_cast<size_t>(top_m) + 16u);

        for (int32_t m = 0; m < top_m; ++m) {
            const int32_t u = topm_ids[static_cast<size_t>(t) * top_m + m];
            if (u < 0 || u >= n_ff) return false;
            ids.push_back(u);
            ah.push_back(topm_ahat ? topm_ahat[static_cast<size_t>(t) * top_m + m] : 0.0f);
        }

        if (deferred_ltm_ids && deferred_ltm_counts && deferred_stride > 0) {
            const int32_t cnt = std::min(deferred_ltm_counts[t], deferred_stride);
            for (int32_t k = 0; k < cnt; ++k) {
                const int32_t raw_u = deferred_ltm_ids[static_cast<size_t>(t) * deferred_stride + k];
                if (raw_u < 0) continue;
                const int32_t u = raw_u % n_ff;
                bool dup = false;
                for (int32_t existing : ids) {
                    if (existing == u) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    ids.push_back(u);
                    ah.push_back(1.0f);
                    ++total_ltm_added;
                }
            }
        }
        if (static_cast<int32_t>(ids.size()) > max_len) {
            max_len = static_cast<int32_t>(ids.size());
        }
    }

    out_queue->batch_tokens = batch_tokens;
    out_queue->slots_per_token = max_len;
    out_queue->merged_ids.assign(static_cast<size_t>(batch_tokens) * max_len, 0);
    out_queue->merged_ahat.assign(static_cast<size_t>(batch_tokens) * max_len, 0.0f);
    out_queue->per_token_counts.resize(static_cast<size_t>(batch_tokens));
    out_queue->deferred_ltm_added_total = total_ltm_added;

    for (int32_t t = 0; t < batch_tokens; ++t) {
        const auto& ids = tok_ids[static_cast<size_t>(t)];
        const auto& ah  = tok_ah[static_cast<size_t>(t)];
        out_queue->per_token_counts[static_cast<size_t>(t)] = static_cast<int32_t>(ids.size());
        for (int32_t j = 0; j < max_len; ++j) {
            const size_t dst = static_cast<size_t>(t) * max_len + j;
            if (j < static_cast<int32_t>(ids.size())) {
                out_queue->merged_ids[dst]  = ids[static_cast<size_t>(j)];
                out_queue->merged_ahat[dst] = ah[static_cast<size_t>(j)];
            } else {
                out_queue->merged_ids[dst]  = ids[0];
                out_queue->merged_ahat[dst] = 0.0f;
            }
        }
    }
    return true;
}

}  // namespace coord_ssd
}  // namespace kimi_v7
