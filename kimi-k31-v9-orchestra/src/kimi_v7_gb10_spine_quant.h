#pragma once
// ============================================================================
// [STRICTLY INTERNAL — DO NOT PUBLISH]
// KISNnoichigeki V7 — DGX Spark (NVIDIA GB10 `sm_121a`, 128 GB Unified Memory,
// 273 GB/s, 24 MB L2) Opt-In Spine Compression (`BF16->INT8-g128` &
// `MXFP8->NVFP4-b16`), Protection Whitelist & Zero-Swap Memory Budget Planner
// ============================================================================
// 責務 (Responsibility):
//   - 既存のディスク上 `spine/` パックを一切改造せず、登録時オンザフライで
//     Kimi-K3.1-Pro (2.78T) の 93 層 Spine (現状 65.0 GiB) を GB10 単体 128 GB
//     統合メモリへ最適収容・帯域 2 倍化するための 2 段階オプトイン量子化を提供する:
//       * Option A (`--spine-bf16-as-int8`): BF16 2D 行列 -> `INT8-g128`
//         (2.00 B/elem -> 1.031 B/elem, 22.7 GiB -> ~11.7 GiB, -11.0 GiB 節約)
//       * Option B (`--spine-mxfp8-as-nvfp4`): MXFP8 block-32 E8M0 行列 ->
//         2 段階スケール `NVFP4 block-16` (E2M1 0.5 B + FP8 E4M3fn 1/16 B +
//         行単位 FP32 `row_scale2`, 1.031 B/elem -> 0.563 B/elem,
//         41.2 GiB -> ~22.5 GiB, -18.7 GiB 節約)
//   - 実 Kimi MXFP8 の極小 E8M0 スケール (`s_e8m0 = 98..108`, 2^-29 .. 2^-19) でも
//     アンダーフローを一切起こさない行単位 2 段階スケール (`row_scale2 = row_amax / (6*448)`)
//     のホスト量子化・復号・独立 FP64 地上真値参照を提供する。
//   - 精度劣化しやすい層 (`L0`, `L92`, `kv_b_proj`, `router gate`, 任意で
//     `q_a_proj`/`kv_a_proj`/`o_proj`) を元精度で保護するホワイトリスト判定を提供する。
//   - GB10 128 GB 統合メモリで **Swap = 0 B** を厳守する安全メモリ予算算出器
//     (`min_free_mib = 12288` = 12 GiB OS 余白) を提供する。
//
// 所有権・同期・失敗条件 (Ownership / Sync / Failure Invariants):
//   - 本ヘッダは純粋 C++17 ホスト/デバイス共有コードであり、GPU メモリ所有権を持たない。
//   - `in_dim` は `INT8-g128` で 128 の倍数、`NVFP4-b16` で 32 の倍数（MXFP8 ブロック長 32 整合）
//     であることを必須前提とし、違反時は `false` を返して出力バッファを不完全なままにしない。
//   - 新規ランタイム経路はすべて既定 OFF（オプトイン）で既存の 10-GPU Orchestra 経路に影響しない。
//
// ここでは扱わないこと (Out of Scope):
//   - CUDA カーネル起動・Unified Zero-Copy 割当 (`test_kimi_v7_gb10_spine_quant_gpu.cu`
//     および将来の `kimi_v7_fast_engine.cu` 結合パッチが担当)。
//   - `publish/` 向け公開コード。
// ============================================================================

#include "kimi_v7_nvfp4_format.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace kimi_v7 {
namespace gb10_spine {

// ---- モデル・ハードウェア定数（単位付き） ----
constexpr int32_t kGb10SpineInt8GroupSize      = 128;      // 既存 `kimi_int8_g128_linear_kernel` 整合
constexpr int32_t kGb10SpineMxfp8GroupSize     = 32;       // OCP MXFP8 E8M0 グループ長
constexpr int32_t kGb10SpineNvfp4BlockSize     = 16;       // OCP NVFP4 E2M1 ブロック長
constexpr float   kGb10Nvfp4MaxFp4Val          = 6.0f;     // FP4 E2M1 最大表現値
constexpr float   kGb10Nvfp4MaxFp8Val          = 448.0f;   // OCP FP8 E4M3fn 最大有限値 (0x7E)
constexpr float   kGb10MinScaleEps             = 1e-30f;

// GB10 (`sm_121a`) ハードウェア特性・安全既定値（単位付き）
constexpr double  kGb10NominalMemGib           = 128.0;    // 物理 LPDDR5X 容量 (GB)
constexpr double  kGb10UsableLinuxMemGib       = 119.7;    // Linux カーネル実利用可能 RAM 目安 (GiB)
constexpr double  kGb10PeakMemBwGbps           = 273.0;    // LPDDR5X ピーク帯域 (GB/s)
constexpr int32_t kGb10L2CacheMib              = 24;       // GB10 L2 キャッシュ総容量 (MiB)
constexpr int32_t kGb10DefaultL2PinMib         = 16;       // 既定 L2 永続化上限 (persistingL2Max=18 MiB 未満)
constexpr int32_t kGb10DefaultMinFreeMib       = 12288;    // Swap=0 厳守用 OS 安全余白 (12 GiB)

// Kimi-K3.1-Pro (2.78T) 93 層 Spine 実測構成定数 (GiB)
constexpr double  kKimiSpineMxfp8Gib           = 41.2;     // 759 本 MXFP8 行列
constexpr double  kKimiSpineBf16Gib            = 22.7;     // 564 本 BF16 2D 行列 (kv_b_proj 含む)
constexpr double  kKimiSpineKvbProjBf16Gib     = 0.5625;   // 24 DSA 層 x 24 MiB (`kv_b_proj`)
constexpr double  kKimiSpineLmHeadInt8Gib      = 1.13;     // INT8-g128 lm_head
constexpr double  kKimiKdaDsaStateGib          = 1.05;     // KDA 69 層 S/conv + DSA 24 層圧縮 KV
constexpr double  kKimiDsparkAndMiscGib        = 1.50;     // DSpark ドラフト + 作業領域 + CUDA コンテキスト
constexpr double  kKimiSq2ExpertFootprintMib   = 8.86;     // 1 SQ2 エキスパート概算サイズ (MiB)

// ---- ソース重み種別 & 量子化ターゲット種別 ----
enum SpineSrcKind : uint8_t {
    kSpineSrcBf16  = 0u,
    kSpineSrcMxfp8 = 1u,
    kSpineSrcInt8  = 2u,
    kSpineSrcF32   = 3u,
};

enum SpineQuantTarget : uint8_t {
    kSpineTargetKeepNative = 0u,
    kSpineTargetInt8G128   = 1u,
    kSpineTargetNvfp4B16   = 2u,
};

// ---- オプトイン GB10 Spine 圧縮・保護ポリシー (すべて既定 OFF) ----
struct Gb10SpineQuantPolicy {
    bool enable_bf16_as_int8      = false;  // Option A (`--spine-bf16-as-int8`)
    bool enable_mxfp8_as_nvfp4    = false;  // Option B (`--spine-mxfp8-as-nvfp4`)
    bool protect_layer0           = true;   // L0 初期特徴層を元精度保護
    bool protect_final_layer      = true;   // L92 最終層を元精度保護
    bool protect_kv_b_proj        = true;   // DSA 吸収 `kv_b_proj` を BF16 保護
    bool protect_q_a_kv_a_o_proj  = true;   // 注意機構の高感度射影 (`q_a_proj`, `kv_a_proj`, `o_proj`) 保護
    bool protect_router_gate      = true;   // MoE ルータ `gate` を常時保護
};

// ---- GB10 統合メモリ・ゼロコピー・L2 永続化設定 (オプトイン) ----
struct Gb10UnifiedMemConfig {
    bool    enable_unified_zero_copy = false;                  // `--gb10-unified-zero-copy`
    int32_t l2_pin_mib               = kGb10DefaultL2PinMib;   // `--gb10-l2-pin-mib 16`
    int32_t min_free_mib             = kGb10DefaultMinFreeMib; // Swap=0 厳守フロア (12,288 MiB)
};

// 既定プリセット工場関数
static inline Gb10SpineQuantPolicy make_gb10_policy_option_a_safe() {
    Gb10SpineQuantPolicy p{};
    p.enable_bf16_as_int8 = true;
    p.enable_mxfp8_as_nvfp4 = false;
    return p;
}

static inline Gb10SpineQuantPolicy make_gb10_policy_option_b_balanced() {
    Gb10SpineQuantPolicy p{};
    p.enable_bf16_as_int8 = true;
    p.enable_mxfp8_as_nvfp4 = true;
    p.protect_q_a_kv_a_o_proj = true;
    return p;
}

static inline Gb10SpineQuantPolicy make_gb10_policy_option_b_max_speed() {
    Gb10SpineQuantPolicy p{};
    p.enable_bf16_as_int8 = true;
    p.enable_mxfp8_as_nvfp4 = true;
    p.protect_q_a_kv_a_o_proj = false;
    return p;
}

// ============================================================================
// 保護ホワイトリスト判定 (登録時に各 Spine 行列のターゲット形式を厳密決定)
// ============================================================================
static inline bool name_contains(const std::string& haystack, const char* needle) {
    return haystack.find(needle) != std::string::npos;
}

static inline SpineQuantTarget decide_gb10_spine_matrix_target(
    int32_t layer_idx,
    const std::string& tensor_name,
    SpineSrcKind src_kind,
    const Gb10SpineQuantPolicy& policy,
    const char** out_reason = nullptr) {
    auto ret = [&](SpineQuantTarget t, const char* r) {
        if (out_reason) *out_reason = r;
        return t;
    };

    if (policy.protect_router_gate &&
        (name_contains(tensor_name, ".mlp.gate.") ||
         name_contains(tensor_name, "router") ||
         tensor_name == "gate.weight")) {
        return ret(kSpineTargetKeepNative, "protected_router_gate");
    }
    if (policy.protect_layer0 && layer_idx == 0) {
        return ret(kSpineTargetKeepNative, "protected_layer0");
    }
    if (policy.protect_final_layer && layer_idx == 92) {
        return ret(kSpineTargetKeepNative, "protected_layer92");
    }
    if (policy.protect_kv_b_proj && name_contains(tensor_name, "kv_b_proj")) {
        return ret(kSpineTargetKeepNative, "protected_kv_b_proj");
    }
    if (policy.protect_q_a_kv_a_o_proj &&
        (name_contains(tensor_name, "q_a_proj") ||
         name_contains(tensor_name, "kv_a_proj") ||
         name_contains(tensor_name, "o_proj"))) {
        return ret(kSpineTargetKeepNative, "protected_attn_sensitive_proj");
    }

    if (src_kind == kSpineSrcBf16 && policy.enable_bf16_as_int8) {
        return ret(kSpineTargetInt8G128, "opt_a_bf16_to_int8_g128");
    }
    if (src_kind == kSpineSrcMxfp8 && policy.enable_mxfp8_as_nvfp4) {
        return ret(kSpineTargetNvfp4B16, "opt_b_mxfp8_to_nvfp4_b16");
    }
    return ret(kSpineTargetKeepNative, "native_default");
}

// ============================================================================
// 低レベル数値変換・エンコードヘルパ (CPU / CUDA 共通)
// ============================================================================
KIMI_V7_HD static inline float bf16_u16_to_f32_portable(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
#ifdef __CUDA_ARCH__
    f = __uint_as_float(u);
#else
    std::memcpy(&f, &u, sizeof(float));
#endif
    return f;
}

static inline uint16_t f32_to_bf16_u16_rne(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    // IEEE-754 Round-to-Nearest-Even to BF16
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

KIMI_V7_HD static inline float decode_mxfp8_e8m0_portable(uint8_t b) {
    if (b == 255u) return 0.0f;
    if (b == 0u) return ldexpf(1.0f, -127);
    const uint32_t bits = static_cast<uint32_t>(b) << 23;
#ifdef __CUDA_ARCH__
    return __uint_as_float(bits);
#else
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
#endif
}

// 非負有限 OCP FP8 E4M3fn 127 値 (0x00..0x7E) の L1 常駐 LUT を初回のみ構築する。
// 量子化 1 ブロック毎に `ldexpf` を 9 回呼ぶボトルネックをゼロ化し、完全ビット同一の最近傍符号化を高速化する。
static inline const float* get_pos_fp8_e4m3fn_lut_127() {
    static const struct PosFp8Lut127 {
        float vals[127];
        PosFp8Lut127() {
            for (int32_t i = 0; i < 127; ++i) {
                vals[i] = decode_nvfp4_fp8_e4m3fn(static_cast<uint8_t>(i));
            }
        }
    } kLut;
    return kLut.vals;
}

// 非負 FP32 スケールを最近傍の有限 OCP FP8 E4M3fn バイト (`0x00..0x7E`) へ量子化
// (`0x7F` NaN は絶対に生成しない)
static inline uint8_t encode_pos_fp8_e4m3fn_nearest(float val) {
    if (!(val > 0.0f)) return 0x00u;
    if (val >= kGb10Nvfp4MaxFp8Val) return 0x7Eu;  // 448.0f

    // 127 個の非負有限 FP8 E4M3fn LUT (508 B・L1 常駐) から二分探索で厳密最近傍を選択
    const float* lut = get_pos_fp8_e4m3fn_lut_127();
    uint8_t lo = 0u;
    uint8_t hi = 0x7Eu;
    while (lo < hi) {
        const uint8_t mid = static_cast<uint8_t>((static_cast<uint32_t>(lo) + hi) >> 1);
        if (lut[mid] < val) {
            lo = static_cast<uint8_t>(mid + 1u);
        } else {
            hi = mid;
        }
    }
    if (lo == 0u) return 0u;
    const float v_hi = lut[lo];
    const float v_lo = lut[lo - 1u];
    return (std::fabs(v_hi - val) < std::fabs(val - v_lo)) ? lo : static_cast<uint8_t>(lo - 1u);
}

// 1 要素を最近傍の OCP FP4 E2M1 4-bit コード (`0..15`) へ量子化
// E2M1 正の大きさ: {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
// 中点しきい値:    {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0}
static inline uint8_t encode_fp4_e2m1_nearest(float v) {
    const uint8_t sign_bit = (v < 0.0f) ? 8u : 0u;
    const float a = std::fabs(v);
    uint8_t mag = 0u;
    if      (a < 0.25f) mag = 0u;  // 0.0
    else if (a < 0.75f) mag = 1u;  // 0.5
    else if (a < 1.25f) mag = 2u;  // 1.0
    else if (a < 1.75f) mag = 3u;  // 1.5
    else if (a < 2.50f) mag = 4u;  // 2.0
    else if (a < 3.50f) mag = 5u;  // 3.0
    else if (a < 5.00f) mag = 6u;  // 4.0
    else                mag = 7u;  // 6.0
    return static_cast<uint8_t>(sign_bit | mag);
}

// ============================================================================
// Option A: `BF16 -> INT8-g128` 登録時量子化ホスト表現 & 参照評価
//   - `w_i8`:         [out_dim, in_dim] int8_t (既存 `kimi_int8_g128_linear_kernel` 互換!)
//   - `scales_g128`:  [out_dim, in_dim / 128] FP32 グループスケール
//   - `row_max_scale`:[out_dim] FP32 行最大スケール (WMMA FP16 アンダーフロー回避用)
// ============================================================================
struct Gb10SpineInt8G128Host {
    int32_t out_dim = 0;
    int32_t in_dim = 0;
    int32_t num_groups = 0;
    std::vector<int8_t> w_i8;
    std::vector<float>  scales_g128;
    std::vector<float>  row_max_scale;

    size_t total_bytes() const {
        return w_i8.size() * sizeof(int8_t)
             + scales_g128.size() * sizeof(float)
             + row_max_scale.size() * sizeof(float);
    }
};

static inline bool quantize_bf16_to_int8_g128(
    const uint16_t* w_bf16,
    int32_t out_dim,
    int32_t in_dim,
    Gb10SpineInt8G128Host* out_q) {
    if (!w_bf16 || !out_q || out_dim <= 0 || in_dim <= 0 ||
        (in_dim % kGb10SpineInt8GroupSize) != 0) {
        return false;
    }
    const int32_t n_groups = in_dim / kGb10SpineInt8GroupSize;
    out_q->out_dim = out_dim;
    out_q->in_dim = in_dim;
    out_q->num_groups = n_groups;
    out_q->w_i8.resize(static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim));
    out_q->scales_g128.resize(static_cast<size_t>(out_dim) * static_cast<size_t>(n_groups));
    out_q->row_max_scale.resize(static_cast<size_t>(out_dim));

#if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
#endif
    for (int32_t r = 0; r < out_dim; ++r) {
        const uint16_t* src_row = w_bf16 + static_cast<size_t>(r) * in_dim;
        int8_t* dst_row = out_q->w_i8.data() + static_cast<size_t>(r) * in_dim;
        float* sc_row = out_q->scales_g128.data() + static_cast<size_t>(r) * n_groups;
        float r_max_s = 0.0f;

        for (int32_t g = 0; g < n_groups; ++g) {
            const int32_t base = g * kGb10SpineInt8GroupSize;
            float g_amax = 0.0f;
            float vals[kGb10SpineInt8GroupSize];
            for (int32_t i = 0; i < kGb10SpineInt8GroupSize; ++i) {
                const float v = bf16_u16_to_f32_portable(src_row[base + i]);
                vals[i] = v;
                g_amax = std::max(g_amax, std::fabs(v));
            }
            const float sc = (g_amax > 0.0f) ? (g_amax / 127.0f) : 0.0f;
            sc_row[g] = sc;
            r_max_s = std::max(r_max_s, sc);
            const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            for (int32_t i = 0; i < kGb10SpineInt8GroupSize; ++i) {
                int32_t qi = static_cast<int32_t>(std::lrintf(vals[i] * inv_sc));
                qi = std::max(-127, std::min(127, qi));
                dst_row[base + i] = static_cast<int8_t>(qi);
            }
        }
        out_q->row_max_scale[static_cast<size_t>(r)] = r_max_s;
    }
    return true;
}

static inline void eval_bf16_cpu_fp64_ref(
    const float* x_in,
    const uint16_t* w_bf16,
    int32_t n_tok,
    int32_t out_dim,
    int32_t in_dim,
    double* y_out_f64) {
    for (int32_t t = 0; t < n_tok; ++t) {
        const float* x_t = x_in + static_cast<size_t>(t) * in_dim;
        double* y_t = y_out_f64 + static_cast<size_t>(t) * out_dim;
        for (int32_t r = 0; r < out_dim; ++r) {
            const uint16_t* w_r = w_bf16 + static_cast<size_t>(r) * in_dim;
            double s = 0.0;
            for (int32_t c = 0; c < in_dim; ++c) {
                s += static_cast<double>(x_t[c]) * static_cast<double>(bf16_u16_to_f32_portable(w_r[c]));
            }
            y_t[r] = s;
        }
    }
}

static inline void eval_int8_g128_cpu_fp64_ref(
    const float* x_in,
    const Gb10SpineInt8G128Host& q,
    int32_t n_tok,
    double* y_out_f64) {
    for (int32_t t = 0; t < n_tok; ++t) {
        const float* x_t = x_in + static_cast<size_t>(t) * q.in_dim;
        double* y_t = y_out_f64 + static_cast<size_t>(t) * q.out_dim;
        for (int32_t r = 0; r < q.out_dim; ++r) {
            const int8_t* w_r = q.w_i8.data() + static_cast<size_t>(r) * q.in_dim;
            const float* sc_r = q.scales_g128.data() + static_cast<size_t>(r) * q.num_groups;
            double sum = 0.0;
            for (int32_t g = 0; g < q.num_groups; ++g) {
                const int32_t base = g * kGb10SpineInt8GroupSize;
                double gs = 0.0;
                for (int32_t i = 0; i < kGb10SpineInt8GroupSize; ++i) {
                    gs += static_cast<double>(x_t[base + i]) * static_cast<double>(w_r[base + i]);
                }
                sum += gs * static_cast<double>(sc_r[g]);
            }
            y_t[r] = sum;
        }
    }
}

// ============================================================================
// Option B: `MXFP8 (block-32 E8M0) -> NVFP4 (block-16 E2M1 + FP8 E4M3fn + FP32 row_scale2)`
//   - 行単位 2 段階スケール (`row_scale2 = row_amax / (6 * 448)`) により、
//     実 Kimi MXFP8 の極小 E8M0 (`s_e8m0 = 98..108`, ~1e-9..1e-6) でも FP8/FP16 アンダーフロー完全ゼロ!
//   - メモリ消費: `0.563 B/elem` (MXFP8 `1.031 B/elem` 比 1.83x 削減、GB10 273 GB/s 実効帯域 1.83x 化!)
// ============================================================================
struct Gb10SpineNvfp4Host {
    int32_t out_dim = 0;
    int32_t in_dim = 0;
    int32_t nib_bytes_per_row = 0;  // in_dim / 2
    int32_t num_blocks = 0;         // in_dim / 16
    std::vector<uint8_t> w_nibbles; // [out_dim, in_dim / 2] (low nibble=even col, high nibble=odd col)
    std::vector<uint8_t> sc_fp8;    // [out_dim, in_dim / 16] OCP FP8 E4M3fn (0x00..0x7E)
    std::vector<float>   row_scale2;// [out_dim] FP32 2nd-level scale

    size_t total_bytes() const {
        return w_nibbles.size() * sizeof(uint8_t)
             + sc_fp8.size() * sizeof(uint8_t)
             + row_scale2.size() * sizeof(float);
    }
};

static inline bool quantize_mxfp8_to_nvfp4_b16(
    const uint8_t* w_fp8,           // [out_dim, in_dim] OCP FP8 E4M3fn
    const uint8_t* s_e8m0,          // [out_dim, in_dim / 32] E8M0
    int32_t out_dim,
    int32_t in_dim,
    Gb10SpineNvfp4Host* out_q) {
    if (!w_fp8 || !s_e8m0 || !out_q || out_dim <= 0 || in_dim <= 0 ||
        (in_dim % kGb10SpineMxfp8GroupSize) != 0) {
        return false;
    }
    const int32_t mxfp8_groups = in_dim / kGb10SpineMxfp8GroupSize;
    const int32_t nib_row = in_dim / 2;
    const int32_t n_blks  = in_dim / kGb10SpineNvfp4BlockSize;

    out_q->out_dim = out_dim;
    out_q->in_dim = in_dim;
    out_q->nib_bytes_per_row = nib_row;
    out_q->num_blocks = n_blks;
    out_q->w_nibbles.resize(static_cast<size_t>(out_dim) * static_cast<size_t>(nib_row));
    out_q->sc_fp8.resize(static_cast<size_t>(out_dim) * static_cast<size_t>(n_blks));
    out_q->row_scale2.resize(static_cast<size_t>(out_dim));

    float fp8_lut[256];
    for (int i = 0; i < 256; ++i) fp8_lut[i] = decode_nvfp4_fp8_e4m3fn(static_cast<uint8_t>(i));

    // OpenMP 並列実行前に L1 LUT を 1 回だけ初期化してスレッド競合を防ぐ
    (void)get_pos_fp8_e4m3fn_lut_127();

#if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
#endif
    for (int32_t r = 0; r < out_dim; ++r) {
        thread_local std::vector<float> row_f32;
        if (row_f32.size() < static_cast<size_t>(in_dim)) {
            row_f32.resize(static_cast<size_t>(in_dim));
        }
        const uint8_t* src_w = w_fp8  + static_cast<size_t>(r) * in_dim;
        const uint8_t* src_s = s_e8m0 + static_cast<size_t>(r) * mxfp8_groups;

        // 1) 行全体を FP32 復元しつつ row_amax を取得
        float row_amax = 0.0f;
        for (int32_t g = 0; g < mxfp8_groups; ++g) {
            const float gs = decode_mxfp8_e8m0_portable(src_s[g]);
            const int32_t base = g * kGb10SpineMxfp8GroupSize;
            for (int32_t i = 0; i < kGb10SpineMxfp8GroupSize; ++i) {
                const float v = fp8_lut[src_w[base + i]] * gs;
                row_f32[static_cast<size_t>(base + i)] = v;
                row_amax = std::max(row_amax, std::fabs(v));
            }
        }

        // 2) 2 段階スケール row_scale2 = row_amax / (6 * 448) -> 全ブロックが FP8 [0..448] へ完全収容!
        const float r_s2 = (row_amax > 0.0f)
            ? (row_amax / (kGb10Nvfp4MaxFp4Val * kGb10Nvfp4MaxFp8Val))
            : 0.0f;
        out_q->row_scale2[static_cast<size_t>(r)] = r_s2;

        uint8_t* dst_nib = out_q->w_nibbles.data() + static_cast<size_t>(r) * nib_row;
        uint8_t* dst_sc  = out_q->sc_fp8.data()    + static_cast<size_t>(r) * n_blks;

        for (int32_t b = 0; b < n_blks; ++b) {
            const int32_t base = b * kGb10SpineNvfp4BlockSize;
            float blk_amax = 0.0f;
            for (int32_t i = 0; i < kGb10SpineNvfp4BlockSize; ++i) {
                blk_amax = std::max(blk_amax, std::fabs(row_f32[static_cast<size_t>(base + i)]));
            }
            uint8_t sc_byte = 0u;
            float inv_eff = 0.0f;
            if (r_s2 > 0.0f && blk_amax > 0.0f) {
                const float raw_fp8_sc = blk_amax / (kGb10Nvfp4MaxFp4Val * r_s2);
                sc_byte = encode_pos_fp8_e4m3fn_nearest(raw_fp8_sc);
                const float sc_eff = fp8_lut[sc_byte] * r_s2;
                if (sc_eff > 0.0f) inv_eff = 1.0f / sc_eff;
            }
            dst_sc[b] = sc_byte;

            for (int32_t j = 0; j < 8; ++j) {
                const uint8_t lo = encode_fp4_e2m1_nearest(row_f32[static_cast<size_t>(base + 2 * j + 0)] * inv_eff);
                const uint8_t hi = encode_fp4_e2m1_nearest(row_f32[static_cast<size_t>(base + 2 * j + 1)] * inv_eff);
                dst_nib[b * 8 + j] = static_cast<uint8_t>((hi << 4) | (lo & 0x0Fu));
            }
        }
    }
    return true;
}

static inline void eval_mxfp8_cpu_fp64_ref(
    const float* x_in,
    const uint8_t* w_fp8,
    const uint8_t* s_e8m0,
    int32_t n_tok,
    int32_t out_dim,
    int32_t in_dim,
    double* y_out_f64) {
    double fp8_lut[256];
    for (int i = 0; i < 256; ++i) fp8_lut[i] = static_cast<double>(decode_nvfp4_fp8_e4m3fn(static_cast<uint8_t>(i)));
    const int32_t n_groups = in_dim / kGb10SpineMxfp8GroupSize;

    for (int32_t t = 0; t < n_tok; ++t) {
        const float* x_t = x_in + static_cast<size_t>(t) * in_dim;
        double* y_t = y_out_f64 + static_cast<size_t>(t) * out_dim;
        for (int32_t r = 0; r < out_dim; ++r) {
            const uint8_t* w_r = w_fp8  + static_cast<size_t>(r) * in_dim;
            const uint8_t* s_r = s_e8m0 + static_cast<size_t>(r) * n_groups;
            double sum = 0.0;
            for (int32_t g = 0; g < n_groups; ++g) {
                const double gs = static_cast<double>(decode_mxfp8_e8m0_portable(s_r[g]));
                const int32_t base = g * kGb10SpineMxfp8GroupSize;
                double d = 0.0;
                for (int32_t i = 0; i < kGb10SpineMxfp8GroupSize; ++i) {
                    d += static_cast<double>(x_t[base + i]) * fp8_lut[w_r[base + i]];
                }
                sum += d * gs;
            }
            y_t[r] = sum;
        }
    }
}

static inline void eval_nvfp4_b16_cpu_fp64_ref(
    const float* x_in,
    const Gb10SpineNvfp4Host& q,
    int32_t n_tok,
    double* y_out_f64) {
    double fp8_lut[256];
    for (int i = 0; i < 256; ++i) fp8_lut[i] = static_cast<double>(decode_nvfp4_fp8_e4m3fn(static_cast<uint8_t>(i)));

    for (int32_t t = 0; t < n_tok; ++t) {
        const float* x_t = x_in + static_cast<size_t>(t) * q.in_dim;
        double* y_t = y_out_f64 + static_cast<size_t>(t) * q.out_dim;
        for (int32_t r = 0; r < q.out_dim; ++r) {
            const uint8_t* nib_r = q.w_nibbles.data() + static_cast<size_t>(r) * q.nib_bytes_per_row;
            const uint8_t* sc_r  = q.sc_fp8.data()    + static_cast<size_t>(r) * q.num_blocks;
            double sum = 0.0;
            for (int32_t b = 0; b < q.num_blocks; ++b) {
                const double sc = fp8_lut[sc_r[b]];
                const int32_t base = b * kGb10SpineNvfp4BlockSize;
                double d = 0.0;
                for (int32_t j = 0; j < 8; ++j) {
                    const uint8_t p = nib_r[b * 8 + j];
                    d += static_cast<double>(x_t[base + 2 * j + 0]) * static_cast<double>(decode_nvfp4_e2m1(p & 0x0F));
                    d += static_cast<double>(x_t[base + 2 * j + 1]) * static_cast<double>(decode_nvfp4_e2m1(p >> 4));
                }
                sum += d * sc;
            }
            y_t[r] = sum * static_cast<double>(q.row_scale2[static_cast<size_t>(r)]);
        }
    }
}

// ============================================================================
// GB10 128 GB Unified Memory Budget & Analytical Roofline Model
//   ※ 注意: `est_*` は 273 GB/s 理論ルーフライン見積であり、実機計測値と厳密に区別すること!
// ============================================================================
struct Gb10MemoryBudgetReport {
    double usable_ram_gib          = kGb10UsableLinuxMemGib;
    double os_min_free_gib         = 0.0;
    double spine_mxfp8_part_gib    = 0.0;
    double spine_bf16_part_gib     = 0.0;
    double spine_lm_head_gib       = kKimiSpineLmHeadInt8Gib;
    double spine_total_gib         = 0.0;
    double kda_dsa_state_gib       = kKimiKdaDsaStateGib;
    double dspark_misc_gib         = kKimiDsparkAndMiscGib;
    double moe_sq2_budget_gib      = 0.0;
    int32_t resident_sq2_experts   = 0;
    double avg_sq2_per_layer       = 0.0;
    bool   fits_zero_swap          = false;
    // 理論ルーフライン見積 (実測ではないことを明示)
    double est_spine_bw_floor_ms   = 0.0;  // Spine 93 層 全読込の 273 GB/s 理論下限 (ms)
    double est_spine_80pct_bw_ms   = 0.0;  // 80% 帯域効率 (~218 GB/s) 時の Spine 1 ステップ (ms)
};

static inline Gb10MemoryBudgetReport compute_gb10_memory_budget(
    const Gb10SpineQuantPolicy& policy,
    const Gb10UnifiedMemConfig& mem_cfg) {
    Gb10MemoryBudgetReport r{};
    r.os_min_free_gib = static_cast<double>(mem_cfg.min_free_mib) / 1024.0;

    // 保護対象比率の保守的見積:
    //   - L0+L92 保護 = 2/93 (~2.15%)
    //   - `q_a_proj/kv_a_proj/o_proj` 保護 = MXFP8 の約 12%
    const double layer_prot_frac = (policy.protect_layer0 ? (1.0 / 93.0) : 0.0)
                                 + (policy.protect_final_layer ? (1.0 / 93.0) : 0.0);
    const double mxfp8_prot_frac = std::min(1.0, layer_prot_frac + (policy.protect_q_a_kv_a_o_proj ? 0.12 : 0.0));
    const double bf16_non_kvb_gib = kKimiSpineBf16Gib - kKimiSpineKvbProjBf16Gib;

    // Option A: BF16 -> INT8-g128 (圧縮比 1.03125 / 2.0 = 0.515625)
    if (policy.enable_bf16_as_int8) {
        const double prot_bf16 = (policy.protect_kv_b_proj ? kKimiSpineKvbProjBf16Gib : 0.0)
                               + bf16_non_kvb_gib * layer_prot_frac;
        const double quant_bf16 = kKimiSpineBf16Gib - prot_bf16;
        r.spine_bf16_part_gib = prot_bf16 + quant_bf16 * (1.03125 / 2.0);
    } else {
        r.spine_bf16_part_gib = kKimiSpineBf16Gib;
    }

    // Option B: MXFP8 -> NVFP4-b16 (圧縮比 0.56306 / 1.03125 = 0.5460)
    if (policy.enable_mxfp8_as_nvfp4) {
        const double prot_mx = kKimiSpineMxfp8Gib * mxfp8_prot_frac;
        const double quant_mx = kKimiSpineMxfp8Gib - prot_mx;
        r.spine_mxfp8_part_gib = prot_mx + quant_mx * (0.56306 / 1.03125);
    } else {
        r.spine_mxfp8_part_gib = kKimiSpineMxfp8Gib;
    }

    r.spine_total_gib = r.spine_mxfp8_part_gib + r.spine_bf16_part_gib + r.spine_lm_head_gib;
    const double fixed_gib = r.spine_total_gib + r.kda_dsa_state_gib + r.dspark_misc_gib + r.os_min_free_gib;
    r.moe_sq2_budget_gib = std::max(0.0, r.usable_ram_gib - fixed_gib);
    r.fits_zero_swap = (r.usable_ram_gib > fixed_gib);
    r.resident_sq2_experts = static_cast<int32_t>((r.moe_sq2_budget_gib * 1024.0) / kKimiSq2ExpertFootprintMib);
    r.avg_sq2_per_layer = static_cast<double>(r.resident_sq2_experts) / 92.0;

    // 273 GB/s (10^9 B/s) 理論ルーフライン下限 (GiB -> GB = * 1.073741824)
    const double spine_gb = r.spine_total_gib * 1.073741824;
    r.est_spine_bw_floor_ms = (spine_gb / kGb10PeakMemBwGbps) * 1000.0;
    r.est_spine_80pct_bw_ms = (spine_gb / (kGb10PeakMemBwGbps * 0.80)) * 1000.0;
    return r;
}

}  // namespace gb10_spine
}  // namespace kimi_v7
