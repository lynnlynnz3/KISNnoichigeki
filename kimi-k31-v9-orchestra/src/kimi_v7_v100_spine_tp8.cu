// ============================================================================
// [STRICTLY INTERNAL — DO NOT PUBLISH]
// KISNnoichigeki V7 — Wave V4: 8xV100 Full-Mesh Spine Tensor Parallelism (TP8)
// Implementation (`libkimi_v7_v100_spine_tp8.so`)
// ============================================================================
// 責務 (Responsibility):
//   - 8x Tesla V100-SXM2-16GB (`sm_70`, 合計 7.2 TB/s HBM2 + 56/56 Full-Mesh P2P)
//     上で Kimi-K3.1-Pro (2.78T) 全 93 層 Spine を 1/8 TP 並列実行する。
//   - NCCL ゼロ・ダブルバッファ 2-Phase `FP16 Posted Push AllReduce` (固定昇順 `0..N-1`)
//     により、全 GPU 上の複製活性化 (`d_h`, `d_prefix_sum`, `d_resi_stack`) を
//     ビット単位完全一致 (`g0 == g1 == ... == g7`, `0 bit diffs`) に保つ。
//   - `TileK=128` および `TileK=64` (例: `routed_expert_up_proj [7168, 448]`) 両対応の
//     FP16 LUT + 決定論的 Split-K (`atomicAdd` ゼロ) `WMMA 16x16x16` カーネルを内蔵し、
//     V100 80 SM の実効帯域を最大限に引き出す。
//   - Cross-Layer `attn_res_mix + rms_norm` を各 GPU 上の 1 融合カーネルで実行し、
//     層間のホスト `h` 往復および CPU 63.7 ms オーバーヘッドを完全撤廃する。
//   - MoE 92 層の Pre-MoE 出力 (`gate`/`routed_down`) D2H を専用 `copy_stream` へ分離し、
//     `compute_stream` で 1/8 TP `shared_experts` を 10-GPU MoE の裏で完全並列実行する。
//
// 所有権・同期・失敗条件 (Ownership / Sync / Failure Invariants):
//   - すべての GPU デバイス配列・ピン留めホスト配列・CUDA ストリーム／イベントは
//     `KimiTp8Engine` が単独所有し `kimi_tp8_destroy` で確実に全解放する。
//   - 全 GPU 確保および重み登録時は `vfree >= need_bytes + min_free_after_alloc_bytes` を
//     厳格検査し、空き不足時は部分確保をロールバックして安全エラー (`nullptr` / `-1`) を返す。
//   - `kimi_tp8_create` は全 `N * (N - 1)` ペアの P2P 接続を検証・有効化し、1 ペアでも
//     P2P 不可の場合は安全に失敗 (`nullptr`) する (N=1 単体参照モード時は P2P 不要)。
//
// ここでは扱わないこと (Out of Scope):
//   - 既存 `kimi_v7_fast_engine.cu` / `kimi_v7_moe_runtime.cu` / `:18450` サーバへの変更。
//   - `publish/KISNnoichigeki/` 向け公開コード。
// ============================================================================

#include "kimi_v7_v100_spine_tp8.h"
#include "kimi_v7_gb10_spine_quant.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#if defined(_OPENMP)
#include <omp.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

namespace {

// ---- 内部定数（単位付き） ----
constexpr size_t  kBytesPerMib              = 1024ULL * 1024ULL;
constexpr int32_t kMxfp8GroupSize           = 32;
constexpr int32_t kInt8GroupSize            = 128;
constexpr int32_t kNvfp4BlockSize           = 16;
constexpr int32_t kKdaConvStateFrames       = kTp8KdaConvKernel - 1;  // 3
constexpr int32_t kKdaConvNumStreams        = 3;                      // q, k, v
constexpr int32_t kMaxVerifySnapshotTok     = kKimiTreeMaxNodes;      // 16
constexpr int32_t kArDoubleBufSlots         = 2;
constexpr int32_t kElementwiseThreads       = 256;
constexpr int32_t kResMixThreads            = 256;
constexpr int32_t kLinearWarpsPerCta        = 8;
constexpr int32_t kLinearThreadsPerCta      = 256;
constexpr int32_t kLinearTileTokens         = 8;
constexpr float   kRmsNormEps               = 1e-5f;
constexpr float   kLayerNormEps             = 1e-6f;
constexpr float   kSituBetaGate             = 4.0f;
constexpr float   kSituBetaUp               = 25.0f;
constexpr float   kSigmoidClipVal           = 40.0f;
constexpr float   kIdxWeightsInvSqrtDim     = 1.0f / 64.0f;  // 1 / sqrt(32 * 128)
constexpr float   kMlaKqScale               = 1.0f / 13.856406460551018f; // 1 / sqrt(192)
constexpr int32_t kDsaKvbQabsGridX          = 4;   // 512 / 128 threads
constexpr int32_t kDsaKvbVoutGridX          = 16;  // 128 / 8 warps
constexpr int32_t kTopPageAggLayers         = 4;   // L83/L87/L91/L92

// WMMA 16x16x16 + Deterministic Split-K 定数 (`sm_70` V100 / `sm_86` 3090 共通)
constexpr int32_t kWmmaM                    = 16;
constexpr int32_t kWmmaN                    = 16;
constexpr int32_t kWmmaK                    = 16;
constexpr int32_t kWmmaWarpsPerCta          = 4;
constexpr int32_t kWmmaCtaThreads           = kWmmaWarpsPerCta * 32;  // 128
constexpr int32_t kWmmaTileN64              = kWmmaWarpsPerCta * kWmmaN; // 64 rows/CTA
constexpr int32_t kWmmaTileK64              = 64;
constexpr int32_t kWmmaSmemLdm64            = 72;   // 64 + 8 padding (16B aligned, bank-conflict free)
constexpr int32_t kWmmaTileK128             = 128;
constexpr int32_t kWmmaSmemLdm128           = 136;  // 128 + 8 padding (16B aligned)
constexpr int32_t kWmmaMxfp8TargetExp       = 132;  // max_fp8(448) * 2^(132-127) = 14336 < 65504
constexpr int32_t kWmmaMxfp8ShiftClamp      = 64;
constexpr int32_t kSplitKTargetCtas         = 384;  // V100 80 SM に対し 4.8 waves 確保
constexpr int32_t kSplitKMax                = 16;   // 狭幅 1/8 射影 (gate 112, down 448) でも 100%+ 稼働
constexpr int32_t kSplitKMinInDim           = 448;  // routed_up [7168, 448] でも Split-K 有効化
constexpr int32_t kSplitKMaxGridN           = 256;
constexpr size_t  kSplitKBufFloats          = 2ULL * 1024ULL * 1024ULL; // 8 MiB / GPU

// オプトイン T=1 高帯域 GEMV (`KIMI_V7_SPINE_FAST_GEMV=1`, 既定 OFF) および
// オプトイン BF16 Posted Push AllReduce (`KIMI_V7_TP8_ALLREDUCE_BF16=1`, 既定 OFF) 定数 (単位付き)
constexpr const char* kEnvTp8SpineFastGemvT1   = "KIMI_V7_SPINE_FAST_GEMV";
constexpr const char* kEnvTp8AllReduceBf16     = "KIMI_V7_TP8_ALLREDUCE_BF16";
// オプトイン TP2 高速化 (既定 OFF: CODING_RULES 準拠):
//   - KIMI_V7_KDA_REG_STATE=1: 256スレッド/CTA で KDA 状態 64 float/thread をレジスタ常駐化 (最大64x VRAM削減)
//   - KIMI_V7_TP2_FAST_AR=1:   2-GPU NVLink 専用 1ホップ P2P AllReduce (6->4カーネル, rank0+rank1 厳密固定順)
//   - KIMI_V7_SPINE_SPLITK_TARGET: Split-K 目標 CTA 数の上書き (既定 384, 0 で Split-K 無効化)
constexpr const char* kEnvTp8KdaRegState       = "KIMI_V7_KDA_REG_STATE";
constexpr const char* kEnvTp2FastAllReduce     = "KIMI_V7_TP2_FAST_AR";
constexpr const char* kEnvTp8SplitKTarget      = "KIMI_V7_SPINE_SPLITK_TARGET";
constexpr const char* kEnvTp8SpineV7Turbo      = "KIMI_V7_SPINE_V7_TURBO";
constexpr int32_t     kTp8V7TurboOooStreamsBit = 8; // bit 3: 3-stream OOO 独立射影並列 (opt-in, 既定 OFF)
constexpr int32_t kDsaKvbWideTileTokens        = 16;  // V7 Turbo: T<=16 の kvb_qabs/vout を1パス読込化 [tokens]
constexpr int32_t kKdaReg256Threads            = 256;
constexpr int32_t kKdaRegRowsPerThread         = kTp8KdaHeadDim / 2; // 64 float/thread -> ZERO spill on sm_70/sm_86
constexpr int32_t kFastGemvT1WarpsPerCta       = 8;
constexpr int32_t kFastGemvT1ThreadsPerCta     = kFastGemvT1WarpsPerCta * 32;  // 256 threads/CTA
constexpr int32_t kFastGemvT1RowsPerCta        = kFastGemvT1WarpsPerCta;       // 8 出力行/CTA (INT8/MXFP8/BF16/FP32)
constexpr int32_t kFastGemvT1QWarpsPerCta      = 4;                            // NVFP4: 4 warps = 128 threads/CTA
constexpr int32_t kFastGemvT1QThreadsPerCta    = kFastGemvT1QWarpsPerCta * 32; // 128 threads/CTA
constexpr int32_t kFastGemvT1QRowsPerWarp      = 2;                            // NVFP4: 2 出力行/warp (活性 float4 共有)
constexpr int32_t kFastGemvT1QRowsPerCta       = kFastGemvT1QWarpsPerCta * kFastGemvT1QRowsPerWarp; // 8 出力行/CTA
constexpr int32_t kFastGemvT1SplitKMax         = 8;                            // T=1 決定論的 Split-K 最大分割数
constexpr int32_t kFastGemvT1SplitKMinWaves    = 4;                            // grid_n >= sm_count * 4 で単一パス飽和
constexpr int32_t kFastGemvT1SplitKTargetWaves = 6;                            // 小 out_dim 時の目標 SM 波数
constexpr int32_t kFastGemvT1Nvfp4TileK        = 256;                          // 32 lanes x 8 elems (128 B 連続 uint32)
constexpr int32_t kFastGemvT1Mxfp8TileK        = 256;                          // 32 lanes x 8 FP8 (256 B 連続 uint2)
constexpr int32_t kFastGemvT1Int8TileK         = 128;                          // 32 lanes x 4 INT8 (128 B 連続 char4)
constexpr int32_t kFastGemvT1Bf16TileK         = 256;                          // 32 lanes x 8 BF16 (512 B 連続 uint4)
constexpr int32_t kFastGemvT1F32TileK          = 128;                          // 32 lanes x 4 FP32 (512 B 連続 float4)

// 作業バッファサイズ上限 (1 GPU あたり)
constexpr int32_t kMaxScratchActCols        = 24576; // L0 dense / DSA q_full / shared_experts 等に十分
constexpr int32_t kMaxKdaFaDim              = 1024;  // f_a_proj 128 or 512..1024 対応
constexpr int32_t kMaxPreLogitsColsPerGpu   = 1024;  // gate 896 (TP1) / 112 (TP8)
constexpr int32_t kMaxPreLatentColsPerGpu   = 4096;  // latent 3584 (TP1) / 448 (TP8)
constexpr size_t  kInitMiscHeadroomBytes    = 32ULL * kBytesPerMib;

// 層番号 -> DSA スロット (0..23) / KDA スロット (0..68) 写像
static inline int32_t layer_to_dsa_slot(int32_t layer_idx) {
    if (layer_idx == 92) return 23;
    if (layer_idx >= 3 && layer_idx <= 91 && ((layer_idx + 1) % 4 == 0)) {
        return (layer_idx + 1) / 4 - 1;
    }
    return -1;
}

static inline int32_t layer_to_kda_slot(int32_t layer_idx) {
    if (layer_idx < 0 || layer_idx >= kTp8NumLayersTotal) return -1;
    if (layer_to_dsa_slot(layer_idx) >= 0) return -1;
    int32_t slot = 0;
    for (int32_t l = 0; l < layer_idx; ++l) {
        if (layer_to_dsa_slot(l) < 0) ++slot;
    }
    return slot;
}

static inline int32_t layer_to_aux_slot(int32_t layer_idx) {
    for (int32_t i = 0; i < kKimiDsparkAuxLayerCount; ++i) {
        if (kKimiDsparkAuxLayerIds[i] == layer_idx) return i;
    }
    return -1;
}

// ---- デバイス FP8 / E8M0 / BF16 復号ヘルパ ----
__host__ __device__ static inline float decode_fp8_e4m3fn(uint8_t b) {
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const int exp = (b >> 3) & 0x0F;
    const int mant = b & 0x07;
    if (exp == 0) return sign * (static_cast<float>(mant) * 0.125f) * 0.015625f;
    if (exp == 15 && mant == 7) return 0.0f;
    return sign * ldexpf(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
}

__device__ __forceinline__ float decode_fp8_e4m3fn_fast(uint8_t b) {
    const uint32_t mag = static_cast<uint32_t>(b & 0x7Fu);
    const uint32_t sgn = static_cast<uint32_t>(b & 0x80u) << 24;
    if (mag == 0x7Fu) return 0.0f;
    if (mag < 8u) {
        const uint32_t bits = __float_as_uint(static_cast<float>(mag) * 0.001953125f) | sgn;
        return __uint_as_float(bits);
    }
    return __uint_as_float(sgn | ((mag << 20) + (120u << 23)));
}

__device__ __forceinline__ float decode_e8m0_fast(uint8_t b) {
    if (b == 255u) return 0.0f;
    if (b == 0u) return ldexpf(1.0f, -127);
    return __uint_as_float(static_cast<uint32_t>(b) << 23);
}

__device__ __forceinline__ float decode_e8m0_scaled_fast(uint8_t b, int32_t shift) {
    if (b == 255u) return 0.0f;
    if (b == 0u) return ldexpf(1.0f, -127 + shift);
    const int32_t biased = static_cast<int32_t>(b) + shift;
    if (biased <= 0) return 0.0f;
    return __uint_as_float(static_cast<uint32_t>(biased) << 23);
}

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

// IEEE-754 Round-to-Nearest-Even FP32 -> BF16 (Volta sm_70 ソフトウェア完結、指数飽和ゼロ!)
__device__ __forceinline__ uint16_t f32_to_bf16_rn(float f) {
    const uint32_t bits = __float_as_uint(f);
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | (((bits & 0x007FFFFFu) != 0u) ? 0x0040u : 0u));
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_rn(float a, float b) {
    return static_cast<uint32_t>(f32_to_bf16_rn(a)) |
           (static_cast<uint32_t>(f32_to_bf16_rn(b)) << 16);
}

__device__ __forceinline__ void unpack_16_fp8_lut_half2(
    uint4 packed,
    half2 sc2,
    const half* __restrict__ s_fp8_h,
    half* __restrict__ dst_16_halfs) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    half2* dst2 = reinterpret_cast<half2*>(dst_16_halfs);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t u = words[i];
        const half h0 = s_fp8_h[(u >>  0) & 0xFFu];
        const half h1 = s_fp8_h[(u >>  8) & 0xFFu];
        const half h2 = s_fp8_h[(u >> 16) & 0xFFu];
        const half h3 = s_fp8_h[(u >> 24) & 0xFFu];
        dst2[i * 2 + 0] = __hmul2(__halves2half2(h0, h1), sc2);
        dst2[i * 2 + 1] = __hmul2(__halves2half2(h2, h3), sc2);
    }
#else
    (void)packed; (void)sc2; (void)s_fp8_h; (void)dst_16_halfs;
#endif
}

__device__ __forceinline__ void unpack_8_bf16_to_smem_half2(
    uint4 packed,
    half* dst_8_halfs) {
    half2* dst2 = reinterpret_cast<half2*>(dst_8_halfs);
    dst2[0] = __floats2half2_rn(bf16_u16_to_f32(static_cast<uint16_t>(packed.x & 0xFFFFu)),
                                bf16_u16_to_f32(static_cast<uint16_t>(packed.x >> 16)));
    dst2[1] = __floats2half2_rn(bf16_u16_to_f32(static_cast<uint16_t>(packed.y & 0xFFFFu)),
                                bf16_u16_to_f32(static_cast<uint16_t>(packed.y >> 16)));
    dst2[2] = __floats2half2_rn(bf16_u16_to_f32(static_cast<uint16_t>(packed.z & 0xFFFFu)),
                                bf16_u16_to_f32(static_cast<uint16_t>(packed.z >> 16)));
    dst2[3] = __floats2half2_rn(bf16_u16_to_f32(static_cast<uint16_t>(packed.w & 0xFFFFu)),
                                bf16_u16_to_f32(static_cast<uint16_t>(packed.w >> 16)));
}

// ============================================================================
// 1. 2-Phase Posted Push AllReduce (ZERO NCCL, ZERO PCIe Reads, 0 bit diffs!)
//    - 既定 (`kTp8AllReduceModeF32=0`): 完全無損失 FP32 (`float4` = 16B Posted Write)。
//      実 Kimi 93 層の巨大外れ値チャネルや 8-GPU 列分割部分和の桁落ち (cancellation)・
//      FP16 飽和 (65504) / アンダーフロー (<6e-5) を完全に排除し、全 GPU ビット一致を保証する。
//    - 任意 (`kTp8AllReduceModeF16=1`): 省帯域 FP16 (`uint4` = 8-half Posted Write)。
//    Phase 1: ローカル FP32 部分和を全ピア inbox へ Posted Write
//    Phase 2: ローカル inbox[0..N-1] を固定昇順で FP32 縮約 -> 全ピア out へ Posted Write
//    Phase 3: 各 GPU でローカル out を読み込み `dst = add_base ? (base + ar) : ar` を反映
// ============================================================================
struct Tp8PeerTableU4 {
    uint4*  ptrs[kTp8MaxGpus];
    int32_t n_peers;
};

__global__ void kernel_tp8_scatter_push_f32(
    const float* __restrict__ d_partial_f32,
    Tp8PeerTableU4 inbox_peers,
    int32_t my_rank,
    int32_t total_f4,
    int32_t inbox_row_stride_u4) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    if (idx >= total_f4) return;

    int32_t dst_peer = inbox_peers.n_peers - 1;
    int32_t dst_beg = 0;
    for (int32_t p = 0; p < inbox_peers.n_peers - 1; ++p) {
        const int32_t p_end = ((p + 1) * total_f4) / inbox_peers.n_peers;
        if (idx < p_end) {
            dst_peer = p;
            break;
        }
        dst_beg = p_end;
    }
    const int32_t local_f4 = idx - dst_beg;
    const uint4 raw = reinterpret_cast<const uint4*>(d_partial_f32)[idx];
    inbox_peers.ptrs[dst_peer][static_cast<size_t>(my_rank) * static_cast<size_t>(inbox_row_stride_u4) + local_f4] = raw;
}

__global__ void kernel_tp8_reduce_gather_push_f32(
    const uint4* __restrict__ d_local_inbox,
    Tp8PeerTableU4 out_peers,
    int32_t slice_beg_f4,
    int32_t slice_len_f4,
    int32_t inbox_row_stride_u4) {
    const int32_t local_f4 = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    if (local_f4 >= slice_len_f4) return;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    // 固定昇順 (0..N-1) で FP32 厳密累算: 全 GPU へ同一ビット列を配布し 0 bit diffs を保証
    for (int32_t src = 0; src < out_peers.n_peers; ++src) {
        const uint4 raw = d_local_inbox[static_cast<size_t>(src) * static_cast<size_t>(inbox_row_stride_u4) + local_f4];
        s0 += __uint_as_float(raw.x);
        s1 += __uint_as_float(raw.y);
        s2 += __uint_as_float(raw.z);
        s3 += __uint_as_float(raw.w);
    }
    uint4 out_u4;
    out_u4.x = __float_as_uint(s0);
    out_u4.y = __float_as_uint(s1);
    out_u4.z = __float_as_uint(s2);
    out_u4.w = __float_as_uint(s3);
    const int32_t global_f4 = slice_beg_f4 + local_f4;
    for (int32_t dst = 0; dst < out_peers.n_peers; ++dst) {
        out_peers.ptrs[dst][global_f4] = out_u4;
    }
}

__global__ void kernel_tp8_apply_f32_allreduce_residual(
    const uint4* __restrict__ d_out_f32,
    const float* base_in,   // add_base!=0 時のみ使用 (dst と同一可のため __restrict__ なし)
    float* dst_out,
    int32_t total_f4,
    int32_t add_base) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    if (idx >= total_f4) return;
    const uint4 raw = d_out_f32[idx];
    float4 v = make_float4(
        __uint_as_float(raw.x), __uint_as_float(raw.y), __uint_as_float(raw.z), __uint_as_float(raw.w));
    if (add_base != 0) {
        const float4 bv = reinterpret_cast<const float4*>(base_in)[idx];
        v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
    }
    reinterpret_cast<float4*>(dst_out)[idx] = v;
}

__global__ void kernel_tp8_scatter_push_f16(
    const float* __restrict__ d_partial_f32,
    Tp8PeerTableU4 inbox_peers,
    int32_t my_rank,
    int32_t total_u4,
    int32_t inbox_row_stride_u4) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    if (idx >= total_u4) return;

    int32_t dst_peer = inbox_peers.n_peers - 1;
    int32_t dst_beg = 0;
    for (int32_t p = 0; p < inbox_peers.n_peers - 1; ++p) {
        const int32_t p_end = ((p + 1) * total_u4) / inbox_peers.n_peers;
        if (idx < p_end) {
            dst_peer = p;
            break;
        }
        dst_beg = p_end;
    }
    const int32_t local_u4 = idx - dst_beg;

    const float4 a = reinterpret_cast<const float4*>(d_partial_f32)[idx * 2 + 0];
    const float4 b = reinterpret_cast<const float4*>(d_partial_f32)[idx * 2 + 1];
    const half2 h0 = __floats2half2_rn(a.x, a.y);
    const half2 h1 = __floats2half2_rn(a.z, a.w);
    const half2 h2 = __floats2half2_rn(b.x, b.y);
    const half2 h3 = __floats2half2_rn(b.z, b.w);

    uint4 packed;
    packed.x = *reinterpret_cast<const uint32_t*>(&h0);
    packed.y = *reinterpret_cast<const uint32_t*>(&h1);
    packed.z = *reinterpret_cast<const uint32_t*>(&h2);
    packed.w = *reinterpret_cast<const uint32_t*>(&h3);

    inbox_peers.ptrs[dst_peer][static_cast<size_t>(my_rank) * static_cast<size_t>(inbox_row_stride_u4) + local_u4] = packed;
}

__global__ void kernel_tp8_reduce_gather_push_f16(
    const uint4* __restrict__ d_local_inbox,
    Tp8PeerTableU4 out_f16_peers,
    int32_t slice_beg_u4,
    int32_t slice_len_u4,
    int32_t inbox_row_stride_u4) {
    const int32_t local_u4 = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    if (local_u4 >= slice_len_u4) return;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    for (int32_t src = 0; src < out_f16_peers.n_peers; ++src) {
        const uint4 raw = d_local_inbox[static_cast<size_t>(src) * static_cast<size_t>(inbox_row_stride_u4) + local_u4];
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));
        s0 += f0.x; s1 += f0.y;
        s2 += f1.x; s3 += f1.y;
        s4 += f2.x; s5 += f2.y;
        s6 += f3.x; s7 += f3.y;
    }

    const half2 o0 = __floats2half2_rn(s0, s1);
    const half2 o1 = __floats2half2_rn(s2, s3);
    const half2 o2 = __floats2half2_rn(s4, s5);
    const half2 o3 = __floats2half2_rn(s6, s7);
    uint4 out_h8;
    out_h8.x = *reinterpret_cast<const uint32_t*>(&o0);
    out_h8.y = *reinterpret_cast<const uint32_t*>(&o1);
    out_h8.z = *reinterpret_cast<const uint32_t*>(&o2);
    out_h8.w = *reinterpret_cast<const uint32_t*>(&o3);

    const int32_t global_u4 = slice_beg_u4 + local_u4;
    for (int32_t dst = 0; dst < out_f16_peers.n_peers; ++dst) {
        out_f16_peers.ptrs[dst][global_u4] = out_h8;
    }
}

__global__ void kernel_tp8_apply_f16_residual(
    const uint4* __restrict__ d_out_f16,
    const float* base_in,   // add_base!=0 時のみ使用 (dst と同一可のため __restrict__ なし)
    float* dst_out,
    int32_t total_u4,
    int32_t add_base) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    if (idx >= total_u4) return;
    const uint4 raw = d_out_f16[idx];
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));

    float4 a = make_float4(f0.x, f0.y, f1.x, f1.y);
    float4 b = make_float4(f2.x, f2.y, f3.x, f3.y);
    if (add_base != 0) {
        const float4 ba = reinterpret_cast<const float4*>(base_in)[idx * 2 + 0];
        const float4 bb = reinterpret_cast<const float4*>(base_in)[idx * 2 + 1];
        a.x += ba.x; a.y += ba.y; a.z += ba.z; a.w += ba.w;
        b.x += bb.x; b.y += bb.y; b.z += bb.z; b.w += bb.w;
    }
    reinterpret_cast<float4*>(dst_out)[idx * 2 + 0] = a;
    reinterpret_cast<float4*>(dst_out)[idx * 2 + 1] = b;
}

// オプトイン BF16 Posted Push AllReduce (2x 省帯域かつ FP32 指数域 ±3.4e38 維持、固定昇順縮約で 0 bit diffs!)
__global__ void kernel_tp8_scatter_push_bf16(
    const float* __restrict__ d_partial_f32,
    Tp8PeerTableU4 inbox_peers,
    int32_t my_rank,
    int32_t total_u4,
    int32_t inbox_row_stride_u4) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    if (idx >= total_u4) return;

    int32_t dst_peer = inbox_peers.n_peers - 1;
    int32_t dst_beg = 0;
    for (int32_t p = 0; p < inbox_peers.n_peers - 1; ++p) {
        const int32_t p_end = ((p + 1) * total_u4) / inbox_peers.n_peers;
        if (idx < p_end) {
            dst_peer = p;
            break;
        }
        dst_beg = p_end;
    }
    const int32_t local_u4 = idx - dst_beg;
    const float4 a = reinterpret_cast<const float4*>(d_partial_f32)[idx * 2 + 0];
    const float4 b = reinterpret_cast<const float4*>(d_partial_f32)[idx * 2 + 1];
    uint4 packed;
    packed.x = f32x2_to_bf16x2_rn(a.x, a.y);
    packed.y = f32x2_to_bf16x2_rn(a.z, a.w);
    packed.z = f32x2_to_bf16x2_rn(b.x, b.y);
    packed.w = f32x2_to_bf16x2_rn(b.z, b.w);
    inbox_peers.ptrs[dst_peer][static_cast<size_t>(my_rank) * static_cast<size_t>(inbox_row_stride_u4) + local_u4] = packed;
}

__global__ void kernel_tp8_reduce_gather_push_bf16(
    const uint4* __restrict__ d_local_inbox,
    Tp8PeerTableU4 out_bf16_peers,
    int32_t slice_beg_u4,
    int32_t slice_len_u4,
    int32_t inbox_row_stride_u4) {
    const int32_t local_u4 = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    if (local_u4 >= slice_len_u4) return;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    for (int32_t src = 0; src < out_bf16_peers.n_peers; ++src) {
        const uint4 raw = d_local_inbox[static_cast<size_t>(src) * static_cast<size_t>(inbox_row_stride_u4) + local_u4];
        s0 += bf16_u16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
        s1 += bf16_u16_to_f32(static_cast<uint16_t>(raw.x >> 16));
        s2 += bf16_u16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
        s3 += bf16_u16_to_f32(static_cast<uint16_t>(raw.y >> 16));
        s4 += bf16_u16_to_f32(static_cast<uint16_t>(raw.z & 0xFFFFu));
        s5 += bf16_u16_to_f32(static_cast<uint16_t>(raw.z >> 16));
        s6 += bf16_u16_to_f32(static_cast<uint16_t>(raw.w & 0xFFFFu));
        s7 += bf16_u16_to_f32(static_cast<uint16_t>(raw.w >> 16));
    }

    uint4 out_b8;
    out_b8.x = f32x2_to_bf16x2_rn(s0, s1);
    out_b8.y = f32x2_to_bf16x2_rn(s2, s3);
    out_b8.z = f32x2_to_bf16x2_rn(s4, s5);
    out_b8.w = f32x2_to_bf16x2_rn(s6, s7);

    const int32_t global_u4 = slice_beg_u4 + local_u4;
    for (int32_t dst = 0; dst < out_bf16_peers.n_peers; ++dst) {
        out_bf16_peers.ptrs[dst][global_u4] = out_b8;
    }
}

__global__ void kernel_tp8_apply_bf16_residual(
    const uint4* __restrict__ d_out_bf16,
    const float* base_in,   // add_base!=0 時のみ使用
    float* dst_out,
    int32_t total_u4,
    int32_t add_base) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    if (idx >= total_u4) return;
    const uint4 raw = d_out_bf16[idx];
    float4 a = make_float4(
        bf16_u16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu)),
        bf16_u16_to_f32(static_cast<uint16_t>(raw.x >> 16)),
        bf16_u16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu)),
        bf16_u16_to_f32(static_cast<uint16_t>(raw.y >> 16)));
    float4 b = make_float4(
        bf16_u16_to_f32(static_cast<uint16_t>(raw.z & 0xFFFFu)),
        bf16_u16_to_f32(static_cast<uint16_t>(raw.z >> 16)),
        bf16_u16_to_f32(static_cast<uint16_t>(raw.w & 0xFFFFu)),
        bf16_u16_to_f32(static_cast<uint16_t>(raw.w >> 16)));
    if (add_base != 0) {
        const float4 ba = reinterpret_cast<const float4*>(base_in)[idx * 2 + 0];
        const float4 bb = reinterpret_cast<const float4*>(base_in)[idx * 2 + 1];
        a.x += ba.x; a.y += ba.y; a.z += ba.z; a.w += ba.w;
        b.x += bb.x; b.y += bb.y; b.z += bb.z; b.w += bb.w;
    }
    reinterpret_cast<float4*>(dst_out)[idx * 2 + 0] = a;
    reinterpret_cast<float4*>(dst_out)[idx * 2 + 1] = b;
}

__global__ void kernel_tp8_apply_f32_residual(
    const float* __restrict__ d_part,
    const float* base_in,
    float* dst_out,
    size_t n_elems,
    int32_t add_base) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    dst_out[i] = (add_base != 0) ? (base_in[i] + d_part[i]) : d_part[i];
}

// ============================================================================
// Opt-in TP2 (n_gpus == 2) 1-Hop Direct NVLink AllReduce Kernels
//   Phase 1: GPU g pushes its entire d_part linearly to peer (1-g) d_inbox_f16.
//   Phase 2: GPU g sums local d_part + local d_inbox_f16 in fixed rank0 + rank1
//            order (bitwise identical across both GPUs!) and writes dst_out.
// ============================================================================
__global__ void kernel_tp2_direct_push_f32(
    const float* __restrict__ d_part_f32,
    uint4* __restrict__ peer_inbox_u4,
    int32_t total_u4) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    if (idx >= total_u4) return;
    peer_inbox_u4[idx] = reinterpret_cast<const uint4*>(d_part_f32)[idx];
}

__global__ void kernel_tp2_direct_reduce_residual_f32(
    const float* __restrict__ d_local_f32,
    const uint4* __restrict__ d_peer_inbox_u4,
    const float* __restrict__ base_in,
    float* __restrict__ dst_out,
    int32_t my_rank,
    int32_t total_u4,
    int32_t add_base) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    if (idx >= total_u4) return;
    const float4 loc = reinterpret_cast<const float4*>(d_local_f32)[idx];
    const float4 pr  = reinterpret_cast<const float4*>(d_peer_inbox_u4)[idx];
    // 固定加算順 (rank0 + rank1) で GPU 0 / GPU 1 のビット一致を保証
    float4 sum;
    if (my_rank == 0) {
        sum = make_float4(loc.x + pr.x, loc.y + pr.y, loc.z + pr.z, loc.w + pr.w);
    } else {
        sum = make_float4(pr.x + loc.x, pr.y + loc.y, pr.z + loc.z, pr.w + loc.w);
    }
    if (add_base != 0) {
        const float4 b = reinterpret_cast<const float4*>(base_in)[idx];
        sum.x += b.x; sum.y += b.y; sum.z += b.z; sum.w += b.w;
    }
    reinterpret_cast<float4*>(dst_out)[idx] = sum;
}

__global__ void kernel_tp2_direct_push_bf16(
    const float* __restrict__ d_part_f32,
    uint4* __restrict__ peer_inbox_u4,
    int32_t total_u4) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    if (idx >= total_u4) return;
    const float4 a = reinterpret_cast<const float4*>(d_part_f32)[idx * 2 + 0];
    const float4 b = reinterpret_cast<const float4*>(d_part_f32)[idx * 2 + 1];
    uint4 packed;
    packed.x = f32x2_to_bf16x2_rn(a.x, a.y);
    packed.y = f32x2_to_bf16x2_rn(a.z, a.w);
    packed.z = f32x2_to_bf16x2_rn(b.x, b.y);
    packed.w = f32x2_to_bf16x2_rn(b.z, b.w);
    peer_inbox_u4[idx] = packed;
}

__global__ void kernel_tp2_direct_reduce_residual_bf16(
    const float* __restrict__ d_local_f32,
    const uint4* __restrict__ d_peer_inbox_u4,
    const float* __restrict__ base_in,
    float* __restrict__ dst_out,
    int32_t my_rank,
    int32_t total_u4,
    int32_t add_base) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    if (idx >= total_u4) return;
    // 両 GPU で完全に同じ BF16 丸め・同じ加算順 (rank0 + rank1) にして 0 bit divergence を保証
    const float4 la_raw = reinterpret_cast<const float4*>(d_local_f32)[idx * 2 + 0];
    const float4 lb_raw = reinterpret_cast<const float4*>(d_local_f32)[idx * 2 + 1];
    uint4 loc_p;
    loc_p.x = f32x2_to_bf16x2_rn(la_raw.x, la_raw.y);
    loc_p.y = f32x2_to_bf16x2_rn(la_raw.z, la_raw.w);
    loc_p.z = f32x2_to_bf16x2_rn(lb_raw.x, lb_raw.y);
    loc_p.w = f32x2_to_bf16x2_rn(lb_raw.z, lb_raw.w);
    const uint4 pr_p = d_peer_inbox_u4[idx];
    const uint4 r0 = (my_rank == 0) ? loc_p : pr_p;
    const uint4 r1 = (my_rank == 0) ? pr_p  : loc_p;
    float4 a = make_float4(
        bf16_u16_to_f32(static_cast<uint16_t>(r0.x & 0xFFFFu)) + bf16_u16_to_f32(static_cast<uint16_t>(r1.x & 0xFFFFu)),
        bf16_u16_to_f32(static_cast<uint16_t>(r0.x >> 16))     + bf16_u16_to_f32(static_cast<uint16_t>(r1.x >> 16)),
        bf16_u16_to_f32(static_cast<uint16_t>(r0.y & 0xFFFFu)) + bf16_u16_to_f32(static_cast<uint16_t>(r1.y & 0xFFFFu)),
        bf16_u16_to_f32(static_cast<uint16_t>(r0.y >> 16))     + bf16_u16_to_f32(static_cast<uint16_t>(r1.y >> 16)));
    float4 b = make_float4(
        bf16_u16_to_f32(static_cast<uint16_t>(r0.z & 0xFFFFu)) + bf16_u16_to_f32(static_cast<uint16_t>(r1.z & 0xFFFFu)),
        bf16_u16_to_f32(static_cast<uint16_t>(r0.z >> 16))     + bf16_u16_to_f32(static_cast<uint16_t>(r1.z >> 16)),
        bf16_u16_to_f32(static_cast<uint16_t>(r0.w & 0xFFFFu)) + bf16_u16_to_f32(static_cast<uint16_t>(r1.w & 0xFFFFu)),
        bf16_u16_to_f32(static_cast<uint16_t>(r0.w >> 16))     + bf16_u16_to_f32(static_cast<uint16_t>(r1.w >> 16)));
    if (add_base != 0) {
        const float4 ba = reinterpret_cast<const float4*>(base_in)[idx * 2 + 0];
        const float4 bb = reinterpret_cast<const float4*>(base_in)[idx * 2 + 1];
        a.x += ba.x; a.y += ba.y; a.z += ba.z; a.w += ba.w;
        b.x += bb.x; b.y += bb.y; b.z += bb.z; b.w += bb.w;
    }
    reinterpret_cast<float4*>(dst_out)[idx * 2 + 0] = a;
    reinterpret_cast<float4*>(dst_out)[idx * 2 + 1] = b;
}

// ============================================================================
// 2. GPU Fused Cross-Layer `attn_res_mix` + `rms_norm` Kernel (全 93 層 CPU 63.7ms -> ~2ms!)
//    - Grid = n_tok, Block = 256 threads.
//    - `n_resi == 0`: `d_cur = rms_norm(d_prefix_sum, post_norm_w)` のみ実行。
//    - `n_resi > 0`: `vt = [d_resi_stack[0..n_resi-1], d_prefix_sum]` に対して
//      `score[s] = (vt[s] . (res_norm_w * res_proj_w)) * rsqrt(mean(vt[s]^2) + eps)` を
//      softmax 合成し、直後に `rms_norm(..., post_norm_w)` を 1 カーネル内で完結させる。
// ============================================================================
__global__ void kernel_tp8_attn_res_mix_rms(
    const float* __restrict__ d_prefix_sum,    // [n_tok, 7168]
    const float* __restrict__ d_resi_stack,    // [kTp8MaxResiStackSlots, kTp8MaxStepTokens, 7168]
    int32_t n_resi,
    const float* __restrict__ res_norm_w,      // [7168] (n_resi>0 時のみ参照)
    const float* __restrict__ res_proj_w,      // [7168] (n_resi>0 時のみ参照)
    const float* __restrict__ post_norm_w,     // [7168]
    float* __restrict__ d_cur_out,             // [n_tok, 7168]
    int32_t n_tok) {
    __shared__ float s_dot[kResMixThreads];
    __shared__ float s_sq[kResMixThreads];
    __shared__ float s_prob[kTp8MaxResiStackSlots + 1];

    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tok) return;
    const int tid = static_cast<int>(threadIdx.x);
    constexpr float kInvHidden = 1.0f / static_cast<float>(kTp8HiddenDim);
    const size_t slot_stride = static_cast<size_t>(kTp8MaxStepTokens) * static_cast<size_t>(kTp8HiddenDim);
    const float* x_cur = d_prefix_sum + static_cast<size_t>(t) * kTp8HiddenDim;
    float* y_out = d_cur_out + static_cast<size_t>(t) * kTp8HiddenDim;

    if (n_resi <= 0) {
        float sq = 0.0f;
        for (int d = tid; d < kTp8HiddenDim; d += kResMixThreads) {
            const float v = x_cur[d];
            sq = fmaf(v, v, sq);
        }
        s_sq[tid] = sq;
        __syncthreads();
        for (int st = kResMixThreads >> 1; st > 0; st >>= 1) {
            if (tid < st) s_sq[tid] += s_sq[tid + st];
            __syncthreads();
        }
        const float inv_rms = rsqrtf(s_sq[0] * kInvHidden + kRmsNormEps);
        for (int d = tid; d < kTp8HiddenDim; d += kResMixThreads) {
            y_out[d] = x_cur[d] * inv_rms * post_norm_w[d];
        }
        return;
    }

    const int n_cand = n_resi + 1;
    // Pass 1: 各候補 s = 0..n_resi のスコア算出
    for (int s = 0; s < n_cand; ++s) {
        const float* v_ptr = (s < n_resi)
            ? (d_resi_stack + static_cast<size_t>(s) * slot_stride + static_cast<size_t>(t) * kTp8HiddenDim)
            : x_cur;
        float dot = 0.0f;
        float sq = 0.0f;
        for (int d = tid; d < kTp8HiddenDim; d += kResMixThreads) {
            const float v = v_ptr[d];
            const float sw = res_norm_w[d] * res_proj_w[d];
            dot = fmaf(v, sw, dot);
            sq  = fmaf(v, v, sq);
        }
        s_dot[tid] = dot;
        s_sq[tid]  = sq;
        __syncthreads();
        for (int st = kResMixThreads >> 1; st > 0; st >>= 1) {
            if (tid < st) {
                s_dot[tid] += s_dot[tid + st];
                s_sq[tid]  += s_sq[tid + st];
            }
            __syncthreads();
        }
        if (tid == 0) {
            s_prob[s] = s_dot[0] * rsqrtf(s_sq[0] * kInvHidden + kRmsNormEps);
        }
        __syncthreads();
    }

    // Softmax over s = 0..n_resi
    if (tid == 0) {
        float m = s_prob[0];
        for (int s = 1; s < n_cand; ++s) m = fmaxf(m, s_prob[s]);
        float sum_e = 0.0f;
        for (int s = 0; s < n_cand; ++s) {
            s_prob[s] = expf(s_prob[s] - m);
            sum_e += s_prob[s];
        }
        const float inv_e = 1.0f / fmaxf(sum_e, 1e-30f);
        for (int s = 0; s < n_cand; ++s) s_prob[s] *= inv_e;
    }
    __syncthreads();

    // Pass 2: 重み付き合成 + 出力 RMS 用二乗和同時計算
    float out_sq = 0.0f;
    for (int d = tid; d < kTp8HiddenDim; d += kResMixThreads) {
        float acc = s_prob[n_resi] * x_cur[d];
        for (int s = 0; s < n_resi; ++s) {
            const float* v_ptr = d_resi_stack + static_cast<size_t>(s) * slot_stride + static_cast<size_t>(t) * kTp8HiddenDim;
            acc = fmaf(s_prob[s], v_ptr[d], acc);
        }
        y_out[d] = acc;
        out_sq = fmaf(acc, acc, out_sq);
    }
    s_sq[tid] = out_sq;
    __syncthreads();
    for (int st = kResMixThreads >> 1; st > 0; st >>= 1) {
        if (tid < st) s_sq[tid] += s_sq[tid + st];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_sq[0] * kInvHidden + kRmsNormEps);
    for (int d = tid; d < kTp8HiddenDim; d += kResMixThreads) {
        y_out[d] = y_out[d] * inv_rms * post_norm_w[d];
    }
}

// ============================================================================
// 3. Linear Kernels: MXFP8 (TileK=128 + TileK=64 + SIMT), BF16 (WMMA + SIMT), F32 (SIMT)
//    + Deterministic Split-K Reduction (`atomicAdd` ゼロ)
// ============================================================================
__global__ void kernel_tp8_splitk_reduce(
    const float* __restrict__ splitk_buf,
    float* __restrict__ y_out,
    int32_t split_k,
    int32_t t_cnt,
    int32_t out_dim,
    int32_t tok_offset) {
    const int32_t total = t_cnt * out_dim;
    const int32_t idx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    if (idx >= total) return;
    const int32_t t = idx / out_dim;
    const int32_t c = idx - t * out_dim;
    const size_t stride = static_cast<size_t>(total);
    float sum = 0.0f;
    for (int32_t sk = 0; sk < split_k; ++sk) {
        sum += splitk_buf[static_cast<size_t>(sk) * stride + static_cast<size_t>(idx)];
    }
    y_out[static_cast<size_t>(tok_offset + t) * static_cast<size_t>(out_dim) + static_cast<size_t>(c)] = sum;
}

// ============================================================================
// 3B. オプトイン T=1 高帯域 Fast-GEMV カーネル群 (`KIMI_V7_SPINE_FAST_GEMV=1`, 既定 OFF)
//     - WMMA 16x パディング・共有メモリ重み展開を完全排除し、T=1 活性をコアレス共有。
//     - 小 out_dim 射影のみ決定論的 Split-K (`kernel_tp8_splitk_reduce` 共有, atomicAdd ゼロ)。
// ============================================================================
__global__ __launch_bounds__(kFastGemvT1QThreadsPerCta, 4)
void kernel_tp8_nvfp4_b16_gemv_t1_fast(
    const float* __restrict__ x_in,
    const uint8_t* __restrict__ w_nibbles,
    const uint8_t* __restrict__ sc_fp8,
    const float* __restrict__ row_scale2,
    float* __restrict__ y_out,
    int32_t out_dim,
    int32_t in_dim,
    int32_t tok_offset,
    int32_t split_k) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int row0 = static_cast<int>(blockIdx.x) * kFastGemvT1QRowsPerCta + wid * kFastGemvT1QRowsPerWarp;
    if (row0 >= out_dim) return;
    const int row1 = row0 + 1;
    const bool r1_v = (row1 < out_dim);

    const float my_fp4 = kimi_v7::decode_nvfp4_e2m1(lane & 15);
    const int32_t nib_row     = in_dim >> 1;
    const int32_t n_blks_row  = in_dim >> 4;
    const int32_t total_tiles = (in_dim + kFastGemvT1Nvfp4TileK - 1) / kFastGemvT1Nvfp4TileK;
    const int32_t sk          = static_cast<int32_t>(blockIdx.y);
    const int32_t kt_beg      = (sk * total_tiles) / split_k;
    const int32_t kt_end      = ((sk + 1) * total_tiles) / split_k;

    const float*   x_row  = x_in      + static_cast<size_t>(tok_offset) * static_cast<size_t>(in_dim);
    const uint8_t* nib_r0 = w_nibbles + static_cast<size_t>(row0) * static_cast<size_t>(nib_row);
    const uint8_t* nib_r1 = w_nibbles + static_cast<size_t>(r1_v ? row1 : row0) * static_cast<size_t>(nib_row);
    const uint8_t* sc_r0  = sc_fp8    + static_cast<size_t>(row0) * static_cast<size_t>(n_blks_row);
    const uint8_t* sc_r1  = sc_fp8    + static_cast<size_t>(r1_v ? row1 : row0) * static_cast<size_t>(n_blks_row);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    auto dot8_shfl = [&](uint32_t u, float4 x0, float4 x1) -> float {
        const float w0 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >>  0) & 0xFu));
        const float w1 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >>  4) & 0xFu));
        const float w2 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >>  8) & 0xFu));
        const float w3 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >> 12) & 0xFu));
        const float w4 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >> 16) & 0xFu));
        const float w5 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >> 20) & 0xFu));
        const float w6 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >> 24) & 0xFu));
        const float w7 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >> 28) & 0xFu));
        float d = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, w3 * x0.w)));
        return fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, d))));
    };

    for (int32_t kt = kt_beg; kt < kt_end; ++kt) {
        const int32_t elem_off = kt * kFastGemvT1Nvfp4TileK + (lane << 3);
        const bool in_k = (elem_off < in_dim);
        const size_t n_off = in_k ? static_cast<size_t>(elem_off >> 1) : 0ULL;
        const int32_t blk  = in_k ? (elem_off >> 4) : 0;
        const uint32_t u0  = in_k ? __ldg(reinterpret_cast<const uint32_t*>(nib_r0 + n_off)) : 0u;
        const uint32_t u1  = (in_k && r1_v) ? __ldg(reinterpret_cast<const uint32_t*>(nib_r1 + n_off)) : 0u;
        const float sc0    = in_k ? decode_fp8_e4m3fn_fast(__ldg(sc_r0 + blk)) : 0.0f;
        const float sc1    = (in_k && r1_v) ? decode_fp8_e4m3fn_fast(__ldg(sc_r1 + blk)) : 0.0f;
        const float4 x0    = in_k ? __ldg(reinterpret_cast<const float4*>(x_row + elem_off + 0)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 x1    = in_k ? __ldg(reinterpret_cast<const float4*>(x_row + elem_off + 4)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        acc0 = fmaf(dot8_shfl(u0, x0, x1), sc0, acc0);
        acc1 = fmaf(dot8_shfl(u1, x0, x1), sc1, acc1);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
    }
    if (lane == 0) {
        const size_t out_base = (split_k == 1)
            ? static_cast<size_t>(tok_offset) * static_cast<size_t>(out_dim)
            : static_cast<size_t>(sk) * static_cast<size_t>(out_dim);
        y_out[out_base + static_cast<size_t>(row0)] = acc0 * __ldg(row_scale2 + row0);
        if (r1_v) y_out[out_base + static_cast<size_t>(row1)] = acc1 * __ldg(row_scale2 + row1);
    }
}

__global__ __launch_bounds__(kFastGemvT1ThreadsPerCta)
void kernel_tp8_int8_g128_gemv_t1_fast(
    const float* __restrict__ x_in,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ s_f32,
    float* __restrict__ y_out,
    int32_t out_dim,
    int32_t in_dim,
    int32_t tok_offset,
    int32_t split_k) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int row  = static_cast<int>(blockIdx.x) * kFastGemvT1RowsPerCta + wid;
    if (row >= out_dim) return;

    const int32_t n_groups = in_dim >> 7;
    const int32_t sk       = static_cast<int32_t>(blockIdx.y);
    const int32_t g_beg    = (sk * n_groups) / split_k;
    const int32_t g_end    = ((sk + 1) * n_groups) / split_k;

    const float4* x_v4   = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(tok_offset) * static_cast<size_t>(in_dim));
    const char4*  w_row4 = reinterpret_cast<const char4*>(w_i8 + static_cast<size_t>(row) * static_cast<size_t>(in_dim));
    const float*  s_row  = s_f32 + static_cast<size_t>(row) * static_cast<size_t>(n_groups);

    float acc = 0.0f;
    for (int32_t g = g_beg; g < g_end; ++g) {
        const float sc = __ldg(s_row + g);
        const int32_t vec_idx = (g << 5) + lane;
        const char4 wq = __ldg(w_row4 + vec_idx);
        const float4 xv = __ldg(x_v4 + vec_idx);
        const float d = fmaf(static_cast<float>(wq.x), xv.x,
                        fmaf(static_cast<float>(wq.y), xv.y,
                        fmaf(static_cast<float>(wq.z), xv.z, static_cast<float>(wq.w) * xv.w)));
        acc = fmaf(d, sc, acc);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        const size_t out_base = (split_k == 1)
            ? static_cast<size_t>(tok_offset) * static_cast<size_t>(out_dim)
            : static_cast<size_t>(sk) * static_cast<size_t>(out_dim);
        y_out[out_base + static_cast<size_t>(row)] = acc;
    }
}

__global__ __launch_bounds__(kFastGemvT1ThreadsPerCta, 4)
void kernel_tp8_mxfp8_gemv_t1_fast(
    const float* __restrict__ x_in,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ s_e8m0,
    float* __restrict__ y_out,
    int32_t out_dim,
    int32_t in_dim,
    int32_t tok_offset,
    int32_t split_k) {
    __shared__ alignas(16) float s_fp8_f32[256];
    const int tid = static_cast<int>(threadIdx.x);
    s_fp8_f32[tid] = decode_fp8_e4m3fn_fast(static_cast<uint8_t>(tid));
    __syncthreads();

    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int row  = static_cast<int>(blockIdx.x) * kFastGemvT1RowsPerCta + wid;
    if (row >= out_dim) return;

    const int32_t n_blocks    = in_dim >> 5;
    const int32_t total_tiles = (in_dim + kFastGemvT1Mxfp8TileK - 1) / kFastGemvT1Mxfp8TileK;
    const int32_t sk          = static_cast<int32_t>(blockIdx.y);
    const int32_t kt_beg      = (sk * total_tiles) / split_k;
    const int32_t kt_end      = ((sk + 1) * total_tiles) / split_k;

    const float*   x_row = x_in   + static_cast<size_t>(tok_offset) * static_cast<size_t>(in_dim);
    const uint8_t* w_r   = w_fp8  + static_cast<size_t>(row) * static_cast<size_t>(in_dim);
    const uint8_t* s_r   = s_e8m0 + static_cast<size_t>(row) * static_cast<size_t>(n_blocks);

    float acc = 0.0f;
    for (int32_t kt = kt_beg; kt < kt_end; ++kt) {
        const int32_t elem_off = kt * kFastGemvT1Mxfp8TileK + (lane << 3);
        if (elem_off < in_dim) {
            const uint2 p = __ldg(reinterpret_cast<const uint2*>(w_r + elem_off));
            const float sc = decode_e8m0_fast(__ldg(s_r + (elem_off >> 5)));
            const float4 x0 = __ldg(reinterpret_cast<const float4*>(x_row + elem_off + 0));
            const float4 x1 = __ldg(reinterpret_cast<const float4*>(x_row + elem_off + 4));
            float d = fmaf(s_fp8_f32[(p.x >>  0) & 0xFFu], x0.x,
                      fmaf(s_fp8_f32[(p.x >>  8) & 0xFFu], x0.y,
                      fmaf(s_fp8_f32[(p.x >> 16) & 0xFFu], x0.z,
                           s_fp8_f32[(p.x >> 24) & 0xFFu] * x0.w)));
            d = fmaf(s_fp8_f32[(p.y >>  0) & 0xFFu], x1.x,
                fmaf(s_fp8_f32[(p.y >>  8) & 0xFFu], x1.y,
                fmaf(s_fp8_f32[(p.y >> 16) & 0xFFu], x1.z,
                fmaf(s_fp8_f32[(p.y >> 24) & 0xFFu], x1.w, d))));
            acc = fmaf(d, sc, acc);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        const size_t out_base = (split_k == 1)
            ? static_cast<size_t>(tok_offset) * static_cast<size_t>(out_dim)
            : static_cast<size_t>(sk) * static_cast<size_t>(out_dim);
        y_out[out_base + static_cast<size_t>(row)] = acc;
    }
}

__global__ __launch_bounds__(kFastGemvT1ThreadsPerCta, 4)
void kernel_tp8_bf16_gemv_t1_fast(
    const float* __restrict__ x_in,
    const uint16_t* __restrict__ w_bf16,
    float* __restrict__ y_out,
    int32_t out_dim,
    int32_t in_dim,
    int32_t tok_offset,
    int32_t split_k) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int row  = static_cast<int>(blockIdx.x) * kFastGemvT1RowsPerCta + wid;
    if (row >= out_dim) return;

    const int32_t total_tiles = (in_dim + kFastGemvT1Bf16TileK - 1) / kFastGemvT1Bf16TileK;
    const int32_t sk          = static_cast<int32_t>(blockIdx.y);
    const int32_t kt_beg      = (sk * total_tiles) / split_k;
    const int32_t kt_end      = ((sk + 1) * total_tiles) / split_k;

    const float*    x_row = x_in   + static_cast<size_t>(tok_offset) * static_cast<size_t>(in_dim);
    const uint16_t* w_r   = w_bf16 + static_cast<size_t>(row) * static_cast<size_t>(in_dim);

    float acc = 0.0f;
    for (int32_t kt = kt_beg; kt < kt_end; ++kt) {
        const int32_t elem_off = kt * kFastGemvT1Bf16TileK + (lane << 3);
        if (elem_off < in_dim) {
            const uint4 p = __ldg(reinterpret_cast<const uint4*>(w_r + elem_off));
            const float4 x0 = __ldg(reinterpret_cast<const float4*>(x_row + elem_off + 0));
            const float4 x1 = __ldg(reinterpret_cast<const float4*>(x_row + elem_off + 4));
            acc = fmaf(bf16_u16_to_f32(static_cast<uint16_t>(p.x & 0xFFFFu)), x0.x, acc);
            acc = fmaf(bf16_u16_to_f32(static_cast<uint16_t>(p.x >> 16)),     x0.y, acc);
            acc = fmaf(bf16_u16_to_f32(static_cast<uint16_t>(p.y & 0xFFFFu)), x0.z, acc);
            acc = fmaf(bf16_u16_to_f32(static_cast<uint16_t>(p.y >> 16)),     x0.w, acc);
            acc = fmaf(bf16_u16_to_f32(static_cast<uint16_t>(p.z & 0xFFFFu)), x1.x, acc);
            acc = fmaf(bf16_u16_to_f32(static_cast<uint16_t>(p.z >> 16)),     x1.y, acc);
            acc = fmaf(bf16_u16_to_f32(static_cast<uint16_t>(p.w & 0xFFFFu)), x1.z, acc);
            acc = fmaf(bf16_u16_to_f32(static_cast<uint16_t>(p.w >> 16)),     x1.w, acc);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        const size_t out_base = (split_k == 1)
            ? static_cast<size_t>(tok_offset) * static_cast<size_t>(out_dim)
            : static_cast<size_t>(sk) * static_cast<size_t>(out_dim);
        y_out[out_base + static_cast<size_t>(row)] = acc;
    }
}

__global__ __launch_bounds__(kFastGemvT1ThreadsPerCta, 4)
void kernel_tp8_f32_gemv_t1_fast(
    const float* __restrict__ x_in,
    const float* __restrict__ w_f32,
    float* __restrict__ y_out,
    int32_t out_dim,
    int32_t in_dim,
    int32_t tok_offset,
    int32_t split_k) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int row  = static_cast<int>(blockIdx.x) * kFastGemvT1RowsPerCta + wid;
    if (row >= out_dim) return;

    const int32_t total_tiles = (in_dim + kFastGemvT1F32TileK - 1) / kFastGemvT1F32TileK;
    const int32_t sk          = static_cast<int32_t>(blockIdx.y);
    const int32_t kt_beg      = (sk * total_tiles) / split_k;
    const int32_t kt_end      = ((sk + 1) * total_tiles) / split_k;

    const float* x_row = x_in  + static_cast<size_t>(tok_offset) * static_cast<size_t>(in_dim);
    const float* w_r   = w_f32 + static_cast<size_t>(row) * static_cast<size_t>(in_dim);

    float acc = 0.0f;
    for (int32_t kt = kt_beg; kt < kt_end; ++kt) {
        const int32_t elem_off = kt * kFastGemvT1F32TileK + (lane << 2);
        if (elem_off < in_dim) {
            const float4 wv = __ldg(reinterpret_cast<const float4*>(w_r + elem_off));
            const float4 xv = __ldg(reinterpret_cast<const float4*>(x_row + elem_off));
            acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        const size_t out_base = (split_k == 1)
            ? static_cast<size_t>(tok_offset) * static_cast<size_t>(out_dim)
            : static_cast<size_t>(sk) * static_cast<size_t>(out_dim);
        y_out[out_base + static_cast<size_t>(row)] = acc;
    }
}

__global__ __launch_bounds__(kWmmaCtaThreads, 4)
void kernel_tp8_mxfp8_wmma_tile128_splitk(
    const float* __restrict__ x_in,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ s_e8m0,
    float* __restrict__ y_out,
    int32_t n_tok,
    int32_t out_dim,
    int32_t in_dim,
    int32_t tok_offset,
    int32_t split_k) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    __shared__ alignas(16) half     s_fp8_h[256];
    __shared__ alignas(16) half     s_x[kWmmaM][kWmmaSmemLdm128];
    __shared__ alignas(16) uint32_t s_wu_raw[(kWmmaTileN64 * kWmmaSmemLdm128) / 2];
    half*  s_w   = reinterpret_cast<half*>(s_wu_raw);
    float* s_out = reinterpret_cast<float*>(s_wu_raw);

    s_fp8_h[threadIdx.x]       = __float2half_rn(decode_fp8_e4m3fn_fast(static_cast<uint8_t>(threadIdx.x)));
    s_fp8_h[threadIdx.x + 128] = __float2half_rn(decode_fp8_e4m3fn_fast(static_cast<uint8_t>(threadIdx.x + 128)));
    __syncthreads();

    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int cta_row_base = static_cast<int>(blockIdx.x) * kWmmaTileN64;
    const int warp_row_base = cta_row_base + wid * kWmmaN;
    const int t_cnt = min(kWmmaM, n_tok - tok_offset);
    const int32_t n_blocks = in_dim >> 5;

    const int32_t total_k_tiles = in_dim / kWmmaTileK128;
    const int32_t sk = static_cast<int32_t>(blockIdx.y);
    const int32_t kt_beg = (sk * total_k_tiles) / split_k;
    const int32_t kt_end = ((sk + 1) * total_k_tiles) / split_k;

    wmma::fragment<wmma::accumulator, kWmmaM, kWmmaN, kWmmaK, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    const int x_row   = static_cast<int>(threadIdx.x) >> 3;
    const int x_c0    = (static_cast<int>(threadIdx.x) & 7) << 2;
    const int r_sub   = lane >> 3;
    const int c_vec   = lane & 7;
    const int c_byte  = c_vec << 4;
    const int blk_sub = c_vec >> 1;

    for (int32_t kt = kt_beg; kt < kt_end; ++kt) {
        const int32_t k_tile = kt * kWmmaTileK128;
        if (x_row < t_cnt) {
            const float* x_base = x_in + static_cast<size_t>(tok_offset + x_row) * static_cast<size_t>(in_dim) + k_tile;
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int col = step * 32 + x_c0;
                const float4 xv = __ldg(reinterpret_cast<const float4*>(x_base + col));
                half2* sx2 = reinterpret_cast<half2*>(&s_x[x_row][col]);
                sx2[0] = __floats2half2_rn(xv.x, xv.y);
                sx2[1] = __floats2half2_rn(xv.z, xv.w);
            }
        } else {
            const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int col = step * 32 + x_c0;
                half2* sx2 = reinterpret_cast<half2*>(&s_x[x_row][col]);
                sx2[0] = z2;
                sx2[1] = z2;
            }
        }

        float inv_scale = 1.0f;
        uint32_t e_max = 0u;
        if (warp_row_base < out_dim) {
            const int32_t blk_g = (k_tile >> 5) + blk_sub;
            const int r0_loc = wid * kWmmaN + 0 + r_sub;
            const int r1_loc = r0_loc + 4;
            const int r2_loc = r0_loc + 8;
            const int r3_loc = r0_loc + 12;
            const size_t stride_in = static_cast<size_t>(in_dim);
            const size_t stride_sb = static_cast<size_t>(n_blocks);
            const size_t w_off = static_cast<size_t>(k_tile + c_byte);

            const uint4 p0 = __ldg(reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(cta_row_base + r0_loc) * stride_in + w_off));
            const uint4 p1 = __ldg(reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(cta_row_base + r1_loc) * stride_in + w_off));
            const uint4 p2 = __ldg(reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(cta_row_base + r2_loc) * stride_in + w_off));
            const uint4 p3 = __ldg(reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(cta_row_base + r3_loc) * stride_in + w_off));
            const uint8_t sb0 = __ldg(s_e8m0 + static_cast<size_t>(cta_row_base + r0_loc) * stride_sb + blk_g);
            const uint8_t sb1 = __ldg(s_e8m0 + static_cast<size_t>(cta_row_base + r1_loc) * stride_sb + blk_g);
            const uint8_t sb2 = __ldg(s_e8m0 + static_cast<size_t>(cta_row_base + r2_loc) * stride_sb + blk_g);
            const uint8_t sb3 = __ldg(s_e8m0 + static_cast<size_t>(cta_row_base + r3_loc) * stride_sb + blk_g);

            const uint32_t e0 = (sb0 == 255u) ? 0u : static_cast<uint32_t>(sb0);
            const uint32_t e1 = (sb1 == 255u) ? 0u : static_cast<uint32_t>(sb1);
            const uint32_t e2 = (sb2 == 255u) ? 0u : static_cast<uint32_t>(sb2);
            const uint32_t e3 = (sb3 == 255u) ? 0u : static_cast<uint32_t>(sb3);
            e_max = max(max(e0, e1), max(e2, e3));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                e_max = max(e_max, __shfl_xor_sync(0xFFFFFFFFu, e_max, off));
            }

            if (e_max != 0u) {
                int32_t shift = kWmmaMxfp8TargetExp - static_cast<int32_t>(e_max);
                if (shift >  kWmmaMxfp8ShiftClamp) shift =  kWmmaMxfp8ShiftClamp;
                if (shift < -kWmmaMxfp8ShiftClamp) shift = -kWmmaMxfp8ShiftClamp;
                inv_scale = __uint_as_float(static_cast<uint32_t>(127 - shift) << 23);

                const half2 sc2_0 = __half2half2(__float2half_rn(decode_e8m0_scaled_fast(sb0, shift)));
                const half2 sc2_1 = __half2half2(__float2half_rn(decode_e8m0_scaled_fast(sb1, shift)));
                const half2 sc2_2 = __half2half2(__float2half_rn(decode_e8m0_scaled_fast(sb2, shift)));
                const half2 sc2_3 = __half2half2(__float2half_rn(decode_e8m0_scaled_fast(sb3, shift)));
                unpack_16_fp8_lut_half2(p0, sc2_0, s_fp8_h, s_w + r0_loc * kWmmaSmemLdm128 + c_byte);
                unpack_16_fp8_lut_half2(p1, sc2_1, s_fp8_h, s_w + r1_loc * kWmmaSmemLdm128 + c_byte);
                unpack_16_fp8_lut_half2(p2, sc2_2, s_fp8_h, s_w + r2_loc * kWmmaSmemLdm128 + c_byte);
                unpack_16_fp8_lut_half2(p3, sc2_3, s_fp8_h, s_w + r3_loc * kWmmaSmemLdm128 + c_byte);
            }
        }
        __syncthreads();

        if (warp_row_base < out_dim && e_max != 0u) {
            wmma::fragment<wmma::accumulator, kWmmaM, kWmmaN, kWmmaK, float> tmp_acc;
            wmma::fill_fragment(tmp_acc, 0.0f);
            wmma::fragment<wmma::matrix_a, kWmmaM, kWmmaN, kWmmaK, half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, kWmmaM, kWmmaN, kWmmaK, half, wmma::col_major> fb;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                wmma::load_matrix_sync(fa, &s_x[0][kk * kWmmaK], kWmmaSmemLdm128);
                wmma::load_matrix_sync(fb, s_w + (wid * kWmmaN) * kWmmaSmemLdm128 + kk * kWmmaK, kWmmaSmemLdm128);
                wmma::mma_sync(tmp_acc, fa, fb, tmp_acc);
            }
            #pragma unroll
            for (int i = 0; i < acc.num_elements; ++i) {
                acc.x[i] = fmaf(tmp_acc.x[i], inv_scale, acc.x[i]);
            }
        }
        __syncthreads();
    }

    if (warp_row_base < out_dim) {
        float* w_out_smem = s_out + wid * (kWmmaM * kWmmaN);
        wmma::store_matrix_sync(w_out_smem, acc, kWmmaN, wmma::mem_row_major);
        __syncwarp();
        const int total_out = t_cnt * kWmmaN;
        if (split_k == 1) {
            for (int i = lane; i < total_out; i += 32) {
                const int t = i >> 4;
                const int c = i & 15;
                y_out[static_cast<size_t>(tok_offset + t) * static_cast<size_t>(out_dim) + (warp_row_base + c)] = w_out_smem[i];
            }
        } else {
            const size_t sk_base = static_cast<size_t>(sk) * static_cast<size_t>(t_cnt) * static_cast<size_t>(out_dim);
            for (int i = lane; i < total_out; i += 32) {
                const int t = i >> 4;
                const int c = i & 15;
                y_out[sk_base + static_cast<size_t>(t) * static_cast<size_t>(out_dim) + (warp_row_base + c)] = w_out_smem[i];
            }
        }
    }
#else
    (void)x_in; (void)w_fp8; (void)s_e8m0; (void)y_out; (void)n_tok; (void)out_dim; (void)in_dim; (void)tok_offset; (void)split_k;
#endif
}

// `in_dim % 64 == 0` 向け MXFP8 WMMA + Split-K (TP8 `routed_expert_up_proj [7168, 448]` 等で WMMA 全速稼働!)
__global__ __launch_bounds__(kWmmaCtaThreads, 4)
void kernel_tp8_mxfp8_wmma_tile64_splitk(
    const float* __restrict__ x_in,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ s_e8m0,
    float* __restrict__ y_out,
    int32_t n_tok,
    int32_t out_dim,
    int32_t in_dim,
    int32_t tok_offset,
    int32_t split_k) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    __shared__ alignas(16) half     s_fp8_h[256];
    __shared__ alignas(16) half     s_x[kWmmaM][kWmmaSmemLdm64];
    __shared__ alignas(16) uint32_t s_wu_raw[(kWmmaTileN64 * kWmmaSmemLdm64) / 2];
    half*  s_w   = reinterpret_cast<half*>(s_wu_raw);
    float* s_out = reinterpret_cast<float*>(s_wu_raw);

    s_fp8_h[threadIdx.x]       = __float2half_rn(decode_fp8_e4m3fn_fast(static_cast<uint8_t>(threadIdx.x)));
    s_fp8_h[threadIdx.x + 128] = __float2half_rn(decode_fp8_e4m3fn_fast(static_cast<uint8_t>(threadIdx.x + 128)));
    __syncthreads();

    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int cta_row_base = static_cast<int>(blockIdx.x) * kWmmaTileN64;
    const int warp_row_base = cta_row_base + wid * kWmmaN;
    const int t_cnt = min(kWmmaM, n_tok - tok_offset);
    const int32_t n_blocks = in_dim >> 5;

    const int32_t total_k_tiles = in_dim / kWmmaTileK64;
    const int32_t sk = static_cast<int32_t>(blockIdx.y);
    const int32_t kt_beg = (sk * total_k_tiles) / split_k;
    const int32_t kt_end = ((sk + 1) * total_k_tiles) / split_k;

    wmma::fragment<wmma::accumulator, kWmmaM, kWmmaN, kWmmaK, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    const int x_row   = static_cast<int>(threadIdx.x) >> 3;
    const int x_c0    = (static_cast<int>(threadIdx.x) & 7) << 2;
    const int r_sub   = lane >> 2;   // 0..7 (8 rows/pass x 2 passes = 16 rows/warp)
    const int c_vec   = lane & 3;    // 0..3 (4 x 16B = 64B/row)
    const int c_byte  = c_vec << 4;  // 0, 16, 32, 48
    const int blk_sub = c_vec >> 1;  // 0, 0, 1, 1

    for (int32_t kt = kt_beg; kt < kt_end; ++kt) {
        const int32_t k_tile = kt * kWmmaTileK64;
        if (x_row < t_cnt) {
            const float* x_base = x_in + static_cast<size_t>(tok_offset + x_row) * static_cast<size_t>(in_dim) + k_tile;
            const float4 x0 = __ldg(reinterpret_cast<const float4*>(x_base + x_c0));
            const float4 x1 = __ldg(reinterpret_cast<const float4*>(x_base + 32 + x_c0));
            half2* sx0 = reinterpret_cast<half2*>(&s_x[x_row][x_c0]);
            half2* sx1 = reinterpret_cast<half2*>(&s_x[x_row][32 + x_c0]);
            sx0[0] = __floats2half2_rn(x0.x, x0.y);
            sx0[1] = __floats2half2_rn(x0.z, x0.w);
            sx1[0] = __floats2half2_rn(x1.x, x1.y);
            sx1[1] = __floats2half2_rn(x1.z, x1.w);
        } else {
            const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
            half2* sx0 = reinterpret_cast<half2*>(&s_x[x_row][x_c0]);
            half2* sx1 = reinterpret_cast<half2*>(&s_x[x_row][32 + x_c0]);
            sx0[0] = z2; sx0[1] = z2;
            sx1[0] = z2; sx1[1] = z2;
        }

        float inv_scale = 1.0f;
        uint32_t e_max = 0u;
        if (warp_row_base < out_dim) {
            const int32_t blk_g = (k_tile >> 5) + blk_sub;
            const int r0_loc = wid * kWmmaN + r_sub;
            const int r1_loc = r0_loc + 8;
            const size_t stride_in = static_cast<size_t>(in_dim);
            const size_t stride_sb = static_cast<size_t>(n_blocks);
            const size_t w_off = static_cast<size_t>(k_tile + c_byte);

            const uint4 p0 = __ldg(reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(cta_row_base + r0_loc) * stride_in + w_off));
            const uint4 p1 = __ldg(reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(cta_row_base + r1_loc) * stride_in + w_off));
            const uint8_t sb0 = __ldg(s_e8m0 + static_cast<size_t>(cta_row_base + r0_loc) * stride_sb + blk_g);
            const uint8_t sb1 = __ldg(s_e8m0 + static_cast<size_t>(cta_row_base + r1_loc) * stride_sb + blk_g);

            const uint32_t e0 = (sb0 == 255u) ? 0u : static_cast<uint32_t>(sb0);
            const uint32_t e1 = (sb1 == 255u) ? 0u : static_cast<uint32_t>(sb1);
            e_max = max(e0, e1);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                e_max = max(e_max, __shfl_xor_sync(0xFFFFFFFFu, e_max, off));
            }
            if (e_max != 0u) {
                int32_t shift = kWmmaMxfp8TargetExp - static_cast<int32_t>(e_max);
                if (shift >  kWmmaMxfp8ShiftClamp) shift =  kWmmaMxfp8ShiftClamp;
                if (shift < -kWmmaMxfp8ShiftClamp) shift = -kWmmaMxfp8ShiftClamp;
                inv_scale = __uint_as_float(static_cast<uint32_t>(127 - shift) << 23);

                const half2 sc2_0 = __half2half2(__float2half_rn(decode_e8m0_scaled_fast(sb0, shift)));
                const half2 sc2_1 = __half2half2(__float2half_rn(decode_e8m0_scaled_fast(sb1, shift)));
                unpack_16_fp8_lut_half2(p0, sc2_0, s_fp8_h, s_w + r0_loc * kWmmaSmemLdm64 + c_byte);
                unpack_16_fp8_lut_half2(p1, sc2_1, s_fp8_h, s_w + r1_loc * kWmmaSmemLdm64 + c_byte);
            }
        }
        __syncthreads();

        if (warp_row_base < out_dim && e_max != 0u) {
            wmma::fragment<wmma::accumulator, kWmmaM, kWmmaN, kWmmaK, float> tmp_acc;
            wmma::fill_fragment(tmp_acc, 0.0f);
            wmma::fragment<wmma::matrix_a, kWmmaM, kWmmaN, kWmmaK, half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, kWmmaM, kWmmaN, kWmmaK, half, wmma::col_major> fb;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wmma::load_matrix_sync(fa, &s_x[0][kk * kWmmaK], kWmmaSmemLdm64);
                wmma::load_matrix_sync(fb, s_w + (wid * kWmmaN) * kWmmaSmemLdm64 + kk * kWmmaK, kWmmaSmemLdm64);
                wmma::mma_sync(tmp_acc, fa, fb, tmp_acc);
            }
            #pragma unroll
            for (int i = 0; i < acc.num_elements; ++i) {
                acc.x[i] = fmaf(tmp_acc.x[i], inv_scale, acc.x[i]);
            }
        }
        __syncthreads();
    }

    if (warp_row_base < out_dim) {
        float* w_out_smem = s_out + wid * (kWmmaM * kWmmaN);
        wmma::store_matrix_sync(w_out_smem, acc, kWmmaN, wmma::mem_row_major);
        __syncwarp();
        const int total_out = t_cnt * kWmmaN;
        if (split_k == 1) {
            for (int i = lane; i < total_out; i += 32) {
                const int t = i >> 4;
                const int c = i & 15;
                y_out[static_cast<size_t>(tok_offset + t) * static_cast<size_t>(out_dim) + (warp_row_base + c)] = w_out_smem[i];
            }
        } else {
            const size_t sk_base = static_cast<size_t>(sk) * static_cast<size_t>(t_cnt) * static_cast<size_t>(out_dim);
            for (int i = lane; i < total_out; i += 32) {
                const int t = i >> 4;
                const int c = i & 15;
                y_out[sk_base + static_cast<size_t>(t) * static_cast<size_t>(out_dim) + (warp_row_base + c)] = w_out_smem[i];
            }
        }
    }
#else
    (void)x_in; (void)w_fp8; (void)s_e8m0; (void)y_out; (void)n_tok; (void)out_dim; (void)in_dim; (void)tok_offset; (void)split_k;
#endif
}

__global__ __launch_bounds__(kWmmaCtaThreads, 4)
void kernel_tp8_bf16_wmma_splitk(
    const float* __restrict__ x_in,
    const uint16_t* __restrict__ w_bf16,
    float* __restrict__ y_out,
    int32_t n_tok,
    int32_t out_dim,
    int32_t in_dim,
    int32_t tok_offset,
    int32_t split_k) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    __shared__ alignas(16) half     s_x[kWmmaM][kWmmaSmemLdm64];
    __shared__ alignas(16) uint32_t s_wu_raw[(kWmmaTileN64 * kWmmaSmemLdm64) / 2];
    half*  s_w   = reinterpret_cast<half*>(s_wu_raw);
    float* s_out = reinterpret_cast<float*>(s_wu_raw);

    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int cta_row_base = static_cast<int>(blockIdx.x) * kWmmaTileN64;
    const int warp_row_base = cta_row_base + wid * kWmmaN;
    const int t_cnt = min(kWmmaM, n_tok - tok_offset);

    const int32_t total_k_tiles = in_dim / kWmmaTileK64;
    const int32_t sk = static_cast<int32_t>(blockIdx.y);
    const int32_t kt_beg = (sk * total_k_tiles) / split_k;
    const int32_t kt_end = ((sk + 1) * total_k_tiles) / split_k;

    wmma::fragment<wmma::accumulator, kWmmaM, kWmmaN, kWmmaK, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    const int x_row   = static_cast<int>(threadIdx.x) >> 3;
    const int x_c0    = (static_cast<int>(threadIdx.x) & 7) << 2;
    const int w_r_sub = lane >> 3;
    const int w_c_loc = (lane & 7) << 3;

    for (int32_t kt = kt_beg; kt < kt_end; ++kt) {
        const int32_t k_tile = kt * kWmmaTileK64;
        if (x_row < t_cnt) {
            const float* x_base = x_in + static_cast<size_t>(tok_offset + x_row) * static_cast<size_t>(in_dim) + k_tile;
            const float4 x0 = __ldg(reinterpret_cast<const float4*>(x_base + x_c0));
            const float4 x1 = __ldg(reinterpret_cast<const float4*>(x_base + 32 + x_c0));
            half2* sx0 = reinterpret_cast<half2*>(&s_x[x_row][x_c0]);
            half2* sx1 = reinterpret_cast<half2*>(&s_x[x_row][32 + x_c0]);
            sx0[0] = __floats2half2_rn(x0.x, x0.y);
            sx0[1] = __floats2half2_rn(x0.z, x0.w);
            sx1[0] = __floats2half2_rn(x1.x, x1.y);
            sx1[1] = __floats2half2_rn(x1.z, x1.w);
        } else {
            const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
            half2* sx0 = reinterpret_cast<half2*>(&s_x[x_row][x_c0]);
            half2* sx1 = reinterpret_cast<half2*>(&s_x[x_row][32 + x_c0]);
            sx0[0] = z2; sx0[1] = z2;
            sx1[0] = z2; sx1[1] = z2;
        }

        if (warp_row_base < out_dim) {
            const int r0 = wid * kWmmaN + 0 + w_r_sub;
            const int r1 = r0 + 4;
            const int r2 = r0 + 8;
            const int r3 = r0 + 12;
            const size_t stride_in = static_cast<size_t>(in_dim);
            const size_t col_off = static_cast<size_t>(k_tile + w_c_loc);
            const uint4 wp0 = __ldg(reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(cta_row_base + r0) * stride_in + col_off));
            const uint4 wp1 = __ldg(reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(cta_row_base + r1) * stride_in + col_off));
            const uint4 wp2 = __ldg(reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(cta_row_base + r2) * stride_in + col_off));
            const uint4 wp3 = __ldg(reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(cta_row_base + r3) * stride_in + col_off));
            unpack_8_bf16_to_smem_half2(wp0, s_w + r0 * kWmmaSmemLdm64 + w_c_loc);
            unpack_8_bf16_to_smem_half2(wp1, s_w + r1 * kWmmaSmemLdm64 + w_c_loc);
            unpack_8_bf16_to_smem_half2(wp2, s_w + r2 * kWmmaSmemLdm64 + w_c_loc);
            unpack_8_bf16_to_smem_half2(wp3, s_w + r3 * kWmmaSmemLdm64 + w_c_loc);
        }
        __syncthreads();

        if (warp_row_base < out_dim) {
            wmma::fragment<wmma::matrix_a, kWmmaM, kWmmaN, kWmmaK, half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, kWmmaM, kWmmaN, kWmmaK, half, wmma::col_major> fb;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wmma::load_matrix_sync(fa, &s_x[0][kk * kWmmaK], kWmmaSmemLdm64);
                wmma::load_matrix_sync(fb, s_w + (wid * kWmmaN) * kWmmaSmemLdm64 + kk * kWmmaK, kWmmaSmemLdm64);
                wmma::mma_sync(acc, fa, fb, acc);
            }
        }
        __syncthreads();
    }

    if (warp_row_base < out_dim) {
        float* w_out_smem = s_out + wid * (kWmmaM * kWmmaN);
        wmma::store_matrix_sync(w_out_smem, acc, kWmmaN, wmma::mem_row_major);
        __syncwarp();
        const int total_out = t_cnt * kWmmaN;
        if (split_k == 1) {
            for (int i = lane; i < total_out; i += 32) {
                const int t = i >> 4;
                const int c = i & 15;
                y_out[static_cast<size_t>(tok_offset + t) * static_cast<size_t>(out_dim) + (warp_row_base + c)] = w_out_smem[i];
            }
        } else {
            const size_t sk_base = static_cast<size_t>(sk) * static_cast<size_t>(t_cnt) * static_cast<size_t>(out_dim);
            for (int i = lane; i < total_out; i += 32) {
                const int t = i >> 4;
                const int c = i & 15;
                y_out[sk_base + static_cast<size_t>(t) * static_cast<size_t>(out_dim) + (warp_row_base + c)] = w_out_smem[i];
            }
        }
    }
#else
    (void)x_in; (void)w_bf16; (void)y_out; (void)n_tok; (void)out_dim; (void)in_dim; (void)tok_offset; (void)split_k;
#endif
}

// ============================================================================
// Wave V7-A: Unified `T>=1` FP16 WMMA Split-K カーネル (`INT8-g128` / `NVFP4-b16`)
//   - `sm_70` (V100) 原生対応、`atomicAdd` ゼロの決定論的 Split-K により
//     `T=1` と `T=4/8/16` で `0 bit diffs`、`g0 == g7` で `0 bit diffs` を保証。
// ============================================================================

// INT8-g128 WMMA 16x16x16 + Split-K (`in_dim % 128 == 0`, `out_dim % 16 == 0`, `T >= 1`)
// `rel_s = s_f32[r, g] / row_max_f32[r]` (常に [0, 1]) で SMEM FP16 展開し、
// 格納時に `row_max_f32[r]` を FP32 乗算することで極小スケールでもアンダーフローゼロ。
__global__ __launch_bounds__(kWmmaCtaThreads, 2)
void kernel_tp8_int8_g128_wmma_splitk(
    const float* __restrict__ x_in,          // [n_tok, in_dim]
    const int8_t* __restrict__ w_i8,         // [out_dim, in_dim]
    const float* __restrict__ s_f32,         // [out_dim, in_dim / 128]
    const float* __restrict__ row_max_f32,   // [out_dim]
    float* __restrict__ y_out,               // [n_tok, out_dim] (sk==1) or [split_k, t_cnt, out_dim]
    int32_t n_tok,
    int32_t out_dim,
    int32_t in_dim,
    int32_t tok_offset,
    int32_t split_k) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    __shared__ alignas(16) half     s_x[kWmmaM][kWmmaSmemLdm128];
    __shared__ alignas(16) uint32_t s_wu_raw[(kWmmaTileN64 * kWmmaSmemLdm128) / 2];
    __shared__ alignas(16) float    s_inv_row_max[kWmmaTileN64];
    half*  s_w   = reinterpret_cast<half*>(s_wu_raw);
    float* s_out = reinterpret_cast<float*>(s_wu_raw);

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int cta_row_base  = static_cast<int>(blockIdx.x) * kWmmaTileN64;
    const int warp_row_base = cta_row_base + wid * kWmmaN;
    const int sk            = static_cast<int>(blockIdx.y);
    const int t_cnt         = min(kWmmaM, n_tok - tok_offset);

    if (tid < kWmmaTileN64) {
        const int r = cta_row_base + tid;
        const float rm = (r < out_dim) ? __ldg(row_max_f32 + r) : 0.0f;
        s_inv_row_max[tid] = (rm > 0.0f) ? (1.0f / rm) : 0.0f;
    }
    __syncthreads();

    const int32_t n_groups = in_dim / kWmmaTileK128;
    const int32_t g_beg    = (sk * n_groups) / split_k;
    const int32_t g_end    = ((sk + 1) * n_groups) / split_k;

    wmma::fragment<wmma::accumulator, kWmmaM, kWmmaN, kWmmaK, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    const int r_loc = tid >> 1;  // 0..63
    const int h_idx = tid & 1;   // 0..1 (64 int8 = 4 x uint4 coalesced)
    const int r_glb = cta_row_base + r_loc;
    const bool r_valid = (r_glb < out_dim);

    for (int32_t g = g_beg; g < g_end; ++g) {
        const int32_t k_off = g * kWmmaTileK128;

        for (int idx4 = tid; idx4 < (kWmmaM * kWmmaTileK128) / 4; idx4 += kWmmaCtaThreads) {
            const int tr = idx4 >> 5;
            const int c4 = (idx4 & 31) << 2;
            half2* dst2 = reinterpret_cast<half2*>(&s_x[tr][c4]);
            if (tr < t_cnt) {
                const float4 xv = __ldg(reinterpret_cast<const float4*>(
                    x_in + static_cast<size_t>(tok_offset + tr) * static_cast<size_t>(in_dim) + k_off + c4));
                dst2[0] = __floats2half2_rn(xv.x, xv.y);
                dst2[1] = __floats2half2_rn(xv.z, xv.w);
            } else {
                const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
                dst2[0] = z2;
                dst2[1] = z2;
            }
        }

        const float rel_s = r_valid
            ? (__ldg(s_f32 + static_cast<size_t>(r_glb) * static_cast<size_t>(n_groups) + g) * s_inv_row_max[r_loc])
            : 0.0f;
        const uint4* w_src4 = reinterpret_cast<const uint4*>(
            w_i8 + static_cast<size_t>(r_valid ? r_glb : 0) * static_cast<size_t>(in_dim) + k_off + h_idx * 64);
        half2* w_dst2 = reinterpret_cast<half2*>(s_w + r_loc * kWmmaSmemLdm128 + h_idx * 64);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (r_valid) {
                const uint4 p = __ldg(w_src4 + q);
                const uint32_t words[4] = {p.x, p.y, p.z, p.w};
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const uint32_t w = words[wi];
                    const float v0 = static_cast<float>(static_cast<int8_t>((w >>  0) & 0xFFu)) * rel_s;
                    const float v1 = static_cast<float>(static_cast<int8_t>((w >>  8) & 0xFFu)) * rel_s;
                    const float v2 = static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)) * rel_s;
                    const float v3 = static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)) * rel_s;
                    w_dst2[q * 8 + wi * 2 + 0] = __floats2half2_rn(v0, v1);
                    w_dst2[q * 8 + wi * 2 + 1] = __floats2half2_rn(v2, v3);
                }
            } else {
                const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
                #pragma unroll
                for (int k = 0; k < 8; ++k) w_dst2[q * 8 + k] = z2;
            }
        }
        __syncthreads();

        if (warp_row_base < out_dim) {
            wmma::fragment<wmma::matrix_a, kWmmaM, kWmmaN, kWmmaK, half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, kWmmaM, kWmmaN, kWmmaK, half, wmma::col_major> fb;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                wmma::load_matrix_sync(fa, &s_x[0][kk * kWmmaK], kWmmaSmemLdm128);
                wmma::load_matrix_sync(fb, s_w + (wid * kWmmaN) * kWmmaSmemLdm128 + kk * kWmmaK, kWmmaSmemLdm128);
                wmma::mma_sync(acc, fa, fb, acc);
            }
        }
        __syncthreads();
    }

    if (warp_row_base < out_dim) {
        float* w_out_smem = s_out + wid * (kWmmaM * kWmmaN);
        wmma::store_matrix_sync(w_out_smem, acc, kWmmaN, wmma::mem_row_major);
        __syncwarp();
        const int total_out = t_cnt * kWmmaN;
        if (split_k == 1) {
            for (int i = lane; i < total_out; i += 32) {
                const int t = i >> 4;
                const int c = i & 15;
                const int col = warp_row_base + c;
                y_out[static_cast<size_t>(tok_offset + t) * static_cast<size_t>(out_dim) + col] =
                    w_out_smem[i] * __ldg(row_max_f32 + col);
            }
        } else {
            const size_t sk_base = static_cast<size_t>(sk) * static_cast<size_t>(t_cnt) * static_cast<size_t>(out_dim);
            for (int i = lane; i < total_out; i += 32) {
                const int t = i >> 4;
                const int c = i & 15;
                const int col = warp_row_base + c;
                y_out[sk_base + static_cast<size_t>(t) * static_cast<size_t>(out_dim) + col] =
                    w_out_smem[i] * __ldg(row_max_f32 + col);
            }
        }
    }
#else
    (void)x_in; (void)w_i8; (void)s_f32; (void)row_max_f32; (void)y_out;
    (void)n_tok; (void)out_dim; (void)in_dim; (void)tok_offset; (void)split_k;
#endif
}

// V7 Turbo INT8-g128 WMMA 16x16x16 + Split-K (`KIMI_V7_SPINE_V7_TURBO=1`, 既定 OFF):
//   - 8スレッド/行で 128 B キャッシュラインを 100% コアレス読込 (`8 x uint4 = 128 B`)。
//   - 4 CTAs/SM (`__launch_bounds__(128, 4)`) で占有率を倍増させつつ、数値は既存経路と完全ビット一致。
__global__ __launch_bounds__(kWmmaCtaThreads, 4)
void kernel_tp8_int8_g128_wmma_splitk_v7(
    const float* __restrict__ x_in,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ s_f32,
    const float* __restrict__ row_max_f32,
    float* __restrict__ y_out,
    int32_t n_tok,
    int32_t out_dim,
    int32_t in_dim,
    int32_t tok_offset,
    int32_t split_k) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    __shared__ alignas(16) half     s_x[kWmmaM][kWmmaSmemLdm128];
    __shared__ alignas(16) uint32_t s_wu_raw[(kWmmaTileN64 * kWmmaSmemLdm128) / 2];
    __shared__ alignas(16) float    s_inv_row_max[kWmmaTileN64];
    half*  s_w   = reinterpret_cast<half*>(s_wu_raw);
    float* s_out = reinterpret_cast<float*>(s_wu_raw);

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int cta_row_base  = static_cast<int>(blockIdx.x) * kWmmaTileN64;
    const int warp_row_base = cta_row_base + wid * kWmmaN;
    const int sk            = static_cast<int>(blockIdx.y);
    const int t_cnt         = min(kWmmaM, n_tok - tok_offset);

    if (tid < kWmmaTileN64) {
        const int r = cta_row_base + tid;
        const float rm = (r < out_dim) ? __ldg(row_max_f32 + r) : 0.0f;
        s_inv_row_max[tid] = (rm > 0.0f) ? (1.0f / rm) : 0.0f;
    }
    __syncthreads();

    const int32_t n_groups = in_dim / kWmmaTileK128;
    const int32_t g_beg    = (sk * n_groups) / split_k;
    const int32_t g_end    = ((sk + 1) * n_groups) / split_k;

    wmma::fragment<wmma::accumulator, kWmmaM, kWmmaN, kWmmaK, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    const int r_sub = tid >> 3;   // 0..15 (8 threads/row -> 128 B full coalesced line!)
    const int c_sub = tid & 7;    // 0..7  (16 bytes = 1 uint4 per thread)

    for (int32_t g = g_beg; g < g_end; ++g) {
        const int32_t k_off = g * kWmmaTileK128;

        for (int idx4 = tid; idx4 < (kWmmaM * kWmmaTileK128) / 4; idx4 += kWmmaCtaThreads) {
            const int tr = idx4 >> 5;
            const int c4 = (idx4 & 31) << 2;
            half2* dst2 = reinterpret_cast<half2*>(&s_x[tr][c4]);
            if (tr < t_cnt) {
                const float4 xv = __ldg(reinterpret_cast<const float4*>(
                    x_in + static_cast<size_t>(tok_offset + tr) * static_cast<size_t>(in_dim) + k_off + c4));
                dst2[0] = __floats2half2_rn(xv.x, xv.y);
                dst2[1] = __floats2half2_rn(xv.z, xv.w);
            } else {
                const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
                dst2[0] = z2;
                dst2[1] = z2;
            }
        }

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r_loc = p * 16 + r_sub;
            const int r_glb = cta_row_base + r_loc;
            half2* w_dst2 = reinterpret_cast<half2*>(s_w + r_loc * kWmmaSmemLdm128 + c_sub * 16);
            if (r_glb < out_dim) {
                const float rel_s =
                    __ldg(s_f32 + static_cast<size_t>(r_glb) * static_cast<size_t>(n_groups) + g) * s_inv_row_max[r_loc];
                const uint4 u4 = __ldg(reinterpret_cast<const uint4*>(
                    w_i8 + static_cast<size_t>(r_glb) * static_cast<size_t>(in_dim) + k_off + c_sub * 16));
                const uint32_t words[4] = {u4.x, u4.y, u4.z, u4.w};
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const uint32_t w = words[wi];
                    w_dst2[wi * 2 + 0] = __floats2half2_rn(
                        static_cast<float>(static_cast<int8_t>((w >>  0) & 0xFFu)) * rel_s,
                        static_cast<float>(static_cast<int8_t>((w >>  8) & 0xFFu)) * rel_s);
                    w_dst2[wi * 2 + 1] = __floats2half2_rn(
                        static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)) * rel_s,
                        static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)) * rel_s);
                }
            } else {
                const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
                #pragma unroll
                for (int k = 0; k < 8; ++k) w_dst2[k] = z2;
            }
        }
        __syncthreads();

        if (warp_row_base < out_dim) {
            wmma::fragment<wmma::matrix_a, kWmmaM, kWmmaN, kWmmaK, half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, kWmmaM, kWmmaN, kWmmaK, half, wmma::col_major> fb;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                wmma::load_matrix_sync(fa, &s_x[0][kk * kWmmaK], kWmmaSmemLdm128);
                wmma::load_matrix_sync(fb, s_w + (wid * kWmmaN) * kWmmaSmemLdm128 + kk * kWmmaK, kWmmaSmemLdm128);
                wmma::mma_sync(acc, fa, fb, acc);
            }
        }
        __syncthreads();
    }

    if (warp_row_base < out_dim) {
        float* w_out_smem = s_out + wid * (kWmmaM * kWmmaN);
        wmma::store_matrix_sync(w_out_smem, acc, kWmmaN, wmma::mem_row_major);
        __syncwarp();
        const int total_out = t_cnt * kWmmaN;
        if (split_k == 1) {
            for (int i = lane; i < total_out; i += 32) {
                const int t = i >> 4;
                const int c = i & 15;
                const int col = warp_row_base + c;
                y_out[static_cast<size_t>(tok_offset + t) * static_cast<size_t>(out_dim) + col] =
                    w_out_smem[i] * __ldg(row_max_f32 + col);
            }
        } else {
            const size_t sk_base = static_cast<size_t>(sk) * static_cast<size_t>(t_cnt) * static_cast<size_t>(out_dim);
            for (int i = lane; i < total_out; i += 32) {
                const int t = i >> 4;
                const int c = i & 15;
                const int col = warp_row_base + c;
                y_out[sk_base + static_cast<size_t>(t) * static_cast<size_t>(out_dim) + col] =
                    w_out_smem[i] * __ldg(row_max_f32 + col);
            }
        }
    }
#else
    (void)x_in; (void)w_i8; (void)s_f32; (void)row_max_f32; (void)y_out;
    (void)n_tok; (void)out_dim; (void)in_dim; (void)tok_offset; (void)split_k;
#endif
}

// NVFP4 block-16 WMMA 16x16x16 + Split-K (`in_dim % 128 == 0`, `out_dim % 16 == 0`, `T >= 1`)
// SMEM 展開は `w_q * s_fp8[sc]` (O(0..2688)) のみ行い、格納時に `row_scale2[col]` を FP32 乗算するため、
// 実 Kimi 極小 E8M0 (`98..108`) でも FP16 アンダーフロー完全ゼロ。
__global__ __launch_bounds__(kWmmaCtaThreads, 2)
void kernel_tp8_nvfp4_b16_wmma_tile128_splitk(
    const float* __restrict__ x_in,          // [n_tok, in_dim]
    const uint8_t* __restrict__ w_nibbles,   // [out_dim, in_dim / 2]
    const uint8_t* __restrict__ sc_fp8,      // [out_dim, in_dim / 16]
    const float* __restrict__ row_scale2,    // [out_dim]
    float* __restrict__ y_out,               // [n_tok, out_dim] (sk==1) or [split_k, t_cnt, out_dim]
    int32_t n_tok,
    int32_t out_dim,
    int32_t in_dim,
    int32_t tok_offset,
    int32_t split_k) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    __shared__ float s_fp8[256];
    __shared__ alignas(16) half     s_x[kWmmaM][kWmmaSmemLdm128];
    __shared__ alignas(16) uint32_t s_wu_raw[(kWmmaTileN64 * kWmmaSmemLdm128) / 2];
    half*  s_w   = reinterpret_cast<half*>(s_wu_raw);
    float* s_out = reinterpret_cast<float*>(s_wu_raw);

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    s_fp8[tid]       = decode_fp8_e4m3fn_fast(static_cast<uint8_t>(tid));
    s_fp8[tid + 128] = decode_fp8_e4m3fn_fast(static_cast<uint8_t>(tid + 128));
    __syncthreads();

    const float my_fp4      = kimi_v7::decode_nvfp4_e2m1(lane & 15);
    const int cta_row_base  = static_cast<int>(blockIdx.x) * kWmmaTileN64;
    const int warp_row_base = cta_row_base + wid * kWmmaN;
    const int sk            = static_cast<int>(blockIdx.y);
    const int t_cnt         = min(kWmmaM, n_tok - tok_offset);

    const int32_t nib_row    = in_dim >> 1;
    const int32_t n_blks_row = in_dim >> 4;
    const int32_t n_tiles128 = in_dim / kWmmaTileK128;
    const int32_t t_beg      = (sk * n_tiles128) / split_k;
    const int32_t t_end      = ((sk + 1) * n_tiles128) / split_k;

    wmma::fragment<wmma::accumulator, kWmmaM, kWmmaN, kWmmaK, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    const int r_loc = tid >> 1;  // 0..63
    const int h_idx = tid & 1;   // 0..1 (32 nibble bytes = 64 elements per thread)
    const int r_glb = cta_row_base + r_loc;
    const bool r_valid = (r_glb < out_dim);

    for (int32_t kt = t_beg; kt < t_end; ++kt) {
        const int32_t k_off    = kt * kWmmaTileK128;
        const int32_t blk_base = kt * 8 + h_idx * 4;

        for (int idx4 = tid; idx4 < (kWmmaM * kWmmaTileK128) / 4; idx4 += kWmmaCtaThreads) {
            const int tr = idx4 >> 5;
            const int c4 = (idx4 & 31) << 2;
            half2* dst2 = reinterpret_cast<half2*>(&s_x[tr][c4]);
            if (tr < t_cnt) {
                const float4 xv = __ldg(reinterpret_cast<const float4*>(
                    x_in + static_cast<size_t>(tok_offset + tr) * static_cast<size_t>(in_dim) + k_off + c4));
                dst2[0] = __floats2half2_rn(xv.x, xv.y);
                dst2[1] = __floats2half2_rn(xv.z, xv.w);
            } else {
                const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
                dst2[0] = z2;
                dst2[1] = z2;
            }
        }

        const uint8_t* nib_ptr = w_nibbles + static_cast<size_t>(r_valid ? r_glb : 0) * static_cast<size_t>(nib_row) + (k_off >> 1) + h_idx * 32;
        const uint8_t* sc_ptr  = sc_fp8    + static_cast<size_t>(r_valid ? r_glb : 0) * static_cast<size_t>(n_blks_row) + blk_base;
        uint4 p_lo = {0u, 0u, 0u, 0u};
        uint4 p_hi = {0u, 0u, 0u, 0u};
        uint32_t sc4 = 0u;
        if (r_valid) {
            p_lo = __ldg(reinterpret_cast<const uint4*>(nib_ptr +  0));
            p_hi = __ldg(reinterpret_cast<const uint4*>(nib_ptr + 16));
            sc4  = __ldg(reinterpret_cast<const uint32_t*>(sc_ptr));
        }
        const uint32_t nib_words[8] = {p_lo.x, p_lo.y, p_lo.z, p_lo.w, p_hi.x, p_hi.y, p_hi.z, p_hi.w};
        half2* w_dst2 = reinterpret_cast<half2*>(s_w + r_loc * kWmmaSmemLdm128 + h_idx * 64);

        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float sc = r_valid ? s_fp8[(sc4 >> (b * 8)) & 0xFFu] : 0.0f;
            #pragma unroll
            for (int hw = 0; hw < 2; ++hw) {
                const uint32_t u = nib_words[b * 2 + hw];
                const float v0 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >>  0) & 0xFu)) * sc;
                const float v1 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >>  4) & 0xFu)) * sc;
                const float v2 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >>  8) & 0xFu)) * sc;
                const float v3 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >> 12) & 0xFu)) * sc;
                const float v4 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >> 16) & 0xFu)) * sc;
                const float v5 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >> 20) & 0xFu)) * sc;
                const float v6 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >> 24) & 0xFu)) * sc;
                const float v7 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >> 28) & 0xFu)) * sc;
                const int d_off = b * 8 + hw * 4;
                w_dst2[d_off + 0] = __floats2half2_rn(v0, v1);
                w_dst2[d_off + 1] = __floats2half2_rn(v2, v3);
                w_dst2[d_off + 2] = __floats2half2_rn(v4, v5);
                w_dst2[d_off + 3] = __floats2half2_rn(v6, v7);
            }
        }
        __syncthreads();

        if (warp_row_base < out_dim) {
            wmma::fragment<wmma::matrix_a, kWmmaM, kWmmaN, kWmmaK, half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, kWmmaM, kWmmaN, kWmmaK, half, wmma::col_major> fb;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                wmma::load_matrix_sync(fa, &s_x[0][kk * kWmmaK], kWmmaSmemLdm128);
                wmma::load_matrix_sync(fb, s_w + (wid * kWmmaN) * kWmmaSmemLdm128 + kk * kWmmaK, kWmmaSmemLdm128);
                wmma::mma_sync(acc, fa, fb, acc);
            }
        }
        __syncthreads();
    }

    if (warp_row_base < out_dim) {
        float* w_out_smem = s_out + wid * (kWmmaM * kWmmaN);
        wmma::store_matrix_sync(w_out_smem, acc, kWmmaN, wmma::mem_row_major);
        __syncwarp();
        const int total_out = t_cnt * kWmmaN;
        if (split_k == 1) {
            for (int i = lane; i < total_out; i += 32) {
                const int t = i >> 4;
                const int c = i & 15;
                const int col = warp_row_base + c;
                y_out[static_cast<size_t>(tok_offset + t) * static_cast<size_t>(out_dim) + col] =
                    w_out_smem[i] * __ldg(row_scale2 + col);
            }
        } else {
            const size_t sk_base = static_cast<size_t>(sk) * static_cast<size_t>(t_cnt) * static_cast<size_t>(out_dim);
            for (int i = lane; i < total_out; i += 32) {
                const int t = i >> 4;
                const int c = i & 15;
                const int col = warp_row_base + c;
                y_out[sk_base + static_cast<size_t>(t) * static_cast<size_t>(out_dim) + col] =
                    w_out_smem[i] * __ldg(row_scale2 + col);
            }
        }
    }
#else
    (void)x_in; (void)w_nibbles; (void)sc_fp8; (void)row_scale2; (void)y_out;
    (void)n_tok; (void)out_dim; (void)in_dim; (void)tok_offset; (void)split_k;
#endif
}

// ゼロ SMEM・ゼロ `__shfl_sync`・ゼロバンク競合の NVFP4 E2M1 -> IEEE-754 half2 直接ビット復号:
//   mag=0 -> 0x0000, mag=1 -> 0x3800 (0.5), mag=2..7 -> 0x3800 + (mag << 9) ({1,1.5,2,3,4,6})
__device__ __forceinline__ half2 decode_nvfp4_byte_to_half2(uint32_t byte_u8) {
    const uint32_t n0 = byte_u8 & 0xFu;
    const uint32_t m0 = n0 & 7u;
    const uint32_t h0 = (m0 == 0u) ? 0u
        : (((n0 & 8u) << 12) | (0x3800u + ((m0 == 1u) ? 0u : (m0 << 9))));
    const uint32_t n1 = (byte_u8 >> 4) & 0xFu;
    const uint32_t m1 = n1 & 7u;
    const uint32_t h1 = (m1 == 0u) ? 0u
        : (((n1 & 8u) << 12) | (0x3800u + ((m1 == 1u) ? 0u : (m1 << 9))));
    const uint32_t packed = h0 | (h1 << 16);
    return *reinterpret_cast<const half2*>(&packed);
}

// V7 Turbo NVFP4 block-16 WMMA TileK=128 (`KIMI_V7_SPINE_V7_TURBO` bit 1):
//   - 4スレッド/行で 64 B (2連続セクタ) コアレス読込 + 直接ビット復号 (`decode_nvfp4_byte_to_half2`) + `__hmul2`。
//   - SMEM バンク競合ゼロ、`__shfl_sync` ゼロ。
__global__ __launch_bounds__(kWmmaCtaThreads, 2)
void kernel_tp8_nvfp4_b16_wmma_tile128_splitk_v7(
    const float* __restrict__ x_in,
    const uint8_t* __restrict__ w_nibbles,
    const uint8_t* __restrict__ sc_fp8,
    const float* __restrict__ row_scale2,
    float* __restrict__ y_out,
    int32_t n_tok,
    int32_t out_dim,
    int32_t in_dim,
    int32_t tok_offset,
    int32_t split_k) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    __shared__ half  s_fp8_h[256];
    __shared__ alignas(16) half     s_x[kWmmaM][kWmmaSmemLdm128];
    __shared__ alignas(16) uint32_t s_wu_raw[(kWmmaTileN64 * kWmmaSmemLdm128) / 2];
    half*  s_w   = reinterpret_cast<half*>(s_wu_raw);
    float* s_out = reinterpret_cast<float*>(s_wu_raw);

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    s_fp8_h[tid]       = __float2half_rn(decode_fp8_e4m3fn_fast(static_cast<uint8_t>(tid)));
    s_fp8_h[tid + 128] = __float2half_rn(decode_fp8_e4m3fn_fast(static_cast<uint8_t>(tid + 128)));
    __syncthreads();

    const int cta_row_base  = static_cast<int>(blockIdx.x) * kWmmaTileN64;
    const int warp_row_base = cta_row_base + wid * kWmmaN;
    const int sk            = static_cast<int>(blockIdx.y);
    const int t_cnt         = min(kWmmaM, n_tok - tok_offset);

    const int32_t nib_row    = in_dim >> 1;
    const int32_t n_blks_row = in_dim >> 4;
    const int32_t n_tiles128 = in_dim / kWmmaTileK128;
    const int32_t t_beg      = (sk * n_tiles128) / split_k;
    const int32_t t_end      = ((sk + 1) * n_tiles128) / split_k;

    wmma::fragment<wmma::accumulator, kWmmaM, kWmmaN, kWmmaK, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    const int r_sub = tid >> 2;  // 0..31 (4 threads/row -> 64 B contiguous!)
    const int c_sub = tid & 3;   // 0..3  (16 nibble bytes = 32 elems = 2 FP4 blocks)

    for (int32_t kt = t_beg; kt < t_end; ++kt) {
        const int32_t k_off    = kt * kWmmaTileK128;
        const int32_t blk_base = kt * 8 + c_sub * 2;

        for (int idx4 = tid; idx4 < (kWmmaM * kWmmaTileK128) / 4; idx4 += kWmmaCtaThreads) {
            const int tr = idx4 >> 5;
            const int c4 = (idx4 & 31) << 2;
            half2* dst2 = reinterpret_cast<half2*>(&s_x[tr][c4]);
            if (tr < t_cnt) {
                const float4 xv = __ldg(reinterpret_cast<const float4*>(
                    x_in + static_cast<size_t>(tok_offset + tr) * static_cast<size_t>(in_dim) + k_off + c4));
                dst2[0] = __floats2half2_rn(xv.x, xv.y);
                dst2[1] = __floats2half2_rn(xv.z, xv.w);
            } else {
                const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
                dst2[0] = z2;
                dst2[1] = z2;
            }
        }

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r_loc = p * 32 + r_sub;
            const int r_glb = cta_row_base + r_loc;
            half2* w_dst2 = reinterpret_cast<half2*>(s_w + r_loc * kWmmaSmemLdm128 + c_sub * 32);
            if (r_glb < out_dim) {
                const uint4 nib = __ldg(reinterpret_cast<const uint4*>(
                    w_nibbles + static_cast<size_t>(r_glb) * static_cast<size_t>(nib_row) + (k_off >> 1) + c_sub * 16));
                const uint16_t sc2 = __ldg(reinterpret_cast<const uint16_t*>(
                    sc_fp8 + static_cast<size_t>(r_glb) * static_cast<size_t>(n_blks_row) + blk_base));
                const half2 sc_lo = __half2half2(s_fp8_h[sc2 & 0xFFu]);
                const half2 sc_hi = __half2half2(s_fp8_h[sc2 >> 8]);

                w_dst2[ 0] = __hmul2(decode_nvfp4_byte_to_half2((nib.x >>  0) & 0xFFu), sc_lo);
                w_dst2[ 1] = __hmul2(decode_nvfp4_byte_to_half2((nib.x >>  8) & 0xFFu), sc_lo);
                w_dst2[ 2] = __hmul2(decode_nvfp4_byte_to_half2((nib.x >> 16) & 0xFFu), sc_lo);
                w_dst2[ 3] = __hmul2(decode_nvfp4_byte_to_half2((nib.x >> 24) & 0xFFu), sc_lo);
                w_dst2[ 4] = __hmul2(decode_nvfp4_byte_to_half2((nib.y >>  0) & 0xFFu), sc_lo);
                w_dst2[ 5] = __hmul2(decode_nvfp4_byte_to_half2((nib.y >>  8) & 0xFFu), sc_lo);
                w_dst2[ 6] = __hmul2(decode_nvfp4_byte_to_half2((nib.y >> 16) & 0xFFu), sc_lo);
                w_dst2[ 7] = __hmul2(decode_nvfp4_byte_to_half2((nib.y >> 24) & 0xFFu), sc_lo);

                w_dst2[ 8] = __hmul2(decode_nvfp4_byte_to_half2((nib.z >>  0) & 0xFFu), sc_hi);
                w_dst2[ 9] = __hmul2(decode_nvfp4_byte_to_half2((nib.z >>  8) & 0xFFu), sc_hi);
                w_dst2[10] = __hmul2(decode_nvfp4_byte_to_half2((nib.z >> 16) & 0xFFu), sc_hi);
                w_dst2[11] = __hmul2(decode_nvfp4_byte_to_half2((nib.z >> 24) & 0xFFu), sc_hi);
                w_dst2[12] = __hmul2(decode_nvfp4_byte_to_half2((nib.w >>  0) & 0xFFu), sc_hi);
                w_dst2[13] = __hmul2(decode_nvfp4_byte_to_half2((nib.w >>  8) & 0xFFu), sc_hi);
                w_dst2[14] = __hmul2(decode_nvfp4_byte_to_half2((nib.w >> 16) & 0xFFu), sc_hi);
                w_dst2[15] = __hmul2(decode_nvfp4_byte_to_half2((nib.w >> 24) & 0xFFu), sc_hi);
            } else {
                const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
                #pragma unroll
                for (int k = 0; k < 16; ++k) w_dst2[k] = z2;
            }
        }
        __syncthreads();

        if (warp_row_base < out_dim) {
            wmma::fragment<wmma::matrix_a, kWmmaM, kWmmaN, kWmmaK, half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, kWmmaM, kWmmaN, kWmmaK, half, wmma::col_major> fb;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                wmma::load_matrix_sync(fa, &s_x[0][kk * kWmmaK], kWmmaSmemLdm128);
                wmma::load_matrix_sync(fb, s_w + (wid * kWmmaN) * kWmmaSmemLdm128 + kk * kWmmaK, kWmmaSmemLdm128);
                wmma::mma_sync(acc, fa, fb, acc);
            }
        }
        __syncthreads();
    }

    if (warp_row_base < out_dim) {
        float* w_out_smem = s_out + wid * (kWmmaM * kWmmaN);
        wmma::store_matrix_sync(w_out_smem, acc, kWmmaN, wmma::mem_row_major);
        __syncwarp();
        const int total_out = t_cnt * kWmmaN;
        if (split_k == 1) {
            for (int i = lane; i < total_out; i += 32) {
                const int t = i >> 4;
                const int c = i & 15;
                const int col = warp_row_base + c;
                y_out[static_cast<size_t>(tok_offset + t) * static_cast<size_t>(out_dim) + col] =
                    w_out_smem[i] * __ldg(row_scale2 + col);
            }
        } else {
            const size_t sk_base = static_cast<size_t>(sk) * static_cast<size_t>(t_cnt) * static_cast<size_t>(out_dim);
            for (int i = lane; i < total_out; i += 32) {
                const int t = i >> 4;
                const int c = i & 15;
                const int col = warp_row_base + c;
                y_out[sk_base + static_cast<size_t>(t) * static_cast<size_t>(out_dim) + col] =
                    w_out_smem[i] * __ldg(row_scale2 + col);
            }
        }
    }
#else
    (void)x_in; (void)w_nibbles; (void)sc_fp8; (void)row_scale2; (void)y_out;
    (void)n_tok; (void)out_dim; (void)in_dim; (void)tok_offset; (void)split_k;
#endif
}

// V7 Turbo NVFP4 block-16 WMMA TileK=64 (`KIMI_V7_SPINE_V7_TURBO` bit 1):
__global__ __launch_bounds__(kWmmaCtaThreads, 4)
void kernel_tp8_nvfp4_b16_wmma_tile64_splitk_v7(
    const float* __restrict__ x_in,
    const uint8_t* __restrict__ w_nibbles,
    const uint8_t* __restrict__ sc_fp8,
    const float* __restrict__ row_scale2,
    float* __restrict__ y_out,
    int32_t n_tok,
    int32_t out_dim,
    int32_t in_dim,
    int32_t tok_offset,
    int32_t split_k) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    __shared__ half  s_fp8_h[256];
    __shared__ alignas(16) half     s_x[kWmmaM][kWmmaSmemLdm64];
    __shared__ alignas(16) uint32_t s_wu_raw[(kWmmaTileN64 * kWmmaSmemLdm64) / 2];
    half*  s_w   = reinterpret_cast<half*>(s_wu_raw);
    float* s_out = reinterpret_cast<float*>(s_wu_raw);

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    s_fp8_h[tid]       = __float2half_rn(decode_fp8_e4m3fn_fast(static_cast<uint8_t>(tid)));
    s_fp8_h[tid + 128] = __float2half_rn(decode_fp8_e4m3fn_fast(static_cast<uint8_t>(tid + 128)));
    __syncthreads();

    const int cta_row_base  = static_cast<int>(blockIdx.x) * kWmmaTileN64;
    const int warp_row_base = cta_row_base + wid * kWmmaN;
    const int sk            = static_cast<int>(blockIdx.y);
    const int t_cnt         = min(kWmmaM, n_tok - tok_offset);

    const int32_t nib_row   = in_dim >> 1;
    const int32_t n_blks    = in_dim >> 4;
    const int32_t n_tiles64 = in_dim / kWmmaTileK64;
    const int32_t t_beg     = (sk * n_tiles64) / split_k;
    const int32_t t_end     = ((sk + 1) * n_tiles64) / split_k;

    wmma::fragment<wmma::accumulator, kWmmaM, kWmmaN, kWmmaK, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    const int x_row   = tid >> 3;
    const int x_c0    = (tid & 7) << 2;
    const int r_loc   = tid >> 1;
    const int h_idx   = tid & 1;
    const int r_glb   = cta_row_base + r_loc;
    const bool r_valid = (r_glb < out_dim);

    for (int32_t kt = t_beg; kt < t_end; ++kt) {
        const int32_t k_off    = kt * kWmmaTileK64;
        const int32_t blk_base = kt * 4 + h_idx * 2;

        if (x_row < t_cnt) {
            const float* x_base = x_in + static_cast<size_t>(tok_offset + x_row) * static_cast<size_t>(in_dim) + k_off;
            const float4 x0 = __ldg(reinterpret_cast<const float4*>(x_base + x_c0));
            const float4 x1 = __ldg(reinterpret_cast<const float4*>(x_base + 32 + x_c0));
            half2* sx0 = reinterpret_cast<half2*>(&s_x[x_row][x_c0]);
            half2* sx1 = reinterpret_cast<half2*>(&s_x[x_row][32 + x_c0]);
            sx0[0] = __floats2half2_rn(x0.x, x0.y);
            sx0[1] = __floats2half2_rn(x0.z, x0.w);
            sx1[0] = __floats2half2_rn(x1.x, x1.y);
            sx1[1] = __floats2half2_rn(x1.z, x1.w);
        } else {
            const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
            half2* sx0 = reinterpret_cast<half2*>(&s_x[x_row][x_c0]);
            half2* sx1 = reinterpret_cast<half2*>(&s_x[x_row][32 + x_c0]);
            sx0[0] = z2; sx0[1] = z2;
            sx1[0] = z2; sx1[1] = z2;
        }

        half2* w_dst2 = reinterpret_cast<half2*>(s_w + r_loc * kWmmaSmemLdm64 + h_idx * 32);
        if (r_valid) {
            const uint4 nib = __ldg(reinterpret_cast<const uint4*>(
                w_nibbles + static_cast<size_t>(r_glb) * static_cast<size_t>(nib_row) + (k_off >> 1) + h_idx * 16));
            const uint16_t sc2 = __ldg(reinterpret_cast<const uint16_t*>(
                sc_fp8 + static_cast<size_t>(r_glb) * static_cast<size_t>(n_blks) + blk_base));
            const half2 sc_lo = __half2half2(s_fp8_h[sc2 & 0xFFu]);
            const half2 sc_hi = __half2half2(s_fp8_h[sc2 >> 8]);

            w_dst2[ 0] = __hmul2(decode_nvfp4_byte_to_half2((nib.x >>  0) & 0xFFu), sc_lo);
            w_dst2[ 1] = __hmul2(decode_nvfp4_byte_to_half2((nib.x >>  8) & 0xFFu), sc_lo);
            w_dst2[ 2] = __hmul2(decode_nvfp4_byte_to_half2((nib.x >> 16) & 0xFFu), sc_lo);
            w_dst2[ 3] = __hmul2(decode_nvfp4_byte_to_half2((nib.x >> 24) & 0xFFu), sc_lo);
            w_dst2[ 4] = __hmul2(decode_nvfp4_byte_to_half2((nib.y >>  0) & 0xFFu), sc_lo);
            w_dst2[ 5] = __hmul2(decode_nvfp4_byte_to_half2((nib.y >>  8) & 0xFFu), sc_lo);
            w_dst2[ 6] = __hmul2(decode_nvfp4_byte_to_half2((nib.y >> 16) & 0xFFu), sc_lo);
            w_dst2[ 7] = __hmul2(decode_nvfp4_byte_to_half2((nib.y >> 24) & 0xFFu), sc_lo);

            w_dst2[ 8] = __hmul2(decode_nvfp4_byte_to_half2((nib.z >>  0) & 0xFFu), sc_hi);
            w_dst2[ 9] = __hmul2(decode_nvfp4_byte_to_half2((nib.z >>  8) & 0xFFu), sc_hi);
            w_dst2[10] = __hmul2(decode_nvfp4_byte_to_half2((nib.z >> 16) & 0xFFu), sc_hi);
            w_dst2[11] = __hmul2(decode_nvfp4_byte_to_half2((nib.z >> 24) & 0xFFu), sc_hi);
            w_dst2[12] = __hmul2(decode_nvfp4_byte_to_half2((nib.w >>  0) & 0xFFu), sc_hi);
            w_dst2[13] = __hmul2(decode_nvfp4_byte_to_half2((nib.w >>  8) & 0xFFu), sc_hi);
            w_dst2[14] = __hmul2(decode_nvfp4_byte_to_half2((nib.w >> 16) & 0xFFu), sc_hi);
            w_dst2[15] = __hmul2(decode_nvfp4_byte_to_half2((nib.w >> 24) & 0xFFu), sc_hi);
        } else {
            const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
            #pragma unroll
            for (int k = 0; k < 16; ++k) w_dst2[k] = z2;
        }
        __syncthreads();

        if (warp_row_base < out_dim) {
            wmma::fragment<wmma::matrix_a, kWmmaM, kWmmaN, kWmmaK, half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, kWmmaM, kWmmaN, kWmmaK, half, wmma::col_major> fb;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wmma::load_matrix_sync(fa, &s_x[0][kk * kWmmaK], kWmmaSmemLdm64);
                wmma::load_matrix_sync(fb, s_w + (wid * kWmmaN) * kWmmaSmemLdm64 + kk * kWmmaK, kWmmaSmemLdm64);
                wmma::mma_sync(acc, fa, fb, acc);
            }
        }
        __syncthreads();
    }

    if (warp_row_base < out_dim) {
        float* w_out_smem = s_out + wid * (kWmmaM * kWmmaN);
        wmma::store_matrix_sync(w_out_smem, acc, kWmmaN, wmma::mem_row_major);
        __syncwarp();
        const int total_out = t_cnt * kWmmaN;
        if (split_k == 1) {
            for (int i = lane; i < total_out; i += 32) {
                const int t = i >> 4;
                const int c = i & 15;
                const int col = warp_row_base + c;
                y_out[static_cast<size_t>(tok_offset + t) * static_cast<size_t>(out_dim) + col] =
                    w_out_smem[i] * __ldg(row_scale2 + col);
            }
        } else {
            const size_t sk_base = static_cast<size_t>(sk) * static_cast<size_t>(t_cnt) * static_cast<size_t>(out_dim);
            for (int i = lane; i < total_out; i += 32) {
                const int t = i >> 4;
                const int c = i & 15;
                const int col = warp_row_base + c;
                y_out[sk_base + static_cast<size_t>(t) * static_cast<size_t>(out_dim) + col] =
                    w_out_smem[i] * __ldg(row_scale2 + col);
            }
        }
    }
#else
    (void)x_in; (void)w_nibbles; (void)sc_fp8; (void)row_scale2; (void)y_out;
    (void)n_tok; (void)out_dim; (void)in_dim; (void)tok_offset; (void)split_k;
#endif
}

// NVFP4 block-16 WMMA `TileK=64` + Split-K (`in_dim % 64 == 0`, `out_dim % 16 == 0`, `T >= 1`)
// TP8 列分割 `routed_expert_up_proj [7168, 448]` (448 = 7 * 64) を V100 Tensor Core で全速実行する!
__global__ __launch_bounds__(kWmmaCtaThreads, 4)
void kernel_tp8_nvfp4_b16_wmma_tile64_splitk(
    const float* __restrict__ x_in,          // [n_tok, in_dim]
    const uint8_t* __restrict__ w_nibbles,   // [out_dim, in_dim / 2]
    const uint8_t* __restrict__ sc_fp8,      // [out_dim, in_dim / 16]
    const float* __restrict__ row_scale2,    // [out_dim]
    float* __restrict__ y_out,               // [n_tok, out_dim] (sk==1) or [split_k, t_cnt, out_dim]
    int32_t n_tok,
    int32_t out_dim,
    int32_t in_dim,
    int32_t tok_offset,
    int32_t split_k) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    __shared__ float s_fp8[256];
    __shared__ alignas(16) half     s_x[kWmmaM][kWmmaSmemLdm64];
    __shared__ alignas(16) uint32_t s_wu_raw[(kWmmaTileN64 * kWmmaSmemLdm64) / 2];
    half*  s_w   = reinterpret_cast<half*>(s_wu_raw);
    float* s_out = reinterpret_cast<float*>(s_wu_raw);

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    s_fp8[tid]       = decode_fp8_e4m3fn_fast(static_cast<uint8_t>(tid));
    s_fp8[tid + 128] = decode_fp8_e4m3fn_fast(static_cast<uint8_t>(tid + 128));
    __syncthreads();

    const float my_fp4      = kimi_v7::decode_nvfp4_e2m1(lane & 15);
    const int cta_row_base  = static_cast<int>(blockIdx.x) * kWmmaTileN64;
    const int warp_row_base = cta_row_base + wid * kWmmaN;
    const int sk            = static_cast<int>(blockIdx.y);
    const int t_cnt         = min(kWmmaM, n_tok - tok_offset);

    const int32_t nib_row   = in_dim >> 1;
    const int32_t n_blks    = in_dim >> 4;
    const int32_t n_tiles64 = in_dim / kWmmaTileK64;
    const int32_t t_beg     = (sk * n_tiles64) / split_k;
    const int32_t t_end     = ((sk + 1) * n_tiles64) / split_k;

    wmma::fragment<wmma::accumulator, kWmmaM, kWmmaN, kWmmaK, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    const int x_row   = tid >> 3;
    const int x_c0    = (tid & 7) << 2;
    const int r_loc   = tid >> 1;  // 0..63
    const int h_idx   = tid & 1;   // 0..1 (16 nibble bytes = 32 elements = 1 x uint4 per thread)
    const int r_glb   = cta_row_base + r_loc;
    const bool r_valid = (r_glb < out_dim);

    for (int32_t kt = t_beg; kt < t_end; ++kt) {
        const int32_t k_off    = kt * kWmmaTileK64;
        const int32_t blk_base = kt * 4 + h_idx * 2;

        if (x_row < t_cnt) {
            const float* x_base = x_in + static_cast<size_t>(tok_offset + x_row) * static_cast<size_t>(in_dim) + k_off;
            const float4 x0 = __ldg(reinterpret_cast<const float4*>(x_base + x_c0));
            const float4 x1 = __ldg(reinterpret_cast<const float4*>(x_base + 32 + x_c0));
            half2* sx0 = reinterpret_cast<half2*>(&s_x[x_row][x_c0]);
            half2* sx1 = reinterpret_cast<half2*>(&s_x[x_row][32 + x_c0]);
            sx0[0] = __floats2half2_rn(x0.x, x0.y);
            sx0[1] = __floats2half2_rn(x0.z, x0.w);
            sx1[0] = __floats2half2_rn(x1.x, x1.y);
            sx1[1] = __floats2half2_rn(x1.z, x1.w);
        } else {
            const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
            half2* sx0 = reinterpret_cast<half2*>(&s_x[x_row][x_c0]);
            half2* sx1 = reinterpret_cast<half2*>(&s_x[x_row][32 + x_c0]);
            sx0[0] = z2; sx0[1] = z2;
            sx1[0] = z2; sx1[1] = z2;
        }

        const uint8_t* nib_ptr = w_nibbles + static_cast<size_t>(r_valid ? r_glb : 0) * static_cast<size_t>(nib_row) + (k_off >> 1) + h_idx * 16;
        const uint8_t* sc_ptr  = sc_fp8    + static_cast<size_t>(r_valid ? r_glb : 0) * static_cast<size_t>(n_blks) + blk_base;
        uint4 p = {0u, 0u, 0u, 0u};
        uint8_t sc_b0 = 0u, sc_b1 = 0u;
        if (r_valid) {
            p     = __ldg(reinterpret_cast<const uint4*>(nib_ptr));
            sc_b0 = __ldg(sc_ptr + 0);
            sc_b1 = __ldg(sc_ptr + 1);
        }
        const uint32_t nib_words[4] = {p.x, p.y, p.z, p.w};
        const float sc_vals[2] = {r_valid ? s_fp8[sc_b0] : 0.0f, r_valid ? s_fp8[sc_b1] : 0.0f};
        half2* w_dst2 = reinterpret_cast<half2*>(s_w + r_loc * kWmmaSmemLdm64 + h_idx * 32);

        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            const float sc = sc_vals[b];
            #pragma unroll
            for (int hw = 0; hw < 2; ++hw) {
                const uint32_t u = nib_words[b * 2 + hw];
                const float v0 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >>  0) & 0xFu)) * sc;
                const float v1 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >>  4) & 0xFu)) * sc;
                const float v2 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >>  8) & 0xFu)) * sc;
                const float v3 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >> 12) & 0xFu)) * sc;
                const float v4 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >> 16) & 0xFu)) * sc;
                const float v5 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >> 20) & 0xFu)) * sc;
                const float v6 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >> 24) & 0xFu)) * sc;
                const float v7 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >> 28) & 0xFu)) * sc;
                const int d_off = b * 8 + hw * 4;
                w_dst2[d_off + 0] = __floats2half2_rn(v0, v1);
                w_dst2[d_off + 1] = __floats2half2_rn(v2, v3);
                w_dst2[d_off + 2] = __floats2half2_rn(v4, v5);
                w_dst2[d_off + 3] = __floats2half2_rn(v6, v7);
            }
        }
        __syncthreads();

        if (warp_row_base < out_dim) {
            wmma::fragment<wmma::matrix_a, kWmmaM, kWmmaN, kWmmaK, half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, kWmmaM, kWmmaN, kWmmaK, half, wmma::col_major> fb;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wmma::load_matrix_sync(fa, &s_x[0][kk * kWmmaK], kWmmaSmemLdm64);
                wmma::load_matrix_sync(fb, s_w + (wid * kWmmaN) * kWmmaSmemLdm64 + kk * kWmmaK, kWmmaSmemLdm64);
                wmma::mma_sync(acc, fa, fb, acc);
            }
        }
        __syncthreads();
    }

    if (warp_row_base < out_dim) {
        float* w_out_smem = s_out + wid * (kWmmaM * kWmmaN);
        wmma::store_matrix_sync(w_out_smem, acc, kWmmaN, wmma::mem_row_major);
        __syncwarp();
        const int total_out = t_cnt * kWmmaN;
        if (split_k == 1) {
            for (int i = lane; i < total_out; i += 32) {
                const int t = i >> 4;
                const int c = i & 15;
                const int col = warp_row_base + c;
                y_out[static_cast<size_t>(tok_offset + t) * static_cast<size_t>(out_dim) + col] =
                    w_out_smem[i] * __ldg(row_scale2 + col);
            }
        } else {
            const size_t sk_base = static_cast<size_t>(sk) * static_cast<size_t>(t_cnt) * static_cast<size_t>(out_dim);
            for (int i = lane; i < total_out; i += 32) {
                const int t = i >> 4;
                const int c = i & 15;
                const int col = warp_row_base + c;
                y_out[sk_base + static_cast<size_t>(t) * static_cast<size_t>(out_dim) + col] =
                    w_out_smem[i] * __ldg(row_scale2 + col);
            }
        }
    }
#else
    (void)x_in; (void)w_nibbles; (void)sc_fp8; (void)row_scale2; (void)y_out;
    (void)n_tok; (void)out_dim; (void)in_dim; (void)tok_offset; (void)split_k;
#endif
}


// INT8-g128 SIMT フォールバック (`out_dim % 16 != 0` の `b_proj [12, 7168]` 等向け・<1>/<8> ビット一致)
template <int kTileT>
__global__ void kernel_tp8_int8_g128_simt_linear(
    const float* __restrict__ x_in,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ s_f32,
    float* __restrict__ y_out,
    int32_t n_tok,
    int32_t out_dim,
    int32_t in_dim,
    int32_t tok_offset) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * kLinearWarpsPerCta + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= out_dim) return;

    const int t_cnt = min(kTileT, n_tok - tok_offset);
    float acc[kTileT];
    #pragma unroll
    for (int t = 0; t < kTileT; ++t) acc[t] = 0.0f;

    const int32_t n_groups = in_dim / kInt8GroupSize;
    const uint32_t* w_row4 = reinterpret_cast<const uint32_t*>(w_i8 + static_cast<size_t>(row) * static_cast<size_t>(in_dim));
    const float* s_row = s_f32 + static_cast<size_t>(row) * static_cast<size_t>(n_groups);

    for (int32_t g = 0; g < n_groups; ++g) {
        const float sc = __ldg(s_row + g);
        const int32_t vec_idx = g * 32 + lane;
        const uint32_t wq = __ldg(w_row4 + vec_idx);
        const float w0 = static_cast<float>(static_cast<int8_t>((wq >>  0) & 0xFFu));
        const float w1 = static_cast<float>(static_cast<int8_t>((wq >>  8) & 0xFFu));
        const float w2 = static_cast<float>(static_cast<int8_t>((wq >> 16) & 0xFFu));
        const float w3 = static_cast<float>(static_cast<int8_t>((wq >> 24) & 0xFFu));
        const int32_t col = vec_idx * 4;
        #pragma unroll
        for (int t = 0; t < kTileT; ++t) {
            if (t < t_cnt) {
                const float4 xv = __ldg(reinterpret_cast<const float4*>(
                    x_in + static_cast<size_t>(tok_offset + t) * static_cast<size_t>(in_dim) + col));
                const float d = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, w3 * xv.w)));
                acc[t] = fmaf(d, sc, acc[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < kTileT; ++t) {
        if (t < t_cnt) {
            float s = acc[t];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
            if (lane == 0) {
                y_out[static_cast<size_t>(tok_offset + t) * static_cast<size_t>(out_dim) + row] = s;
            }
        }
    }
}

// NVFP4 block-16 SIMT フォールバック (非 WMMA アライメント時向け・<1>/<8> ビット一致)
template <int kTileT>
__global__ void kernel_tp8_nvfp4_b16_simt_linear(
    const float* __restrict__ x_in,
    const uint8_t* __restrict__ w_nibbles,
    const uint8_t* __restrict__ sc_fp8,
    const float* __restrict__ row_scale2,
    float* __restrict__ y_out,
    int32_t n_tok,
    int32_t out_dim,
    int32_t in_dim,
    int32_t tok_offset) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * kLinearWarpsPerCta + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= out_dim) return;

    const float my_fp4 = kimi_v7::decode_nvfp4_e2m1(lane & 15);
    const int t_cnt    = min(kTileT, n_tok - tok_offset);
    const int32_t n_blks = in_dim >> 4;
    const uint8_t* nib_r = w_nibbles + static_cast<size_t>(row) * static_cast<size_t>(in_dim >> 1);
    const uint8_t* sc_r  = sc_fp8    + static_cast<size_t>(row) * static_cast<size_t>(n_blks);

    float acc[kTileT];
    #pragma unroll
    for (int t = 0; t < kTileT; ++t) acc[t] = 0.0f;

    for (int32_t blk_base = 0; blk_base < n_blks; blk_base += 32) {
        const int32_t blk = blk_base + lane;
        const bool valid = (blk < n_blks);
        uint32_t w_lo = 0u, w_hi = 0u;
        float sc = 0.0f;
        if (valid) {
            const uint32_t* np = reinterpret_cast<const uint32_t*>(nib_r + blk * 8);
            w_lo = __ldg(np + 0);
            w_hi = __ldg(np + 1);
            sc   = decode_fp8_e4m3fn_fast(__ldg(sc_r + blk));
        }
        const uint32_t words[2] = {w_lo, w_hi};
        float wv[16];
        #pragma unroll
        for (int wi = 0; wi < 2; ++wi) {
            const uint32_t u = words[wi];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                wv[wi * 8 + k] = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >> (k * 4)) & 0xFu));
            }
        }
        if (valid) {
            #pragma unroll
            for (int t = 0; t < kTileT; ++t) {
                if (t < t_cnt) {
                    const float* xt = x_in + static_cast<size_t>(tok_offset + t) * static_cast<size_t>(in_dim) + blk * 16;
                    float d = 0.0f;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float4 xv = __ldg(reinterpret_cast<const float4*>(xt + q * 4));
                        d = fmaf(wv[q * 4 + 0], xv.x, d);
                        d = fmaf(wv[q * 4 + 1], xv.y, d);
                        d = fmaf(wv[q * 4 + 2], xv.z, d);
                        d = fmaf(wv[q * 4 + 3], xv.w, d);
                    }
                    acc[t] = fmaf(d, sc, acc[t]);
                }
            }
        }
    }

    const float rs2 = __ldg(row_scale2 + row);
    #pragma unroll
    for (int t = 0; t < kTileT; ++t) {
        if (t < t_cnt) {
            float s = acc[t];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
            if (lane == 0) {
                y_out[static_cast<size_t>(tok_offset + t) * static_cast<size_t>(out_dim) + row] = s * rs2;
            }
        }
    }
}

template <int kTileT>
__global__ void kernel_tp8_mxfp8_simt_linear(
    const float* __restrict__ x_in,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ s_e8m0,
    float* __restrict__ y_out,
    int32_t n_tok,
    int32_t out_dim,
    int32_t in_dim,
    int32_t tok_offset) {
    __shared__ float s_fp8[256];
    if (threadIdx.x < 256) {
        s_fp8[threadIdx.x] = decode_fp8_e4m3fn(static_cast<uint8_t>(threadIdx.x));
    }
    __syncthreads();

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= out_dim) return;

    const int t_cnt = min(kTileT, n_tok - tok_offset);
    float acc[kTileT];
    #pragma unroll
    for (int t = 0; t < kTileT; ++t) acc[t] = 0.0f;

    const int n_blocks = in_dim / kMxfp8GroupSize;
    const uint8_t* w_row = w_fp8 + static_cast<size_t>(row) * static_cast<size_t>(in_dim);
    const uint8_t* s_row = s_e8m0 + static_cast<size_t>(row) * static_cast<size_t>(n_blocks);

    for (int blk = lane; blk < n_blocks; blk += 32) {
        const float sc = decode_e8m0_fast(s_row[blk]);
        const uint4 p0 = *reinterpret_cast<const uint4*>(w_row + blk * 32 + 0);
        const uint4 p1 = *reinterpret_cast<const uint4*>(w_row + blk * 32 + 16);
        const uint32_t words[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
        float wv[32];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t u = words[i];
            wv[i * 4 + 0] = s_fp8[(u >>  0) & 0xFFu];
            wv[i * 4 + 1] = s_fp8[(u >>  8) & 0xFFu];
            wv[i * 4 + 2] = s_fp8[(u >> 16) & 0xFFu];
            wv[i * 4 + 3] = s_fp8[(u >> 24) & 0xFFu];
        }
        const int col = blk * 32;
        #pragma unroll
        for (int t = 0; t < kTileT; ++t) {
            if (t < t_cnt) {
                const float4* xt4 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(tok_offset + t) * in_dim + col);
                float d = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float4 xv = xt4[i];
                    d = fmaf(wv[i * 4 + 0], xv.x, fmaf(wv[i * 4 + 1], xv.y, fmaf(wv[i * 4 + 2], xv.z, fmaf(wv[i * 4 + 3], xv.w, d))));
                }
                acc[t] = fmaf(d, sc, acc[t]);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < kTileT; ++t) {
        if (t < t_cnt) {
            float s = acc[t];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
            if (lane == 0) {
                y_out[static_cast<size_t>(tok_offset + t) * static_cast<size_t>(out_dim) + row] = s;
            }
        }
    }
}

template <int kTileT>
__global__ void kernel_tp8_bf16_simt_linear(
    const float* __restrict__ x_in,
    const uint16_t* __restrict__ w_bf16,
    float* __restrict__ y_out,
    int32_t n_tok,
    int32_t out_dim,
    int32_t in_dim,
    int32_t tok_offset) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= out_dim) return;

    const int t_cnt = min(kTileT, n_tok - tok_offset);
    float acc[kTileT];
    #pragma unroll
    for (int t = 0; t < kTileT; ++t) acc[t] = 0.0f;

    const uint16_t* w_row = w_bf16 + static_cast<size_t>(row) * static_cast<size_t>(in_dim);
    if ((in_dim & 7) == 0) {
        const int vec_n = in_dim >> 3;
        const uint4* w_v4 = reinterpret_cast<const uint4*>(w_row);
        for (int v = lane; v < vec_n; v += 32) {
            const uint4 wp = __ldg(w_v4 + v);
            const float w0 = bf16_u16_to_f32(static_cast<uint16_t>(wp.x & 0xFFFFu));
            const float w1 = bf16_u16_to_f32(static_cast<uint16_t>(wp.x >> 16));
            const float w2 = bf16_u16_to_f32(static_cast<uint16_t>(wp.y & 0xFFFFu));
            const float w3 = bf16_u16_to_f32(static_cast<uint16_t>(wp.y >> 16));
            const float w4 = bf16_u16_to_f32(static_cast<uint16_t>(wp.z & 0xFFFFu));
            const float w5 = bf16_u16_to_f32(static_cast<uint16_t>(wp.z >> 16));
            const float w6 = bf16_u16_to_f32(static_cast<uint16_t>(wp.w & 0xFFFFu));
            const float w7 = bf16_u16_to_f32(static_cast<uint16_t>(wp.w >> 16));
            const int col = v << 3;
            #pragma unroll
            for (int t = 0; t < kTileT; ++t) {
                if (t < t_cnt) {
                    const float* xt = x_in + static_cast<size_t>(tok_offset + t) * in_dim + col;
                    const float4 x0 = *reinterpret_cast<const float4*>(xt + 0);
                    const float4 x1 = *reinterpret_cast<const float4*>(xt + 4);
                    acc[t] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w, acc[t]))));
                    acc[t] = fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, acc[t]))));
                }
            }
        }
    } else {
        for (int col = lane; col < in_dim; col += 32) {
            const float wv = bf16_u16_to_f32(w_row[col]);
            #pragma unroll
            for (int t = 0; t < kTileT; ++t) {
                if (t < t_cnt) acc[t] = fmaf(wv, x_in[static_cast<size_t>(tok_offset + t) * in_dim + col], acc[t]);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < kTileT; ++t) {
        if (t < t_cnt) {
            float s = acc[t];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
            if (lane == 0) {
                y_out[static_cast<size_t>(tok_offset + t) * static_cast<size_t>(out_dim) + row] = s;
            }
        }
    }
}

template <int kTileT>
__global__ void kernel_tp8_f32_simt_linear(
    const float* __restrict__ x_in,
    const float* __restrict__ w_f32,
    float* __restrict__ y_out,
    int32_t n_tok,
    int32_t out_dim,
    int32_t in_dim,
    int32_t tok_offset) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= out_dim) return;

    const int t_cnt = min(kTileT, n_tok - tok_offset);
    float acc[kTileT];
    #pragma unroll
    for (int t = 0; t < kTileT; ++t) acc[t] = 0.0f;

    const float* w_row = w_f32 + static_cast<size_t>(row) * static_cast<size_t>(in_dim);
    if ((in_dim & 3) == 0) {
        const int vec_n = in_dim >> 2;
        const float4* w_v4 = reinterpret_cast<const float4*>(w_row);
        for (int v = lane; v < vec_n; v += 32) {
            const float4 wv = __ldg(w_v4 + v);
            const int col = v << 2;
            #pragma unroll
            for (int t = 0; t < kTileT; ++t) {
                if (t < t_cnt) {
                    const float4 xv = __ldg(reinterpret_cast<const float4*>(
                        x_in + static_cast<size_t>(tok_offset + t) * in_dim + col));
                    acc[t] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[t]))));
                }
            }
        }
    } else {
        for (int col = lane; col < in_dim; col += 32) {
            const float wv = __ldg(w_row + col);
            #pragma unroll
            for (int t = 0; t < kTileT; ++t) {
                if (t < t_cnt) acc[t] = fmaf(wv, x_in[static_cast<size_t>(tok_offset + t) * in_dim + col], acc[t]);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < kTileT; ++t) {
        if (t < t_cnt) {
            float s = acc[t];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
            if (lane == 0) {
                y_out[static_cast<size_t>(tok_offset + t) * static_cast<size_t>(out_dim) + row] = s;
            }
        }
    }
}

// ============================================================================
// 4. Local-Head (`h_loc = 96 / n_gpus`) KDA Kernels + Tree Gather/Scatter
// ============================================================================
struct Tp8NodeIdList {
    int32_t ids[kKimiTreeMaxNodes];
};

__global__ void kernel_tp8_kda_prep_gates(
    float* __restrict__ g1_io,
    float* __restrict__ beta_io,
    const float* __restrict__ dt_bias,
    const float* __restrict__ exp_a_log,
    float gate_lower_bound,
    int32_t n_tok,
    int32_t h_loc) {
    const int32_t inner_loc = h_loc * kTp8KdaHeadDim;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total_g1 = static_cast<size_t>(n_tok) * static_cast<size_t>(inner_loc);
    if (i < total_g1) {
        const int32_t c = static_cast<int32_t>(i % static_cast<size_t>(inner_loc));
        const int32_t h = c / kTp8KdaHeadDim;
        const float val = exp_a_log[h] * (g1_io[i] + dt_bias[c]);
        const float vc = fminf(fmaxf(val, -kSigmoidClipVal), kSigmoidClipVal);
        g1_io[i] = gate_lower_bound * (1.0f / (1.0f + expf(-vc)));
    }
    const size_t total_beta = static_cast<size_t>(n_tok) * static_cast<size_t>(h_loc);
    if (i < total_beta) {
        const float bv = beta_io[i];
        const float bc = fminf(fmaxf(bv, -kSigmoidClipVal), kSigmoidClipVal);
        beta_io[i] = 1.0f / (1.0f + expf(-bc));
    }
}

__global__ void kernel_tp8_kda_conv1d_silu_l2(
    float* __restrict__ q_io,
    float* __restrict__ k_io,
    float* __restrict__ v_io,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    int32_t n_tok,
    int32_t h_loc) {
    __shared__ float s_red[kTp8KdaHeadDim];

    const int h = static_cast<int>(blockIdx.x);
    const int stream_id = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    const int inner_loc = h_loc * kTp8KdaHeadDim;
    const int c = h * kTp8KdaHeadDim + d;
    const bool do_l2_norm = (stream_id < 2);

    float* io_buf = (stream_id == 0) ? q_io : ((stream_id == 1) ? k_io : v_io);
    const float4 w4 = *reinterpret_cast<const float4*>(
        conv_w + (static_cast<size_t>(stream_id) * static_cast<size_t>(inner_loc) + c) * kTp8KdaConvKernel);
    const size_t conv_elems_stream = static_cast<size_t>(kKdaConvStateFrames) * static_cast<size_t>(inner_loc);
    float* st_base = conv_state + static_cast<size_t>(stream_id) * conv_elems_stream;

    float s0 = st_base[0 * inner_loc + c];
    float s1 = st_base[1 * inner_loc + c];
    float s2 = st_base[2 * inner_loc + c];

    for (int t = 0; t < n_tok; ++t) {
        const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(inner_loc) + c;
        const float x_cur = io_buf[idx];
        const float v = fmaf(s0, w4.x, fmaf(s1, w4.y, fmaf(s2, w4.z, x_cur * w4.w)));
        const float vc = fminf(fmaxf(v, -kSigmoidClipVal), kSigmoidClipVal);
        float out_v = v * (1.0f / (1.0f + expf(-vc)));

        s0 = s1;
        s1 = s2;
        s2 = x_cur;

        if (do_l2_norm) {
            s_red[d] = out_v * out_v;
            __syncthreads();
            for (int stride = 64; stride > 0; stride >>= 1) {
                if (d < stride) s_red[d] += s_red[d + stride];
                __syncthreads();
            }
            out_v *= rsqrtf(s_red[0] + kRmsNormEps);
            __syncthreads();
        }
        io_buf[idx] = out_v;
    }

    st_base[0 * inner_loc + c] = s0;
    st_base[1 * inner_loc + c] = s1;
    st_base[2 * inner_loc + c] = s2;
}

__global__ void kernel_tp8_kda_delta_recurrence(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ g1_in,
    const float* __restrict__ beta_in,
    const float* __restrict__ o_norm_w,
    const float* __restrict__ g2_in,
    float* __restrict__ state_s,
    float* __restrict__ out_gated,
    int32_t n_tok,
    int32_t h_loc) {
    __shared__ float s_q[kTp8KdaHeadDim];
    __shared__ float s_k[kTp8KdaHeadDim];
    __shared__ float s_decay[kTp8KdaHeadDim];
    __shared__ float s_norm_red[kTp8KdaHeadDim];

    const int h = static_cast<int>(blockIdx.x);
    const int v = static_cast<int>(threadIdx.x);
    const float q_scale = 1.0f / sqrtf(static_cast<float>(kTp8KdaHeadDim));
    const float ow = o_norm_w[v];
    float* s_head = state_s + static_cast<size_t>(h) * kTp8KdaHeadDim * kTp8KdaHeadDim;

    for (int t = 0; t < n_tok; ++t) {
        const size_t hv_off = (static_cast<size_t>(t) * static_cast<size_t>(h_loc) + h) * kTp8KdaHeadDim + v;
        s_q[v] = q_in[hv_off] * q_scale;
        s_k[v] = k_in[hv_off];
        s_decay[v] = expf(g1_in[hv_off]);
        const float vt = v_in[hv_off];
        const float bt = beta_in[static_cast<size_t>(t) * static_cast<size_t>(h_loc) + h];
        const float g2v = g2_in[hv_off];
        __syncthreads();

        float kv_pred = 0.0f;
        for (int k = 0; k < kTp8KdaHeadDim; ++k) {
            const float sv = s_head[k * kTp8KdaHeadDim + v] * s_decay[k];
            s_head[k * kTp8KdaHeadDim + v] = sv;
            kv_pred = fmaf(sv, s_k[k], kv_pred);
        }
        const float delta_v = bt * (vt - kv_pred);

        float out_v = 0.0f;
        for (int k = 0; k < kTp8KdaHeadDim; ++k) {
            const float sn = fmaf(s_k[k], delta_v, s_head[k * kTp8KdaHeadDim + v]);
            s_head[k * kTp8KdaHeadDim + v] = sn;
            out_v = fmaf(sn, s_q[k], out_v);
        }

        s_norm_red[v] = out_v * out_v;
        __syncthreads();
        for (int stride = 64; stride > 0; stride >>= 1) {
            if (v < stride) s_norm_red[v] += s_norm_red[v + stride];
            __syncthreads();
        }
        const float inv_rms = rsqrtf(s_norm_red[0] * (1.0f / static_cast<float>(kTp8KdaHeadDim)) + kRmsNormEps);
        const float sig_g2 = 1.0f / (1.0f + expf(-fminf(fmaxf(g2v, -kSigmoidClipVal), kSigmoidClipVal)));
        out_gated[hv_off] = (out_v * inv_rms * ow) * sig_g2;
        __syncthreads();
    }
}

// Opt-in 256-thread Register-Resident KDA Delta Recurrence:
//   - Each thread holds 64 floats of state_s (half=0: k=0..63, half=1: k=64..127) in registers.
//   - Loads state_s_src ONCE before the token loop and writes state_s_dst ONCE after (or 0 writes for leaf branches!).
//   - Eliminates 4*n_tok global VRAM passes per layer (up to 64x less VRAM traffic on 69 KDA layers).
template <bool kWriteOut, bool kWriteState>
__global__ __launch_bounds__(kKdaReg256Threads, 2)
void kernel_tp8_kda_delta_recurrence_reg256(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ g1_in,
    const float* __restrict__ beta_in,
    const float* __restrict__ o_norm_w,
    const float* __restrict__ g2_in,
    const float* state_s_src,
    float* state_s_dst,
    float* __restrict__ out_gated,
    int32_t n_tok,
    int32_t h_loc) {
    __shared__ float s_q[kTp8KdaHeadDim];
    __shared__ float s_k[kTp8KdaHeadDim];
    __shared__ float s_decay[kTp8KdaHeadDim];
    __shared__ float s_part_hi[kTp8KdaHeadDim];
    __shared__ float s_delta[kTp8KdaHeadDim];
    __shared__ float s_norm_red[kTp8KdaHeadDim];

    const int h = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int v = tid & (kTp8KdaHeadDim - 1);
    const int half = tid >> 7;
    const int k_base = half * kKdaRegRowsPerThread;
    const float q_scale = 1.0f / sqrtf(static_cast<float>(kTp8KdaHeadDim));
    const float ow = (kWriteOut && half == 0) ? o_norm_w[v] : 0.0f;

    const size_t head_off = static_cast<size_t>(h) * kTp8KdaHeadDim * kTp8KdaHeadDim;
    const float* s_src_head = state_s_src + head_off;

    float reg_s[kKdaRegRowsPerThread];
    #pragma unroll
    for (int ki = 0; ki < kKdaRegRowsPerThread; ++ki) {
        reg_s[ki] = s_src_head[(k_base + ki) * kTp8KdaHeadDim + v];
    }

    for (int t = 0; t < n_tok; ++t) {
        const size_t hv_off = (static_cast<size_t>(t) * static_cast<size_t>(h_loc) + h) * kTp8KdaHeadDim + v;
        float vt = 0.0f;
        float bt = 0.0f;
        float g2v = 0.0f;
        if (half == 0) {
            if constexpr (kWriteOut) {
                s_q[v] = q_in[hv_off] * q_scale;
                g2v = g2_in[hv_off];
            }
            s_k[v] = k_in[hv_off];
            s_decay[v] = expf(g1_in[hv_off]);
            vt = v_in[hv_off];
            bt = beta_in[static_cast<size_t>(t) * static_cast<size_t>(h_loc) + h];
        }
        __syncthreads();

        float kv_part = 0.0f;
        #pragma unroll
        for (int ki = 0; ki < kKdaRegRowsPerThread; ++ki) {
            const float sv = reg_s[ki] * s_decay[k_base + ki];
            reg_s[ki] = sv;
            kv_part = fmaf(sv, s_k[k_base + ki], kv_part);
        }
        if (half == 1) {
            s_part_hi[v] = kv_part;
        }
        __syncthreads();
        if (half == 0) {
            const float kv_pred = kv_part + s_part_hi[v];
            s_delta[v] = bt * (vt - kv_pred);
        }
        __syncthreads();
        const float delta_v = s_delta[v];

        float out_part = 0.0f;
        #pragma unroll
        for (int ki = 0; ki < kKdaRegRowsPerThread; ++ki) {
            const float sn = fmaf(s_k[k_base + ki], delta_v, reg_s[ki]);
            reg_s[ki] = sn;
            if constexpr (kWriteOut) {
                out_part = fmaf(sn, s_q[k_base + ki], out_part);
            }
        }

        if constexpr (kWriteOut) {
            if (half == 1) {
                s_part_hi[v] = out_part;
            }
            __syncthreads();
            if (half == 0) {
                const float out_v = out_part + s_part_hi[v];
                s_norm_red[v] = out_v * out_v;
                s_delta[v] = out_v;
            }
            __syncthreads();
            for (int stride = 64; stride > 0; stride >>= 1) {
                if (half == 0 && v < stride) {
                    s_norm_red[v] += s_norm_red[v + stride];
                }
                __syncthreads();
            }
            if (half == 0) {
                const float inv_rms = rsqrtf(s_norm_red[0] * (1.0f / static_cast<float>(kTp8KdaHeadDim)) + kRmsNormEps);
                const float sig_g2 = 1.0f / (1.0f + expf(-fminf(fmaxf(g2v, -kSigmoidClipVal), kSigmoidClipVal)));
                out_gated[hv_off] = (s_delta[v] * inv_rms * ow) * sig_g2;
            }
            __syncthreads();
        } else {
            __syncthreads();
        }
    }

    if constexpr (kWriteState) {
        float* s_dst_head = state_s_dst + head_off;
        #pragma unroll
        for (int ki = 0; ki < kKdaRegRowsPerThread; ++ki) {
            s_dst_head[(k_base + ki) * kTp8KdaHeadDim + v] = reg_s[ki];
        }
    }
}

__global__ void kernel_tp8_kda_gather_nodes(
    const float* __restrict__ src_q,
    const float* __restrict__ src_k,
    const float* __restrict__ src_v,
    const float* __restrict__ src_g1,
    const float* __restrict__ src_g2,
    const float* __restrict__ src_beta,
    float* __restrict__ dst_q,
    float* __restrict__ dst_k,
    float* __restrict__ dst_v,
    float* __restrict__ dst_g1,
    float* __restrict__ dst_g2,
    float* __restrict__ dst_beta,
    Tp8NodeIdList node_ids,
    int32_t n_pick,
    int32_t h_loc) {
    const int32_t inner_loc = h_loc * kTp8KdaHeadDim;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total_inner = static_cast<size_t>(n_pick) * static_cast<size_t>(inner_loc);
    if (i < total_inner) {
        const int32_t dst_t = static_cast<int32_t>(i / static_cast<size_t>(inner_loc));
        const int32_t c = static_cast<int32_t>(i - static_cast<size_t>(dst_t) * static_cast<size_t>(inner_loc));
        const int32_t src_t = node_ids.ids[dst_t];
        const size_t s_off = static_cast<size_t>(src_t) * static_cast<size_t>(inner_loc) + c;
        dst_q[i]  = src_q[s_off];
        dst_k[i]  = src_k[s_off];
        dst_v[i]  = src_v[s_off];
        dst_g1[i] = src_g1[s_off];
        dst_g2[i] = src_g2[s_off];
    }
    const size_t total_beta = static_cast<size_t>(n_pick) * static_cast<size_t>(h_loc);
    if (i < total_beta) {
        const int32_t dst_t = static_cast<int32_t>(i / static_cast<size_t>(h_loc));
        const int32_t h = static_cast<int32_t>(i - static_cast<size_t>(dst_t) * static_cast<size_t>(h_loc));
        const int32_t src_t = node_ids.ids[dst_t];
        dst_beta[i] = src_beta[static_cast<size_t>(src_t) * static_cast<size_t>(h_loc) + h];
    }
}

__global__ void kernel_tp8_kda_scatter_out(
    const float* __restrict__ src_out,
    float* __restrict__ dst_out,
    Tp8NodeIdList node_ids,
    int32_t n_pick,
    int32_t inner_loc) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(n_pick) * static_cast<size_t>(inner_loc);
    if (i < total) {
        const int32_t src_t = static_cast<int32_t>(i / static_cast<size_t>(inner_loc));
        const int32_t c = static_cast<int32_t>(i - static_cast<size_t>(src_t) * static_cast<size_t>(inner_loc));
        const int32_t dst_t = node_ids.ids[src_t];
        dst_out[static_cast<size_t>(dst_t) * static_cast<size_t>(inner_loc) + c] = src_out[i];
    }
}

// ============================================================================
// 5. Local-Head (`h_loc = 96 / n_gpus`) DSA Absorbed MLA & Helper Kernels
// ============================================================================
struct Tp8TreeMaskList {
    uint16_t masks[kKimiTreeMaxNodes];
};

template <int kTileT>
__global__ void kernel_tp8_dsa_kvb_qabs(
    const float* __restrict__ q_nope,
    const uint16_t* __restrict__ kv_b_bf16,
    float* __restrict__ q_abs_out,
    int32_t cur_t,
    int32_t tok_offset,
    int32_t h_loc) {
    __shared__ float s_q[kTileT][128];
    const int h = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    const int t_cnt = min(kTileT, cur_t - tok_offset);

    #pragma unroll
    for (int t = 0; t < kTileT; ++t) {
        if (t < t_cnt) {
            s_q[t][threadIdx.x] = q_nope[(static_cast<size_t>(tok_offset + t) * h_loc + h) * 128 + threadIdx.x];
        }
    }
    __syncthreads();

    float acc[kTileT];
    #pragma unroll
    for (int t = 0; t < kTileT; ++t) acc[t] = 0.0f;

    const uint16_t* kb_head = kv_b_bf16 + static_cast<size_t>(h) * kTp8DsaKvbPerHeadRows * kTp8MlaKvLoraRank;
    for (int d = 0; d < 128; ++d) {
        const float w = bf16_u16_to_f32(kb_head[static_cast<size_t>(d) * kTp8MlaKvLoraRank + c]);
        #pragma unroll
        for (int t = 0; t < kTileT; ++t) {
            if (t < t_cnt) acc[t] = fmaf(s_q[t][d], w, acc[t]);
        }
    }

    #pragma unroll
    for (int t = 0; t < kTileT; ++t) {
        if (t < t_cnt) {
            q_abs_out[(static_cast<size_t>(tok_offset + t) * h_loc + h) * kTp8MlaKvLoraRank + c] = acc[t];
        }
    }
}

template <int kTileT>
__global__ void kernel_tp8_dsa_kvb_vout(
    const float* __restrict__ ctx_lat,
    const uint16_t* __restrict__ kv_b_bf16,
    float* __restrict__ v_out,
    int32_t cur_t,
    int32_t tok_offset,
    int32_t h_loc) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int d = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int h = static_cast<int>(blockIdx.y);
    if (d >= 128) return;

    const int t_cnt = min(kTileT, cur_t - tok_offset);
    float acc[kTileT];
    #pragma unroll
    for (int t = 0; t < kTileT; ++t) acc[t] = 0.0f;

    const uint16_t* vb_row = kv_b_bf16 + (static_cast<size_t>(h) * kTp8DsaKvbPerHeadRows + (128 + d)) * kTp8MlaKvLoraRank;
    const uint4* w_v4 = reinterpret_cast<const uint4*>(vb_row);
    for (int v = lane; v < 64; v += 32) {
        const uint4 wp = __ldg(w_v4 + v);
        const float w0 = bf16_u16_to_f32(static_cast<uint16_t>(wp.x & 0xFFFFu));
        const float w1 = bf16_u16_to_f32(static_cast<uint16_t>(wp.x >> 16));
        const float w2 = bf16_u16_to_f32(static_cast<uint16_t>(wp.y & 0xFFFFu));
        const float w3 = bf16_u16_to_f32(static_cast<uint16_t>(wp.y >> 16));
        const float w4 = bf16_u16_to_f32(static_cast<uint16_t>(wp.z & 0xFFFFu));
        const float w5 = bf16_u16_to_f32(static_cast<uint16_t>(wp.z >> 16));
        const float w6 = bf16_u16_to_f32(static_cast<uint16_t>(wp.w & 0xFFFFu));
        const float w7 = bf16_u16_to_f32(static_cast<uint16_t>(wp.w >> 16));
        const int col = v << 3;
        #pragma unroll
        for (int t = 0; t < kTileT; ++t) {
            if (t < t_cnt) {
                const float* xt = ctx_lat + (static_cast<size_t>(tok_offset + t) * h_loc + h) * kTp8MlaKvLoraRank + col;
                const float4 x0 = *reinterpret_cast<const float4*>(xt + 0);
                const float4 x1 = *reinterpret_cast<const float4*>(xt + 4);
                acc[t] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w, acc[t]))));
                acc[t] = fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, acc[t]))));
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < kTileT; ++t) {
        if (t < t_cnt) {
            float s = acc[t];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
            if (lane == 0) {
                v_out[(static_cast<size_t>(tok_offset + t) * h_loc + h) * 128 + d] = s;
            }
        }
    }
}

__global__ void kernel_tp8_dsa_mla_attn(
    const float* __restrict__ q_cat,
    const __half* __restrict__ kv_cmpr_cache,
    const __half* __restrict__ k_pe_cache,
    float* __restrict__ out_ctx_lat,
    int32_t prev_ctx_len,
    int32_t h_loc) {
    __shared__ float s_q[kTp8MlaQCatDim];
    __shared__ float s_dot_red[128];
    __shared__ float s_prob;
    __shared__ float s_rescale;

    const int h = static_cast<int>(blockIdx.x);
    const int step = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int max_s = prev_ctx_len + step;

    const float* q_ptr = q_cat + (static_cast<size_t>(step) * h_loc + h) * kTp8MlaQCatDim;
    for (int i = tid; i < kTp8MlaQCatDim; i += 128) s_q[i] = q_ptr[i];
    __syncthreads();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (int s = 0; s <= max_s; ++s) {
        const __half* kc = kv_cmpr_cache + static_cast<size_t>(s) * kTp8MlaKvLoraRank;
        const __half* kp = k_pe_cache + static_cast<size_t>(s) * kTp8MlaKPeDim;
        const float k0 = __half2float(kc[tid * 4 + 0]);
        const float k1 = __half2float(kc[tid * 4 + 1]);
        const float k2 = __half2float(kc[tid * 4 + 2]);
        const float k3 = __half2float(kc[tid * 4 + 3]);
        float partial = s_q[tid * 4 + 0] * k0 + s_q[tid * 4 + 1] * k1 +
                        s_q[tid * 4 + 2] * k2 + s_q[tid * 4 + 3] * k3;
        if (tid < kTp8MlaKPeDim) {
            partial = fmaf(s_q[kTp8MlaKvLoraRank + tid], __half2float(kp[tid]), partial);
        }
        s_dot_red[tid] = partial;
        __syncthreads();
        for (int st = 64; st > 0; st >>= 1) {
            if (tid < st) s_dot_red[tid] += s_dot_red[tid + st];
            __syncthreads();
        }
        if (tid == 0) {
            const float sc = s_dot_red[0] * kMlaKqScale;
            const float new_m = fmaxf(m_max, sc);
            const float r_old = expf(m_max - new_m);
            const float p_cur = expf(sc - new_m);
            l_sum = l_sum * r_old + p_cur;
            m_max = new_m;
            s_rescale = r_old;
            s_prob = p_cur;
        }
        __syncthreads();
        const float r_old = s_rescale;
        const float p_cur = s_prob;
        acc0 = fmaf(p_cur, k0, acc0 * r_old);
        acc1 = fmaf(p_cur, k1, acc1 * r_old);
        acc2 = fmaf(p_cur, k2, acc2 * r_old);
        acc3 = fmaf(p_cur, k3, acc3 * r_old);
        __syncthreads();
    }

    if (tid == 0) s_rescale = 1.0f / fmaxf(l_sum, 1e-30f);
    __syncthreads();
    const float inv_l = s_rescale;
    float* out_ptr = out_ctx_lat + (static_cast<size_t>(step) * h_loc + h) * kTp8MlaKvLoraRank;
    out_ptr[tid * 4 + 0] = acc0 * inv_l;
    out_ptr[tid * 4 + 1] = acc1 * inv_l;
    out_ptr[tid * 4 + 2] = acc2 * inv_l;
    out_ptr[tid * 4 + 3] = acc3 * inv_l;
}

// V7 Turbo DSA Absorbed MLA Attention (通常/ツリー共用テンプレート, `KIMI_V7_SPINE_V7_TURBO=1`):
//   - 旧 10 回 `__syncthreads()` / KVトークンを warp shuffle + 4-warp SMEM で **2 回 `__syncthreads()`** (5x 削減!)
//   - `uint2` 64-bit コアレス読込で `kv_cmpr_cache` の4個 __half を1命令ロード。
//   - 同期不変条件: Barrier 1 で全 warp の `s_warp` 書込完了を保証、Barrier 2 で全スレッドの `s_rescale`/`s_prob`
//     可視化と次イテレーション `s_warp` 書込前の読取完了を同時に保証する (データ競合ゼロ)。
template <bool kTreeMode>
__global__ void kernel_tp8_dsa_mla_attn_v7(
    const float* __restrict__ q_cat,
    const __half* __restrict__ kv_cmpr_cache,
    const __half* __restrict__ k_pe_cache,
    Tp8TreeMaskList mask_list,
    float* __restrict__ out_ctx_lat,
    int32_t prev_ctx_len,
    int32_t n_nodes,
    int32_t h_loc) {
    __shared__ float s_q[kTp8MlaQCatDim];
    __shared__ float s_warp[4];
    __shared__ float s_prob;
    __shared__ float s_rescale;

    const int h    = static_cast<int>(blockIdx.x);
    const int step = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const uint16_t my_mask = kTreeMode ? mask_list.masks[step] : 0u;

    const float* q_ptr = q_cat + (static_cast<size_t>(step) * h_loc + h) * kTp8MlaQCatDim;
    for (int i = tid; i < kTp8MlaQCatDim; i += 128) s_q[i] = __ldg(q_ptr + i);
    __syncthreads();

    const float q0 = s_q[tid * 4 + 0];
    const float q1 = s_q[tid * 4 + 1];
    const float q2 = s_q[tid * 4 + 2];
    const float q3 = s_q[tid * 4 + 3];
    const float qp = (tid < kTp8MlaKPeDim) ? s_q[kTp8MlaKvLoraRank + tid] : 0.0f;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    const int total_s = kTreeMode ? (prev_ctx_len + n_nodes) : (prev_ctx_len + step + 1);
    for (int s = 0; s < total_s; ++s) {
        if (kTreeMode && s >= prev_ctx_len) {
            const int j = s - prev_ctx_len;
            if (((my_mask >> j) & 1u) == 0u) continue;
        }
        const __half* kc = kv_cmpr_cache + static_cast<size_t>(s) * kTp8MlaKvLoraRank;
        const uint2 kraw = __ldg(reinterpret_cast<const uint2*>(kc) + tid);
        const half2 h01  = *reinterpret_cast<const half2*>(&kraw.x);
        const half2 h23  = *reinterpret_cast<const half2*>(&kraw.y);
        const float2 f01 = __half22float2(h01);
        const float2 f23 = __half22float2(h23);
        float partial = fmaf(q3, f23.y, fmaf(q2, f23.x, fmaf(q1, f01.y, q0 * f01.x)));
        if (tid < kTp8MlaKPeDim) {
            const __half* kp = k_pe_cache + static_cast<size_t>(s) * kTp8MlaKPeDim;
            partial = fmaf(qp, __half2float(__ldg(kp + tid)), partial);
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            partial += __shfl_down_sync(0xFFFFFFFFu, partial, off);
        }
        if (lane == 0) s_warp[wid] = partial;
        __syncthreads();  // Barrier 1

        if (tid == 0) {
            const float dot = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
            const float sc = dot * kMlaKqScale;
            const float new_m = fmaxf(m_max, sc);
            const float r_old = expf(m_max - new_m);
            const float p_cur = expf(sc - new_m);
            l_sum = l_sum * r_old + p_cur;
            m_max = new_m;
            s_rescale = r_old;
            s_prob = p_cur;
        }
        __syncthreads();  // Barrier 2

        const float r_old = s_rescale;
        const float p_cur = s_prob;
        acc0 = fmaf(p_cur, f01.x, acc0 * r_old);
        acc1 = fmaf(p_cur, f01.y, acc1 * r_old);
        acc2 = fmaf(p_cur, f23.x, acc2 * r_old);
        acc3 = fmaf(p_cur, f23.y, acc3 * r_old);
    }

    if (tid == 0) s_rescale = 1.0f / fmaxf(l_sum, 1e-30f);
    __syncthreads();
    const float inv_l = s_rescale;
    float* out_ptr = out_ctx_lat + (static_cast<size_t>(step) * h_loc + h) * kTp8MlaKvLoraRank;
    float4 out4 = make_float4(acc0 * inv_l, acc1 * inv_l, acc2 * inv_l, acc3 * inv_l);
    *reinterpret_cast<float4*>(out_ptr + tid * 4) = out4;
}

__global__ void kernel_tp8_dsa_mla_tree_attn(
    const float* __restrict__ q_cat,
    const __half* __restrict__ kv_cmpr_cache,
    const __half* __restrict__ k_pe_cache,
    Tp8TreeMaskList mask_list,
    float* __restrict__ out_ctx_lat,
    int32_t prev_ctx_len,
    int32_t n_nodes,
    int32_t h_loc) {
    __shared__ float s_q[kTp8MlaQCatDim];
    __shared__ float s_dot_red[128];
    __shared__ float s_prob;
    __shared__ float s_rescale;

    const int h = static_cast<int>(blockIdx.x);
    const int step = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const uint16_t my_mask = mask_list.masks[step];

    const float* q_ptr = q_cat + (static_cast<size_t>(step) * h_loc + h) * kTp8MlaQCatDim;
    for (int i = tid; i < kTp8MlaQCatDim; i += 128) s_q[i] = q_ptr[i];
    __syncthreads();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    const int total_s = prev_ctx_len + n_nodes;
    for (int s = 0; s < total_s; ++s) {
        if (s >= prev_ctx_len) {
            const int j = s - prev_ctx_len;
            if (((my_mask >> j) & 1u) == 0u) continue;
        }
        const __half* kc = kv_cmpr_cache + static_cast<size_t>(s) * kTp8MlaKvLoraRank;
        const __half* kp = k_pe_cache + static_cast<size_t>(s) * kTp8MlaKPeDim;
        const float k0 = __half2float(kc[tid * 4 + 0]);
        const float k1 = __half2float(kc[tid * 4 + 1]);
        const float k2 = __half2float(kc[tid * 4 + 2]);
        const float k3 = __half2float(kc[tid * 4 + 3]);
        float partial = s_q[tid * 4 + 0] * k0 + s_q[tid * 4 + 1] * k1 +
                        s_q[tid * 4 + 2] * k2 + s_q[tid * 4 + 3] * k3;
        if (tid < kTp8MlaKPeDim) {
            partial = fmaf(s_q[kTp8MlaKvLoraRank + tid], __half2float(kp[tid]), partial);
        }
        s_dot_red[tid] = partial;
        __syncthreads();
        for (int st = 64; st > 0; st >>= 1) {
            if (tid < st) s_dot_red[tid] += s_dot_red[tid + st];
            __syncthreads();
        }
        if (tid == 0) {
            const float sc = s_dot_red[0] * kMlaKqScale;
            const float new_m = fmaxf(m_max, sc);
            const float r_old = expf(m_max - new_m);
            const float p_cur = expf(sc - new_m);
            l_sum = l_sum * r_old + p_cur;
            m_max = new_m;
            s_rescale = r_old;
            s_prob = p_cur;
        }
        __syncthreads();
        const float r_old = s_rescale;
        const float p_cur = s_prob;
        acc0 = fmaf(p_cur, k0, acc0 * r_old);
        acc1 = fmaf(p_cur, k1, acc1 * r_old);
        acc2 = fmaf(p_cur, k2, acc2 * r_old);
        acc3 = fmaf(p_cur, k3, acc3 * r_old);
        __syncthreads();
    }

    if (tid == 0) s_rescale = 1.0f / fmaxf(l_sum, 1e-30f);
    __syncthreads();
    const float inv_l = s_rescale;
    float* out_ptr = out_ctx_lat + (static_cast<size_t>(step) * h_loc + h) * kTp8MlaKvLoraRank;
    out_ptr[tid * 4 + 0] = acc0 * inv_l;
    out_ptr[tid * 4 + 1] = acc1 * inv_l;
    out_ptr[tid * 4 + 2] = acc2 * inv_l;
    out_ptr[tid * 4 + 3] = acc3 * inv_l;
}


__global__ void kernel_tp8_rms_norm_rows_strided(
    const float* src,
    const float* __restrict__ weight,
    float* dst,
    int32_t dim,
    int32_t src_stride,
    int32_t dst_stride,
    float eps) {
    __shared__ float s_red[256];
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const float* x_row = src + static_cast<size_t>(row) * static_cast<size_t>(src_stride);
    float* y_row = dst + static_cast<size_t>(row) * static_cast<size_t>(dst_stride);

    float sq = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float v = x_row[i];
        sq = fmaf(v, v, sq);
    }
    s_red[tid] = sq;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) s_red[tid] += s_red[tid + st];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_red[0] * (1.0f / static_cast<float>(dim)) + eps);
    for (int i = tid; i < dim; i += 256) {
        y_row[i] = x_row[i] * inv_rms * weight[i];
    }
}

__global__ void kernel_tp8_layer_norm_rows(
    const float* src,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* dst,
    int32_t dim,
    float eps) {
    __shared__ float s_red[128];
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const float* x_row = src + static_cast<size_t>(row) * static_cast<size_t>(dim);
    float* y_row = dst + static_cast<size_t>(row) * static_cast<size_t>(dim);

    float sum = 0.0f;
    for (int i = tid; i < dim; i += 128) sum += x_row[i];
    s_red[tid] = sum;
    __syncthreads();
    for (int st = 64; st > 0; st >>= 1) {
        if (tid < st) s_red[tid] += s_red[tid + st];
        __syncthreads();
    }
    const float mu = s_red[0] * (1.0f / static_cast<float>(dim));
    __syncthreads();

    float vsq = 0.0f;
    for (int i = tid; i < dim; i += 128) {
        const float d = x_row[i] - mu;
        vsq = fmaf(d, d, vsq);
    }
    s_red[tid] = vsq;
    __syncthreads();
    for (int st = 64; st > 0; st >>= 1) {
        if (tid < st) s_red[tid] += s_red[tid + st];
        __syncthreads();
    }
    const float inv_std = rsqrtf(s_red[0] * (1.0f / static_cast<float>(dim)) + eps);
    for (int i = tid; i < dim; i += 128) {
        y_row[i] = ((x_row[i] - mu) * inv_std) * weight[i] + bias[i];
    }
}

__global__ void kernel_tp8_dsa_extract_q_nope(
    const float* __restrict__ q_full,
    float* __restrict__ q_nope,
    int32_t n_tok,
    int32_t h_loc) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(n_tok) * static_cast<size_t>(h_loc) * kTp8MlaQkNopeDim;
    if (i >= total) return;
    const size_t th = i / kTp8MlaQkNopeDim;
    const size_t d  = i - th * kTp8MlaQkNopeDim;
    q_nope[i] = q_full[th * kTp8MlaQHeadFullDim + d];
}

__global__ void kernel_tp8_dsa_concat_qcat(
    const float* __restrict__ q_abs,
    const float* __restrict__ q_full,
    float* __restrict__ q_cat,
    int32_t n_tok,
    int32_t h_loc) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(n_tok) * static_cast<size_t>(h_loc) * kTp8MlaQCatDim;
    if (i >= total) return;
    const size_t th = i / kTp8MlaQCatDim;
    const size_t d  = i - th * kTp8MlaQCatDim;
    if (d < static_cast<size_t>(kTp8MlaKvLoraRank)) {
        q_cat[i] = q_abs[th * kTp8MlaKvLoraRank + d];
    } else {
        q_cat[i] = q_full[th * kTp8MlaQHeadFullDim + kTp8MlaQkNopeDim + (d - kTp8MlaKvLoraRank)];
    }
}

__global__ void kernel_tp8_copy_kpe_from_kva_fp16(
    const float* __restrict__ kv_a,
    __half* __restrict__ dst_kpe_fp16,
    int32_t n_tok) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(n_tok) * kTp8MlaKPeDim;
    if (i >= total) return;
    const size_t t = i / kTp8MlaKPeDim;
    const size_t d = i - t * kTp8MlaKPeDim;
    dst_kpe_fp16[i] = __float2half(kv_a[t * kTp8MlaQCatDim + kTp8MlaKvLoraRank + d]);
}

__global__ void kernel_tp8_copy_f32_to_fp16(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void kernel_tp8_situ_glu_inplace(float* __restrict__ gate_io, const float* __restrict__ up_in, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate_io[i];
    const float u = up_in[i];
    const float gc = fminf(fmaxf(g, -kSigmoidClipVal), kSigmoidClipVal);
    const float sig = 1.0f / (1.0f + expf(-gc));
    gate_io[i] = (kSituBetaGate * tanhf(g * (1.0f / kSituBetaGate))) * sig * (kSituBetaUp * tanhf(u * (1.0f / kSituBetaUp)));
}

__global__ void kernel_tp8_sigmoid_mul_inplace(float* __restrict__ v_io, const float* __restrict__ g_raw, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gv = fminf(fmaxf(g_raw[i], -kSigmoidClipVal), kSigmoidClipVal);
    v_io[i] *= (1.0f / (1.0f + expf(-gv)));
}

__global__ void kernel_tp8_scale_inplace(float* __restrict__ buf, float scale, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) buf[i] *= scale;
}

__global__ void kernel_tp8_add_inplace(float* __restrict__ a_io, const float* __restrict__ b_in, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) a_io[i] += b_in[i];
}

__global__ void kernel_tp8_compact_fp16_rows(
    const __half* __restrict__ src_rows,
    __half* __restrict__ dst_rows,
    Tp8NodeIdList winner_ids,
    int32_t n_win,
    int32_t row_elems) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(n_win) * static_cast<size_t>(row_elems);
    if (i >= total) return;
    const int32_t dst_r = static_cast<int32_t>(i / static_cast<size_t>(row_elems));
    const int32_t c = static_cast<int32_t>(i - static_cast<size_t>(dst_r) * static_cast<size_t>(row_elems));
    const int32_t src_r = winner_ids.ids[dst_r];
    dst_rows[i] = src_rows[static_cast<size_t>(src_r) * static_cast<size_t>(row_elems) + c];
}

// ============================================================================
// 6. エンジンデータ構造 (Per-GPU コンテキスト & 層パラメータ)
// ============================================================================
struct Tp8WeightShard {
    int32_t   kind         = kTp8WeightKindNone;
    int32_t   out_dim      = 0;
    int32_t   in_dim       = 0;
    uint8_t*  d_w_fp8      = nullptr;
    uint8_t*  d_s_e8m0     = nullptr;
    uint16_t* d_w_bf16     = nullptr;
    float*    d_w_f32      = nullptr;
    // Wave V7-A: INT8-g128 (from BF16)
    int8_t*   d_w_i8       = nullptr;
    float*    d_s_i8       = nullptr;
    float*    d_rm_i8      = nullptr;
    // Wave V7-A: NVFP4-b16 (from MXFP8)
    uint8_t*  d_w_nibbles  = nullptr;
    uint8_t*  d_sc_fp8     = nullptr;
    float*    d_row_scale2 = nullptr;
};

struct Tp8WeightRecord {
    int32_t        kind         = kTp8WeightKindNone;
    int32_t        shard_mode   = kTp8ShardReplicated;
    int32_t        full_out_dim = 0;
    int32_t        full_in_dim  = 0;
    Tp8WeightShard shards[kTp8MaxGpus];
};

struct Tp8KdaLayerDev {
    float* d_res_norm_w   = nullptr; // [7168]
    float* d_res_proj_w   = nullptr; // [7168]
    float* d_input_norm_w = nullptr; // [7168]
    float* d_conv_w       = nullptr; // [3, inner_loc, 4]
    float* d_o_norm_w     = nullptr; // [128]
    float* d_dt_bias      = nullptr; // [inner_loc]
    float* d_exp_a_log    = nullptr; // [h_loc]
};

struct Tp8KdaLayerMeta {
    bool    registered       = false;
    int32_t layer_idx        = -1;
    int32_t fa_wid           = -1;
    int32_t q_wid            = -1;
    int32_t k_wid            = -1;
    int32_t v_wid            = -1;
    int32_t fb_wid           = -1;
    int32_t b_wid            = -1;
    int32_t g_wid            = -1;
    int32_t o_wid            = -1;
    float   gate_lower_bound = -5.0f;
    int32_t cur_ctx_len      = 0;
    bool    has_snapshot     = false;
    bool    tree_active      = false;
    int32_t snap_ctx_len     = 0;
    int32_t snap_n_tok       = 0;
    Tp8KdaLayerDev dev[kTp8MaxGpus];
};

struct Tp8DsaLayerDev {
    float* d_res_norm_w   = nullptr; // [7168]
    float* d_res_proj_w   = nullptr; // [7168]
    float* d_input_norm_w = nullptr; // [7168]
    float* d_qa_norm_w    = nullptr; // [1536]
    float* d_kva_norm_w   = nullptr; // [512]
    float* d_ik_norm_w    = nullptr; // [128] (GPU 0 only when indexer enabled)
    float* d_ik_norm_b    = nullptr; // [128] (GPU 0 only when indexer enabled)
};

struct Tp8DsaLayerMeta {
    bool    registered     = false;
    int32_t layer_idx      = -1;
    int32_t qa_wid         = -1;
    int32_t qb_wid         = -1;
    int32_t kva_wid        = -1;
    int32_t kvb_wid        = -1;
    int32_t g_wid          = -1;
    int32_t o_wid          = -1;
    bool    enable_indexer = false;
    int32_t wqb_wid        = -1;
    int32_t wk_wid         = -1;
    int32_t wp_wid         = -1;
    int32_t cur_ctx_len    = 0;
    bool    tree_active    = false;
    int32_t tree_prev_len  = 0;
    int32_t tree_n_nodes   = 0;
    int32_t snap_prev_len  = 0;
    int32_t snap_n_tok     = 0;
    std::vector<float> h_ik;      // [max_ctx, 128] (GPU 0 indexer 層のみ)
    std::vector<float> snap_iq;   // [n_tok, 32, 128]
    std::vector<float> snap_iw;   // [n_tok, 32]
    Tp8DsaLayerDev dev[kTp8MaxGpus];
};

struct Tp8DenseMlpDev {
    float* d_res_norm_w  = nullptr; // [7168]
    float* d_res_proj_w  = nullptr; // [7168]
    float* d_post_norm_w = nullptr; // [7168]
};

struct Tp8DenseMlpMeta {
    bool    registered = false;
    int32_t layer_idx  = -1;
    int32_t gate_wid   = -1;
    int32_t up_wid     = -1;
    int32_t down_wid   = -1;
    int32_t inter_loc  = 0;
    Tp8DenseMlpDev dev[kTp8MaxGpus];
};

struct Tp8MoeSpineDev {
    float* d_res_norm_w  = nullptr; // [7168]
    float* d_res_proj_w  = nullptr; // [7168]
    float* d_post_norm_w = nullptr; // [7168]
};

struct Tp8MoeSpineMeta {
    bool    registered      = false;
    int32_t layer_idx       = -1;
    int32_t gate_wid        = -1;
    int32_t routed_down_wid = -1;
    int32_t routed_up_wid   = -1;
    int32_t shared_gate_wid = -1;
    int32_t shared_up_wid   = -1;
    int32_t shared_down_wid = -1;
    int32_t full_experts    = 0;
    int32_t experts_loc     = 0;
    int32_t full_latent     = 0;
    int32_t latent_loc      = 0;
    int32_t shared_loc      = 0;
    std::vector<float> h_routed_norm_w; // [full_latent] (ホスト軽量 rms_norm -> 1/8 スライス 28 KB H2D!)
    Tp8MoeSpineDev dev[kTp8MaxGpus];
};

struct Tp8GpuDevice {
    int32_t      gpu_idx            = 0;
    int32_t      sm_major           = 7;
    int32_t      sm_count           = 80;
    cudaStream_t compute_stream     = nullptr;
    cudaStream_t copy_stream        = nullptr;
    // OOO-Streams (bit 3): 独立射影を同時投入する補助ストリーム群。所有権は Tp8GpuDevice。
    cudaStream_t ooo_stream_b       = nullptr;
    cudaStream_t ooo_stream_c       = nullptr;
    cudaEvent_t  ev_scatter_done[kArDoubleBufSlots] = {nullptr, nullptr};
    cudaEvent_t  ev_gather_done[kArDoubleBufSlots]  = {nullptr, nullptr};
    cudaEvent_t  ev_pre_proj_done   = nullptr;
    cudaEvent_t  ev_embed_h2d_done  = nullptr;
    cudaEvent_t  ev_ooo_fork        = nullptr;
    cudaEvent_t  ev_ooo_b_done      = nullptr;
    cudaEvent_t  ev_ooo_c_done      = nullptr;

    // 複製常駐活性化 & 残差スタック (ホスト往復ゼロ!)
    float* d_h           = nullptr; // [kTp8MaxStepTokens, 7168]
    float* d_prefix_sum  = nullptr; // [kTp8MaxStepTokens, 7168]
    float* d_cur         = nullptr; // [kTp8MaxStepTokens, 7168]
    float* d_resi_stack  = nullptr; // [kTp8MaxResiStackSlots, kTp8MaxStepTokens, 7168]
    float* d_part        = nullptr; // [kTp8MaxStepTokens, 7168]
    float* d_shared_part = nullptr; // [kTp8MaxStepTokens, 7168]
    // 遅延確保: 非破壊末尾プローブ用スナップショット領域 (初回 save 呼出時のみ確保、kimi_tp8_destroy で解放)
    float* d_probe_h          = nullptr; // [kTp8MaxStepTokens, 7168]
    float* d_probe_prefix_sum = nullptr; // [kTp8MaxStepTokens, 7168]
    float* d_probe_resi_stack = nullptr; // [kTp8MaxResiStackSlots, kTp8MaxStepTokens, 7168]
    float* d_probe_kda_hist   = nullptr; // [kda_hist_floats_per_layer] (1 層分の使い捨て作業領域)
    float* d_splitk_buf   = nullptr; // [kSplitKBufFloats] compute_stream 専用
    float* d_splitk_buf_b = nullptr; // [kSplitKBufFloats] ooo_stream_b 専用 (競合防止)
    float* d_splitk_buf_c = nullptr; // [kSplitKBufFloats] ooo_stream_c 専用 (競合防止)

    // ダブルバッファ FP16 Posted Push AllReduce 領域
    uint4* d_inbox_f16[kArDoubleBufSlots] = {nullptr, nullptr};
    uint4* d_out_f16[kArDoubleBufSlots]   = {nullptr, nullptr};

    // 汎用作業活性バッファ
    float* d_act_a       = nullptr; // [kTp8MaxStepTokens, kMaxScratchActCols]
    float* d_act_b       = nullptr; // [kTp8MaxStepTokens, kMaxScratchActCols]
    float* d_act_c       = nullptr; // [kTp8MaxStepTokens, kTp8KdaInnerDim]
    float* d_pre_logits  = nullptr; // [kTp8MaxStepTokens, kMaxPreLogitsColsPerGpu]
    float* d_pre_xlat    = nullptr; // [kTp8MaxStepTokens, kMaxPreLatentColsPerGpu]
    float* d_post_ynorm  = nullptr; // [kTp8MaxStepTokens, kMaxPreLatentColsPerGpu]

    // 1/N ヘッド KDA 常駐状態プール & 作業領域
    float* d_kda_fa        = nullptr; // [kTp8MaxStepTokens, kMaxKdaFaDim]
    float* d_kda_q         = nullptr; // [kTp8MaxStepTokens, inner_loc]
    float* d_kda_k         = nullptr;
    float* d_kda_v         = nullptr;
    float* d_kda_g1        = nullptr;
    float* d_kda_g2        = nullptr;
    float* d_kda_out       = nullptr;
    float* d_kda_beta      = nullptr; // [kTp8MaxStepTokens, h_loc]
    float* d_kda_s_work    = nullptr; // [h_loc, 128, 128]
    float* d_kda_conv_work = nullptr; // [3, 3, inner_loc]
    float* d_kda_s_pool         = nullptr; // [69, h_loc, 128, 128]
    float* d_kda_s_snap_pool    = nullptr; // [69, h_loc, 128, 128]
    float* d_kda_conv_pool      = nullptr; // [69, 3, 3, inner_loc]
    float* d_kda_conv_snap_pool = nullptr; // [69, 3, 3, inner_loc]
    float* d_kda_hist_pool      = nullptr; // [69, 5*16*inner_loc + 16*h_loc]
    std::vector<float*> d_kda_branch_s;
    std::vector<float*> d_kda_branch_conv;

    // 1/N ヘッド DSA 作業領域 & 24 層圧縮 FP16 KV キャッシュ
    float*  d_dsa_qr          = nullptr; // [kTp8MaxStepTokens, 1536]
    float*  d_dsa_kv_a        = nullptr; // [kTp8MaxStepTokens, 576]
    float*  d_dsa_kv_cmpr_tmp = nullptr; // [kTp8MaxStepTokens, 512]
    float*  d_dsa_q_cat       = nullptr; // [kTp8MaxStepTokens, h_loc * 576]
    float*  d_dsa_ctx_lat     = nullptr; // [kTp8MaxStepTokens, h_loc * 512]
    float*  d_dsa_g_sig       = nullptr; // [kTp8MaxStepTokens, inner_loc]
    __half* d_dsa_kv_cmpr[kTp8NumDsaLayers] = {nullptr}; // [max_ctx, 512]
    __half* d_dsa_k_pe[kTp8NumDsaLayers]    = {nullptr}; // [max_ctx, 64]
    __half* d_dsa_compact_cmpr = nullptr; // [16, 512] ツリー勝者圧縮用一時退避
    __half* d_dsa_compact_kpe  = nullptr; // [16, 64]

    // ピン留めホストステージング (Pre-MoE 超軽量 35KB D2H / Post-MoE 28KB H2D)
    float* h_pin_pre_logits = nullptr;
    float* h_pin_pre_xlat   = nullptr;
    float* h_pin_post_ynorm = nullptr;

    // Output head norm (GPU 0 のみ使用)
    float* d_out_res_norm_w = nullptr;
    float* d_out_res_proj_w = nullptr;
    float* d_final_norm_w   = nullptr;

    int64_t weight_bytes = 0;
};

struct KimiTp8Engine {
    int32_t n_gpus = 0;
    int32_t h_loc = 0;       // 96 / n_gpus (TP8: 12, TP1: 96)
    int32_t inner_loc = 0;   // h_loc * 128 (TP8: 1536, TP1: 12288)
    int32_t max_ctx_len = 4096;
    int32_t p2p_pairs_enabled = 0;
    size_t  min_free_after_alloc_bytes = 0;
    size_t  kda_state_elems_per_layer = 0;
    size_t  kda_conv_elems_per_layer = 0;
    size_t  kda_hist_inner_elems = 0;
    size_t  kda_hist_beta_elems = 0;
    size_t  kda_hist_floats_per_layer = 0;
    int32_t max_ar_row_stride_u4 = 0;

    Tp8GpuDevice gpus[kTp8MaxGpus];
    Tp8PeerTableU4 inbox_peers[kArDoubleBufSlots];
    Tp8PeerTableU4 out_f16_peers[kArDoubleBufSlots];
    uint64_t ar_seq = 0;
    int32_t  allreduce_mode = kTp8AllReduceModeF32; // 既定: 完全無損失 FP32 Posted Push AllReduce
    bool     use_fast_gemv_t1 = false;              // オプトイン T=1 高帯域 GEMV (`KIMI_V7_SPINE_FAST_GEMV=1`, 既定 OFF)
    bool     use_kda_reg_state = false;             // オプトイン KDA レジスタ常駐 256スレッド経路 (`KIMI_V7_KDA_REG_STATE=1`)
    bool     use_tp2_fast_ar = false;               // オプトイン TP2 1ホップ NVLink AllReduce (`KIMI_V7_TP2_FAST_AR=1`)
    int32_t  v7_turbo_mask = 0;                     // オプトイン V7 Turbo ビットマスク (`KIMI_V7_SPINE_V7_TURBO`: 1=DSA, 2=NVFP4, 4=INT8, 7=全有効)
    int32_t  splitk_target_ctas = kSplitKTargetCtas; // Split-K 目標 CTA 数 (`KIMI_V7_SPINE_SPLITK_TARGET`)
    bool     embed_h2d_pending = false;             // `h_pin_embed` 連続呼び出し時の H2D 競合防止フラグ

    // ステップ実行状態
    int32_t  step_n_tok = 0;
    int32_t  resi_stack_len = 0;
    int32_t  cur_ctx_len = 0;
    int32_t  last_anchor_token_id = 0;
    uint64_t kv_generation_id = 1;
    bool     tree_step_pending = false;
    int32_t  tree_pending_n_nodes = 0;
    int32_t  tree_pending_base_ctx = 0;
    bool     output_norms_registered = false;
    // 非破壊末尾プローブ状態 (オプトイン: 既定 false で従来経路 0% 無改変)
    bool     probe_readonly_mode = false;
    int32_t  probe_saved_resi_stack_len = 0;
    int32_t  probe_saved_step_n_tok = 0;
    bool     probe_state_valid = false;

    // GPU 0 DSpark Export + Indexer バッファ
    __half*  d_aux_hidden = nullptr;         // [kTp8MaxStepTokens, 5, 7168]
    __half*  d_aux_compact_tmp = nullptr;    // [16, 5, 7168]
    int32_t* d_l92_top_page_ids = nullptr;   // [kKimiDsparkMaxSelectedPages]
    float*   d_idx_iq = nullptr;             // [kTp8MaxStepTokens, 4096]
    float*   d_idx_ik = nullptr;             // [kTp8MaxStepTokens, 128]
    float*   d_idx_iw = nullptr;             // [kTp8MaxStepTokens, 32]
    int32_t  h_l92_top_page_ids[kKimiDsparkMaxSelectedPages] = {0};
    int32_t  n_selected_pages = 0;
    int32_t  export_dsa_slot = 23;
    int32_t  page_size_tokens = kKimiDsparkDefaultPageTokens;

    // ホスト共有作業領域
    float* h_pin_embed = nullptr;            // [kTp8MaxStepTokens, 7168]
    std::vector<float> h_ynorm_work;         // [kTp8MaxStepTokens * 4096]

    // 重み & 層レジストリ
    std::vector<Tp8WeightRecord> weights;
    Tp8KdaLayerMeta kda_layers[kTp8NumKdaLayers];
    Tp8DsaLayerMeta dsa_layers[kTp8NumDsaLayers];
    Tp8DenseMlpMeta dense_mlp[kTp8NumLayersTotal];
    Tp8MoeSpineMeta moe_layers[kTp8NumLayersTotal];
};

// ---- 内部ヘルパ関数 ----
static bool validate_tree_verify_plan(const KisnTreeVerifyPlan* plan, uint16_t out_masks[kKimiTreeMaxNodes]) {
    if (!plan || plan->n_nodes <= 0 || plan->n_nodes > kKimiTreeMaxNodes) return false;
    if (plan->parent_idx[0] != -1 || plan->pos_offset[0] != 0) return false;
    out_masks[0] = 1u;
    if (plan->ancestor_mask[0] != 0u && plan->ancestor_mask[0] != out_masks[0]) return false;
    for (int32_t i = 1; i < plan->n_nodes; ++i) {
        const int32_t p = plan->parent_idx[i];
        if (p < 0 || p >= i) return false;
        if (plan->pos_offset[i] != plan->pos_offset[p] + 1) return false;
        out_masks[i] = static_cast<uint16_t>(out_masks[p] | (1u << i));
        if (plan->ancestor_mask[i] != 0u && plan->ancestor_mask[i] != out_masks[i]) return false;
    }
    return true;
}

static bool check_vram_headroom(int32_t gpu_idx, size_t need_bytes, size_t min_free_bytes) {
    if (cudaSetDevice(gpu_idx) != cudaSuccess) return false;
    size_t vfree = 0, vtot = 0;
    if (cudaMemGetInfo(&vfree, &vtot) != cudaSuccess) return false;
    return vfree >= (need_bytes + min_free_bytes);
}

static bool alloc_and_upload_f32(int32_t gpu_idx, float** d_ptr, const float* h_src, size_t n_floats) {
    if (cudaSetDevice(gpu_idx) != cudaSuccess) return false;
    if (*d_ptr) {
        cudaFree(*d_ptr);
        *d_ptr = nullptr;
    }
    const size_t bytes = n_floats * sizeof(float);
    if (cudaMalloc(d_ptr, bytes) != cudaSuccess) return false;
    if (cudaMemcpy(*d_ptr, h_src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(*d_ptr);
        *d_ptr = nullptr;
        return false;
    }
    return true;
}

// Split-K 分割数は `(out_dim, in_dim, tile_k)` のみで一意決定する (`t_cnt` 非依存)。
// これにより `T=1` (`10+1+1+1`), `T=3` (`10+3`), `T=13` (`prefill`) が完全同一の K 分割・縮約順で
// 実行され、増分キャッシュ一貫性 (`max_abs == 0.0`, `0 bit diffs`) を厳密保証する。
static int32_t choose_split_k(int32_t out_dim, int32_t in_dim, int32_t tile_k, int32_t target_ctas = kSplitKTargetCtas) {
    if (target_ctas <= 0) return 1;
    if (in_dim < kSplitKMinInDim) return 1;
    const int32_t grid_n = (out_dim + kWmmaTileN64 - 1) / kWmmaTileN64;
    if (grid_n >= kSplitKMaxGridN) return 1;
    const int32_t total_k_tiles = in_dim / tile_k;
    if (total_k_tiles < 4) return 1;
    int32_t sk = (target_ctas + grid_n - 1) / grid_n;
    if (sk < 2) return 1;
    if (sk > kSplitKMax) sk = kSplitKMax;
    if (sk > total_k_tiles / 2) sk = std::max(1, total_k_tiles / 2);
    const size_t need_per_sk = static_cast<size_t>(kWmmaM) * static_cast<size_t>(out_dim);
    if (need_per_sk == 0) return 1;
    const size_t max_sk_by_buf = kSplitKBufFloats / need_per_sk;
    if (max_sk_by_buf < 2ULL) return 1;
    if (static_cast<size_t>(sk) > max_sk_by_buf) sk = static_cast<int32_t>(max_sk_by_buf);
    return sk;
}

static inline int32_t choose_tp8_fast_gemv_split_k(
    int32_t out_dim,
    int32_t in_dim,
    int32_t tile_k,
    int32_t rows_per_cta,
    int32_t sm_count) {
    const int32_t grid_n = (out_dim + rows_per_cta - 1) / rows_per_cta;
    const int32_t n_tiles = (in_dim + tile_k - 1) / tile_k;
    const int32_t sm = std::max(1, sm_count);
    if (grid_n <= 0 || n_tiles < 4 || grid_n >= sm * kFastGemvT1SplitKMinWaves) return 1;
    int32_t sk = (sm * kFastGemvT1SplitKTargetWaves + grid_n - 1) / grid_n;
    sk = std::min(sk, kFastGemvT1SplitKMax);
    sk = std::min(sk, n_tiles / 2);
    const size_t max_sk_by_buf = kSplitKBufFloats / static_cast<size_t>(std::max(1, out_dim));
    if (max_sk_by_buf < 2ULL) return 1;
    sk = std::min(sk, static_cast<int32_t>(max_sk_by_buf));
    return std::max(1, sk);
}

static bool env_flag_enabled(const char* env_name) {
    const char* v = std::getenv(env_name);
    if (!v || !v[0]) return false;
    return (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
            std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "yes") == 0 || std::strcmp(v, "on") == 0);
}

// デバイス完結線形ディスパッチャ (MXFP8 Tile128/Tile64/SIMT, BF16 WMMA/SIMT, F32 SIMT)
// 重要不変条件: `T == 1` を含む全 `T >= 1` で同一の WMMA+Split-K 経路を使用することで
//   1) `10+1+1+1` vs `10+3` vs `13-tok prefill` の増分キャッシュ一致を `0 bit diffs` (`0.00e+00`) に保つ。
//   2) `T == 1` でも 128B コアレス読込 + Split-K で V100 80 SM 帯域を有効活用する。
//   3) オプトイン `KIMI_V7_SPINE_FAST_GEMV=1` 時のみ `cur_t == 1` で専用 T=1 高帯域 GEMV へ分岐する。
static int32_t dispatch_shard_linear(
    const KimiTp8Engine* eng,
    int32_t rank,
    int32_t wid,
    const float* d_x,
    float* d_y,
    int32_t cur_t,
    int32_t stream_slot = 0) {
    if (wid < 0 || wid >= static_cast<int32_t>(eng->weights.size())) return -2;
    const Tp8WeightShard& sh = eng->weights[static_cast<size_t>(wid)].shards[rank];
    if (sh.kind == kTp8WeightKindNone) return -3;
    const Tp8GpuDevice& dev = eng->gpus[rank];
    cudaStream_t stream = (stream_slot == 1 && dev.ooo_stream_b) ? dev.ooo_stream_b
                        : ((stream_slot == 2 && dev.ooo_stream_c) ? dev.ooo_stream_c : dev.compute_stream);
    float* splitk_buf = (stream_slot == 1 && dev.d_splitk_buf_b) ? dev.d_splitk_buf_b
                      : ((stream_slot == 2 && dev.d_splitk_buf_c) ? dev.d_splitk_buf_c : dev.d_splitk_buf);
    const int32_t out_dim = sh.out_dim;
    const int32_t in_dim = sh.in_dim;
    const int32_t grid_simt = (out_dim + kLinearWarpsPerCta - 1) / kLinearWarpsPerCta;
    const int32_t grid_wmma = (out_dim + kWmmaTileN64 - 1) / kWmmaTileN64;
    const bool use_wmma = (dev.sm_major >= 7);

    // オプトイン T=1 高帯域 Fast-GEMV 経路 (`KIMI_V7_SPINE_FAST_GEMV=1`, 既定 OFF)
    if (eng->use_fast_gemv_t1 && cur_t == 1) {
        if (sh.kind == kTp8WeightKindNvfp4B16FromMxfp8 && (in_dim % 32) == 0) {
            const int32_t grid_n = (out_dim + kFastGemvT1QRowsPerCta - 1) / kFastGemvT1QRowsPerCta;
            const int32_t sk = choose_tp8_fast_gemv_split_k(out_dim, in_dim, kFastGemvT1Nvfp4TileK, kFastGemvT1QRowsPerCta, dev.sm_count);
            float* dst_ptr = (sk > 1) ? splitk_buf : d_y;
            kernel_tp8_nvfp4_b16_gemv_t1_fast<<<dim3(static_cast<unsigned int>(grid_n), static_cast<unsigned int>(sk)),
                                                kFastGemvT1QThreadsPerCta, 0, stream>>>(
                d_x, sh.d_w_nibbles, sh.d_sc_fp8, sh.d_row_scale2, dst_ptr, out_dim, in_dim, 0, sk);
            if (sk > 1) {
                const unsigned int rb = static_cast<unsigned int>((out_dim + kElementwiseThreads - 1) / kElementwiseThreads);
                kernel_tp8_splitk_reduce<<<rb, kElementwiseThreads, 0, stream>>>(splitk_buf, d_y, sk, 1, out_dim, 0);
            }
            return 0;
        }
        if (sh.kind == kTp8WeightKindInt8G128FromBf16 && (in_dim % kInt8GroupSize) == 0) {
            const int32_t grid_n = (out_dim + kFastGemvT1RowsPerCta - 1) / kFastGemvT1RowsPerCta;
            const int32_t sk = choose_tp8_fast_gemv_split_k(out_dim, in_dim, kFastGemvT1Int8TileK, kFastGemvT1RowsPerCta, dev.sm_count);
            float* dst_ptr = (sk > 1) ? splitk_buf : d_y;
            kernel_tp8_int8_g128_gemv_t1_fast<<<dim3(static_cast<unsigned int>(grid_n), static_cast<unsigned int>(sk)),
                                                kFastGemvT1ThreadsPerCta, 0, stream>>>(
                d_x, sh.d_w_i8, sh.d_s_i8, dst_ptr, out_dim, in_dim, 0, sk);
            if (sk > 1) {
                const unsigned int rb = static_cast<unsigned int>((out_dim + kElementwiseThreads - 1) / kElementwiseThreads);
                kernel_tp8_splitk_reduce<<<rb, kElementwiseThreads, 0, stream>>>(splitk_buf, d_y, sk, 1, out_dim, 0);
            }
            return 0;
        }
        if (sh.kind == kTp8WeightKindMxfp8 && (in_dim % kMxfp8GroupSize) == 0) {
            const int32_t grid_n = (out_dim + kFastGemvT1RowsPerCta - 1) / kFastGemvT1RowsPerCta;
            const int32_t sk = choose_tp8_fast_gemv_split_k(out_dim, in_dim, kFastGemvT1Mxfp8TileK, kFastGemvT1RowsPerCta, dev.sm_count);
            float* dst_ptr = (sk > 1) ? splitk_buf : d_y;
            kernel_tp8_mxfp8_gemv_t1_fast<<<dim3(static_cast<unsigned int>(grid_n), static_cast<unsigned int>(sk)),
                                            kFastGemvT1ThreadsPerCta, 0, stream>>>(
                d_x, sh.d_w_fp8, sh.d_s_e8m0, dst_ptr, out_dim, in_dim, 0, sk);
            if (sk > 1) {
                const unsigned int rb = static_cast<unsigned int>((out_dim + kElementwiseThreads - 1) / kElementwiseThreads);
                kernel_tp8_splitk_reduce<<<rb, kElementwiseThreads, 0, stream>>>(splitk_buf, d_y, sk, 1, out_dim, 0);
            }
            return 0;
        }
        if (sh.kind == kTp8WeightKindBf16 && (in_dim % 8) == 0) {
            const int32_t grid_n = (out_dim + kFastGemvT1RowsPerCta - 1) / kFastGemvT1RowsPerCta;
            const int32_t sk = choose_tp8_fast_gemv_split_k(out_dim, in_dim, kFastGemvT1Bf16TileK, kFastGemvT1RowsPerCta, dev.sm_count);
            float* dst_ptr = (sk > 1) ? splitk_buf : d_y;
            kernel_tp8_bf16_gemv_t1_fast<<<dim3(static_cast<unsigned int>(grid_n), static_cast<unsigned int>(sk)),
                                           kFastGemvT1ThreadsPerCta, 0, stream>>>(
                d_x, sh.d_w_bf16, dst_ptr, out_dim, in_dim, 0, sk);
            if (sk > 1) {
                const unsigned int rb = static_cast<unsigned int>((out_dim + kElementwiseThreads - 1) / kElementwiseThreads);
                kernel_tp8_splitk_reduce<<<rb, kElementwiseThreads, 0, stream>>>(splitk_buf, d_y, sk, 1, out_dim, 0);
            }
            return 0;
        }
        if (sh.kind == kTp8WeightKindF32 && (in_dim % 4) == 0) {
            const int32_t grid_n = (out_dim + kFastGemvT1RowsPerCta - 1) / kFastGemvT1RowsPerCta;
            const int32_t sk = choose_tp8_fast_gemv_split_k(out_dim, in_dim, kFastGemvT1F32TileK, kFastGemvT1RowsPerCta, dev.sm_count);
            float* dst_ptr = (sk > 1) ? splitk_buf : d_y;
            kernel_tp8_f32_gemv_t1_fast<<<dim3(static_cast<unsigned int>(grid_n), static_cast<unsigned int>(sk)),
                                          kFastGemvT1ThreadsPerCta, 0, stream>>>(
                d_x, sh.d_w_f32, dst_ptr, out_dim, in_dim, 0, sk);
            if (sk > 1) {
                const unsigned int rb = static_cast<unsigned int>((out_dim + kElementwiseThreads - 1) / kElementwiseThreads);
                kernel_tp8_splitk_reduce<<<rb, kElementwiseThreads, 0, stream>>>(splitk_buf, d_y, sk, 1, out_dim, 0);
            }
            return 0;
        }
    }

    if (sh.kind == kTp8WeightKindMxfp8) {
        const bool can_128 = use_wmma && ((in_dim % kWmmaTileK128) == 0) && ((out_dim % kWmmaN) == 0);
        const bool can_64  = use_wmma && ((in_dim % kWmmaTileK64)  == 0) && ((out_dim % kWmmaN) == 0);
        for (int32_t t0 = 0; t0 < cur_t;) {
            const int32_t rem = cur_t - t0;
            if (can_128) {
                const int32_t t_cnt = std::min(rem, kWmmaM);
                const int32_t sk = choose_split_k(out_dim, in_dim, kWmmaTileK128, eng->splitk_target_ctas);
                float* dst_ptr = (sk > 1) ? splitk_buf : d_y;
                kernel_tp8_mxfp8_wmma_tile128_splitk<<<dim3(static_cast<unsigned int>(grid_wmma), static_cast<unsigned int>(sk)),
                                                       kWmmaCtaThreads, 0, stream>>>(
                    d_x, sh.d_w_fp8, sh.d_s_e8m0, dst_ptr, cur_t, out_dim, in_dim, t0, sk);
                if (sk > 1) {
                    const int32_t total = t_cnt * out_dim;
                    const unsigned int rb = static_cast<unsigned int>((total + kElementwiseThreads - 1) / kElementwiseThreads);
                    kernel_tp8_splitk_reduce<<<rb, kElementwiseThreads, 0, stream>>>(
                        splitk_buf, d_y, sk, t_cnt, out_dim, t0);
                }
                t0 += t_cnt;
            } else if (can_64) {
                const int32_t t_cnt = std::min(rem, kWmmaM);
                const int32_t sk = choose_split_k(out_dim, in_dim, kWmmaTileK64, eng->splitk_target_ctas);
                float* dst_ptr = (sk > 1) ? splitk_buf : d_y;
                kernel_tp8_mxfp8_wmma_tile64_splitk<<<dim3(static_cast<unsigned int>(grid_wmma), static_cast<unsigned int>(sk)),
                                                      kWmmaCtaThreads, 0, stream>>>(
                    d_x, sh.d_w_fp8, sh.d_s_e8m0, dst_ptr, cur_t, out_dim, in_dim, t0, sk);
                if (sk > 1) {
                    const int32_t total = t_cnt * out_dim;
                    const unsigned int rb = static_cast<unsigned int>((total + kElementwiseThreads - 1) / kElementwiseThreads);
                    kernel_tp8_splitk_reduce<<<rb, kElementwiseThreads, 0, stream>>>(
                        splitk_buf, d_y, sk, t_cnt, out_dim, t0);
                }
                t0 += t_cnt;
            } else if (rem == 1) {
                kernel_tp8_mxfp8_simt_linear<1><<<grid_simt, kLinearThreadsPerCta, 0, stream>>>(
                    d_x, sh.d_w_fp8, sh.d_s_e8m0, d_y, cur_t, out_dim, in_dim, t0);
                t0 += 1;
            } else {
                kernel_tp8_mxfp8_simt_linear<8><<<grid_simt, kLinearThreadsPerCta, 0, stream>>>(
                    d_x, sh.d_w_fp8, sh.d_s_e8m0, d_y, cur_t, out_dim, in_dim, t0);
                t0 += std::min(rem, kLinearTileTokens);
            }
        }
        return 0;
    }

    if (sh.kind == kTp8WeightKindBf16) {
        const bool can_wmma = use_wmma && ((in_dim % kWmmaTileK64) == 0) && ((out_dim % kWmmaN) == 0);
        for (int32_t t0 = 0; t0 < cur_t;) {
            const int32_t rem = cur_t - t0;
            if (can_wmma) {
                const int32_t t_cnt = std::min(rem, kWmmaM);
                const int32_t sk = choose_split_k(out_dim, in_dim, kWmmaTileK64, eng->splitk_target_ctas);
                float* dst_ptr = (sk > 1) ? splitk_buf : d_y;
                kernel_tp8_bf16_wmma_splitk<<<dim3(static_cast<unsigned int>(grid_wmma), static_cast<unsigned int>(sk)),
                                              kWmmaCtaThreads, 0, stream>>>(
                    d_x, sh.d_w_bf16, dst_ptr, cur_t, out_dim, in_dim, t0, sk);
                if (sk > 1) {
                    const int32_t total = t_cnt * out_dim;
                    const unsigned int rb = static_cast<unsigned int>((total + kElementwiseThreads - 1) / kElementwiseThreads);
                    kernel_tp8_splitk_reduce<<<rb, kElementwiseThreads, 0, stream>>>(
                        splitk_buf, d_y, sk, t_cnt, out_dim, t0);
                }
                t0 += t_cnt;
            } else if (rem == 1) {
                kernel_tp8_bf16_simt_linear<1><<<grid_simt, kLinearThreadsPerCta, 0, stream>>>(
                    d_x, sh.d_w_bf16, d_y, cur_t, out_dim, in_dim, t0);
                t0 += 1;
            } else {
                kernel_tp8_bf16_simt_linear<8><<<grid_simt, kLinearThreadsPerCta, 0, stream>>>(
                    d_x, sh.d_w_bf16, d_y, cur_t, out_dim, in_dim, t0);
                t0 += std::min(rem, kLinearTileTokens);
            }
        }
        return 0;
    }

    if (sh.kind == kTp8WeightKindF32) {
        for (int32_t t0 = 0; t0 < cur_t;) {
            const int32_t rem = cur_t - t0;
            if (rem == 1) {
                kernel_tp8_f32_simt_linear<1><<<grid_simt, kLinearThreadsPerCta, 0, stream>>>(
                    d_x, sh.d_w_f32, d_y, cur_t, out_dim, in_dim, t0);
                t0 += 1;
            } else {
                kernel_tp8_f32_simt_linear<8><<<grid_simt, kLinearThreadsPerCta, 0, stream>>>(
                    d_x, sh.d_w_f32, d_y, cur_t, out_dim, in_dim, t0);
                t0 += std::min(rem, kLinearTileTokens);
            }
        }
        return 0;
    }

    if (sh.kind == kTp8WeightKindInt8G128FromBf16) {
        const bool can_wmma = use_wmma && ((in_dim % kWmmaTileK128) == 0) && ((out_dim % kWmmaN) == 0);
        for (int32_t t0 = 0; t0 < cur_t;) {
            const int32_t rem = cur_t - t0;
            if (can_wmma) {
                const int32_t t_cnt = std::min(rem, kWmmaM);
                const int32_t sk = choose_split_k(out_dim, in_dim, kWmmaTileK128, eng->splitk_target_ctas);
                float* dst_ptr = (sk > 1) ? splitk_buf : d_y;
                if ((eng->v7_turbo_mask & 4) != 0) {
                    kernel_tp8_int8_g128_wmma_splitk_v7<<<dim3(static_cast<unsigned int>(grid_wmma), static_cast<unsigned int>(sk)),
                                                          kWmmaCtaThreads, 0, stream>>>(
                        d_x, sh.d_w_i8, sh.d_s_i8, sh.d_rm_i8, dst_ptr, cur_t, out_dim, in_dim, t0, sk);
                } else {
                    kernel_tp8_int8_g128_wmma_splitk<<<dim3(static_cast<unsigned int>(grid_wmma), static_cast<unsigned int>(sk)),
                                                       kWmmaCtaThreads, 0, stream>>>(
                        d_x, sh.d_w_i8, sh.d_s_i8, sh.d_rm_i8, dst_ptr, cur_t, out_dim, in_dim, t0, sk);
                }
                if (sk > 1) {
                    const int32_t total = t_cnt * out_dim;
                    const unsigned int rb = static_cast<unsigned int>((total + kElementwiseThreads - 1) / kElementwiseThreads);
                    kernel_tp8_splitk_reduce<<<rb, kElementwiseThreads, 0, stream>>>(
                        splitk_buf, d_y, sk, t_cnt, out_dim, t0);
                }
                t0 += t_cnt;
            } else if (rem == 1) {
                kernel_tp8_int8_g128_simt_linear<1><<<grid_simt, kLinearThreadsPerCta, 0, stream>>>(
                    d_x, sh.d_w_i8, sh.d_s_i8, d_y, cur_t, out_dim, in_dim, t0);
                t0 += 1;
            } else {
                kernel_tp8_int8_g128_simt_linear<8><<<grid_simt, kLinearThreadsPerCta, 0, stream>>>(
                    d_x, sh.d_w_i8, sh.d_s_i8, d_y, cur_t, out_dim, in_dim, t0);
                t0 += std::min(rem, kLinearTileTokens);
            }
        }
        return 0;
    }

    if (sh.kind == kTp8WeightKindNvfp4B16FromMxfp8) {
        const bool can_128 = use_wmma && ((in_dim % kWmmaTileK128) == 0) && ((out_dim % kWmmaN) == 0);
        const bool can_64  = use_wmma && ((in_dim % kWmmaTileK64)  == 0) && ((out_dim % kWmmaN) == 0);
        for (int32_t t0 = 0; t0 < cur_t;) {
            const int32_t rem = cur_t - t0;
            if (can_128) {
                const int32_t t_cnt = std::min(rem, kWmmaM);
                const int32_t sk = choose_split_k(out_dim, in_dim, kWmmaTileK128, eng->splitk_target_ctas);
                float* dst_ptr = (sk > 1) ? splitk_buf : d_y;
                if ((eng->v7_turbo_mask & 2) != 0) {
                    kernel_tp8_nvfp4_b16_wmma_tile128_splitk_v7<<<dim3(static_cast<unsigned int>(grid_wmma), static_cast<unsigned int>(sk)),
                                                                  kWmmaCtaThreads, 0, stream>>>(
                        d_x, sh.d_w_nibbles, sh.d_sc_fp8, sh.d_row_scale2, dst_ptr, cur_t, out_dim, in_dim, t0, sk);
                } else {
                    kernel_tp8_nvfp4_b16_wmma_tile128_splitk<<<dim3(static_cast<unsigned int>(grid_wmma), static_cast<unsigned int>(sk)),
                                                               kWmmaCtaThreads, 0, stream>>>(
                        d_x, sh.d_w_nibbles, sh.d_sc_fp8, sh.d_row_scale2, dst_ptr, cur_t, out_dim, in_dim, t0, sk);
                }
                if (sk > 1) {
                    const int32_t total = t_cnt * out_dim;
                    const unsigned int rb = static_cast<unsigned int>((total + kElementwiseThreads - 1) / kElementwiseThreads);
                    kernel_tp8_splitk_reduce<<<rb, kElementwiseThreads, 0, stream>>>(
                        splitk_buf, d_y, sk, t_cnt, out_dim, t0);
                }
                t0 += t_cnt;
            } else if (can_64) {
                const int32_t t_cnt = std::min(rem, kWmmaM);
                const int32_t sk = choose_split_k(out_dim, in_dim, kWmmaTileK64, eng->splitk_target_ctas);
                float* dst_ptr = (sk > 1) ? splitk_buf : d_y;
                if ((eng->v7_turbo_mask & 2) != 0) {
                    kernel_tp8_nvfp4_b16_wmma_tile64_splitk_v7<<<dim3(static_cast<unsigned int>(grid_wmma), static_cast<unsigned int>(sk)),
                                                                 kWmmaCtaThreads, 0, stream>>>(
                        d_x, sh.d_w_nibbles, sh.d_sc_fp8, sh.d_row_scale2, dst_ptr, cur_t, out_dim, in_dim, t0, sk);
                } else {
                    kernel_tp8_nvfp4_b16_wmma_tile64_splitk<<<dim3(static_cast<unsigned int>(grid_wmma), static_cast<unsigned int>(sk)),
                                                              kWmmaCtaThreads, 0, stream>>>(
                        d_x, sh.d_w_nibbles, sh.d_sc_fp8, sh.d_row_scale2, dst_ptr, cur_t, out_dim, in_dim, t0, sk);
                }
                if (sk > 1) {
                    const int32_t total = t_cnt * out_dim;
                    const unsigned int rb = static_cast<unsigned int>((total + kElementwiseThreads - 1) / kElementwiseThreads);
                    kernel_tp8_splitk_reduce<<<rb, kElementwiseThreads, 0, stream>>>(
                        splitk_buf, d_y, sk, t_cnt, out_dim, t0);
                }
                t0 += t_cnt;
            } else if (rem == 1) {
                kernel_tp8_nvfp4_b16_simt_linear<1><<<grid_simt, kLinearThreadsPerCta, 0, stream>>>(
                    d_x, sh.d_w_nibbles, sh.d_sc_fp8, sh.d_row_scale2, d_y, cur_t, out_dim, in_dim, t0);
                t0 += 1;
            } else {
                kernel_tp8_nvfp4_b16_simt_linear<8><<<grid_simt, kLinearThreadsPerCta, 0, stream>>>(
                    d_x, sh.d_w_nibbles, sh.d_sc_fp8, sh.d_row_scale2, d_y, cur_t, out_dim, in_dim, t0);
                t0 += std::min(rem, kLinearTileTokens);
            }
        }
        return 0;
    }
    return -3;
}

// 全 GPU の `d_part` を 2-Phase Posted Push AllReduce (既定: 完全無損失 FP32 / 任意: FP16) し、
// 各 GPU 上で `dst_kind==0: d_prefix_sum = add_base ? (d_prefix_sum + ar) : ar`,
// `dst_kind==1: d_h = d_prefix_sum + ar` をビット一致更新する (ホスト同期ゼロ・ダブルバッファ!)
static int32_t launch_allreduce_and_update(
    KimiTp8Engine* eng,
    int32_t n_tok,
    int32_t dst_kind,   // 0 -> update d_prefix_sum, 1 -> update d_h from d_prefix_sum + ar
    int32_t add_base) {
    const size_t total_elems = static_cast<size_t>(n_tok) * kTp8HiddenDim;
    if (eng->n_gpus == 1) {
        if (cudaSetDevice(eng->gpus[0].gpu_idx) != cudaSuccess) return -4;
        float* dst = (dst_kind == 0) ? eng->gpus[0].d_prefix_sum : eng->gpus[0].d_h;
        const float* base = eng->gpus[0].d_prefix_sum;
        const unsigned int blocks = static_cast<unsigned int>((total_elems + kElementwiseThreads - 1ULL) / kElementwiseThreads);
        kernel_tp8_apply_f32_residual<<<blocks, kElementwiseThreads, 0, eng->gpus[0].compute_stream>>>(
            eng->gpus[0].d_part, base, dst, total_elems, add_base);
        return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
    }

    const int32_t slot = static_cast<int32_t>(eng->ar_seq & 1ULL);
    eng->ar_seq += 1ULL;
    const int32_t ar_mode = eng->allreduce_mode;
    const bool use_f32  = (ar_mode == kTp8AllReduceModeF32);
    const bool use_bf16 = (ar_mode == kTp8AllReduceModeBf16);
    // FP32: 4 floats / uint4 (7168/4 = 1792); FP16/BF16: 8 elements / uint4 (7168/8 = 896)
    const int32_t total_u4 = static_cast<int32_t>(use_f32 ? (total_elems >> 2) : (total_elems >> 3));
    const int32_t row_stride_u4 = (total_u4 + eng->n_gpus - 1) / eng->n_gpus;
    const unsigned int sc_grid = static_cast<unsigned int>((total_u4 + kElementwiseThreads - 1) / kElementwiseThreads);

    // Opt-in TP2 (n_gpus == 2) 1-Hop Direct NVLink AllReduce (cuts 3 phases / 6 kernels -> 2 phases / 4 kernels)
    if (eng->n_gpus == 2 && eng->use_tp2_fast_ar && (use_f32 || use_bf16)) {
        for (int32_t g = 0; g < 2; ++g) {
            if (cudaSetDevice(eng->gpus[g].gpu_idx) != cudaSuccess) return -4;
            uint4* peer_inbox = eng->inbox_peers[slot].ptrs[1 - g];
            if (use_f32) {
                kernel_tp2_direct_push_f32<<<sc_grid, kElementwiseThreads, 0, eng->gpus[g].compute_stream>>>(
                    eng->gpus[g].d_part, peer_inbox, total_u4);
            } else {
                kernel_tp2_direct_push_bf16<<<sc_grid, kElementwiseThreads, 0, eng->gpus[g].compute_stream>>>(
                    eng->gpus[g].d_part, peer_inbox, total_u4);
            }
            if (cudaEventRecord(eng->gpus[g].ev_scatter_done[slot], eng->gpus[g].compute_stream) != cudaSuccess) return -4;
        }
        for (int32_t g = 0; g < 2; ++g) {
            if (cudaSetDevice(eng->gpus[g].gpu_idx) != cudaSuccess) return -4;
            if (cudaStreamWaitEvent(eng->gpus[g].compute_stream, eng->gpus[1 - g].ev_scatter_done[slot], 0) != cudaSuccess) return -4;
            float* dst = (dst_kind == 0) ? eng->gpus[g].d_prefix_sum : eng->gpus[g].d_h;
            const float* base = eng->gpus[g].d_prefix_sum;
            if (use_f32) {
                kernel_tp2_direct_reduce_residual_f32<<<sc_grid, kElementwiseThreads, 0, eng->gpus[g].compute_stream>>>(
                    eng->gpus[g].d_part, eng->gpus[g].d_inbox_f16[slot], base, dst, g, total_u4, add_base);
            } else {
                kernel_tp2_direct_reduce_residual_bf16<<<sc_grid, kElementwiseThreads, 0, eng->gpus[g].compute_stream>>>(
                    eng->gpus[g].d_part, eng->gpus[g].d_inbox_f16[slot], base, dst, g, total_u4, add_base);
            }
        }
        return 0;
    }

    // Phase 1: Scatter Posted Peer-Write
    for (int32_t g = 0; g < eng->n_gpus; ++g) {
        if (cudaSetDevice(eng->gpus[g].gpu_idx) != cudaSuccess) return -4;
        if (use_f32) {
            kernel_tp8_scatter_push_f32<<<sc_grid, kElementwiseThreads, 0, eng->gpus[g].compute_stream>>>(
                eng->gpus[g].d_part, eng->inbox_peers[slot], g, total_u4, row_stride_u4);
        } else if (use_bf16) {
            kernel_tp8_scatter_push_bf16<<<sc_grid, kElementwiseThreads, 0, eng->gpus[g].compute_stream>>>(
                eng->gpus[g].d_part, eng->inbox_peers[slot], g, total_u4, row_stride_u4);
        } else {
            kernel_tp8_scatter_push_f16<<<sc_grid, kElementwiseThreads, 0, eng->gpus[g].compute_stream>>>(
                eng->gpus[g].d_part, eng->inbox_peers[slot], g, total_u4, row_stride_u4);
        }
        if (cudaEventRecord(eng->gpus[g].ev_scatter_done[slot], eng->gpus[g].compute_stream) != cudaSuccess) return -4;
    }

    // Phase 2: Local Fixed-Order Reduce (ZERO PCIe Reads!) + Gather Posted Peer-Write
    for (int32_t g = 0; g < eng->n_gpus; ++g) {
        if (cudaSetDevice(eng->gpus[g].gpu_idx) != cudaSuccess) return -4;
        for (int32_t p = 0; p < eng->n_gpus; ++p) {
            if (p != g) {
                if (cudaStreamWaitEvent(eng->gpus[g].compute_stream, eng->gpus[p].ev_scatter_done[slot], 0) != cudaSuccess) return -4;
            }
        }
        const int32_t sb = (g * total_u4) / eng->n_gpus;
        const int32_t se = ((g + 1) * total_u4) / eng->n_gpus;
        const int32_t sl = se - sb;
        const unsigned int rg_grid = static_cast<unsigned int>((sl + kElementwiseThreads - 1) / kElementwiseThreads);
        if (use_f32) {
            kernel_tp8_reduce_gather_push_f32<<<rg_grid, kElementwiseThreads, 0, eng->gpus[g].compute_stream>>>(
                eng->gpus[g].d_inbox_f16[slot], eng->out_f16_peers[slot], sb, sl, row_stride_u4);
        } else if (use_bf16) {
            kernel_tp8_reduce_gather_push_bf16<<<rg_grid, kElementwiseThreads, 0, eng->gpus[g].compute_stream>>>(
                eng->gpus[g].d_inbox_f16[slot], eng->out_f16_peers[slot], sb, sl, row_stride_u4);
        } else {
            kernel_tp8_reduce_gather_push_f16<<<rg_grid, kElementwiseThreads, 0, eng->gpus[g].compute_stream>>>(
                eng->gpus[g].d_inbox_f16[slot], eng->out_f16_peers[slot], sb, sl, row_stride_u4);
        }
        if (cudaEventRecord(eng->gpus[g].ev_gather_done[slot], eng->gpus[g].compute_stream) != cudaSuccess) return -4;
    }

    // Phase 3: Wait All Peers' Gather Push + Apply Identical Residual Update on All GPUs
    for (int32_t g = 0; g < eng->n_gpus; ++g) {
        if (cudaSetDevice(eng->gpus[g].gpu_idx) != cudaSuccess) return -4;
        for (int32_t p = 0; p < eng->n_gpus; ++p) {
            if (p != g) {
                if (cudaStreamWaitEvent(eng->gpus[g].compute_stream, eng->gpus[p].ev_gather_done[slot], 0) != cudaSuccess) return -4;
            }
        }
        float* dst = (dst_kind == 0) ? eng->gpus[g].d_prefix_sum : eng->gpus[g].d_h;
        const float* base = eng->gpus[g].d_prefix_sum;
        if (use_f32) {
            kernel_tp8_apply_f32_allreduce_residual<<<sc_grid, kElementwiseThreads, 0, eng->gpus[g].compute_stream>>>(
                eng->gpus[g].d_out_f16[slot], base, dst, total_u4, add_base);
        } else if (use_bf16) {
            kernel_tp8_apply_bf16_residual<<<sc_grid, kElementwiseThreads, 0, eng->gpus[g].compute_stream>>>(
                eng->gpus[g].d_out_f16[slot], base, dst, total_u4, add_base);
        } else {
            kernel_tp8_apply_f16_residual<<<sc_grid, kElementwiseThreads, 0, eng->gpus[g].compute_stream>>>(
                eng->gpus[g].d_out_f16[slot], base, dst, total_u4, add_base);
        }
    }
    return 0;
}

// KDA ポインタ計算ヘルパ
static inline float* kda_s_ptr(const KimiTp8Engine* eng, int32_t g, int32_t kslot) {
    return eng->gpus[g].d_kda_s_pool + static_cast<size_t>(kslot) * eng->kda_state_elems_per_layer;
}
static inline float* kda_s_snap_ptr(const KimiTp8Engine* eng, int32_t g, int32_t kslot) {
    return eng->gpus[g].d_kda_s_snap_pool + static_cast<size_t>(kslot) * eng->kda_state_elems_per_layer;
}
static inline float* kda_conv_ptr(const KimiTp8Engine* eng, int32_t g, int32_t kslot) {
    return eng->gpus[g].d_kda_conv_pool + static_cast<size_t>(kslot) * eng->kda_conv_elems_per_layer;
}
static inline float* kda_conv_snap_ptr(const KimiTp8Engine* eng, int32_t g, int32_t kslot) {
    return eng->gpus[g].d_kda_conv_snap_pool + static_cast<size_t>(kslot) * eng->kda_conv_elems_per_layer;
}
static inline float* kda_hist_base(const KimiTp8Engine* eng, int32_t g, int32_t kslot) {
    // 非破壊プローブ中は Pass-1 の kda_hist_pool を破壊しないよう単層スクラッチへ逃がす
    if (eng->probe_readonly_mode && eng->gpus[g].d_probe_kda_hist != nullptr) {
        return eng->gpus[g].d_probe_kda_hist;
    }
    return eng->gpus[g].d_kda_hist_pool + static_cast<size_t>(kslot) * eng->kda_hist_floats_per_layer;
}
static inline float* kda_hist_q(const KimiTp8Engine* eng, int32_t g, int32_t kslot)    { return kda_hist_base(eng, g, kslot) + 0ULL * eng->kda_hist_inner_elems; }
static inline float* kda_hist_k(const KimiTp8Engine* eng, int32_t g, int32_t kslot)    { return kda_hist_base(eng, g, kslot) + 1ULL * eng->kda_hist_inner_elems; }
static inline float* kda_hist_v(const KimiTp8Engine* eng, int32_t g, int32_t kslot)    { return kda_hist_base(eng, g, kslot) + 2ULL * eng->kda_hist_inner_elems; }
static inline float* kda_hist_g1(const KimiTp8Engine* eng, int32_t g, int32_t kslot)   { return kda_hist_base(eng, g, kslot) + 3ULL * eng->kda_hist_inner_elems; }
static inline float* kda_hist_g2(const KimiTp8Engine* eng, int32_t g, int32_t kslot)   { return kda_hist_base(eng, g, kslot) + 4ULL * eng->kda_hist_inner_elems; }
static inline float* kda_hist_beta(const KimiTp8Engine* eng, int32_t g, int32_t kslot) { return kda_hist_base(eng, g, kslot) + 5ULL * eng->kda_hist_inner_elems; }

// GPU 0 単独: 4 DSA 層集約 Lightning Indexer Top-K ページ選出 (既存 DSpark 契約と 100% 一致)
static void compute_single_dsa_page_scores(
    const float* iq_anchor,
    const float* iw_anchor,
    const float* ik_hist,
    int32_t ctx_len,
    int32_t page_size,
    std::vector<float>& out_scores) {
    const int32_t n_pages = (ctx_len + page_size - 1) / page_size;
    out_scores.assign(static_cast<size_t>(n_pages), 0.0f);
    float max_sc = 0.0f;
    for (int32_t s = 0; s < ctx_len; ++s) {
        const float* ik = ik_hist + static_cast<size_t>(s) * kTp8IdxHeadDim;
        float sc = 0.0f;
        for (int32_t h = 0; h < kTp8IdxNumHeads; ++h) {
            const float* iq = iq_anchor + static_cast<size_t>(h) * kTp8IdxHeadDim;
            float dot = 0.0f;
            for (int32_t d = 0; d < kTp8IdxHeadDim; ++d) dot += iq[d] * ik[d];
            if (dot > 0.0f) sc += iw_anchor[h] * dot;
        }
        const int32_t p = s / page_size;
        if (sc > out_scores[static_cast<size_t>(p)]) out_scores[static_cast<size_t>(p)] = sc;
        if (sc > max_sc) max_sc = sc;
    }
    if (max_sc > 1e-12f) {
        const float inv = 1.0f / max_sc;
        for (int32_t p = 0; p < n_pages; ++p) out_scores[static_cast<size_t>(p)] *= inv;
    }
}

static void refresh_dspark_top_pages_gpu0(KimiTp8Engine* eng, int32_t anchor_ctx_len) {
    eng->n_selected_pages = 0;
    const int32_t page_size = eng->page_size_tokens;
    if (anchor_ctx_len <= 0 || page_size <= 0) return;
    if (cudaSetDevice(eng->gpus[0].gpu_idx) != cudaSuccess) return;

    const int32_t n_pages = (anchor_ctx_len + page_size - 1) / page_size;
    const int32_t max_pages = std::min(kKimiDsparkMaxSelectedPages,
                                       std::max(1, kKimiDsparkDefaultBudgetTok / page_size));
    if (n_pages <= max_pages) {
        for (int32_t p = 0; p < n_pages; ++p) eng->h_l92_top_page_ids[p] = p;
        eng->n_selected_pages = n_pages;
        cudaMemcpyAsync(eng->d_l92_top_page_ids, eng->h_l92_top_page_ids,
                        static_cast<size_t>(n_pages) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, eng->gpus[0].compute_stream);
        return;
    }

    std::vector<float> agg_scores(static_cast<size_t>(n_pages), 0.0f);
    int32_t contributed = 0;
    for (int32_t s = eng->export_dsa_slot; s >= 0 && contributed < kTopPageAggLayers; --s) {
        const Tp8DsaLayerMeta& dm = eng->dsa_layers[s];
        if (!dm.enable_indexer || dm.cur_ctx_len != anchor_ctx_len) continue;
        const int32_t offset = anchor_ctx_len - dm.snap_prev_len - 1;
        if (offset < 0 || offset >= dm.snap_n_tok) continue;
        const float* iq_a = dm.snap_iq.data() + static_cast<size_t>(offset) * kTp8IdxNumHeads * kTp8IdxHeadDim;
        const float* iw_a = dm.snap_iw.data() + static_cast<size_t>(offset) * kTp8IdxNumHeads;
        std::vector<float> layer_sc;
        compute_single_dsa_page_scores(iq_a, iw_a, dm.h_ik.data(), anchor_ctx_len, page_size, layer_sc);
        for (int32_t p = 0; p < n_pages; ++p) agg_scores[static_cast<size_t>(p)] += layer_sc[static_cast<size_t>(p)];
        ++contributed;
    }

    std::vector<std::pair<float, int32_t>> page_scores(static_cast<size_t>(n_pages));
    for (int32_t p = 0; p < n_pages; ++p) page_scores[static_cast<size_t>(p)] = {agg_scores[static_cast<size_t>(p)], p};
    std::vector<uint8_t> chosen(static_cast<size_t>(n_pages), 0u);
    std::vector<int32_t> picked;
    auto try_add = [&](int32_t p) {
        if (p >= 0 && p < n_pages && !chosen[static_cast<size_t>(p)] && static_cast<int32_t>(picked.size()) < max_pages) {
            chosen[static_cast<size_t>(p)] = 1u;
            picked.push_back(p);
        }
    };
    try_add(0);
    try_add(n_pages - 1);
    std::sort(page_scores.begin(), page_scores.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    for (const auto& ps : page_scores) {
        if (static_cast<int32_t>(picked.size()) >= max_pages) break;
        try_add(ps.second);
        try_add(ps.second + 1);
    }
    std::sort(picked.begin(), picked.end());
    eng->n_selected_pages = static_cast<int32_t>(picked.size());
    for (int32_t i = 0; i < eng->n_selected_pages; ++i) eng->h_l92_top_page_ids[i] = picked[static_cast<size_t>(i)];
    cudaMemcpyAsync(eng->d_l92_top_page_ids, eng->h_l92_top_page_ids,
                    static_cast<size_t>(eng->n_selected_pages) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, eng->gpus[0].compute_stream);
}

// 共通 Attention 層入口処理: aux 記録 (76/80/84/88/92) + prefix_sum 保存 + attn_res_mix + input_layernorm + bank 退避
static int32_t prepare_attention_layer_inputs(
    KimiTp8Engine* eng,
    int32_t layer_idx,
    const float* const res_norm_w[kTp8MaxGpus],
    const float* const res_proj_w[kTp8MaxGpus],
    const float* const input_norm_w[kTp8MaxGpus],
    bool* out_banked) {
    const int32_t n_tok = eng->step_n_tok;
    if (n_tok <= 0 || n_tok > kTp8MaxStepTokens) return -1;

    // DSpark 公式契約: 層 [76, 80, 84, 88, 92] 入口の d_h[0] を GPU 0 上で直接 D2D 記録
    const int32_t aux_slot = layer_to_aux_slot(layer_idx);
    if (aux_slot >= 0) {
        if (cudaSetDevice(eng->gpus[0].gpu_idx) != cudaSuccess) return -4;
        const size_t elems = static_cast<size_t>(n_tok) * kTp8HiddenDim;
        const unsigned int blocks = static_cast<unsigned int>((elems + kElementwiseThreads - 1ULL) / kElementwiseThreads);
        // layout: d_aux_hidden[t, slot, 7168] へ各トークン t ごとに格納
        for (int32_t t = 0; t < n_tok; ++t) {
            __half* dst = eng->d_aux_hidden + (static_cast<size_t>(t) * kKimiDsparkAuxLayerCount + aux_slot) * kTp8HiddenDim;
            const float* src = eng->gpus[0].d_h + static_cast<size_t>(t) * kTp8HiddenDim;
            const unsigned int tb = static_cast<unsigned int>((kTp8HiddenDim + kElementwiseThreads - 1) / kElementwiseThreads);
            kernel_tp8_copy_f32_to_fp16<<<tb, kElementwiseThreads, 0, eng->gpus[0].compute_stream>>>(src, dst, kTp8HiddenDim);
        }
        (void)blocks;
    }

    const bool banked = ((layer_idx % kTp8AttnResBlockSize) == 0);
    *out_banked = banked;
    const size_t h_bytes = static_cast<size_t>(n_tok) * kTp8HiddenDim * sizeof(float);
    const size_t slot_stride = static_cast<size_t>(kTp8MaxStepTokens) * kTp8HiddenDim;

    for (int32_t g = 0; g < eng->n_gpus; ++g) {
        if (cudaSetDevice(eng->gpus[g].gpu_idx) != cudaSuccess) return -4;
        cudaStream_t st = eng->gpus[g].compute_stream;
        cudaMemcpyAsync(eng->gpus[g].d_prefix_sum, eng->gpus[g].d_h, h_bytes, cudaMemcpyDeviceToDevice, st);
        kernel_tp8_attn_res_mix_rms<<<static_cast<unsigned int>(n_tok), kResMixThreads, 0, st>>>(
            eng->gpus[g].d_prefix_sum, eng->gpus[g].d_resi_stack, eng->resi_stack_len,
            res_norm_w[g], res_proj_w[g], input_norm_w[g], eng->gpus[g].d_cur, n_tok);
        if (banked && eng->resi_stack_len < kTp8MaxResiStackSlots) {
            float* bank_dst = eng->gpus[g].d_resi_stack + static_cast<size_t>(eng->resi_stack_len) * slot_stride;
            cudaMemcpyAsync(bank_dst, eng->gpus[g].d_prefix_sum, h_bytes, cudaMemcpyDeviceToDevice, st);
        }
    }
    if (banked && eng->resi_stack_len < kTp8MaxResiStackSlots) {
        eng->resi_stack_len += 1;
    }
    return 0;
}

}  // namespace

// ============================================================================
// 公開 C ABI 実装 (`extern "C"`)
// ============================================================================
extern "C" {

void kimi_tp8_destroy(void* handle) {
    if (!handle) return;
    auto* eng = static_cast<KimiTp8Engine*>(handle);

    // GPU 0 専用リソース解放
    if (eng->n_gpus > 0 && cudaSetDevice(eng->gpus[0].gpu_idx) == cudaSuccess) {
        if (eng->d_aux_hidden)       cudaFree(eng->d_aux_hidden);
        if (eng->d_aux_compact_tmp)  cudaFree(eng->d_aux_compact_tmp);
        if (eng->d_l92_top_page_ids) cudaFree(eng->d_l92_top_page_ids);
        if (eng->d_idx_iq)           cudaFree(eng->d_idx_iq);
        if (eng->d_idx_ik)           cudaFree(eng->d_idx_ik);
        if (eng->d_idx_iw)           cudaFree(eng->d_idx_iw);
    }
    if (eng->h_pin_embed) cudaFreeHost(eng->h_pin_embed);

    for (int32_t g = 0; g < eng->n_gpus; ++g) {
        if (cudaSetDevice(eng->gpus[g].gpu_idx) != cudaSuccess) continue;
        Tp8GpuDevice& d = eng->gpus[g];

        // 登録済み重みシャード解放
        for (auto& wr : eng->weights) {
            Tp8WeightShard& sh = wr.shards[g];
            if (sh.d_w_fp8)      cudaFree(sh.d_w_fp8);
            if (sh.d_s_e8m0)     cudaFree(sh.d_s_e8m0);
            if (sh.d_w_bf16)     cudaFree(sh.d_w_bf16);
            if (sh.d_w_f32)      cudaFree(sh.d_w_f32);
            if (sh.d_w_i8)       cudaFree(sh.d_w_i8);
            if (sh.d_s_i8)       cudaFree(sh.d_s_i8);
            if (sh.d_rm_i8)      cudaFree(sh.d_rm_i8);
            if (sh.d_w_nibbles)  cudaFree(sh.d_w_nibbles);
            if (sh.d_sc_fp8)     cudaFree(sh.d_sc_fp8);
            if (sh.d_row_scale2) cudaFree(sh.d_row_scale2);
        }
        // 層小規模パラメータ解放
        for (int32_t i = 0; i < kTp8NumKdaLayers; ++i) {
            auto& kd = eng->kda_layers[i].dev[g];
            if (kd.d_res_norm_w)   cudaFree(kd.d_res_norm_w);
            if (kd.d_res_proj_w)   cudaFree(kd.d_res_proj_w);
            if (kd.d_input_norm_w) cudaFree(kd.d_input_norm_w);
            if (kd.d_conv_w)       cudaFree(kd.d_conv_w);
            if (kd.d_o_norm_w)     cudaFree(kd.d_o_norm_w);
            if (kd.d_dt_bias)      cudaFree(kd.d_dt_bias);
            if (kd.d_exp_a_log)    cudaFree(kd.d_exp_a_log);
        }
        for (int32_t i = 0; i < kTp8NumDsaLayers; ++i) {
            auto& dd = eng->dsa_layers[i].dev[g];
            if (dd.d_res_norm_w)   cudaFree(dd.d_res_norm_w);
            if (dd.d_res_proj_w)   cudaFree(dd.d_res_proj_w);
            if (dd.d_input_norm_w) cudaFree(dd.d_input_norm_w);
            if (dd.d_qa_norm_w)    cudaFree(dd.d_qa_norm_w);
            if (dd.d_kva_norm_w)   cudaFree(dd.d_kva_norm_w);
            if (dd.d_ik_norm_w)    cudaFree(dd.d_ik_norm_w);
            if (dd.d_ik_norm_b)    cudaFree(dd.d_ik_norm_b);
        }
        for (int32_t i = 0; i < kTp8NumLayersTotal; ++i) {
            auto& ml = eng->dense_mlp[i].dev[g];
            if (ml.d_res_norm_w)  cudaFree(ml.d_res_norm_w);
            if (ml.d_res_proj_w)  cudaFree(ml.d_res_proj_w);
            if (ml.d_post_norm_w) cudaFree(ml.d_post_norm_w);
            auto& ms = eng->moe_layers[i].dev[g];
            if (ms.d_res_norm_w)  cudaFree(ms.d_res_norm_w);
            if (ms.d_res_proj_w)  cudaFree(ms.d_res_proj_w);
            if (ms.d_post_norm_w) cudaFree(ms.d_post_norm_w);
        }

        if (d.d_h)           cudaFree(d.d_h);
        if (d.d_prefix_sum)  cudaFree(d.d_prefix_sum);
        if (d.d_cur)         cudaFree(d.d_cur);
        if (d.d_resi_stack)  cudaFree(d.d_resi_stack);
        if (d.d_part)        cudaFree(d.d_part);
        if (d.d_shared_part)      cudaFree(d.d_shared_part);
        if (d.d_probe_h)          cudaFree(d.d_probe_h);
        if (d.d_probe_prefix_sum) cudaFree(d.d_probe_prefix_sum);
        if (d.d_probe_resi_stack) cudaFree(d.d_probe_resi_stack);
        if (d.d_probe_kda_hist)   cudaFree(d.d_probe_kda_hist);
        if (d.d_splitk_buf)   cudaFree(d.d_splitk_buf);
        if (d.d_splitk_buf_b) cudaFree(d.d_splitk_buf_b);
        if (d.d_splitk_buf_c) cudaFree(d.d_splitk_buf_c);
        for (int s = 0; s < kArDoubleBufSlots; ++s) {
            if (d.d_inbox_f16[s]) cudaFree(d.d_inbox_f16[s]);
            if (d.d_out_f16[s])   cudaFree(d.d_out_f16[s]);
            if (d.ev_scatter_done[s]) cudaEventDestroy(d.ev_scatter_done[s]);
            if (d.ev_gather_done[s])  cudaEventDestroy(d.ev_gather_done[s]);
        }
        if (d.ev_pre_proj_done)  cudaEventDestroy(d.ev_pre_proj_done);
        if (d.ev_embed_h2d_done) cudaEventDestroy(d.ev_embed_h2d_done);
        if (d.ev_ooo_fork)       cudaEventDestroy(d.ev_ooo_fork);
        if (d.ev_ooo_b_done)     cudaEventDestroy(d.ev_ooo_b_done);
        if (d.ev_ooo_c_done)     cudaEventDestroy(d.ev_ooo_c_done);
        if (d.ooo_stream_b)      cudaStreamDestroy(d.ooo_stream_b);
        if (d.ooo_stream_c)      cudaStreamDestroy(d.ooo_stream_c);
        if (d.d_act_a)       cudaFree(d.d_act_a);
        if (d.d_act_b)       cudaFree(d.d_act_b);
        if (d.d_act_c)       cudaFree(d.d_act_c);
        if (d.d_pre_logits)  cudaFree(d.d_pre_logits);
        if (d.d_pre_xlat)    cudaFree(d.d_pre_xlat);
        if (d.d_post_ynorm)  cudaFree(d.d_post_ynorm);
        if (d.d_kda_fa)        cudaFree(d.d_kda_fa);
        if (d.d_kda_q)         cudaFree(d.d_kda_q);
        if (d.d_kda_k)         cudaFree(d.d_kda_k);
        if (d.d_kda_v)         cudaFree(d.d_kda_v);
        if (d.d_kda_g1)        cudaFree(d.d_kda_g1);
        if (d.d_kda_g2)        cudaFree(d.d_kda_g2);
        if (d.d_kda_out)       cudaFree(d.d_kda_out);
        if (d.d_kda_beta)      cudaFree(d.d_kda_beta);
        if (d.d_kda_s_work)    cudaFree(d.d_kda_s_work);
        if (d.d_kda_conv_work) cudaFree(d.d_kda_conv_work);
        if (d.d_kda_s_pool)         cudaFree(d.d_kda_s_pool);
        if (d.d_kda_s_snap_pool)    cudaFree(d.d_kda_s_snap_pool);
        if (d.d_kda_conv_pool)      cudaFree(d.d_kda_conv_pool);
        if (d.d_kda_conv_snap_pool) cudaFree(d.d_kda_conv_snap_pool);
        if (d.d_kda_hist_pool)      cudaFree(d.d_kda_hist_pool);
        for (float* p : d.d_kda_branch_s)    if (p) cudaFree(p);
        for (float* p : d.d_kda_branch_conv) if (p) cudaFree(p);
        if (d.d_dsa_qr)          cudaFree(d.d_dsa_qr);
        if (d.d_dsa_kv_a)        cudaFree(d.d_dsa_kv_a);
        if (d.d_dsa_kv_cmpr_tmp) cudaFree(d.d_dsa_kv_cmpr_tmp);
        if (d.d_dsa_q_cat)       cudaFree(d.d_dsa_q_cat);
        if (d.d_dsa_ctx_lat)     cudaFree(d.d_dsa_ctx_lat);
        if (d.d_dsa_g_sig)       cudaFree(d.d_dsa_g_sig);
        for (int32_t s = 0; s < kTp8NumDsaLayers; ++s) {
            if (d.d_dsa_kv_cmpr[s]) cudaFree(d.d_dsa_kv_cmpr[s]);
            if (d.d_dsa_k_pe[s])    cudaFree(d.d_dsa_k_pe[s]);
        }
        if (d.d_dsa_compact_cmpr) cudaFree(d.d_dsa_compact_cmpr);
        if (d.d_dsa_compact_kpe)  cudaFree(d.d_dsa_compact_kpe);
        if (d.h_pin_pre_logits)   cudaFreeHost(d.h_pin_pre_logits);
        if (d.h_pin_pre_xlat)     cudaFreeHost(d.h_pin_pre_xlat);
        if (d.h_pin_post_ynorm)   cudaFreeHost(d.h_pin_post_ynorm);
        if (d.d_out_res_norm_w)   cudaFree(d.d_out_res_norm_w);
        if (d.d_out_res_proj_w)   cudaFree(d.d_out_res_proj_w);
        if (d.d_final_norm_w)     cudaFree(d.d_final_norm_w);
        if (d.compute_stream)     cudaStreamDestroy(d.compute_stream);
        if (d.copy_stream)        cudaStreamDestroy(d.copy_stream);
    }
    delete eng;
}

void* kimi_tp8_create(
    const int32_t* gpu_indices,
    int32_t n_gpus,
    int32_t max_ctx_len,
    int32_t min_free_mib) {
    if (!gpu_indices || n_gpus <= 0 || n_gpus > kTp8MaxGpus || (kTp8NumHeads % n_gpus) != 0) {
        std::fprintf(stderr, "[TP8] Invalid n_gpus=%d (must divide %d and be in [1,%d])\n",
                     n_gpus, kTp8NumHeads, kTp8MaxGpus);
        return nullptr;
    }

    auto* eng = new KimiTp8Engine();
    eng->n_gpus = n_gpus;
    eng->h_loc = kTp8NumHeads / n_gpus;
    eng->inner_loc = eng->h_loc * kTp8KdaHeadDim;
    eng->max_ctx_len = std::max(64, max_ctx_len);
    eng->min_free_after_alloc_bytes =
        static_cast<size_t>(min_free_mib > 0 ? min_free_mib : kTp8DefaultMinFreeMib) * kBytesPerMib;

    eng->kda_state_elems_per_layer = static_cast<size_t>(eng->h_loc) * kTp8KdaHeadDim * kTp8KdaHeadDim;
    eng->kda_conv_elems_per_layer  = static_cast<size_t>(kKdaConvNumStreams) * kKdaConvStateFrames * static_cast<size_t>(eng->inner_loc);
    eng->kda_hist_inner_elems      = static_cast<size_t>(kMaxVerifySnapshotTok) * static_cast<size_t>(eng->inner_loc);
    eng->kda_hist_beta_elems       = static_cast<size_t>(kMaxVerifySnapshotTok) * static_cast<size_t>(eng->h_loc);
    eng->kda_hist_floats_per_layer = 5ULL * eng->kda_hist_inner_elems + eng->kda_hist_beta_elems;

    // FP32 Posted Push (`float4` = 16B = 4 floats) と FP16 (`8 halfs`) の両方を収容するサイズで確保 (計 ~3.5 MiB/GPU)
    const int32_t max_total_u4 = (kTp8MaxStepTokens * kTp8HiddenDim) >> 2;
    eng->max_ar_row_stride_u4 = (max_total_u4 + n_gpus - 1) / n_gpus;

    for (int32_t g = 0; g < n_gpus; ++g) {
        eng->gpus[g].gpu_idx = gpu_indices[g];
    }

    // 1) Full-Mesh Direct P2P 検証 & 全 N*(N-1) ペア有効化 (N>1 時必須)
    int32_t p2p_ok = 0;
    const int32_t total_pairs = n_gpus * (n_gpus - 1);
    for (int32_t i = 0; i < n_gpus; ++i) {
        if (cudaSetDevice(eng->gpus[i].gpu_idx) != cudaSuccess) {
            kimi_tp8_destroy(eng);
            return nullptr;
        }
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, eng->gpus[i].gpu_idx) == cudaSuccess) {
            eng->gpus[i].sm_major = prop.major;
            eng->gpus[i].sm_count = prop.multiProcessorCount;
        }
        for (int32_t j = 0; j < n_gpus; ++j) {
            if (i == j) continue;
            int can = 0;
            if (cudaDeviceCanAccessPeer(&can, eng->gpus[i].gpu_idx, eng->gpus[j].gpu_idx) == cudaSuccess && can != 0) {
                const cudaError_t pe = cudaDeviceEnablePeerAccess(eng->gpus[j].gpu_idx, 0);
                if (pe == cudaSuccess || pe == cudaErrorPeerAccessAlreadyEnabled) {
                    if (pe == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
                    ++p2p_ok;
                }
            }
        }
    }
    eng->p2p_pairs_enabled = p2p_ok;
    if (p2p_ok != total_pairs) {
        std::fprintf(stderr, "[TP8] Full-mesh Direct P2P check FAILED: %d/%d pairs enabled.\n", p2p_ok, total_pairs);
        kimi_tp8_destroy(eng);
        return nullptr;
    }

    // 2) 各 GPU の常駐活性化・状態プール・AllReduce バッファを確保 (空き VRAM 事前検査付き)
    const size_t kda_pool_bytes =
        static_cast<size_t>(kTp8NumKdaLayers) *
        (2ULL * eng->kda_state_elems_per_layer + 2ULL * eng->kda_conv_elems_per_layer + eng->kda_hist_floats_per_layer) *
        sizeof(float);
    const size_t dsa_kv_bytes =
        static_cast<size_t>(kTp8NumDsaLayers) * static_cast<size_t>(eng->max_ctx_len) *
        static_cast<size_t>(kTp8MlaKvLoraRank + kTp8MlaKPeDim) * sizeof(__half);
    const size_t est_per_gpu_bytes = kda_pool_bytes + dsa_kv_bytes + kInitMiscHeadroomBytes;

    for (int32_t g = 0; g < n_gpus; ++g) {
        Tp8GpuDevice& d = eng->gpus[g];
        if (!check_vram_headroom(d.gpu_idx, est_per_gpu_bytes, eng->min_free_after_alloc_bytes)) {
            std::fprintf(stderr, "[TP8] Insufficient VRAM on GPU %d (need ~%.1f MiB + headroom)\n",
                         d.gpu_idx, static_cast<double>(est_per_gpu_bytes) / static_cast<double>(kBytesPerMib));
            kimi_tp8_destroy(eng);
            return nullptr;
        }
        if (cudaSetDevice(d.gpu_idx) != cudaSuccess ||
            cudaStreamCreateWithFlags(&d.compute_stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&d.copy_stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&d.ooo_stream_b, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&d.ooo_stream_c, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&d.ev_pre_proj_done, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&d.ev_embed_h2d_done, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&d.ev_ooo_fork, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&d.ev_ooo_b_done, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&d.ev_ooo_c_done, cudaEventDisableTiming) != cudaSuccess) {
            kimi_tp8_destroy(eng);
            return nullptr;
        }

        const size_t h_bytes      = static_cast<size_t>(kTp8MaxStepTokens) * kTp8HiddenDim * sizeof(float);
        const size_t resi_bytes   = static_cast<size_t>(kTp8MaxResiStackSlots) * h_bytes;
        const size_t act_ab_bytes = static_cast<size_t>(kTp8MaxStepTokens) * kMaxScratchActCols * sizeof(float);
        const size_t act_c_bytes  = static_cast<size_t>(kTp8MaxStepTokens) * kTp8KdaInnerDim * sizeof(float);
        const size_t inner_bytes  = static_cast<size_t>(kTp8MaxStepTokens) * static_cast<size_t>(eng->inner_loc) * sizeof(float);
        const size_t beta_bytes   = static_cast<size_t>(kTp8MaxStepTokens) * static_cast<size_t>(eng->h_loc) * sizeof(float);

        bool ok = true;
        ok = ok && (cudaMalloc(&d.d_h,           h_bytes) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_prefix_sum,  h_bytes) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_cur,         h_bytes) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_resi_stack,  resi_bytes) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_part,        h_bytes) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_shared_part, h_bytes) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_splitk_buf,   kSplitKBufFloats * sizeof(float)) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_splitk_buf_b, kSplitKBufFloats * sizeof(float)) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_splitk_buf_c, kSplitKBufFloats * sizeof(float)) == cudaSuccess);
        for (int s = 0; s < kArDoubleBufSlots; ++s) {
            ok = ok && (cudaEventCreateWithFlags(&d.ev_scatter_done[s], cudaEventDisableTiming) == cudaSuccess);
            ok = ok && (cudaEventCreateWithFlags(&d.ev_gather_done[s],  cudaEventDisableTiming) == cudaSuccess);
            ok = ok && (cudaMalloc(&d.d_inbox_f16[s], static_cast<size_t>(n_gpus) * static_cast<size_t>(eng->max_ar_row_stride_u4) * sizeof(uint4)) == cudaSuccess);
            ok = ok && (cudaMalloc(&d.d_out_f16[s],   static_cast<size_t>(max_total_u4) * sizeof(uint4)) == cudaSuccess);
        }
        ok = ok && (cudaMalloc(&d.d_act_a,      act_ab_bytes) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_act_b,      act_ab_bytes) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_act_c,      act_c_bytes) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_pre_logits, static_cast<size_t>(kTp8MaxStepTokens) * kMaxPreLogitsColsPerGpu * sizeof(float)) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_pre_xlat,   static_cast<size_t>(kTp8MaxStepTokens) * kMaxPreLatentColsPerGpu * sizeof(float)) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_post_ynorm, static_cast<size_t>(kTp8MaxStepTokens) * kMaxPreLatentColsPerGpu * sizeof(float)) == cudaSuccess);

        ok = ok && (cudaMalloc(&d.d_kda_fa,        static_cast<size_t>(kTp8MaxStepTokens) * kMaxKdaFaDim * sizeof(float)) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_kda_q,         inner_bytes) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_kda_k,         inner_bytes) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_kda_v,         inner_bytes) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_kda_g1,        inner_bytes) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_kda_g2,        inner_bytes) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_kda_out,       inner_bytes) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_kda_beta,      beta_bytes) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_kda_s_work,    eng->kda_state_elems_per_layer * sizeof(float)) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_kda_conv_work, eng->kda_conv_elems_per_layer * sizeof(float)) == cudaSuccess);

        const size_t s_pool_bytes    = static_cast<size_t>(kTp8NumKdaLayers) * eng->kda_state_elems_per_layer * sizeof(float);
        const size_t c_pool_bytes    = static_cast<size_t>(kTp8NumKdaLayers) * eng->kda_conv_elems_per_layer * sizeof(float);
        const size_t hist_pool_bytes = static_cast<size_t>(kTp8NumKdaLayers) * eng->kda_hist_floats_per_layer * sizeof(float);
        ok = ok && (cudaMalloc(&d.d_kda_s_pool,         s_pool_bytes) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_kda_s_snap_pool,    s_pool_bytes) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_kda_conv_pool,      c_pool_bytes) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_kda_conv_snap_pool, c_pool_bytes) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_kda_hist_pool,      hist_pool_bytes) == cudaSuccess);
        if (ok) {
            cudaMemset(d.d_kda_s_pool,         0, s_pool_bytes);
            cudaMemset(d.d_kda_s_snap_pool,    0, s_pool_bytes);
            cudaMemset(d.d_kda_conv_pool,      0, c_pool_bytes);
            cudaMemset(d.d_kda_conv_snap_pool, 0, c_pool_bytes);
        }

        ok = ok && (cudaMalloc(&d.d_dsa_qr,          static_cast<size_t>(kTp8MaxStepTokens) * kTp8MlaQLoraRank * sizeof(float)) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_dsa_kv_a,        static_cast<size_t>(kTp8MaxStepTokens) * kTp8MlaQCatDim * sizeof(float)) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_dsa_kv_cmpr_tmp, static_cast<size_t>(kTp8MaxStepTokens) * kTp8MlaKvLoraRank * sizeof(float)) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_dsa_q_cat,       static_cast<size_t>(kTp8MaxStepTokens) * static_cast<size_t>(eng->h_loc) * kTp8MlaQCatDim * sizeof(float)) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_dsa_ctx_lat,     static_cast<size_t>(kTp8MaxStepTokens) * static_cast<size_t>(eng->h_loc) * kTp8MlaKvLoraRank * sizeof(float)) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_dsa_g_sig,       inner_bytes) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_dsa_compact_cmpr, static_cast<size_t>(kKimiTreeMaxNodes) * kTp8MlaKvLoraRank * sizeof(__half)) == cudaSuccess);
        ok = ok && (cudaMalloc(&d.d_dsa_compact_kpe,  static_cast<size_t>(kKimiTreeMaxNodes) * kTp8MlaKPeDim * sizeof(__half)) == cudaSuccess);
        for (int32_t s = 0; s < kTp8NumDsaLayers; ++s) {
            ok = ok && (cudaMalloc(&d.d_dsa_kv_cmpr[s], static_cast<size_t>(eng->max_ctx_len) * kTp8MlaKvLoraRank * sizeof(__half)) == cudaSuccess);
            ok = ok && (cudaMalloc(&d.d_dsa_k_pe[s],    static_cast<size_t>(eng->max_ctx_len) * kTp8MlaKPeDim * sizeof(__half)) == cudaSuccess);
        }
        // ピン留めホストステージング
        ok = ok && (cudaMallocHost(&d.h_pin_pre_logits, static_cast<size_t>(kTp8MaxStepTokens) * kMaxPreLogitsColsPerGpu * sizeof(float)) == cudaSuccess);
        ok = ok && (cudaMallocHost(&d.h_pin_pre_xlat,   static_cast<size_t>(kTp8MaxStepTokens) * kMaxPreLatentColsPerGpu * sizeof(float)) == cudaSuccess);
        ok = ok && (cudaMallocHost(&d.h_pin_post_ynorm, static_cast<size_t>(kTp8MaxStepTokens) * kMaxPreLatentColsPerGpu * sizeof(float)) == cudaSuccess);

        if (!ok) {
            std::fprintf(stderr, "[TP8] Buffer allocation failed on GPU %d\n", d.gpu_idx);
            kimi_tp8_destroy(eng);
            return nullptr;
        }
    }

    // 3) GPU 0 専用 DSpark Export + Indexer + 埋め込みピン留めバッファ
    if (cudaSetDevice(eng->gpus[0].gpu_idx) != cudaSuccess) {
        kimi_tp8_destroy(eng);
        return nullptr;
    }
    bool ok0 = true;
    ok0 = ok0 && (cudaMalloc(&eng->d_aux_hidden,       static_cast<size_t>(kTp8MaxStepTokens) * kKimiDsparkAuxLayerCount * kTp8HiddenDim * sizeof(__half)) == cudaSuccess);
    ok0 = ok0 && (cudaMalloc(&eng->d_aux_compact_tmp,  static_cast<size_t>(kKimiTreeMaxNodes) * kKimiDsparkAuxLayerCount * kTp8HiddenDim * sizeof(__half)) == cudaSuccess);
    ok0 = ok0 && (cudaMalloc(&eng->d_l92_top_page_ids, static_cast<size_t>(kKimiDsparkMaxSelectedPages) * sizeof(int32_t)) == cudaSuccess);
    ok0 = ok0 && (cudaMalloc(&eng->d_idx_iq,           static_cast<size_t>(kTp8MaxStepTokens) * kTp8IdxNumHeads * kTp8IdxHeadDim * sizeof(float)) == cudaSuccess);
    ok0 = ok0 && (cudaMalloc(&eng->d_idx_ik,           static_cast<size_t>(kTp8MaxStepTokens) * kTp8IdxHeadDim * sizeof(float)) == cudaSuccess);
    ok0 = ok0 && (cudaMalloc(&eng->d_idx_iw,           static_cast<size_t>(kTp8MaxStepTokens) * kTp8IdxNumHeads * sizeof(float)) == cudaSuccess);
    ok0 = ok0 && (cudaMallocHost(&eng->h_pin_embed,    static_cast<size_t>(kTp8MaxStepTokens) * kTp8HiddenDim * sizeof(float)) == cudaSuccess);
    if (!ok0) {
        kimi_tp8_destroy(eng);
        return nullptr;
    }

    // 4) AllReduce ピアポインタ表構築
    for (int s = 0; s < kArDoubleBufSlots; ++s) {
        eng->inbox_peers[s].n_peers   = n_gpus;
        eng->out_f16_peers[s].n_peers = n_gpus;
        for (int32_t g = 0; g < n_gpus; ++g) {
            eng->inbox_peers[s].ptrs[g]   = eng->gpus[g].d_inbox_f16[s];
            eng->out_f16_peers[s].ptrs[g] = eng->gpus[g].d_out_f16[s];
        }
    }
    eng->h_ynorm_work.resize(static_cast<size_t>(kTp8MaxStepTokens) * kMaxPreLatentColsPerGpu, 0.0f);
    eng->use_fast_gemv_t1  = env_flag_enabled(kEnvTp8SpineFastGemvT1);
    eng->use_kda_reg_state = env_flag_enabled(kEnvTp8KdaRegState);
    eng->use_tp2_fast_ar   = env_flag_enabled(kEnvTp2FastAllReduce);
    if (const char* v7_env = std::getenv(kEnvTp8SpineV7Turbo)) {
        if (v7_env[0] != 0) {
            eng->v7_turbo_mask = std::atoi(v7_env);
        }
    }
    if (const char* sk_env = std::getenv(kEnvTp8SplitKTarget)) {
        if (sk_env[0] != 0) {
            eng->splitk_target_ctas = std::atoi(sk_env);
        }
    }
    if (env_flag_enabled(kEnvTp8AllReduceBf16)) {
        eng->allreduce_mode = kTp8AllReduceModeBf16;
    }
    if (eng->use_fast_gemv_t1 || eng->allreduce_mode == kTp8AllReduceModeBf16 ||
        eng->use_kda_reg_state || eng->use_tp2_fast_ar || eng->v7_turbo_mask != 0 ||
        eng->splitk_target_ctas != kSplitKTargetCtas) {
        std::fprintf(stderr,
                     "[SPINE-TP%d] Opt-in modes active: fast_gemv_t1=%d allreduce_mode=%d kda_reg_state=%d tp2_fast_ar=%d v7_turbo=%d splitk_target=%d\n",
                     eng->n_gpus, eng->use_fast_gemv_t1 ? 1 : 0, eng->allreduce_mode,
                     eng->use_kda_reg_state ? 1 : 0, eng->use_tp2_fast_ar ? 1 : 0,
                     eng->v7_turbo_mask, eng->splitk_target_ctas);
    }
    return static_cast<void*>(eng);
}

int32_t kimi_tp8_get_n_gpus(void* handle) {
    if (!handle) return 0;
    return static_cast<const KimiTp8Engine*>(handle)->n_gpus;
}

int32_t kimi_tp8_get_vram_stats(void* handle, KimiTp8VramStats* out_stats) {
    if (!handle || !out_stats) return -1;
    auto* eng = static_cast<KimiTp8Engine*>(handle);
    std::memset(out_stats, 0, sizeof(KimiTp8VramStats));
    out_stats->n_gpus = eng->n_gpus;
    out_stats->p2p_pairs_enabled = eng->p2p_pairs_enabled;
    for (int32_t g = 0; g < eng->n_gpus; ++g) {
        out_stats->gpu_indices[g] = eng->gpus[g].gpu_idx;
        out_stats->weight_bytes[g] = eng->gpus[g].weight_bytes;
        size_t vfree = 0, vtot = 0;
        if (cudaSetDevice(eng->gpus[g].gpu_idx) == cudaSuccess && cudaMemGetInfo(&vfree, &vtot) == cudaSuccess) {
            out_stats->free_bytes[g] = static_cast<int64_t>(vfree);
            out_stats->total_bytes[g] = static_cast<int64_t>(vtot);
        }
    }
    return 0;
}

int32_t kimi_tp8_sync_all(void* handle) {
    if (!handle) return -1;
    auto* eng = static_cast<KimiTp8Engine*>(handle);
    for (int32_t g = 0; g < eng->n_gpus; ++g) {
        if (cudaSetDevice(eng->gpus[g].gpu_idx) != cudaSuccess) return -4;
        if (cudaStreamSynchronize(eng->gpus[g].compute_stream) != cudaSuccess) return -4;
        if (cudaStreamSynchronize(eng->gpus[g].copy_stream) != cudaSuccess) return -4;
    }
    return 0;
}

int32_t kimi_tp8_set_allreduce_mode(void* handle, int32_t mode) {
    if (!handle) return -1;
    if (mode != kTp8AllReduceModeF32 && mode != kTp8AllReduceModeF16 && mode != kTp8AllReduceModeBf16) return -2;
    auto* eng = static_cast<KimiTp8Engine*>(handle);
    if (kimi_tp8_sync_all(handle) != 0) return -4;
    eng->allreduce_mode = mode;
    return 0;
}

int32_t kimi_tp8_get_allreduce_mode(void* handle) {
    if (!handle) return -1;
    return static_cast<const KimiTp8Engine*>(handle)->allreduce_mode;
}

// Wave V7-A ホスト OpenMP 並列オンザフライ量子化ヘルパ:
//   - 列分割 (`kTp8ShardCol`) を含む全シャード方針で「シャード切出し後」の `[sh_out, sh_in]`
//     に対してシャード固有の `row_max_f32` / `row_scale2` とブロック量子化を行う。
static void quantize_bf16_shard_to_int8_g128(
    const uint16_t* full_w,
    int32_t full_in_dim,
    int32_t row_off,
    int32_t col_off,
    int32_t sh_out,
    int32_t sh_in,
    std::vector<int8_t>& out_w,
    std::vector<float>& out_s,
    std::vector<float>& out_rm) {
    const int32_t n_groups = sh_in / kInt8GroupSize;
    out_w.resize(static_cast<size_t>(sh_out) * static_cast<size_t>(sh_in));
    out_s.resize(static_cast<size_t>(sh_out) * static_cast<size_t>(n_groups));
    out_rm.resize(static_cast<size_t>(sh_out));

    // OpenMP 並列実行前に非負 FP8 L1 LUT を 1 回初期化してスレッド競合を防ぐ
    (void)kimi_v7::gb10_spine::get_pos_fp8_e4m3fn_lut_127();

#if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
#endif
    for (int32_t r = 0; r < sh_out; ++r) {
        const uint16_t* src_row = full_w
            + static_cast<size_t>(row_off + r) * static_cast<size_t>(full_in_dim)
            + static_cast<size_t>(col_off);
        int8_t* dst_row = out_w.data() + static_cast<size_t>(r) * static_cast<size_t>(sh_in);
        float*  sc_row  = out_s.data() + static_cast<size_t>(r) * static_cast<size_t>(n_groups);
        float row_max_s = 0.0f;
        for (int32_t g = 0; g < n_groups; ++g) {
            const int32_t base = g * kInt8GroupSize;
            float amax = 0.0f;
            float vals[kInt8GroupSize];
            for (int32_t j = 0; j < kInt8GroupSize; ++j) {
                const float v = kimi_v7::gb10_spine::bf16_u16_to_f32_portable(src_row[base + j]);
                vals[j] = v;
                const float av = std::fabs(v);
                if (av > amax) amax = av;
            }
            const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
            const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            sc_row[g] = sc;
            if (sc > row_max_s) row_max_s = sc;
            for (int32_t j = 0; j < kInt8GroupSize; ++j) {
                int32_t q = static_cast<int32_t>(std::lrintf(vals[j] * inv_sc));
                if (q >  127) q =  127;
                if (q < -127) q = -127;
                dst_row[base + j] = static_cast<int8_t>(q);
            }
        }
        out_rm[static_cast<size_t>(r)] = row_max_s;
    }
}

static void quantize_mxfp8_shard_to_nvfp4_b16(
    const uint8_t* full_w,
    const uint8_t* full_s,
    int32_t full_in_dim,
    int32_t row_off,
    int32_t col_off,
    int32_t sh_out,
    int32_t sh_in,
    std::vector<uint8_t>& out_nib,
    std::vector<uint8_t>& out_sc,
    std::vector<float>& out_rs2) {
    const int32_t full_mx_grps = full_in_dim / kMxfp8GroupSize;
    const int32_t sh_mx_grps   = sh_in / kMxfp8GroupSize;
    const int32_t grp_col_off  = col_off / kMxfp8GroupSize;
    const int32_t nib_row      = sh_in / 2;
    const int32_t n_blks       = sh_in / kNvfp4BlockSize;

    out_nib.resize(static_cast<size_t>(sh_out) * static_cast<size_t>(nib_row));
    out_sc.resize(static_cast<size_t>(sh_out) * static_cast<size_t>(n_blks));
    out_rs2.resize(static_cast<size_t>(sh_out));

    float fp8_lut[256];
    for (int i = 0; i < 256; ++i) {
        fp8_lut[i] = kimi_v7::decode_nvfp4_fp8_e4m3fn(static_cast<uint8_t>(i));
    }

    // OpenMP 並列実行前に非負 FP8 L1 LUT を 1 回初期化してスレッド競合を防ぐ
    (void)kimi_v7::gb10_spine::get_pos_fp8_e4m3fn_lut_127();

#if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
#endif
    for (int32_t r = 0; r < sh_out; ++r) {
        const uint8_t* src_w = full_w
            + static_cast<size_t>(row_off + r) * static_cast<size_t>(full_in_dim)
            + static_cast<size_t>(col_off);
        const uint8_t* src_s = full_s
            + static_cast<size_t>(row_off + r) * static_cast<size_t>(full_mx_grps)
            + static_cast<size_t>(grp_col_off);

        // 各 OpenMP スレッドで行スクラッチバッファを再利用し、行ごとの heap malloc/free を排除する
        thread_local std::vector<float> row_f32;
        if (row_f32.size() < static_cast<size_t>(sh_in)) {
            row_f32.resize(static_cast<size_t>(sh_in));
        }
        float row_amax = 0.0f;
        for (int32_t g = 0; g < sh_mx_grps; ++g) {
            const float gs = kimi_v7::gb10_spine::decode_mxfp8_e8m0_portable(src_s[g]);
            const int32_t base = g * kMxfp8GroupSize;
            for (int32_t i = 0; i < kMxfp8GroupSize; ++i) {
                const float v = fp8_lut[src_w[base + i]] * gs;
                row_f32[static_cast<size_t>(base + i)] = v;
                const float av = std::fabs(v);
                if (av > row_amax) row_amax = av;
            }
        }

        // シャード固有の行最大値から 2 段階スケール row_scale2 = row_amax / (6 * 448) を算出
        const float r_s2 = (row_amax > 0.0f)
            ? (row_amax / (kimi_v7::gb10_spine::kGb10Nvfp4MaxFp4Val * kimi_v7::gb10_spine::kGb10Nvfp4MaxFp8Val))
            : 0.0f;
        out_rs2[static_cast<size_t>(r)] = r_s2;

        uint8_t* dst_nib = out_nib.data() + static_cast<size_t>(r) * static_cast<size_t>(nib_row);
        uint8_t* dst_sc  = out_sc.data()  + static_cast<size_t>(r) * static_cast<size_t>(n_blks);
        for (int32_t b = 0; b < n_blks; ++b) {
            const int32_t base = b * kNvfp4BlockSize;
            float blk_amax = 0.0f;
            for (int32_t i = 0; i < kNvfp4BlockSize; ++i) {
                const float av = std::fabs(row_f32[static_cast<size_t>(base + i)]);
                if (av > blk_amax) blk_amax = av;
            }
            uint8_t sc_byte = 0u;
            float inv_eff = 0.0f;
            if (r_s2 > 0.0f && blk_amax > 0.0f) {
                const float raw_fp8_sc = blk_amax / (kimi_v7::gb10_spine::kGb10Nvfp4MaxFp4Val * r_s2);
                sc_byte = kimi_v7::gb10_spine::encode_pos_fp8_e4m3fn_nearest(raw_fp8_sc);
                const float sc_eff = fp8_lut[sc_byte] * r_s2;
                if (sc_eff > 0.0f) inv_eff = 1.0f / sc_eff;
            }
            dst_sc[b] = sc_byte;
            for (int32_t j = 0; j < 8; ++j) {
                const uint8_t lo = kimi_v7::gb10_spine::encode_fp4_e2m1_nearest(
                    row_f32[static_cast<size_t>(base + 2 * j + 0)] * inv_eff);
                const uint8_t hi = kimi_v7::gb10_spine::encode_fp4_e2m1_nearest(
                    row_f32[static_cast<size_t>(base + 2 * j + 1)] * inv_eff);
                dst_nib[b * 8 + j] = static_cast<uint8_t>((hi << 4) | (lo & 0x0Fu));
            }
        }
    }
}

int32_t kimi_tp8_register_weight(void* handle, const KimiTp8WeightDesc* desc) {
    if (!handle || !desc || !desc->w_host || desc->full_out_dim <= 0 || desc->full_in_dim <= 0) return -1;
    auto* eng = static_cast<KimiTp8Engine*>(handle);
    const int32_t N = eng->n_gpus;
    const int32_t req_kind = desc->kind;
    const int32_t mode = desc->shard_mode;

    if (req_kind != kTp8WeightKindMxfp8 &&
        req_kind != kTp8WeightKindBf16 &&
        req_kind != kTp8WeightKindF32 &&
        req_kind != kTp8WeightKindInt8G128FromBf16 &&
        req_kind != kTp8WeightKindNvfp4B16FromMxfp8) {
        return -1;
    }
    const bool is_mxfp8_src = (req_kind == kTp8WeightKindMxfp8 || req_kind == kTp8WeightKindNvfp4B16FromMxfp8);
    if (is_mxfp8_src && (!desc->s_host || (desc->full_in_dim % kMxfp8GroupSize) != 0)) return -1;

    int32_t sh_out = desc->full_out_dim;
    int32_t sh_in  = desc->full_in_dim;
    int32_t target_gpus = N;

    if (mode == kTp8ShardReplicated) {
        // 全 GPU に同一行列を複製
    } else if (mode == kTp8ShardRow || mode == kTp8ShardKvbHeads) {
        if ((desc->full_out_dim % N) != 0) return -2;
        sh_out = desc->full_out_dim / N;
    } else if (mode == kTp8ShardCol) {
        if ((desc->full_in_dim % N) != 0) return -2;
        sh_in = desc->full_in_dim / N;
        if (is_mxfp8_src && (sh_in % kMxfp8GroupSize) != 0) return -2;
    } else if (mode == kTp8ShardGpu0Only) {
        target_gpus = 1;
    } else {
        return -1;
    }

    // 保護・アライメント不適合時はエラーにせず安全に原形式 (BF16 / MXFP8) へ自動フォールバック
    int32_t kind = req_kind;
    if (kind == kTp8WeightKindInt8G128FromBf16) {
        if (mode == kTp8ShardKvbHeads || sh_in < kInt8GroupSize || (sh_in % kInt8GroupSize) != 0) {
            kind = kTp8WeightKindBf16;
        }
    } else if (kind == kTp8WeightKindNvfp4B16FromMxfp8) {
        if (sh_in < kMxfp8GroupSize || (sh_in % kMxfp8GroupSize) != 0 || (sh_in % kNvfp4BlockSize) != 0) {
            kind = kTp8WeightKindMxfp8;
        }
    }

    size_t w_bytes  = 0ULL;
    size_t s_bytes  = 0ULL;
    size_t rm_bytes = 0ULL;
    if (kind == kTp8WeightKindMxfp8) {
        w_bytes = static_cast<size_t>(sh_out) * static_cast<size_t>(sh_in);
        s_bytes = static_cast<size_t>(sh_out) * static_cast<size_t>(sh_in / kMxfp8GroupSize);
    } else if (kind == kTp8WeightKindBf16) {
        w_bytes = static_cast<size_t>(sh_out) * static_cast<size_t>(sh_in) * sizeof(uint16_t);
    } else if (kind == kTp8WeightKindF32) {
        w_bytes = static_cast<size_t>(sh_out) * static_cast<size_t>(sh_in) * sizeof(float);
    } else if (kind == kTp8WeightKindInt8G128FromBf16) {
        w_bytes  = static_cast<size_t>(sh_out) * static_cast<size_t>(sh_in) * sizeof(int8_t);
        s_bytes  = static_cast<size_t>(sh_out) * static_cast<size_t>(sh_in / kInt8GroupSize) * sizeof(float);
        rm_bytes = static_cast<size_t>(sh_out) * sizeof(float);
    } else {
        // kTp8WeightKindNvfp4B16FromMxfp8
        w_bytes  = static_cast<size_t>(sh_out) * static_cast<size_t>(sh_in / 2);
        s_bytes  = static_cast<size_t>(sh_out) * static_cast<size_t>(sh_in / kNvfp4BlockSize);
        rm_bytes = static_cast<size_t>(sh_out) * sizeof(float);
    }
    const size_t total_alloc_bytes = w_bytes + s_bytes + rm_bytes;

    Tp8WeightRecord rec{};
    rec.kind         = kind;
    rec.shard_mode   = mode;
    rec.full_out_dim = desc->full_out_dim;
    rec.full_in_dim  = desc->full_in_dim;

    // 列分割・オンザフライ量子化用の一時ホスト領域
    std::vector<uint8_t>  col_w_u8;
    std::vector<uint8_t>  col_s_u8;
    std::vector<uint16_t> col_w_u16;
    std::vector<float>    col_w_f32;
    std::vector<int8_t>   q_w_i8;
    std::vector<float>    q_s_i8;
    std::vector<float>    q_rm_i8;
    std::vector<uint8_t>  q_nib_u8;
    std::vector<uint8_t>  q_sc_fp8;
    std::vector<float>    q_rs2_f32;

    auto cleanup_rec = [&]() -> int32_t {
        for (int32_t g = 0; g < target_gpus; ++g) {
            if (cudaSetDevice(eng->gpus[g].gpu_idx) != cudaSuccess) continue;
            if (rec.shards[g].d_w_fp8)      cudaFree(rec.shards[g].d_w_fp8);
            if (rec.shards[g].d_s_e8m0)     cudaFree(rec.shards[g].d_s_e8m0);
            if (rec.shards[g].d_w_bf16)     cudaFree(rec.shards[g].d_w_bf16);
            if (rec.shards[g].d_w_f32)      cudaFree(rec.shards[g].d_w_f32);
            if (rec.shards[g].d_w_i8)       cudaFree(rec.shards[g].d_w_i8);
            if (rec.shards[g].d_s_i8)       cudaFree(rec.shards[g].d_s_i8);
            if (rec.shards[g].d_rm_i8)      cudaFree(rec.shards[g].d_rm_i8);
            if (rec.shards[g].d_w_nibbles)  cudaFree(rec.shards[g].d_w_nibbles);
            if (rec.shards[g].d_sc_fp8)     cudaFree(rec.shards[g].d_sc_fp8);
            if (rec.shards[g].d_row_scale2) cudaFree(rec.shards[g].d_row_scale2);
        }
        return -1;
    };

    for (int32_t g = 0; g < target_gpus; ++g) {
        if (!check_vram_headroom(eng->gpus[g].gpu_idx, total_alloc_bytes, eng->min_free_after_alloc_bytes)) {
            size_t vf = 0, vt = 0;
            (void)cudaMemGetInfo(&vf, &vt);
            std::fprintf(stderr,
                         "[SPINE-REG-ERR] GPU %d headroom fail: free=%.1f MiB need=%.1f MiB min_free=%.1f MiB shape=[%d,%d] kind=%d\n",
                         eng->gpus[g].gpu_idx, static_cast<double>(vf) / kBytesPerMib,
                         static_cast<double>(total_alloc_bytes) / kBytesPerMib,
                         static_cast<double>(eng->min_free_after_alloc_bytes) / kBytesPerMib,
                         sh_out, sh_in, kind);
            return cleanup_rec();
        }
        if (cudaSetDevice(eng->gpus[g].gpu_idx) != cudaSuccess) return cleanup_rec();
        Tp8WeightShard& sh = rec.shards[g];
        sh.kind    = kind;
        sh.out_dim = sh_out;
        sh.in_dim  = sh_in;

        if (kind == kTp8WeightKindMxfp8) {
            if (cudaMalloc(&sh.d_w_fp8, w_bytes) != cudaSuccess ||
                cudaMalloc(&sh.d_s_e8m0, s_bytes) != cudaSuccess) {
                return cleanup_rec();
            }
            const auto* full_w = static_cast<const uint8_t*>(desc->w_host);
            const auto* full_s = static_cast<const uint8_t*>(desc->s_host);
            if (mode == kTp8ShardReplicated || mode == kTp8ShardGpu0Only) {
                if (cudaMemcpy(sh.d_w_fp8, full_w, w_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaMemcpy(sh.d_s_e8m0, full_s, s_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    return cleanup_rec();
                }
            } else if (mode == kTp8ShardRow) {
                const size_t row_off = static_cast<size_t>(g) * static_cast<size_t>(sh_out);
                if (cudaMemcpy(sh.d_w_fp8, full_w + row_off * static_cast<size_t>(sh_in), w_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaMemcpy(sh.d_s_e8m0, full_s + row_off * static_cast<size_t>(sh_in / kMxfp8GroupSize), s_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    return cleanup_rec();
                }
            } else {
                // Column-shard: 各行 r から連続 [g*sh_in .. (g+1)*sh_in) と対応 E8M0 ブロックを抽出
                col_w_u8.resize(w_bytes);
                col_s_u8.resize(s_bytes);
                const size_t full_blk = static_cast<size_t>(desc->full_in_dim / kMxfp8GroupSize);
                const size_t sh_blk   = static_cast<size_t>(sh_in / kMxfp8GroupSize);
                const size_t col_off  = static_cast<size_t>(g) * static_cast<size_t>(sh_in);
                const size_t blk_off  = static_cast<size_t>(g) * sh_blk;
                for (int32_t r = 0; r < sh_out; ++r) {
                    std::memcpy(col_w_u8.data() + static_cast<size_t>(r) * static_cast<size_t>(sh_in),
                                full_w + static_cast<size_t>(r) * static_cast<size_t>(desc->full_in_dim) + col_off,
                                static_cast<size_t>(sh_in));
                    std::memcpy(col_s_u8.data() + static_cast<size_t>(r) * sh_blk,
                                full_s + static_cast<size_t>(r) * full_blk + blk_off,
                                sh_blk);
                }
                if (cudaMemcpy(sh.d_w_fp8, col_w_u8.data(), w_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaMemcpy(sh.d_s_e8m0, col_s_u8.data(), s_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    return cleanup_rec();
                }
            }
        } else if (kind == kTp8WeightKindBf16) {
            if (cudaMalloc(&sh.d_w_bf16, w_bytes) != cudaSuccess) return cleanup_rec();
            const auto* full_w = static_cast<const uint16_t*>(desc->w_host);
            if (mode == kTp8ShardReplicated || mode == kTp8ShardGpu0Only) {
                if (cudaMemcpy(sh.d_w_bf16, full_w, w_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return cleanup_rec();
            } else if (mode == kTp8ShardRow || mode == kTp8ShardKvbHeads) {
                const size_t row_off = static_cast<size_t>(g) * static_cast<size_t>(sh_out);
                if (cudaMemcpy(sh.d_w_bf16, full_w + row_off * static_cast<size_t>(sh_in), w_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    return cleanup_rec();
                }
            } else {
                col_w_u16.resize(static_cast<size_t>(sh_out) * static_cast<size_t>(sh_in));
                const size_t col_off = static_cast<size_t>(g) * static_cast<size_t>(sh_in);
                for (int32_t r = 0; r < sh_out; ++r) {
                    std::memcpy(col_w_u16.data() + static_cast<size_t>(r) * static_cast<size_t>(sh_in),
                                full_w + static_cast<size_t>(r) * static_cast<size_t>(desc->full_in_dim) + col_off,
                                static_cast<size_t>(sh_in) * sizeof(uint16_t));
                }
                if (cudaMemcpy(sh.d_w_bf16, col_w_u16.data(), w_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return cleanup_rec();
            }
        } else if (kind == kTp8WeightKindF32) {
            if (cudaMalloc(&sh.d_w_f32, w_bytes) != cudaSuccess) return cleanup_rec();
            const auto* full_w = static_cast<const float*>(desc->w_host);
            if (mode == kTp8ShardReplicated || mode == kTp8ShardGpu0Only) {
                if (cudaMemcpy(sh.d_w_f32, full_w, w_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return cleanup_rec();
            } else if (mode == kTp8ShardRow) {
                const size_t row_off = static_cast<size_t>(g) * static_cast<size_t>(sh_out);
                if (cudaMemcpy(sh.d_w_f32, full_w + row_off * static_cast<size_t>(sh_in), w_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    return cleanup_rec();
                }
            } else {
                col_w_f32.resize(static_cast<size_t>(sh_out) * static_cast<size_t>(sh_in));
                const size_t col_off = static_cast<size_t>(g) * static_cast<size_t>(sh_in);
                for (int32_t r = 0; r < sh_out; ++r) {
                    std::memcpy(col_w_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(sh_in),
                                full_w + static_cast<size_t>(r) * static_cast<size_t>(desc->full_in_dim) + col_off,
                                static_cast<size_t>(sh_in) * sizeof(float));
                }
                if (cudaMemcpy(sh.d_w_f32, col_w_f32.data(), w_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return cleanup_rec();
            }
        } else if (kind == kTp8WeightKindInt8G128FromBf16) {
            if (cudaMalloc(&sh.d_w_i8, w_bytes) != cudaSuccess ||
                cudaMalloc(&sh.d_s_i8, s_bytes) != cudaSuccess ||
                cudaMalloc(&sh.d_rm_i8, rm_bytes) != cudaSuccess) {
                return cleanup_rec();
            }
            const auto* full_w = static_cast<const uint16_t*>(desc->w_host);
            const bool is_repl = (mode == kTp8ShardReplicated || mode == kTp8ShardGpu0Only);
            if (!is_repl || g == 0) {
                const int32_t row_off = (mode == kTp8ShardRow) ? (g * sh_out) : 0;
                const int32_t col_off = (mode == kTp8ShardCol) ? (g * sh_in)  : 0;
                quantize_bf16_shard_to_int8_g128(
                    full_w, desc->full_in_dim, row_off, col_off, sh_out, sh_in, q_w_i8, q_s_i8, q_rm_i8);
            }
            if (cudaMemcpy(sh.d_w_i8, q_w_i8.data(), w_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(sh.d_s_i8, q_s_i8.data(), s_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(sh.d_rm_i8, q_rm_i8.data(), rm_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                return cleanup_rec();
            }
        } else {
            // kTp8WeightKindNvfp4B16FromMxfp8 (シャード単位 row_scale2 + block-16 量子化)
            if (cudaMalloc(&sh.d_w_nibbles, w_bytes) != cudaSuccess ||
                cudaMalloc(&sh.d_sc_fp8, s_bytes) != cudaSuccess ||
                cudaMalloc(&sh.d_row_scale2, rm_bytes) != cudaSuccess) {
                return cleanup_rec();
            }
            const auto* full_w = static_cast<const uint8_t*>(desc->w_host);
            const auto* full_s = static_cast<const uint8_t*>(desc->s_host);
            const bool is_repl = (mode == kTp8ShardReplicated || mode == kTp8ShardGpu0Only);
            if (!is_repl || g == 0) {
                const int32_t row_off = (mode == kTp8ShardRow) ? (g * sh_out) : 0;
                const int32_t col_off = (mode == kTp8ShardCol) ? (g * sh_in)  : 0;
                quantize_mxfp8_shard_to_nvfp4_b16(
                    full_w, full_s, desc->full_in_dim, row_off, col_off, sh_out, sh_in,
                    q_nib_u8, q_sc_fp8, q_rs2_f32);
            }
            if (cudaMemcpy(sh.d_w_nibbles, q_nib_u8.data(), w_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(sh.d_sc_fp8, q_sc_fp8.data(), s_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(sh.d_row_scale2, q_rs2_f32.data(), rm_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                return cleanup_rec();
            }
        }
        eng->gpus[g].weight_bytes += static_cast<int64_t>(total_alloc_bytes);
    }

    const int32_t wid = static_cast<int32_t>(eng->weights.size());
    eng->weights.push_back(rec);
    return wid;
}

int32_t kimi_tp8_register_kda_layer(void* handle, const KimiTp8KdaLayerDesc* desc) {
    if (!handle || !desc || !desc->res_norm_w || !desc->res_proj_w || !desc->input_norm_w ||
        !desc->q_conv_w || !desc->k_conv_w || !desc->v_conv_w || !desc->o_norm_w ||
        !desc->dt_bias || !desc->a_log) {
        return -1;
    }
    auto* eng = static_cast<KimiTp8Engine*>(handle);
    const int32_t kslot = layer_to_kda_slot(desc->layer_idx);
    if (kslot < 0) return -2;

    auto check_w = [&](int32_t wid, int32_t exp_out, int32_t exp_in) -> bool {
        if (wid < 0 || wid >= static_cast<int32_t>(eng->weights.size())) return false;
        const auto& sh = eng->weights[static_cast<size_t>(wid)].shards[0];
        return (sh.kind != kTp8WeightKindNone) && (sh.out_dim == exp_out) && (sh.in_dim == exp_in);
    };
    if (desc->fa_wid < 0 || desc->fa_wid >= static_cast<int32_t>(eng->weights.size())) return -3;
    const int32_t fa_dim = eng->weights[static_cast<size_t>(desc->fa_wid)].shards[0].out_dim;
    if (fa_dim <= 0 || fa_dim > kMaxKdaFaDim) return -3;
    if (!check_w(desc->fa_wid, fa_dim,        kTp8HiddenDim) ||
        !check_w(desc->q_wid,  eng->inner_loc, kTp8HiddenDim) ||
        !check_w(desc->k_wid,  eng->inner_loc, kTp8HiddenDim) ||
        !check_w(desc->v_wid,  eng->inner_loc, kTp8HiddenDim) ||
        !check_w(desc->fb_wid, eng->inner_loc, fa_dim)        ||
        !check_w(desc->b_wid,  eng->h_loc,     kTp8HiddenDim) ||
        !check_w(desc->g_wid,  eng->inner_loc, kTp8HiddenDim) ||
        !check_w(desc->o_wid,  kTp8HiddenDim,  eng->inner_loc)) {
        return -3;
    }

    Tp8KdaLayerMeta& m = eng->kda_layers[kslot];
    m.layer_idx = desc->layer_idx;
    m.fa_wid = desc->fa_wid; m.q_wid = desc->q_wid; m.k_wid = desc->k_wid; m.v_wid = desc->v_wid;
    m.fb_wid = desc->fb_wid; m.b_wid = desc->b_wid; m.g_wid = desc->g_wid; m.o_wid = desc->o_wid;
    m.gate_lower_bound = desc->gate_lower_bound;

    std::vector<float> conv_packed(static_cast<size_t>(kKdaConvNumStreams) * static_cast<size_t>(eng->inner_loc) * kTp8KdaConvKernel);
    std::vector<float> exp_alog(static_cast<size_t>(eng->h_loc));

    for (int32_t g = 0; g < eng->n_gpus; ++g) {
        const size_t c_off = static_cast<size_t>(g) * static_cast<size_t>(eng->inner_loc);
        const size_t h_off = static_cast<size_t>(g) * static_cast<size_t>(eng->h_loc);
        const size_t conv_one_elems = static_cast<size_t>(eng->inner_loc) * kTp8KdaConvKernel;
        std::memcpy(conv_packed.data() + 0ULL * conv_one_elems, desc->q_conv_w + c_off * kTp8KdaConvKernel, conv_one_elems * sizeof(float));
        std::memcpy(conv_packed.data() + 1ULL * conv_one_elems, desc->k_conv_w + c_off * kTp8KdaConvKernel, conv_one_elems * sizeof(float));
        std::memcpy(conv_packed.data() + 2ULL * conv_one_elems, desc->v_conv_w + c_off * kTp8KdaConvKernel, conv_one_elems * sizeof(float));
        for (int32_t h = 0; h < eng->h_loc; ++h) exp_alog[static_cast<size_t>(h)] = std::exp(desc->a_log[h_off + h]);

        Tp8KdaLayerDev& kd = m.dev[g];
        const int32_t gid = eng->gpus[g].gpu_idx;
        if (!alloc_and_upload_f32(gid, &kd.d_res_norm_w,   desc->res_norm_w,   kTp8HiddenDim) ||
            !alloc_and_upload_f32(gid, &kd.d_res_proj_w,   desc->res_proj_w,   kTp8HiddenDim) ||
            !alloc_and_upload_f32(gid, &kd.d_input_norm_w, desc->input_norm_w, kTp8HiddenDim) ||
            !alloc_and_upload_f32(gid, &kd.d_conv_w,       conv_packed.data(), conv_packed.size()) ||
            !alloc_and_upload_f32(gid, &kd.d_o_norm_w,     desc->o_norm_w,     kTp8KdaHeadDim) ||
            !alloc_and_upload_f32(gid, &kd.d_dt_bias,      desc->dt_bias + c_off, static_cast<size_t>(eng->inner_loc)) ||
            !alloc_and_upload_f32(gid, &kd.d_exp_a_log,    exp_alog.data(),    static_cast<size_t>(eng->h_loc))) {
            return -4;
        }
    }
    m.registered = true;
    return 0;
}

int32_t kimi_tp8_register_dsa_layer(void* handle, const KimiTp8DsaLayerDesc* desc) {
    if (!handle || !desc || !desc->res_norm_w || !desc->res_proj_w || !desc->input_norm_w ||
        !desc->qa_norm_w || !desc->kva_norm_w) {
        return -1;
    }
    auto* eng = static_cast<KimiTp8Engine*>(handle);
    const int32_t dslot = layer_to_dsa_slot(desc->layer_idx);
    if (dslot < 0) return -2;

    auto check_w = [&](int32_t wid, int32_t exp_out, int32_t exp_in) -> bool {
        if (wid < 0 || wid >= static_cast<int32_t>(eng->weights.size())) return false;
        const auto& sh = eng->weights[static_cast<size_t>(wid)].shards[0];
        return (sh.kind != kTp8WeightKindNone) && (sh.out_dim == exp_out) && (sh.in_dim == exp_in);
    };
    if (!check_w(desc->qa_wid,  kTp8MlaQLoraRank,                     kTp8HiddenDim)     ||
        !check_w(desc->qb_wid,  eng->h_loc * kTp8MlaQHeadFullDim,     kTp8MlaQLoraRank)  ||
        !check_w(desc->kva_wid, kTp8MlaQCatDim,                       kTp8HiddenDim)     ||
        !check_w(desc->kvb_wid, eng->h_loc * kTp8DsaKvbPerHeadRows,   kTp8MlaKvLoraRank) ||
        !check_w(desc->g_wid,   eng->inner_loc,                       kTp8HiddenDim)     ||
        !check_w(desc->o_wid,   kTp8HiddenDim,                        eng->inner_loc)) {
        return -3;
    }
    if (eng->weights[static_cast<size_t>(desc->kvb_wid)].kind != kTp8WeightKindBf16) return -3;

    const bool do_idx = (desc->enable_indexer != 0);
    if (do_idx) {
        if (!desc->ik_norm_w || !desc->ik_norm_b ||
            !check_w(desc->wqb_wid, kTp8IdxNumHeads * kTp8IdxHeadDim, kTp8MlaQLoraRank) ||
            !check_w(desc->wk_wid,  kTp8IdxHeadDim,                   kTp8HiddenDim)    ||
            !check_w(desc->wp_wid,  kTp8IdxNumHeads,                  kTp8HiddenDim)) {
            return -3;
        }
    }

    Tp8DsaLayerMeta& m = eng->dsa_layers[dslot];
    m.layer_idx = desc->layer_idx;
    m.qa_wid = desc->qa_wid; m.qb_wid = desc->qb_wid; m.kva_wid = desc->kva_wid;
    m.kvb_wid = desc->kvb_wid; m.g_wid = desc->g_wid; m.o_wid = desc->o_wid;
    m.enable_indexer = do_idx;
    m.wqb_wid = desc->wqb_wid; m.wk_wid = desc->wk_wid; m.wp_wid = desc->wp_wid;
    if (do_idx) {
        m.h_ik.assign(static_cast<size_t>(eng->max_ctx_len) * kTp8IdxHeadDim, 0.0f);
    }

    for (int32_t g = 0; g < eng->n_gpus; ++g) {
        Tp8DsaLayerDev& dd = m.dev[g];
        const int32_t gid = eng->gpus[g].gpu_idx;
        if (!alloc_and_upload_f32(gid, &dd.d_res_norm_w,   desc->res_norm_w,   kTp8HiddenDim) ||
            !alloc_and_upload_f32(gid, &dd.d_res_proj_w,   desc->res_proj_w,   kTp8HiddenDim) ||
            !alloc_and_upload_f32(gid, &dd.d_input_norm_w, desc->input_norm_w, kTp8HiddenDim) ||
            !alloc_and_upload_f32(gid, &dd.d_qa_norm_w,    desc->qa_norm_w,    kTp8MlaQLoraRank) ||
            !alloc_and_upload_f32(gid, &dd.d_kva_norm_w,   desc->kva_norm_w,   kTp8MlaKvLoraRank)) {
            return -4;
        }
        if (do_idx && g == 0) {
            if (!alloc_and_upload_f32(gid, &dd.d_ik_norm_w, desc->ik_norm_w, kTp8IdxHeadDim) ||
                !alloc_and_upload_f32(gid, &dd.d_ik_norm_b, desc->ik_norm_b, kTp8IdxHeadDim)) {
                return -4;
            }
        }
    }
    m.registered = true;
    return 0;
}

int32_t kimi_tp8_register_dense_mlp_layer(void* handle, const KimiTp8DenseMlpDesc* desc) {
    if (!handle || !desc || desc->layer_idx < 0 || desc->layer_idx >= kTp8NumLayersTotal ||
        !desc->res_norm_w || !desc->res_proj_w || !desc->post_norm_w) {
        return -1;
    }
    auto* eng = static_cast<KimiTp8Engine*>(handle);
    if (desc->gate_wid < 0 || desc->up_wid < 0 || desc->down_wid < 0 ||
        desc->gate_wid >= static_cast<int32_t>(eng->weights.size()) ||
        desc->up_wid   >= static_cast<int32_t>(eng->weights.size()) ||
        desc->down_wid >= static_cast<int32_t>(eng->weights.size())) {
        return -2;
    }
    const auto& sg = eng->weights[static_cast<size_t>(desc->gate_wid)].shards[0];
    const auto& su = eng->weights[static_cast<size_t>(desc->up_wid)].shards[0];
    const auto& sd = eng->weights[static_cast<size_t>(desc->down_wid)].shards[0];
    if (sg.in_dim != kTp8HiddenDim || su.in_dim != kTp8HiddenDim || sd.out_dim != kTp8HiddenDim ||
        sg.out_dim != su.out_dim || sg.out_dim != sd.in_dim || sg.out_dim > kMaxScratchActCols) {
        return -3;
    }

    Tp8DenseMlpMeta& m = eng->dense_mlp[desc->layer_idx];
    m.layer_idx = desc->layer_idx;
    m.gate_wid = desc->gate_wid; m.up_wid = desc->up_wid; m.down_wid = desc->down_wid;
    m.inter_loc = sg.out_dim;

    for (int32_t g = 0; g < eng->n_gpus; ++g) {
        Tp8DenseMlpDev& md = m.dev[g];
        const int32_t gid = eng->gpus[g].gpu_idx;
        if (!alloc_and_upload_f32(gid, &md.d_res_norm_w,  desc->res_norm_w,  kTp8HiddenDim) ||
            !alloc_and_upload_f32(gid, &md.d_res_proj_w,  desc->res_proj_w,  kTp8HiddenDim) ||
            !alloc_and_upload_f32(gid, &md.d_post_norm_w, desc->post_norm_w, kTp8HiddenDim)) {
            return -4;
        }
    }
    m.registered = true;
    return 0;
}

int32_t kimi_tp8_register_moe_spine_layer(void* handle, const KimiTp8MoeSpineLayerDesc* desc) {
    if (!handle || !desc || desc->layer_idx < 0 || desc->layer_idx >= kTp8NumLayersTotal ||
        !desc->res_norm_w || !desc->res_proj_w || !desc->post_norm_w || !desc->routed_norm_w) {
        return -1;
    }
    auto* eng = static_cast<KimiTp8Engine*>(handle);
    const int32_t wids[6] = {
        desc->gate_wid, desc->routed_down_wid, desc->routed_up_wid,
        desc->shared_gate_wid, desc->shared_up_wid, desc->shared_down_wid
    };
    for (int32_t w : wids) {
        if (w < 0 || w >= static_cast<int32_t>(eng->weights.size())) return -2;
    }
    const auto& wg  = eng->weights[static_cast<size_t>(desc->gate_wid)];
    const auto& wrd = eng->weights[static_cast<size_t>(desc->routed_down_wid)];
    const auto& wru = eng->weights[static_cast<size_t>(desc->routed_up_wid)];
    const auto& wsg = eng->weights[static_cast<size_t>(desc->shared_gate_wid)];
    const auto& wsu = eng->weights[static_cast<size_t>(desc->shared_up_wid)];
    const auto& wsd = eng->weights[static_cast<size_t>(desc->shared_down_wid)];

    if (wg.shards[0].in_dim != kTp8HiddenDim || wrd.shards[0].in_dim != kTp8HiddenDim ||
        wru.shards[0].out_dim != kTp8HiddenDim || wrd.full_out_dim != wru.full_in_dim ||
        wrd.shards[0].out_dim != wru.shards[0].in_dim ||
        wg.shards[0].out_dim > kMaxPreLogitsColsPerGpu ||
        wrd.shards[0].out_dim > kMaxPreLatentColsPerGpu ||
        wsg.shards[0].in_dim != kTp8HiddenDim || wsu.shards[0].in_dim != kTp8HiddenDim ||
        wsd.shards[0].out_dim != kTp8HiddenDim ||
        wsg.shards[0].out_dim != wsu.shards[0].out_dim ||
        wsg.shards[0].out_dim != wsd.shards[0].in_dim ||
        wsg.shards[0].out_dim > kMaxScratchActCols) {
        return -3;
    }

    Tp8MoeSpineMeta& m = eng->moe_layers[desc->layer_idx];
    m.layer_idx       = desc->layer_idx;
    m.gate_wid        = desc->gate_wid;
    m.routed_down_wid = desc->routed_down_wid;
    m.routed_up_wid   = desc->routed_up_wid;
    m.shared_gate_wid = desc->shared_gate_wid;
    m.shared_up_wid   = desc->shared_up_wid;
    m.shared_down_wid = desc->shared_down_wid;
    m.full_experts    = wg.full_out_dim;
    m.experts_loc     = wg.shards[0].out_dim;
    m.full_latent     = wrd.full_out_dim;
    m.latent_loc      = wrd.shards[0].out_dim;
    m.shared_loc      = wsg.shards[0].out_dim;
    m.h_routed_norm_w.assign(desc->routed_norm_w, desc->routed_norm_w + m.full_latent);

    for (int32_t g = 0; g < eng->n_gpus; ++g) {
        Tp8MoeSpineDev& md = m.dev[g];
        const int32_t gid = eng->gpus[g].gpu_idx;
        if (!alloc_and_upload_f32(gid, &md.d_res_norm_w,  desc->res_norm_w,  kTp8HiddenDim) ||
            !alloc_and_upload_f32(gid, &md.d_res_proj_w,  desc->res_proj_w,  kTp8HiddenDim) ||
            !alloc_and_upload_f32(gid, &md.d_post_norm_w, desc->post_norm_w, kTp8HiddenDim)) {
            return -4;
        }
    }
    m.registered = true;
    return 0;
}

int32_t kimi_tp8_register_output_head_norms(
    void* handle,
    const float* output_res_norm_w,
    const float* output_res_proj_w,
    const float* final_norm_w) {
    if (!handle || !output_res_norm_w || !output_res_proj_w || !final_norm_w) return -1;
    auto* eng = static_cast<KimiTp8Engine*>(handle);
    const int32_t gid0 = eng->gpus[0].gpu_idx;
    if (!alloc_and_upload_f32(gid0, &eng->gpus[0].d_out_res_norm_w, output_res_norm_w, kTp8HiddenDim) ||
        !alloc_and_upload_f32(gid0, &eng->gpus[0].d_out_res_proj_w, output_res_proj_w, kTp8HiddenDim) ||
        !alloc_and_upload_f32(gid0, &eng->gpus[0].d_final_norm_w,   final_norm_w,      kTp8HiddenDim)) {
        return -4;
    }
    eng->output_norms_registered = true;
    return 0;
}

int32_t kimi_tp8_begin_step(void* handle, const float* h_embed_host, int32_t n_tok, int32_t anchor_token_id) {
    if (!handle || !h_embed_host || n_tok <= 0 || n_tok > kTp8MaxStepTokens) return -1;
    auto* eng = static_cast<KimiTp8Engine*>(handle);
    const size_t bytes = static_cast<size_t>(n_tok) * kTp8HiddenDim * sizeof(float);
    // 連続呼び出し時（1層ループテスト等）に前回非同期 H2D 完了前に h_pin_embed を上書きする競合を防止
    if (eng->embed_h2d_pending) {
        for (int32_t g = 0; g < eng->n_gpus; ++g) {
            if (cudaEventSynchronize(eng->gpus[g].ev_embed_h2d_done) != cudaSuccess) return -4;
        }
    }
    std::memcpy(eng->h_pin_embed, h_embed_host, bytes);
    for (int32_t g = 0; g < eng->n_gpus; ++g) {
        if (cudaSetDevice(eng->gpus[g].gpu_idx) != cudaSuccess) return -4;
        if (cudaMemcpyAsync(eng->gpus[g].d_h, eng->h_pin_embed, bytes,
                            cudaMemcpyHostToDevice, eng->gpus[g].compute_stream) != cudaSuccess ||
            cudaEventRecord(eng->gpus[g].ev_embed_h2d_done, eng->gpus[g].compute_stream) != cudaSuccess ||
            cudaMemcpyAsync(eng->gpus[g].d_prefix_sum, eng->gpus[g].d_h, bytes,
                            cudaMemcpyDeviceToDevice, eng->gpus[g].compute_stream) != cudaSuccess) {
            return -4;
        }
    }
    eng->embed_h2d_pending = true;
    eng->step_n_tok = n_tok;
    eng->resi_stack_len = 0;
    eng->last_anchor_token_id = anchor_token_id;
    return 0;
}

int32_t kimi_tp8_record_aux_hidden_slot(void* handle, int32_t aux_slot) {
    if (!handle || aux_slot < 0 || aux_slot >= kKimiDsparkAuxLayerCount) return -1;
    auto* eng = static_cast<KimiTp8Engine*>(handle);
    if (eng->step_n_tok <= 0) return -1;
    if (cudaSetDevice(eng->gpus[0].gpu_idx) != cudaSuccess) return -4;
    const unsigned int tb = static_cast<unsigned int>((kTp8HiddenDim + kElementwiseThreads - 1) / kElementwiseThreads);
    for (int32_t t = 0; t < eng->step_n_tok; ++t) {
        __half* dst = eng->d_aux_hidden + (static_cast<size_t>(t) * kKimiDsparkAuxLayerCount + aux_slot) * kTp8HiddenDim;
        const float* src = eng->gpus[0].d_h + static_cast<size_t>(t) * kTp8HiddenDim;
        kernel_tp8_copy_f32_to_fp16<<<tb, kElementwiseThreads, 0, eng->gpus[0].compute_stream>>>(src, dst, kTp8HiddenDim);
    }
    return 0;
}

int32_t kimi_tp8_kda_layer_step(void* handle, int32_t layer_idx, int32_t save_snapshot) {
    if (!handle) return -1;
    auto* eng = static_cast<KimiTp8Engine*>(handle);
    const int32_t kslot = layer_to_kda_slot(layer_idx);
    if (kslot < 0) return -2;
    Tp8KdaLayerMeta& m = eng->kda_layers[kslot];
    if (!m.registered) return -6;
    const int32_t n_tok = eng->step_n_tok;
    if (n_tok <= 0 || n_tok > kTp8MaxStepTokens) return -1;

    const float* rn[kTp8MaxGpus];
    const float* rp[kTp8MaxGpus];
    const float* inw[kTp8MaxGpus];
    for (int32_t g = 0; g < eng->n_gpus; ++g) {
        rn[g] = m.dev[g].d_res_norm_w;
        rp[g] = m.dev[g].d_res_proj_w;
        inw[g] = m.dev[g].d_input_norm_w;
    }
    bool banked = false;
    if (prepare_attention_layer_inputs(eng, layer_idx, rn, rp, inw, &banked) != 0) return -4;

    // Multi-chunk Neural Scout exact rollback contract (opt-in):
    //   save_snapshot == 0 : normal step, clear snapshot
    //   save_snapshot == 1 : save pre-step KDA state + per-token hist (n_tok <= 16 verify partial-accept)
    //   save_snapshot == 2 : save pre-step KDA state ONLY (works for any n_tok <= 32, keep == 0 rollback)
    //   save_snapshot <  0 : preserve existing KDA snapshot untouched across subsequent Scout chunks
    const bool preserve_snap = (save_snapshot < 0);
    const bool do_snap_state = (save_snapshot == 2) || ((save_snapshot == 1) && (n_tok <= kMaxVerifySnapshotTok));
    const bool do_snap_hist  = (save_snapshot == 1) && (n_tok <= kMaxVerifySnapshotTok);
    if (!preserve_snap) {
        m.has_snapshot = do_snap_state;
        m.snap_ctx_len = m.cur_ctx_len;
        m.snap_n_tok   = do_snap_hist ? n_tok : 0;
    }
    m.tree_active  = false;

    const size_t s_bytes    = eng->kda_state_elems_per_layer * sizeof(float);
    const size_t conv_bytes = eng->kda_conv_elems_per_layer * sizeof(float);
    const size_t inner_all  = static_cast<size_t>(n_tok) * static_cast<size_t>(eng->inner_loc);
    const size_t beta_all   = static_cast<size_t>(n_tok) * static_cast<size_t>(eng->h_loc);
    const unsigned int prep_blocks = static_cast<unsigned int>((inner_all + kElementwiseThreads - 1ULL) / kElementwiseThreads);

    // 全 N GPU 同時並列実行 (各 GPU 12 heads のみ -> 768 KiB L2 常駐!)
    for (int32_t g = 0; g < eng->n_gpus; ++g) {
        if (cudaSetDevice(eng->gpus[g].gpu_idx) != cudaSuccess) return -4;
        Tp8GpuDevice& d = eng->gpus[g];
        cudaStream_t st = d.compute_stream;
        const Tp8KdaLayerDev& kd = m.dev[g];

        if (do_snap_state) {
            cudaMemcpyAsync(kda_s_snap_ptr(eng, g, kslot), kda_s_ptr(eng, g, kslot), s_bytes, cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(kda_conv_snap_ptr(eng, g, kslot), kda_conv_ptr(eng, g, kslot), conv_bytes, cudaMemcpyDeviceToDevice, st);
        }

        if ((eng->v7_turbo_mask & kTp8V7TurboOooStreamsBit) != 0) {
            // OOO 3-Stream 並列: d.d_cur は読取専用・出力バッファは全て非重複のため安全に同時実行できる。
            if (cudaEventRecord(d.ev_ooo_fork, st) != cudaSuccess ||
                cudaStreamWaitEvent(d.ooo_stream_b, d.ev_ooo_fork, 0) != cudaSuccess ||
                cudaStreamWaitEvent(d.ooo_stream_c, d.ev_ooo_fork, 0) != cudaSuccess) {
                return -4;
            }
            if (dispatch_shard_linear(eng, g, m.fa_wid, d.d_cur,    d.d_kda_fa,   n_tok, 1) != 0 ||
                dispatch_shard_linear(eng, g, m.fb_wid, d.d_kda_fa, d.d_kda_g1,   n_tok, 1) != 0 ||
                dispatch_shard_linear(eng, g, m.b_wid,  d.d_cur,    d.d_kda_beta, n_tok, 1) != 0 ||
                dispatch_shard_linear(eng, g, m.v_wid,  d.d_cur,    d.d_kda_v,    n_tok, 2) != 0 ||
                dispatch_shard_linear(eng, g, m.g_wid,  d.d_cur,    d.d_kda_g2,   n_tok, 2) != 0 ||
                dispatch_shard_linear(eng, g, m.q_wid,  d.d_cur,    d.d_kda_q,    n_tok, 0) != 0 ||
                dispatch_shard_linear(eng, g, m.k_wid,  d.d_cur,    d.d_kda_k,    n_tok, 0) != 0) {
                return -4;
            }
            if (cudaEventRecord(d.ev_ooo_b_done, d.ooo_stream_b) != cudaSuccess ||
                cudaEventRecord(d.ev_ooo_c_done, d.ooo_stream_c) != cudaSuccess ||
                cudaStreamWaitEvent(st, d.ev_ooo_b_done, 0) != cudaSuccess ||
                cudaStreamWaitEvent(st, d.ev_ooo_c_done, 0) != cudaSuccess) {
                return -4;
            }
        } else {
            if (dispatch_shard_linear(eng, g, m.fa_wid, d.d_cur,    d.d_kda_fa,   n_tok) != 0 ||
                dispatch_shard_linear(eng, g, m.q_wid,  d.d_cur,    d.d_kda_q,    n_tok) != 0 ||
                dispatch_shard_linear(eng, g, m.k_wid,  d.d_cur,    d.d_kda_k,    n_tok) != 0 ||
                dispatch_shard_linear(eng, g, m.v_wid,  d.d_cur,    d.d_kda_v,    n_tok) != 0 ||
                dispatch_shard_linear(eng, g, m.fb_wid, d.d_kda_fa, d.d_kda_g1,   n_tok) != 0 ||
                dispatch_shard_linear(eng, g, m.b_wid,  d.d_cur,    d.d_kda_beta, n_tok) != 0 ||
                dispatch_shard_linear(eng, g, m.g_wid,  d.d_cur,    d.d_kda_g2,   n_tok) != 0) {
                return -4;
            }
        }

        kernel_tp8_kda_prep_gates<<<prep_blocks, kElementwiseThreads, 0, st>>>(
            d.d_kda_g1, d.d_kda_beta, kd.d_dt_bias, kd.d_exp_a_log, m.gate_lower_bound, n_tok, eng->h_loc);

        if (do_snap_hist) {
            cudaMemcpyAsync(kda_hist_q(eng, g, kslot),    d.d_kda_q,    inner_all * sizeof(float), cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(kda_hist_k(eng, g, kslot),    d.d_kda_k,    inner_all * sizeof(float), cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(kda_hist_v(eng, g, kslot),    d.d_kda_v,    inner_all * sizeof(float), cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(kda_hist_g1(eng, g, kslot),   d.d_kda_g1,   inner_all * sizeof(float), cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(kda_hist_g2(eng, g, kslot),   d.d_kda_g2,   inner_all * sizeof(float), cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(kda_hist_beta(eng, g, kslot), d.d_kda_beta, beta_all * sizeof(float),  cudaMemcpyDeviceToDevice, st);
        }

        kernel_tp8_kda_conv1d_silu_l2<<<dim3(static_cast<unsigned int>(eng->h_loc), kKdaConvNumStreams),
                                        kTp8KdaHeadDim, 0, st>>>(
            d.d_kda_q, d.d_kda_k, d.d_kda_v, kd.d_conv_w, kda_conv_ptr(eng, g, kslot), n_tok, eng->h_loc);
        if (eng->use_kda_reg_state) {
            float* sp = kda_s_ptr(eng, g, kslot);
            kernel_tp8_kda_delta_recurrence_reg256<true, true><<<static_cast<unsigned int>(eng->h_loc), kKdaReg256Threads, 0, st>>>(
                d.d_kda_q, d.d_kda_k, d.d_kda_v, d.d_kda_g1, d.d_kda_beta,
                kd.d_o_norm_w, d.d_kda_g2, sp, sp, d.d_kda_out, n_tok, eng->h_loc);
        } else {
            kernel_tp8_kda_delta_recurrence<<<static_cast<unsigned int>(eng->h_loc), kTp8KdaHeadDim, 0, st>>>(
                d.d_kda_q, d.d_kda_k, d.d_kda_v, d.d_kda_g1, d.d_kda_beta,
                kd.d_o_norm_w, d.d_kda_g2, kda_s_ptr(eng, g, kslot), d.d_kda_out, n_tok, eng->h_loc);
        }

        // 1/8 列分割 o_proj -> d_part[g]
        if (dispatch_shard_linear(eng, g, m.o_wid, d.d_kda_out, d.d_part, n_tok) != 0) return -4;
    }

    // 1 回だけ FP16 Posted Push AllReduce -> 全 8 GPU の d_prefix_sum をビット一致更新 (ホスト同期ゼロ!)
    if (launch_allreduce_and_update(eng, n_tok, 0, banked ? 0 : 1) != 0) return -4;

    m.cur_ctx_len += n_tok;
    if (m.cur_ctx_len > eng->cur_ctx_len) eng->cur_ctx_len = m.cur_ctx_len;
    eng->kv_generation_id += 1ULL;
    return 0;
}

int32_t kimi_tp8_kda_layer_tree_step(void* handle, int32_t layer_idx, const KisnTreeVerifyPlan* plan) {
    uint16_t valid_masks[kKimiTreeMaxNodes];
    if (!handle || !validate_tree_verify_plan(plan, valid_masks)) return -1;
    auto* eng = static_cast<KimiTp8Engine*>(handle);
    const int32_t kslot = layer_to_kda_slot(layer_idx);
    if (kslot < 0) return -2;
    Tp8KdaLayerMeta& m = eng->kda_layers[kslot];
    if (!m.registered) return -6;
    const int32_t n_nodes = plan->n_nodes;
    if (eng->step_n_tok != n_nodes) return -1;

    const float* rn[kTp8MaxGpus];
    const float* rp[kTp8MaxGpus];
    const float* inw[kTp8MaxGpus];
    for (int32_t g = 0; g < eng->n_gpus; ++g) {
        rn[g] = m.dev[g].d_res_norm_w;
        rp[g] = m.dev[g].d_res_proj_w;
        inw[g] = m.dev[g].d_input_norm_w;
    }
    bool banked = false;
    if (prepare_attention_layer_inputs(eng, layer_idx, rn, rp, inw, &banked) != 0) return -4;

    // KTR4 ゼロロールバック上書きツリー再検証 (superseding tree):
    // 既に未確定ツリーが走っている場合は元スナップショット (m.snap_ctx_len) を保持し、
    // live 状態ではなく元スナップショットから作業バッファを復元する (`kimi_v7_fast_engine.cu` と同一契約)。
    const bool is_probe = eng->probe_readonly_mode;
    const bool superseding_tree = is_probe || m.tree_active;
    const int32_t base_ctx = superseding_tree ? m.snap_ctx_len : m.cur_ctx_len;
    if (!is_probe) {
        m.has_snapshot = true;
        m.tree_active  = true;
        m.snap_ctx_len = base_ctx;
        m.snap_n_tok   = n_nodes;
    }

    int32_t child_cnt[kKimiTreeMaxNodes] = {0};
    int32_t child_list[kKimiTreeMaxNodes][kKimiTreeMaxNodes];
    for (int32_t i = 1; i < n_nodes; ++i) {
        const int32_t p = plan->parent_idx[i];
        child_list[p][child_cnt[p]++] = i;
    }

    const size_t s_bytes    = eng->kda_state_elems_per_layer * sizeof(float);
    const size_t conv_bytes = eng->kda_conv_elems_per_layer * sizeof(float);
    const size_t inner_all  = static_cast<size_t>(n_nodes) * static_cast<size_t>(eng->inner_loc);
    const unsigned int prep_blocks = static_cast<unsigned int>((inner_all + kElementwiseThreads - 1ULL) / kElementwiseThreads);

    for (int32_t g = 0; g < eng->n_gpus; ++g) {
        if (cudaSetDevice(eng->gpus[g].gpu_idx) != cudaSuccess) return -4;
        Tp8GpuDevice& d = eng->gpus[g];
        cudaStream_t st = d.compute_stream;
        const Tp8KdaLayerDev& kd = m.dev[g];

        float* h_q    = kda_hist_q(eng, g, kslot);
        float* h_k    = kda_hist_k(eng, g, kslot);
        float* h_v    = kda_hist_v(eng, g, kslot);
        float* h_g1   = kda_hist_g1(eng, g, kslot);
        float* h_g2   = kda_hist_g2(eng, g, kslot);
        float* h_beta = kda_hist_beta(eng, g, kslot);

        if ((eng->v7_turbo_mask & kTp8V7TurboOooStreamsBit) != 0) {
            if (cudaEventRecord(d.ev_ooo_fork, st) != cudaSuccess ||
                cudaStreamWaitEvent(d.ooo_stream_b, d.ev_ooo_fork, 0) != cudaSuccess ||
                cudaStreamWaitEvent(d.ooo_stream_c, d.ev_ooo_fork, 0) != cudaSuccess) {
                return -4;
            }
            if (dispatch_shard_linear(eng, g, m.fa_wid, d.d_cur,    d.d_kda_fa, n_nodes, 1) != 0 ||
                dispatch_shard_linear(eng, g, m.fb_wid, d.d_kda_fa, h_g1,       n_nodes, 1) != 0 ||
                dispatch_shard_linear(eng, g, m.b_wid,  d.d_cur,    h_beta,     n_nodes, 1) != 0 ||
                dispatch_shard_linear(eng, g, m.v_wid,  d.d_cur,    h_v,        n_nodes, 2) != 0 ||
                dispatch_shard_linear(eng, g, m.g_wid,  d.d_cur,    h_g2,       n_nodes, 2) != 0 ||
                dispatch_shard_linear(eng, g, m.q_wid,  d.d_cur,    h_q,        n_nodes, 0) != 0 ||
                dispatch_shard_linear(eng, g, m.k_wid,  d.d_cur,    h_k,        n_nodes, 0) != 0) {
                return -4;
            }
            if (cudaEventRecord(d.ev_ooo_b_done, d.ooo_stream_b) != cudaSuccess ||
                cudaEventRecord(d.ev_ooo_c_done, d.ooo_stream_c) != cudaSuccess ||
                cudaStreamWaitEvent(st, d.ev_ooo_b_done, 0) != cudaSuccess ||
                cudaStreamWaitEvent(st, d.ev_ooo_c_done, 0) != cudaSuccess) {
                return -4;
            }
        } else {
            if (dispatch_shard_linear(eng, g, m.fa_wid, d.d_cur,    d.d_kda_fa, n_nodes) != 0 ||
                dispatch_shard_linear(eng, g, m.q_wid,  d.d_cur,    h_q,        n_nodes) != 0 ||
                dispatch_shard_linear(eng, g, m.k_wid,  d.d_cur,    h_k,        n_nodes) != 0 ||
                dispatch_shard_linear(eng, g, m.v_wid,  d.d_cur,    h_v,        n_nodes) != 0 ||
                dispatch_shard_linear(eng, g, m.fb_wid, d.d_kda_fa, h_g1,       n_nodes) != 0 ||
                dispatch_shard_linear(eng, g, m.b_wid,  d.d_cur,    h_beta,     n_nodes) != 0 ||
                dispatch_shard_linear(eng, g, m.g_wid,  d.d_cur,    h_g2,       n_nodes) != 0) {
                return -4;
            }
        }
        kernel_tp8_kda_prep_gates<<<prep_blocks, kElementwiseThreads, 0, st>>>(
            h_g1, h_beta, kd.d_dt_bias, kd.d_exp_a_log, m.gate_lower_bound, n_nodes, eng->h_loc);

        if (!superseding_tree) {
            cudaMemcpyAsync(kda_s_snap_ptr(eng, g, kslot),    kda_s_ptr(eng, g, kslot),    s_bytes,    cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(kda_conv_snap_ptr(eng, g, kslot), kda_conv_ptr(eng, g, kslot), conv_bytes, cudaMemcpyDeviceToDevice, st);
        }
        const float* src_s    = superseding_tree ? kda_s_snap_ptr(eng, g, kslot)    : kda_s_ptr(eng, g, kslot);
        const float* src_conv = superseding_tree ? kda_conv_snap_ptr(eng, g, kslot) : kda_conv_ptr(eng, g, kslot);
        if (!eng->use_kda_reg_state) {
            cudaMemcpyAsync(d.d_kda_s_work, src_s, s_bytes, cudaMemcpyDeviceToDevice, st);
        }
        cudaMemcpyAsync(d.d_kda_conv_work, src_conv, conv_bytes, cudaMemcpyDeviceToDevice, st);

        auto eval_subtree = [&](auto&& self, int32_t start_node, size_t bdepth, const float* state_in_ptr) -> void {
            Tp8NodeIdList chain{};
            int32_t cnt = 0;
            int32_t cur = start_node;
            while (true) {
                chain.ids[cnt++] = cur;
                if (child_cnt[cur] == 1) cur = child_list[cur][0];
                else break;
            }
            const int32_t tail = chain.ids[cnt - 1];
            const bool has_fork = (child_cnt[tail] > 1);
            bool is_identity_full = (bdepth == 0 && !has_fork && cnt == n_nodes);
            if (is_identity_full) {
                for (int32_t ci = 0; ci < cnt; ++ci) {
                    if (chain.ids[ci] != ci) { is_identity_full = false; break; }
                }
            }
            const size_t ce = static_cast<size_t>(cnt) * static_cast<size_t>(eng->inner_loc);
            const unsigned int cb = static_cast<unsigned int>((ce + kElementwiseThreads - 1ULL) / kElementwiseThreads);
            kernel_tp8_kda_gather_nodes<<<cb, kElementwiseThreads, 0, st>>>(
                h_q, h_k, h_v, h_g1, h_g2, h_beta,
                d.d_kda_q, d.d_kda_k, d.d_kda_v, d.d_kda_g1, d.d_kda_g2, d.d_kda_beta,
                chain, cnt, eng->h_loc);
            kernel_tp8_kda_conv1d_silu_l2<<<dim3(static_cast<unsigned int>(eng->h_loc), kKdaConvNumStreams),
                                            kTp8KdaHeadDim, 0, st>>>(
                d.d_kda_q, d.d_kda_k, d.d_kda_v, kd.d_conv_w, d.d_kda_conv_work, cnt, eng->h_loc);

            if (eng->use_kda_reg_state) {
                float* out_dst = is_identity_full ? d.d_act_c : d.d_kda_out;
                if (has_fork) {
                    while (d.d_kda_branch_s.size() <= bdepth) {
                        float* tmp = nullptr;
                        if (cudaMalloc(&tmp, s_bytes) != cudaSuccess) break;
                        d.d_kda_branch_s.push_back(tmp);
                    }
                    while (d.d_kda_branch_conv.size() <= bdepth) {
                        float* tmp = nullptr;
                        if (cudaMalloc(&tmp, conv_bytes) != cudaSuccess) break;
                        d.d_kda_branch_conv.push_back(tmp);
                    }
                    float* bs = (bdepth < d.d_kda_branch_s.size()) ? d.d_kda_branch_s[bdepth] : d.d_kda_s_work;
                    float* bc = (bdepth < d.d_kda_branch_conv.size()) ? d.d_kda_branch_conv[bdepth] : nullptr;
                    // Write branch state DIRECTLY into bs (ZERO state_s cudaMemcpyAsync!)
                    kernel_tp8_kda_delta_recurrence_reg256<true, true><<<static_cast<unsigned int>(eng->h_loc), kKdaReg256Threads, 0, st>>>(
                        d.d_kda_q, d.d_kda_k, d.d_kda_v, d.d_kda_g1, d.d_kda_beta,
                        kd.d_o_norm_w, d.d_kda_g2, state_in_ptr, bs, out_dst, cnt, eng->h_loc);
                    if (!is_identity_full) {
                        kernel_tp8_kda_scatter_out<<<cb, kElementwiseThreads, 0, st>>>(
                            d.d_kda_out, d.d_act_c, chain, cnt, eng->inner_loc);
                    }
                    if (bc) cudaMemcpyAsync(bc, d.d_kda_conv_work, conv_bytes, cudaMemcpyDeviceToDevice, st);
                    for (int32_t ci = 0; ci < child_cnt[tail]; ++ci) {
                        if (ci > 0 && bc) {
                            cudaMemcpyAsync(d.d_kda_conv_work, bc, conv_bytes, cudaMemcpyDeviceToDevice, st);
                        }
                        self(self, child_list[tail][ci], bdepth + 1, bs);
                    }
                } else {
                    // Leaf chain: ZERO state_s write! (commit_tree_path always replays from snap)
                    kernel_tp8_kda_delta_recurrence_reg256<true, false><<<static_cast<unsigned int>(eng->h_loc), kKdaReg256Threads, 0, st>>>(
                        d.d_kda_q, d.d_kda_k, d.d_kda_v, d.d_kda_g1, d.d_kda_beta,
                        kd.d_o_norm_w, d.d_kda_g2, state_in_ptr, nullptr, out_dst, cnt, eng->h_loc);
                    if (!is_identity_full) {
                        kernel_tp8_kda_scatter_out<<<cb, kElementwiseThreads, 0, st>>>(
                            d.d_kda_out, d.d_act_c, chain, cnt, eng->inner_loc);
                    }
                }
            } else {
                kernel_tp8_kda_delta_recurrence<<<static_cast<unsigned int>(eng->h_loc), kTp8KdaHeadDim, 0, st>>>(
                    d.d_kda_q, d.d_kda_k, d.d_kda_v, d.d_kda_g1, d.d_kda_beta,
                    kd.d_o_norm_w, d.d_kda_g2, d.d_kda_s_work, d.d_kda_out, cnt, eng->h_loc);
                kernel_tp8_kda_scatter_out<<<cb, kElementwiseThreads, 0, st>>>(
                    d.d_kda_out, d.d_act_c, chain, cnt, eng->inner_loc);

                if (has_fork) {
                    while (d.d_kda_branch_s.size() <= bdepth) {
                        float* tmp = nullptr;
                        if (cudaMalloc(&tmp, s_bytes) != cudaSuccess) break;
                        d.d_kda_branch_s.push_back(tmp);
                    }
                    while (d.d_kda_branch_conv.size() <= bdepth) {
                        float* tmp = nullptr;
                        if (cudaMalloc(&tmp, conv_bytes) != cudaSuccess) break;
                        d.d_kda_branch_conv.push_back(tmp);
                    }
                    float* bs = (bdepth < d.d_kda_branch_s.size()) ? d.d_kda_branch_s[bdepth] : nullptr;
                    float* bc = (bdepth < d.d_kda_branch_conv.size()) ? d.d_kda_branch_conv[bdepth] : nullptr;
                    if (bs) cudaMemcpyAsync(bs, d.d_kda_s_work, s_bytes, cudaMemcpyDeviceToDevice, st);
                    if (bc) cudaMemcpyAsync(bc, d.d_kda_conv_work, conv_bytes, cudaMemcpyDeviceToDevice, st);
                    for (int32_t ci = 0; ci < child_cnt[tail]; ++ci) {
                        if (ci > 0) {
                            if (bs) cudaMemcpyAsync(d.d_kda_s_work, bs, s_bytes, cudaMemcpyDeviceToDevice, st);
                            if (bc) cudaMemcpyAsync(d.d_kda_conv_work, bc, conv_bytes, cudaMemcpyDeviceToDevice, st);
                        }
                        self(self, child_list[tail][ci], bdepth + 1, d.d_kda_s_work);
                    }
                }
            }
        };

        eval_subtree(eval_subtree, 0, 0, src_s);
        if (dispatch_shard_linear(eng, g, m.o_wid, d.d_act_c, d.d_part, n_nodes) != 0) return -4;
    }

    if (launch_allreduce_and_update(eng, n_nodes, 0, banked ? 0 : 1) != 0) return -4;
    if (is_probe) {
        // 非破壊プローブ: KDA 確定状態・スナップショット・履歴・ctx_len は一切変更しない
        return 0;
    }

    m.cur_ctx_len = m.snap_ctx_len + n_nodes;
    eng->tree_step_pending = true;
    eng->tree_pending_n_nodes = n_nodes;
    eng->tree_pending_base_ctx = m.snap_ctx_len;
    eng->cur_ctx_len = m.cur_ctx_len;
    eng->kv_generation_id += 1ULL;
    return 0;
}

static int32_t dsa_layer_step_impl(
    KimiTp8Engine* eng,
    int32_t layer_idx,
    const KisnTreeVerifyPlan* tree_plan,
    int32_t is_export_layer,
    int32_t anchor_token_id) {
    const int32_t dslot = layer_to_dsa_slot(layer_idx);
    if (dslot < 0) return -2;
    Tp8DsaLayerMeta& m = eng->dsa_layers[dslot];
    if (!m.registered) return -6;

    uint16_t valid_masks[kKimiTreeMaxNodes] = {0};
    const bool is_tree = (tree_plan != nullptr);
    if (is_tree && !validate_tree_verify_plan(tree_plan, valid_masks)) return -1;
    const int32_t n_tok = is_tree ? tree_plan->n_nodes : eng->step_n_tok;
    if (n_tok <= 0 || n_tok > kTp8MaxStepTokens || eng->step_n_tok != n_tok) return -1;
    const bool is_probe = eng->probe_readonly_mode;
    // KTR4 ゼロロールバック上書きツリー再検証時は前回未確定ツリーの開始位置へ書き戻す
    const bool superseding_tree = is_tree && (is_probe || m.tree_active);
    const int32_t prev_ctx = is_tree
        ? (superseding_tree ? m.tree_prev_len : m.cur_ctx_len)
        : (is_probe ? std::max<int32_t>(0, m.cur_ctx_len - n_tok) : m.cur_ctx_len);
    if (prev_ctx + n_tok > eng->max_ctx_len) return -5;
    if (is_probe && n_tok > kKimiTreeMaxNodes) return -1;

    const float* rn[kTp8MaxGpus];
    const float* rp[kTp8MaxGpus];
    const float* inw[kTp8MaxGpus];
    for (int32_t g = 0; g < eng->n_gpus; ++g) {
        rn[g] = m.dev[g].d_res_norm_w;
        rp[g] = m.dev[g].d_res_proj_w;
        inw[g] = m.dev[g].d_input_norm_w;
    }
    bool banked = false;
    if (prepare_attention_layer_inputs(eng, layer_idx, rn, rp, inw, &banked) != 0) return -4;

    Tp8TreeMaskList mask_list{};
    if (is_tree) {
        for (int32_t i = 0; i < n_tok; ++i) mask_list.masks[i] = valid_masks[i];
    }

    const uint16_t* kvb_ptrs[kTp8MaxGpus];
    for (int32_t g = 0; g < eng->n_gpus; ++g) {
        kvb_ptrs[g] = eng->weights[static_cast<size_t>(m.kvb_wid)].shards[g].d_w_bf16;
    }

    const size_t q_nope_elems = static_cast<size_t>(n_tok) * static_cast<size_t>(eng->h_loc) * kTp8MlaQkNopeDim;
    const size_t q_cat_elems  = static_cast<size_t>(n_tok) * static_cast<size_t>(eng->h_loc) * kTp8MlaQCatDim;
    const size_t kv_cmpr_el   = static_cast<size_t>(n_tok) * kTp8MlaKvLoraRank;
    const size_t k_pe_el      = static_cast<size_t>(n_tok) * kTp8MlaKPeDim;
    const size_t inner_el     = static_cast<size_t>(n_tok) * static_cast<size_t>(eng->inner_loc);

    for (int32_t g = 0; g < eng->n_gpus; ++g) {
        if (cudaSetDevice(eng->gpus[g].gpu_idx) != cudaSuccess) return -4;
        Tp8GpuDevice& d = eng->gpus[g];
        cudaStream_t st = d.compute_stream;
        const Tp8DsaLayerDev& dd = m.dev[g];

        // 1) Replicated q_a -> rms_norm -> Row-sharded q_b (12 heads/GPU)
        if (dispatch_shard_linear(eng, g, m.qa_wid,  d.d_cur,    d.d_dsa_qr,   n_tok) != 0) return -4;
        kernel_tp8_rms_norm_rows_strided<<<static_cast<unsigned int>(n_tok), 256, 0, st>>>(
            d.d_dsa_qr, dd.d_qa_norm_w, d.d_dsa_qr, kTp8MlaQLoraRank, kTp8MlaQLoraRank, kTp8MlaQLoraRank, kRmsNormEps);
        // d_act_a = q_full [n_tok, h_loc, 192]
        if (dispatch_shard_linear(eng, g, m.qb_wid,  d.d_dsa_qr, d.d_act_a,    n_tok) != 0) return -4;

        // 2) Replicated kv_a -> rms_norm(kv_cmpr) + k_pe -> append to local FP16 compressed KV
        if (dispatch_shard_linear(eng, g, m.kva_wid, d.d_cur,    d.d_dsa_kv_a, n_tok) != 0) return -4;
        kernel_tp8_rms_norm_rows_strided<<<static_cast<unsigned int>(n_tok), 256, 0, st>>>(
            d.d_dsa_kv_a, dd.d_kva_norm_w, d.d_dsa_kv_cmpr_tmp,
            kTp8MlaKvLoraRank, kTp8MlaQCatDim, kTp8MlaKvLoraRank, kRmsNormEps);
        __half* dst_cmpr = d.d_dsa_kv_cmpr[dslot] + static_cast<size_t>(prev_ctx) * kTp8MlaKvLoraRank;
        __half* dst_kpe  = d.d_dsa_k_pe[dslot]    + static_cast<size_t>(prev_ctx) * kTp8MlaKPeDim;
        // 非破壊プローブ: Pass-1 の投機 KV スライス (最大 18 KiB) を一時退避してからプローブ KV を書く
        if (is_probe) {
            cudaMemcpyAsync(d.d_dsa_compact_cmpr, dst_cmpr, kv_cmpr_el * sizeof(__half), cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(d.d_dsa_compact_kpe,  dst_kpe,  k_pe_el    * sizeof(__half), cudaMemcpyDeviceToDevice, st);
        }
        kernel_tp8_copy_f32_to_fp16<<<static_cast<unsigned int>((kv_cmpr_el + kElementwiseThreads - 1ULL) / kElementwiseThreads),
                                      kElementwiseThreads, 0, st>>>(d.d_dsa_kv_cmpr_tmp, dst_cmpr, kv_cmpr_el);
        kernel_tp8_copy_kpe_from_kva_fp16<<<static_cast<unsigned int>((k_pe_el + kElementwiseThreads - 1ULL) / kElementwiseThreads),
                                            kElementwiseThreads, 0, st>>>(d.d_dsa_kv_a, dst_kpe, n_tok);

        // 3) GPU 0 のみ: Lightning Indexer (L83/L87/L91/L92; 非破壊プローブ時は省略)
        if (!is_probe && g == 0 && m.enable_indexer) {
            if (dispatch_shard_linear(eng, 0, m.wqb_wid, d.d_dsa_qr, eng->d_idx_iq, n_tok) != 0 ||
                dispatch_shard_linear(eng, 0, m.wk_wid,  d.d_cur,    eng->d_idx_ik, n_tok) != 0 ||
                dispatch_shard_linear(eng, 0, m.wp_wid,  d.d_cur,    eng->d_idx_iw, n_tok) != 0) {
                return -4;
            }
            kernel_tp8_layer_norm_rows<<<static_cast<unsigned int>(n_tok), 128, 0, st>>>(
                eng->d_idx_ik, dd.d_ik_norm_w, dd.d_ik_norm_b, eng->d_idx_ik, kTp8IdxHeadDim, kLayerNormEps);
            const size_t iw_elems = static_cast<size_t>(n_tok) * kTp8IdxNumHeads;
            kernel_tp8_scale_inplace<<<static_cast<unsigned int>((iw_elems + kElementwiseThreads - 1ULL) / kElementwiseThreads),
                                       kElementwiseThreads, 0, st>>>(eng->d_idx_iw, kIdxWeightsInvSqrtDim, iw_elems);
        }

        // 4) q_nope 抽出 -> 1/N ヘッド kvb_qabs -> q_cat 結合
        // d_act_b = q_nope [n_tok, h_loc, 128], d_dsa_ctx_lat = q_abs [n_tok, h_loc, 512] (一時共用)
        kernel_tp8_dsa_extract_q_nope<<<static_cast<unsigned int>((q_nope_elems + kElementwiseThreads - 1ULL) / kElementwiseThreads),
                                        kElementwiseThreads, 0, st>>>(d.d_act_a, d.d_act_b, n_tok, eng->h_loc);
        for (int32_t t0 = 0; t0 < n_tok;) {
            const int32_t rem = n_tok - t0;
            if (rem == 1) {
                kernel_tp8_dsa_kvb_qabs<1><<<dim3(kDsaKvbQabsGridX, static_cast<unsigned int>(eng->h_loc)), 128, 0, st>>>(
                    d.d_act_b, kvb_ptrs[g], d.d_dsa_ctx_lat, n_tok, t0, eng->h_loc);
                t0 += 1;
            } else if ((eng->v7_turbo_mask & 1) != 0 && rem > kLinearTileTokens) {
                kernel_tp8_dsa_kvb_qabs<kDsaKvbWideTileTokens><<<dim3(kDsaKvbQabsGridX, static_cast<unsigned int>(eng->h_loc)), 128, 0, st>>>(
                    d.d_act_b, kvb_ptrs[g], d.d_dsa_ctx_lat, n_tok, t0, eng->h_loc);
                t0 += std::min(rem, kDsaKvbWideTileTokens);
            } else {
                kernel_tp8_dsa_kvb_qabs<8><<<dim3(kDsaKvbQabsGridX, static_cast<unsigned int>(eng->h_loc)), 128, 0, st>>>(
                    d.d_act_b, kvb_ptrs[g], d.d_dsa_ctx_lat, n_tok, t0, eng->h_loc);
                t0 += std::min(rem, kLinearTileTokens);
            }
        }
        kernel_tp8_dsa_concat_qcat<<<static_cast<unsigned int>((q_cat_elems + kElementwiseThreads - 1ULL) / kElementwiseThreads),
                                     kElementwiseThreads, 0, st>>>(d.d_dsa_ctx_lat, d.d_act_a, d.d_dsa_q_cat, n_tok, eng->h_loc);

        // 5) 1/N ヘッド Absorbed MLA 注意計算 (通常 or ツリー)
        if ((eng->v7_turbo_mask & 1) != 0) {
            if (is_tree) {
                kernel_tp8_dsa_mla_attn_v7<true><<<dim3(static_cast<unsigned int>(eng->h_loc), static_cast<unsigned int>(n_tok)),
                                                   128, 0, st>>>(
                    d.d_dsa_q_cat, d.d_dsa_kv_cmpr[dslot], d.d_dsa_k_pe[dslot], mask_list,
                    d.d_dsa_ctx_lat, prev_ctx, n_tok, eng->h_loc);
            } else {
                kernel_tp8_dsa_mla_attn_v7<false><<<dim3(static_cast<unsigned int>(eng->h_loc), static_cast<unsigned int>(n_tok)),
                                                    128, 0, st>>>(
                    d.d_dsa_q_cat, d.d_dsa_kv_cmpr[dslot], d.d_dsa_k_pe[dslot], mask_list,
                    d.d_dsa_ctx_lat, prev_ctx, n_tok, eng->h_loc);
            }
        } else if (is_tree) {
            kernel_tp8_dsa_mla_tree_attn<<<dim3(static_cast<unsigned int>(eng->h_loc), static_cast<unsigned int>(n_tok)),
                                           128, 0, st>>>(
                d.d_dsa_q_cat, d.d_dsa_kv_cmpr[dslot], d.d_dsa_k_pe[dslot], mask_list,
                d.d_dsa_ctx_lat, prev_ctx, n_tok, eng->h_loc);
        } else {
            kernel_tp8_dsa_mla_attn<<<dim3(static_cast<unsigned int>(eng->h_loc), static_cast<unsigned int>(n_tok)),
                                      128, 0, st>>>(
                d.d_dsa_q_cat, d.d_dsa_kv_cmpr[dslot], d.d_dsa_k_pe[dslot],
                d.d_dsa_ctx_lat, prev_ctx, eng->h_loc);
        }

        // 非破壊プローブ: 注意計算完了直後に Pass-1 の投機 KV スライスを同一ストリーム上で完全復元する
        if (is_probe) {
            cudaMemcpyAsync(dst_cmpr, d.d_dsa_compact_cmpr, kv_cmpr_el * sizeof(__half), cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(dst_kpe,  d.d_dsa_compact_kpe,  k_pe_el    * sizeof(__half), cudaMemcpyDeviceToDevice, st);
        }

        // 6) 1/N ヘッド kvb_vout -> * sigmoid(g_proj(x)) -> 1/N 列分割 o_proj -> d_part[g]
        for (int32_t t0 = 0; t0 < n_tok;) {
            const int32_t rem = n_tok - t0;
            if (rem == 1) {
                kernel_tp8_dsa_kvb_vout<1><<<dim3(kDsaKvbVoutGridX, static_cast<unsigned int>(eng->h_loc)), 256, 0, st>>>(
                    d.d_dsa_ctx_lat, kvb_ptrs[g], d.d_act_c, n_tok, t0, eng->h_loc);
                t0 += 1;
            } else if ((eng->v7_turbo_mask & 1) != 0 && rem > kLinearTileTokens) {
                kernel_tp8_dsa_kvb_vout<kDsaKvbWideTileTokens><<<dim3(kDsaKvbVoutGridX, static_cast<unsigned int>(eng->h_loc)), 256, 0, st>>>(
                    d.d_dsa_ctx_lat, kvb_ptrs[g], d.d_act_c, n_tok, t0, eng->h_loc);
                t0 += std::min(rem, kDsaKvbWideTileTokens);
            } else {
                kernel_tp8_dsa_kvb_vout<8><<<dim3(kDsaKvbVoutGridX, static_cast<unsigned int>(eng->h_loc)), 256, 0, st>>>(
                    d.d_dsa_ctx_lat, kvb_ptrs[g], d.d_act_c, n_tok, t0, eng->h_loc);
                t0 += std::min(rem, kLinearTileTokens);
            }
        }
        if (dispatch_shard_linear(eng, g, m.g_wid, d.d_cur, d.d_dsa_g_sig, n_tok) != 0) return -4;
        kernel_tp8_sigmoid_mul_inplace<<<static_cast<unsigned int>((inner_el + kElementwiseThreads - 1ULL) / kElementwiseThreads),
                                         kElementwiseThreads, 0, st>>>(d.d_act_c, d.d_dsa_g_sig, inner_el);
        if (dispatch_shard_linear(eng, g, m.o_wid, d.d_act_c, d.d_part, n_tok) != 0) return -4;
    }

    // 7) 1 回だけ FP16 Posted Push AllReduce -> 全 GPU の d_prefix_sum ビット一致更新
    if (launch_allreduce_and_update(eng, n_tok, 0, banked ? 0 : 1) != 0) return -4;
    if (is_probe) {
        // 非破壊プローブ: DSA KV / Indexer / ctx_len / kv_generation_id を一切変更しない
        return 0;
    }

    m.cur_ctx_len = prev_ctx + n_tok;
    m.tree_active = is_tree;
    m.tree_prev_len = prev_ctx;
    m.tree_n_nodes  = is_tree ? n_tok : 0;

    // GPU 0 Indexer スナップショット回収 (対象 4 層のみ)
    if (m.enable_indexer) {
        if (cudaSetDevice(eng->gpus[0].gpu_idx) != cudaSuccess) return -4;
        m.snap_prev_len = prev_ctx;
        m.snap_n_tok = n_tok;
        m.snap_iq.resize(static_cast<size_t>(n_tok) * kTp8IdxNumHeads * kTp8IdxHeadDim);
        m.snap_iw.resize(static_cast<size_t>(n_tok) * kTp8IdxNumHeads);
        cudaMemcpyAsync(m.snap_iq.data(), eng->d_idx_iq, m.snap_iq.size() * sizeof(float),
                        cudaMemcpyDeviceToHost, eng->gpus[0].compute_stream);
        cudaMemcpyAsync(m.h_ik.data() + static_cast<size_t>(prev_ctx) * kTp8IdxHeadDim, eng->d_idx_ik,
                        static_cast<size_t>(n_tok) * kTp8IdxHeadDim * sizeof(float),
                        cudaMemcpyDeviceToHost, eng->gpus[0].compute_stream);
        cudaMemcpyAsync(m.snap_iw.data(), eng->d_idx_iw, m.snap_iw.size() * sizeof(float),
                        cudaMemcpyDeviceToHost, eng->gpus[0].compute_stream);
        if (is_export_layer != 0) {
            cudaStreamSynchronize(eng->gpus[0].compute_stream);
            eng->export_dsa_slot = dslot;
            if (!is_tree && anchor_token_id >= 0) eng->last_anchor_token_id = anchor_token_id;
            refresh_dspark_top_pages_gpu0(eng, m.cur_ctx_len);
        }
    } else if (is_export_layer != 0) {
        eng->export_dsa_slot = dslot;
        if (!is_tree && anchor_token_id >= 0) eng->last_anchor_token_id = anchor_token_id;
    }

    if (is_tree) {
        eng->tree_step_pending = true;
        eng->tree_pending_n_nodes = n_tok;
        eng->tree_pending_base_ctx = prev_ctx;
    }
    if (m.cur_ctx_len > eng->cur_ctx_len) eng->cur_ctx_len = m.cur_ctx_len;
    eng->kv_generation_id += 1ULL;
    return 0;
}

int32_t kimi_tp8_dsa_layer_step(void* handle, int32_t layer_idx, int32_t is_export_layer, int32_t anchor_token_id) {
    if (!handle) return -1;
    return dsa_layer_step_impl(static_cast<KimiTp8Engine*>(handle), layer_idx, nullptr, is_export_layer, anchor_token_id);
}

int32_t kimi_tp8_dsa_layer_tree_step(
    void* handle,
    int32_t layer_idx,
    const KisnTreeVerifyPlan* plan,
    int32_t is_export_layer) {
    if (!handle || !plan) return -1;
    return dsa_layer_step_impl(static_cast<KimiTp8Engine*>(handle), layer_idx, plan, is_export_layer, -1);
}

int32_t kimi_tp8_dense_mlp_step(void* handle, int32_t layer_idx) {
    if (!handle || layer_idx < 0 || layer_idx >= kTp8NumLayersTotal) return -1;
    auto* eng = static_cast<KimiTp8Engine*>(handle);
    const Tp8DenseMlpMeta& m = eng->dense_mlp[layer_idx];
    if (!m.registered) return -6;
    const int32_t n_tok = eng->step_n_tok;
    if (n_tok <= 0 || n_tok > kTp8MaxStepTokens) return -1;

    const size_t inter_elems = static_cast<size_t>(n_tok) * static_cast<size_t>(m.inter_loc);
    const unsigned int glu_blocks = static_cast<unsigned int>((inter_elems + kElementwiseThreads - 1ULL) / kElementwiseThreads);

    for (int32_t g = 0; g < eng->n_gpus; ++g) {
        if (cudaSetDevice(eng->gpus[g].gpu_idx) != cudaSuccess) return -4;
        Tp8GpuDevice& d = eng->gpus[g];
        cudaStream_t st = d.compute_stream;
        const Tp8DenseMlpDev& md = m.dev[g];

        kernel_tp8_attn_res_mix_rms<<<static_cast<unsigned int>(n_tok), kResMixThreads, 0, st>>>(
            d.d_prefix_sum, d.d_resi_stack, eng->resi_stack_len,
            md.d_res_norm_w, md.d_res_proj_w, md.d_post_norm_w, d.d_cur, n_tok);
        if ((eng->v7_turbo_mask & kTp8V7TurboOooStreamsBit) != 0) {
            if (cudaEventRecord(d.ev_ooo_fork, st) != cudaSuccess ||
                cudaStreamWaitEvent(d.ooo_stream_b, d.ev_ooo_fork, 0) != cudaSuccess ||
                dispatch_shard_linear(eng, g, m.gate_wid, d.d_cur, d.d_act_a, n_tok, 0) != 0 ||
                dispatch_shard_linear(eng, g, m.up_wid,   d.d_cur, d.d_act_b, n_tok, 1) != 0 ||
                cudaEventRecord(d.ev_ooo_b_done, d.ooo_stream_b) != cudaSuccess ||
                cudaStreamWaitEvent(st, d.ev_ooo_b_done, 0) != cudaSuccess) {
                return -4;
            }
        } else {
            if (dispatch_shard_linear(eng, g, m.gate_wid, d.d_cur,   d.d_act_a, n_tok) != 0 ||
                dispatch_shard_linear(eng, g, m.up_wid,   d.d_cur,   d.d_act_b, n_tok) != 0) {
                return -4;
            }
        }
        kernel_tp8_situ_glu_inplace<<<glu_blocks, kElementwiseThreads, 0, st>>>(d.d_act_a, d.d_act_b, inter_elems);
        if (dispatch_shard_linear(eng, g, m.down_wid, d.d_act_a, d.d_part,  n_tok) != 0) return -4;
    }
    return launch_allreduce_and_update(eng, n_tok, 1, 1);
}

int32_t kimi_tp8_moe_pre_step(
    void* handle,
    int32_t layer_idx,
    float* out_r_logits_host,
    float* out_x_lat_host,
    int32_t launch_shared_async) {
    if (!handle || layer_idx < 0 || layer_idx >= kTp8NumLayersTotal || !out_r_logits_host || !out_x_lat_host) return -1;
    auto* eng = static_cast<KimiTp8Engine*>(handle);
    const Tp8MoeSpineMeta& m = eng->moe_layers[layer_idx];
    if (!m.registered) return -6;
    const int32_t n_tok = eng->step_n_tok;
    if (n_tok <= 0 || n_tok > kTp8MaxStepTokens) return -1;

    const size_t logits_shard_bytes = static_cast<size_t>(n_tok) * static_cast<size_t>(m.experts_loc) * sizeof(float);
    const size_t xlat_shard_bytes   = static_cast<size_t>(n_tok) * static_cast<size_t>(m.latent_loc) * sizeof(float);
    const size_t shared_elems       = static_cast<size_t>(n_tok) * static_cast<size_t>(m.shared_loc);
    const unsigned int glu_blocks   = static_cast<unsigned int>((shared_elems + kElementwiseThreads - 1ULL) / kElementwiseThreads);

    // 1) 全 N GPU 同時: attn_res_mix+norm -> 1/N gate + 1/N routed_down -> copy_stream で超軽量 D2H 起動
    //    同時に compute_stream 上へ 1/N shared_experts を即投入 (10-GPU MoE の裏でハードウェア完全重複!)
    for (int32_t g = 0; g < eng->n_gpus; ++g) {
        if (cudaSetDevice(eng->gpus[g].gpu_idx) != cudaSuccess) return -4;
        Tp8GpuDevice& d = eng->gpus[g];
        cudaStream_t st = d.compute_stream;
        const Tp8MoeSpineDev& md = m.dev[g];

        kernel_tp8_attn_res_mix_rms<<<static_cast<unsigned int>(n_tok), kResMixThreads, 0, st>>>(
            d.d_prefix_sum, d.d_resi_stack, eng->resi_stack_len,
            md.d_res_norm_w, md.d_res_proj_w, md.d_post_norm_w, d.d_cur, n_tok);
        if ((eng->v7_turbo_mask & kTp8V7TurboOooStreamsBit) != 0) {
            // 92 層の軽量 gate (448 行) と routed_down (1792 行) を 2 ストリーム並列実行
            if (cudaEventRecord(d.ev_ooo_fork, st) != cudaSuccess ||
                cudaStreamWaitEvent(d.ooo_stream_b, d.ev_ooo_fork, 0) != cudaSuccess ||
                dispatch_shard_linear(eng, g, m.gate_wid,        d.d_cur, d.d_pre_logits, n_tok, 1) != 0 ||
                dispatch_shard_linear(eng, g, m.routed_down_wid, d.d_cur, d.d_pre_xlat,   n_tok, 0) != 0 ||
                cudaEventRecord(d.ev_ooo_b_done, d.ooo_stream_b) != cudaSuccess ||
                cudaStreamWaitEvent(st, d.ev_ooo_b_done, 0) != cudaSuccess) {
                return -4;
            }
        } else {
            if (dispatch_shard_linear(eng, g, m.gate_wid,        d.d_cur, d.d_pre_logits, n_tok) != 0 ||
                dispatch_shard_linear(eng, g, m.routed_down_wid, d.d_cur, d.d_pre_xlat,   n_tok) != 0) {
                return -4;
            }
        }
        if (cudaEventRecord(d.ev_pre_proj_done, st) != cudaSuccess) return -4;

        // 専用 copy_stream が gate/down 完了を待って ~35 KB だけ非同期 D2H (shared_experts を待たない!)
        if (cudaStreamWaitEvent(d.copy_stream, d.ev_pre_proj_done, 0) != cudaSuccess ||
            cudaMemcpyAsync(d.h_pin_pre_logits, d.d_pre_logits, logits_shard_bytes, cudaMemcpyDeviceToHost, d.copy_stream) != cudaSuccess ||
            cudaMemcpyAsync(d.h_pin_pre_xlat,   d.d_pre_xlat,   xlat_shard_bytes,   cudaMemcpyDeviceToHost, d.copy_stream) != cudaSuccess) {
            return -4;
        }

        if (launch_shared_async != 0) {
            if ((eng->v7_turbo_mask & kTp8V7TurboOooStreamsBit) != 0) {
                if (cudaStreamWaitEvent(d.ooo_stream_b, d.ev_pre_proj_done, 0) != cudaSuccess ||
                    dispatch_shard_linear(eng, g, m.shared_gate_wid, d.d_cur, d.d_act_a, n_tok, 0) != 0 ||
                    dispatch_shard_linear(eng, g, m.shared_up_wid,   d.d_cur, d.d_act_b, n_tok, 1) != 0 ||
                    cudaEventRecord(d.ev_ooo_b_done, d.ooo_stream_b) != cudaSuccess ||
                    cudaStreamWaitEvent(st, d.ev_ooo_b_done, 0) != cudaSuccess) {
                    return -4;
                }
            } else {
                if (dispatch_shard_linear(eng, g, m.shared_gate_wid, d.d_cur,   d.d_act_a,       n_tok) != 0 ||
                    dispatch_shard_linear(eng, g, m.shared_up_wid,   d.d_cur,   d.d_act_b,       n_tok) != 0) {
                    return -4;
                }
            }
            kernel_tp8_situ_glu_inplace<<<glu_blocks, kElementwiseThreads, 0, st>>>(d.d_act_a, d.d_act_b, shared_elems);
            if (dispatch_shard_linear(eng, g, m.shared_down_wid, d.d_act_a, d.d_shared_part, n_tok) != 0) return -4;
        }
    }

    // 2) copy_stream のみ同期し、各トークン行へ 1/N 列シャードを結合
    for (int32_t g = 0; g < eng->n_gpus; ++g) {
        if (cudaSetDevice(eng->gpus[g].gpu_idx) != cudaSuccess) return -4;
        if (cudaStreamSynchronize(eng->gpus[g].copy_stream) != cudaSuccess) return -4;
        const float* src_l = eng->gpus[g].h_pin_pre_logits;
        const float* src_x = eng->gpus[g].h_pin_pre_xlat;
        const size_t col_l = static_cast<size_t>(g) * static_cast<size_t>(m.experts_loc);
        const size_t col_x = static_cast<size_t>(g) * static_cast<size_t>(m.latent_loc);
        for (int32_t t = 0; t < n_tok; ++t) {
            std::memcpy(out_r_logits_host + static_cast<size_t>(t) * static_cast<size_t>(m.full_experts) + col_l,
                        src_l + static_cast<size_t>(t) * static_cast<size_t>(m.experts_loc),
                        static_cast<size_t>(m.experts_loc) * sizeof(float));
            std::memcpy(out_x_lat_host + static_cast<size_t>(t) * static_cast<size_t>(m.full_latent) + col_x,
                        src_x + static_cast<size_t>(t) * static_cast<size_t>(m.latent_loc),
                        static_cast<size_t>(m.latent_loc) * sizeof(float));
        }
    }
    return 0;
}

int32_t kimi_tp8_moe_post_step(
    void* handle,
    int32_t layer_idx,
    const float* y_lat_host,
    int32_t add_cached_shared) {
    if (!handle || layer_idx < 0 || layer_idx >= kTp8NumLayersTotal || !y_lat_host) return -1;
    auto* eng = static_cast<KimiTp8Engine*>(handle);
    const Tp8MoeSpineMeta& m = eng->moe_layers[layer_idx];
    if (!m.registered) return -6;
    const int32_t n_tok = eng->step_n_tok;
    if (n_tok <= 0 || n_tok > kTp8MaxStepTokens) return -1;

    // 1) ホスト上で 1 回だけ超軽量 RMSNorm(y_lat, routed_norm_w) (< 8 us) を実行し、
    //    各 GPU へ自分の 1/8 列スライス (T=16 でたった 28 KB!) のみ非同期 H2D
    const int32_t D = m.full_latent;
    if (eng->h_ynorm_work.size() < static_cast<size_t>(n_tok) * static_cast<size_t>(D)) {
        eng->h_ynorm_work.resize(static_cast<size_t>(n_tok) * static_cast<size_t>(D));
    }
    const float inv_d = 1.0f / static_cast<float>(D);
    const float* nw = m.h_routed_norm_w.data();
    for (int32_t t = 0; t < n_tok; ++t) {
        const float* src = y_lat_host + static_cast<size_t>(t) * static_cast<size_t>(D);
        float* dst = eng->h_ynorm_work.data() + static_cast<size_t>(t) * static_cast<size_t>(D);
        float sq = 0.0f;
        for (int32_t i = 0; i < D; ++i) sq += src[i] * src[i];
        const float inv_rms = 1.0f / std::sqrt(sq * inv_d + kRmsNormEps);
        for (int32_t i = 0; i < D; ++i) dst[i] = src[i] * inv_rms * nw[i];
    }

    const size_t y_slice_bytes = static_cast<size_t>(n_tok) * static_cast<size_t>(m.latent_loc) * sizeof(float);
    const size_t h_elems = static_cast<size_t>(n_tok) * kTp8HiddenDim;
    const unsigned int add_blocks = static_cast<unsigned int>((h_elems + kElementwiseThreads - 1ULL) / kElementwiseThreads);

    // 2) 各 GPU 同時: 1/8 y_norm H2D -> routed_up (TileK64 WMMA) -> + d_shared_part -> 1x FP16 Push AllReduce
    for (int32_t g = 0; g < eng->n_gpus; ++g) {
        if (cudaSetDevice(eng->gpus[g].gpu_idx) != cudaSuccess) return -4;
        Tp8GpuDevice& d = eng->gpus[g];
        cudaStream_t st = d.compute_stream;
        const size_t col_off = static_cast<size_t>(g) * static_cast<size_t>(m.latent_loc);
        for (int32_t t = 0; t < n_tok; ++t) {
            std::memcpy(d.h_pin_post_ynorm + static_cast<size_t>(t) * static_cast<size_t>(m.latent_loc),
                        eng->h_ynorm_work.data() + static_cast<size_t>(t) * static_cast<size_t>(D) + col_off,
                        static_cast<size_t>(m.latent_loc) * sizeof(float));
        }
        if (cudaMemcpyAsync(d.d_post_ynorm, d.h_pin_post_ynorm, y_slice_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess) {
            return -4;
        }
        if (dispatch_shard_linear(eng, g, m.routed_up_wid, d.d_post_ynorm, d.d_part, n_tok) != 0) return -4;
        if (add_cached_shared != 0) {
            kernel_tp8_add_inplace<<<add_blocks, kElementwiseThreads, 0, st>>>(d.d_part, d.d_shared_part, h_elems);
        }
    }

    // 1 回だけ FP16 Posted Push AllReduce -> 全 GPU の d_h = d_prefix_sum + ffn_out をビット一致更新!
    return launch_allreduce_and_update(eng, n_tok, 1, 1);
}

int32_t kimi_tp8_finalize_hidden(void* handle, float* out_h_normed_host, int32_t last_token_only) {
    if (!handle || !out_h_normed_host) return -1;
    auto* eng = static_cast<KimiTp8Engine*>(handle);
    if (!eng->output_norms_registered) return -6;
    const int32_t n_tok = eng->step_n_tok;
    if (n_tok <= 0 || n_tok > kTp8MaxStepTokens) return -1;

    if (cudaSetDevice(eng->gpus[0].gpu_idx) != cudaSuccess) return -4;
    Tp8GpuDevice& d0 = eng->gpus[0];
    cudaStream_t st = d0.compute_stream;
    kernel_tp8_attn_res_mix_rms<<<static_cast<unsigned int>(n_tok), kResMixThreads, 0, st>>>(
        d0.d_h, d0.d_resi_stack, eng->resi_stack_len,
        d0.d_out_res_norm_w, d0.d_out_res_proj_w, d0.d_final_norm_w, d0.d_cur, n_tok);

    const float* src = (last_token_only != 0)
        ? (d0.d_cur + static_cast<size_t>(n_tok - 1) * kTp8HiddenDim)
        : d0.d_cur;
    const size_t copy_bytes = static_cast<size_t>(last_token_only != 0 ? 1 : n_tok) * kTp8HiddenDim * sizeof(float);
    if (cudaMemcpyAsync(out_h_normed_host, src, copy_bytes, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        return -4;
    }
    return 0;
}


// ============================================================================
// 非破壊末尾プローブ状態退避・復元・読取専用モード切替 C ABI (オプトイン)
//   - 所有権: `d_probe_*` は `KimiTp8Engine` が所有し、`kimi_tp8_destroy()` で解放する。
//   - 同期: 全コピーは各 GPU の `compute_stream` 上で直列化され、層実行と完全に順序保証される。
//   - 失敗条件: 遅延確保 OOM 時は `-4` を返し、既存 Pass-1 状態を一切破壊しない。
// ============================================================================
static int32_t ensure_tail_probe_buffers(KimiTp8Engine* eng) {
    const size_t h_bytes = static_cast<size_t>(kTp8MaxStepTokens) * kTp8HiddenDim * sizeof(float);
    const size_t stack_bytes =
        static_cast<size_t>(kTp8MaxResiStackSlots) * static_cast<size_t>(kTp8MaxStepTokens) * kTp8HiddenDim * sizeof(float);
    const size_t kda_hist_bytes = eng->kda_hist_floats_per_layer * sizeof(float);
    for (int32_t g = 0; g < eng->n_gpus; ++g) {
        if (cudaSetDevice(eng->gpus[g].gpu_idx) != cudaSuccess) return -4;
        Tp8GpuDevice& d = eng->gpus[g];
        if (d.d_probe_h == nullptr && cudaMalloc(&d.d_probe_h, h_bytes) != cudaSuccess) return -4;
        if (d.d_probe_prefix_sum == nullptr && cudaMalloc(&d.d_probe_prefix_sum, h_bytes) != cudaSuccess) return -4;
        if (d.d_probe_resi_stack == nullptr && cudaMalloc(&d.d_probe_resi_stack, stack_bytes) != cudaSuccess) return -4;
        if (d.d_probe_kda_hist == nullptr && cudaMalloc(&d.d_probe_kda_hist, kda_hist_bytes) != cudaSuccess) return -4;
    }
    return 0;
}

int32_t kimi_tp8_save_tail_probe_state(void* handle) {
    if (!handle) return -1;
    auto* eng = static_cast<KimiTp8Engine*>(handle);
    const int32_t n_tok = eng->step_n_tok;
    if (n_tok <= 0 || n_tok > kTp8MaxStepTokens) return -1;
    if (ensure_tail_probe_buffers(eng) != 0) return -4;

    const size_t row_bytes = static_cast<size_t>(n_tok) * kTp8HiddenDim * sizeof(float);
    const size_t slot_stride = static_cast<size_t>(kTp8MaxStepTokens) * kTp8HiddenDim;
    const int32_t n_resi = eng->resi_stack_len;
    for (int32_t g = 0; g < eng->n_gpus; ++g) {
        if (cudaSetDevice(eng->gpus[g].gpu_idx) != cudaSuccess) return -4;
        Tp8GpuDevice& d = eng->gpus[g];
        cudaStream_t st = d.compute_stream;
        if (cudaMemcpyAsync(d.d_probe_h, d.d_h, row_bytes, cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(d.d_probe_prefix_sum, d.d_prefix_sum, row_bytes, cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
            return -4;
        }
        for (int32_t s = 0; s < n_resi; ++s) {
            const size_t off = static_cast<size_t>(s) * slot_stride;
            if (cudaMemcpyAsync(d.d_probe_resi_stack + off, d.d_resi_stack + off, row_bytes, cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                return -4;
            }
        }
    }
    eng->probe_saved_resi_stack_len = n_resi;
    eng->probe_saved_step_n_tok = n_tok;
    eng->probe_state_valid = true;
    return 0;
}

int32_t kimi_tp8_restore_tail_probe_state(void* handle) {
    if (!handle) return -1;
    auto* eng = static_cast<KimiTp8Engine*>(handle);
    if (!eng->probe_state_valid) return -6;
    const int32_t n_tok = eng->probe_saved_step_n_tok;
    const int32_t n_resi = eng->probe_saved_resi_stack_len;
    if (n_tok <= 0 || n_tok > kTp8MaxStepTokens) return -1;

    const size_t row_bytes = static_cast<size_t>(n_tok) * kTp8HiddenDim * sizeof(float);
    const size_t slot_stride = static_cast<size_t>(kTp8MaxStepTokens) * kTp8HiddenDim;
    for (int32_t g = 0; g < eng->n_gpus; ++g) {
        if (cudaSetDevice(eng->gpus[g].gpu_idx) != cudaSuccess) return -4;
        Tp8GpuDevice& d = eng->gpus[g];
        cudaStream_t st = d.compute_stream;
        if (cudaMemcpyAsync(d.d_h, d.d_probe_h, row_bytes, cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(d.d_prefix_sum, d.d_probe_prefix_sum, row_bytes, cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
            return -4;
        }
        for (int32_t s = 0; s < n_resi; ++s) {
            const size_t off = static_cast<size_t>(s) * slot_stride;
            if (cudaMemcpyAsync(d.d_resi_stack + off, d.d_probe_resi_stack + off, row_bytes, cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                return -4;
            }
        }
    }
    eng->resi_stack_len = n_resi;
    eng->step_n_tok = n_tok;
    return 0;
}

int32_t kimi_tp8_set_probe_readonly(void* handle, int32_t enable) {
    if (!handle) return -1;
    auto* eng = static_cast<KimiTp8Engine*>(handle);
    if (enable != 0 && ensure_tail_probe_buffers(eng) != 0) {
        return -4;
    }
    eng->probe_readonly_mode = (enable != 0);
    return 0;
}

int32_t kimi_tp8_reset_cache(void* handle) {
    if (!handle) return -1;
    auto* eng = static_cast<KimiTp8Engine*>(handle);
    const size_t s_pool_bytes = static_cast<size_t>(kTp8NumKdaLayers) * eng->kda_state_elems_per_layer * sizeof(float);
    const size_t c_pool_bytes = static_cast<size_t>(kTp8NumKdaLayers) * eng->kda_conv_elems_per_layer * sizeof(float);

    for (int32_t g = 0; g < eng->n_gpus; ++g) {
        if (cudaSetDevice(eng->gpus[g].gpu_idx) != cudaSuccess) return -4;
        Tp8GpuDevice& d = eng->gpus[g];
        cudaMemsetAsync(d.d_kda_s_pool,         0, s_pool_bytes, d.compute_stream);
        cudaMemsetAsync(d.d_kda_s_snap_pool,    0, s_pool_bytes, d.compute_stream);
        cudaMemsetAsync(d.d_kda_conv_pool,      0, c_pool_bytes, d.compute_stream);
        cudaMemsetAsync(d.d_kda_conv_snap_pool, 0, c_pool_bytes, d.compute_stream);
    }
    for (int32_t i = 0; i < kTp8NumKdaLayers; ++i) {
        eng->kda_layers[i].cur_ctx_len = 0;
        eng->kda_layers[i].has_snapshot = false;
        eng->kda_layers[i].tree_active = false;
        eng->kda_layers[i].snap_ctx_len = 0;
        eng->kda_layers[i].snap_n_tok = 0;
    }
    for (int32_t i = 0; i < kTp8NumDsaLayers; ++i) {
        eng->dsa_layers[i].cur_ctx_len = 0;
        eng->dsa_layers[i].tree_active = false;
        eng->dsa_layers[i].tree_prev_len = 0;
        eng->dsa_layers[i].tree_n_nodes = 0;
        eng->dsa_layers[i].snap_prev_len = 0;
        eng->dsa_layers[i].snap_n_tok = 0;
    }
    eng->cur_ctx_len = 0;
    eng->resi_stack_len = 0;
    eng->step_n_tok = 0;
    eng->n_selected_pages = 0;
    eng->tree_step_pending = false;
    eng->kv_generation_id += 1ULL;
    return kimi_tp8_sync_all(handle);
}

int32_t kimi_tp8_rollback(void* handle, int32_t target_ctx_len, int32_t new_anchor_token_id) {
    if (!handle || target_ctx_len < 0 || target_ctx_len > static_cast<KimiTp8Engine*>(handle)->max_ctx_len) return -1;
    auto* eng = static_cast<KimiTp8Engine*>(handle);

    const size_t s_bytes    = eng->kda_state_elems_per_layer * sizeof(float);
    const size_t conv_bytes = eng->kda_conv_elems_per_layer * sizeof(float);

    // 1) 全 KDA 層: 全 GPU 同時並列にスナップショット復元 + 採択プレフィックス厳密リプレイ
    for (int32_t kslot = 0; kslot < kTp8NumKdaLayers; ++kslot) {
        Tp8KdaLayerMeta& m = eng->kda_layers[kslot];
        if (!m.registered || m.cur_ctx_len <= target_ctx_len) continue;
        if (!m.has_snapshot || target_ctx_len < m.snap_ctx_len) return -3;
        const int32_t keep = target_ctx_len - m.snap_ctx_len;
        if (keep > m.snap_n_tok) return -3;

        for (int32_t g = 0; g < eng->n_gpus; ++g) {
            if (cudaSetDevice(eng->gpus[g].gpu_idx) != cudaSuccess) return -4;
            Tp8GpuDevice& d = eng->gpus[g];
            cudaStream_t st = d.compute_stream;
            cudaMemcpyAsync(kda_s_ptr(eng, g, kslot),    kda_s_snap_ptr(eng, g, kslot),    s_bytes,    cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(kda_conv_ptr(eng, g, kslot), kda_conv_snap_ptr(eng, g, kslot), conv_bytes, cudaMemcpyDeviceToDevice, st);
            if (keep > 0) {
                const size_t ke = static_cast<size_t>(keep) * static_cast<size_t>(eng->inner_loc);
                const size_t kb = static_cast<size_t>(keep) * static_cast<size_t>(eng->h_loc);
                cudaMemcpyAsync(d.d_kda_q,    kda_hist_q(eng, g, kslot),    ke * sizeof(float), cudaMemcpyDeviceToDevice, st);
                cudaMemcpyAsync(d.d_kda_k,    kda_hist_k(eng, g, kslot),    ke * sizeof(float), cudaMemcpyDeviceToDevice, st);
                cudaMemcpyAsync(d.d_kda_v,    kda_hist_v(eng, g, kslot),    ke * sizeof(float), cudaMemcpyDeviceToDevice, st);
                cudaMemcpyAsync(d.d_kda_g1,   kda_hist_g1(eng, g, kslot),   ke * sizeof(float), cudaMemcpyDeviceToDevice, st);
                cudaMemcpyAsync(d.d_kda_g2,   kda_hist_g2(eng, g, kslot),   ke * sizeof(float), cudaMemcpyDeviceToDevice, st);
                cudaMemcpyAsync(d.d_kda_beta, kda_hist_beta(eng, g, kslot), kb * sizeof(float), cudaMemcpyDeviceToDevice, st);
                kernel_tp8_kda_conv1d_silu_l2<<<dim3(static_cast<unsigned int>(eng->h_loc), kKdaConvNumStreams),
                                                kTp8KdaHeadDim, 0, st>>>(
                    d.d_kda_q, d.d_kda_k, d.d_kda_v, m.dev[g].d_conv_w, kda_conv_ptr(eng, g, kslot), keep, eng->h_loc);
                kernel_tp8_kda_delta_recurrence<<<static_cast<unsigned int>(eng->h_loc), kTp8KdaHeadDim, 0, st>>>(
                    d.d_kda_q, d.d_kda_k, d.d_kda_v, d.d_kda_g1, d.d_kda_beta,
                    m.dev[g].d_o_norm_w, d.d_kda_g2, kda_s_ptr(eng, g, kslot), d.d_kda_out, keep, eng->h_loc);
            }
        }
        m.cur_ctx_len = target_ctx_len;
        m.has_snapshot = false;
        m.tree_active = false;
    }

    // 2) 全 DSA 層: O(1) コンテキスト長巻戻し
    for (int32_t dslot = 0; dslot < kTp8NumDsaLayers; ++dslot) {
        if (eng->dsa_layers[dslot].cur_ctx_len > target_ctx_len) {
            eng->dsa_layers[dslot].cur_ctx_len = target_ctx_len;
        }
        eng->dsa_layers[dslot].tree_active = false;
    }

    eng->cur_ctx_len = target_ctx_len;
    eng->tree_step_pending = false;
    if (new_anchor_token_id >= 0) eng->last_anchor_token_id = new_anchor_token_id;
    refresh_dspark_top_pages_gpu0(eng, target_ctx_len);
    eng->kv_generation_id += 1ULL;
    return kimi_tp8_sync_all(handle);
}

int32_t kimi_tp8_commit_tree_path(
    void* handle,
    const KisnTreeCommitPlan* commit_plan,
    int32_t new_anchor_token_id) {
    if (!handle || !commit_plan || commit_plan->n_winner_nodes <= 0 ||
        commit_plan->n_winner_nodes > kKimiTreeMaxNodes || commit_plan->winner_nodes[0] != 0) {
        return -1;
    }
    auto* eng = static_cast<KimiTp8Engine*>(handle);
    const int32_t n_win = commit_plan->n_winner_nodes;
    Tp8NodeIdList win_ids{};
    for (int32_t i = 0; i < n_win; ++i) {
        const int32_t w = commit_plan->winner_nodes[i];
        if (w < 0 || w >= kKimiTreeMaxNodes) return -1;
        if (i > 0 && w <= commit_plan->winner_nodes[i - 1]) return -1;
        win_ids.ids[i] = w;
    }

    const size_t s_bytes    = eng->kda_state_elems_per_layer * sizeof(float);
    const size_t conv_bytes = eng->kda_conv_elems_per_layer * sizeof(float);
    const size_t win_inner  = static_cast<size_t>(n_win) * static_cast<size_t>(eng->inner_loc);
    const unsigned int gb   = static_cast<unsigned int>((win_inner + kElementwiseThreads - 1ULL) / kElementwiseThreads);

    // 1) 全 KDA 層: スナップショット復元 -> 勝者経路 L トークンだけ GPU リプレイ (GPU 外側ループで cudaSetDevice 激減)
    for (int32_t g = 0; g < eng->n_gpus; ++g) {
        if (cudaSetDevice(eng->gpus[g].gpu_idx) != cudaSuccess) return -4;
        Tp8GpuDevice& d = eng->gpus[g];
        cudaStream_t st = d.compute_stream;
        for (int32_t kslot = 0; kslot < kTp8NumKdaLayers; ++kslot) {
            Tp8KdaLayerMeta& m = eng->kda_layers[kslot];
            if (!m.registered || !m.tree_active) continue;
            cudaMemcpyAsync(kda_conv_ptr(eng, g, kslot), kda_conv_snap_ptr(eng, g, kslot), conv_bytes, cudaMemcpyDeviceToDevice, st);
            kernel_tp8_kda_gather_nodes<<<gb, kElementwiseThreads, 0, st>>>(
                kda_hist_q(eng, g, kslot), kda_hist_k(eng, g, kslot), kda_hist_v(eng, g, kslot),
                kda_hist_g1(eng, g, kslot), kda_hist_g2(eng, g, kslot), kda_hist_beta(eng, g, kslot),
                d.d_kda_q, d.d_kda_k, d.d_kda_v, d.d_kda_g1, d.d_kda_g2, d.d_kda_beta,
                win_ids, n_win, eng->h_loc);
            kernel_tp8_kda_conv1d_silu_l2<<<dim3(static_cast<unsigned int>(eng->h_loc), kKdaConvNumStreams),
                                            kTp8KdaHeadDim, 0, st>>>(
                d.d_kda_q, d.d_kda_k, d.d_kda_v, m.dev[g].d_conv_w, kda_conv_ptr(eng, g, kslot), n_win, eng->h_loc);
            if (eng->use_kda_reg_state) {
                // Direct snap -> s replay in registers with kWriteOut=false (ZERO state_s cudaMemcpyAsync!)
                kernel_tp8_kda_delta_recurrence_reg256<false, true><<<static_cast<unsigned int>(eng->h_loc), kKdaReg256Threads, 0, st>>>(
                    d.d_kda_q, d.d_kda_k, d.d_kda_v, d.d_kda_g1, d.d_kda_beta,
                    m.dev[g].d_o_norm_w, d.d_kda_g2, kda_s_snap_ptr(eng, g, kslot), kda_s_ptr(eng, g, kslot),
                    nullptr, n_win, eng->h_loc);
            } else {
                cudaMemcpyAsync(kda_s_ptr(eng, g, kslot), kda_s_snap_ptr(eng, g, kslot), s_bytes, cudaMemcpyDeviceToDevice, st);
                kernel_tp8_kda_delta_recurrence<<<static_cast<unsigned int>(eng->h_loc), kTp8KdaHeadDim, 0, st>>>(
                    d.d_kda_q, d.d_kda_k, d.d_kda_v, d.d_kda_g1, d.d_kda_beta,
                    m.dev[g].d_o_norm_w, d.d_kda_g2, kda_s_ptr(eng, g, kslot), d.d_kda_out, n_win, eng->h_loc);
            }
        }
    }
    for (int32_t kslot = 0; kslot < kTp8NumKdaLayers; ++kslot) {
        Tp8KdaLayerMeta& m = eng->kda_layers[kslot];
        if (!m.registered || !m.tree_active) continue;
        m.cur_ctx_len = m.snap_ctx_len + n_win;
        m.tree_active = false;
        m.has_snapshot = false;
    }

    // 2) 全 DSA 層: 全 GPU の圧縮 KV を勝者経路へ安全圧縮 (一時バッファ経由で非連続上書き防止)
    const size_t cmpr_win_elems = static_cast<size_t>(n_win) * kTp8MlaKvLoraRank;
    const size_t kpe_win_elems  = static_cast<size_t>(n_win) * kTp8MlaKPeDim;
    const unsigned int cb_cmpr  = static_cast<unsigned int>((cmpr_win_elems + kElementwiseThreads - 1ULL) / kElementwiseThreads);
    const unsigned int cb_kpe   = static_cast<unsigned int>((kpe_win_elems  + kElementwiseThreads - 1ULL) / kElementwiseThreads);

    for (int32_t dslot = 0; dslot < kTp8NumDsaLayers; ++dslot) {
        Tp8DsaLayerMeta& m = eng->dsa_layers[dslot];
        if (!m.registered || !m.tree_active) continue;
        const int32_t base = m.tree_prev_len;
        for (int32_t g = 0; g < eng->n_gpus; ++g) {
            if (cudaSetDevice(eng->gpus[g].gpu_idx) != cudaSuccess) return -4;
            Tp8GpuDevice& d = eng->gpus[g];
            cudaStream_t st = d.compute_stream;
            __half* kv_base  = d.d_dsa_kv_cmpr[dslot] + static_cast<size_t>(base) * kTp8MlaKvLoraRank;
            __half* kpe_base = d.d_dsa_k_pe[dslot]    + static_cast<size_t>(base) * kTp8MlaKPeDim;
            kernel_tp8_compact_fp16_rows<<<cb_cmpr, kElementwiseThreads, 0, st>>>(
                kv_base, d.d_dsa_compact_cmpr, win_ids, n_win, kTp8MlaKvLoraRank);
            kernel_tp8_compact_fp16_rows<<<cb_kpe, kElementwiseThreads, 0, st>>>(
                kpe_base, d.d_dsa_compact_kpe, win_ids, n_win, kTp8MlaKPeDim);
            cudaMemcpyAsync(kv_base,  d.d_dsa_compact_cmpr, cmpr_win_elems * sizeof(__half), cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(kpe_base, d.d_dsa_compact_kpe,  kpe_win_elems  * sizeof(__half), cudaMemcpyDeviceToDevice, st);
        }
        if (m.enable_indexer) {
            std::vector<float> tmp_ik(static_cast<size_t>(n_win) * kTp8IdxHeadDim);
            std::vector<float> tmp_iq(static_cast<size_t>(n_win) * kTp8IdxNumHeads * kTp8IdxHeadDim);
            std::vector<float> tmp_iw(static_cast<size_t>(n_win) * kTp8IdxNumHeads);
            for (int32_t i = 0; i < n_win; ++i) {
                const int32_t w = win_ids.ids[i];
                std::memcpy(tmp_ik.data() + static_cast<size_t>(i) * kTp8IdxHeadDim,
                            m.h_ik.data() + static_cast<size_t>(base + w) * kTp8IdxHeadDim,
                            static_cast<size_t>(kTp8IdxHeadDim) * sizeof(float));
                if (w < m.snap_n_tok) {
                    std::memcpy(tmp_iq.data() + static_cast<size_t>(i) * kTp8IdxNumHeads * kTp8IdxHeadDim,
                                m.snap_iq.data() + static_cast<size_t>(w) * kTp8IdxNumHeads * kTp8IdxHeadDim,
                                static_cast<size_t>(kTp8IdxNumHeads * kTp8IdxHeadDim) * sizeof(float));
                    std::memcpy(tmp_iw.data() + static_cast<size_t>(i) * kTp8IdxNumHeads,
                                m.snap_iw.data() + static_cast<size_t>(w) * kTp8IdxNumHeads,
                                static_cast<size_t>(kTp8IdxNumHeads) * sizeof(float));
                }
            }
            std::memcpy(m.h_ik.data() + static_cast<size_t>(base) * kTp8IdxHeadDim, tmp_ik.data(), tmp_ik.size() * sizeof(float));
            m.snap_iq.swap(tmp_iq);
            m.snap_iw.swap(tmp_iw);
            m.snap_n_tok = n_win;
        }
        m.cur_ctx_len = base + n_win;
        m.tree_active = false;
    }

    // 3) GPU 0 の d_aux_hidden を勝者経路 0..n_win-1 へ圧縮 (DSpark 注入互換)
    if (cudaSetDevice(eng->gpus[0].gpu_idx) != cudaSuccess) return -4;
    const int32_t aux_row_elems = kKimiDsparkAuxLayerCount * kTp8HiddenDim;
    const size_t aux_win_elems  = static_cast<size_t>(n_win) * static_cast<size_t>(aux_row_elems);
    const unsigned int cb_aux   = static_cast<unsigned int>((aux_win_elems + kElementwiseThreads - 1ULL) / kElementwiseThreads);
    kernel_tp8_compact_fp16_rows<<<cb_aux, kElementwiseThreads, 0, eng->gpus[0].compute_stream>>>(
        eng->d_aux_hidden, eng->d_aux_compact_tmp, win_ids, n_win, aux_row_elems);
    cudaMemcpyAsync(eng->d_aux_hidden, eng->d_aux_compact_tmp, aux_win_elems * sizeof(__half),
                    cudaMemcpyDeviceToDevice, eng->gpus[0].compute_stream);

    const int32_t new_ctx = eng->tree_pending_base_ctx + n_win;
    eng->cur_ctx_len = new_ctx;
    eng->step_n_tok  = n_win;
    eng->tree_step_pending = false;
    if (new_anchor_token_id >= 0) eng->last_anchor_token_id = new_anchor_token_id;
    refresh_dspark_top_pages_gpu0(eng, new_ctx);
    eng->kv_generation_id += 1ULL;
    return kimi_tp8_sync_all(handle);
}

int32_t kimi_tp8_get_dspark_export_view(void* handle, KisnDsparkTargetExportView* out_view) {
    if (!handle || !out_view) return -1;
    auto* eng = static_cast<KimiTp8Engine*>(handle);
    std::memset(out_view, 0, sizeof(KisnDsparkTargetExportView));
    const int32_t eslot = std::max(0, std::min(kTp8NumDsaLayers - 1, eng->export_dsa_slot));
    out_view->aux_hidden_states = eng->d_aux_hidden;
    out_view->n_step_tokens     = eng->step_n_tok;
    out_view->l92_kv_cmpr       = eng->gpus[0].d_dsa_kv_cmpr[eslot];
    out_view->l92_k_pe          = eng->gpus[0].d_dsa_k_pe[eslot];
    out_view->ctx_len           = eng->cur_ctx_len;
    out_view->l92_top_page_ids  = eng->d_l92_top_page_ids;
    out_view->n_selected_pages  = eng->n_selected_pages;
    out_view->page_size_tokens  = eng->page_size_tokens;
    out_view->anchor_pos        = eng->cur_ctx_len - 1;
    out_view->anchor_token_id   = eng->last_anchor_token_id;
    out_view->kv_generation_id  = eng->kv_generation_id;
    return 0;
}

int32_t kimi_tp8_copy_aux_hidden_host(void* handle, int32_t token_index, float* out_aux_5x7168) {
    if (!handle || !out_aux_5x7168 || token_index < 0) return -1;
    auto* eng = static_cast<KimiTp8Engine*>(handle);
    if (token_index >= eng->step_n_tok) return -1;
    if (cudaSetDevice(eng->gpus[0].gpu_idx) != cudaSuccess) return -4;
    const size_t n_elems = static_cast<size_t>(kKimiDsparkAuxLayerCount) * kTp8HiddenDim;
    std::vector<__half> h_fp16(n_elems);
    const __half* src = eng->d_aux_hidden + static_cast<size_t>(token_index) * n_elems;
    if (cudaMemcpyAsync(h_fp16.data(), src, n_elems * sizeof(__half),
                        cudaMemcpyDeviceToHost, eng->gpus[0].compute_stream) != cudaSuccess ||
        cudaStreamSynchronize(eng->gpus[0].compute_stream) != cudaSuccess) {
        return -4;
    }
    for (size_t i = 0; i < n_elems; ++i) out_aux_5x7168[i] = __half2float(h_fp16[i]);
    return 0;
}

int32_t kimi_tp8_read_h_host(void* handle, int32_t rank, float* out_h_host) {
    if (!handle || !out_h_host) return -1;
    auto* eng = static_cast<KimiTp8Engine*>(handle);
    if (rank < 0 || rank >= eng->n_gpus || eng->step_n_tok <= 0) return -1;
    if (cudaSetDevice(eng->gpus[rank].gpu_idx) != cudaSuccess) return -4;
    const size_t bytes = static_cast<size_t>(eng->step_n_tok) * kTp8HiddenDim * sizeof(float);
    if (cudaMemcpyAsync(out_h_host, eng->gpus[rank].d_h, bytes,
                        cudaMemcpyDeviceToHost, eng->gpus[rank].compute_stream) != cudaSuccess ||
        cudaStreamSynchronize(eng->gpus[rank].compute_stream) != cudaSuccess) {
        return -4;
    }
    return 0;
}

int32_t kimi_tp8_read_prefix_sum_host(void* handle, int32_t rank, float* out_prefix_host) {
    if (!handle || !out_prefix_host) return -1;
    auto* eng = static_cast<KimiTp8Engine*>(handle);
    if (rank < 0 || rank >= eng->n_gpus || eng->step_n_tok <= 0) return -1;
    if (cudaSetDevice(eng->gpus[rank].gpu_idx) != cudaSuccess) return -4;
    const size_t bytes = static_cast<size_t>(eng->step_n_tok) * kTp8HiddenDim * sizeof(float);
    if (cudaMemcpyAsync(out_prefix_host, eng->gpus[rank].d_prefix_sum, bytes,
                        cudaMemcpyDeviceToHost, eng->gpus[rank].compute_stream) != cudaSuccess ||
        cudaStreamSynchronize(eng->gpus[rank].compute_stream) != cudaSuccess) {
        return -4;
    }
    return 0;
}

int32_t kimi_tp8_allreduce_f32_test(
    void* handle,
    const float* const* partial_host_per_rank,
    float* const* out_host_per_rank,
    int32_t n_tok) {
    if (!handle || !partial_host_per_rank || !out_host_per_rank || n_tok <= 0 || n_tok > kTp8MaxStepTokens) return -1;
    auto* eng = static_cast<KimiTp8Engine*>(handle);
    const size_t bytes = static_cast<size_t>(n_tok) * kTp8HiddenDim * sizeof(float);
    for (int32_t g = 0; g < eng->n_gpus; ++g) {
        if (!partial_host_per_rank[g] || !out_host_per_rank[g]) return -1;
        if (cudaSetDevice(eng->gpus[g].gpu_idx) != cudaSuccess) return -4;
        if (cudaMemcpyAsync(eng->gpus[g].d_part, partial_host_per_rank[g], bytes,
                            cudaMemcpyHostToDevice, eng->gpus[g].compute_stream) != cudaSuccess) {
            return -4;
        }
    }
    if (launch_allreduce_and_update(eng, n_tok, 0, 0) != 0) return -4;
    for (int32_t g = 0; g < eng->n_gpus; ++g) {
        if (cudaSetDevice(eng->gpus[g].gpu_idx) != cudaSuccess) return -4;
        if (cudaMemcpyAsync(out_host_per_rank[g], eng->gpus[g].d_prefix_sum, bytes,
                            cudaMemcpyDeviceToHost, eng->gpus[g].compute_stream) != cudaSuccess ||
            cudaStreamSynchronize(eng->gpus[g].compute_stream) != cudaSuccess) {
            return -4;
        }
    }
    return 0;
}

int32_t kimi_tp8_allreduce_bench_us(
    void* handle,
    int32_t n_tok,
    int32_t warmup_iters,
    int32_t timed_iters,
    double* out_mean_us) {
    if (!handle || !out_mean_us || n_tok <= 0 || n_tok > kTp8MaxStepTokens || timed_iters <= 0) return -1;
    auto* eng = static_cast<KimiTp8Engine*>(handle);
    for (int32_t it = 0; it < warmup_iters; ++it) {
        if (launch_allreduce_and_update(eng, n_tok, 0, 0) != 0) return -4;
    }
    if (kimi_tp8_sync_all(handle) != 0) return -4;
    const auto t0 = std::chrono::steady_clock::now();
    for (int32_t it = 0; it < timed_iters; ++it) {
        if (launch_allreduce_and_update(eng, n_tok, 0, 0) != 0) return -4;
    }
    if (kimi_tp8_sync_all(handle) != 0) return -4;
    const auto t1 = std::chrono::steady_clock::now();
    *out_mean_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(timed_iters);
    return 0;
}

}  // extern "C"
