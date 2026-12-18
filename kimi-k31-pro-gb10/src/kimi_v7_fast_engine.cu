// ============================================================================
// KISNnoichigeki V7 — High-Speed C++/CUDA Spine Engine, Incremental KV/KDA
// Cache, Speculative Rollback & Zero-Copy `KisnDsparkTargetExportView` Export
// ============================================================================
// 責務 (Responsibility):
//   - Kimi-K3.1-Pro (2.78T) の全 Spine 演算（BF16 線形、MXFP8 block-32 E8M0 線形、
//     INT8-g128 常駐線形、DSA NoPE 吸収 `kv_b_proj`、KDA 増分 Conv1d + Gated Delta Rule
//     再帰、DSA 増分 FP16 圧縮 KV キャッシュ、Global LM Head チャンク計算）を単一または
//     複数 GPU (例: 複数専用 GPU) 上で高速実行する。
//   - オプトインの 100% VRAM 常駐 Spine モード (`kimi_v7_engine_create_ex` +
//     `register_mxfp8` / `register_bf16` / `register_int8_g128_from_bf16`) により、
//     全 93 層の Spine 重み (~65 GiB) を複数 GPU の HBM2/VRAM へ直接ピン留めし、
//     毎ラウンドのホスト mmap -> PCIe 転送とホスト RAM ページキャッシュ消費をゼロ化する。
//   - DSpark 投機検証 (`block_size=7`, `T=8`) における部分採択・ロールバックに
//     完全対応する:
//       * DSA 24 層の圧縮 KV (`kv_cmpr[512]`, `k_pe[64]`, `ik[128]`) を O(1) 巻戻し
//       * KDA 69 層の Conv1d / Delta 状態 `S` をブロック開始スナップショットから
//         採択済みプレフィックスのみ厳密再適用し、ビット近傍一致ロールバックを保証
//       * 追記・ロールバックごとに `kv_generation_id` を単調増加して stale-read を防止
//   - 合意済み契約 (`kimi_v7_dspark_export.h`) の `KisnDsparkTargetExportView`
//     (aux_hidden_states[76,80,84,88,92], L92 圧縮 KV ゼロコピーポインタ,
//      L92 Lightning Indexer Top-K ページ + p+1 隣接補完 + page 0 シンク + 末尾ページ)
//     を常時最新状態へ更新し read-only 公開する。
//
// ここでは扱わないこと (Out of Scope):
//   - Routed MoE 演算 (`kimi_v7_moe_runtime.cu` / `libkimi_v7_moe.so` が担当)。
//   - トークナイズおよび safetensors ファイル管理 (Python 層が担当)。
// ============================================================================

#include "kimi_v7_dspark_export.h"
#include "kimi_v7_gb10_spine_quant.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace {

// ---- Kimi-K3.1-Pro Spine・キャッシュ定数（単位付き） ----
constexpr int32_t kNumLayersTotal         = 93;
constexpr int32_t kHiddenDim              = 7168;
constexpr int32_t kNumHeads               = 96;
constexpr int32_t kKdaHeadDim             = 128;
constexpr int32_t kKdaInnerDim            = kNumHeads * kKdaHeadDim;    // 12,288
constexpr int32_t kKdaConvKernel          = 4;
constexpr int32_t kKdaConvStateFrames     = kKdaConvKernel - 1;         // 3
constexpr int32_t kMlaKvLoraRank          = 512;
constexpr int32_t kMlaKPeDim              = 64;
constexpr int32_t kMlaQCatDim             = kMlaKvLoraRank + kMlaKPeDim; // 576
constexpr int32_t kIdxNumHeads            = 32;
constexpr int32_t kIdxHeadDim             = 128;
constexpr int32_t kMxfp8GroupSize         = 32;
constexpr float   kRmsNormEps             = 1e-5f;

constexpr int32_t kMaxStepTokens          = 32;
constexpr int32_t kMaxVerifySnapshotTok   = 16;
constexpr size_t  kBytesPerMib            = 1024ULL * 1024ULL;
// 2 スロット ピン留めダブルバッファ (合計 64 MiB GPU VRAM + 64 MiB ホスト固定メモリ、PCIe Gen4 DMA 最大化)
constexpr int32_t kNumPipelineSlots       = 2;
constexpr size_t  kGpuWeightSlotBytes     = 32ULL * kBytesPerMib; // 32 MiB / スロット
constexpr size_t  kGpuScaleSlotBytes      =  2ULL * kBytesPerMib; //  2 MiB / スロット
constexpr size_t  kOmpCopyMinBytes        =  4ULL * kBytesPerMib; //  4 MiB 以上で OpenMP 並列コピー
constexpr int32_t kOmpCopyThreads         = 8;
// 活性入出力 GPU バッファ容量:
//   - 主 Spine GPU (`alloc_kv_kda_states=1`): 64 MiB (16M floats)
//   - 二次常駐 Spine GPU (`alloc_kv_kda_states=0`): 16 MiB (4M floats, [32, 7168] に十分、128 MiB/GPU 節約)
constexpr size_t  kGpuActBufFloats        = 64ULL * kBytesPerMib / sizeof(float);
constexpr size_t  kGpuActBufSlimFloats    = 16ULL * kBytesPerMib / sizeof(float);
constexpr size_t  kEngineMiscHeadroomBytes = 32ULL * kBytesPerMib; // 主 GPU の KDA 一時/aux/制御余裕
constexpr size_t  kSlimEngineMiscBytes     =  4ULL * kBytesPerMib; // 二次常駐 GPU の最小制御余裕
// DSA Absorbed MLA `kv_b_proj.weight` 形状定数: [96 heads, 256 (k_b 128 + v_b 128), 512] = [24576, 512] BF16 (24 MiB)
constexpr int32_t kDsaKvbPerHeadRows      = 256;
constexpr int32_t kDsaKvbTotalRows        = kNumHeads * kDsaKvbPerHeadRows;
constexpr int32_t kDsaKvbInDim            = kMlaKvLoraRank;
constexpr int32_t kDsaKvbHeadDim          = 128;
constexpr int32_t kDsaKvbQabsGridX        = 4;   // 512 / 128 threads = 4 blocks per head
constexpr int32_t kDsaKvbVoutGridX        = 16;  // 128 / 8 warps = 16 blocks per head
constexpr int32_t kLinearTileTokens       = 8;
constexpr int32_t kLinearWarpsPerCta      = 8;
constexpr int32_t kLinearThreadsPerCta    = 256;
// KDA 69 層 `delta_s` + `conv` 常駐 VRAM 領域定数 (単位付き):
//   - `delta_s`: 1 層 = 96*128*128*4 B = 6.0 MiB、全 69 層 S+snap = 828 MiB
//   - `conv`:    1 層 = 3(q,k,v) * 3(tap) * 12288 * 4 B = 432 KiB、全 69 層 conv+snap = 58.2 MiB
constexpr size_t  kKdaStateElemsPerLayer  = static_cast<size_t>(kNumHeads) * kKdaHeadDim * kKdaHeadDim;
constexpr size_t  kKdaStateBytesPerLayer  = kKdaStateElemsPerLayer * sizeof(float);
constexpr int32_t kKdaConvNumStreams      = 3;  // q, k, v
constexpr size_t  kKdaConvElemsPerStream  = static_cast<size_t>(kKdaConvStateFrames) * kKdaInnerDim;
constexpr size_t  kKdaConvElemsPerLayer   = static_cast<size_t>(kKdaConvNumStreams) * kKdaConvElemsPerStream;
constexpr size_t  kKdaConvBytesPerLayer   = kKdaConvElemsPerLayer * sizeof(float);
constexpr size_t  kKdaConvWeightElemsOne  = static_cast<size_t>(kKdaInnerDim) * kKdaConvKernel;
constexpr size_t  kKdaConvWeightBytesAll  = static_cast<size_t>(kKdaConvNumStreams) * kKdaConvWeightElemsOne * sizeof(float);
// SiTU-GLU 活性化定数 (Kimi-K3.1-Pro 公式: beta1 = 4.0, beta2 = 25.0)
constexpr float   kSituBetaGate           = 4.0f;
constexpr float   kSituBetaUp             = 25.0f;
constexpr float   kSigmoidClipVal         = 40.0f;
constexpr int32_t kElementwiseBlockThreads = 256;
// Coalesced SMEM-Dequant FP16 WMMA 16x16x16 + Deterministic Split-K 定数 (Volta sm_70 / Ampere sm_86 両対応)
constexpr int32_t kWmmaM                  = 16;  // 1 タイル最大トークン数 (T=2..16 を 1 起動で処理)
constexpr int32_t kWmmaN                  = 16;  // 1 ワープ担当出力行数
constexpr int32_t kWmmaK                  = 16;  // WMMA 内積次元
constexpr int32_t kWmmaWarpsPerCta        = 4;   // 1 CTA = 4 warps = 128 threads
constexpr int32_t kWmmaCtaThreads         = kWmmaWarpsPerCta * 32;  // 128
constexpr int32_t kWmmaTileN64            = kWmmaWarpsPerCta * kWmmaN;  // 64 出力行 / CTA
constexpr int32_t kWmmaTileK64            = 64;  // 4 x WMMA-K = 2 x MXFP8-block(32) = 128 B BF16/行
constexpr int32_t kWmmaSmemLdm64          = 72;  // 64 + 8 padding (16B 整列・バンク競合回避)
constexpr int32_t kWmmaTileK128           = 128; // 8 x WMMA-K = 4 x MXFP8-block(32) = 128 B MXFP8/INT8/行 (完全 128B コアレス)
constexpr int32_t kWmmaSmemLdm128         = 136; // 128 + 8 padding (272 B = 17 x 16 B, バンク競合回避)
constexpr int32_t kWmmaTileK256           = 256; // 16 x WMMA-K = 16 x NVFP4-block(16) = 128 B NVFP4/行 (完全 128B コアレス)
constexpr int32_t kWmmaSmemLdm256         = 264; // 256 + 8 padding (528 B = 33 x 16 B, バンク競合回避)
constexpr int32_t kWmmaMxfp8TargetExp     = 132; // max_fp8(448) * 2^(132-127) = 14336 < FP16 max(65504)
constexpr int32_t kWmmaMxfp8ShiftClamp    = 64;  // 127 +/- 64 は常時 FP32 正規数範囲
constexpr int32_t kWmmaSplitKTargetCtas   = 384; // Split-K 目標 CTA 数 (sm_70 (80 SM) / GB10 48 SM 双方で高占有率確保)
constexpr int32_t kWmmaSplitKMax          = 8;
constexpr int32_t kWmmaSplitKMinInDim     = 2048;
constexpr int32_t kWmmaSplitKMaxGridN     = 256;
constexpr int32_t kWmmaSplitKMinWavesNoSplit = 4;    // `grid_n >= sm_count * 4` なら単一パスで飽和するため Split-K 不要
constexpr int32_t kWmmaSplitKMidWaveMinInDim = 6144; // `grid_n >= sm_count * 2` かつ `in_dim < 6144` も Split-K 省略 (例: [7168,3584])
constexpr int32_t kDefaultGpuSmCount      = 80;      // デバイス属性取得失敗時のフォールバック SM 数 [SMs]
constexpr int32_t kKdaDeltaKSlices        = 4;       // KDA Delta 再帰の k 軸並列分割数 (4 x 32 = 128, 32 floats/thread レジスタ常駐)
constexpr int32_t kKdaDeltaElemsPerSlice  = kKdaHeadDim / kKdaDeltaKSlices;  // 32 floats/thread
constexpr int32_t kKdaDeltaBlockThreads   = kKdaDeltaKSlices * kKdaHeadDim;  // 512 threads/block (1 CTA = 1 head)
constexpr int32_t kKdaTreeMaxTapeOps      = 48;      // N<=16 ツリー DFS 命令テープ最大長 (16 STEP + <=8 SAVE + <=15 RESTORE <= 39)
constexpr int32_t kKdaTreeRegBranchSlots  = 1;       // KDA ツリー分岐状態 (depth 0) をレジスタ保持 (512t x <=128 regs/t 制約厳守!)
constexpr int32_t kKdaTreeMaxSpillSlots   = 8;       // depth >= 2 向け GPU 退避バッファ最大段数 (N<=16 で十分)
constexpr uint8_t kKdaTreeTapeOpStep      = 0u;
constexpr uint8_t kKdaTreeTapeOpSave      = 1u;
constexpr uint8_t kKdaTreeTapeOpRestore   = 2u;
constexpr int32_t kDsaKvbTileTokens16     = 16;      // B=16 時に 24 MiB `kv_b_proj` の二重読込を解消するトークンタイル幅 [tokens]
constexpr size_t  kWmmaSplitKBufFloats    = 1024ULL * 1024ULL;  // 4 MiB 作業領域 (atomicAdd ゼロ決定論的縮約)
constexpr int32_t kWmmaModeSimt           = 0;
constexpr int32_t kWmmaModeV1Tile64       = 1;
constexpr int32_t kWmmaModeV2SplitK       = 2;
constexpr int32_t kWeightKindNone         = 0;
constexpr int32_t kWeightKindMxfp8        = 1;
constexpr int32_t kWeightKindBf16         = 2;
constexpr int32_t kWeightKindF32          = 3;
constexpr int32_t kWeightKindNvfp4        = 4;
constexpr int32_t kWeightKindInt8         = 5;
constexpr size_t  kPinActStagingFloats    = 1024ULL * 1024ULL;  // 4 MiB ピン留め入出力ステージング (非同期 DMA)
constexpr int32_t kKdaFaDim               = 128;
constexpr float   kKdaGateLowerBound      = -5.0f;  // Kimi-K3.1-Pro 公式: g1 = -5.0 * sigmoid(exp(A_log) * (f_b + dt_bias))
constexpr int32_t kKdaTreeDefaultBranchDepth = 2;
constexpr size_t  kKdaHistInnerElems      = static_cast<size_t>(kMaxVerifySnapshotTok) * kKdaInnerDim; // 16 * 12288
constexpr size_t  kKdaHistBetaElems       = static_cast<size_t>(kMaxVerifySnapshotTok) * kNumHeads;    // 16 * 96
constexpr size_t  kKdaHistFloatsPerLayer  = 5ULL * kKdaHistInnerElems + kKdaHistBetaElems;             // 3.76 MiB/層
constexpr size_t  kKdaHistBytesPerLayer   = kKdaHistFloatsPerLayer * sizeof(float);
// DSA 融合射影定数 (単位付き)
constexpr int32_t kMlaQLoraRank           = 1536;
constexpr int32_t kMlaQkNopeDim           = 128;
constexpr int32_t kMlaQHeadFullDim        = kMlaQkNopeDim + kMlaKPeDim;       // 192
constexpr int32_t kMlaQFullDim            = kNumHeads * kMlaQHeadFullDim;     // 18,432
constexpr int32_t kMlaKvADim              = kMlaKvLoraRank + kMlaKPeDim;      // 576
constexpr int32_t kIdxQDim                = kIdxNumHeads * kIdxHeadDim;       // 4,096
constexpr float   kLayerNormEps           = 1e-6f;  // `kimi_v7_inference_proto.py::layer_norm_1d` と厳密一致
constexpr float   kIdxWeightsInvSqrtDim   = 1.0f / 64.0f;  // 1 / sqrt(32 * 128) = 1 / 64
constexpr size_t  kDsaPrePackedElemsPerTok =
    static_cast<size_t>(kNumHeads) * kMlaQCatDim + kMlaKvLoraRank + kMlaKPeDim + kIdxQDim + kIdxHeadDim + kIdxNumHeads;
constexpr const char* kEnvDisableWmma           = "KIMI_V7_DISABLE_WMMA";
// オプトイン T=1 高速 GEMV (KIMI_V7_SPINE_FAST_GEMV=1, 既定 OFF) 定数 (単位付き)
// 1 CTA = 4 warps (128 threads) × 4 行/warp = 16 出力行/CTA (BF16/FP32 は 8 warps x 1 行 = 8 行/CTA)。
// 量子化 3 形式 (NVFP4 / INT8 / MXFP8) は 1 回のコアレス `float4` 活性読込を 4 出力行でレジスタ共有し、
// L1 活性帯域を 4x〜16x 削減しつつ 4 行同時 `__ldg` 発行 (4x MLP)・K ループ内 `__syncthreads()` ゼロ・
// SMEM バンク競合ゼロで HBM2 / GDDR6X 帯域を飽和させる。
constexpr const char* kEnvSpineFastGemvT1       = "KIMI_V7_SPINE_FAST_GEMV";
constexpr int32_t kFastGemvT1WarpsPerCta        = 8;
constexpr int32_t kFastGemvT1ThreadsPerCta      = kFastGemvT1WarpsPerCta * 32;            // 256 threads/CTA
constexpr int32_t kFastGemvT1RowsPerCta         = kFastGemvT1WarpsPerCta;                 // 8 出力行/CTA (BF16/FP32)
constexpr int32_t kFastGemvT1QWarpsPerCta       = 4;                                      // NVFP4: 4 warps = 128 threads/CTA
constexpr int32_t kFastGemvT1QThreadsPerCta     = kFastGemvT1QWarpsPerCta * 32;            // 128 threads/CTA
constexpr int32_t kFastGemvT1QRowsPerWarp       = 2;                                      // NVFP4: 2 出力行/warp (v4 実機最速 1.30–1.38x)
constexpr int32_t kFastGemvT1QRowsPerCta        = kFastGemvT1QWarpsPerCta * kFastGemvT1QRowsPerWarp; // 8 出力行/CTA
constexpr int32_t kFastGemvT1SplitKMax          = 8;                                      // T=1 決定論的 Split-K 最大分割数
constexpr int32_t kFastGemvT1SplitKMinWaves     = 4;                                      // grid_n >= sm_count * 4 で単一パス飽和
constexpr int32_t kFastGemvT1SplitKTargetWaves  = 6;                                      // 小 out_dim 時の目標 SM 波数
constexpr int32_t kFastGemvT1Nvfp4TileK         = 256;                                    // 32 lanes x 8 elems (uint32_t = 4 B/lane = 128 B 連続!)
constexpr int32_t kFastGemvT1Mxfp8TileK         = 256;                                    // 32 lanes x 8 FP8 (uint2 = 8 B/lane = 256 B 連続!)
constexpr int32_t kFastGemvT1Int8TileK          = 128;                                    // 32 lanes x 4 INT8 (char4 = 4 B/lane = 128 B 連続!)
constexpr int32_t kFastGemvT1Bf16TileK          = 256;                                    // 32 lanes x 8 BF16 (uint4 = 16 B/lane = 512 B 連続!)
constexpr int32_t kFastGemvT1F32TileK           = 128;                                    // 32 lanes x 4 FP32 (float4 = 16 B/lane = 512 B 連続!)
// Wave V7.3 Track 1: 単一 GPU C++ 93 層シングルループ (`KimiTp8LoopSpineApi` 互換) 定数 (単位付き)
constexpr int32_t kAttnResBlockSize             = 12;    // Kimi-K3.1 公式 Cross-Layer AttnRes 退避間隔 (`kTp8AttnResBlockSize=12`) [layers]
constexpr int32_t kSingleLoopMaxResiStackSlots  = 12;    // ceil(93 / 8) = 12 ブロック [slots]
constexpr int32_t kSingleLoopResMixThreads      = 256;   // attn_res_mix + rms_norm 融合 CTA スレッド数 [threads]
constexpr int32_t kSingleLoopNormVectorsPerLayer = 6;    // res_norm/res_proj/input_norm/mlp_res_norm/mlp_res_proj/post_norm
constexpr size_t  kSingleLoopLayerNormSlabElems =
    static_cast<size_t>(kSingleLoopNormVectorsPerLayer) * kHiddenDim;  // 43,008 floats = 168 KiB/層
constexpr int32_t kSingleLoopNumExpertsTotal    = 896;   // Kimi-K3.1 ルータ出力次元 [experts]
constexpr int32_t kSingleLoopLatentDim          = 3584;  // Kimi-K3.1 MoE 潜在次元 [elements]
constexpr size_t  kSingleLoopPreOutFloats       =
    static_cast<size_t>(kMaxStepTokens) * static_cast<size_t>(kSingleLoopNumExpertsTotal + kSingleLoopLatentDim); // 560 KiB
constexpr int32_t kSingleLoopAuxLayerIds[kKimiDsparkAuxLayerCount] = {76, 80, 84, 88, 92};

static inline int32_t single_loop_layer_to_aux_slot(int32_t layer_idx) {
    for (int32_t s = 0; s < kKimiDsparkAuxLayerCount; ++s) {
        if (kSingleLoopAuxLayerIds[s] == layer_idx) return s;
    }
    return -1;
}

// Kimi-K3.1 の 24 DSA 層 (0-indexed: 3, 7, ..., 91, 92) -> 圧縮 KV スロット 0..23 写像
static int32_t layer_to_dsa_slot(int32_t layer_idx) {
    if (layer_idx == 92) return 23;
    if (layer_idx >= 3 && layer_idx <= 91 && ((layer_idx + 1) % 4 == 0)) {
        return (layer_idx + 1) / 4 - 1;  // 3->0, 7->1, ..., 91->22
    }
    return -1;
}

static int32_t layer_to_kda_slot(int32_t layer_idx) {
    if (layer_idx < 0 || layer_idx >= kNumLayersTotal) return -1;
    if (layer_to_dsa_slot(layer_idx) >= 0) return -1;
    // Count KDA layers before layer_idx
    int32_t slot = 0;
    for (int32_t l = 0; l < layer_idx; ++l) {
        if (layer_to_dsa_slot(l) < 0) ++slot;
    }
    return slot;  // 0..68 (69 KDA layers)
}

constexpr int32_t kNumDsaLayers = 24;
constexpr int32_t kNumKdaLayers = 69;

__host__ __device__ static inline float decode_fp8_e4m3fn(uint8_t b) {
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const int exp = (b >> 3) & 0x0F;
    const int mant = b & 0x07;
    if (exp == 0) return sign * (static_cast<float>(mant) * 0.125f) * 0.015625f;
    if (exp == 15 && mant == 7) return 0.0f;
    return sign * ldexpf(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
}

// OCP MXFP8 E8M0 (2^(b-127)) を 1 サイクルビットシフトで IEEE-754 FP32 復号
__device__ __forceinline__ float decode_e8m0_fast(uint8_t b) {
    if (b == 255u) return 0.0f;
    if (b == 0u) return ldexpf(1.0f, -127);
    return __uint_as_float(static_cast<uint32_t>(b) << 23);
}

// 共有メモリバンク競合ゼロのレジスタ完結 OCP FP8 E4M3fn -> FP32 復号
// (`decode_fp8_e4m3fn` 全 256 値とビット完全一致、s_fp8[256] SMEM LUT 不要)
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

// 2^(b - 127 + shift) を FP16 アンダーフロー／オーバーフロー回避用に 1 サイクル復号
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

__device__ __forceinline__ void unpack_16_fp8_to_smem_half2(
    uint4 packed,
    float sc,
    half* dst_16_halfs) {
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    half2* dst2 = reinterpret_cast<half2*>(dst_16_halfs);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t u = words[i];
        const float v0 = decode_fp8_e4m3fn_fast(static_cast<uint8_t>((u >>  0) & 0xFFu)) * sc;
        const float v1 = decode_fp8_e4m3fn_fast(static_cast<uint8_t>((u >>  8) & 0xFFu)) * sc;
        const float v2 = decode_fp8_e4m3fn_fast(static_cast<uint8_t>((u >> 16) & 0xFFu)) * sc;
        const float v3 = decode_fp8_e4m3fn_fast(static_cast<uint8_t>((u >> 24) & 0xFFu)) * sc;
        dst2[i * 2 + 0] = __floats2half2_rn(v0, v1);
        dst2[i * 2 + 1] = __floats2half2_rn(v2, v3);
    }
}

// 256 要素 FP16 LUT (`s_fp8_h[256]`, 512 B) + `half2` (`__hmul2`) による超軽量 16-FP8 展開
// 全 256 通りの FP8 E4M3fn 値は FP16 で 100% 誤差ゼロ表現可能。E8M0 動的シフト後の純 2 冪スケールと
// `__hmul2` することで、直列ビット復号 ALU 連鎖を排除しつつ極小スケール (`s_e8m0=98..108`) でも高精度を維持。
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

static inline float bf16_u16_to_f32_host(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static size_t min_free_headroom_bytes_for_device(int32_t gpu_idx, int32_t* out_major = nullptr, int32_t* out_minor = nullptr) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, gpu_idx) == cudaSuccess) {
        if (out_major) *out_major = prop.major;
        if (out_minor) *out_minor = prop.minor;
        if (prop.major == 7) return kSm70MinFreeAfterAllocBytes;
    }
    return kGpu4MinFreeAfterAllocBytes;
}

// ============================================================================
// GPU Kernel 2B: Resident INT8-g128 Linear (sm_70+ + sm_86 両対応)
//   - 1 warp (32 lanes) = 1 出力行 r、1 lane = 4 要素 (`char4` + `float4`)。
//   - 32 lanes * 4 elems = 128 要素がちょうど 1 量子化グループ (`kKimiResidentInt8GroupSize`)
//     に一致するため、グループスケール `s_row[g]` は warp 全スレッドで単一ブロードキャスト参照。
//   - BF16 ハードウェア命令を一切使わないため `sm_70` で最高速・完全互換。
// ============================================================================
template <int kTileT>
__global__ void kimi_int8_g128_linear_kernel(
    const float* __restrict__ x_in,          // [n_tok, in_dim]
    const int8_t* __restrict__ w_i8,         // [out_dim, in_dim] (HBM2 常駐)
    const float* __restrict__ s_f32,         // [out_dim, in_dim / 128] (HBM2 常駐)
    float* __restrict__ y_out,               // [n_tok, out_dim]
    int32_t n_tok,
    int32_t out_dim,
    int32_t in_dim,
    int32_t tok_offset) {
    const int lane = threadIdx.x & 31;
    const int warp_in_cta = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp_in_cta;
    if (row >= out_dim) return;

    const int t_cnt = min(kTileT, n_tok - tok_offset);
    float acc[kTileT];
    #pragma unroll
    for (int t = 0; t < kTileT; ++t) acc[t] = 0.0f;

    const int n_groups = in_dim / kKimiResidentInt8GroupSize;
    const char4* w_row4 = reinterpret_cast<const char4*>(w_i8 + static_cast<size_t>(row) * static_cast<size_t>(in_dim));
    const float* s_row = s_f32 + static_cast<size_t>(row) * static_cast<size_t>(n_groups);

    for (int g = 0; g < n_groups; ++g) {
        const float sc = s_row[g];
        const int vec_idx = g * 32 + lane;
        const char4 wq = w_row4[vec_idx];
        const float w0 = static_cast<float>(wq.x);
        const float w1 = static_cast<float>(wq.y);
        const float w2 = static_cast<float>(wq.z);
        const float w3 = static_cast<float>(wq.w);
        const int col = vec_idx * 4;
        #pragma unroll
        for (int t = 0; t < kTileT; ++t) {
            if (t < t_cnt) {
                const float4 xv = *reinterpret_cast<const float4*>(
                    x_in + static_cast<size_t>(tok_offset + t) * static_cast<size_t>(in_dim) + col);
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

// ============================================================================
// GPU Kernel 1C: Coalesced Resident FP32 Linear `Y[T, Out] = X[T, In] @ W_f32[Out, In]^T`
//   - ルータ `gate.weight` ([896, 7168]) や `indexer.weights_proj` ([32, 7168]) が F32 で
//     格納されている場合でも、CPU ホスト RAM (2.36 GB) と DDR4 帯域を消費せず GPU HBM2
//     上で厳密 FP32 演算し、1-Call 融合 Pre-MoE / DSA に統合する。
// ============================================================================
template <int kTileT>
__global__ void kimi_f32_linear_kernel(
    const float* __restrict__ x_in,   // [n_tok, in_dim]
    const float* __restrict__ w_f32,  // [out_dim, in_dim] (VRAM 常駐)
    float* __restrict__ y_out,        // [n_tok, out_dim]
    int32_t n_tok,
    int32_t out_dim,
    int32_t in_dim,
    int32_t tok_offset) {
    const int lane = threadIdx.x & 31;
    const int warp_in_cta = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp_in_cta;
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
                        x_in + static_cast<size_t>(tok_offset + t) * static_cast<size_t>(in_dim) + col));
                    acc[t] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[t]))));
                }
            }
        }
    } else {
        for (int col = lane; col < in_dim; col += 32) {
            const float wv = __ldg(w_row + col);
            #pragma unroll
            for (int t = 0; t < kTileT; ++t) {
                if (t < t_cnt) {
                    acc[t] = fmaf(wv, x_in[static_cast<size_t>(tok_offset + t) * static_cast<size_t>(in_dim) + col], acc[t]);
                }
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
// GPU Kernel 1: Fused BF16 Linear `Y[T, Out] = X[T, In] @ W_bf16[Out, In]^T`
//   - 1 warp (32 lanes) = 1 出力行 r。最大 8 トークン分の累算器をレジスタ保持し、
//     重みロードを T トークン間で完全共有 (T=8 検証時に 8 倍の実効演算強度)。
// ============================================================================
template <int kTileT>
__global__ void kimi_bf16_linear_kernel(
    const float* __restrict__ x_in,          // [n_tok, in_dim]
    const uint16_t* __restrict__ w_bf16,     // [chunk_out_dim, in_dim]
    float* __restrict__ y_out,               // [n_tok, full_out_dim]
    int32_t n_tok,
    int32_t chunk_out_dim,
    int32_t full_out_dim,
    int32_t row_offset,
    int32_t in_dim,
    int32_t tok_offset) {
    const int lane = threadIdx.x & 31;
    const int warp_in_cta = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp_in_cta;
    if (row >= chunk_out_dim) return;

    const int t_cnt = min(kTileT, n_tok - tok_offset);
    float acc[kTileT];
    #pragma unroll
    for (int t = 0; t < kTileT; ++t) acc[t] = 0.0f;

    const uint16_t* w_row = w_bf16 + static_cast<size_t>(row) * static_cast<size_t>(in_dim);

    // 8 要素 (uint4 = 16 B) 単位のコアレス読込 (in_dim が 8 の倍数でない場合は安全スカラー経路)
    if ((in_dim & 7) == 0) {
        const int vec_n = in_dim >> 3;
        const uint4* w_v4 = reinterpret_cast<const uint4*>(w_row);
        for (int v = lane; v < vec_n; v += 32) {
            const uint4 wpack = w_v4[v];
            const float w0 = bf16_u16_to_f32(wpack.x & 0xFFFFu);
            const float w1 = bf16_u16_to_f32(wpack.x >> 16);
            const float w2 = bf16_u16_to_f32(wpack.y & 0xFFFFu);
            const float w3 = bf16_u16_to_f32(wpack.y >> 16);
            const float w4 = bf16_u16_to_f32(wpack.z & 0xFFFFu);
            const float w5 = bf16_u16_to_f32(wpack.z >> 16);
            const float w6 = bf16_u16_to_f32(wpack.w & 0xFFFFu);
            const float w7 = bf16_u16_to_f32(wpack.w >> 16);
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
                if (t < t_cnt) {
                    acc[t] = fmaf(wv, x_in[static_cast<size_t>(tok_offset + t) * in_dim + col], acc[t]);
                }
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
                y_out[static_cast<size_t>(tok_offset + t) * full_out_dim + (row_offset + row)] = s;
            }
        }
    }
}

// ============================================================================
// GPU Kernel 1B-Red: Deterministic Split-K Fixed-Order Reduction (atomicAdd ゼロ)
//   - `splitk_buf[sk, t, col]` (`sk = 0..split_k-1`) を固定昇順で合算し `y_out[tok_offset+t, col]` へ格納。
//   - 浮動小数点加算順が毎回厳密同一のため完全決定的 (`bit_diffs == 0`) を保証する。
// ============================================================================
__global__ void kimi_splitk_reduce_kernel(
    const float* __restrict__ splitk_buf,  // [split_k, t_cnt, out_dim]
    float* __restrict__ y_out,             // [n_tok, out_dim]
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
// GPU Kernel 1B: Coalesced SMEM-Dequant FP16 `WMMA 16x16x16` BF16 Linear (+ Split-K)
//   - 前提条件: `in_dim % 64 == 0`, `out_dim % 16 == 0`, `2 <= t_cnt <= 16`。
//   - Grid = `dim3((out_dim + 63) / 64, split_k)`, Block = 128 threads (4 warps x 16 rows)。
//   - `split_k == 1` 時は直接 `y_out` へ格納、`split_k > 1` 時は `splitk_buf[sk, t, col]` へ出力し
//     後続 `kimi_splitk_reduce_kernel` で固定順決定論的縮約する (`atomicAdd` ゼロ)。
// ============================================================================
__global__ __launch_bounds__(kWmmaCtaThreads, 4)
void kimi_bf16_wmma_linear_kernel(
    const float* __restrict__ x_in,       // [n_tok, in_dim]
    const uint16_t* __restrict__ w_bf16,  // [out_dim, in_dim] (VRAM 常駐)
    float* __restrict__ y_out,            // [n_tok, out_dim] (split_k==1) or [split_k, t_cnt, out_dim] (split_k>1)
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

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int cta_row_base = blockIdx.x * kWmmaTileN64;
    const int warp_row_base = cta_row_base + wid * kWmmaN;
    const int t_cnt = min(kWmmaM, n_tok - tok_offset);

    const int32_t total_k_tiles = in_dim / kWmmaTileK64;
    const int32_t sk = static_cast<int32_t>(blockIdx.y);
    const int32_t tiles_per_split = (total_k_tiles + split_k - 1) / split_k;
    const int32_t kt_beg = sk * tiles_per_split;
    const int32_t kt_end = min(total_k_tiles, kt_beg + tiles_per_split);

    wmma::fragment<wmma::accumulator, kWmmaM, kWmmaN, kWmmaK, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    // s_x[16][64] 完全 128B コアレス協調ロード: 8 連続レーンが 32 floats (128 B) x 2 ステップを読込
    const int x_row = threadIdx.x >> 3;        // 0..15
    const int x_c0  = (threadIdx.x & 7) << 2;  // 0, 4, ..., 28

    // s_w[64][64] ワープ担当ロード: 1 行 = 64 BF16 = 8 x uint4 (128 B 完全コアレス) -> 4 行/パス x 4 パス
    const int w_r_sub = lane >> 3;             // 0..3
    const int w_c_loc = (lane & 7) << 3;       // 0, 8, ..., 56

    for (int32_t kt = kt_beg; kt < kt_end; ++kt) {
        const int32_t k_tile = kt * kWmmaTileK64;
        // 1) Coalesced X[t_cnt, 64] -> s_x[16][72] (余剰行 t_cnt..15 は 0.0h パディング)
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

        // 2) Coalesced W_bf16[64, 64] -> s_w[64][72] (4 パス分の __ldg を先に発行して MLP 隠蔽)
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

        // 3) 4 連続 WMMA 16x16x16 Tensor Core MMA (各ワープが自身の 16 出力行を FP32 累算)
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
// GPU Kernel 2A-V2: 128B Full-Coalesced `TileK=128` + FP16 LUT + Deterministic Split-K MXFP8 WMMA
//   - 前提条件: `in_dim % 128 == 0`, `out_dim % 16 == 0`, `2 <= t_cnt <= 16`。
//   - 1 行 128 B = `8 lanes x uint4(16B)` で L2/HBM2 128B キャッシュラインを 100% 消費し、
//     4 パス分の `uint4` + `s_e8m0` を先行発行してメモリレベル並列性 (MLP) を最大化する。
//   - 512 B の `__shared__ half s_fp8_h[256]` + `half2 __hmul2` 展開により復号 ALU 連鎖を大幅削減し、
//     動的 E8M0 指数シフト (`target=132`) により極小スケール (`s_e8m0=98..108`) でも cos>=0.999999 を維持。
//   - `s_w` (17.4 KB) と `s_out` (4.0 KB) を POD `uint32_t` バッファで安全共有し SMEM を 22.3 KB/CTA
//     に抑え、96 KB SMEM へ 4 CTA/SM 同時常駐 + Split-K 高オキュパンシを達成する。
// ============================================================================
__global__ __launch_bounds__(kWmmaCtaThreads, 4)
void kimi_mxfp8_wmma_tile128_splitk_kernel(
    const float* __restrict__ x_in,       // [n_tok, in_dim]
    const uint8_t* __restrict__ w_fp8,    // [out_dim, in_dim] (VRAM 常駐)
    const uint8_t* __restrict__ s_e8m0,   // [out_dim, in_dim / 32] (VRAM 常駐)
    float* __restrict__ y_out,            // [n_tok, out_dim] (split_k==1) or [split_k, t_cnt, out_dim] (split_k>1)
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

    // 128 threads x 2 要素 = 256 要素の FP8->FP16 厳密 LUT を CTA 開始時に 1 回だけ構築
    s_fp8_h[threadIdx.x]       = __float2half_rn(decode_fp8_e4m3fn_fast(static_cast<uint8_t>(threadIdx.x)));
    s_fp8_h[threadIdx.x + 128] = __float2half_rn(decode_fp8_e4m3fn_fast(static_cast<uint8_t>(threadIdx.x + 128)));
    __syncthreads();

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int cta_row_base = blockIdx.x * kWmmaTileN64;
    const int warp_row_base = cta_row_base + wid * kWmmaN;
    const int t_cnt = min(kWmmaM, n_tok - tok_offset);
    const int32_t n_blocks = in_dim >> 5;  // in_dim / 32

    const int32_t total_k_tiles = in_dim / kWmmaTileK128;
    const int32_t sk = static_cast<int32_t>(blockIdx.y);
    const int32_t tiles_per_split = (total_k_tiles + split_k - 1) / split_k;
    const int32_t kt_beg = sk * tiles_per_split;
    const int32_t kt_end = min(total_k_tiles, kt_beg + tiles_per_split);

    wmma::fragment<wmma::accumulator, kWmmaM, kWmmaN, kWmmaK, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    // s_x[16][128] 完全 128B コアレス協調ロード: 8 連続レーン x 4 ステップ = 4 本の 128B 転送/行
    const int x_row = threadIdx.x >> 3;        // 0..15
    const int x_c0  = (threadIdx.x & 7) << 2;  // 0, 4, ..., 28

    // s_w[64][128] 100% 128B コアレスロード: 1 ワープ 32 レーン = 4 行 x 8 レーン (各レーン uint4=16B) x 4 パス = 16 行/ワープ
    const int r_sub   = lane >> 3;             // 0..3
    const int c_vec   = lane & 7;              // 0..7
    const int c_byte  = c_vec << 4;            // 0, 16, ..., 112
    const int blk_sub = c_vec >> 1;            // 0..3 (各レーンの 16 B は単一 32-elem ブロックに厳密収容)

    for (int32_t kt = kt_beg; kt < kt_end; ++kt) {
        const int32_t k_tile = kt * kWmmaTileK128;
        // 1) Coalesced X[t_cnt, 128] -> s_x[16][136]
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

        // 2) Coalesced MXFP8 [16 rows x 128 B] ロード + ワープ単位動的 E8M0 シフト + FP16 LUT half2 展開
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

            // 4 本の独立 128B キャッシュライン読込を先行発行 (MLP 4x)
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

        // 3) 8 連続 WMMA 16x16x16 (128 K まとめて 1 回だけ FP32 再スケーリング -> オーバーヘッド半減!)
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

// ============================================================================
// GPU Kernel 1D (GB10 Option A): 128B Full-Coalesced SMEM-Dequant FP16
//   `WMMA 16x16x16` INT8-g128 Linear + Deterministic Split-K (`sm_70`/`sm_86`/`sm_121a`)
//   - 前提条件: `in_dim % 128 == 0`, `out_dim % 16 == 0`, `2 <= t_cnt <= 16`。
//   - 1 行 128 B = `8 lanes x uint4(16B)` で 128B キャッシュラインを 100% 消費し、
//     4 行分を先行発行 (4x MLP) して LPDDR5X / HBM2 帯域を最大化する。
//   - `s_i8_h[256]` (512 B) + `half2 __hmul2` 展開により復号 ALU を削減し、
//     `rel_s = s_f32[r, g] / row_max_f32[r]` (常に [0, 1]) でアンダーフローゼロを維持する。
//   - SMEM 22.5 KiB/CTA で 4 CTA/SM 高占有率を達成する。
// ============================================================================
__global__ __launch_bounds__(kWmmaCtaThreads, 4)
void kimi_int8_g128_wmma_splitk_kernel(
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
    __shared__ alignas(16) half     s_i8_h[256];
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

    // 128 threads x 2 要素 = 256 通りの int8 (-128..127) -> 厳密 FP16 LUT を CTA 開始時に 1 回構築
    s_i8_h[tid]       = __float2half_rn(static_cast<float>(static_cast<int8_t>(tid)));
    s_i8_h[tid + 128] = __float2half_rn(static_cast<float>(static_cast<int8_t>(tid + 128)));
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

    // s_x[16][128] 128B コアレスロード (余剰行 t_cnt..15 はループ前に 1 回だけゼロ初期化)
    const int x_row = tid >> 3;        // 0..15
    const int x_c0  = (tid & 7) << 2;  // 0, 4, ..., 28
    if (x_row >= t_cnt) {
        const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            half2* sx2 = reinterpret_cast<half2*>(&s_x[x_row][step * 32 + x_c0]);
            sx2[0] = z2;
            sx2[1] = z2;
        }
    }

    // s_w[64][128] 100% 128B コアレスロード: 1 ワープ 32 レーン = 4 行 x 8 レーン (uint4=16B) x 4 パス
    const int r_sub  = lane >> 3;   // 0..3
    const int c_vec  = lane & 7;    // 0..7
    const int c_byte = c_vec << 4;  // 0, 16, ..., 112
    const int r0_loc = wid * kWmmaN + r_sub;
    const int r1_loc = r0_loc + 4;
    const int r2_loc = r0_loc + 8;
    const int r3_loc = r0_loc + 12;
    const int r0_g   = cta_row_base + r0_loc;
    const int r1_g   = cta_row_base + r1_loc;
    const int r2_g   = cta_row_base + r2_loc;
    const int r3_g   = cta_row_base + r3_loc;
    const bool r0_v  = (r0_g < out_dim);
    const bool r1_v  = (r1_g < out_dim);
    const bool r2_v  = (r2_g < out_dim);
    const bool r3_v  = (r3_g < out_dim);
    const float inv0 = s_inv_row_max[r0_loc];
    const float inv1 = s_inv_row_max[r1_loc];
    const float inv2 = s_inv_row_max[r2_loc];
    const float inv3 = s_inv_row_max[r3_loc];

    for (int32_t g = g_beg; g < g_end; ++g) {
        const int32_t k_off = g * kWmmaTileK128;

        if (x_row < t_cnt) {
            const float* x_base = x_in + static_cast<size_t>(tok_offset + x_row) * static_cast<size_t>(in_dim) + k_off;
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int col = step * 32 + x_c0;
                const float4 xv = __ldg(reinterpret_cast<const float4*>(x_base + col));
                half2* sx2 = reinterpret_cast<half2*>(&s_x[x_row][col]);
                sx2[0] = __floats2half2_rn(xv.x, xv.y);
                sx2[1] = __floats2half2_rn(xv.z, xv.w);
            }
        }

        const size_t stride_in = static_cast<size_t>(in_dim);
        const size_t stride_sg = static_cast<size_t>(n_groups);
        const size_t w_off = static_cast<size_t>(k_off + c_byte);
        const uint4 p0 = r0_v ? __ldg(reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(r0_g) * stride_in + w_off)) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 p1 = r1_v ? __ldg(reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(r1_g) * stride_in + w_off)) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 p2 = r2_v ? __ldg(reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(r2_g) * stride_in + w_off)) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 p3 = r3_v ? __ldg(reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(r3_g) * stride_in + w_off)) : make_uint4(0u, 0u, 0u, 0u);
        const float rel0 = r0_v ? (__ldg(s_f32 + static_cast<size_t>(r0_g) * stride_sg + g) * inv0) : 0.0f;
        const float rel1 = r1_v ? (__ldg(s_f32 + static_cast<size_t>(r1_g) * stride_sg + g) * inv1) : 0.0f;
        const float rel2 = r2_v ? (__ldg(s_f32 + static_cast<size_t>(r2_g) * stride_sg + g) * inv2) : 0.0f;
        const float rel3 = r3_v ? (__ldg(s_f32 + static_cast<size_t>(r3_g) * stride_sg + g) * inv3) : 0.0f;

        auto unpack_16_i8_lut_half2 = [&](uint4 packed, float rel_s, half* dst_16) {
            const half2 sc2_h = __half2half2(__float2half_rn(rel_s));
            half2* dst2 = reinterpret_cast<half2*>(dst_16);
            const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t u = words[i];
                const half h0 = s_i8_h[(u >>  0) & 0xFFu];
                const half h1 = s_i8_h[(u >>  8) & 0xFFu];
                const half h2 = s_i8_h[(u >> 16) & 0xFFu];
                const half h3 = s_i8_h[(u >> 24) & 0xFFu];
                dst2[i * 2 + 0] = __hmul2(__halves2half2(h0, h1), sc2_h);
                dst2[i * 2 + 1] = __hmul2(__halves2half2(h2, h3), sc2_h);
            }
        };
        unpack_16_i8_lut_half2(p0, rel0, s_w + r0_loc * kWmmaSmemLdm128 + c_byte);
        unpack_16_i8_lut_half2(p1, rel1, s_w + r1_loc * kWmmaSmemLdm128 + c_byte);
        unpack_16_i8_lut_half2(p2, rel2, s_w + r2_loc * kWmmaSmemLdm128 + c_byte);
        unpack_16_i8_lut_half2(p3, rel3, s_w + r3_loc * kWmmaSmemLdm128 + c_byte);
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

// 2 ブロック (32 要素 = 16 B nibbles + 2 B FP8 scales) の NVFP4 を `s_fp4_pair[256]` + `s_fp8_h[256]`
// + `half2 __hmul2` で厳密展開するヘルパ。
// 妥当性根拠: FP4 E2M1 (2-bit 仮数, max 6.0) x FP8 E4M3fn (4-bit 仮数, min 2^-9, max 448.0) の積は
// 最小 2^-10 (> FP16 正規下限 2^-14)・最大 2688 (< FP16 上限 65504)・仮数 6-bit (< FP16 11-bit) のため
// 全組合せが FP16 で丸め誤差・アンダーフロー完全ゼロで表現できる。
__device__ __forceinline__ void unpack_32_nvfp4_lut_half2(
    uint4 packed,
    uint16_t sc_pair,
    bool valid,
    const half* __restrict__ s_fp8_h,
    const half2* __restrict__ s_fp4_pair,
    half* __restrict__ dst_32_halfs) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    half2* d2 = reinterpret_cast<half2*>(dst_32_halfs);
    if (!valid) {
        const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
        #pragma unroll
        for (int i = 0; i < 16; ++i) d2[i] = z2;
        return;
    }
    const half2 sc_a = __half2half2(s_fp8_h[sc_pair & 0xFFu]);
    const half2 sc_b = __half2half2(s_fp8_h[(sc_pair >> 8) & 0xFFu]);
    const uint32_t w0 = packed.x;
    const uint32_t w1 = packed.y;
    const uint32_t w2 = packed.z;
    const uint32_t w3 = packed.w;
    d2[ 0] = __hmul2(s_fp4_pair[(w0 >>  0) & 0xFFu], sc_a);
    d2[ 1] = __hmul2(s_fp4_pair[(w0 >>  8) & 0xFFu], sc_a);
    d2[ 2] = __hmul2(s_fp4_pair[(w0 >> 16) & 0xFFu], sc_a);
    d2[ 3] = __hmul2(s_fp4_pair[(w0 >> 24) & 0xFFu], sc_a);
    d2[ 4] = __hmul2(s_fp4_pair[(w1 >>  0) & 0xFFu], sc_a);
    d2[ 5] = __hmul2(s_fp4_pair[(w1 >>  8) & 0xFFu], sc_a);
    d2[ 6] = __hmul2(s_fp4_pair[(w1 >> 16) & 0xFFu], sc_a);
    d2[ 7] = __hmul2(s_fp4_pair[(w1 >> 24) & 0xFFu], sc_a);
    d2[ 8] = __hmul2(s_fp4_pair[(w2 >>  0) & 0xFFu], sc_b);
    d2[ 9] = __hmul2(s_fp4_pair[(w2 >>  8) & 0xFFu], sc_b);
    d2[10] = __hmul2(s_fp4_pair[(w2 >> 16) & 0xFFu], sc_b);
    d2[11] = __hmul2(s_fp4_pair[(w2 >> 24) & 0xFFu], sc_b);
    d2[12] = __hmul2(s_fp4_pair[(w3 >>  0) & 0xFFu], sc_b);
    d2[13] = __hmul2(s_fp4_pair[(w3 >>  8) & 0xFFu], sc_b);
    d2[14] = __hmul2(s_fp4_pair[(w3 >> 16) & 0xFFu], sc_b);
    d2[15] = __hmul2(s_fp4_pair[(w3 >> 24) & 0xFFu], sc_b);
#else
    (void)packed; (void)sc_pair; (void)valid; (void)s_fp8_h; (void)s_fp4_pair; (void)dst_32_halfs;
#endif
}

// ============================================================================
// GPU Kernel 1E-Fast (GB10 Option B): 128B Full-Coalesced `TileK=256` +
//   Software Prefetch + `half2` LUT `NVFP4 block-16` WMMA 16x16x16 + Split-K
//   - 前提条件: `in_dim % 256 == 0`, `out_dim % 16 == 0`, `2 <= t_cnt <= 16`。
//   - 8 連続レーン x `uint4` (16 B) = 128 B/行の完全 128B キャッシュライン読込を
//     4 行分先行発行 (4x MLP) し、次タイル `kt+1` のロードを 16 連続 WMMA 演算の
//     裏へソフトウェア先読みして LPDDR5X レイテンシを隠蔽する。
// ============================================================================
__global__ __launch_bounds__(kWmmaCtaThreads, 2)
void kimi_nvfp4_b16_wmma_tile256_splitk_kernel(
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
    __shared__ alignas(16) half2    s_fp4_pair[256];
    __shared__ alignas(16) half     s_fp8_h[256];
    __shared__ alignas(16) half     s_x[kWmmaM][kWmmaSmemLdm256];
    __shared__ alignas(16) uint32_t s_wu_raw[(kWmmaTileN64 * kWmmaSmemLdm256) / 2];
    half*  s_w   = reinterpret_cast<half*>(s_wu_raw);
    float* s_out = reinterpret_cast<float*>(s_wu_raw);

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    {
        const int i0 = tid;
        const int i1 = tid + 128;
        s_fp8_h[i0]    = __float2half_rn(decode_fp8_e4m3fn_fast(static_cast<uint8_t>(i0)));
        s_fp8_h[i1]    = __float2half_rn(decode_fp8_e4m3fn_fast(static_cast<uint8_t>(i1)));
        s_fp4_pair[i0] = __floats2half2_rn(kimi_v7::decode_nvfp4_e2m1(i0 & 15), kimi_v7::decode_nvfp4_e2m1((i0 >> 4) & 15));
        s_fp4_pair[i1] = __floats2half2_rn(kimi_v7::decode_nvfp4_e2m1(i1 & 15), kimi_v7::decode_nvfp4_e2m1((i1 >> 4) & 15));
    }
    __syncthreads();

    const int cta_row_base  = static_cast<int>(blockIdx.x) * kWmmaTileN64;
    const int warp_row_base = cta_row_base + wid * kWmmaN;
    const int sk            = static_cast<int>(blockIdx.y);
    const int t_cnt         = min(kWmmaM, n_tok - tok_offset);

    const int32_t nib_row    = in_dim >> 1;
    const int32_t n_blks_row = in_dim >> 4;
    const int32_t n_tiles256 = in_dim / kWmmaTileK256;
    const int32_t t_beg      = (sk * n_tiles256) / split_k;
    const int32_t t_end      = ((sk + 1) * n_tiles256) / split_k;

    wmma::fragment<wmma::accumulator, kWmmaM, kWmmaN, kWmmaK, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    const int x_row  = tid >> 3;
    const int x_c0   = (tid & 7) << 2;
    const int r_sub  = lane >> 3;
    const int c_vec  = lane & 7;
    const int c_nib  = c_vec << 4;  // 0..112 bytes (8 lanes = 128 B 連続!)
    const int c_elem = c_vec << 5;  // 0..224 halfs
    const int c_blk  = c_vec << 1;  // 0..14 FP8 scale blocks

    const int r0_loc = wid * kWmmaN + r_sub;
    const int r1_loc = r0_loc + 4;
    const int r2_loc = r0_loc + 8;
    const int r3_loc = r0_loc + 12;
    const int r0_g   = cta_row_base + r0_loc;
    const int r1_g   = cta_row_base + r1_loc;
    const int r2_g   = cta_row_base + r2_loc;
    const int r3_g   = cta_row_base + r3_loc;
    const bool r0_v  = (r0_g < out_dim);
    const bool r1_v  = (r1_g < out_dim);
    const bool r2_v  = (r2_g < out_dim);
    const bool r3_v  = (r3_g < out_dim);

    const uint8_t* w_base0 = w_nibbles + static_cast<size_t>(r0_v ? r0_g : 0) * static_cast<size_t>(nib_row) + c_nib;
    const uint8_t* w_base1 = w_nibbles + static_cast<size_t>(r1_v ? r1_g : 0) * static_cast<size_t>(nib_row) + c_nib;
    const uint8_t* w_base2 = w_nibbles + static_cast<size_t>(r2_v ? r2_g : 0) * static_cast<size_t>(nib_row) + c_nib;
    const uint8_t* w_base3 = w_nibbles + static_cast<size_t>(r3_v ? r3_g : 0) * static_cast<size_t>(nib_row) + c_nib;
    const uint8_t* s_base0 = sc_fp8    + static_cast<size_t>(r0_v ? r0_g : 0) * static_cast<size_t>(n_blks_row) + c_blk;
    const uint8_t* s_base1 = sc_fp8    + static_cast<size_t>(r1_v ? r1_g : 0) * static_cast<size_t>(n_blks_row) + c_blk;
    const uint8_t* s_base2 = sc_fp8    + static_cast<size_t>(r2_v ? r2_g : 0) * static_cast<size_t>(n_blks_row) + c_blk;
    const uint8_t* s_base3 = sc_fp8    + static_cast<size_t>(r3_v ? r3_g : 0) * static_cast<size_t>(n_blks_row) + c_blk;

    if (t_beg < t_end) {
        size_t n_off = static_cast<size_t>(t_beg) * 128ULL;
        size_t s_off = static_cast<size_t>(t_beg) * 16ULL;
        uint4 p0 = r0_v ? __ldg(reinterpret_cast<const uint4*>(w_base0 + n_off)) : make_uint4(0u, 0u, 0u, 0u);
        uint4 p1 = r1_v ? __ldg(reinterpret_cast<const uint4*>(w_base1 + n_off)) : make_uint4(0u, 0u, 0u, 0u);
        uint4 p2 = r2_v ? __ldg(reinterpret_cast<const uint4*>(w_base2 + n_off)) : make_uint4(0u, 0u, 0u, 0u);
        uint4 p3 = r3_v ? __ldg(reinterpret_cast<const uint4*>(w_base3 + n_off)) : make_uint4(0u, 0u, 0u, 0u);
        uint16_t s0 = r0_v ? __ldg(reinterpret_cast<const uint16_t*>(s_base0 + s_off)) : 0u;
        uint16_t s1 = r1_v ? __ldg(reinterpret_cast<const uint16_t*>(s_base1 + s_off)) : 0u;
        uint16_t s2 = r2_v ? __ldg(reinterpret_cast<const uint16_t*>(s_base2 + s_off)) : 0u;
        uint16_t s3 = r3_v ? __ldg(reinterpret_cast<const uint16_t*>(s_base3 + s_off)) : 0u;

        if (x_row >= t_cnt) {
            const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
            #pragma unroll
            for (int step = 0; step < 8; ++step) {
                half2* sx2 = reinterpret_cast<half2*>(&s_x[x_row][step * 32 + x_c0]);
                sx2[0] = z2;
                sx2[1] = z2;
            }
        }

        for (int32_t kt = t_beg; kt < t_end; ++kt) {
            const int32_t k_off = kt * kWmmaTileK256;
            if (x_row < t_cnt) {
                const float* xb = x_in + static_cast<size_t>(tok_offset + x_row) * static_cast<size_t>(in_dim) + k_off;
                #pragma unroll
                for (int step = 0; step < 8; ++step) {
                    const int col = step * 32 + x_c0;
                    const float4 xv = __ldg(reinterpret_cast<const float4*>(xb + col));
                    half2* sx2 = reinterpret_cast<half2*>(&s_x[x_row][col]);
                    sx2[0] = __floats2half2_rn(xv.x, xv.y);
                    sx2[1] = __floats2half2_rn(xv.z, xv.w);
                }
            }

            unpack_32_nvfp4_lut_half2(p0, s0, r0_v, s_fp8_h, s_fp4_pair, s_w + r0_loc * kWmmaSmemLdm256 + c_elem);
            unpack_32_nvfp4_lut_half2(p1, s1, r1_v, s_fp8_h, s_fp4_pair, s_w + r1_loc * kWmmaSmemLdm256 + c_elem);
            unpack_32_nvfp4_lut_half2(p2, s2, r2_v, s_fp8_h, s_fp4_pair, s_w + r2_loc * kWmmaSmemLdm256 + c_elem);
            unpack_32_nvfp4_lut_half2(p3, s3, r3_v, s_fp8_h, s_fp4_pair, s_w + r3_loc * kWmmaSmemLdm256 + c_elem);
            __syncthreads();

            // 次タイル (kt+1) の重み・スケールをレジスタへ先読み発行し、後続 16 連続 WMMA の裏で転送を進める
            if (kt + 1 < t_end) {
                n_off += 128ULL;
                s_off += 16ULL;
                p0 = r0_v ? __ldg(reinterpret_cast<const uint4*>(w_base0 + n_off)) : make_uint4(0u, 0u, 0u, 0u);
                p1 = r1_v ? __ldg(reinterpret_cast<const uint4*>(w_base1 + n_off)) : make_uint4(0u, 0u, 0u, 0u);
                p2 = r2_v ? __ldg(reinterpret_cast<const uint4*>(w_base2 + n_off)) : make_uint4(0u, 0u, 0u, 0u);
                p3 = r3_v ? __ldg(reinterpret_cast<const uint4*>(w_base3 + n_off)) : make_uint4(0u, 0u, 0u, 0u);
                s0 = r0_v ? __ldg(reinterpret_cast<const uint16_t*>(s_base0 + s_off)) : 0u;
                s1 = r1_v ? __ldg(reinterpret_cast<const uint16_t*>(s_base1 + s_off)) : 0u;
                s2 = r2_v ? __ldg(reinterpret_cast<const uint16_t*>(s_base2 + s_off)) : 0u;
                s3 = r3_v ? __ldg(reinterpret_cast<const uint16_t*>(s_base3 + s_off)) : 0u;
            }

            if (warp_row_base < out_dim) {
                wmma::fragment<wmma::matrix_a, kWmmaM, kWmmaN, kWmmaK, half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, kWmmaM, kWmmaN, kWmmaK, half, wmma::col_major> fb;
                #pragma unroll
                for (int kk = 0; kk < 16; ++kk) {
                    wmma::load_matrix_sync(fa, &s_x[0][kk * kWmmaK], kWmmaSmemLdm256);
                    wmma::load_matrix_sync(fb, s_w + (wid * kWmmaN) * kWmmaSmemLdm256 + kk * kWmmaK, kWmmaSmemLdm256);
                    wmma::mma_sync(acc, fa, fb, acc);
                }
            }
            __syncthreads();
        }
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

// ============================================================================
// GPU Kernel 1E (GB10 Option B Fallback): 64B Coalesced `TileK=128` + `half2` LUT
//   `NVFP4 block-16` WMMA 16x16x16 + Split-K (`in_dim % 128 == 0` 汎用経路)
//   - 前提条件: `in_dim % 128 == 0`, `out_dim % 16 == 0`, `2 <= t_cnt <= 16`。
//   - 4 連続レーン x `uint4` (16 B) = 64 B/行 (2 連続 32B セクタ) で 2 行先行発行。
// ============================================================================
__global__ __launch_bounds__(kWmmaCtaThreads, 4)
void kimi_nvfp4_b16_wmma_splitk_kernel(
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
    __shared__ alignas(16) half2    s_fp4_pair[256];
    __shared__ alignas(16) half     s_fp8_h[256];
    __shared__ alignas(16) half     s_x[kWmmaM][kWmmaSmemLdm128];
    __shared__ alignas(16) uint32_t s_wu_raw[(kWmmaTileN64 * kWmmaSmemLdm128) / 2];
    half*  s_w   = reinterpret_cast<half*>(s_wu_raw);
    float* s_out = reinterpret_cast<float*>(s_wu_raw);

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    {
        const int i0 = tid;
        const int i1 = tid + 128;
        s_fp8_h[i0]    = __float2half_rn(decode_fp8_e4m3fn_fast(static_cast<uint8_t>(i0)));
        s_fp8_h[i1]    = __float2half_rn(decode_fp8_e4m3fn_fast(static_cast<uint8_t>(i1)));
        s_fp4_pair[i0] = __floats2half2_rn(kimi_v7::decode_nvfp4_e2m1(i0 & 15), kimi_v7::decode_nvfp4_e2m1((i0 >> 4) & 15));
        s_fp4_pair[i1] = __floats2half2_rn(kimi_v7::decode_nvfp4_e2m1(i1 & 15), kimi_v7::decode_nvfp4_e2m1((i1 >> 4) & 15));
    }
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

    const int x_row  = tid >> 3;
    const int x_c0   = (tid & 7) << 2;
    if (x_row >= t_cnt) {
        const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            half2* sx2 = reinterpret_cast<half2*>(&s_x[x_row][step * 32 + x_c0]);
            sx2[0] = z2;
            sx2[1] = z2;
        }
    }

    const int r_sub  = lane >> 2;
    const int c_vec  = lane & 3;
    const int c_nib  = c_vec << 4;
    const int c_elem = c_vec << 5;
    const int c_blk  = c_vec << 1;

    const int r0_loc = wid * kWmmaN + r_sub;
    const int r1_loc = r0_loc + 8;
    const int r0_g   = cta_row_base + r0_loc;
    const int r1_g   = cta_row_base + r1_loc;
    const bool r0_v  = (r0_g < out_dim);
    const bool r1_v  = (r1_g < out_dim);
    const uint8_t* nib_r0 = w_nibbles + static_cast<size_t>(r0_v ? r0_g : 0) * static_cast<size_t>(nib_row) + c_nib;
    const uint8_t* nib_r1 = w_nibbles + static_cast<size_t>(r1_v ? r1_g : 0) * static_cast<size_t>(nib_row) + c_nib;
    const uint8_t* sc_r0  = sc_fp8    + static_cast<size_t>(r0_v ? r0_g : 0) * static_cast<size_t>(n_blks_row) + c_blk;
    const uint8_t* sc_r1  = sc_fp8    + static_cast<size_t>(r1_v ? r1_g : 0) * static_cast<size_t>(n_blks_row) + c_blk;

    for (int32_t kt = t_beg; kt < t_end; ++kt) {
        const int32_t k_off = kt * kWmmaTileK128;

        if (x_row < t_cnt) {
            const float* xb = x_in + static_cast<size_t>(tok_offset + x_row) * static_cast<size_t>(in_dim) + k_off;
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int col = step * 32 + x_c0;
                const float4 xv = __ldg(reinterpret_cast<const float4*>(xb + col));
                half2* sx2 = reinterpret_cast<half2*>(&s_x[x_row][col]);
                sx2[0] = __floats2half2_rn(xv.x, xv.y);
                sx2[1] = __floats2half2_rn(xv.z, xv.w);
            }
        }

        const uint4 p0 = r0_v ? __ldg(reinterpret_cast<const uint4*>(nib_r0 + (k_off >> 1))) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 p1 = r1_v ? __ldg(reinterpret_cast<const uint4*>(nib_r1 + (k_off >> 1))) : make_uint4(0u, 0u, 0u, 0u);
        const uint16_t s0 = r0_v ? __ldg(reinterpret_cast<const uint16_t*>(sc_r0 + (k_off >> 4))) : 0u;
        const uint16_t s1 = r1_v ? __ldg(reinterpret_cast<const uint16_t*>(sc_r1 + (k_off >> 4))) : 0u;

        unpack_32_nvfp4_lut_half2(p0, s0, r0_v, s_fp8_h, s_fp4_pair, s_w + r0_loc * kWmmaSmemLdm128 + c_elem);
        unpack_32_nvfp4_lut_half2(p1, s1, r1_v, s_fp8_h, s_fp4_pair, s_w + r1_loc * kWmmaSmemLdm128 + c_elem);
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

// GPU Kernel 1F (GB10 Option B SIMT): T=1 / 非 WMMA 時の NVFP4 block-16 常駐線形
template <int kTileT>
__global__ void kimi_nvfp4_b16_linear_kernel(
    const float* __restrict__ x_in,          // [n_tok, in_dim]
    const uint8_t* __restrict__ w_nibbles,   // [out_dim, in_dim / 2]
    const uint8_t* __restrict__ sc_fp8,      // [out_dim, in_dim / 16]
    const float* __restrict__ row_scale2,    // [out_dim]
    float* __restrict__ y_out,               // [n_tok, out_dim]
    int32_t n_tok,
    int32_t out_dim,
    int32_t in_dim,
    int32_t tok_offset) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int row  = static_cast<int>(blockIdx.x) * kLinearWarpsPerCta + wid;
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
        const uint2 p = valid ? __ldg(reinterpret_cast<const uint2*>(nib_r + blk * 8)) : make_uint2(0u, 0u);
        const float sc = valid ? decode_fp8_e4m3fn_fast(__ldg(sc_r + blk)) : 0.0f;
        const uint32_t words[2] = {p.x, p.y};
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
            for (int t = 0; t < t_cnt; ++t) {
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

    const float rs2 = __ldg(row_scale2 + row);
    for (int t = 0; t < t_cnt; ++t) {
        float s = acc[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
        if (lane == 0) {
            y_out[static_cast<size_t>(tok_offset + t) * static_cast<size_t>(out_dim) + row] = s * rs2;
        }
    }
}

// ============================================================================
// GPU Kernel 1F-Fast / 2B-Fast / 2-Fast / 1-Fast / 1C-Fast:
//   オプトイン T=1 高帯域 GEMV カーネル群 (`KIMI_V7_SPINE_FAST_GEMV=1`)
//   - 全 5 形式 (NVFP4-b16, INT8-g128, MXFP8, BF16, FP32) で以下を統一適用:
//     1) 256 threads/CTA (8 warps x 1 行/warp) + K ループ内 `__syncthreads()` 完全ゼロ
//        (T=1 活性 x_row <= 48 KiB は L1/L2 キャッシュに常駐するためワープ間同期不要)
//     2) NVFP4: `s_fp4_f2[256]` (2 KiB) + `s_fp8_sc[256]` (1 KiB) により 16 連 `__shfl_sync`
//        および分岐ビット復号を完全廃止しつつ 100% FP32 厳密精度を維持
//     3) MXFP8: `uint2` 256B コアレス読込 + `s_fp8_f32[256]` (1 KiB) により非コアレス stride-32B 解消
//     4) 全 5 形式で小 `out_dim` (`f_a_proj`, `b_proj`, `kv_a_proj`, `moe_gate` 等) へ決定論的 Split-K
//   - 同期不変条件: LUT 構築の単一 `__syncthreads()` は `if (row >= out_dim) return;` より前に置く。
// ============================================================================
__global__ __launch_bounds__(kFastGemvT1QThreadsPerCta, 4)
void kimi_nvfp4_b16_gemv_t1_fast_kernel(
    const float* __restrict__ x_in,          // [n_tok, in_dim]
    const uint8_t* __restrict__ w_nibbles,   // [out_dim, in_dim / 2] (in_dim % 32 == 0)
    const uint8_t* __restrict__ sc_fp8,      // [out_dim, in_dim / 16]
    const float* __restrict__ row_scale2,    // [out_dim]
    float* __restrict__ y_out,               // [n_tok, out_dim] (sk==1) or [split_k, out_dim] (sk>1)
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

    // 1 命令ワープ内レジスタ LUT (SMEM バンク競合 0・分岐復号 0) + 128B コアレス uint32_t + 2 行活性共有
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

        // 全 32 レーンが必ず __shfl_sync を実行する同期不変条件を厳守 (in_k 外は sc=0)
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
void kimi_int8_g128_gemv_t1_fast_kernel(
    const float* __restrict__ x_in,          // [n_tok, in_dim]
    const int8_t* __restrict__ w_i8,         // [out_dim, in_dim] (in_dim % 128 == 0)
    const float* __restrict__ s_f32,         // [out_dim, in_dim / 128]
    float* __restrict__ y_out,               // [n_tok, out_dim] (sk==1) or [split_k, out_dim] (sk>1)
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
        const float sc = s_row[g];
        const int32_t vec_idx = (g << 5) + lane;
        const char4 wq = w_row4[vec_idx];
        const float4 xv = x_v4[vec_idx];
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
void kimi_mxfp8_gemv_t1_fast_kernel(
    const float* __restrict__ x_in,          // [n_tok, in_dim]
    const uint8_t* __restrict__ w_fp8,       // [out_dim, in_dim] (in_dim % 32 == 0)
    const uint8_t* __restrict__ s_e8m0,      // [out_dim, in_dim / 32]
    float* __restrict__ y_out,               // [n_tok, out_dim] (sk==1) or [split_k, out_dim] (sk>1)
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
void kimi_bf16_gemv_t1_fast_kernel(
    const float* __restrict__ x_in,          // [n_tok, in_dim]
    const uint16_t* __restrict__ w_bf16,     // [out_dim, in_dim] (in_dim % 8 == 0)
    float* __restrict__ y_out,               // [n_tok, out_dim] (sk==1) or [split_k, out_dim] (sk>1)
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
            acc = fmaf(bf16_u16_to_f32(p.x & 0xFFFFu), x0.x, acc);
            acc = fmaf(bf16_u16_to_f32(p.x >> 16),     x0.y, acc);
            acc = fmaf(bf16_u16_to_f32(p.y & 0xFFFFu), x0.z, acc);
            acc = fmaf(bf16_u16_to_f32(p.y >> 16),     x0.w, acc);
            acc = fmaf(bf16_u16_to_f32(p.z & 0xFFFFu), x1.x, acc);
            acc = fmaf(bf16_u16_to_f32(p.z >> 16),     x1.y, acc);
            acc = fmaf(bf16_u16_to_f32(p.w & 0xFFFFu), x1.z, acc);
            acc = fmaf(bf16_u16_to_f32(p.w >> 16),     x1.w, acc);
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
void kimi_f32_gemv_t1_fast_kernel(
    const float* __restrict__ x_in,          // [n_tok, in_dim]
    const float* __restrict__ w_f32,         // [out_dim, in_dim] (in_dim % 4 == 0)
    float* __restrict__ y_out,               // [n_tok, out_dim] (sk==1) or [split_k, out_dim] (sk>1)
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

// ============================================================================
// GPU Kernel 2A: Coalesced SMEM-Dequant FP16 `WMMA 16x16x16` MXFP8 Linear
//   - 前提条件: `in_dim % 64 == 0`, `out_dim % 16 == 0`, `2 <= t_cnt <= 16`。
//   - 共有メモリ LUT (`s_fp8[256]`) を完全廃止し、レジスタ完結ビット復号 (`decode_fp8_e4m3fn_fast`)
//     + ワープ単位 E8M0 動的指数シフト (`warp_max_e -> target 132`) により、極小 E8M0 (`s_e8m0 < 114`)
//     から大スケールまで FP16 アンダーフロー／オーバーフローゼロで Tensor Core 演算する。
//   - 1 行 64 B = 4 x uint4 を 4 連続レーンで完全コアレス読込 (8 行/パス x 2 パス = 16 行/ワープ)。
// ============================================================================
__global__ __launch_bounds__(kWmmaCtaThreads, 4)
void kimi_mxfp8_wmma_linear_kernel(
    const float* __restrict__ x_in,       // [n_tok, in_dim]
    const uint8_t* __restrict__ w_fp8,    // [out_dim, in_dim] (VRAM 常駐)
    const uint8_t* __restrict__ s_e8m0,   // [out_dim, in_dim / 32] (VRAM 常駐)
    float* __restrict__ y_out,            // [n_tok, out_dim]
    int32_t n_tok,
    int32_t out_dim,
    int32_t in_dim,
    int32_t tok_offset) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    __shared__ alignas(16) half  s_x[kWmmaM][kWmmaSmemLdm64];
    __shared__ alignas(16) half  s_w[kWmmaTileN64][kWmmaSmemLdm64];
    __shared__ alignas(16) float s_out[kWmmaWarpsPerCta][kWmmaM * kWmmaN];

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int cta_row_base = blockIdx.x * kWmmaTileN64;
    const int warp_row_base = cta_row_base + wid * kWmmaN;
    const int t_cnt = min(kWmmaM, n_tok - tok_offset);
    const int32_t n_blocks = in_dim >> 5;  // in_dim / 32

    wmma::fragment<wmma::accumulator, kWmmaM, kWmmaN, kWmmaK, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    const int x_row = threadIdx.x >> 3;        // 0..15
    const int x_col = (threadIdx.x & 7) << 3;  // 0, 8, ..., 56

    // 1 ワープ 32 レーン = 8 行 x 4 レーン (各レーン 16 B = uint4, 同一 MXFP8 ブロックに収まる)
    const int r_in_warp = lane >> 2;           // 0..7
    const int c_vec = lane & 3;                // 0..3 (0,1 -> block 0; 2,3 -> block 1)
    const int c_byte = c_vec << 4;             // 0, 16, 32, 48
    const int blk_sub = c_vec >> 1;            // 0 or 1

    for (int32_t k_tile = 0; k_tile < in_dim; k_tile += kWmmaTileK64) {
        // 1) Coalesced X[t_cnt, 64] -> s_x[16][72]
        half2* sx2 = reinterpret_cast<half2*>(&s_x[x_row][x_col]);
        if (x_row < t_cnt) {
            const float* x_ptr = x_in + static_cast<size_t>(tok_offset + x_row) * static_cast<size_t>(in_dim) + k_tile + x_col;
            const float4 x0 = __ldg(reinterpret_cast<const float4*>(x_ptr + 0));
            const float4 x1 = __ldg(reinterpret_cast<const float4*>(x_ptr + 4));
            sx2[0] = __floats2half2_rn(x0.x, x0.y);
            sx2[1] = __floats2half2_rn(x0.z, x0.w);
            sx2[2] = __floats2half2_rn(x1.x, x1.y);
            sx2[3] = __floats2half2_rn(x1.z, x1.w);
        } else {
            const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
            sx2[0] = z2; sx2[1] = z2; sx2[2] = z2; sx2[3] = z2;
        }

        // 2) Coalesced MXFP8 [16 rows x 64 B] ロード + ワープ単位動的 E8M0 スケーリング展開
        float inv_scale = 1.0f;
        uint32_t e_max = 0u;
        if (warp_row_base < out_dim) {
            const int32_t blk_g = (k_tile >> 5) + blk_sub;
            const int r0_loc = wid * kWmmaN + r_in_warp;
            const int r1_loc = r0_loc + 8;
            const int r0_g = cta_row_base + r0_loc;
            const int r1_g = cta_row_base + r1_loc;

            const uint4 p0 = __ldg(reinterpret_cast<const uint4*>(
                w_fp8 + static_cast<size_t>(r0_g) * static_cast<size_t>(in_dim) + k_tile + c_byte));
            const uint4 p1 = __ldg(reinterpret_cast<const uint4*>(
                w_fp8 + static_cast<size_t>(r1_g) * static_cast<size_t>(in_dim) + k_tile + c_byte));
            const uint8_t sb0 = __ldg(s_e8m0 + static_cast<size_t>(r0_g) * static_cast<size_t>(n_blocks) + blk_g);
            const uint8_t sb1 = __ldg(s_e8m0 + static_cast<size_t>(r1_g) * static_cast<size_t>(n_blocks) + blk_g);

            const uint32_t e0 = (sb0 == 255u) ? 0u : static_cast<uint32_t>(sb0);
            const uint32_t e1 = (sb1 == 255u) ? 0u : static_cast<uint32_t>(sb1);
            e_max = max(e0, e1);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                e_max = max(e_max, __shfl_xor_sync(0xFFFFFFFFu, e_max, off));
            }

            if (e_max == 0u) {
                half2* d0 = reinterpret_cast<half2*>(&s_w[r0_loc][c_byte]);
                half2* d1 = reinterpret_cast<half2*>(&s_w[r1_loc][c_byte]);
                const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    d0[i] = z2;
                    d1[i] = z2;
                }
            } else {
                int32_t shift = kWmmaMxfp8TargetExp - static_cast<int32_t>(e_max);
                if (shift >  kWmmaMxfp8ShiftClamp) shift =  kWmmaMxfp8ShiftClamp;
                if (shift < -kWmmaMxfp8ShiftClamp) shift = -kWmmaMxfp8ShiftClamp;
                const float sc0 = decode_e8m0_scaled_fast(sb0, shift);
                const float sc1 = decode_e8m0_scaled_fast(sb1, shift);
                inv_scale = __uint_as_float(static_cast<uint32_t>(127 - shift) << 23);
                unpack_16_fp8_to_smem_half2(p0, sc0, &s_w[r0_loc][c_byte]);
                unpack_16_fp8_to_smem_half2(p1, sc1, &s_w[r1_loc][c_byte]);
            }
        }
        __syncthreads();

        // 3) 4 連続 WMMA 16x16x16 -> inv_scale を FP32 側で乗算して本累算器 acc へ厳密合算
        if (warp_row_base < out_dim && e_max != 0u) {
            wmma::fragment<wmma::accumulator, kWmmaM, kWmmaN, kWmmaK, float> tmp_acc;
            wmma::fill_fragment(tmp_acc, 0.0f);
            wmma::fragment<wmma::matrix_a, kWmmaM, kWmmaN, kWmmaK, half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, kWmmaM, kWmmaN, kWmmaK, half, wmma::col_major> fb;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wmma::load_matrix_sync(fa, &s_x[0][kk * kWmmaK], kWmmaSmemLdm64);
                wmma::load_matrix_sync(fb, &s_w[wid * kWmmaN][kk * kWmmaK], kWmmaSmemLdm64);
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
        wmma::store_matrix_sync(&s_out[wid][0], acc, kWmmaN, wmma::mem_row_major);
        __syncwarp();
        const int total_out = t_cnt * kWmmaN;
        for (int i = lane; i < total_out; i += 32) {
            const int t = i >> 4;
            const int c = i & 15;
            y_out[static_cast<size_t>(tok_offset + t) * static_cast<size_t>(out_dim) + (warp_row_base + c)] = s_out[wid][i];
        }
    }
#endif
}

// ============================================================================
// GPU Kernel 2: Fused MXFP8 (F8_E4M3 + block-32 E8M0) Linear
//   - 1 warp = 1 出力行 r、1 lane = 32 要素ブロック (2 x uint4 連続読込)。
//   - FP8 LUT (1 KiB 共有メモリ) + 1 サイクル E8M0 シフト復号。
// ============================================================================
template <int kTileT>
__global__ void kimi_mxfp8_linear_kernel(
    const float* __restrict__ x_in,          // [n_tok, in_dim]
    const uint8_t* __restrict__ w_fp8,       // [chunk_out_dim, in_dim]
    const uint8_t* __restrict__ s_e8m0,      // [chunk_out_dim, in_dim / 32]
    float* __restrict__ y_out,               // [n_tok, full_out_dim]
    int32_t n_tok,
    int32_t chunk_out_dim,
    int32_t full_out_dim,
    int32_t row_offset,
    int32_t in_dim,
    int32_t tok_offset) {
    __shared__ float s_fp8[256];
    if (threadIdx.x < 256) {
        s_fp8[threadIdx.x] = decode_fp8_e4m3fn(static_cast<uint8_t>(threadIdx.x));
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp_in_cta = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp_in_cta;
    if (row >= chunk_out_dim) return;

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
                y_out[static_cast<size_t>(tok_offset + t) * full_out_dim + (row_offset + row)] = s;
            }
        }
    }
}

// ============================================================================
// GPU Kernel 2C: DSA Absorbed MLA `kv_b_proj` Batched-Head BF16 Kernels
//   - `kv_b_proj.weight` (`[96, 256, 512]` BF16 = 24 MiB) を CPU FP32 展開せず
//     1 スロット (32 MiB) へ直接 DMA し、24 層 DSA の `q_abs` および `v_out` を
//     GPU 上で計算する (CPU NumPy 50 MB 展開＋逐次 matmul の 50〜80 ms/層を削減)。
// ============================================================================
template <int kTileT>
__global__ void kimi_dsa_kvb_qabs_kernel(
    const float* __restrict__ q_nope,        // [cur_t, 96, 128]
    const uint16_t* __restrict__ kv_b_bf16,  // [96, 256, 512] (前半 128 行 = k_b)
    float* __restrict__ q_abs_out,           // [cur_t, 96, 512]
    int32_t cur_t,
    int32_t tok_offset) {
    __shared__ float s_q[kTileT][128];
    const int h = blockIdx.y;                // 0..95
    const int c = blockIdx.x * 128 + threadIdx.x; // 0..511 (128 連続コアレス読込)
    const int t_cnt = min(kTileT, cur_t - tok_offset);

    #pragma unroll
    for (int t = 0; t < kTileT; ++t) {
        if (t < t_cnt) {
            s_q[t][threadIdx.x] = q_nope[(static_cast<size_t>(tok_offset + t) * kNumHeads + h) * 128 + threadIdx.x];
        }
    }
    __syncthreads();

    float acc[kTileT];
    #pragma unroll
    for (int t = 0; t < kTileT; ++t) acc[t] = 0.0f;

    const uint16_t* kb_head = kv_b_bf16 + static_cast<size_t>(h) * 256 * kMlaKvLoraRank;
    for (int d = 0; d < 128; ++d) {
        const float w = bf16_u16_to_f32(kb_head[static_cast<size_t>(d) * kMlaKvLoraRank + c]);
        #pragma unroll
        for (int t = 0; t < kTileT; ++t) {
            if (t < t_cnt) acc[t] = fmaf(s_q[t][d], w, acc[t]);
        }
    }

    #pragma unroll
    for (int t = 0; t < kTileT; ++t) {
        if (t < t_cnt) {
            q_abs_out[(static_cast<size_t>(tok_offset + t) * kNumHeads + h) * kMlaKvLoraRank + c] = acc[t];
        }
    }
}

template <int kTileT>
__global__ void kimi_dsa_kvb_vout_kernel(
    const float* __restrict__ ctx_lat,       // [cur_t, 96, 512]
    const uint16_t* __restrict__ kv_b_bf16,  // [96, 256, 512] (後半 128 行 = v_b)
    float* __restrict__ v_out,               // [cur_t, 96, 128]
    int32_t cur_t,
    int32_t tok_offset) {
    const int lane = threadIdx.x & 31;
    const int warp_in_cta = threadIdx.x >> 5;
    const int d = blockIdx.x * 8 + warp_in_cta; // 0..127
    const int h = blockIdx.y;                   // 0..95
    if (d >= 128) return;

    const int t_cnt = min(kTileT, cur_t - tok_offset);
    float acc[kTileT];
    #pragma unroll
    for (int t = 0; t < kTileT; ++t) acc[t] = 0.0f;

    const uint16_t* vb_row = kv_b_bf16 + (static_cast<size_t>(h) * 256 + (128 + d)) * kMlaKvLoraRank;
    const uint4* w_v4 = reinterpret_cast<const uint4*>(vb_row);
    // 512 要素 = 64 個の uint4 (各 lane が 2 回処理)
    for (int v = lane; v < 64; v += 32) {
        const uint4 wpack = w_v4[v];
        const float w0 = bf16_u16_to_f32(wpack.x & 0xFFFFu);
        const float w1 = bf16_u16_to_f32(wpack.x >> 16);
        const float w2 = bf16_u16_to_f32(wpack.y & 0xFFFFu);
        const float w3 = bf16_u16_to_f32(wpack.y >> 16);
        const float w4 = bf16_u16_to_f32(wpack.z & 0xFFFFu);
        const float w5 = bf16_u16_to_f32(wpack.z >> 16);
        const float w6 = bf16_u16_to_f32(wpack.w & 0xFFFFu);
        const float w7 = bf16_u16_to_f32(wpack.w >> 16);
        const int col = v << 3;
        #pragma unroll
        for (int t = 0; t < kTileT; ++t) {
            if (t < t_cnt) {
                const float* xt = ctx_lat + (static_cast<size_t>(tok_offset + t) * kNumHeads + h) * kMlaKvLoraRank + col;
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
                v_out[(static_cast<size_t>(tok_offset + t) * kNumHeads + h) * 128 + d] = s;
            }
        }
    }
}

// ============================================================================
// GPU Kernel 3A: GPU-Resident KDA Incremental Causal Conv1d + SiLU + L2-Norm
//   - Grid = dim3(96 heads, 3 streams [q, k, v]), Block = 128 threads (head_dim).
//   - 全 36,864 チャネルを完全並列処理し、CPU 単スレッド `apply_kda_conv1d_silu_l2`
//     (30.5M 回 `std::expf` + `memmove`) を ~15 us の 1 GPU カーネルへ置換する。
//   - インプレース安全不変条件: 各スレッド `(h, d)` は自身のチャネル `c = h*128 + d`
//     のみ読み書きし、時刻 `t` の入力 `raw_in` を読んだ後に同位置へ書き戻す。
//     `do_l2_norm` (q/k) のみ 128 スレッド共有メモリ縮約 (`s_red`) でヘッド内 L2 正規化。
// ============================================================================
__global__ void kimi_kda_conv1d_silu_l2_kernel(
    float* __restrict__ q_io,          // [n_tok, 12288] (入力: q_raw, 出力: q_norm)
    float* __restrict__ k_io,          // [n_tok, 12288] (入力: k_raw, 出力: k_norm)
    float* __restrict__ v_io,          // [n_tok, 12288] (入力: v_raw, 出力: v_act)
    const float* __restrict__ conv_w,  // [3, 12288, 4] (q/k/v 各 4 タップ重み)
    float* __restrict__ conv_state,    // [3, 3, 12288] (in-place 状態シフト更新)
    int32_t n_tok) {
    __shared__ float s_red[kKdaHeadDim];

    const int h = blockIdx.x;          // 0..95
    const int stream_id = blockIdx.y;  // 0=q, 1=k, 2=v
    const int d = threadIdx.x;         // 0..127
    const int c = h * kKdaHeadDim + d;
    const bool do_l2_norm = (stream_id < 2);

    float* io_buf = (stream_id == 0) ? q_io : ((stream_id == 1) ? k_io : v_io);
    const float4 w4 = *reinterpret_cast<const float4*>(
        conv_w + (static_cast<size_t>(stream_id) * kKdaInnerDim + static_cast<size_t>(c)) * kKdaConvKernel);
    float* st_base = conv_state + static_cast<size_t>(stream_id) * kKdaConvElemsPerStream;

    float s0 = st_base[0 * kKdaInnerDim + c];
    float s1 = st_base[1 * kKdaInnerDim + c];
    float s2 = st_base[2 * kKdaInnerDim + c];

    for (int t = 0; t < n_tok; ++t) {
        const size_t idx = static_cast<size_t>(t) * kKdaInnerDim + static_cast<size_t>(c);
        const float x_cur = io_buf[idx];
        const float v = fmaf(s0, w4.x, fmaf(s1, w4.y, fmaf(s2, w4.z, x_cur * w4.w)));
        const float vc = fminf(fmaxf(v, -kSigmoidClipVal), kSigmoidClipVal);
        float out_v = v * (1.0f / (1.0f + expf(-vc)));

        // レジスタ内シフト (ホスト memmove 完全廃止)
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

    st_base[0 * kKdaInnerDim + c] = s0;
    st_base[1 * kKdaInnerDim + c] = s1;
    st_base[2 * kKdaInnerDim + c] = s2;
}

// ============================================================================
// GPU Kernel 3: Register-Resident KDA Gated Delta Rule Recurrence + RMSNorm(o_norm) * Sigmoid(g2)
//   - Grid = (96 heads), Block = 512 threads = 4 k-slices (32 rows/slice) x 128 v-lanes.
//   - 妥当性・最適化根拠:
//     従来 (128 threads) は各トークン毎に 6 MiB の `state_s` を 2 読 2 書 (24 MiB/tok/層,
//     69 層 B=16 で 26.5 GB!) していた。k 軸を 4 スライス分割して各スレッドが 32 floats
//     のみレジスタ常駐 (`reg_s[32]`) することで、`n_tok` に関わらず `state_s` を
//     1 回読・1 回書 (12 MiB/層, 69 層計 0.83 GB) へ 16x〜32x 削減する。
//   - 同期不変条件: 全 `__syncthreads()` は 512 スレッド全員が条件分岐外で必ず到達する。
// ============================================================================
__global__ __launch_bounds__(kKdaDeltaBlockThreads, 1)
void kimi_kda_delta_recurrence_kernel(
    const float* __restrict__ q_in,      // [n_tok, 96, 128] (conv+silu+l2norm 済)
    const float* __restrict__ k_in,      // [n_tok, 96, 128] (conv+silu+l2norm 済)
    const float* __restrict__ v_in,      // [n_tok, 96, 128] (conv+silu 済)
    const float* __restrict__ g1_in,     // [n_tok, 96, 128]
    const float* __restrict__ beta_in,   // [n_tok, 96]
    const float* __restrict__ o_norm_w,  // [128]
    const float* __restrict__ g2_in,     // [n_tok, 96, 128]
    float* __restrict__ state_s,         // [96, 128, 128] (in-place 更新)
    float* __restrict__ out_gated,       // [n_tok, 96, 128]
    int32_t n_tok) {
    __shared__ float s_q[kKdaHeadDim];
    __shared__ float s_k[kKdaHeadDim];
    __shared__ float s_decay[kKdaHeadDim];
    __shared__ float s_part[kKdaDeltaKSlices][kKdaHeadDim];
    __shared__ float s_delta[kKdaHeadDim];
    __shared__ float s_norm_red[kKdaHeadDim];

    const int h      = static_cast<int>(blockIdx.x);        // 0..95
    const int v      = static_cast<int>(threadIdx.x) & 127; // 0..127
    const int ks     = static_cast<int>(threadIdx.x) >> 7;  // 0..3
    const int k_base = ks * kKdaDeltaElemsPerSlice;         // 0, 32, 64, 96
    const float q_scale = 1.0f / sqrtf(static_cast<float>(kKdaHeadDim));
    float* s_head = state_s + static_cast<size_t>(h) * kKdaHeadDim * kKdaHeadDim;

    float reg_s[kKdaDeltaElemsPerSlice];
    #pragma unroll
    for (int i = 0; i < kKdaDeltaElemsPerSlice; ++i) {
        reg_s[i] = s_head[(k_base + i) * kKdaHeadDim + v];
    }

    for (int t = 0; t < n_tok; ++t) {
        const size_t hv_off = (static_cast<size_t>(t) * kNumHeads + h) * kKdaHeadDim + v;
        if (ks == 0) {
            s_q[v] = q_in[hv_off] * q_scale;
            s_k[v] = k_in[hv_off];
            s_decay[v] = expf(g1_in[hv_off]);
        }
        __syncthreads();

        // 1) Decay S and partial kv_pred[ks, v] = sum_{k in slice} (S[k, v] * decay[k]) * k[k]
        float kv_p = 0.0f;
        #pragma unroll
        for (int i = 0; i < kKdaDeltaElemsPerSlice; ++i) {
            const float sv = reg_s[i] * s_decay[k_base + i];
            reg_s[i] = sv;
            kv_p = fmaf(sv, s_k[k_base + i], kv_p);
        }
        s_part[ks][v] = kv_p;
        __syncthreads();

        if (ks == 0) {
            const float kv_pred = s_part[0][v] + s_part[1][v] + s_part[2][v] + s_part[3][v];
            const float bt = beta_in[static_cast<size_t>(t) * kNumHeads + h];
            s_delta[v] = bt * (v_in[hv_off] - kv_pred);
        }
        __syncthreads();

        // 2) Rank-1 update S[k, v] += k[k] * delta_v and partial readout out[ks, v]
        const float delta_v = s_delta[v];
        float out_p = 0.0f;
        #pragma unroll
        for (int i = 0; i < kKdaDeltaElemsPerSlice; ++i) {
            const float sn = fmaf(s_k[k_base + i], delta_v, reg_s[i]);
            reg_s[i] = sn;
            out_p = fmaf(sn, s_q[k_base + i], out_p);
        }
        s_part[ks][v] = out_p;
        __syncthreads();

        // 3) Per-head RMSNorm(o_norm_w) * sigmoid(g2) (全 512 スレッド同一バリア到達)
        if (ks == 0) {
            const float out_v = s_part[0][v] + s_part[1][v] + s_part[2][v] + s_part[3][v];
            s_norm_red[v] = out_v * out_v;
            s_delta[v] = out_v;
        }
        __syncthreads();
        for (int stride = 64; stride > 0; stride >>= 1) {
            if (ks == 0 && v < stride) s_norm_red[v] += s_norm_red[v + stride];
            __syncthreads();
        }
        if (ks == 0) {
            const float inv_rms = rsqrtf(s_norm_red[0] * (1.0f / static_cast<float>(kKdaHeadDim)) + kRmsNormEps);
            const float g2v = g2_in[hv_off];
            const float sig_g2 = 1.0f / (1.0f + expf(-fminf(fmaxf(g2v, -40.0f), 40.0f)));
            out_gated[hv_off] = (s_delta[v] * inv_rms * o_norm_w[v]) * sig_g2;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < kKdaDeltaElemsPerSlice; ++i) {
        s_head[(k_base + i) * kKdaHeadDim + v] = reg_s[i];
    }
}

// 値渡し POD: KDA Adaptive Tree 用親ノード配列・DFS 命令テープ・退避ポインタ配列
// 所有権: 値渡し POD はカーネル引数スタック上で完結し、`spill_ptrs` は
// `KimiV7FastEngine::d_kda_tree_branch_s` が所有する既存 VRAM を参照するのみ。
struct KdaTreeParentPod {
    int32_t parent_idx[kKimiTreeMaxNodes];
};

struct KdaTreeDfsTape {
    int32_t n_ops;
    uint8_t op[kKdaTreeMaxTapeOps];
    uint8_t arg[kKdaTreeMaxTapeOps];
};

struct KdaTreeSpillPtrs {
    float* ptrs[kKdaTreeMaxSpillSlots];
};

// ============================================================================
// GPU Kernel 3B: Single-Launch Fused KDA Adaptive Tree Conv1d + SiLU + L2-Norm
//   - Grid = dim3(96 heads, 3 streams [q, k, v]), Block = 128 threads.
//   - 不変条件: `src_*` (`h_q/h_k/h_v`) および `conv_state` は完全読み取り専用で書き換えず、
//     後続の `commit_tree_path` が生履歴から勝者経路を再適用できる契約を維持する。
//   - 16 ノード全分の Conv1d を 1 カーネル起動で完了し、分岐毎の `gather`/`conv_work` 複製を廃止。
// ============================================================================
__global__ void kimi_kda_conv1d_tree_kernel(
    const float* __restrict__ q_raw,       // [n_nodes, 12288] (read-only)
    const float* __restrict__ k_raw,       // [n_nodes, 12288] (read-only)
    const float* __restrict__ v_raw,       // [n_nodes, 12288] (read-only)
    const float* __restrict__ conv_w,      // [3, 12288, 4]
    const float* __restrict__ conv_state,  // [3, 3, 12288] (read-only)
    float* __restrict__ q_out,             // [n_nodes, 12288]
    float* __restrict__ k_out,             // [n_nodes, 12288]
    float* __restrict__ v_out,             // [n_nodes, 12288]
    KdaTreeParentPod parents,
    int32_t n_nodes) {
    __shared__ float s_red[kKdaHeadDim];

    const int h         = static_cast<int>(blockIdx.x);
    const int stream_id = static_cast<int>(blockIdx.y);  // 0=q, 1=k, 2=v
    const int d         = static_cast<int>(threadIdx.x);
    const int c         = h * kKdaHeadDim + d;
    const bool do_l2    = (stream_id < 2);

    const float* src_buf = (stream_id == 0) ? q_raw : ((stream_id == 1) ? k_raw : v_raw);
    float*       dst_buf = (stream_id == 0) ? q_out : ((stream_id == 1) ? k_out : v_out);
    const float4 w4 = *reinterpret_cast<const float4*>(
        conv_w + (static_cast<size_t>(stream_id) * kKdaInnerDim + static_cast<size_t>(c)) * kKdaConvKernel);
    const float* st_base = conv_state + static_cast<size_t>(stream_id) * kKdaConvElemsPerStream;

    const float s0 = st_base[0 * kKdaInnerDim + c];
    const float s1 = st_base[1 * kKdaInnerDim + c];
    const float s2 = st_base[2 * kKdaInnerDim + c];

    float raw_vals[kKimiTreeMaxNodes];
    for (int i = 0; i < n_nodes; ++i) {
        raw_vals[i] = src_buf[static_cast<size_t>(i) * kKdaInnerDim + static_cast<size_t>(c)];
    }

    for (int i = 0; i < n_nodes; ++i) {
        const int p1 = parents.parent_idx[i];
        const int p2 = (p1 >= 0) ? parents.parent_idx[p1] : -1;
        const int p3 = (p2 >= 0) ? parents.parent_idx[p2] : -1;
        float t0 = s0, t1 = s1, t2 = s2;
        if (p1 >= 0) {
            if (p2 < 0) {
                t0 = s1;
                t1 = s2;
                t2 = raw_vals[p1];
            } else if (p3 < 0) {
                t0 = s2;
                t1 = raw_vals[p2];
                t2 = raw_vals[p1];
            } else {
                t0 = raw_vals[p3];
                t1 = raw_vals[p2];
                t2 = raw_vals[p1];
            }
        }
        const float x_cur = raw_vals[i];
        const float v = fmaf(t0, w4.x, fmaf(t1, w4.y, fmaf(t2, w4.z, x_cur * w4.w)));
        const float vc = fminf(fmaxf(v, -kSigmoidClipVal), kSigmoidClipVal);
        float out_v = v * (1.0f / (1.0f + expf(-vc)));

        if (do_l2) {
            s_red[d] = out_v * out_v;
            __syncthreads();
            for (int stride = 64; stride > 0; stride >>= 1) {
                if (d < stride) s_red[d] += s_red[d + stride];
                __syncthreads();
            }
            out_v *= rsqrtf(s_red[0] + kRmsNormEps);
            __syncthreads();
        }
        dst_buf[static_cast<size_t>(i) * kKdaInnerDim + static_cast<size_t>(c)] = out_v;
    }
}

// ============================================================================
// GPU Kernel 3C: Single-Launch Fused KDA Adaptive Tree Gated Delta Recurrence
//   - Grid = (96 heads), Block = 512 threads (4 k-slices x 128 v-lanes).
//   - 妥当性・最適化根拠:
//     ツリー検証では `commit_tree_path` がスナップショットから勝者経路を確定再適用するため、
//     検証中に `state_s` を書き戻す必要はない。`state_s` を先頭で 1 回だけ読み取り専用ロードし、
//     分岐深度 0/1 はレジスタ (`save0`/`save1`)、深度 >= 2 は `spill_ptrs` へ退避しつつ
//     全ツリー DFS を 1 カーネル起動で完結する (分岐毎の 6 MiB D2D コピー・gather/scatter 完全廃止)。
//   - 同期不変条件: `tape` の命令列はブロック内全 512 スレッドで完全同一のため分岐デッドロックゼロ。
// ============================================================================
__global__ __launch_bounds__(kKdaDeltaBlockThreads, 1)
void kimi_kda_delta_tree_kernel(
    const float* __restrict__ q_in,       // [n_nodes, 96, 128] (post-conv)
    const float* __restrict__ k_in,       // [n_nodes, 96, 128] (post-conv)
    const float* __restrict__ v_in,       // [n_nodes, 96, 128] (post-conv)
    const float* __restrict__ g1_in,      // [n_nodes, 96, 128]
    const float* __restrict__ beta_in,    // [n_nodes, 96]
    const float* __restrict__ o_norm_w,   // [128]
    const float* __restrict__ g2_in,      // [n_nodes, 96, 128]
    const float* __restrict__ state_s,    // [96, 128, 128] (read-only!)
    float* __restrict__ out_gated,        // [n_nodes, 96, 128]
    KdaTreeDfsTape tape,
    KdaTreeSpillPtrs spill_ptrs) {
    __shared__ float s_q[kKdaHeadDim];
    __shared__ float s_k[kKdaHeadDim];
    __shared__ float s_decay[kKdaHeadDim];
    __shared__ float s_part[kKdaDeltaKSlices][kKdaHeadDim];
    __shared__ float s_delta[kKdaHeadDim];
    __shared__ float s_norm_red[kKdaHeadDim];

    const int h      = static_cast<int>(blockIdx.x);
    const int v      = static_cast<int>(threadIdx.x) & 127;
    const int ks     = static_cast<int>(threadIdx.x) >> 7;
    const int k_base = ks * kKdaDeltaElemsPerSlice;
    const float q_scale = 1.0f / sqrtf(static_cast<float>(kKdaHeadDim));
    const size_t head_off = static_cast<size_t>(h) * kKdaHeadDim * kKdaHeadDim;
    const float* s_head = state_s + head_off;

    float reg_s[kKdaDeltaElemsPerSlice];
    float save0[kKdaDeltaElemsPerSlice];
    #pragma unroll
    for (int i = 0; i < kKdaDeltaElemsPerSlice; ++i) {
        reg_s[i] = s_head[(k_base + i) * kKdaHeadDim + v];
    }

    for (int32_t oi = 0; oi < tape.n_ops; ++oi) {
        const uint8_t op  = tape.op[oi];
        const uint8_t arg = tape.arg[oi];
        if (op == kKdaTreeTapeOpSave) {
            if (arg == 0u) {
                #pragma unroll
                for (int i = 0; i < kKdaDeltaElemsPerSlice; ++i) save0[i] = reg_s[i];
            } else {
                float* dst_sp = spill_ptrs.ptrs[static_cast<int>(arg) - kKdaTreeRegBranchSlots] + head_off;
                #pragma unroll
                for (int i = 0; i < kKdaDeltaElemsPerSlice; ++i) {
                    dst_sp[(k_base + i) * kKdaHeadDim + v] = reg_s[i];
                }
            }
            continue;
        }
        if (op == kKdaTreeTapeOpRestore) {
            if (arg == 0u) {
                #pragma unroll
                for (int i = 0; i < kKdaDeltaElemsPerSlice; ++i) reg_s[i] = save0[i];
            } else {
                const float* src_sp = spill_ptrs.ptrs[static_cast<int>(arg) - kKdaTreeRegBranchSlots] + head_off;
                #pragma unroll
                for (int i = 0; i < kKdaDeltaElemsPerSlice; ++i) {
                    reg_s[i] = src_sp[(k_base + i) * kKdaHeadDim + v];
                }
            }
            continue;
        }

        // kKdaTreeTapeOpStep: ノード `node` に対する 1 ステップ Gated Delta 更新 + 出力書込
        const int node = static_cast<int>(arg);
        const size_t hv_off = (static_cast<size_t>(node) * kNumHeads + h) * kKdaHeadDim + v;
        if (ks == 0) {
            s_q[v] = q_in[hv_off] * q_scale;
            s_k[v] = k_in[hv_off];
            s_decay[v] = expf(g1_in[hv_off]);
        }
        __syncthreads();

        float kv_p = 0.0f;
        #pragma unroll
        for (int i = 0; i < kKdaDeltaElemsPerSlice; ++i) {
            const float sv = reg_s[i] * s_decay[k_base + i];
            reg_s[i] = sv;
            kv_p = fmaf(sv, s_k[k_base + i], kv_p);
        }
        s_part[ks][v] = kv_p;
        __syncthreads();

        if (ks == 0) {
            const float kv_pred = s_part[0][v] + s_part[1][v] + s_part[2][v] + s_part[3][v];
            const float bt = beta_in[static_cast<size_t>(node) * kNumHeads + h];
            s_delta[v] = bt * (v_in[hv_off] - kv_pred);
        }
        __syncthreads();

        const float delta_v = s_delta[v];
        float out_p = 0.0f;
        #pragma unroll
        for (int i = 0; i < kKdaDeltaElemsPerSlice; ++i) {
            const float sn = fmaf(s_k[k_base + i], delta_v, reg_s[i]);
            reg_s[i] = sn;
            out_p = fmaf(sn, s_q[k_base + i], out_p);
        }
        s_part[ks][v] = out_p;
        __syncthreads();

        if (ks == 0) {
            const float out_v = s_part[0][v] + s_part[1][v] + s_part[2][v] + s_part[3][v];
            s_norm_red[v] = out_v * out_v;
            s_delta[v] = out_v;
        }
        __syncthreads();
        for (int stride = 64; stride > 0; stride >>= 1) {
            if (ks == 0 && v < stride) s_norm_red[v] += s_norm_red[v + stride];
            __syncthreads();
        }
        if (ks == 0) {
            const float inv_rms = rsqrtf(s_norm_red[0] * (1.0f / static_cast<float>(kKdaHeadDim)) + kRmsNormEps);
            const float g2v = g2_in[hv_off];
            const float sig_g2 = 1.0f / (1.0f + expf(-fminf(fmaxf(g2v, -40.0f), 40.0f)));
            out_gated[hv_off] = (s_delta[v] * inv_rms * o_norm_w[v]) * sig_g2;
        }
        __syncthreads();
    }
}

// ============================================================================
// GPU Kernel 4: DSA Incremental Absorbed NoPE MLA Causal Attention
//   - Grid = (96 heads, n_step_tokens), Block = 128 threads.
//   - 圧縮 KV キャッシュ (`kv_cmpr[T_ctx, 512]`, `k_pe[T_ctx, 64]`, FP16) から
//     直接オンライン softmax 計算し `ctx_lat[n_step, 96, 512]` を出力する。
// ============================================================================
__global__ void kimi_dsa_mla_attn_kernel(
    const float* __restrict__ q_cat,         // [n_step, 96, 576]
    const __half* __restrict__ kv_cmpr_cache,// [max_ctx, 512]
    const __half* __restrict__ k_pe_cache,   // [max_ctx, 64]
    float* __restrict__ out_ctx_lat,         // [n_step, 96, 512]
    int32_t prev_ctx_len,
    int32_t n_step) {
    (void)n_step;
    __shared__ float s_q[kMlaQCatDim];
    __shared__ float s_dot_red[128];
    __shared__ float s_prob;
    __shared__ float s_rescale;

    const int h = blockIdx.x;    // 0..95
    const int step = blockIdx.y; // 0..n_step-1
    const int tid = threadIdx.x; // 0..127
    const int max_s = prev_ctx_len + step;  // causal boundary (inclusive)
    const float kq_scale = 1.0f / sqrtf(192.0f);

    const float* q_ptr = q_cat + (static_cast<size_t>(step) * kNumHeads + h) * kMlaQCatDim;
    for (int i = tid; i < kMlaQCatDim; i += 128) s_q[i] = q_ptr[i];
    __syncthreads();

    // 各スレッドが kv_cmpr (512 次元) の 4 次元を担当 (128 * 4 = 512)
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (int s = 0; s <= max_s; ++s) {
        const __half* kc = kv_cmpr_cache + static_cast<size_t>(s) * kMlaKvLoraRank;
        const __half* kp = k_pe_cache + static_cast<size_t>(s) * kMlaKPeDim;
        const float k0 = __half2float(kc[tid * 4 + 0]);
        const float k1 = __half2float(kc[tid * 4 + 1]);
        const float k2 = __half2float(kc[tid * 4 + 2]);
        const float k3 = __half2float(kc[tid * 4 + 3]);
        float partial = s_q[tid * 4 + 0] * k0 + s_q[tid * 4 + 1] * k1 +
                        s_q[tid * 4 + 2] * k2 + s_q[tid * 4 + 3] * k3;
        if (tid < kMlaKPeDim) {
            partial = fmaf(s_q[kMlaKvLoraRank + tid], __half2float(kp[tid]), partial);
        }
        s_dot_red[tid] = partial;
        __syncthreads();
        for (int st = 64; st > 0; st >>= 1) {
            if (tid < st) s_dot_red[tid] += s_dot_red[tid + st];
            __syncthreads();
        }
        if (tid == 0) {
            const float sc = s_dot_red[0] * kq_scale;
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
    float* out_ptr = out_ctx_lat + (static_cast<size_t>(step) * kNumHeads + h) * kMlaKvLoraRank;
    out_ptr[tid * 4 + 0] = acc0 * inv_l;
    out_ptr[tid * 4 + 1] = acc1 * inv_l;
    out_ptr[tid * 4 + 2] = acc2 * inv_l;
    out_ptr[tid * 4 + 3] = acc3 * inv_l;
}

// ============================================================================
// GPU Kernel 4B: DSA Adaptive Tree Absorbed NoPE MLA Attention (`parent_idx[T]`)
//   - Grid = (96 heads, n_nodes), Block = 128 threads.
//   - 確定済みプレフィックス `s < prev_ctx_len` は全ノードが参照し、
//     ツリー内ノード `j = s - prev_ctx_len` は `((ancestor_mask[step] >> j) & 1u) != 0`
//     の祖先・自己のみを参照する。
//   - 同期不変条件: `my_mask` は `blockIdx.y (= step)` のみに依存し全 128 スレッド同一値のため、
//     分岐による `__syncthreads()` デッドロックは発生しない。
// ============================================================================
__global__ void kimi_dsa_mla_tree_attn_kernel(
    const float* __restrict__ q_cat,            // [n_nodes, 96, 576]
    const __half* __restrict__ kv_cmpr_cache,   // [max_ctx, 512]
    const __half* __restrict__ k_pe_cache,      // [max_ctx, 64]
    const uint16_t* __restrict__ ancestor_mask, // [n_nodes]
    float* __restrict__ out_ctx_lat,            // [n_nodes, 96, 512]
    int32_t prev_ctx_len,
    int32_t n_nodes) {
    __shared__ float s_q[kMlaQCatDim];
    __shared__ float s_dot_red[128];
    __shared__ float s_prob;
    __shared__ float s_rescale;

    const int h = blockIdx.x;    // 0..95
    const int step = blockIdx.y; // 0..n_nodes-1
    const int tid = threadIdx.x; // 0..127
    const uint16_t my_mask = ancestor_mask[step];
    const float kq_scale = 1.0f / sqrtf(192.0f);

    const float* q_ptr = q_cat + (static_cast<size_t>(step) * kNumHeads + h) * kMlaQCatDim;
    for (int i = tid; i < kMlaQCatDim; i += 128) s_q[i] = q_ptr[i];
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
        const __half* kc = kv_cmpr_cache + static_cast<size_t>(s) * kMlaKvLoraRank;
        const __half* kp = k_pe_cache + static_cast<size_t>(s) * kMlaKPeDim;
        const float k0 = __half2float(kc[tid * 4 + 0]);
        const float k1 = __half2float(kc[tid * 4 + 1]);
        const float k2 = __half2float(kc[tid * 4 + 2]);
        const float k3 = __half2float(kc[tid * 4 + 3]);
        float partial = s_q[tid * 4 + 0] * k0 + s_q[tid * 4 + 1] * k1 +
                        s_q[tid * 4 + 2] * k2 + s_q[tid * 4 + 3] * k3;
        if (tid < kMlaKPeDim) {
            partial = fmaf(s_q[kMlaKvLoraRank + tid], __half2float(kp[tid]), partial);
        }
        s_dot_red[tid] = partial;
        __syncthreads();
        for (int st = 64; st > 0; st >>= 1) {
            if (tid < st) s_dot_red[tid] += s_dot_red[tid + st];
            __syncthreads();
        }
        if (tid == 0) {
            const float sc = s_dot_red[0] * kq_scale;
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
    float* out_ptr = out_ctx_lat + (static_cast<size_t>(step) * kNumHeads + h) * kMlaKvLoraRank;
    out_ptr[tid * 4 + 0] = acc0 * inv_l;
    out_ptr[tid * 4 + 1] = acc1 * inv_l;
    out_ptr[tid * 4 + 2] = acc2 * inv_l;
    out_ptr[tid * 4 + 3] = acc3 * inv_l;
}

// 値渡し 32 B POD マスク構造体 (非同期 `compute_stream` 起動時のスタック参照レースを完全回避)
struct DsaTreeMaskList {
    uint16_t masks[kKimiTreeMaxNodes];
};

__global__ void kimi_dsa_mla_tree_attn_val_kernel(
    const float* __restrict__ q_cat,          // [n_nodes, 96, 576]
    const __half* __restrict__ kv_cmpr_cache, // [max_ctx, 512]
    const __half* __restrict__ k_pe_cache,    // [max_ctx, 64]
    DsaTreeMaskList mask_list,
    float* __restrict__ out_ctx_lat,          // [n_nodes, 96, 512]
    int32_t prev_ctx_len,
    int32_t n_nodes) {
    __shared__ float s_q[kMlaQCatDim];
    __shared__ float s_dot_red[128];
    __shared__ float s_prob;
    __shared__ float s_rescale;

    const int h = blockIdx.x;    // 0..95
    const int step = blockIdx.y; // 0..n_nodes-1
    const int tid = threadIdx.x; // 0..127
    const uint16_t my_mask = mask_list.masks[step];
    const float kq_scale = 1.0f / sqrtf(192.0f);

    const float* q_ptr = q_cat + (static_cast<size_t>(step) * kNumHeads + h) * kMlaQCatDim;
    for (int i = tid; i < kMlaQCatDim; i += 128) s_q[i] = q_ptr[i];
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
        const __half* kc = kv_cmpr_cache + static_cast<size_t>(s) * kMlaKvLoraRank;
        const __half* kp = k_pe_cache + static_cast<size_t>(s) * kMlaKPeDim;
        const float k0 = __half2float(kc[tid * 4 + 0]);
        const float k1 = __half2float(kc[tid * 4 + 1]);
        const float k2 = __half2float(kc[tid * 4 + 2]);
        const float k3 = __half2float(kc[tid * 4 + 3]);
        float partial = s_q[tid * 4 + 0] * k0 + s_q[tid * 4 + 1] * k1 +
                        s_q[tid * 4 + 2] * k2 + s_q[tid * 4 + 3] * k3;
        if (tid < kMlaKPeDim) {
            partial = fmaf(s_q[kMlaKvLoraRank + tid], __half2float(kp[tid]), partial);
        }
        s_dot_red[tid] = partial;
        __syncthreads();
        for (int st = 64; st > 0; st >>= 1) {
            if (tid < st) s_dot_red[tid] += s_dot_red[tid + st];
            __syncthreads();
        }
        if (tid == 0) {
            const float sc = s_dot_red[0] * kq_scale;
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
    float* out_ptr = out_ctx_lat + (static_cast<size_t>(step) * kNumHeads + h) * kMlaKvLoraRank;
    out_ptr[tid * 4 + 0] = acc0 * inv_l;
    out_ptr[tid * 4 + 1] = acc1 * inv_l;
    out_ptr[tid * 4 + 2] = acc2 * inv_l;
    out_ptr[tid * 4 + 3] = acc3 * inv_l;
}

// FP32 -> FP16 変換コピーヘルパ (KV キャッシュおよび aux_hidden_states 用)
__global__ void copy_f32_to_fp16_kernel(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

// ============================================================================
// GPU Kernel 5: Fused SiTU-GLU In-Place Activation (`beta1=4.0, beta2=25.0`)
//   - `gate_io[i] = (beta1 * tanh(g / beta1) * sigmoid(g)) * (beta2 * tanh(u / beta2))`
//   - `kimi_v7_inference_proto.py::situ_glu` と FP32 で完全同一の数式を GPU 上で実行し、
//     Shared Expert (`gate -> up -> situ_glu -> down`) の中間 `[T, 6144]` PCIe 往復を排除する。
// ============================================================================
__global__ void kimi_situ_glu_inplace_kernel(
    float* __restrict__ gate_io,
    const float* __restrict__ up_in,
    size_t n_elems) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    const float g = gate_io[i];
    const float u = up_in[i];
    const float gc = fminf(fmaxf(g, -kSigmoidClipVal), kSigmoidClipVal);
    const float sig = 1.0f / (1.0f + expf(-gc));
    const float g_act = (kSituBetaGate * tanhf(g * (1.0f / kSituBetaGate))) * sig;
    const float u_act = kSituBetaUp * tanhf(u * (1.0f / kSituBetaUp));
    gate_io[i] = g_act * u_act;
}

// ============================================================================
// GPU Kernel 6: Fused KDA Gate Prep (`g1` + `beta`) + Device Tree Gather/Scatter
//   - `g1_io[t, c] = gate_lower_bound * sigmoid(exp_a_log[c / 128] * (g1_io[t, c] + dt_bias[c]))`
//   - `beta_io[t, h] = sigmoid(beta_io[t, h])`
//   - `KdaNodeIdList` (64 B POD) をカーネル値渡しすることでツリー鎖／勝者経路の H2D すらゼロ化する。
// ============================================================================
struct KdaNodeIdList {
    int32_t ids[kKimiTreeMaxNodes];
};

__global__ void kimi_kda_prep_gates_kernel(
    float* __restrict__ g1_io,          // [n_tok, 12288] (入力: f_b, 出力: g1)
    float* __restrict__ beta_io,        // [n_tok, 96]    (入力: b_raw, 出力: beta)
    const float* __restrict__ dt_bias,  // [12288]
    const float* __restrict__ exp_a_log,// [96]
    float gate_lower_bound,
    int32_t n_tok) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total_g1 = static_cast<size_t>(n_tok) * kKdaInnerDim;
    if (i < total_g1) {
        const int32_t c = static_cast<int32_t>(i % static_cast<size_t>(kKdaInnerDim));
        const int32_t h = c / kKdaHeadDim;
        const float val = exp_a_log[h] * (g1_io[i] + dt_bias[c]);
        const float vc = fminf(fmaxf(val, -kSigmoidClipVal), kSigmoidClipVal);
        g1_io[i] = gate_lower_bound * (1.0f / (1.0f + expf(-vc)));
    }
    const size_t total_beta = static_cast<size_t>(n_tok) * kNumHeads;
    if (i < total_beta) {
        const float bv = beta_io[i];
        const float bc = fminf(fmaxf(bv, -kSigmoidClipVal), kSigmoidClipVal);
        beta_io[i] = 1.0f / (1.0f + expf(-bc));
    }
}

__global__ void kimi_kda_gather_nodes_kernel(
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
    KdaNodeIdList node_ids,
    int32_t n_pick) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total_inner = static_cast<size_t>(n_pick) * kKdaInnerDim;
    if (i < total_inner) {
        const int32_t dst_t = static_cast<int32_t>(i / static_cast<size_t>(kKdaInnerDim));
        const int32_t c = static_cast<int32_t>(i - static_cast<size_t>(dst_t) * kKdaInnerDim);
        const int32_t src_t = node_ids.ids[dst_t];
        const size_t s_off = static_cast<size_t>(src_t) * kKdaInnerDim + static_cast<size_t>(c);
        dst_q[i]  = src_q[s_off];
        dst_k[i]  = src_k[s_off];
        dst_v[i]  = src_v[s_off];
        dst_g1[i] = src_g1[s_off];
        dst_g2[i] = src_g2[s_off];
    }
    const size_t total_beta = static_cast<size_t>(n_pick) * kNumHeads;
    if (i < total_beta) {
        const int32_t dst_t = static_cast<int32_t>(i / static_cast<size_t>(kNumHeads));
        const int32_t h = static_cast<int32_t>(i - static_cast<size_t>(dst_t) * kNumHeads);
        const int32_t src_t = node_ids.ids[dst_t];
        dst_beta[i] = src_beta[static_cast<size_t>(src_t) * kNumHeads + static_cast<size_t>(h)];
    }
}

// ============================================================================
// GPU Kernel 7: DSA Fused Pre/Post-Attention Micro-Kernels
//   - RMSNorm (strided 可: `q_a_layernorm [1536]`, `kv_a_layernorm [512]` / stride 576)
//   - LayerNorm (`indexer.k_norm [128]`, eps=1e-6f: `layer_norm_1d` と厳密一致)
//   - `q_full [T, 96, 192]` -> `q_nope [T, 96, 128]` 抽出 & `[q_abs, q_pe]` -> `q_cat [T, 96, 576]` 結合
//   - `k_pe` 抽出 / `weights_proj` 1/64 スケーリング / `sigmoid(g_proj)` / `v_out *= g_sig`
// ============================================================================
// 注: `src == dst` のインプレース呼出を正式サポートするため `src`/`dst` には `__restrict__` を付与しない
//     (GCC/NVCC `-Wrestrict` 警告ゼロ化 + C++ 標準準拠のインプレース安全性)。
__global__ void kimi_rms_norm_rows_strided_kernel(
    const float* src,
    const float* __restrict__ weight,
    float* dst,
    int32_t dim,
    int32_t src_stride,
    int32_t dst_stride,
    float eps) {
    __shared__ float s_red[256];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* x_row = src + static_cast<size_t>(row) * static_cast<size_t>(src_stride);
    float* y_row = dst + static_cast<size_t>(row) * static_cast<size_t>(dst_stride);

    float sq = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float v = x_row[i];
        sq = fmaf(v, v, sq);
    }
    s_red[tid] = sq;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_red[0] * (1.0f / static_cast<float>(dim)) + eps);
    for (int i = tid; i < dim; i += 256) {
        y_row[i] = x_row[i] * inv_rms * weight[i];
    }
}

__global__ void kimi_layer_norm_rows_kernel(
    const float* src,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* dst,
    int32_t dim,
    float eps) {
    __shared__ float s_red[128];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* x_row = src + static_cast<size_t>(row) * static_cast<size_t>(dim);
    float* y_row = dst + static_cast<size_t>(row) * static_cast<size_t>(dim);

    float sum = 0.0f;
    for (int i = tid; i < dim; i += 128) sum += x_row[i];
    s_red[tid] = sum;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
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
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    const float inv_std = rsqrtf(s_red[0] * (1.0f / static_cast<float>(dim)) + eps);
    for (int i = tid; i < dim; i += 128) {
        y_row[i] = ((x_row[i] - mu) * inv_std) * weight[i] + bias[i];
    }
}

__global__ void kimi_dsa_extract_q_nope_kernel(
    const float* __restrict__ q_full,   // [n_tok, 96, 192]
    float* __restrict__ q_nope,         // [n_tok, 96, 128]
    int32_t n_tok) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(n_tok) * kNumHeads * kMlaQkNopeDim;
    if (i >= total) return;
    const size_t th = i / kMlaQkNopeDim;
    const size_t d  = i - th * kMlaQkNopeDim;
    q_nope[i] = q_full[th * kMlaQHeadFullDim + d];
}

__global__ void kimi_dsa_concat_qcat_kernel(
    const float* __restrict__ q_abs,    // [n_tok, 96, 512]
    const float* __restrict__ q_full,   // [n_tok, 96, 192] (末尾 64 = q_pe)
    float* __restrict__ q_cat,          // [n_tok, 96, 576]
    int32_t n_tok) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(n_tok) * kNumHeads * kMlaQCatDim;
    if (i >= total) return;
    const size_t th = i / kMlaQCatDim;
    const size_t d  = i - th * kMlaQCatDim;
    if (d < static_cast<size_t>(kMlaKvLoraRank)) {
        q_cat[i] = q_abs[th * kMlaKvLoraRank + d];
    } else {
        q_cat[i] = q_full[th * kMlaQHeadFullDim + kMlaQkNopeDim + (d - kMlaKvLoraRank)];
    }
}

__global__ void kimi_copy_kpe_from_kva_kernel(
    const float* __restrict__ kv_a,     // [n_tok, 576]
    float* __restrict__ k_pe,           // [n_tok, 64]
    int32_t n_tok) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(n_tok) * kMlaKPeDim;
    if (i >= total) return;
    const size_t t = i / kMlaKPeDim;
    const size_t d = i - t * kMlaKPeDim;
    k_pe[i] = kv_a[t * kMlaKvADim + kMlaKvLoraRank + d];
}

__global__ void kimi_scale_inplace_kernel(float* __restrict__ buf, float scale, size_t n_elems) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_elems) buf[i] *= scale;
}

__global__ void kimi_sigmoid_inplace_kernel(float* __restrict__ buf, size_t n_elems) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_elems) {
        const float v = fminf(fmaxf(buf[i], -kSigmoidClipVal), kSigmoidClipVal);
        buf[i] = 1.0f / (1.0f + expf(-v));
    }
}

__global__ void kimi_mul_inplace_kernel(float* __restrict__ a_io, const float* __restrict__ b_in, size_t n_elems) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_elems) a_io[i] *= b_in[i];
}

__global__ void kimi_add_inplace_kernel(float* __restrict__ a_io, const float* __restrict__ b_in, size_t n_elems) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_elems) a_io[i] += b_in[i];
}

__global__ void kimi_add_two_kernel(
    const float* __restrict__ a_in,
    const float* __restrict__ b_in,
    float* __restrict__ out_dst,
    size_t n_elems) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_elems) out_dst[i] = a_in[i] + b_in[i];
}

// Wave V7.3 Track 1: GPU 融合 Cross-Layer `attn_res_mix` + `rms_norm` カーネル (単一 GPU 93 層常駐用)
//   - Grid = n_tok, Block = 256 threads (`kimi_v7_spine_tp8.cu::kernel_tp8_attn_res_mix_rms` と数式完全同一)。
//   - `n_resi <= 0`: `d_cur_out = rms_norm(d_prefix_sum, post_norm_w)` のみ実行。
//   - `n_resi > 0`: `[d_resi_stack[0..n_resi-1], d_prefix_sum]` に対する softmax 残差合成直後に
//     `rms_norm(..., post_norm_w)` を 1 カーネル内で完結し、ホスト往復と中間書出しをゼロ化する。
__global__ void kimi_single_attn_res_mix_rms_kernel(
    const float* __restrict__ d_prefix_sum,    // [n_tok, 7168]
    const float* __restrict__ d_resi_stack,    // [kSingleLoopMaxResiStackSlots, kMaxStepTokens, 7168]
    int32_t n_resi,
    const float* __restrict__ res_norm_w,      // [7168] (n_resi > 0 時のみ参照)
    const float* __restrict__ res_proj_w,      // [7168] (n_resi > 0 時のみ参照)
    const float* __restrict__ post_norm_w,     // [7168]
    float* __restrict__ d_cur_out,             // [n_tok, 7168]
    int32_t n_tok) {
    __shared__ float s_dot[kSingleLoopResMixThreads];
    __shared__ float s_sq[kSingleLoopResMixThreads];
    __shared__ float s_prob[kSingleLoopMaxResiStackSlots + 1];

    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tok) return;
    const int tid = static_cast<int>(threadIdx.x);
    constexpr float kInvHidden = 1.0f / static_cast<float>(kHiddenDim);
    const size_t slot_stride = static_cast<size_t>(kMaxStepTokens) * static_cast<size_t>(kHiddenDim);
    const float* x_cur = d_prefix_sum + static_cast<size_t>(t) * kHiddenDim;
    float* y_out = d_cur_out + static_cast<size_t>(t) * kHiddenDim;

    if (n_resi <= 0) {
        float sq = 0.0f;
        for (int d = tid; d < kHiddenDim; d += kSingleLoopResMixThreads) {
            const float v = x_cur[d];
            sq = fmaf(v, v, sq);
        }
        s_sq[tid] = sq;
        __syncthreads();
        for (int st = kSingleLoopResMixThreads >> 1; st > 0; st >>= 1) {
            if (tid < st) s_sq[tid] += s_sq[tid + st];
            __syncthreads();
        }
        const float inv_rms = rsqrtf(s_sq[0] * kInvHidden + kRmsNormEps);
        for (int d = tid; d < kHiddenDim; d += kSingleLoopResMixThreads) {
            y_out[d] = x_cur[d] * inv_rms * post_norm_w[d];
        }
        return;
    }

    const int n_cand = n_resi + 1;
    // Pass 1: 各候補 s = 0..n_resi の RMS 正規化内積スコア算出
    for (int s = 0; s < n_cand; ++s) {
        const float* v_ptr = (s < n_resi)
            ? (d_resi_stack + static_cast<size_t>(s) * slot_stride + static_cast<size_t>(t) * kHiddenDim)
            : x_cur;
        float dot = 0.0f;
        float sq = 0.0f;
        for (int d = tid; d < kHiddenDim; d += kSingleLoopResMixThreads) {
            const float v = v_ptr[d];
            const float sw = res_norm_w[d] * res_proj_w[d];
            dot = fmaf(v, sw, dot);
            sq  = fmaf(v, v, sq);
        }
        s_dot[tid] = dot;
        s_sq[tid]  = sq;
        __syncthreads();
        for (int st = kSingleLoopResMixThreads >> 1; st > 0; st >>= 1) {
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
    for (int d = tid; d < kHiddenDim; d += kSingleLoopResMixThreads) {
        float acc = s_prob[n_resi] * x_cur[d];
        for (int s = 0; s < n_resi; ++s) {
            const float* v_ptr = d_resi_stack + static_cast<size_t>(s) * slot_stride + static_cast<size_t>(t) * kHiddenDim;
            acc = fmaf(s_prob[s], v_ptr[d], acc);
        }
        y_out[d] = acc;
        out_sq = fmaf(acc, acc, out_sq);
    }
    s_sq[tid] = out_sq;
    __syncthreads();
    for (int st = kSingleLoopResMixThreads >> 1; st > 0; st >>= 1) {
        if (tid < st) s_sq[tid] += s_sq[tid + st];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_sq[0] * kInvHidden + kRmsNormEps);
    for (int d = tid; d < kHiddenDim; d += kSingleLoopResMixThreads) {
        y_out[d] = y_out[d] * inv_rms * post_norm_w[d];
    }
}

// KDA 1 層分の増分状態 + 投機ロールバック用スナップショット
struct KdaLayerState {
    // 現在の確定的 / 投機後状態
    std::vector<float> conv_q;  // [3, 12288]
    std::vector<float> conv_k;  // [3, 12288]
    std::vector<float> conv_v;  // [3, 12288]
    std::vector<float> delta_s; // [96, 128, 128] (6.0 MiB)
    int32_t cur_ctx_len = 0;

    // 直前ステップ/検証ブロック開始前のスナップショット + リプレイ用記録 (厳密ロールバック・ツリーコミット用)
    bool has_snapshot = false;
    bool tree_active = false;
    bool hist_on_device = false;  // true 時: d_kda_hist_pool[pool_slot] へ VRAM 常駐 (ホストコピーゼロ)
    int32_t tree_n_nodes = 0;
    int32_t snap_ctx_len = 0;
    std::vector<float> snap_conv_q;
    std::vector<float> snap_conv_k;
    std::vector<float> snap_conv_v;
    std::vector<float> snap_delta_s;
    // ブロック内の各トークン入力 (最大 16 トークン -> 任意採択長 k または勝者経路へ厳密再適用)
    int32_t snap_n_tok = 0;
    std::vector<float> hist_q_raw;  // [snap_n_tok, 12288]
    std::vector<float> hist_k_raw;
    std::vector<float> hist_v_raw;
    std::vector<float> hist_g1;
    std::vector<float> hist_beta;
    std::vector<float> hist_q_conv_w; // [12288, 4]
    std::vector<float> hist_k_conv_w;
    std::vector<float> hist_v_conv_w;
    std::vector<float> hist_o_norm_w; // [128]
    std::vector<float> hist_g2;

    void init(bool alloc_host_state = true) {
        if (alloc_host_state) {
            conv_q.assign(kKdaConvStateFrames * kKdaInnerDim, 0.0f);
            conv_k.assign(kKdaConvStateFrames * kKdaInnerDim, 0.0f);
            conv_v.assign(kKdaConvStateFrames * kKdaInnerDim, 0.0f);
            delta_s.assign(kKdaStateElemsPerLayer, 0.0f);
        } else {
            std::vector<float>().swap(conv_q);
            std::vector<float>().swap(conv_k);
            std::vector<float>().swap(conv_v);
            std::vector<float>().swap(snap_conv_q);
            std::vector<float>().swap(snap_conv_k);
            std::vector<float>().swap(snap_conv_v);
            std::vector<float>().swap(delta_s);
            std::vector<float>().swap(snap_delta_s);
        }
        cur_ctx_len = 0;
        has_snapshot = false;
        tree_active = false;
        hist_on_device = false;
        tree_n_nodes = 0;
    }
};

// 1-Call 完全融合 KDA 層パラメータ (重み ID + 初期化時 1 回だけ VRAM 常駐化する不変小テンソル ~625 KiB/層)
struct KdaFusedLayerParams {
    bool registered = false;
    int32_t layer_idx = -1;
    int32_t q_kind = kWeightKindNone,  q_wid = -1;
    int32_t k_kind = kWeightKindNone,  k_wid = -1;
    int32_t v_kind = kWeightKindNone,  v_wid = -1;
    int32_t fa_kind = kWeightKindNone, fa_wid = -1;
    int32_t fb_kind = kWeightKindNone, fb_wid = -1;
    int32_t b_kind = kWeightKindNone,  b_wid = -1;
    int32_t g_kind = kWeightKindNone,  g_wid = -1;
    int32_t o_kind = kWeightKindNone,  o_wid = -1;
    float   gate_lower_bound = kKdaGateLowerBound;
    float*  d_conv_w    = nullptr;  // [3, 12288, 4]
    float*  d_o_norm_w  = nullptr;  // [128]
    float*  d_dt_bias   = nullptr;  // [12288]
    float*  d_exp_a_log = nullptr;  // [96] (事前計算 expf(A_log[h]))
};

// DSA 共有入力融合射影パラメータ (重み ID + 4 小規模 norm テンソル ~10 KiB/層)
struct DsaFusedLayerParams {
    bool registered = false;
    int32_t layer_idx = -1;
    int32_t qa_kind = kWeightKindNone,  qa_wid = -1;
    int32_t qb_kind = kWeightKindNone,  qb_wid = -1;
    int32_t kva_kind = kWeightKindNone, kva_wid = -1;
    int32_t kvb_bf16_wid = -1;
    int32_t wqb_kind = kWeightKindNone, wqb_wid = -1;
    int32_t wk_kind = kWeightKindNone,  wk_wid = -1;
    int32_t wp_kind = kWeightKindNone,  wp_wid = -1;  // kWeightKindNone 時はホスト F32 フォールバック
    int32_t g_kind = kWeightKindNone,   g_wid = -1;
    int32_t o_kind = kWeightKindNone,   o_wid = -1;
    float*  d_qa_norm_w  = nullptr;  // [1536]
    float*  d_kva_norm_w = nullptr;  // [512]
    float*  d_ik_norm_w  = nullptr;  // [128]
    float*  d_ik_norm_b  = nullptr;  // [128]
};

// Wave V7.3 Track 1: 単一 GPU C++ 93 層シングルループ用 層別パラメータ (Norm スラブ 168 KiB/層 + 既存重み ID 参照)
// 所有権: `d_norms_slab` は KimiV7FastEngine が所有し kimi_v7_engine_destroy で cudaFree。
struct SingleLoopLayerParams {
    bool    norms_registered = false;
    bool    mlp_registered   = false;
    bool    is_dense_mlp     = false;  // true: L0 Dense MLP, false: L1..L92 MoE Spine
    int32_t enable_dsa_indexer = -1;   // -1: 自動 (直近 top_page_agg_layers 層 L83/87/91/92), 0: export 層のみ, 1: 常時有効

    // 連続 1 バッファ [6, 7168] FP32 (168 KiB/層):
    //   offset 0: self_attention_res_norm.weight   offset 3: mlp_res_norm.weight
    //   offset 1: self_attention_res_proj.weight   offset 4: mlp_res_proj.weight
    //   offset 2: input_layernorm.weight           offset 5: post_attention_layernorm.weight
    float*  d_norms_slab = nullptr;

    // Dense MLP (L0) 常駐重み参照 (追加 VRAM 0 B)
    int32_t dense_gate_kind = kWeightKindNone, dense_gate_wid = -1;
    int32_t dense_up_kind   = kWeightKindNone, dense_up_wid   = -1;
    int32_t dense_down_kind = kWeightKindNone, dense_down_wid = -1;

    // MoE Spine (L1..L92) 常駐重み参照 (追加 VRAM 0 B)
    int32_t moe_gate_kind        = kWeightKindNone, moe_gate_wid        = -1;
    int32_t moe_routed_down_kind = kWeightKindNone, moe_routed_down_wid = -1;
    int32_t moe_routed_up_kind   = kWeightKindNone, moe_routed_up_wid   = -1;
    int32_t moe_shared_gate_kind = kWeightKindNone, moe_shared_gate_wid = -1;
    int32_t moe_shared_up_kind   = kWeightKindNone, moe_shared_up_wid   = -1;
    int32_t moe_shared_down_kind = kWeightKindNone, moe_shared_down_wid = -1;
};

struct KimiV7FastEngine {
    int32_t gpu_idx = 0;
    int32_t max_ctx_len = 4096;
    int32_t cur_ctx_len = 0;
    uint64_t kv_generation_id = 1;
    int32_t last_anchor_token_id = 0;
    int32_t last_step_tokens = 0;
    int32_t export_dsa_layer_idx = 92;  // 既定 L92 (部分層テスト時は最終 DSA 層を指定可能)

    std::unique_ptr<KisnGpu4LockGuard> lock_guard;

    // 再利用 GPU バッファ (2 スロット非同期ダブルバッファ + ピン留め活性ステージング + Split-K 作業領域)
    cudaStream_t lin_streams[kNumPipelineSlots] = {nullptr, nullptr};
    cudaStream_t compute_stream = nullptr;
    uint8_t* h_pin_w[kNumPipelineSlots] = {nullptr, nullptr};
    uint8_t* h_pin_s[kNumPipelineSlots] = {nullptr, nullptr};
    uint8_t* d_w_slot[kNumPipelineSlots] = {nullptr, nullptr};
    uint8_t* d_s_slot[kNumPipelineSlots] = {nullptr, nullptr};
    float* h_pin_act_in = nullptr;    // 4 MiB ピン留め入力ステージング (1 同期呼出につき 1 H2D 厳守)
    float* h_pin_act_out = nullptr;   // 4 MiB ピン留め出力ステージング
    float* d_x_buf = nullptr;
    float* d_y_buf = nullptr;
    float* d_splitk_buf = nullptr;    // 決定論的 Split-K 部分和バッファ ([split_k, 16, out_dim])
    size_t d_splitk_floats = 0;

    // KDA 用一時 GPU バッファ (1 層分のみ GPU 上に展開 -> わずか 12 MiB!)
    float* d_kda_s = nullptr;        // [96, 128, 128] (6 MiB)
    float* d_kda_q = nullptr;        // [32, 12288]
    float* d_kda_k = nullptr;
    float* d_kda_v = nullptr;
    float* d_kda_g1 = nullptr;
    float* d_kda_beta = nullptr;     // [32, 96]
    float* d_kda_onorm = nullptr;    // [128]
    float* d_kda_g2 = nullptr;
    float* d_kda_out = nullptr;

    // DSA 24 層 増分圧縮 KV キャッシュ (GPU 4 常駐, max_ctx=4096 で計 132 MiB!)
    __half* d_dsa_kv_cmpr[kNumDsaLayers] = {nullptr}; // [max_ctx, 512]
    __half* d_dsa_k_pe[kNumDsaLayers]    = {nullptr}; // [max_ctx, 64]
    std::vector<float> h_dsa_ik[kNumDsaLayers];       // [max_ctx, 128] (ホスト側 Lightning Indexer K 履歴)
    int32_t dsa_layer_ctx[kNumDsaLayers] = {0};

    // Multi-DSA (直近最大 4 DSA 層) Lightning Indexer スナップショット (ロールバック整合用)
    int32_t dsa_snap_prev_len[kNumDsaLayers] = {0};
    int32_t dsa_snap_n_tok[kNumDsaLayers] = {0};
    std::vector<float> dsa_snap_iq[kNumDsaLayers];    // [n_tok, 32, 128]
    std::vector<float> dsa_snap_iw[kNumDsaLayers];    // [n_tok, 32]

    // KisnDsparkTargetExportView 用ゼロコピー GPU バッファ + Adaptive Tree マスクバッファ
    // GPU 側 `d_aux_hidden` は既存 VRAM 制約を守るため最大 `kMaxStepTokens` (32) トークン分を保持し、
    // 長プロンプト (`n_tok > kMaxStepTokens`) の全トークン読み出しに備えてホスト側 FP16 バッファ
    // `h_aux_hidden_full` (`[aux_hidden_full_tokens, 5, 7168]`, GPU VRAM 追加消費 0 B) を併用する。
    __half* d_aux_hidden = nullptr;          // [kMaxStepTokens, 5, 7168]
    std::vector<__half> h_aux_hidden_full;   // [aux_hidden_full_tokens, 5, 7168] (ホスト側全トークン退避)
    int32_t aux_hidden_full_tokens = 0;
    int32_t* d_l92_top_page_ids = nullptr;   // [kKimiDsparkMaxSelectedPages]
    uint16_t* d_tree_masks = nullptr;        // [kKimiTreeMaxNodes] (Adaptive Tree 祖先ビットマスク)
    int32_t h_l92_top_page_ids[kKimiDsparkMaxSelectedPages] = {0};
    int32_t n_selected_pages = 0;
    int32_t prev_top_page_ids[kKimiDsparkMaxSelectedPages] = {0};
    int32_t prev_n_selected_pages = 0;
    int32_t prev_anchor_token_id = 0;
    int32_t page_size_tokens = kKimiDsparkDefaultPageTokens;
    int32_t export_dsa_slot = 23;
    int32_t top_page_agg_layers = 4;         // 直近最大 4 DSA 層集約 (L83/L87/L91/L92 -> 98.96% hit)

    // Adaptive Tree 保留検証状態 (`commit_tree_path` で勝者経路のみ確定コミット)
    bool dsa_tree_active[kNumDsaLayers] = {false};
    int32_t dsa_tree_prev_len[kNumDsaLayers] = {0};
    int32_t dsa_tree_n_nodes[kNumDsaLayers] = {0};
    bool tree_step_pending = false;
    int32_t tree_pending_n_nodes = 0;
    int32_t tree_pending_base_ctx = 0;

    // KDA 69 層のホスト側状態 (conv1d 履歴・リプレイ記録。非 VRAM 常駐時は delta_s も保持)
    KdaLayerState kda_states[kNumKdaLayers];

    // オプトイン: KDA `delta_s` + `conv1d` + デバイス履歴 (`d_kda_hist_pool`) の 100% VRAM 常駐プール
    // 所有権: KimiV7FastEngine が所有し kimi_v7_engine_destroy で全 cudaFree。
    // - 従来 69 層一括 (`enable_resident_kda_states`): `kda_pool_slot[0..68] = 0..68`, `n_resident_kda_slots = 69`
    // - 新規 局所 GPU 所有 (`enable_kda_resident_layers`): 担当 ~7 層のみ `0..n_local-1` (~136 MiB/GPU!)
    bool resident_kda_states = false;
    int32_t kda_pool_slot[kNumKdaLayers];
    int32_t n_resident_kda_slots = 0;
    float* d_kda_delta_s_pool = nullptr;       // [n_slots, 96, 128, 128] (6.0 MiB/層)
    float* d_kda_delta_s_snap_pool = nullptr;  // [n_slots, 96, 128, 128] (6.0 MiB/層)
    float* d_kda_conv_pool = nullptr;          // [n_slots, 3, 3, 12288]  (432 KiB/層)
    float* d_kda_conv_snap_pool = nullptr;     // [n_slots, 3, 3, 12288]  (432 KiB/層)
    float* d_kda_hist_pool = nullptr;          // [n_slots, kKdaHistFloatsPerLayer] (3.76 MiB/層, 0-copy rollback/tree)
    float* d_kda_conv_work = nullptr;          // [3, 3, 12288]           (432 KiB ツリー作業領域)
    float* d_kda_conv_w = nullptr;             // [3, 12288, 4]           (576 KiB 一時 conv_w)
    float* d_kda_fa_buf = nullptr;             // [kMaxStepTokens, 128]   (16 KiB f_a -> f_b VRAM 直結用)
    std::vector<float*> d_kda_tree_branch_s;    // ツリー分岐ネスト用 6 MiB/段 GPU スタック
    std::vector<float*> d_kda_tree_branch_conv; // ツリー分岐ネスト用 432 KiB/段 GPU スタック
    KdaFusedLayerParams kda_fused_params[kNumKdaLayers];

    // DSA 融合射影パラメータ + `g_sig = sigmoid(g_proj(x))` の VRAM 保持バッファ ([32, 12288] = 1.5 MiB)
    DsaFusedLayerParams dsa_fused_params[kNumDsaLayers];
    float* d_dsa_g_sig = nullptr;
    int32_t dsa_cached_g_layer = -1;
    int32_t dsa_cached_g_ntok = 0;
    // 局所 GPU 所有 DSA 圧縮 KV (各二次 GPU が担当 2〜3 層 = ~13.5 MiB のみ所有)
    bool dsa_owned[kNumDsaLayers] = {false};
    int32_t n_local_dsa_layers = 0;
    int32_t local_dsa_max_ctx = 0;

    // 1-Call 融合 Pre-MoE / Cached-Cur Shared MLP / Post-MoE 用 VRAM 共有バッファ (~1.75 MiB + 14 KiB/層)
    float* d_moe_cur_buf = nullptr;          // [kMaxStepTokens, kHiddenDim] (896 KiB: gate/down/shared 共通入力)
    float* d_moe_shared_buf = nullptr;       // [kMaxStepTokens, kHiddenDim] (896 KiB: shared_experts 出力 VRAM 保持)
    int32_t moe_cached_cur_ntok = 0;
    int32_t moe_cached_shared_ntok = 0;
    float* d_moe_routed_norm_w[kNumLayersTotal] = {nullptr}; // 事前登録 routed_expert_norm.weight (14 KiB/層)
    int32_t moe_routed_norm_dim[kNumLayersTotal] = {0};
    float* d_moe_norm_tmp = nullptr;         // 非登録フォールバック時の一時 norm 重みバッファ
    int32_t moe_norm_tmp_dim = 0;

    // 確保構成・安全空き下限 (kimi_v7_engine_create_ex で設定)
    size_t min_free_after_alloc_bytes = 0;       // 全確保・常駐登録時に常に残すべき安全空き VRAM (bytes)
    size_t act_buf_floats = kGpuActBufFloats;    // d_x_buf / d_y_buf の要素数 (主 GPU: 16M, 二次 GPU: 4M)
    bool has_streaming_slots = true;             // h_pin_w/s および d_w_slot/s を所有するか
    bool has_kv_kda_states = true;               // DSA KV キャッシュ + ホスト KDA 69 層状態を所有するか
    bool use_wmma = true;                        // sm_70+ FP16 WMMA 16x16x16 Tensor Core 経路有効フラグ
    int32_t wmma_mode = kWmmaModeV2SplitK;       // 0=SIMT, 1=WMMA-v1(TileK64), 2=WMMA-v2(TileK128+SplitK)
    bool use_fast_gemv_t1 = false;               // オプトイン T=1 高帯域 GEMV (`KIMI_V7_SPINE_FAST_GEMV=1`, 既定 OFF)
    int32_t sm_count = kDefaultGpuSmCount;       // デバイス SM 数 (Split-K 波数最適判定用, 例: GB10=48, sm_70=80)

    KimiV7FastEngine() {
        for (int i = 0; i < kNumKdaLayers; ++i) kda_pool_slot[i] = -1;
    }

    // HBM2 常駐 INT8-g128 行列キャッシュ (sm_70 向け DSpark + lm_head / GB10 Option A Spine 用)
    // 所有権: KimiV7FastEngine が所有し kimi_v7_engine_destroy で全 cudaFree。
    struct ResidentInt8Matrix {
        int32_t out_dim = 0;
        int32_t in_dim = 0;
        int8_t* d_w_i8 = nullptr;       // [out_dim, in_dim]
        float*  d_s_f32 = nullptr;      // [out_dim, in_dim / 128]
        float*  d_row_max_f32 = nullptr;// [out_dim] WMMA FP16 アンダーフロー回避用行最大スケール
    };
    std::vector<ResidentInt8Matrix> resident_int8;

    // HBM2 / VRAM 常駐 MXFP8 (F8_E4M3 + block-32 E8M0) 行列キャッシュ (93 層 Spine ゼロ転送実行用)
    // 所有権: KimiV7FastEngine が所有し kimi_v7_engine_destroy で全 cudaFree。
    struct ResidentMxfp8Matrix {
        int32_t  out_dim  = 0;
        int32_t  in_dim   = 0;
        uint8_t* d_w_fp8  = nullptr; // [out_dim, in_dim]
        uint8_t* d_s_e8m0 = nullptr; // [out_dim, in_dim / 32]
    };
    std::vector<ResidentMxfp8Matrix> resident_mxfp8;

    // HBM2 / VRAM 常駐 BF16 行列キャッシュ (Spine BF16 線形および DSA kv_b_proj [24576, 512] 共用)
    // 所有権: KimiV7FastEngine が所有し kimi_v7_engine_destroy で全 cudaFree。
    struct ResidentBf16Matrix {
        int32_t   out_dim  = 0;
        int32_t   in_dim   = 0;
        uint16_t* d_w_bf16 = nullptr; // [out_dim, in_dim]
    };
    std::vector<ResidentBf16Matrix> resident_bf16;

    // HBM2 / VRAM 常駐 FP32 行列キャッシュ (ルータ gate.weight / indexer.weights_proj F32 向け)
    struct ResidentF32Matrix {
        int32_t out_dim = 0;
        int32_t in_dim  = 0;
        float*  d_w_f32 = nullptr;    // [out_dim, in_dim]
    };
    std::vector<ResidentF32Matrix> resident_f32;

    // GB10 Option B オプトイン: 常駐 NVFP4 block-16 (E2M1 + FP8 E4M3fn + 行単位 FP32 row_scale2)
    // 所有権: KimiV7FastEngine が所有し kimi_v7_engine_destroy で全 cudaFree。
    struct ResidentNvfp4Matrix {
        int32_t  out_dim      = 0;
        int32_t  in_dim       = 0;
        uint8_t* d_w_nibbles  = nullptr; // [out_dim, in_dim / 2]
        uint8_t* d_sc_fp8     = nullptr; // [out_dim, in_dim / 16]
        float*   d_row_scale2 = nullptr; // [out_dim]
    };
    std::vector<ResidentNvfp4Matrix> resident_nvfp4;

    // 常駐登録済み VRAM 累計バイト数テレメトリ (登録成功時のみ加算)
    int64_t resident_mxfp8_bytes = 0;
    int64_t resident_bf16_bytes  = 0;
    int64_t resident_int8_bytes  = 0;
    int64_t resident_f32_bytes   = 0;
    int64_t resident_nvfp4_bytes = 0;
    bool    gb10_l2_pin_enabled  = false;

    // Wave V7.3 Track 1: 単一 GPU C++ 93 層シングルループ状態 (オプトイン遅延確保 -> 未使用時 VRAM 消費 0 B!)
    // 所有権: KimiV7FastEngine が所有し kimi_v7_engine_destroy で全解放。
    // 同期不変条件:
    //   - `single_copy_stream` は `ev_single_pre_done` 待機後に `d_single_pre_out` を D2H し、
    //     `kimi_fast_single_moe_pre_step` 復帰前に完了同期する (`d_single_pre_out` の上書き競合ゼロ)。
    //   - `h_pin_single_in` は `ev_single_h2d_done` 待機後にのみ CPU 書込みする (H2D 中の上書き競合ゼロ)。
    SingleLoopLayerParams single_loop_layers[kNumLayersTotal];
    float* d_single_out_res_norm_w = nullptr; // [7168] language_model.model.output_attn_res_norm.weight
    float* d_single_out_res_proj_w = nullptr; // [7168] language_model.model.output_attn_res_proj.weight
    float* d_single_final_norm_w   = nullptr; // [7168] language_model.model.norm.weight
    float* d_single_h_cur          = nullptr; // [32, 7168]     (896 KiB) 層間 GPU 常駐隠れ状態 h
    float* d_single_prefix_sum     = nullptr; // [32, 7168]     (896 KiB) AttnRes ブロック内累積和
    float* d_single_resi_stack     = nullptr; // [12, 32, 7168] (10.5 MiB) AttnRes ブロック退避スタック
    float* d_single_tmp_cur        = nullptr; // [32, 7168]     (896 KiB) Attention / Dense MLP / Finalize 正規化入力
    float* d_single_attn_out       = nullptr; // [32, 7168]     (896 KiB) Attention / MLP 出力バッファ
    float* d_single_pre_out        = nullptr; // [32, 896+3584] (560 KiB) gate + routed_down 非重複 D2H 出力
    float* h_pin_single_in         = nullptr; // [32, 7168]     (896 KiB) ピン留め非同期 H2D 入力ステージ
    cudaStream_t single_copy_stream = nullptr;
    cudaEvent_t  ev_single_pre_done = nullptr;
    cudaEvent_t  ev_single_h2d_done = nullptr;
    bool    single_h2d_event_armed  = false;
    int32_t single_step_n_tok       = 0;
    int32_t single_resi_stack_len   = 0;
    int64_t single_loop_state_bytes = 0;
    int64_t single_loop_norm_bytes  = 0;

    // オプトイン DFlash2 / DSpark ドラフタ GPU GQA Attention キャッシュ (遅延確保 -> 未使用時 VRAM 0 B)
    // 所有権: KimiV7FastEngine が所有し kimi_v7_engine_destroy で全解放。
    // 同期不変条件: すべての操作は `eng->compute_stream` 上で直列実行し、`kimi_fast_dspark_gqa_attn` 復帰前に
    // `h_out` への D2H 完了を `cudaStreamSynchronize(eng->compute_stream)` で保証する。
    float*  d_dspark_k         = nullptr; // [dspark_kv_layers, dspark_kv_cap, dspark_kv_heads, dspark_head_dim]
    float*  d_dspark_v         = nullptr; // [dspark_kv_layers, dspark_kv_cap, dspark_kv_heads, dspark_head_dim]
    float*  d_dspark_q         = nullptr; // [dspark_max_blk, dspark_max_q_heads, dspark_head_dim]
    float*  d_dspark_k_blk     = nullptr; // [dspark_max_blk, dspark_kv_heads, dspark_head_dim]
    float*  d_dspark_v_blk     = nullptr; // [dspark_max_blk, dspark_kv_heads, dspark_head_dim]
    float*  d_dspark_out       = nullptr; // [dspark_max_blk, dspark_max_q_heads, dspark_head_dim]
    int32_t dspark_kv_layers   = 0;
    int32_t dspark_kv_cap      = 0;
    int32_t dspark_kv_heads    = 0;
    int32_t dspark_head_dim    = 0;
    int32_t dspark_max_blk     = 0;
    int32_t dspark_max_q_heads = 0;
};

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

// Causal Conv1d + SiLU (ホスト側、状態フレーム更新付き、1 層 < 0.3 ms)
static void apply_kda_conv1d_silu_l2(
    const float* raw_in,       // [n_tok, 12288]
    const float* conv_w,       // [12288, 4]
    std::vector<float>& state, // [3, 12288]
    float* out_buf,            // [n_tok, 12288]
    int32_t n_tok,
    bool do_l2_norm) {
    for (int t = 0; t < n_tok; ++t) {
        const float* xt = raw_in + static_cast<size_t>(t) * kKdaInnerDim;
        float* ot = out_buf + static_cast<size_t>(t) * kKdaInnerDim;
        const float* s0 = state.data() + 0 * kKdaInnerDim;
        const float* s1 = state.data() + 1 * kKdaInnerDim;
        const float* s2 = state.data() + 2 * kKdaInnerDim;

        for (int c = 0; c < kKdaInnerDim; ++c) {
            const float* wc = conv_w + static_cast<size_t>(c) * kKdaConvKernel;
            const float v = s0[c] * wc[0] + s1[c] * wc[1] + s2[c] * wc[2] + xt[c] * wc[3];
            const float sig = 1.0f / (1.0f + std::exp(-std::min(std::max(v, -40.0f), 40.0f)));
            ot[c] = v * sig;
        }
        // Shift conv state: [s0, s1, s2] -> [s1, s2, xt]
        std::memmove(state.data(), state.data() + kKdaInnerDim, 2 * kKdaInnerDim * sizeof(float));
        std::memcpy(state.data() + 2 * kKdaInnerDim, xt, kKdaInnerDim * sizeof(float));

        if (do_l2_norm) {
            for (int h = 0; h < kNumHeads; ++h) {
                float* oh = ot + h * kKdaHeadDim;
                float n2 = 0.0f;
                for (int d = 0; d < kKdaHeadDim; ++d) n2 += oh[d] * oh[d];
                const float inv = 1.0f / std::sqrt(n2 + kRmsNormEps);
                for (int d = 0; d < kKdaHeadDim; ++d) oh[d] *= inv;
            }
        }
    }
}

static inline float* kda_resident_state_ptr(KimiV7FastEngine* eng, int32_t pslot) {
    return eng->d_kda_delta_s_pool + static_cast<size_t>(pslot) * kKdaStateElemsPerLayer;
}

static inline float* kda_resident_snap_ptr(KimiV7FastEngine* eng, int32_t pslot) {
    return eng->d_kda_delta_s_snap_pool + static_cast<size_t>(pslot) * kKdaStateElemsPerLayer;
}

static inline float* kda_resident_conv_ptr(KimiV7FastEngine* eng, int32_t pslot) {
    return eng->d_kda_conv_pool + static_cast<size_t>(pslot) * kKdaConvElemsPerLayer;
}

static inline float* kda_resident_conv_snap_ptr(KimiV7FastEngine* eng, int32_t pslot) {
    return eng->d_kda_conv_snap_pool + static_cast<size_t>(pslot) * kKdaConvElemsPerLayer;
}

static inline float* kda_hist_base_ptr(KimiV7FastEngine* eng, int32_t pslot) {
    return eng->d_kda_hist_pool + static_cast<size_t>(pslot) * kKdaHistFloatsPerLayer;
}

static inline float* kda_hist_q_ptr(KimiV7FastEngine* eng, int32_t pslot)    { return kda_hist_base_ptr(eng, pslot) + 0ULL * kKdaHistInnerElems; }
static inline float* kda_hist_k_ptr(KimiV7FastEngine* eng, int32_t pslot)    { return kda_hist_base_ptr(eng, pslot) + 1ULL * kKdaHistInnerElems; }
static inline float* kda_hist_v_ptr(KimiV7FastEngine* eng, int32_t pslot)    { return kda_hist_base_ptr(eng, pslot) + 2ULL * kKdaHistInnerElems; }
static inline float* kda_hist_g1_ptr(KimiV7FastEngine* eng, int32_t pslot)   { return kda_hist_base_ptr(eng, pslot) + 3ULL * kKdaHistInnerElems; }
static inline float* kda_hist_g2_ptr(KimiV7FastEngine* eng, int32_t pslot)   { return kda_hist_base_ptr(eng, pslot) + 4ULL * kKdaHistInnerElems; }
static inline float* kda_hist_beta_ptr(KimiV7FastEngine* eng, int32_t pslot) { return kda_hist_base_ptr(eng, pslot) + 5ULL * kKdaHistInnerElems; }

// ピン留めステージング経由の非同期 H2D / 同期 D2H (1 同期呼出につき 1 H2D 厳守で競合ゼロ)
static inline void h2d_floats_async(KimiV7FastEngine* eng, float* d_dst, const float* h_src, size_t n_floats) {
    const size_t bytes = n_floats * sizeof(float);
    if (eng->h_pin_act_in && n_floats <= kPinActStagingFloats) {
        std::memcpy(eng->h_pin_act_in, h_src, bytes);
        cudaMemcpyAsync(d_dst, eng->h_pin_act_in, bytes, cudaMemcpyHostToDevice, eng->compute_stream);
    } else {
        cudaMemcpyAsync(d_dst, h_src, bytes, cudaMemcpyHostToDevice, eng->compute_stream);
    }
}

static inline cudaError_t d2h_floats_sync(KimiV7FastEngine* eng, float* h_dst, const float* d_src, size_t n_floats) {
    const size_t bytes = n_floats * sizeof(float);
    if (eng->h_pin_act_out && n_floats <= kPinActStagingFloats) {
        cudaMemcpyAsync(eng->h_pin_act_out, d_src, bytes, cudaMemcpyDeviceToHost, eng->compute_stream);
        cudaError_t err = cudaStreamSynchronize(eng->compute_stream);
        if (err != cudaSuccess) return err;
        std::memcpy(h_dst, eng->h_pin_act_out, bytes);
        return cudaSuccess;
    }
    cudaMemcpyAsync(h_dst, d_src, bytes, cudaMemcpyDeviceToHost, eng->compute_stream);
    return cudaStreamSynchronize(eng->compute_stream);
}

static int32_t choose_wmma_split_k(
    const KimiV7FastEngine* eng,
    int32_t out_dim,
    int32_t in_dim,
    int32_t tile_k,
    int32_t t_cnt) {
    if (eng->wmma_mode < kWmmaModeV2SplitK || !eng->d_splitk_buf) return 1;
    if (in_dim < kWmmaSplitKMinInDim) return 1;
    const int32_t grid_n = (out_dim + kWmmaTileN64 - 1) / kWmmaTileN64;
    const int32_t sm_cnt = std::max(1, eng->sm_count);
    // SM 数に対して 4 波以上の CTA がある場合、または 2 波以上かつ K が中規模 (<6144) の場合は
    // Split-K 部分和書込＋縮約カーネル起動コストの方が高くつくため sk=1 を選択する (sm_70 (80 SM) は従来通り 256 上限)。
    const int32_t no_split_grid = std::min(kWmmaSplitKMaxGridN, sm_cnt * kWmmaSplitKMinWavesNoSplit);
    if (grid_n >= no_split_grid) return 1;
    if (grid_n >= sm_cnt * 2 && in_dim < kWmmaSplitKMidWaveMinInDim) return 1;
    const int32_t total_k_tiles = in_dim / tile_k;
    if (total_k_tiles < 4) return 1;
    int32_t sk = (kWmmaSplitKTargetCtas + grid_n - 1) / grid_n;
    if (sk < 2) return 1;
    if (sk > kWmmaSplitKMax) sk = kWmmaSplitKMax;
    if (sk > total_k_tiles / 2) sk = std::max(1, total_k_tiles / 2);
    const size_t need_per_sk = static_cast<size_t>(t_cnt) * static_cast<size_t>(out_dim);
    if (need_per_sk == 0) return 1;
    const size_t max_sk_by_buf = eng->d_splitk_floats / need_per_sk;
    if (max_sk_by_buf < 2ULL) return 1;
    if (static_cast<size_t>(sk) > max_sk_by_buf) sk = static_cast<int32_t>(max_sk_by_buf);
    return sk;
}

// T=1 高帯域 GEMV 用 決定論的 Split-K 分割数算出。
// 小 `out_dim` (`f_a_proj`, `b_proj`, `kv_a_proj`, `moe_gate`, `q_a_proj` 等) で SM 波数不足による
// 帯域未飽和を防ぎつつ、大 `out_dim` では縮約カーネル起動コストを避けて sk=1 を返す。
static int32_t choose_gemv_t1_split_k(
    const KimiV7FastEngine* eng,
    int32_t out_dim,
    int32_t in_dim,
    int32_t tile_k,
    int32_t rows_per_cta = kFastGemvT1RowsPerCta) {
    if (!eng->d_splitk_buf || out_dim <= 0 || in_dim < tile_k * 2) return 1;
    const int32_t grid_n = (out_dim + rows_per_cta - 1) / rows_per_cta;
    const int32_t sm_cnt = std::max(1, eng->sm_count);
    if (grid_n >= sm_cnt * kFastGemvT1SplitKMinWaves) return 1;
    const int32_t total_k_tiles = (in_dim + tile_k - 1) / tile_k;
    if (total_k_tiles < 2) return 1;
    const int32_t target_ctas = sm_cnt * kFastGemvT1SplitKTargetWaves;
    int32_t sk = (target_ctas + grid_n - 1) / grid_n;
    if (sk < 2) return 1;
    if (sk > kFastGemvT1SplitKMax) sk = kFastGemvT1SplitKMax;
    if (sk > total_k_tiles) sk = total_k_tiles;
    const size_t max_sk_by_buf = eng->d_splitk_floats / static_cast<size_t>(out_dim);
    if (max_sk_by_buf < 2ULL) return 1;
    if (static_cast<size_t>(sk) > max_sk_by_buf) sk = static_cast<int32_t>(max_sk_by_buf);
    return sk;
}

// デバイス完結 常駐線形ディスパッチャ (MXFP8 / BF16 共通・WMMA-v2 Split-K / v1 / SIMT 自動切替)
// 全カーネルを `stream` 上で非同期起動し、中間ホスト往復ゼロで VRAM 内連鎖を実現する。
static int32_t dispatch_resident_linear_dev(
    KimiV7FastEngine* eng,
    int32_t weight_kind,
    int32_t wid,
    const float* d_x,
    float* d_y,
    int32_t cur_t,
    cudaStream_t stream) {
    if (weight_kind == kWeightKindMxfp8) {
        if (wid < 0 || wid >= static_cast<int32_t>(eng->resident_mxfp8.size())) return -2;
        const auto& mat = eng->resident_mxfp8[static_cast<size_t>(wid)];
        const int32_t out_dim = mat.out_dim;
        const int32_t in_dim = mat.in_dim;
        const int32_t grid_simt = (out_dim + kLinearWarpsPerCta - 1) / kLinearWarpsPerCta;
        const int32_t grid_wmma = (out_dim + kWmmaTileN64 - 1) / kWmmaTileN64;
        const bool can_v2 = eng->use_wmma && (eng->wmma_mode >= kWmmaModeV2SplitK) &&
                            ((in_dim % kWmmaTileK128) == 0) && ((out_dim % kWmmaN) == 0);
        const bool can_v1 = eng->use_wmma && (eng->wmma_mode >= kWmmaModeV1Tile64) &&
                            ((in_dim % kWmmaTileK64) == 0) && ((out_dim % kWmmaN) == 0);

        for (int32_t t0 = 0; t0 < cur_t;) {
            const int32_t rem = cur_t - t0;
            if (can_v2 && rem >= 2) {
                const int32_t t_cnt = std::min(rem, kWmmaM);
                const int32_t sk = choose_wmma_split_k(eng, out_dim, in_dim, kWmmaTileK128, t_cnt);
                float* dst_ptr = (sk > 1) ? eng->d_splitk_buf : d_y;
                kimi_mxfp8_wmma_tile128_splitk_kernel<<<dim3(static_cast<unsigned int>(grid_wmma), static_cast<unsigned int>(sk)),
                                                        kWmmaCtaThreads, 0, stream>>>(
                    d_x, mat.d_w_fp8, mat.d_s_e8m0, dst_ptr, cur_t, out_dim, in_dim, t0, sk);
                if (sk > 1) {
                    const int32_t total_out = t_cnt * out_dim;
                    const unsigned int r_blocks = static_cast<unsigned int>((total_out + kElementwiseBlockThreads - 1) / kElementwiseBlockThreads);
                    kimi_splitk_reduce_kernel<<<r_blocks, kElementwiseBlockThreads, 0, stream>>>(
                        eng->d_splitk_buf, d_y, sk, t_cnt, out_dim, t0);
                }
                t0 += t_cnt;
            } else if (can_v1 && rem >= 2) {
                kimi_mxfp8_wmma_linear_kernel<<<grid_wmma, kWmmaCtaThreads, 0, stream>>>(
                    d_x, mat.d_w_fp8, mat.d_s_e8m0, d_y, cur_t, out_dim, in_dim, t0);
                t0 += std::min(rem, kWmmaM);
            } else if (rem == 1) {
                if (eng->use_fast_gemv_t1 && (in_dim & 31) == 0) {
                    const int32_t grid_fg = (out_dim + kFastGemvT1RowsPerCta - 1) / kFastGemvT1RowsPerCta;
                    const int32_t sk = choose_gemv_t1_split_k(eng, out_dim, in_dim, kFastGemvT1Mxfp8TileK, kFastGemvT1RowsPerCta);
                    float* dst_ptr = (sk > 1) ? eng->d_splitk_buf : d_y;
                    kimi_mxfp8_gemv_t1_fast_kernel<<<dim3(static_cast<unsigned int>(grid_fg), static_cast<unsigned int>(sk)),
                                                     kFastGemvT1ThreadsPerCta, 0, stream>>>(
                        d_x, mat.d_w_fp8, mat.d_s_e8m0, dst_ptr, out_dim, in_dim, t0, sk);
                    if (sk > 1) {
                        const unsigned int r_blocks = static_cast<unsigned int>((out_dim + kElementwiseBlockThreads - 1) / kElementwiseBlockThreads);
                        kimi_splitk_reduce_kernel<<<r_blocks, kElementwiseBlockThreads, 0, stream>>>(
                            eng->d_splitk_buf, d_y, sk, 1, out_dim, t0);
                    }
                } else {
                    kimi_mxfp8_linear_kernel<1><<<grid_simt, kLinearThreadsPerCta, 0, stream>>>(
                        d_x, mat.d_w_fp8, mat.d_s_e8m0, d_y, cur_t, out_dim, out_dim, 0, in_dim, t0);
                }
                t0 += 1;
            } else {
                kimi_mxfp8_linear_kernel<8><<<grid_simt, kLinearThreadsPerCta, 0, stream>>>(
                    d_x, mat.d_w_fp8, mat.d_s_e8m0, d_y, cur_t, out_dim, out_dim, 0, in_dim, t0);
                t0 += std::min(rem, kLinearTileTokens);
            }
        }
        return 0;
    }

    if (weight_kind == kWeightKindBf16) {
        if (wid < 0 || wid >= static_cast<int32_t>(eng->resident_bf16.size())) return -2;
        const auto& mat = eng->resident_bf16[static_cast<size_t>(wid)];
        const int32_t out_dim = mat.out_dim;
        const int32_t in_dim = mat.in_dim;
        const int32_t grid_simt = (out_dim + kLinearWarpsPerCta - 1) / kLinearWarpsPerCta;
        const int32_t grid_wmma = (out_dim + kWmmaTileN64 - 1) / kWmmaTileN64;
        const bool can_wmma = eng->use_wmma && (eng->wmma_mode >= kWmmaModeV1Tile64) &&
                              ((in_dim % kWmmaTileK64) == 0) && ((out_dim % kWmmaN) == 0);

        for (int32_t t0 = 0; t0 < cur_t;) {
            const int32_t rem = cur_t - t0;
            if (can_wmma && rem >= 2) {
                const int32_t t_cnt = std::min(rem, kWmmaM);
                const int32_t sk = choose_wmma_split_k(eng, out_dim, in_dim, kWmmaTileK64, t_cnt);
                float* dst_ptr = (sk > 1) ? eng->d_splitk_buf : d_y;
                kimi_bf16_wmma_linear_kernel<<<dim3(static_cast<unsigned int>(grid_wmma), static_cast<unsigned int>(sk)),
                                               kWmmaCtaThreads, 0, stream>>>(
                    d_x, mat.d_w_bf16, dst_ptr, cur_t, out_dim, in_dim, t0, sk);
                if (sk > 1) {
                    const int32_t total_out = t_cnt * out_dim;
                    const unsigned int r_blocks = static_cast<unsigned int>((total_out + kElementwiseBlockThreads - 1) / kElementwiseBlockThreads);
                    kimi_splitk_reduce_kernel<<<r_blocks, kElementwiseBlockThreads, 0, stream>>>(
                        eng->d_splitk_buf, d_y, sk, t_cnt, out_dim, t0);
                }
                t0 += t_cnt;
            } else if (rem == 1) {
                if (eng->use_fast_gemv_t1 && (in_dim & 7) == 0) {
                    const int32_t grid_fg = (out_dim + kFastGemvT1RowsPerCta - 1) / kFastGemvT1RowsPerCta;
                    const int32_t sk = choose_gemv_t1_split_k(eng, out_dim, in_dim, kFastGemvT1Bf16TileK);
                    float* dst_ptr = (sk > 1) ? eng->d_splitk_buf : d_y;
                    kimi_bf16_gemv_t1_fast_kernel<<<dim3(static_cast<unsigned int>(grid_fg), static_cast<unsigned int>(sk)),
                                                    kFastGemvT1ThreadsPerCta, 0, stream>>>(
                        d_x, mat.d_w_bf16, dst_ptr, out_dim, in_dim, t0, sk);
                    if (sk > 1) {
                        const unsigned int r_blocks = static_cast<unsigned int>((out_dim + kElementwiseBlockThreads - 1) / kElementwiseBlockThreads);
                        kimi_splitk_reduce_kernel<<<r_blocks, kElementwiseBlockThreads, 0, stream>>>(
                            eng->d_splitk_buf, d_y, sk, 1, out_dim, t0);
                    }
                } else {
                    kimi_bf16_linear_kernel<1><<<grid_simt, kLinearThreadsPerCta, 0, stream>>>(
                        d_x, mat.d_w_bf16, d_y, cur_t, out_dim, out_dim, 0, in_dim, t0);
                }
                t0 += 1;
            } else {
                kimi_bf16_linear_kernel<8><<<grid_simt, kLinearThreadsPerCta, 0, stream>>>(
                    d_x, mat.d_w_bf16, d_y, cur_t, out_dim, out_dim, 0, in_dim, t0);
                t0 += std::min(rem, kLinearTileTokens);
            }
        }
        return 0;
    }

    if (weight_kind == kWeightKindF32) {
        if (wid < 0 || wid >= static_cast<int32_t>(eng->resident_f32.size())) return -2;
        const auto& mat = eng->resident_f32[static_cast<size_t>(wid)];
        const int32_t out_dim = mat.out_dim;
        const int32_t in_dim = mat.in_dim;
        const int32_t grid_simt = (out_dim + kLinearWarpsPerCta - 1) / kLinearWarpsPerCta;
        for (int32_t t0 = 0; t0 < cur_t;) {
            const int32_t rem = cur_t - t0;
            if (rem == 1) {
                if (eng->use_fast_gemv_t1 && (in_dim & 3) == 0) {
                    const int32_t grid_fg = (out_dim + kFastGemvT1RowsPerCta - 1) / kFastGemvT1RowsPerCta;
                    const int32_t sk = choose_gemv_t1_split_k(eng, out_dim, in_dim, kFastGemvT1F32TileK);
                    float* dst_ptr = (sk > 1) ? eng->d_splitk_buf : d_y;
                    kimi_f32_gemv_t1_fast_kernel<<<dim3(static_cast<unsigned int>(grid_fg), static_cast<unsigned int>(sk)),
                                                   kFastGemvT1ThreadsPerCta, 0, stream>>>(
                        d_x, mat.d_w_f32, dst_ptr, out_dim, in_dim, t0, sk);
                    if (sk > 1) {
                        const unsigned int r_blocks = static_cast<unsigned int>((out_dim + kElementwiseBlockThreads - 1) / kElementwiseBlockThreads);
                        kimi_splitk_reduce_kernel<<<r_blocks, kElementwiseBlockThreads, 0, stream>>>(
                            eng->d_splitk_buf, d_y, sk, 1, out_dim, t0);
                    }
                } else {
                    kimi_f32_linear_kernel<1><<<grid_simt, kLinearThreadsPerCta, 0, stream>>>(
                        d_x, mat.d_w_f32, d_y, cur_t, out_dim, in_dim, t0);
                }
                t0 += 1;
            } else {
                kimi_f32_linear_kernel<8><<<grid_simt, kLinearThreadsPerCta, 0, stream>>>(
                    d_x, mat.d_w_f32, d_y, cur_t, out_dim, in_dim, t0);
                t0 += std::min(rem, kLinearTileTokens);
            }
        }
        return 0;
    }

    if (weight_kind == kWeightKindNvfp4) {
        if (wid < 0 || wid >= static_cast<int32_t>(eng->resident_nvfp4.size())) return -2;
        const auto& mat = eng->resident_nvfp4[static_cast<size_t>(wid)];
        const int32_t out_dim = mat.out_dim;
        const int32_t in_dim = mat.in_dim;
        const int32_t grid_simt = (out_dim + kLinearWarpsPerCta - 1) / kLinearWarpsPerCta;
        const int32_t grid_wmma = (out_dim + kWmmaTileN64 - 1) / kWmmaTileN64;
        const bool can_wmma_256 = eng->use_wmma && (eng->wmma_mode >= kWmmaModeV1Tile64) &&
                                  ((in_dim % kWmmaTileK256) == 0) && ((out_dim % kWmmaN) == 0);
        const bool can_wmma_128 = eng->use_wmma && (eng->wmma_mode >= kWmmaModeV1Tile64) &&
                                  ((in_dim % kWmmaTileK128) == 0) && ((out_dim % kWmmaN) == 0);
        for (int32_t t0 = 0; t0 < cur_t;) {
            const int32_t rem = cur_t - t0;
            if (can_wmma_256 && rem >= 2) {
                const int32_t t_cnt = std::min(rem, kWmmaM);
                const int32_t sk = choose_wmma_split_k(eng, out_dim, in_dim, kWmmaTileK256, t_cnt);
                float* dst_ptr = (sk > 1) ? eng->d_splitk_buf : d_y;
                kimi_nvfp4_b16_wmma_tile256_splitk_kernel<<<dim3(static_cast<unsigned int>(grid_wmma), static_cast<unsigned int>(sk)),
                                                            kWmmaCtaThreads, 0, stream>>>(
                    d_x, mat.d_w_nibbles, mat.d_sc_fp8, mat.d_row_scale2, dst_ptr, cur_t, out_dim, in_dim, t0, sk);
                if (sk > 1) {
                    const int32_t total_out = t_cnt * out_dim;
                    const unsigned int r_blocks = static_cast<unsigned int>((total_out + kElementwiseBlockThreads - 1) / kElementwiseBlockThreads);
                    kimi_splitk_reduce_kernel<<<r_blocks, kElementwiseBlockThreads, 0, stream>>>(
                        eng->d_splitk_buf, d_y, sk, t_cnt, out_dim, t0);
                }
                t0 += t_cnt;
            } else if (can_wmma_128 && rem >= 2) {
                const int32_t t_cnt = std::min(rem, kWmmaM);
                const int32_t sk = choose_wmma_split_k(eng, out_dim, in_dim, kWmmaTileK128, t_cnt);
                float* dst_ptr = (sk > 1) ? eng->d_splitk_buf : d_y;
                kimi_nvfp4_b16_wmma_splitk_kernel<<<dim3(static_cast<unsigned int>(grid_wmma), static_cast<unsigned int>(sk)),
                                                    kWmmaCtaThreads, 0, stream>>>(
                    d_x, mat.d_w_nibbles, mat.d_sc_fp8, mat.d_row_scale2, dst_ptr, cur_t, out_dim, in_dim, t0, sk);
                if (sk > 1) {
                    const int32_t total_out = t_cnt * out_dim;
                    const unsigned int r_blocks = static_cast<unsigned int>((total_out + kElementwiseBlockThreads - 1) / kElementwiseBlockThreads);
                    kimi_splitk_reduce_kernel<<<r_blocks, kElementwiseBlockThreads, 0, stream>>>(
                        eng->d_splitk_buf, d_y, sk, t_cnt, out_dim, t0);
                }
                t0 += t_cnt;
            } else if (rem == 1) {
                if (eng->use_fast_gemv_t1 && (in_dim & 31) == 0) {
                    const int32_t grid_fg = (out_dim + kFastGemvT1QRowsPerCta - 1) / kFastGemvT1QRowsPerCta;
                    const int32_t sk = choose_gemv_t1_split_k(eng, out_dim, in_dim, kFastGemvT1Nvfp4TileK, kFastGemvT1QRowsPerCta);
                    float* dst_ptr = (sk > 1) ? eng->d_splitk_buf : d_y;
                    kimi_nvfp4_b16_gemv_t1_fast_kernel<<<dim3(static_cast<unsigned int>(grid_fg), static_cast<unsigned int>(sk)),
                                                         kFastGemvT1QThreadsPerCta, 0, stream>>>(
                        d_x, mat.d_w_nibbles, mat.d_sc_fp8, mat.d_row_scale2, dst_ptr, out_dim, in_dim, t0, sk);
                    if (sk > 1) {
                        const unsigned int r_blocks = static_cast<unsigned int>((out_dim + kElementwiseBlockThreads - 1) / kElementwiseBlockThreads);
                        kimi_splitk_reduce_kernel<<<r_blocks, kElementwiseBlockThreads, 0, stream>>>(
                            eng->d_splitk_buf, d_y, sk, 1, out_dim, t0);
                    }
                } else {
                    kimi_nvfp4_b16_linear_kernel<1><<<grid_simt, kLinearThreadsPerCta, 0, stream>>>(
                        d_x, mat.d_w_nibbles, mat.d_sc_fp8, mat.d_row_scale2, d_y, cur_t, out_dim, in_dim, t0);
                }
                t0 += 1;
            } else {
                kimi_nvfp4_b16_linear_kernel<8><<<grid_simt, kLinearThreadsPerCta, 0, stream>>>(
                    d_x, mat.d_w_nibbles, mat.d_sc_fp8, mat.d_row_scale2, d_y, cur_t, out_dim, in_dim, t0);
                t0 += std::min(rem, kLinearTileTokens);
            }
        }
        return 0;
    }

    if (weight_kind == kWeightKindInt8) {
        if (wid < 0 || wid >= static_cast<int32_t>(eng->resident_int8.size())) return -2;
        const auto& mat = eng->resident_int8[static_cast<size_t>(wid)];
        const int32_t out_dim = mat.out_dim;
        const int32_t in_dim = mat.in_dim;
        const int32_t grid_simt = (out_dim + kLinearWarpsPerCta - 1) / kLinearWarpsPerCta;
        const int32_t grid_wmma = (out_dim + kWmmaTileN64 - 1) / kWmmaTileN64;
        const bool can_wmma = eng->use_wmma && (eng->wmma_mode >= kWmmaModeV1Tile64) &&
                              (mat.d_row_max_f32 != nullptr) &&
                              ((in_dim % kWmmaTileK128) == 0) && ((out_dim % kWmmaN) == 0);
        for (int32_t t0 = 0; t0 < cur_t;) {
            const int32_t rem = cur_t - t0;
            if (can_wmma && rem >= 2) {
                const int32_t t_cnt = std::min(rem, kWmmaM);
                const int32_t sk = choose_wmma_split_k(eng, out_dim, in_dim, kWmmaTileK128, t_cnt);
                float* dst_ptr = (sk > 1) ? eng->d_splitk_buf : d_y;
                kimi_int8_g128_wmma_splitk_kernel<<<dim3(static_cast<unsigned int>(grid_wmma), static_cast<unsigned int>(sk)),
                                                    kWmmaCtaThreads, 0, stream>>>(
                    d_x, mat.d_w_i8, mat.d_s_f32, mat.d_row_max_f32, dst_ptr, cur_t, out_dim, in_dim, t0, sk);
                if (sk > 1) {
                    const int32_t total_out = t_cnt * out_dim;
                    const unsigned int r_blocks = static_cast<unsigned int>((total_out + kElementwiseBlockThreads - 1) / kElementwiseBlockThreads);
                    kimi_splitk_reduce_kernel<<<r_blocks, kElementwiseBlockThreads, 0, stream>>>(
                        eng->d_splitk_buf, d_y, sk, t_cnt, out_dim, t0);
                }
                t0 += t_cnt;
            } else if (rem == 1) {
                if (eng->use_fast_gemv_t1 && (in_dim & 127) == 0) {
                    const int32_t grid_fg = (out_dim + kFastGemvT1RowsPerCta - 1) / kFastGemvT1RowsPerCta;
                    const int32_t sk = choose_gemv_t1_split_k(eng, out_dim, in_dim, kFastGemvT1Int8TileK, kFastGemvT1RowsPerCta);
                    float* dst_ptr = (sk > 1) ? eng->d_splitk_buf : d_y;
                    kimi_int8_g128_gemv_t1_fast_kernel<<<dim3(static_cast<unsigned int>(grid_fg), static_cast<unsigned int>(sk)),
                                                         kFastGemvT1ThreadsPerCta, 0, stream>>>(
                        d_x, mat.d_w_i8, mat.d_s_f32, dst_ptr, out_dim, in_dim, t0, sk);
                    if (sk > 1) {
                        const unsigned int r_blocks = static_cast<unsigned int>((out_dim + kElementwiseBlockThreads - 1) / kElementwiseBlockThreads);
                        kimi_splitk_reduce_kernel<<<r_blocks, kElementwiseBlockThreads, 0, stream>>>(
                            eng->d_splitk_buf, d_y, sk, 1, out_dim, t0);
                    }
                } else {
                    kimi_int8_g128_linear_kernel<1><<<grid_simt, kLinearThreadsPerCta, 0, stream>>>(
                        d_x, mat.d_w_i8, mat.d_s_f32, d_y, cur_t, out_dim, in_dim, t0);
                }
                t0 += 1;
            } else {
                kimi_int8_g128_linear_kernel<8><<<grid_simt, kLinearThreadsPerCta, 0, stream>>>(
                    d_x, mat.d_w_i8, mat.d_s_f32, d_y, cur_t, out_dim, in_dim, t0);
                t0 += std::min(rem, kLinearTileTokens);
            }
        }
        return 0;
    }
    return -1;
}

static bool get_resident_weight_dims(
    const KimiV7FastEngine* eng,
    int32_t kind,
    int32_t wid,
    int32_t* out_dim,
    int32_t* in_dim) {
    if (kind == kWeightKindMxfp8) {
        if (wid < 0 || wid >= static_cast<int32_t>(eng->resident_mxfp8.size())) return false;
        const auto& m = eng->resident_mxfp8[static_cast<size_t>(wid)];
        *out_dim = m.out_dim; *in_dim = m.in_dim;
        return true;
    }
    if (kind == kWeightKindBf16) {
        if (wid < 0 || wid >= static_cast<int32_t>(eng->resident_bf16.size())) return false;
        const auto& m = eng->resident_bf16[static_cast<size_t>(wid)];
        *out_dim = m.out_dim; *in_dim = m.in_dim;
        return true;
    }
    if (kind == kWeightKindF32) {
        if (wid < 0 || wid >= static_cast<int32_t>(eng->resident_f32.size())) return false;
        const auto& m = eng->resident_f32[static_cast<size_t>(wid)];
        *out_dim = m.out_dim; *in_dim = m.in_dim;
        return true;
    }
    if (kind == kWeightKindNvfp4) {
        if (wid < 0 || wid >= static_cast<int32_t>(eng->resident_nvfp4.size())) return false;
        const auto& m = eng->resident_nvfp4[static_cast<size_t>(wid)];
        *out_dim = m.out_dim; *in_dim = m.in_dim;
        return true;
    }
    if (kind == kWeightKindInt8) {
        if (wid < 0 || wid >= static_cast<int32_t>(eng->resident_int8.size())) return false;
        const auto& m = eng->resident_int8[static_cast<size_t>(wid)];
        *out_dim = m.out_dim; *in_dim = m.in_dim;
        return true;
    }
    return false;
}

static bool validate_resident_weight_dims(
    const KimiV7FastEngine* eng,
    int32_t kind,
    int32_t wid,
    int32_t expected_out,
    int32_t expected_in) {
    int32_t od = 0, id = 0;
    return get_resident_weight_dims(eng, kind, wid, &od, &id) && (od == expected_out) && (id == expected_in);
}

// 100% GPU デバイス履歴リプレイ (rollback / commit_tree_path 共通、ホストコピーゼロ)
static void run_kda_device_replay(
    KimiV7FastEngine* eng,
    int32_t kslot,
    int32_t pslot,
    const KdaNodeIdList& node_ids,
    int32_t n_pick) {
    if (n_pick <= 0) return;
    const KdaFusedLayerParams& fp = eng->kda_fused_params[kslot];
    const size_t total_inner = static_cast<size_t>(n_pick) * kKdaInnerDim;
    const unsigned int g_blocks = static_cast<unsigned int>((total_inner + kElementwiseBlockThreads - 1ULL) / kElementwiseBlockThreads);
    kimi_kda_gather_nodes_kernel<<<g_blocks, kElementwiseBlockThreads, 0, eng->compute_stream>>>(
        kda_hist_q_ptr(eng, pslot), kda_hist_k_ptr(eng, pslot), kda_hist_v_ptr(eng, pslot),
        kda_hist_g1_ptr(eng, pslot), kda_hist_g2_ptr(eng, pslot), kda_hist_beta_ptr(eng, pslot),
        eng->d_kda_q, eng->d_kda_k, eng->d_kda_v, eng->d_kda_g1, eng->d_kda_g2, eng->d_kda_beta,
        node_ids, n_pick);
    kimi_kda_conv1d_silu_l2_kernel<<<dim3(kNumHeads, kKdaConvNumStreams), kKdaHeadDim, 0, eng->compute_stream>>>(
        eng->d_kda_q, eng->d_kda_k, eng->d_kda_v, fp.d_conv_w, kda_resident_conv_ptr(eng, pslot), n_pick);
    kimi_kda_delta_recurrence_kernel<<<kNumHeads, kKdaDeltaBlockThreads, 0, eng->compute_stream>>>(
        eng->d_kda_q, eng->d_kda_k, eng->d_kda_v, eng->d_kda_g1, eng->d_kda_beta,
        fp.d_o_norm_w, eng->d_kda_g2, kda_resident_state_ptr(eng, pslot), eng->d_kda_out, n_pick);
}

// KDA Adaptive Tree 共通実行ヘルパ (kimi_v7_engine_kda_layer_fused_tree_step /
// kimi_fast_single_kda_layer_tree_step 両経路でビット同一実行を保証する)。
//   - 前提条件: `h_q/h_k/h_v/h_g1/h_g2/h_beta` が計算済み、`plan` が検証済み。
//   - 状態不変条件: `kda_resident_state_ptr` / `kda_resident_conv_ptr` は一切変更せず
//     読み取り専用で参照し、スナップショットへ 1 回だけ非同期退避する。
//   - 失敗条件: depth >= 3 の退避バッファ確保失敗時またはテープ長超過時は負コードを返す。
static int32_t run_kda_fused_tree_conv_and_delta(
    KimiV7FastEngine* eng,
    int32_t kslot,
    int32_t pslot,
    const KisnTreeVerifyPlan* plan,
    cudaStream_t cst) {
    const KdaFusedLayerParams& fp = eng->kda_fused_params[kslot];
    const int32_t n_nodes = plan->n_nodes;
    float* h_q    = kda_hist_q_ptr(eng, pslot);
    float* h_k    = kda_hist_k_ptr(eng, pslot);
    float* h_v    = kda_hist_v_ptr(eng, pslot);
    float* h_g1   = kda_hist_g1_ptr(eng, pslot);
    float* h_g2   = kda_hist_g2_ptr(eng, pslot);
    float* h_beta = kda_hist_beta_ptr(eng, pslot);

    // 1) スナップショット退避 (rollback / commit_tree_path 契約維持、d_kda_s / conv_work コピー不要!)
    cudaMemcpyAsync(kda_resident_snap_ptr(eng, pslot), kda_resident_state_ptr(eng, pslot),
                    kKdaStateBytesPerLayer, cudaMemcpyDeviceToDevice, cst);
    cudaMemcpyAsync(kda_resident_conv_snap_ptr(eng, pslot), kda_resident_conv_ptr(eng, pslot),
                    kKdaConvBytesPerLayer, cudaMemcpyDeviceToDevice, cst);

    // 2) CPU 側で極小 DFS 命令テープ (< 0.5 us) と親配列を構築
    KdaTreeParentPod parents{};
    int32_t child_cnt[kKimiTreeMaxNodes] = {0};
    int32_t child_list[kKimiTreeMaxNodes][kKimiTreeMaxNodes];
    parents.parent_idx[0] = -1;
    for (int32_t i = 1; i < n_nodes; ++i) {
        const int32_t p = plan->parent_idx[i];
        parents.parent_idx[i] = p;
        child_list[p][child_cnt[p]++] = i;
    }

    KdaTreeDfsTape tape{};
    tape.n_ops = 0;
    int32_t max_slots_needed = 0;
    bool tape_overflow = false;
    auto emit = [&](uint8_t op, uint8_t arg) {
        if (tape.n_ops >= kKdaTreeMaxTapeOps) {
            tape_overflow = true;
            return;
        }
        tape.op[tape.n_ops]  = op;
        tape.arg[tape.n_ops] = arg;
        ++tape.n_ops;
    };
    auto build_dfs = [&](auto&& self, int32_t u, int32_t depth) -> void {
        emit(kKdaTreeTapeOpStep, static_cast<uint8_t>(u));
        const int32_t cc = child_cnt[u];
        if (cc == 1) {
            self(self, child_list[u][0], depth);
        } else if (cc > 1) {
            if (depth + 1 > max_slots_needed) max_slots_needed = depth + 1;
            emit(kKdaTreeTapeOpSave, static_cast<uint8_t>(depth));
            for (int32_t ci = 0; ci < cc; ++ci) {
                if (ci > 0) emit(kKdaTreeTapeOpRestore, static_cast<uint8_t>(depth));
                self(self, child_list[u][ci], depth + 1);
            }
        }
    };
    build_dfs(build_dfs, 0, 0);
    if (tape_overflow) return -3;

    // 3) depth >= 2 の分岐がある場合のみ退避スロットを遅延確保 (通常ツリーは depth<=1 で追加 VRAM 0 B)
    KdaTreeSpillPtrs spill_ptrs{};
    for (int i = 0; i < kKdaTreeMaxSpillSlots; ++i) spill_ptrs.ptrs[i] = nullptr;
    const int32_t spill_needed = std::max(0, max_slots_needed - kKdaTreeRegBranchSlots);
    if (spill_needed > kKdaTreeMaxSpillSlots) return -3;
    while (static_cast<int32_t>(eng->d_kda_tree_branch_s.size()) < spill_needed) {
        float* tmp_s = nullptr;
        if (cudaMalloc(&tmp_s, kKdaStateBytesPerLayer) != cudaSuccess) return -3;
        eng->d_kda_tree_branch_s.push_back(tmp_s);
    }
    for (int32_t si = 0; si < spill_needed; ++si) {
        spill_ptrs.ptrs[si] = eng->d_kda_tree_branch_s[static_cast<size_t>(si)];
    }

    // 4) 1 起動 Tree Conv1d (h_q/k/v 読取専用 -> d_kda_q/k/v 書込) + 1 起動 Tree Gated Delta (-> d_y_buf)
    kimi_kda_conv1d_tree_kernel<<<dim3(kNumHeads, kKdaConvNumStreams), kKdaHeadDim, 0, cst>>>(
        h_q, h_k, h_v, fp.d_conv_w, kda_resident_conv_ptr(eng, pslot),
        eng->d_kda_q, eng->d_kda_k, eng->d_kda_v, parents, n_nodes);
    kimi_kda_delta_tree_kernel<<<kNumHeads, kKdaDeltaBlockThreads, 0, cst>>>(
        eng->d_kda_q, eng->d_kda_k, eng->d_kda_v, h_g1, h_beta,
        fp.d_o_norm_w, h_g2, kda_resident_state_ptr(eng, pslot), eng->d_y_buf,
        tape, spill_ptrs);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

static size_t compute_missing_kda_scratch_bytes(const KimiV7FastEngine* eng) {
    size_t b = 0;
    if (!eng->d_kda_s)         b += kKdaStateBytesPerLayer;
    if (!eng->d_kda_q)         b += static_cast<size_t>(kMaxStepTokens) * kKdaInnerDim * sizeof(float);
    if (!eng->d_kda_k)         b += static_cast<size_t>(kMaxStepTokens) * kKdaInnerDim * sizeof(float);
    if (!eng->d_kda_v)         b += static_cast<size_t>(kMaxStepTokens) * kKdaInnerDim * sizeof(float);
    if (!eng->d_kda_g1)        b += static_cast<size_t>(kMaxStepTokens) * kKdaInnerDim * sizeof(float);
    if (!eng->d_kda_beta)      b += static_cast<size_t>(kMaxStepTokens) * kNumHeads * sizeof(float);
    if (!eng->d_kda_onorm)     b += static_cast<size_t>(kKdaHeadDim) * sizeof(float);
    if (!eng->d_kda_g2)        b += static_cast<size_t>(kMaxStepTokens) * kKdaInnerDim * sizeof(float);
    if (!eng->d_kda_out)       b += static_cast<size_t>(kMaxStepTokens) * kKdaInnerDim * sizeof(float);
    if (!eng->d_kda_conv_work) b += kKdaConvBytesPerLayer;
    if (!eng->d_kda_conv_w)    b += kKdaConvWeightBytesAll;
    if (!eng->d_kda_fa_buf)    b += static_cast<size_t>(kMaxStepTokens) * kKdaFaDim * sizeof(float);
    return b;
}

static bool ensure_kda_scratch_buffers_gpu(KimiV7FastEngine* eng) {
    auto alloc_if_null = [](float** ptr, size_t bytes) -> bool {
        if (*ptr) return true;
        return cudaMalloc(ptr, bytes) == cudaSuccess;
    };
    return alloc_if_null(&eng->d_kda_s, kKdaStateBytesPerLayer) &&
           alloc_if_null(&eng->d_kda_q, static_cast<size_t>(kMaxStepTokens) * kKdaInnerDim * sizeof(float)) &&
           alloc_if_null(&eng->d_kda_k, static_cast<size_t>(kMaxStepTokens) * kKdaInnerDim * sizeof(float)) &&
           alloc_if_null(&eng->d_kda_v, static_cast<size_t>(kMaxStepTokens) * kKdaInnerDim * sizeof(float)) &&
           alloc_if_null(&eng->d_kda_g1, static_cast<size_t>(kMaxStepTokens) * kKdaInnerDim * sizeof(float)) &&
           alloc_if_null(&eng->d_kda_beta, static_cast<size_t>(kMaxStepTokens) * kNumHeads * sizeof(float)) &&
           alloc_if_null(&eng->d_kda_onorm, static_cast<size_t>(kKdaHeadDim) * sizeof(float)) &&
           alloc_if_null(&eng->d_kda_g2, static_cast<size_t>(kMaxStepTokens) * kKdaInnerDim * sizeof(float)) &&
           alloc_if_null(&eng->d_kda_out, static_cast<size_t>(kMaxStepTokens) * kKdaInnerDim * sizeof(float)) &&
           alloc_if_null(&eng->d_kda_conv_work, kKdaConvBytesPerLayer) &&
           alloc_if_null(&eng->d_kda_conv_w, kKdaConvWeightBytesAll) &&
           alloc_if_null(&eng->d_kda_fa_buf, static_cast<size_t>(kMaxStepTokens) * kKdaFaDim * sizeof(float));
}

static void upload_kda_conv_weights_gpu(
    KimiV7FastEngine* eng,
    const float* q_conv_w,
    const float* k_conv_w,
    const float* v_conv_w) {
    const size_t one_bytes = kKdaConvWeightElemsOne * sizeof(float);
    cudaMemcpy(eng->d_kda_conv_w + 0 * kKdaConvWeightElemsOne, q_conv_w, one_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(eng->d_kda_conv_w + 1 * kKdaConvWeightElemsOne, k_conv_w, one_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(eng->d_kda_conv_w + 2 * kKdaConvWeightElemsOne, v_conv_w, one_bytes, cudaMemcpyHostToDevice);
}

// KDA 1 層分の Conv1d + SiLU + L2 + Gated Delta Rule 再帰を実行する。
// - `d_state_override == nullptr`: 従来通り CPU `apply_kda_conv1d_silu_l2` + ホスト `st.delta_s` (6 MiB H2D/D2H)。
// - `d_state_override != nullptr && d_conv_override != nullptr`:
//   GPU `kimi_kda_conv1d_silu_l2_kernel` -> `kimi_kda_delta_recurrence_kernel` を同一ストリーム上で
//   連続起動し、CPU 単スレッド `expf` / `memmove` と 6 MiB 往復を完全廃止する。
static void run_kda_gpu_core(
    KimiV7FastEngine* eng,
    KdaLayerState& st,
    float* d_state_override,
    float* d_conv_override,
    bool conv_w_preloaded,
    const float* q_raw, const float* k_raw, const float* v_raw,
    const float* q_conv_w, const float* k_conv_w, const float* v_conv_w,
    const float* g1, const float* beta, const float* o_norm_w, const float* g2,
    float* out_gated,
    int32_t n_tok) {
    const size_t inner_elems = static_cast<size_t>(n_tok) * kKdaInnerDim;
    float* state_ptr = d_state_override ? d_state_override : eng->d_kda_s;

    if (d_conv_override) {
        if (!conv_w_preloaded) {
            upload_kda_conv_weights_gpu(eng, q_conv_w, k_conv_w, v_conv_w);
        }
        cudaMemcpy(eng->d_kda_q, q_raw, inner_elems * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(eng->d_kda_k, k_raw, inner_elems * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(eng->d_kda_v, v_raw, inner_elems * sizeof(float), cudaMemcpyHostToDevice);
        kimi_kda_conv1d_silu_l2_kernel<<<dim3(kNumHeads, kKdaConvNumStreams), kKdaHeadDim>>>(
            eng->d_kda_q, eng->d_kda_k, eng->d_kda_v, eng->d_kda_conv_w, d_conv_override, n_tok);
    } else {
        std::vector<float> q_prep(inner_elems), k_prep(inner_elems), v_prep(inner_elems);
        apply_kda_conv1d_silu_l2(q_raw, q_conv_w, st.conv_q, q_prep.data(), n_tok, true);
        apply_kda_conv1d_silu_l2(k_raw, k_conv_w, st.conv_k, k_prep.data(), n_tok, true);
        apply_kda_conv1d_silu_l2(v_raw, v_conv_w, st.conv_v, v_prep.data(), n_tok, false);
        cudaMemcpy(eng->d_kda_q, q_prep.data(), inner_elems * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(eng->d_kda_k, k_prep.data(), inner_elems * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(eng->d_kda_v, v_prep.data(), inner_elems * sizeof(float), cudaMemcpyHostToDevice);
    }

    if (!d_state_override) {
        cudaMemcpy(eng->d_kda_s, st.delta_s.data(), kKdaStateBytesPerLayer, cudaMemcpyHostToDevice);
    }
    cudaMemcpy(eng->d_kda_g1, g1, inner_elems * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(eng->d_kda_beta, beta, static_cast<size_t>(n_tok) * kNumHeads * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(eng->d_kda_onorm, o_norm_w, kKdaHeadDim * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(eng->d_kda_g2, g2, inner_elems * sizeof(float), cudaMemcpyHostToDevice);

    kimi_kda_delta_recurrence_kernel<<<kNumHeads, kKdaDeltaBlockThreads>>>(
        eng->d_kda_q, eng->d_kda_k, eng->d_kda_v, eng->d_kda_g1, eng->d_kda_beta,
        eng->d_kda_onorm, eng->d_kda_g2, state_ptr, eng->d_kda_out, n_tok);

    if (!d_state_override) {
        cudaMemcpy(st.delta_s.data(), eng->d_kda_s, kKdaStateBytesPerLayer, cudaMemcpyDeviceToHost);
    }
    if (out_gated) {
        cudaMemcpy(out_gated, eng->d_kda_out, inner_elems * sizeof(float), cudaMemcpyDeviceToHost);
    }
    st.cur_ctx_len += n_tok;
}

// 単一 DSA 層のページ別 Lightning Indexer 最大スコアを算出し、最大値で正規化して返す
static void compute_single_dsa_page_scores(
    const float* iq_anchor,         // [32, 128]
    const float* iw_anchor,         // [32]
    const float* ik_hist,           // [ctx_len, 128]
    int32_t ctx_len,
    int32_t page_size,
    std::vector<float>& out_scores) {
    const int32_t n_pages = (ctx_len + page_size - 1) / page_size;
    out_scores.assign(n_pages, 0.0f);
    float max_sc = 0.0f;
    for (int32_t s = 0; s < ctx_len; ++s) {
        const float* ik = ik_hist + static_cast<size_t>(s) * kIdxHeadDim;
        float sc = 0.0f;
        for (int32_t h = 0; h < kIdxNumHeads; ++h) {
            const float* iq = iq_anchor + static_cast<size_t>(h) * kIdxHeadDim;
            float dot = 0.0f;
            for (int32_t d = 0; d < kIdxHeadDim; ++d) dot += iq[d] * ik[d];
            if (dot > 0.0f) sc += iw_anchor[h] * dot;
        }
        const int32_t p = s / page_size;
        if (sc > out_scores[p]) out_scores[p] = sc;
        if (sc > max_sc) max_sc = sc;
    }
    if (max_sc > 1e-12f) {
        const float inv = 1.0f / max_sc;
        for (int32_t p = 0; p < n_pages; ++p) out_scores[p] *= inv;
    }
}

// 直近最大 4 DSA 層 (本番 L83/L87/L91/L92) の正規化 Lightning Indexer スコアを集約し、
// page 0 シンク + 末尾ページ + 上位命中ページ p および前方隣接ページ p+1 を選出する。
static void refresh_aggregated_dspark_top_pages(
    KimiV7FastEngine* eng,
    int32_t anchor_ctx_len) {
    eng->n_selected_pages = 0;
    const int32_t page_size = eng->page_size_tokens;
    if (anchor_ctx_len <= 0 || page_size <= 0) return;

    const int32_t n_pages = (anchor_ctx_len + page_size - 1) / page_size;
    const int32_t max_pages = std::min(kKimiDsparkMaxSelectedPages,
                                       std::max(1, kKimiDsparkDefaultBudgetTok / page_size));
    if (n_pages <= max_pages) {
        for (int32_t p = 0; p < n_pages; ++p) eng->h_l92_top_page_ids[p] = p;
        eng->n_selected_pages = n_pages;
        if (eng->d_l92_top_page_ids != nullptr) {
            cudaSetDevice(eng->gpu_idx);
            cudaMemcpy(eng->d_l92_top_page_ids, eng->h_l92_top_page_ids,
                       static_cast<size_t>(n_pages) * sizeof(int32_t), cudaMemcpyHostToDevice);
        }
        return;
    }

    // export_dsa_slot 以下で現在 ctx_len == anchor_ctx_len かつスナップショットを持つ
    // 直近最大 eng->top_page_agg_layers 層 (既定 4 層) のページスコアを加算集約
    std::vector<float> agg_scores(n_pages, 0.0f);
    int32_t contributed = 0;
    for (int32_t s = eng->export_dsa_slot; s >= 0 && contributed < eng->top_page_agg_layers; --s) {
        if (eng->dsa_layer_ctx[s] != anchor_ctx_len) continue;
        const int32_t offset = anchor_ctx_len - eng->dsa_snap_prev_len[s] - 1;
        if (offset < 0 || offset >= eng->dsa_snap_n_tok[s]) continue;
        const size_t need_iq = static_cast<size_t>(offset + 1) * kIdxNumHeads * kIdxHeadDim;
        const size_t need_iw = static_cast<size_t>(offset + 1) * kIdxNumHeads;
        const size_t need_ik = static_cast<size_t>(anchor_ctx_len) * kIdxHeadDim;
        if (eng->dsa_snap_iq[s].size() < need_iq ||
            eng->dsa_snap_iw[s].size() < need_iw ||
            eng->h_dsa_ik[s].size() < need_ik) {
            continue;
        }
        const float* iq_a = eng->dsa_snap_iq[s].data() +
                            static_cast<size_t>(offset) * kIdxNumHeads * kIdxHeadDim;
        const float* iw_a = eng->dsa_snap_iw[s].data() +
                            static_cast<size_t>(offset) * kIdxNumHeads;
        std::vector<float> layer_sc;
        compute_single_dsa_page_scores(iq_a, iw_a, eng->h_dsa_ik[s].data(),
                                       anchor_ctx_len, page_size, layer_sc);
        for (int32_t p = 0; p < n_pages; ++p) agg_scores[p] += layer_sc[p];
        ++contributed;
    }

    std::vector<std::pair<float, int32_t>> page_scores(n_pages);
    for (int32_t p = 0; p < n_pages; ++p) page_scores[p] = {agg_scores[p], p};

    std::vector<uint8_t> chosen(n_pages, 0);
    std::vector<int32_t> picked;
    auto try_add = [&](int32_t p) {
        if (p >= 0 && p < n_pages && !chosen[p] && static_cast<int32_t>(picked.size()) < max_pages) {
            chosen[p] = 1;
            picked.push_back(p);
        }
    };

    // 必須アンカー: page 0 (Attention sink) + 末尾ページ (直近文脈)
    try_add(0);
    try_add(n_pages - 1);

    // 高スコアページ p と前方隣接ページ p+1 をペアで優先確保 (投機予測の境界落ち防止!)
    std::sort(page_scores.begin(), page_scores.end(),
              [](const auto& a, const auto& b) {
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
    for (int32_t i = 0; i < eng->n_selected_pages; ++i) eng->h_l92_top_page_ids[i] = picked[i];
    if (eng->d_l92_top_page_ids != nullptr) {
        cudaSetDevice(eng->gpu_idx);
        cudaMemcpy(eng->d_l92_top_page_ids, eng->h_l92_top_page_ids,
                   static_cast<size_t>(eng->n_selected_pages) * sizeof(int32_t), cudaMemcpyHostToDevice);
    }
}

#if defined(__linux__)
// `/proc/meminfo` (または任意パス) から `MemAvailable: <KiB> kB` をバイト単位で読み取る。
// 見つからない・不正値時は 0 を返す。
static inline size_t parse_memavailable_bytes_from_file(const char* meminfo_path) {
    if (!meminfo_path || meminfo_path[0] == '\0') return 0u;
    std::FILE* fp = std::fopen(meminfo_path, "r");
    if (!fp) return 0u;
    size_t avail_bytes = 0u;
    char line[256];
    while (std::fgets(line, sizeof(line), fp) != nullptr) {
        if (std::strncmp(line, "MemAvailable:", 13u) == 0) {
            unsigned long long kib = 0ULL;
            if (std::sscanf(line + 13, "%llu", &kib) == 1) {
                avail_bytes = static_cast<size_t>(kib) * 1024ULL;
            }
            break;
        }
    }
    std::fclose(fp);
    return avail_bytes;
}
#endif

// GB10 Unified Memory (`cudaDevAttrIntegrated == 1`) の `cudaMemGetInfo` 過小報告対策:
//   - Linux 統合メモリ GPU では `cudaMemGetInfo` が回収可能ページキャッシュ除外の `MemFree` のみを
//     返すため、`/proc/meminfo` の `MemAvailable` を参照して `min(vtot, max(vfree, MemAvailable))` を返す。
//   - 離散 GPU (Discrete PCIe GPUs 等, `is_integrated == 0`) では 1 バイトも動作変更しない。
static inline cudaError_t query_device_free_bytes_unified_aware(
    int32_t gpu_idx,
    size_t* out_free,
    size_t* out_total) {
    size_t vfree = 0u;
    size_t vtot = 0u;
    const cudaError_t err = cudaMemGetInfo(&vfree, &vtot);
    if (err != cudaSuccess) {
        if (out_free) *out_free = 0u;
        if (out_total) *out_total = 0u;
        return err;
    }
#if defined(__linux__)
    int is_integrated = 0;
    if (cudaDeviceGetAttribute(&is_integrated, cudaDevAttrIntegrated, gpu_idx) == cudaSuccess &&
        is_integrated != 0) {
        const size_t mem_avail_bytes = parse_memavailable_bytes_from_file("/proc/meminfo");
        if (mem_avail_bytes > vfree) {
            vfree = std::min(vtot, mem_avail_bytes);
        }
    } else {
        (void)cudaGetLastError();
    }
#else
    (void)gpu_idx;
#endif
    if (out_free) *out_free = vfree;
    if (out_total) *out_total = vtot;
    return cudaSuccess;
}

}  // namespace

extern "C" {

void kimi_v7_engine_destroy(void* handle);

// 拡張エンジン生成 API (オプトイン):
//   - 複数 GPU 100% VRAM 常駐 Spine 構成向けに安全空き VRAM 下限・ストリーミングスロット・
//     KV/KDA 状態バッファの確保有無を GPU ごとに制御する。
//   - min_free_mib <= 0: 既定 VRAM safety headroom guard (sm_70: 1024 MiB, sm_86+: 2048 MiB)。
//     複数専用 GPU では 256〜512 MiB 等を明示指定可能。
//   - alloc_streaming_slots == 0: 純常駐 Spine GPU 向けに 68 MiB の h_pin / d_w_slot を省略。
//   - alloc_kv_kda_states == 0: 二次 Spine GPU 向けに 132 MiB DSA KV + KDA 一時 VRAM +
//     ~444–888 MiB ホスト KDA 状態を省略し、d_x_buf/d_y_buf も 16 MiB (4M floats) へ縮小する。
void* kimi_v7_engine_create_ex(
    int32_t gpu_idx,
    int32_t max_ctx_len,
    int32_t enable_lock_file,
    int32_t min_free_mib,
    int32_t alloc_streaming_slots,
    int32_t alloc_kv_kda_states) {
    if (cudaSetDevice(gpu_idx) != cudaSuccess) return nullptr;
    auto* eng = new KimiV7FastEngine();
    eng->gpu_idx = gpu_idx;
    eng->max_ctx_len = std::max(64, max_ctx_len);
    eng->has_streaming_slots = (alloc_streaming_slots != 0);
    eng->has_kv_kda_states = (alloc_kv_kda_states != 0);
    eng->act_buf_floats = eng->has_kv_kda_states ? kGpuActBufFloats : kGpuActBufSlimFloats;
    eng->lock_guard = std::make_unique<KisnGpu4LockGuard>("kimi_v7_fast_engine", 120, enable_lock_file != 0);

    int32_t sm_major = 0, sm_minor = 0;
    const size_t default_min_free_bytes = min_free_headroom_bytes_for_device(gpu_idx, &sm_major, &sm_minor);
#ifdef __CUDACC__
    {
        cudaDeviceProp dev_prop{};
        if (cudaGetDeviceProperties(&dev_prop, gpu_idx) == cudaSuccess && dev_prop.multiProcessorCount > 0) {
            eng->sm_count = dev_prop.multiProcessorCount;
        }
    }
    // NVFP4 TileK=256 カーネル (43.7 KiB SMEM) は Blackwell/Ampere で MaxShared を優先して同時 CTA 数を最大化
    (void)cudaFuncSetAttribute(
        kimi_nvfp4_b16_wmma_tile256_splitk_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    (void)cudaGetLastError();
#endif
    const char* env_disable_wmma = std::getenv(kEnvDisableWmma);
    const bool wmma_env_off = (env_disable_wmma != nullptr && env_disable_wmma[0] == '1');
    eng->use_wmma = (sm_major >= 7) && (!wmma_env_off);
    eng->wmma_mode = eng->use_wmma ? kWmmaModeV2SplitK : kWmmaModeSimt;
    const char* env_fast_gemv_t1 = std::getenv(kEnvSpineFastGemvT1);
    eng->use_fast_gemv_t1 = (env_fast_gemv_t1 != nullptr && env_fast_gemv_t1[0] == '1');
    eng->min_free_after_alloc_bytes = (min_free_mib > 0)
        ? (static_cast<size_t>(min_free_mib) * kBytesPerMib)
        : default_min_free_bytes;

    size_t need_bytes = eng->act_buf_floats * 2ULL * sizeof(float) +
                        kWmmaSplitKBufFloats * sizeof(float);
    if (eng->has_streaming_slots) {
        need_bytes += static_cast<size_t>(kNumPipelineSlots) * (kGpuWeightSlotBytes + kGpuScaleSlotBytes);
    }
    if (eng->has_kv_kda_states) {
        const size_t dsa_kv_bytes = static_cast<size_t>(kNumDsaLayers) * static_cast<size_t>(eng->max_ctx_len) *
                                    static_cast<size_t>(kMlaKvLoraRank + kMlaKPeDim) * sizeof(__half);
        need_bytes += dsa_kv_bytes + kEngineMiscHeadroomBytes;
    } else {
        need_bytes += kSlimEngineMiscBytes;
    }

    size_t vfree = 0, vtot = 0;
    query_device_free_bytes_unified_aware(eng->gpu_idx, &vfree, &vtot);
    if (vfree < need_bytes + eng->min_free_after_alloc_bytes) {
        std::fprintf(stderr, "[V7-FAST] Insufficient GPU %d (sm_%d%d) VRAM: need %.2f GiB + %.2f GiB safety, free=%.2f GiB\n",
                     gpu_idx, sm_major, sm_minor,
                     need_bytes / (1024.0 * 1024.0 * 1024.0),
                     eng->min_free_after_alloc_bytes / (1024.0 * 1024.0 * 1024.0),
                     vfree / (1024.0 * 1024.0 * 1024.0));
        delete eng;
        return nullptr;
    }

    auto fail_cleanup = [&]() -> void* {
        std::fprintf(stderr, "[V7-FAST] cudaMalloc / cudaMallocHost / cudaStreamCreate failed on GPU %d\n", gpu_idx);
        kimi_v7_engine_destroy(static_cast<void*>(eng));
        return nullptr;
    };

    if (eng->has_streaming_slots) {
        for (int i = 0; i < kNumPipelineSlots; ++i) {
            if (cudaStreamCreate(&eng->lin_streams[i]) != cudaSuccess ||
                cudaMallocHost(&eng->h_pin_w[i], kGpuWeightSlotBytes) != cudaSuccess ||
                cudaMallocHost(&eng->h_pin_s[i], kGpuScaleSlotBytes) != cudaSuccess ||
                cudaMalloc(&eng->d_w_slot[i], kGpuWeightSlotBytes) != cudaSuccess ||
                cudaMalloc(&eng->d_s_slot[i], kGpuScaleSlotBytes) != cudaSuccess) {
                return fail_cleanup();
            }
        }
    }

    const size_t moe_act_bytes = static_cast<size_t>(kMaxStepTokens) * kHiddenDim * sizeof(float);
    if (cudaStreamCreate(&eng->compute_stream) != cudaSuccess ||
        cudaMalloc(&eng->d_x_buf, eng->act_buf_floats * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&eng->d_y_buf, eng->act_buf_floats * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&eng->d_splitk_buf, kWmmaSplitKBufFloats * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&eng->d_moe_cur_buf, moe_act_bytes) != cudaSuccess ||
        cudaMalloc(&eng->d_moe_shared_buf, moe_act_bytes) != cudaSuccess) {
        return fail_cleanup();
    }
    eng->d_splitk_floats = kWmmaSplitKBufFloats;
    // ピン留め活性ステージングはベストエフォート確保 (失敗時も非固定メモリで安全動作)
    if (cudaMallocHost(&eng->h_pin_act_in, kPinActStagingFloats * sizeof(float)) != cudaSuccess) {
        eng->h_pin_act_in = nullptr;
    }
    if (cudaMallocHost(&eng->h_pin_act_out, kPinActStagingFloats * sizeof(float)) != cudaSuccess) {
        eng->h_pin_act_out = nullptr;
    }

    if (eng->has_kv_kda_states) {
        if (cudaMalloc(&eng->d_kda_s, static_cast<size_t>(kNumHeads) * kKdaHeadDim * kKdaHeadDim * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&eng->d_kda_q, static_cast<size_t>(kMaxStepTokens) * kKdaInnerDim * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&eng->d_kda_k, static_cast<size_t>(kMaxStepTokens) * kKdaInnerDim * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&eng->d_kda_v, static_cast<size_t>(kMaxStepTokens) * kKdaInnerDim * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&eng->d_kda_g1, static_cast<size_t>(kMaxStepTokens) * kKdaInnerDim * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&eng->d_kda_beta, static_cast<size_t>(kMaxStepTokens) * kNumHeads * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&eng->d_kda_onorm, kKdaHeadDim * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&eng->d_kda_g2, static_cast<size_t>(kMaxStepTokens) * kKdaInnerDim * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&eng->d_kda_out, static_cast<size_t>(kMaxStepTokens) * kKdaInnerDim * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&eng->d_aux_hidden, static_cast<size_t>(kMaxStepTokens) * kKimiDsparkAuxLayerCount * kHiddenDim * sizeof(__half)) != cudaSuccess ||
            cudaMalloc(&eng->d_l92_top_page_ids, kKimiDsparkMaxSelectedPages * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&eng->d_tree_masks, kKimiTreeMaxNodes * sizeof(uint16_t)) != cudaSuccess) {
            return fail_cleanup();
        }

        for (int s = 0; s < kNumDsaLayers; ++s) {
            if (cudaMalloc(&eng->d_dsa_kv_cmpr[s], static_cast<size_t>(eng->max_ctx_len) * kMlaKvLoraRank * sizeof(__half)) != cudaSuccess ||
                cudaMalloc(&eng->d_dsa_k_pe[s], static_cast<size_t>(eng->max_ctx_len) * kMlaKPeDim * sizeof(__half)) != cudaSuccess) {
                return fail_cleanup();
            }
            eng->h_dsa_ik[s].assign(static_cast<size_t>(eng->max_ctx_len) * kIdxHeadDim, 0.0f);
            eng->dsa_layer_ctx[s] = 0;
            eng->dsa_owned[s] = true;
        }
        eng->n_local_dsa_layers = kNumDsaLayers;
        eng->local_dsa_max_ctx = eng->max_ctx_len;
        for (int s = 0; s < kNumKdaLayers; ++s) eng->kda_states[s].init();
    }
    return static_cast<void*>(eng);
}

// 既存 100% ABI 互換ラッパ: 既定ガード + ストリーミングスロット有効 + KV/KDA 状態有効で生成
void* kimi_v7_engine_create(int32_t gpu_idx, int32_t max_ctx_len, int32_t enable_lock_file) {
    return kimi_v7_engine_create_ex(gpu_idx, max_ctx_len, enable_lock_file, 0, 1, 1);
}

void kimi_v7_engine_destroy(void* handle) {
    if (!handle) return;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    cudaSetDevice(eng->gpu_idx);
    for (int i = 0; i < kNumPipelineSlots; ++i) {
        if (eng->lin_streams[i]) cudaStreamDestroy(eng->lin_streams[i]);
        if (eng->h_pin_w[i]) cudaFreeHost(eng->h_pin_w[i]);
        if (eng->h_pin_s[i]) cudaFreeHost(eng->h_pin_s[i]);
        cudaFree(eng->d_w_slot[i]);
        cudaFree(eng->d_s_slot[i]);
    }
    if (eng->gb10_l2_pin_enabled) {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.num_bytes = 0u;
        if (eng->compute_stream) {
            (void)cudaStreamSetAttribute(eng->compute_stream, cudaStreamAttributeAccessPolicyWindow, &attr);
        }
        (void)cudaCtxResetPersistingL2Cache();
        eng->gb10_l2_pin_enabled = false;
    }
    if (eng->compute_stream) {
        cudaStreamDestroy(eng->compute_stream);
        eng->compute_stream = nullptr;
    }
    if (eng->h_pin_act_in) cudaFreeHost(eng->h_pin_act_in);
    if (eng->h_pin_act_out) cudaFreeHost(eng->h_pin_act_out);
    cudaFree(eng->d_x_buf);
    cudaFree(eng->d_y_buf);
    cudaFree(eng->d_splitk_buf);
    cudaFree(eng->d_kda_s);
    cudaFree(eng->d_kda_q);
    cudaFree(eng->d_kda_k);
    cudaFree(eng->d_kda_v);
    cudaFree(eng->d_kda_g1);
    cudaFree(eng->d_kda_beta);
    cudaFree(eng->d_kda_onorm);
    cudaFree(eng->d_kda_g2);
    cudaFree(eng->d_kda_out);
    cudaFree(eng->d_aux_hidden);
    cudaFree(eng->d_l92_top_page_ids);
    cudaFree(eng->d_tree_masks);
    for (int s = 0; s < kNumDsaLayers; ++s) {
        cudaFree(eng->d_dsa_kv_cmpr[s]);
        cudaFree(eng->d_dsa_k_pe[s]);
    }
    for (auto& m : eng->resident_int8) {
        if (m.d_w_i8) cudaFree(m.d_w_i8);
        if (m.d_s_f32) cudaFree(m.d_s_f32);
        if (m.d_row_max_f32) cudaFree(m.d_row_max_f32);
    }
    eng->resident_int8.clear();
    for (auto& m : eng->resident_mxfp8) {
        if (m.d_w_fp8) cudaFree(m.d_w_fp8);
        if (m.d_s_e8m0) cudaFree(m.d_s_e8m0);
    }
    eng->resident_mxfp8.clear();
    for (auto& m : eng->resident_bf16) {
        if (m.d_w_bf16) cudaFree(m.d_w_bf16);
    }
    eng->resident_bf16.clear();
    for (auto& m : eng->resident_f32) {
        if (m.d_w_f32) cudaFree(m.d_w_f32);
    }
    eng->resident_f32.clear();
    for (auto& m : eng->resident_nvfp4) {
        if (m.d_w_nibbles) cudaFree(m.d_w_nibbles);
        if (m.d_sc_fp8) cudaFree(m.d_sc_fp8);
        if (m.d_row_scale2) cudaFree(m.d_row_scale2);
    }
    eng->resident_nvfp4.clear();
    if (eng->d_moe_cur_buf) cudaFree(eng->d_moe_cur_buf);
    if (eng->d_moe_shared_buf) cudaFree(eng->d_moe_shared_buf);
    if (eng->d_moe_norm_tmp) cudaFree(eng->d_moe_norm_tmp);
    for (int l = 0; l < kNumLayersTotal; ++l) {
        if (eng->d_moe_routed_norm_w[l]) cudaFree(eng->d_moe_routed_norm_w[l]);
    }
    if (eng->d_kda_delta_s_pool) cudaFree(eng->d_kda_delta_s_pool);
    if (eng->d_kda_delta_s_snap_pool) cudaFree(eng->d_kda_delta_s_snap_pool);
    if (eng->d_kda_conv_pool) cudaFree(eng->d_kda_conv_pool);
    if (eng->d_kda_conv_snap_pool) cudaFree(eng->d_kda_conv_snap_pool);
    if (eng->d_kda_hist_pool) cudaFree(eng->d_kda_hist_pool);
    if (eng->d_kda_conv_work) cudaFree(eng->d_kda_conv_work);
    if (eng->d_kda_conv_w) cudaFree(eng->d_kda_conv_w);
    if (eng->d_kda_fa_buf) cudaFree(eng->d_kda_fa_buf);
    if (eng->d_dsa_g_sig) cudaFree(eng->d_dsa_g_sig);
    for (int s = 0; s < kNumKdaLayers; ++s) {
        auto& fp = eng->kda_fused_params[s];
        if (fp.d_conv_w) cudaFree(fp.d_conv_w);
        if (fp.d_o_norm_w) cudaFree(fp.d_o_norm_w);
        if (fp.d_dt_bias) cudaFree(fp.d_dt_bias);
        if (fp.d_exp_a_log) cudaFree(fp.d_exp_a_log);
    }
    for (int s = 0; s < kNumDsaLayers; ++s) {
        auto& dp = eng->dsa_fused_params[s];
        if (dp.d_qa_norm_w) cudaFree(dp.d_qa_norm_w);
        if (dp.d_kva_norm_w) cudaFree(dp.d_kva_norm_w);
        if (dp.d_ik_norm_w) cudaFree(dp.d_ik_norm_w);
        if (dp.d_ik_norm_b) cudaFree(dp.d_ik_norm_b);
    }
    for (float* bp : eng->d_kda_tree_branch_s) {
        if (bp) cudaFree(bp);
    }
    eng->d_kda_tree_branch_s.clear();
    for (float* cp : eng->d_kda_tree_branch_conv) {
        if (cp) cudaFree(cp);
    }
    eng->d_kda_tree_branch_conv.clear();
    // Wave V7.3 Track 1: 単一 GPU C++ 93 層シングルループ全バッファ・ストリーム・イベント解放
    for (int l = 0; l < kNumLayersTotal; ++l) {
        if (eng->single_loop_layers[l].d_norms_slab) {
            cudaFree(eng->single_loop_layers[l].d_norms_slab);
            eng->single_loop_layers[l].d_norms_slab = nullptr;
        }
    }
    if (eng->d_single_out_res_norm_w) cudaFree(eng->d_single_out_res_norm_w);
    if (eng->d_single_out_res_proj_w) cudaFree(eng->d_single_out_res_proj_w);
    if (eng->d_single_final_norm_w)   cudaFree(eng->d_single_final_norm_w);
    if (eng->d_single_h_cur)          cudaFree(eng->d_single_h_cur);
    if (eng->d_single_prefix_sum)     cudaFree(eng->d_single_prefix_sum);
    if (eng->d_single_resi_stack)     cudaFree(eng->d_single_resi_stack);
    if (eng->d_single_tmp_cur)        cudaFree(eng->d_single_tmp_cur);
    if (eng->d_single_attn_out)       cudaFree(eng->d_single_attn_out);
    if (eng->d_single_pre_out)        cudaFree(eng->d_single_pre_out);
    if (eng->h_pin_single_in)         cudaFreeHost(eng->h_pin_single_in);
    if (eng->ev_single_pre_done)      cudaEventDestroy(eng->ev_single_pre_done);
    if (eng->ev_single_h2d_done)      cudaEventDestroy(eng->ev_single_h2d_done);
    if (eng->single_copy_stream)      cudaStreamDestroy(eng->single_copy_stream);
    if (eng->d_dspark_k)              cudaFree(eng->d_dspark_k);
    if (eng->d_dspark_v)              cudaFree(eng->d_dspark_v);
    if (eng->d_dspark_q)              cudaFree(eng->d_dspark_q);
    if (eng->d_dspark_k_blk)          cudaFree(eng->d_dspark_k_blk);
    if (eng->d_dspark_v_blk)          cudaFree(eng->d_dspark_v_blk);
    if (eng->d_dspark_out)            cudaFree(eng->d_dspark_out);
    delete eng;
}

void kimi_v7_engine_reset_cache(void* handle) {
    if (!handle) return;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    eng->cur_ctx_len = 0;
    eng->n_selected_pages = 0;
    eng->prev_n_selected_pages = 0;
    eng->last_step_tokens = 0;
    eng->aux_hidden_full_tokens = 0;
    eng->h_aux_hidden_full.clear();
    eng->tree_step_pending = false;
    eng->tree_pending_n_nodes = 0;
    eng->tree_pending_base_ctx = 0;
    eng->dsa_cached_g_layer = -1;
    eng->dsa_cached_g_ntok = 0;
    eng->moe_cached_cur_ntok = 0;
    eng->moe_cached_shared_ntok = 0;
    eng->single_step_n_tok = 0;
    eng->single_resi_stack_len = 0;
    eng->kv_generation_id += 1;
    for (int s = 0; s < kNumDsaLayers; ++s) {
        eng->dsa_layer_ctx[s] = 0;
        eng->dsa_snap_prev_len[s] = 0;
        eng->dsa_snap_n_tok[s] = 0;
        eng->dsa_tree_active[s] = false;
        eng->dsa_tree_prev_len[s] = 0;
        eng->dsa_tree_n_nodes[s] = 0;
    }
    // 主 GPU / 局所常駐 KDA GPU の双方で安全に状態初期化する (非所有層へホスト配列は確保しない)
    for (int s = 0; s < kNumKdaLayers; ++s) {
        const bool alloc_host = eng->has_kv_kda_states && (eng->kda_pool_slot[s] < 0);
        eng->kda_states[s].init(alloc_host);
    }
    if (eng->n_resident_kda_slots > 0) {
        cudaSetDevice(eng->gpu_idx);
        const size_t s_pool_bytes = static_cast<size_t>(eng->n_resident_kda_slots) * kKdaStateBytesPerLayer;
        const size_t c_pool_bytes = static_cast<size_t>(eng->n_resident_kda_slots) * kKdaConvBytesPerLayer;
        cudaMemsetAsync(eng->d_kda_delta_s_pool, 0, s_pool_bytes, eng->compute_stream);
        cudaMemsetAsync(eng->d_kda_delta_s_snap_pool, 0, s_pool_bytes, eng->compute_stream);
        cudaMemsetAsync(eng->d_kda_conv_pool, 0, c_pool_bytes, eng->compute_stream);
        cudaMemsetAsync(eng->d_kda_conv_snap_pool, 0, c_pool_bytes, eng->compute_stream);
        cudaStreamSynchronize(eng->compute_stream);
    }
}

// mmap 等の非固定メモリを 8 スレッド OpenMP でピン留めステージングへ高速複製
static void parallel_memcpy_to_pinned(void* dst, const void* src, size_t n_bytes) {
    if (n_bytes < kOmpCopyMinBytes) {
        std::memcpy(dst, src, n_bytes);
        return;
    }
    const size_t chunk = (n_bytes + kOmpCopyThreads - 1) / kOmpCopyThreads;
    #pragma omp parallel for num_threads(kOmpCopyThreads) schedule(static)
    for (int t = 0; t < kOmpCopyThreads; ++t) {
        const size_t off = static_cast<size_t>(t) * chunk;
        if (off < n_bytes) {
            const size_t len = std::min(chunk, n_bytes - off);
            std::memcpy(static_cast<uint8_t*>(dst) + off,
                        static_cast<const uint8_t*>(src) + off, len);
        }
    }
}

int32_t kimi_v7_engine_bf16_linear(
    void* handle,
    const float* x_host,        // [n_tok, in_dim]
    const uint16_t* w_bf16_host,// [out_dim, in_dim]
    float* y_host,              // [n_tok, out_dim]
    int32_t n_tok,
    int32_t out_dim,
    int32_t in_dim) {
    if (!handle || n_tok <= 0 || out_dim <= 0 || in_dim <= 0) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (!eng->has_streaming_slots) return -5;
    if (static_cast<size_t>(std::max(in_dim, out_dim)) > eng->act_buf_floats) return -3;
    cudaSetDevice(eng->gpu_idx);

    const size_t row_bytes = static_cast<size_t>(in_dim) * sizeof(uint16_t);
    const int32_t max_rows_chunk = std::max(1, static_cast<int32_t>(kGpuWeightSlotBytes / row_bytes));
    const int32_t max_t_batch = std::max(
        1, static_cast<int32_t>(eng->act_buf_floats / static_cast<size_t>(std::max(in_dim, out_dim))));

    for (int32_t tb = 0; tb < n_tok; tb += max_t_batch) {
        const int32_t cur_t = std::min(max_t_batch, n_tok - tb);
        const size_t x_bytes = static_cast<size_t>(cur_t) * in_dim * sizeof(float);
        cudaMemcpy(eng->d_x_buf, x_host + static_cast<size_t>(tb) * in_dim, x_bytes, cudaMemcpyHostToDevice);

        int chunk_idx = 0;
        for (int32_t r_beg = 0; r_beg < out_dim; r_beg += max_rows_chunk, ++chunk_idx) {
            const int32_t r_cnt = std::min(max_rows_chunk, out_dim - r_beg);
            const int slot = chunk_idx & 1;
            if (chunk_idx >= kNumPipelineSlots) {
                cudaStreamSynchronize(eng->lin_streams[slot]);
            }
            const size_t w_bytes = static_cast<size_t>(r_cnt) * row_bytes;
            parallel_memcpy_to_pinned(eng->h_pin_w[slot], w_bf16_host + static_cast<size_t>(r_beg) * in_dim, w_bytes);
            cudaMemcpyAsync(eng->d_w_slot[slot], eng->h_pin_w[slot], w_bytes,
                            cudaMemcpyHostToDevice, eng->lin_streams[slot]);

            const int32_t grid_x = (r_cnt + 7) / 8;
            for (int32_t t0 = 0; t0 < cur_t; t0 += 8) {
                const int32_t rem = cur_t - t0;
                if (rem == 1) {
                    kimi_bf16_linear_kernel<1><<<grid_x, 256, 0, eng->lin_streams[slot]>>>(
                        eng->d_x_buf, reinterpret_cast<const uint16_t*>(eng->d_w_slot[slot]),
                        eng->d_y_buf, cur_t, r_cnt, out_dim, r_beg, in_dim, t0);
                } else {
                    kimi_bf16_linear_kernel<8><<<grid_x, 256, 0, eng->lin_streams[slot]>>>(
                        eng->d_x_buf, reinterpret_cast<const uint16_t*>(eng->d_w_slot[slot]),
                        eng->d_y_buf, cur_t, r_cnt, out_dim, r_beg, in_dim, t0);
                }
            }
        }
        for (int s = 0; s < kNumPipelineSlots; ++s) cudaStreamSynchronize(eng->lin_streams[s]);
        if (cudaGetLastError() != cudaSuccess) return -4;
        cudaMemcpy(y_host + static_cast<size_t>(tb) * out_dim, eng->d_y_buf,
                   static_cast<size_t>(cur_t) * out_dim * sizeof(float), cudaMemcpyDeviceToHost);
    }
    return 0;
}

int32_t kimi_v7_engine_mxfp8_linear(
    void* handle,
    const float* x_host,        // [n_tok, in_dim]
    const uint8_t* w_fp8_host,  // [out_dim, in_dim]
    const uint8_t* s_e8m0_host, // [out_dim, in_dim / 32]
    float* y_host,              // [n_tok, out_dim]
    int32_t n_tok,
    int32_t out_dim,
    int32_t in_dim) {
    if (!handle || n_tok <= 0 || out_dim <= 0 || in_dim <= 0 || (in_dim % kMxfp8GroupSize) != 0) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (!eng->has_streaming_slots) return -5;
    if (static_cast<size_t>(std::max(in_dim, out_dim)) > eng->act_buf_floats) return -3;
    cudaSetDevice(eng->gpu_idx);

    const size_t s_row_bytes = static_cast<size_t>(in_dim / kMxfp8GroupSize);
    const int32_t max_rows_by_w = std::max(1, static_cast<int32_t>(kGpuWeightSlotBytes / static_cast<size_t>(in_dim)));
    const int32_t max_rows_by_s = std::max(1, static_cast<int32_t>(kGpuScaleSlotBytes / s_row_bytes));
    const int32_t max_rows_chunk = std::min(max_rows_by_w, max_rows_by_s);
    const int32_t max_t_batch = std::max(
        1, static_cast<int32_t>(eng->act_buf_floats / static_cast<size_t>(std::max(in_dim, out_dim))));

    for (int32_t tb = 0; tb < n_tok; tb += max_t_batch) {
        const int32_t cur_t = std::min(max_t_batch, n_tok - tb);
        const size_t x_bytes = static_cast<size_t>(cur_t) * in_dim * sizeof(float);
        cudaMemcpy(eng->d_x_buf, x_host + static_cast<size_t>(tb) * in_dim, x_bytes, cudaMemcpyHostToDevice);

        int chunk_idx = 0;
        for (int32_t r_beg = 0; r_beg < out_dim; r_beg += max_rows_chunk, ++chunk_idx) {
            const int32_t r_cnt = std::min(max_rows_chunk, out_dim - r_beg);
            const int slot = chunk_idx & 1;
            if (chunk_idx >= kNumPipelineSlots) {
                cudaStreamSynchronize(eng->lin_streams[slot]);
            }
            const size_t w_bytes = static_cast<size_t>(r_cnt) * in_dim;
            const size_t s_bytes = static_cast<size_t>(r_cnt) * s_row_bytes;
            parallel_memcpy_to_pinned(eng->h_pin_w[slot], w_fp8_host + static_cast<size_t>(r_beg) * in_dim, w_bytes);
            std::memcpy(eng->h_pin_s[slot], s_e8m0_host + static_cast<size_t>(r_beg) * s_row_bytes, s_bytes);
            cudaMemcpyAsync(eng->d_w_slot[slot], eng->h_pin_w[slot], w_bytes,
                            cudaMemcpyHostToDevice, eng->lin_streams[slot]);
            cudaMemcpyAsync(eng->d_s_slot[slot], eng->h_pin_s[slot], s_bytes,
                            cudaMemcpyHostToDevice, eng->lin_streams[slot]);

            const int32_t grid_x = (r_cnt + 7) / 8;
            for (int32_t t0 = 0; t0 < cur_t; t0 += 8) {
                const int32_t rem = cur_t - t0;
                if (rem == 1) {
                    kimi_mxfp8_linear_kernel<1><<<grid_x, 256, 0, eng->lin_streams[slot]>>>(
                        eng->d_x_buf, eng->d_w_slot[slot], eng->d_s_slot[slot],
                        eng->d_y_buf, cur_t, r_cnt, out_dim, r_beg, in_dim, t0);
                } else {
                    kimi_mxfp8_linear_kernel<8><<<grid_x, 256, 0, eng->lin_streams[slot]>>>(
                        eng->d_x_buf, eng->d_w_slot[slot], eng->d_s_slot[slot],
                        eng->d_y_buf, cur_t, r_cnt, out_dim, r_beg, in_dim, t0);
                }
            }
        }
        for (int s = 0; s < kNumPipelineSlots; ++s) cudaStreamSynchronize(eng->lin_streams[s]);
        if (cudaGetLastError() != cudaSuccess) return -4;
        cudaMemcpy(y_host + static_cast<size_t>(tb) * out_dim, eng->d_y_buf,
                   static_cast<size_t>(cur_t) * out_dim * sizeof(float), cudaMemcpyDeviceToHost);
    }
    return 0;
}

int32_t kimi_v7_engine_kda_step(
    void* handle,
    int32_t layer_idx,
    const float* q_raw, const float* k_raw, const float* v_raw,
    const float* q_conv_w, const float* k_conv_w, const float* v_conv_w,
    const float* g1, const float* beta, const float* o_norm_w, const float* g2,
    float* out_gated,
    int32_t n_tok,
    int32_t save_snapshot) {
    if (!handle || n_tok <= 0) return -1;
    if (save_snapshot && n_tok > kMaxVerifySnapshotTok) return -3;
    const int32_t kslot = layer_to_kda_slot(layer_idx);
    if (kslot < 0) return -2;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (!eng->has_kv_kda_states) return -5;
    cudaSetDevice(eng->gpu_idx);

    const int32_t pslot = eng->kda_pool_slot[kslot];
    const bool layer_res_gpu = (pslot >= 0);
    KdaLayerState& st = eng->kda_states[kslot];
    if (save_snapshot) {
        st.has_snapshot = true;
        st.hist_on_device = false;
        st.snap_ctx_len = st.cur_ctx_len;
        if (layer_res_gpu) {
            cudaMemcpyAsync(kda_resident_snap_ptr(eng, pslot), kda_resident_state_ptr(eng, pslot),
                            kKdaStateBytesPerLayer, cudaMemcpyDeviceToDevice);
            cudaMemcpyAsync(kda_resident_conv_snap_ptr(eng, pslot), kda_resident_conv_ptr(eng, pslot),
                            kKdaConvBytesPerLayer, cudaMemcpyDeviceToDevice);
        } else {
            st.snap_conv_q = st.conv_q;
            st.snap_conv_k = st.conv_k;
            st.snap_conv_v = st.conv_v;
            st.snap_delta_s = st.delta_s;
        }
        st.snap_n_tok = n_tok;
        const size_t inner_n = static_cast<size_t>(n_tok) * kKdaInnerDim;
        st.hist_q_raw.assign(q_raw, q_raw + inner_n);
        st.hist_k_raw.assign(k_raw, k_raw + inner_n);
        st.hist_v_raw.assign(v_raw, v_raw + inner_n);
        st.hist_g1.assign(g1, g1 + inner_n);
        st.hist_beta.assign(beta, beta + static_cast<size_t>(n_tok) * kNumHeads);
        st.hist_q_conv_w.assign(q_conv_w, q_conv_w + kKdaInnerDim * kKdaConvKernel);
        st.hist_k_conv_w.assign(k_conv_w, k_conv_w + kKdaInnerDim * kKdaConvKernel);
        st.hist_v_conv_w.assign(v_conv_w, v_conv_w + kKdaInnerDim * kKdaConvKernel);
        st.hist_o_norm_w.assign(o_norm_w, o_norm_w + kKdaHeadDim);
        st.hist_g2.assign(g2, g2 + inner_n);
    }

    float* d_state_ptr = layer_res_gpu ? kda_resident_state_ptr(eng, pslot) : nullptr;
    float* d_conv_ptr  = layer_res_gpu ? kda_resident_conv_ptr(eng, pslot) : nullptr;
    if (d_conv_ptr) {
        upload_kda_conv_weights_gpu(eng, q_conv_w, k_conv_w, v_conv_w);
    }
    // 長大プロンプト (n_tok > kMaxStepTokens) も自動的に分割実行する
    for (int32_t t0 = 0; t0 < n_tok; t0 += kMaxStepTokens) {
        const int32_t chunk = std::min(kMaxStepTokens, n_tok - t0);
        const size_t off_in = static_cast<size_t>(t0) * kKdaInnerDim;
        const size_t off_b = static_cast<size_t>(t0) * kNumHeads;
        run_kda_gpu_core(eng, st, d_state_ptr, d_conv_ptr, (d_conv_ptr != nullptr),
                         q_raw + off_in, k_raw + off_in, v_raw + off_in,
                         q_conv_w, k_conv_w, v_conv_w,
                         g1 + off_in, beta + off_b, o_norm_w, g2 + off_in,
                         out_gated + off_in, chunk);
    }
    if (st.cur_ctx_len > eng->cur_ctx_len) eng->cur_ctx_len = st.cur_ctx_len;
    eng->last_step_tokens = std::min(n_tok, kMaxStepTokens);
    eng->kv_generation_id += 1;
    return 0;
}

int32_t kimi_v7_engine_dsa_step(
    void* handle,
    int32_t layer_idx,
    const float* q_cat,       // [n_tok, 96, 576]
    const float* kv_cmpr,     // [n_tok, 512]
    const float* k_pe,        // [n_tok, 64]
    const float* iq,          // [n_tok, 32, 128] (Lightning Indexer Q)
    const float* ik,          // [n_tok, 128]     (Lightning Indexer K after LayerNorm)
    const float* iw,          // [n_tok, 32]      (pre-scaled weights_proj)
    float* out_ctx_lat,       // [n_tok, 96, 512]
    int32_t n_tok,
    int32_t is_export_layer,
    int32_t anchor_token_id) {
    if (!handle || n_tok <= 0) return -1;
    const int32_t dslot = layer_to_dsa_slot(layer_idx);
    if (dslot < 0) return -2;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (!eng->has_kv_kda_states) return -5;
    cudaSetDevice(eng->gpu_idx);

    const int32_t step_prev_len = eng->dsa_layer_ctx[dslot];
    if (step_prev_len + n_tok > eng->max_ctx_len) return -3;

    // 投機ロールバック時のページ再選出用に直前エクスポート状態と現在ステップの iq/iw を保存
    if (is_export_layer) {
        eng->prev_n_selected_pages = eng->n_selected_pages;
        std::memcpy(eng->prev_top_page_ids, eng->h_l92_top_page_ids,
                    static_cast<size_t>(eng->n_selected_pages) * sizeof(int32_t));
        eng->prev_anchor_token_id = eng->last_anchor_token_id;
    }
    const int32_t keep_n = std::min(n_tok, kMaxStepTokens);
    const int32_t keep_start = n_tok - keep_n;
    eng->dsa_snap_prev_len[dslot] = step_prev_len + keep_start;
    eng->dsa_snap_n_tok[dslot] = keep_n;
    eng->dsa_snap_iq[dslot].assign(
        iq + static_cast<size_t>(keep_start) * kIdxNumHeads * kIdxHeadDim,
        iq + static_cast<size_t>(n_tok) * kIdxNumHeads * kIdxHeadDim);
    eng->dsa_snap_iw[dslot].assign(
        iw + static_cast<size_t>(keep_start) * kIdxNumHeads,
        iw + static_cast<size_t>(n_tok) * kIdxNumHeads);

    // 長大プロンプト (n_tok > kMaxStepTokens) も kMaxStepTokens チャンクで安全処理
    for (int32_t t0 = 0; t0 < n_tok; t0 += kMaxStepTokens) {
        const int32_t chunk = std::min(kMaxStepTokens, n_tok - t0);
        const int32_t prev_len = eng->dsa_layer_ctx[dslot];

        // 1) 新規トークンの kv_cmpr / k_pe を GPU FP16 圧縮 KV キャッシュへ追記 (ゼロコピー元)
        const size_t kc_n = static_cast<size_t>(chunk) * kMlaKvLoraRank;
        const size_t kp_n = static_cast<size_t>(chunk) * kMlaKPeDim;
        cudaMemcpy(eng->d_x_buf, kv_cmpr + static_cast<size_t>(t0) * kMlaKvLoraRank,
                   kc_n * sizeof(float), cudaMemcpyHostToDevice);
        copy_f32_to_fp16_kernel<<<static_cast<unsigned int>((kc_n + 255) / 256), 256>>>(
            eng->d_x_buf, eng->d_dsa_kv_cmpr[dslot] + static_cast<size_t>(prev_len) * kMlaKvLoraRank, kc_n);
        cudaMemcpy(eng->d_x_buf, k_pe + static_cast<size_t>(t0) * kMlaKPeDim,
                   kp_n * sizeof(float), cudaMemcpyHostToDevice);
        copy_f32_to_fp16_kernel<<<static_cast<unsigned int>((kp_n + 255) / 256), 256>>>(
            eng->d_x_buf, eng->d_dsa_k_pe[dslot] + static_cast<size_t>(prev_len) * kMlaKPeDim, kp_n);

        // Indexer K 履歴を追記
        std::memcpy(eng->h_dsa_ik[dslot].data() + static_cast<size_t>(prev_len) * kIdxHeadDim,
                    ik + static_cast<size_t>(t0) * kIdxHeadDim,
                    static_cast<size_t>(chunk) * kIdxHeadDim * sizeof(float));

        // 2) GPU 4 上で吸収 NoPE MLA 因果注意を計算
        const size_t q_n = static_cast<size_t>(chunk) * kNumHeads * kMlaQCatDim;
        const size_t out_n = static_cast<size_t>(chunk) * kNumHeads * kMlaKvLoraRank;
        cudaMemcpy(eng->d_x_buf, q_cat + static_cast<size_t>(t0) * kNumHeads * kMlaQCatDim,
                   q_n * sizeof(float), cudaMemcpyHostToDevice);
        kimi_dsa_mla_attn_kernel<<<dim3(kNumHeads, chunk), 128>>>(
            eng->d_x_buf, eng->d_dsa_kv_cmpr[dslot], eng->d_dsa_k_pe[dslot],
            eng->d_y_buf, prev_len, chunk);
        if (cudaGetLastError() != cudaSuccess) return -4;
        cudaMemcpy(out_ctx_lat + static_cast<size_t>(t0) * kNumHeads * kMlaKvLoraRank,
                   eng->d_y_buf, out_n * sizeof(float), cudaMemcpyDeviceToHost);

        eng->dsa_layer_ctx[dslot] = prev_len + chunk;
    }

    eng->cur_ctx_len = eng->dsa_layer_ctx[dslot];
    eng->last_step_tokens = keep_n;
    eng->kv_generation_id += 1;

    // 3) エクスポート対象 DSA 層 (本番 L92 / 部分層検証時は最終 DSA 層) 到達時、
    //    直近最大 4 DSA 層 (L83/L87/L91/L92) 集約の Top-K ページ (+ p+1) を更新
    if (is_export_layer) {
        eng->export_dsa_slot = dslot;
        eng->export_dsa_layer_idx = layer_idx;
        eng->last_anchor_token_id = anchor_token_id;
        refresh_aggregated_dspark_top_pages(eng, eng->dsa_layer_ctx[dslot]);
    }
    return 0;
}

int32_t kimi_v7_engine_record_aux_hidden(
    void* handle,
    int32_t aux_slot,          // 0..4 (corresponds to [76, 80, 84, 88, 92])
    const float* h_f32_host,   // [n_tok, 7168]
    int32_t n_tok) {
    if (!handle || !h_f32_host || aux_slot < 0 || aux_slot >= kKimiDsparkAuxLayerCount || n_tok <= 0) {
        return -1;
    }
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (!eng->has_kv_kda_states) return -5;
    cudaSetDevice(eng->gpu_idx);

    // 1) ホスト側全トークン退避バッファへ欠落ゼロで FP16 記録する (長プロンプト >32 tok 対応, VRAM 0 B 追加)
    const size_t tok_elems = static_cast<size_t>(kKimiDsparkAuxLayerCount) * kHiddenDim;
    const size_t need_elems = static_cast<size_t>(n_tok) * tok_elems;
    if (eng->aux_hidden_full_tokens != n_tok || eng->h_aux_hidden_full.size() != need_elems) {
        eng->h_aux_hidden_full.assign(need_elems, __float2half(0.0f));
        eng->aux_hidden_full_tokens = n_tok;
    }
    for (int32_t t = 0; t < n_tok; ++t) {
        const float* src_row = h_f32_host + static_cast<size_t>(t) * kHiddenDim;
        __half* dst_row = eng->h_aux_hidden_full.data() +
                          (static_cast<size_t>(t) * kKimiDsparkAuxLayerCount + static_cast<size_t>(aux_slot)) * kHiddenDim;
        for (int32_t d = 0; d < kHiddenDim; ++d) {
            dst_row[d] = __float2half(src_row[d]);
        }
    }

    // 2) GPU 側ゼロコピー ExportView バッファへは末尾 kMaxStepTokens トークン分を保持
    const int32_t keep_n = std::min(n_tok, kMaxStepTokens);
    const int32_t src_start = n_tok - keep_n;
    // Store in layout [keep_n, 5, 7168] FP16
    for (int32_t t = 0; t < keep_n; ++t) {
        const size_t dst_off = (static_cast<size_t>(t) * kKimiDsparkAuxLayerCount + aux_slot) * kHiddenDim;
        cudaMemcpy(eng->d_x_buf, h_f32_host + static_cast<size_t>(src_start + t) * kHiddenDim,
                   kHiddenDim * sizeof(float), cudaMemcpyHostToDevice);
        copy_f32_to_fp16_kernel<<<static_cast<unsigned int>((kHiddenDim + 255) / 256), 256>>>(
            eng->d_x_buf, eng->d_aux_hidden + dst_off, kHiddenDim);
    }
    eng->last_step_tokens = keep_n;
    return 0;
}

// DSpark 投機検証の部分採択ロールバック:
//   - 全 DSA 層は O(1) で target_ctx_len へ切り戻し
//   - 全 KDA 層は直前スナップショットから (target_ctx_len - snap_ctx_len) トークンだけ厳密再適用
//   - エクスポート済み Top-K ページも採択末尾アンカー (target_ctx_len - 1) 基準で厳密再計算し、
//     棄却トークンや範囲外ページの混入を完全に防止する
//   - `kv_generation_id` を必ず単調増加させる (stale-generation 検出不変条件)
int32_t kimi_v7_engine_rollback(void* handle, int32_t target_ctx_len, int32_t new_anchor_token_id) {
    if (!handle || target_ctx_len < 0) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (!eng->has_kv_kda_states && eng->n_resident_kda_slots <= 0 && eng->n_local_dsa_layers <= 0) return -5;
    cudaSetDevice(eng->gpu_idx);

    if (eng->has_kv_kda_states || eng->n_local_dsa_layers > 0) {
        for (int s = 0; s < kNumDsaLayers; ++s) {
            if (!eng->has_kv_kda_states && !eng->dsa_owned[s]) continue;
            if (eng->dsa_layer_ctx[s] > target_ctx_len) {
                eng->dsa_layer_ctx[s] = target_ctx_len;
            }
            eng->dsa_tree_active[s] = false;
        }
    }
    bool used_compute_stream = false;
    bool used_default_stream = false;
    for (int s = 0; s < kNumKdaLayers; ++s) {
        KdaLayerState& st = eng->kda_states[s];
        const int32_t pslot = eng->kda_pool_slot[s];
        if (!eng->has_kv_kda_states && pslot < 0) continue;
        if (st.cur_ctx_len <= target_ctx_len) {
            st.tree_active = false;
            continue;
        }
        if (!st.has_snapshot || target_ctx_len < st.snap_ctx_len ||
            target_ctx_len > st.snap_ctx_len + st.snap_n_tok) {
            std::fprintf(stderr, "[V7-FAST] KDA slot %d cannot rollback from %d to %d (snap=%d+%d)\n",
                         s, st.cur_ctx_len, target_ctx_len, st.snap_ctx_len, st.snap_n_tok);
            return -2;
        }
        const int32_t replay_n = target_ctx_len - st.snap_ctx_len;
        if (pslot >= 0 && st.hist_on_device && eng->d_kda_hist_pool && eng->kda_fused_params[s].registered) {
            // 100% GPU デバイス履歴リプレイ (ホスト往復・malloc ゼロ!)
            cudaMemcpyAsync(kda_resident_state_ptr(eng, pslot), kda_resident_snap_ptr(eng, pslot),
                            kKdaStateBytesPerLayer, cudaMemcpyDeviceToDevice, eng->compute_stream);
            cudaMemcpyAsync(kda_resident_conv_ptr(eng, pslot), kda_resident_conv_snap_ptr(eng, pslot),
                            kKdaConvBytesPerLayer, cudaMemcpyDeviceToDevice, eng->compute_stream);
            if (replay_n > 0) {
                KdaNodeIdList seq_ids{};
                for (int32_t k = 0; k < replay_n; ++k) seq_ids.ids[k] = k;
                run_kda_device_replay(eng, s, pslot, seq_ids, replay_n);
            }
            st.cur_ctx_len = target_ctx_len;
            st.tree_active = false;
            used_compute_stream = true;
            continue;
        }
        if (pslot >= 0) {
            cudaMemcpyAsync(kda_resident_state_ptr(eng, pslot), kda_resident_snap_ptr(eng, pslot),
                            kKdaStateBytesPerLayer, cudaMemcpyDeviceToDevice);
            cudaMemcpyAsync(kda_resident_conv_ptr(eng, pslot), kda_resident_conv_snap_ptr(eng, pslot),
                            kKdaConvBytesPerLayer, cudaMemcpyDeviceToDevice);
            used_default_stream = true;
        } else {
            st.conv_q = st.snap_conv_q;
            st.conv_k = st.snap_conv_k;
            st.conv_v = st.snap_conv_v;
            st.delta_s = st.snap_delta_s;
        }
        st.cur_ctx_len = st.snap_ctx_len;
        if (replay_n > 0) {
            float* d_state_ptr = (pslot >= 0) ? kda_resident_state_ptr(eng, pslot) : nullptr;
            float* d_conv_ptr  = (pslot >= 0) ? kda_resident_conv_ptr(eng, pslot) : nullptr;
            run_kda_gpu_core(eng, st, d_state_ptr, d_conv_ptr, false,
                             st.hist_q_raw.data(), st.hist_k_raw.data(), st.hist_v_raw.data(),
                             st.hist_q_conv_w.data(), st.hist_k_conv_w.data(), st.hist_v_conv_w.data(),
                             st.hist_g1.data(), st.hist_beta.data(), st.hist_o_norm_w.data(), st.hist_g2.data(),
                             nullptr, replay_n);
        }
        st.tree_active = false;
    }
    if (used_compute_stream) cudaStreamSynchronize(eng->compute_stream);
    if (used_default_stream) cudaStreamSynchronize(0);
    eng->tree_step_pending = false;
    eng->tree_pending_n_nodes = 0;
    eng->cur_ctx_len = target_ctx_len;
    if (!eng->has_kv_kda_states) {
        eng->kv_generation_id += 1;
        return 0;
    }
    const int32_t eslot = eng->export_dsa_slot;
    if (target_ctx_len == 0) {
        eng->n_selected_pages = 0;
        eng->last_anchor_token_id = 0;
        eng->last_step_tokens = 0;
        eng->aux_hidden_full_tokens = 0;
        eng->h_aux_hidden_full.clear();
    } else if (eslot >= 0 && eslot < kNumDsaLayers &&
               target_ctx_len > eng->dsa_snap_prev_len[eslot] &&
               target_ctx_len <= eng->dsa_snap_prev_len[eslot] + eng->dsa_snap_n_tok[eslot]) {
        // 検証ブロック内の部分採択 (例: 10+6 -> 12): 採択済み末尾トークン (11) の iq/iw で厳密再計算
        refresh_aggregated_dspark_top_pages(eng, target_ctx_len);
        eng->last_step_tokens = target_ctx_len - eng->dsa_snap_prev_len[eslot];
        eng->aux_hidden_full_tokens = std::min(eng->aux_hidden_full_tokens, eng->last_step_tokens);
        if (new_anchor_token_id >= 0) eng->last_anchor_token_id = new_anchor_token_id;
    } else if (eslot >= 0 && eslot < kNumDsaLayers && target_ctx_len == eng->dsa_snap_prev_len[eslot]) {
        // ブロック開始前へ完全ロールバック: 退避済み Top-K ページを復元
        eng->n_selected_pages = eng->prev_n_selected_pages;
        std::memcpy(eng->h_l92_top_page_ids, eng->prev_top_page_ids,
                    static_cast<size_t>(eng->n_selected_pages) * sizeof(int32_t));
        if (eng->d_l92_top_page_ids != nullptr) {
            cudaMemcpy(eng->d_l92_top_page_ids, eng->h_l92_top_page_ids,
                       static_cast<size_t>(eng->n_selected_pages) * sizeof(int32_t), cudaMemcpyHostToDevice);
        }
        eng->last_anchor_token_id = (new_anchor_token_id >= 0) ? new_anchor_token_id : eng->prev_anchor_token_id;
        eng->last_step_tokens = 0;
        eng->aux_hidden_full_tokens = 0;
    }
    eng->kv_generation_id += 1;  // 必須: 世代番号インクリメント
    return 0;
}

// ============================================================================
// Adaptive Tree 検証 API (V7 Adaptive Tree Verify ABI 厳密互換・オプトイン)
//   1) `kimi_v7_engine_kda_tree_step`:
//      分岐元内部ノード (`children_count > 1`) のみ `(S, conv1d)` を一時退避し、
//      各単一路鎖を 1 回の GPU カーネル起動へ束ねて全ノードを厳密評価する。
//   2) `kimi_v7_engine_dsa_tree_step`:
//      `ancestor_mask[T]` による厳密ツリー因果マスクで 24 DSA 層を一括評価する。
//   3) `kimi_v7_engine_commit_tree_path`:
//      勝者経路 `winner_nodes[0..L-1]` のみを DSA KV・KDA 状態・aux_hidden へ
//      インプレース圧縮コミットし、Multi-DSA Top-8 ページ再計算と `kv_generation_id++` を行う。
// ============================================================================
int32_t kimi_v7_engine_kda_tree_step(
    void* handle,
    int32_t layer_idx,
    const KisnTreeVerifyPlan* plan,
    const float* q_raw, const float* k_raw, const float* v_raw,
    const float* q_conv_w, const float* k_conv_w, const float* v_conv_w,
    const float* g1, const float* beta, const float* o_norm_w, const float* g2,
    float* out_gated) {
    uint16_t valid_masks[kKimiTreeMaxNodes];
    if (!handle || !validate_tree_verify_plan(plan, valid_masks)) return -1;
    const int32_t kslot = layer_to_kda_slot(layer_idx);
    if (kslot < 0) return -2;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (!eng->has_kv_kda_states) return -5;
    cudaSetDevice(eng->gpu_idx);

    const int32_t n_nodes = plan->n_nodes;
    const int32_t pslot = eng->kda_pool_slot[kslot];
    const bool layer_res_gpu = (pslot >= 0);
    KdaLayerState& st = eng->kda_states[kslot];

    // ツリー検証開始前の確定状態および全ノード入力を保存 (commit_tree_path で勝者経路のみ厳密再適用)
    // 未コミットツリーの上書き再検証 (KTR4 HARQ) 時は確定済み起点 `snap_ctx_len` を保持して二重前進を防止する。
    const int32_t base_ctx = st.tree_active ? st.snap_ctx_len : st.cur_ctx_len;
    st.has_snapshot = true;
    st.hist_on_device = false;
    st.tree_active = true;
    st.tree_n_nodes = n_nodes;
    st.snap_ctx_len = base_ctx;
    if (layer_res_gpu) {
        cudaMemcpyAsync(kda_resident_snap_ptr(eng, pslot), kda_resident_state_ptr(eng, pslot),
                        kKdaStateBytesPerLayer, cudaMemcpyDeviceToDevice);
        cudaMemcpyAsync(kda_resident_conv_snap_ptr(eng, pslot), kda_resident_conv_ptr(eng, pslot),
                        kKdaConvBytesPerLayer, cudaMemcpyDeviceToDevice);
    } else {
        st.snap_conv_q = st.conv_q;
        st.snap_conv_k = st.conv_k;
        st.snap_conv_v = st.conv_v;
        st.snap_delta_s = st.delta_s;
    }
    st.snap_n_tok = n_nodes;
    const size_t inner_n = static_cast<size_t>(n_nodes) * kKdaInnerDim;
    st.hist_q_raw.assign(q_raw, q_raw + inner_n);
    st.hist_k_raw.assign(k_raw, k_raw + inner_n);
    st.hist_v_raw.assign(v_raw, v_raw + inner_n);
    st.hist_g1.assign(g1, g1 + inner_n);
    st.hist_beta.assign(beta, beta + static_cast<size_t>(n_nodes) * kNumHeads);
    st.hist_q_conv_w.assign(q_conv_w, q_conv_w + kKdaInnerDim * kKdaConvKernel);
    st.hist_k_conv_w.assign(k_conv_w, k_conv_w + kKdaInnerDim * kKdaConvKernel);
    st.hist_v_conv_w.assign(v_conv_w, v_conv_w + kKdaInnerDim * kKdaConvKernel);
    st.hist_o_norm_w.assign(o_norm_w, o_norm_w + kKdaHeadDim);
    st.hist_g2.assign(g2, g2 + inner_n);

    // 隣接リスト構築 (parent_idx は厳密トポロジ順)
    std::vector<std::vector<int32_t>> children(n_nodes);
    for (int32_t i = 1; i < n_nodes; ++i) {
        children[plan->parent_idx[i]].push_back(i);
    }

    // 分岐元内部ノード (children.size() > 1) のみ一時スナップショットを保持して DFS 鎖バッチ実行
    // VRAM 常駐時は作業 S/conv (`d_kda_s`, `d_kda_conv_work`) + GPU 分岐スタックで完全 GPU 完結。
    struct BranchState {
        std::vector<float> cq, ck, cv, ds, dc;
    };
    KdaLayerState work;
    if (layer_res_gpu) {
        cudaMemcpyAsync(eng->d_kda_s, kda_resident_snap_ptr(eng, pslot),
                        kKdaStateBytesPerLayer, cudaMemcpyDeviceToDevice);
        cudaMemcpyAsync(eng->d_kda_conv_work, kda_resident_conv_snap_ptr(eng, pslot),
                        kKdaConvBytesPerLayer, cudaMemcpyDeviceToDevice);
        upload_kda_conv_weights_gpu(eng, q_conv_w, k_conv_w, v_conv_w);
    } else {
        work.conv_q = st.snap_conv_q;
        work.conv_k = st.snap_conv_k;
        work.conv_v = st.snap_conv_v;
        work.delta_s = st.snap_delta_s;
    }
    work.cur_ctx_len = st.snap_ctx_len;

    std::vector<float> c_q, c_k, c_v, c_g1, c_b, c_g2, c_out;
    auto eval_subtree = [&](auto&& self, int32_t start_node, size_t branch_depth) -> void {
        // 単一子鎖 [start_node, ...] を分岐ノードまたは葉まで束ねて 1 回の GPU 起動で処理
        std::vector<int32_t> chain;
        int32_t cur = start_node;
        while (true) {
            chain.push_back(cur);
            if (children[cur].size() == 1) {
                cur = children[cur][0];
            } else {
                break;
            }
        }
        const int32_t m = static_cast<int32_t>(chain.size());
        c_q.resize(static_cast<size_t>(m) * kKdaInnerDim);
        c_k.resize(static_cast<size_t>(m) * kKdaInnerDim);
        c_v.resize(static_cast<size_t>(m) * kKdaInnerDim);
        c_g1.resize(static_cast<size_t>(m) * kKdaInnerDim);
        c_b.resize(static_cast<size_t>(m) * kNumHeads);
        c_g2.resize(static_cast<size_t>(m) * kKdaInnerDim);
        c_out.resize(static_cast<size_t>(m) * kKdaInnerDim);
        for (int32_t idx = 0; idx < m; ++idx) {
            const int32_t nid = chain[idx];
            const size_t src_i = static_cast<size_t>(nid) * kKdaInnerDim;
            const size_t dst_i = static_cast<size_t>(idx) * kKdaInnerDim;
            std::memcpy(c_q.data() + dst_i, q_raw + src_i, kKdaInnerDim * sizeof(float));
            std::memcpy(c_k.data() + dst_i, k_raw + src_i, kKdaInnerDim * sizeof(float));
            std::memcpy(c_v.data() + dst_i, v_raw + src_i, kKdaInnerDim * sizeof(float));
            std::memcpy(c_g1.data() + dst_i, g1 + src_i, kKdaInnerDim * sizeof(float));
            std::memcpy(c_g2.data() + dst_i, g2 + src_i, kKdaInnerDim * sizeof(float));
            std::memcpy(c_b.data() + static_cast<size_t>(idx) * kNumHeads,
                        beta + static_cast<size_t>(nid) * kNumHeads, kNumHeads * sizeof(float));
        }
        run_kda_gpu_core(eng, work,
                         layer_res_gpu ? eng->d_kda_s : nullptr,
                         layer_res_gpu ? eng->d_kda_conv_work : nullptr,
                         layer_res_gpu,
                         c_q.data(), c_k.data(), c_v.data(),
                         q_conv_w, k_conv_w, v_conv_w,
                         c_g1.data(), c_b.data(), o_norm_w, c_g2.data(),
                         c_out.data(), m);
        for (int32_t idx = 0; idx < m; ++idx) {
            const int32_t nid = chain[idx];
            std::memcpy(out_gated + static_cast<size_t>(nid) * kKdaInnerDim,
                        c_out.data() + static_cast<size_t>(idx) * kKdaInnerDim,
                        kKdaInnerDim * sizeof(float));
        }

        const int32_t tail = chain.back();
        if (children[tail].size() > 1) {
            BranchState saved{};
            float* d_branch_s = nullptr;
            float* d_branch_c = nullptr;
            if (layer_res_gpu) {
                while (eng->d_kda_tree_branch_s.size() <= branch_depth) {
                    float* tmp_s = nullptr;
                    if (cudaMalloc(&tmp_s, kKdaStateBytesPerLayer) != cudaSuccess) break;
                    eng->d_kda_tree_branch_s.push_back(tmp_s);
                }
                while (eng->d_kda_tree_branch_conv.size() <= branch_depth) {
                    float* tmp_c = nullptr;
                    if (cudaMalloc(&tmp_c, kKdaConvBytesPerLayer) != cudaSuccess) break;
                    eng->d_kda_tree_branch_conv.push_back(tmp_c);
                }
                if (branch_depth < eng->d_kda_tree_branch_s.size()) {
                    d_branch_s = eng->d_kda_tree_branch_s[branch_depth];
                    cudaMemcpyAsync(d_branch_s, eng->d_kda_s, kKdaStateBytesPerLayer, cudaMemcpyDeviceToDevice);
                } else {
                    saved.ds.resize(kKdaStateElemsPerLayer);
                    cudaMemcpy(saved.ds.data(), eng->d_kda_s, kKdaStateBytesPerLayer, cudaMemcpyDeviceToHost);
                }
                if (branch_depth < eng->d_kda_tree_branch_conv.size()) {
                    d_branch_c = eng->d_kda_tree_branch_conv[branch_depth];
                    cudaMemcpyAsync(d_branch_c, eng->d_kda_conv_work, kKdaConvBytesPerLayer, cudaMemcpyDeviceToDevice);
                } else {
                    saved.dc.resize(kKdaConvElemsPerLayer);
                    cudaMemcpy(saved.dc.data(), eng->d_kda_conv_work, kKdaConvBytesPerLayer, cudaMemcpyDeviceToHost);
                }
            } else {
                saved.cq = work.conv_q;
                saved.ck = work.conv_k;
                saved.cv = work.conv_v;
                saved.ds = work.delta_s;
            }
            const int32_t saved_ctx = work.cur_ctx_len;
            for (size_t ci = 0; ci < children[tail].size(); ++ci) {
                if (ci > 0) {
                    if (layer_res_gpu) {
                        if (d_branch_s) {
                            cudaMemcpyAsync(eng->d_kda_s, d_branch_s, kKdaStateBytesPerLayer, cudaMemcpyDeviceToDevice);
                        } else {
                            cudaMemcpy(eng->d_kda_s, saved.ds.data(), kKdaStateBytesPerLayer, cudaMemcpyHostToDevice);
                        }
                        if (d_branch_c) {
                            cudaMemcpyAsync(eng->d_kda_conv_work, d_branch_c, kKdaConvBytesPerLayer, cudaMemcpyDeviceToDevice);
                        } else {
                            cudaMemcpy(eng->d_kda_conv_work, saved.dc.data(), kKdaConvBytesPerLayer, cudaMemcpyHostToDevice);
                        }
                    } else {
                        work.conv_q = saved.cq;
                        work.conv_k = saved.ck;
                        work.conv_v = saved.cv;
                        work.delta_s = saved.ds;
                    }
                    work.cur_ctx_len = saved_ctx;
                }
                self(self, children[tail][ci], branch_depth + 1);
            }
        }
    };

    eval_subtree(eval_subtree, 0, 0);

    // 保留状態としてマーク (確定状態は commit_tree_path で勝者経路のみ適用)
    st.cur_ctx_len = st.snap_ctx_len + n_nodes;
    eng->tree_step_pending = true;
    eng->tree_pending_n_nodes = n_nodes;
    eng->tree_pending_base_ctx = st.snap_ctx_len;
    eng->last_step_tokens = n_nodes;
    eng->kv_generation_id += 1;
    return 0;
}

int32_t kimi_v7_engine_dsa_tree_step(
    void* handle,
    int32_t layer_idx,
    const KisnTreeVerifyPlan* plan,
    const float* q_cat,       // [n_nodes, 96, 576]
    const float* kv_cmpr,     // [n_nodes, 512]
    const float* k_pe,        // [n_nodes, 64]
    const float* iq,          // [n_nodes, 32, 128]
    const float* ik,          // [n_nodes, 128]
    const float* iw,          // [n_nodes, 32]
    float* out_ctx_lat,       // [n_nodes, 96, 512]
    int32_t is_export_layer) {
    uint16_t valid_masks[kKimiTreeMaxNodes];
    if (!handle || !validate_tree_verify_plan(plan, valid_masks)) return -1;
    const int32_t dslot = layer_to_dsa_slot(layer_idx);
    if (dslot < 0) return -2;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (!eng->has_kv_kda_states) return -5;
    cudaSetDevice(eng->gpu_idx);

    const int32_t n_nodes = plan->n_nodes;
    const bool superseding_tree = eng->dsa_tree_active[dslot];
    const int32_t prev_len = superseding_tree ? eng->dsa_tree_prev_len[dslot] : eng->dsa_layer_ctx[dslot];
    if (prev_len + n_nodes > eng->max_ctx_len) return -3;

    if (is_export_layer && !superseding_tree) {
        eng->export_dsa_slot = dslot;
        eng->export_dsa_layer_idx = layer_idx;
        eng->prev_n_selected_pages = eng->n_selected_pages;
        std::memcpy(eng->prev_top_page_ids, eng->h_l92_top_page_ids,
                    static_cast<size_t>(eng->n_selected_pages) * sizeof(int32_t));
        eng->prev_anchor_token_id = eng->last_anchor_token_id;
    }

    eng->dsa_tree_active[dslot] = true;
    eng->dsa_tree_prev_len[dslot] = prev_len;
    eng->dsa_tree_n_nodes[dslot] = n_nodes;
    eng->dsa_snap_prev_len[dslot] = prev_len;
    eng->dsa_snap_n_tok[dslot] = n_nodes;
    eng->dsa_snap_iq[dslot].assign(iq, iq + static_cast<size_t>(n_nodes) * kIdxNumHeads * kIdxHeadDim);
    eng->dsa_snap_iw[dslot].assign(iw, iw + static_cast<size_t>(n_nodes) * kIdxNumHeads);

    // 1) 全ツリーノードの圧縮 KV を一時領域 [prev_len .. prev_len + n_nodes - 1] へ書込
    const size_t kc_n = static_cast<size_t>(n_nodes) * kMlaKvLoraRank;
    const size_t kp_n = static_cast<size_t>(n_nodes) * kMlaKPeDim;
    cudaMemcpy(eng->d_x_buf, kv_cmpr, kc_n * sizeof(float), cudaMemcpyHostToDevice);
    copy_f32_to_fp16_kernel<<<static_cast<unsigned int>((kc_n + 255) / 256), 256>>>(
        eng->d_x_buf, eng->d_dsa_kv_cmpr[dslot] + static_cast<size_t>(prev_len) * kMlaKvLoraRank, kc_n);
    cudaMemcpy(eng->d_x_buf, k_pe, kp_n * sizeof(float), cudaMemcpyHostToDevice);
    copy_f32_to_fp16_kernel<<<static_cast<unsigned int>((kp_n + 255) / 256), 256>>>(
        eng->d_x_buf, eng->d_dsa_k_pe[dslot] + static_cast<size_t>(prev_len) * kMlaKPeDim, kp_n);
    std::memcpy(eng->h_dsa_ik[dslot].data() + static_cast<size_t>(prev_len) * kIdxHeadDim,
                ik, static_cast<size_t>(n_nodes) * kIdxHeadDim * sizeof(float));

    // 2) ancestor_mask[T] に従う厳密ツリー因果注意を GPU 4 で一括計算
    const size_t q_n = static_cast<size_t>(n_nodes) * kNumHeads * kMlaQCatDim;
    const size_t out_n = static_cast<size_t>(n_nodes) * kNumHeads * kMlaKvLoraRank;
    cudaMemcpy(eng->d_tree_masks, valid_masks, static_cast<size_t>(n_nodes) * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(eng->d_x_buf, q_cat, q_n * sizeof(float), cudaMemcpyHostToDevice);
    kimi_dsa_mla_tree_attn_kernel<<<dim3(kNumHeads, n_nodes), 128>>>(
        eng->d_x_buf, eng->d_dsa_kv_cmpr[dslot], eng->d_dsa_k_pe[dslot],
        eng->d_tree_masks, eng->d_y_buf, prev_len, n_nodes);
    if (cudaGetLastError() != cudaSuccess) return -4;
    cudaMemcpy(out_ctx_lat, eng->d_y_buf, out_n * sizeof(float), cudaMemcpyDeviceToHost);

    eng->dsa_layer_ctx[dslot] = prev_len + n_nodes;
    eng->cur_ctx_len = prev_len + n_nodes;
    eng->tree_step_pending = true;
    eng->tree_pending_n_nodes = n_nodes;
    eng->tree_pending_base_ctx = prev_len;
    eng->last_step_tokens = n_nodes;
    eng->kv_generation_id += 1;
    return 0;
}

int32_t kimi_v7_engine_commit_tree_path(
    void* handle,
    const KisnTreeCommitPlan* commit,
    int32_t new_anchor_token_id) {
    if (!handle || !commit || commit->n_winner_nodes <= 0 || commit->n_winner_nodes > kKimiTreeMaxNodes) {
        return -1;
    }
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (!eng->has_kv_kda_states && eng->n_resident_kda_slots <= 0 && eng->n_local_dsa_layers <= 0) return -5;
    if (!eng->tree_step_pending) {
        // 部分層検証等で二次局所 KDA/DSA GPU がツリー検証に未参加だった場合は安全 no-op
        return eng->has_kv_kda_states ? -2 : 0;
    }
    const int32_t L = commit->n_winner_nodes;
    const int32_t n_nodes = eng->tree_pending_n_nodes;
    if (commit->winner_nodes[0] != 0) return -3;
    // 厳密単調増加 (winner_nodes[k] > winner_nodes[k-1]) により winner_nodes[k] >= k が保証され、
    // インプレース前方圧縮コピーで上書き競合が起きない不変条件をランタイム検査する。
    for (int32_t k = 0; k < L; ++k) {
        const int32_t w = commit->winner_nodes[k];
        if (w < 0 || w >= n_nodes) return -3;
        if (k > 0 && w <= commit->winner_nodes[k - 1]) return -3;
    }

    cudaSetDevice(eng->gpu_idx);

    // 1) DSA 層 (主 GPU および局所 DSA 所有二次 GPU): 勝者経路 [winner_nodes[0..L-1]] のみ連続 KV へ圧縮確定
    bool dsa_used_compute_stream = false;
    if (eng->has_kv_kda_states || eng->n_local_dsa_layers > 0) {
        for (int s = 0; s < kNumDsaLayers; ++s) {
            if (!eng->dsa_tree_active[s]) continue;
            const int32_t base = eng->dsa_tree_prev_len[s];
            const bool has_gpu_kv = (eng->d_dsa_kv_cmpr[s] != nullptr && eng->d_dsa_k_pe[s] != nullptr);
            const bool has_host_ik = !eng->h_dsa_ik[s].empty();
            const bool has_snap_iq = (eng->dsa_snap_iq[s].size() >= static_cast<size_t>(n_nodes) * kIdxNumHeads * kIdxHeadDim);
            const bool has_snap_iw = (eng->dsa_snap_iw[s].size() >= static_cast<size_t>(n_nodes) * kIdxNumHeads);
            for (int32_t k = 0; k < L; ++k) {
                const int32_t w = commit->winner_nodes[k];
                if (w != k) {
                    if (has_gpu_kv) {
                        cudaMemcpyAsync(eng->d_dsa_kv_cmpr[s] + static_cast<size_t>(base + k) * kMlaKvLoraRank,
                                        eng->d_dsa_kv_cmpr[s] + static_cast<size_t>(base + w) * kMlaKvLoraRank,
                                        kMlaKvLoraRank * sizeof(__half), cudaMemcpyDeviceToDevice, eng->compute_stream);
                        cudaMemcpyAsync(eng->d_dsa_k_pe[s] + static_cast<size_t>(base + k) * kMlaKPeDim,
                                        eng->d_dsa_k_pe[s] + static_cast<size_t>(base + w) * kMlaKPeDim,
                                        kMlaKPeDim * sizeof(__half), cudaMemcpyDeviceToDevice, eng->compute_stream);
                        dsa_used_compute_stream = true;
                    }
                    if (has_host_ik) {
                        std::memcpy(eng->h_dsa_ik[s].data() + static_cast<size_t>(base + k) * kIdxHeadDim,
                                    eng->h_dsa_ik[s].data() + static_cast<size_t>(base + w) * kIdxHeadDim,
                                    kIdxHeadDim * sizeof(float));
                    }
                    if (has_snap_iq) {
                        std::memcpy(eng->dsa_snap_iq[s].data() + static_cast<size_t>(k) * kIdxNumHeads * kIdxHeadDim,
                                    eng->dsa_snap_iq[s].data() + static_cast<size_t>(w) * kIdxNumHeads * kIdxHeadDim,
                                    static_cast<size_t>(kIdxNumHeads) * kIdxHeadDim * sizeof(float));
                    }
                    if (has_snap_iw) {
                        std::memcpy(eng->dsa_snap_iw[s].data() + static_cast<size_t>(k) * kIdxNumHeads,
                                    eng->dsa_snap_iw[s].data() + static_cast<size_t>(w) * kIdxNumHeads,
                                    static_cast<size_t>(kIdxNumHeads) * sizeof(float));
                    }
                }
            }
            eng->dsa_layer_ctx[s] = base + L;
            if (has_snap_iq && has_snap_iw) {
                eng->dsa_snap_prev_len[s] = base;
                eng->dsa_snap_n_tok[s] = L;
            } else {
                eng->dsa_snap_prev_len[s] = 0;
                eng->dsa_snap_n_tok[s] = 0;
            }
            eng->dsa_tree_active[s] = false;
        }
    }

    // 2) KDA 層: スナップショットから勝者経路 L トークンだけ GPU 起動で厳密確定
    //    (デバイス履歴時は 100% VRAM 完結、従来ホスト履歴時も完全互換)
    KdaNodeIdList winner_ids{};
    for (int32_t k = 0; k < L; ++k) winner_ids.ids[k] = commit->winner_nodes[k];
    std::vector<float> w_q, w_k, w_v, w_g1, w_b, w_g2;
    bool used_compute_stream = false;
    bool used_default_stream = false;
    for (int s = 0; s < kNumKdaLayers; ++s) {
        KdaLayerState& st = eng->kda_states[s];
        if (!st.tree_active) continue;
        const int32_t pslot = eng->kda_pool_slot[s];
        if (pslot >= 0 && st.hist_on_device && eng->d_kda_hist_pool && eng->kda_fused_params[s].registered) {
            cudaMemcpyAsync(kda_resident_state_ptr(eng, pslot), kda_resident_snap_ptr(eng, pslot),
                            kKdaStateBytesPerLayer, cudaMemcpyDeviceToDevice, eng->compute_stream);
            cudaMemcpyAsync(kda_resident_conv_ptr(eng, pslot), kda_resident_conv_snap_ptr(eng, pslot),
                            kKdaConvBytesPerLayer, cudaMemcpyDeviceToDevice, eng->compute_stream);
            run_kda_device_replay(eng, s, pslot, winner_ids, L);
            st.cur_ctx_len = st.snap_ctx_len + L;
            st.tree_active = false;
            used_compute_stream = true;
            continue;
        }
        if (w_q.empty()) {
            w_q.resize(static_cast<size_t>(L) * kKdaInnerDim);
            w_k.resize(static_cast<size_t>(L) * kKdaInnerDim);
            w_v.resize(static_cast<size_t>(L) * kKdaInnerDim);
            w_g1.resize(static_cast<size_t>(L) * kKdaInnerDim);
            w_b.resize(static_cast<size_t>(L) * kNumHeads);
            w_g2.resize(static_cast<size_t>(L) * kKdaInnerDim);
        }
        if (pslot >= 0) {
            cudaMemcpyAsync(kda_resident_state_ptr(eng, pslot), kda_resident_snap_ptr(eng, pslot),
                            kKdaStateBytesPerLayer, cudaMemcpyDeviceToDevice);
            cudaMemcpyAsync(kda_resident_conv_ptr(eng, pslot), kda_resident_conv_snap_ptr(eng, pslot),
                            kKdaConvBytesPerLayer, cudaMemcpyDeviceToDevice);
            used_default_stream = true;
        } else {
            st.conv_q = st.snap_conv_q;
            st.conv_k = st.snap_conv_k;
            st.conv_v = st.snap_conv_v;
            st.delta_s = st.snap_delta_s;
        }
        st.cur_ctx_len = st.snap_ctx_len;
        for (int32_t k = 0; k < L; ++k) {
            const int32_t w = commit->winner_nodes[k];
            const size_t src_i = static_cast<size_t>(w) * kKdaInnerDim;
            const size_t dst_i = static_cast<size_t>(k) * kKdaInnerDim;
            std::memcpy(w_q.data() + dst_i, st.hist_q_raw.data() + src_i, kKdaInnerDim * sizeof(float));
            std::memcpy(w_k.data() + dst_i, st.hist_k_raw.data() + src_i, kKdaInnerDim * sizeof(float));
            std::memcpy(w_v.data() + dst_i, st.hist_v_raw.data() + src_i, kKdaInnerDim * sizeof(float));
            std::memcpy(w_g1.data() + dst_i, st.hist_g1.data() + src_i, kKdaInnerDim * sizeof(float));
            std::memcpy(w_g2.data() + dst_i, st.hist_g2.data() + src_i, kKdaInnerDim * sizeof(float));
            std::memcpy(w_b.data() + static_cast<size_t>(k) * kNumHeads,
                        st.hist_beta.data() + static_cast<size_t>(w) * kNumHeads, kNumHeads * sizeof(float));
        }
        float* d_state_ptr = (pslot >= 0) ? kda_resident_state_ptr(eng, pslot) : nullptr;
        float* d_conv_ptr  = (pslot >= 0) ? kda_resident_conv_ptr(eng, pslot) : nullptr;
        run_kda_gpu_core(eng, st, d_state_ptr, d_conv_ptr, false,
                         w_q.data(), w_k.data(), w_v.data(),
                         st.hist_q_conv_w.data(), st.hist_k_conv_w.data(), st.hist_v_conv_w.data(),
                         w_g1.data(), w_b.data(), st.hist_o_norm_w.data(), w_g2.data(),
                         nullptr, L);
        st.tree_active = false;
    }
    if (used_compute_stream || dsa_used_compute_stream) cudaStreamSynchronize(eng->compute_stream);
    if (used_default_stream) cudaStreamSynchronize(0);

    if (!eng->has_kv_kda_states) {
        eng->cur_ctx_len = eng->tree_pending_base_ctx + L;
        eng->last_step_tokens = L;
        eng->tree_step_pending = false;
        eng->tree_pending_n_nodes = 0;
        eng->kv_generation_id += 1;
        return 0;
    }

    // 3) aux_hidden_states [n_nodes, 5, 7168] も勝者経路 [0..L-1] へインプレース圧縮 (GPU / ホスト退避の両方を同期)
    const size_t tok_elems = static_cast<size_t>(kKimiDsparkAuxLayerCount) * kHiddenDim;
    if (eng->last_step_tokens == n_nodes) {
        for (int32_t k = 0; k < L; ++k) {
            const int32_t w = commit->winner_nodes[k];
            if (w != k) {
                cudaMemcpy(eng->d_aux_hidden + static_cast<size_t>(k) * tok_elems,
                           eng->d_aux_hidden + static_cast<size_t>(w) * tok_elems,
                           tok_elems * sizeof(__half), cudaMemcpyDeviceToDevice);
            }
        }
    }
    if (eng->aux_hidden_full_tokens == n_nodes &&
        eng->h_aux_hidden_full.size() >= static_cast<size_t>(n_nodes) * tok_elems) {
        std::vector<__half> compacted(static_cast<size_t>(L) * tok_elems);
        for (int32_t k = 0; k < L; ++k) {
            const int32_t w = commit->winner_nodes[k];
            std::memcpy(compacted.data() + static_cast<size_t>(k) * tok_elems,
                        eng->h_aux_hidden_full.data() + static_cast<size_t>(w) * tok_elems,
                        tok_elems * sizeof(__half));
        }
        eng->h_aux_hidden_full.swap(compacted);
        eng->aux_hidden_full_tokens = L;
    } else {
        eng->aux_hidden_full_tokens = std::min(eng->aux_hidden_full_tokens, L);
    }

    eng->cur_ctx_len = eng->tree_pending_base_ctx + L;
    if (eng->export_dsa_slot >= 0 && eng->export_dsa_slot < kNumDsaLayers &&
        eng->dsa_layer_ctx[eng->export_dsa_slot] > eng->cur_ctx_len) {
        eng->dsa_layer_ctx[eng->export_dsa_slot] = eng->cur_ctx_len;
    }
    eng->last_step_tokens = L;
    if (new_anchor_token_id >= 0) eng->last_anchor_token_id = new_anchor_token_id;
    eng->tree_step_pending = false;
    eng->tree_pending_n_nodes = 0;

    // 4) 勝者末尾ノード基準で 4 層 Multi-DSA Top-8 ページを再計算し、世代番号を更新
    refresh_aggregated_dspark_top_pages(eng, eng->cur_ctx_len);
    eng->kv_generation_id += 1;
    return 0;
}

int32_t kimi_v7_engine_get_dspark_export(void* handle, KisnDsparkTargetExportView* out_view) {
    if (!handle || !out_view) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (!eng->has_kv_kda_states) return -5;
    const int32_t dslot = eng->export_dsa_slot;
    out_view->aux_hidden_states = eng->d_aux_hidden;
    out_view->n_step_tokens     = eng->last_step_tokens;
    out_view->l92_kv_cmpr       = eng->d_dsa_kv_cmpr[dslot];
    out_view->l92_k_pe          = eng->d_dsa_k_pe[dslot];
    out_view->ctx_len           = eng->dsa_layer_ctx[dslot];
    out_view->l92_top_page_ids  = eng->d_l92_top_page_ids;
    out_view->n_selected_pages  = eng->n_selected_pages;
    out_view->page_size_tokens  = eng->page_size_tokens;
    out_view->anchor_pos        = std::max(0, eng->dsa_layer_ctx[dslot] - 1);
    out_view->anchor_token_id   = eng->last_anchor_token_id;
    out_view->kv_generation_id  = eng->kv_generation_id;
    return 0;
}

int32_t kimi_v7_engine_copy_top_pages_host(void* handle, int32_t* out_pages, int32_t max_pages) {
    if (!handle || !out_pages || max_pages <= 0) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    const int32_t n = std::min(max_pages, eng->n_selected_pages);
    std::memcpy(out_pages, eng->h_l92_top_page_ids, static_cast<size_t>(n) * sizeof(int32_t));
    return n;
}

int32_t kimi_v7_engine_get_max_step_tokens(void) {
    return kMaxStepTokens;
}

int32_t kimi_v7_engine_copy_aux_hidden_host(
    void* handle,
    int32_t tok_index,        // 0..aux_hidden_full_tokens-1 (チャンク未使用の長プロンプトも全件読み出し可能)
    float* out_f32_host) {    // [5, 7168] FP32
    if (!handle || !out_f32_host || tok_index < 0) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    const size_t n = static_cast<size_t>(kKimiDsparkAuxLayerCount) * kHiddenDim;
    // ホスト側全トークン退避が有効なら D2H 転送不要で任意長プロンプトの tok_index を直接復元する
    if (eng->aux_hidden_full_tokens > 0 && tok_index < eng->aux_hidden_full_tokens &&
        eng->h_aux_hidden_full.size() >= static_cast<size_t>(tok_index + 1) * n) {
        const __half* src = eng->h_aux_hidden_full.data() + static_cast<size_t>(tok_index) * n;
        for (size_t i = 0; i < n; ++i) out_f32_host[i] = __half2float(src[i]);
        return 0;
    }
    if (tok_index >= eng->last_step_tokens) {
        std::fprintf(
            stderr,
            "[V7-FAST] copy_aux_hidden_host out of range: tok_index=%d (aux_full=%d, last_step=%d, max_step=%d)\n",
            tok_index,
            eng->aux_hidden_full_tokens,
            eng->last_step_tokens,
            kMaxStepTokens);
        return -2;
    }
    cudaSetDevice(eng->gpu_idx);
    // 単一 GPU シングルループで compute_stream 上に非同期書込みした d_aux_hidden の完了を保証
    if (eng->compute_stream) {
        (void)cudaStreamSynchronize(eng->compute_stream);
    }
    std::vector<__half> h_fp16(n);
    const size_t src_off = static_cast<size_t>(tok_index) * n;
    cudaMemcpy(h_fp16.data(), eng->d_aux_hidden + src_off, n * sizeof(__half), cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < n; ++i) out_f32_host[i] = __half2float(h_fp16[i]);
    return 0;
}

// ============================================================================
// GPU 常駐 常駐 INT8-g128 線形 API (オプトイン: DSpark / lm_head 常駐高速化用)
// ============================================================================
int32_t kimi_v7_engine_get_device_info(
    void* handle,
    int32_t* out_major,
    int32_t* out_minor,
    uint64_t* out_free_bytes,
    uint64_t* out_total_bytes) {
    if (!handle) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    cudaSetDevice(eng->gpu_idx);
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, eng->gpu_idx) != cudaSuccess) return -2;
    size_t vfree = 0, vtot = 0;
    query_device_free_bytes_unified_aware(eng->gpu_idx, &vfree, &vtot);
    if (out_major) *out_major = prop.major;
    if (out_minor) *out_minor = prop.minor;
    if (out_free_bytes) *out_free_bytes = static_cast<uint64_t>(vfree);
    if (out_total_bytes) *out_total_bytes = static_cast<uint64_t>(vtot);
    return 0;
}

// BF16 ホスト行列 [out_dim, in_dim] を OpenMP 並列で対称 INT8-g128 量子化し、
// 安全空き VRAM (sm_70: >= 1.0 GiB, sm_86+: >= 2.0 GiB) を厳守しつつ GPU HBM2 へ常駐登録する。
// 成功時は weight_id >= 0 を返し、空き不足または引数不正時は負のエラーコードを返す。
int32_t kimi_v7_engine_register_int8_g128_from_bf16(
    void* handle,
    const uint16_t* w_bf16_host,
    int32_t out_dim,
    int32_t in_dim) {
    if (!handle || !w_bf16_host || out_dim <= 0 || in_dim <= 0 || (in_dim % kKimiResidentInt8GroupSize) != 0) {
        return -1;
    }
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    cudaSetDevice(eng->gpu_idx);

    const int32_t n_groups = in_dim / kKimiResidentInt8GroupSize;
    const size_t w_bytes = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim);
    const size_t s_bytes = static_cast<size_t>(out_dim) * static_cast<size_t>(n_groups) * sizeof(float);
    const size_t rm_bytes = static_cast<size_t>(out_dim) * sizeof(float);
    const size_t min_free = eng->min_free_after_alloc_bytes;
    size_t vfree = 0, vtot = 0;
    query_device_free_bytes_unified_aware(eng->gpu_idx, &vfree, &vtot);
    if (vfree < w_bytes + s_bytes + rm_bytes + min_free) {
        return -2;  // 安全空き VRAM 下限を下回るため拒否 (呼び出し側は BF16 ストリーミングへ自動フォールバック)
    }

    std::vector<int8_t> h_w(w_bytes);
    std::vector<float> h_s(static_cast<size_t>(out_dim) * static_cast<size_t>(n_groups));
    std::vector<float> h_rm(static_cast<size_t>(out_dim), 0.0f);
    #pragma omp parallel for num_threads(kOmpCopyThreads) schedule(static)
    for (int32_t r = 0; r < out_dim; ++r) {
        const uint16_t* src_row = w_bf16_host + static_cast<size_t>(r) * static_cast<size_t>(in_dim);
        int8_t* dst_row = h_w.data() + static_cast<size_t>(r) * static_cast<size_t>(in_dim);
        float* sc_row = h_s.data() + static_cast<size_t>(r) * static_cast<size_t>(n_groups);
        float row_max_s = 0.0f;
        for (int32_t g = 0; g < n_groups; ++g) {
            const int32_t base = g * kKimiResidentInt8GroupSize;
            float amax = 0.0f;
            float vals[kKimiResidentInt8GroupSize];
            for (int32_t j = 0; j < kKimiResidentInt8GroupSize; ++j) {
                const float v = bf16_u16_to_f32_host(src_row[base + j]);
                vals[j] = v;
                const float av = std::fabs(v);
                if (av > amax) amax = av;
            }
            const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
            const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            sc_row[g] = sc;
            if (sc > row_max_s) row_max_s = sc;
            for (int32_t j = 0; j < kKimiResidentInt8GroupSize; ++j) {
                int32_t q = static_cast<int32_t>(std::lrintf(vals[j] * inv_sc));
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                dst_row[base + j] = static_cast<int8_t>(q);
            }
        }
        h_rm[static_cast<size_t>(r)] = row_max_s;
    }

    KimiV7FastEngine::ResidentInt8Matrix mat{};
    mat.out_dim = out_dim;
    mat.in_dim = in_dim;
    if (cudaMalloc(&mat.d_w_i8, w_bytes) != cudaSuccess ||
        cudaMalloc(&mat.d_s_f32, s_bytes) != cudaSuccess ||
        cudaMalloc(&mat.d_row_max_f32, rm_bytes) != cudaSuccess) {
        if (mat.d_w_i8) cudaFree(mat.d_w_i8);
        if (mat.d_s_f32) cudaFree(mat.d_s_f32);
        if (mat.d_row_max_f32) cudaFree(mat.d_row_max_f32);
        return -3;
    }
    if (cudaMemcpy(mat.d_w_i8, h_w.data(), w_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(mat.d_s_f32, h_s.data(), s_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(mat.d_row_max_f32, h_rm.data(), rm_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(mat.d_w_i8);
        cudaFree(mat.d_s_f32);
        cudaFree(mat.d_row_max_f32);
        return -4;
    }
    const int32_t wid = static_cast<int32_t>(eng->resident_int8.size());
    eng->resident_int8.push_back(mat);
    eng->resident_int8_bytes += static_cast<int64_t>(w_bytes + s_bytes + rm_bytes);
    return wid;
}

int32_t kimi_v7_engine_int8_g128_linear(
    void* handle,
    int32_t weight_id,
    const float* x_host,
    float* y_host,
    int32_t n_tok) {
    if (!handle || !x_host || !y_host || n_tok <= 0) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (weight_id < 0 || weight_id >= static_cast<int32_t>(eng->resident_int8.size())) return -2;
    const auto& mat = eng->resident_int8[static_cast<size_t>(weight_id)];
    const int32_t in_dim = mat.in_dim;
    const int32_t out_dim = mat.out_dim;
    if (static_cast<size_t>(std::max(in_dim, out_dim)) > eng->act_buf_floats) return -3;
    cudaSetDevice(eng->gpu_idx);

    const int32_t max_t_batch = std::max(
        1, static_cast<int32_t>(eng->act_buf_floats / static_cast<size_t>(std::max(in_dim, out_dim))));

    for (int32_t tb = 0; tb < n_tok; tb += max_t_batch) {
        const int32_t cur_t = std::min(max_t_batch, n_tok - tb);
        h2d_floats_async(eng, eng->d_x_buf,
                         x_host + static_cast<size_t>(tb) * static_cast<size_t>(in_dim),
                         static_cast<size_t>(cur_t) * static_cast<size_t>(in_dim));
        const int32_t rc = dispatch_resident_linear_dev(
            eng, kWeightKindInt8, weight_id, eng->d_x_buf, eng->d_y_buf, cur_t, eng->compute_stream);
        if (rc != 0 || cudaGetLastError() != cudaSuccess) return -4;
        if (d2h_floats_sync(eng, y_host + static_cast<size_t>(tb) * static_cast<size_t>(out_dim),
                            eng->d_y_buf,
                            static_cast<size_t>(cur_t) * static_cast<size_t>(out_dim)) != cudaSuccess) {
            return -5;
        }
    }
    return 0;
}

// GB10 Option B オプトイン: MXFP8 (block-32 E8M0) ホスト行列を OpenMP 並列で 2 段階スケール
// NVFP4 block-16 (E2M1 + FP8 E4M3fn + 行単位 FP32 row_scale2) へ量子化して VRAM 常駐登録する。
// 安全空き VRAM 下限 (`eng->min_free_after_alloc_bytes`) を厳守し、不足時は `-2` で拒否する。
int32_t kimi_v7_engine_register_nvfp4_from_mxfp8(
    void* handle,
    const uint8_t* w_fp8_host,
    const uint8_t* s_e8m0_host,
    int32_t out_dim,
    int32_t in_dim) {
    if (!handle || !w_fp8_host || !s_e8m0_host || out_dim <= 0 || in_dim <= 0 ||
        (in_dim % kMxfp8GroupSize) != 0) {
        return -1;
    }
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    cudaSetDevice(eng->gpu_idx);

    const int32_t nib_row = in_dim / 2;
    const int32_t n_blks  = in_dim / kimi_v7::gb10_spine::kGb10SpineNvfp4BlockSize;
    const int32_t mx_grps = in_dim / kMxfp8GroupSize;
    const size_t nib_bytes = static_cast<size_t>(out_dim) * static_cast<size_t>(nib_row);
    const size_t sc_bytes  = static_cast<size_t>(out_dim) * static_cast<size_t>(n_blks);
    const size_t rs2_bytes = static_cast<size_t>(out_dim) * sizeof(float);

    size_t vfree = 0, vtot = 0;
    query_device_free_bytes_unified_aware(eng->gpu_idx, &vfree, &vtot);
    if (vfree < nib_bytes + sc_bytes + rs2_bytes + eng->min_free_after_alloc_bytes) {
        return -2;  // 安全空き VRAM / Swap=0 フロアを下回るため拒否
    }

    float fp8_lut[256];
    for (int i = 0; i < 256; ++i) fp8_lut[i] = decode_fp8_e4m3fn(static_cast<uint8_t>(i));

    std::vector<uint8_t> h_nib(nib_bytes);
    std::vector<uint8_t> h_sc(sc_bytes);
    std::vector<float>   h_rs2(static_cast<size_t>(out_dim), 0.0f);

    #pragma omp parallel for num_threads(kOmpCopyThreads) schedule(static)
    for (int32_t r = 0; r < out_dim; ++r) {
        const uint8_t* src_w = w_fp8_host  + static_cast<size_t>(r) * static_cast<size_t>(in_dim);
        const uint8_t* src_s = s_e8m0_host + static_cast<size_t>(r) * static_cast<size_t>(mx_grps);
        std::vector<float> row_f32(static_cast<size_t>(in_dim));
        float row_amax = 0.0f;
        for (int32_t g = 0; g < mx_grps; ++g) {
            const float gs = kimi_v7::gb10_spine::decode_mxfp8_e8m0_portable(src_s[g]);
            const int32_t base = g * kMxfp8GroupSize;
            for (int32_t i = 0; i < kMxfp8GroupSize; ++i) {
                const float v = fp8_lut[src_w[base + i]] * gs;
                row_f32[static_cast<size_t>(base + i)] = v;
                const float av = std::fabs(v);
                if (av > row_amax) row_amax = av;
            }
        }
        const float r_s2 = (row_amax > 0.0f)
            ? (row_amax / (kimi_v7::gb10_spine::kGb10Nvfp4MaxFp4Val * kimi_v7::gb10_spine::kGb10Nvfp4MaxFp8Val))
            : 0.0f;
        h_rs2[static_cast<size_t>(r)] = r_s2;

        uint8_t* dst_nib = h_nib.data() + static_cast<size_t>(r) * static_cast<size_t>(nib_row);
        uint8_t* dst_sc  = h_sc.data()  + static_cast<size_t>(r) * static_cast<size_t>(n_blks);
        for (int32_t b = 0; b < n_blks; ++b) {
            const int32_t base = b * kimi_v7::gb10_spine::kGb10SpineNvfp4BlockSize;
            float blk_amax = 0.0f;
            for (int32_t i = 0; i < kimi_v7::gb10_spine::kGb10SpineNvfp4BlockSize; ++i) {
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
                const uint8_t lo = kimi_v7::gb10_spine::encode_fp4_e2m1_nearest(row_f32[static_cast<size_t>(base + 2 * j + 0)] * inv_eff);
                const uint8_t hi = kimi_v7::gb10_spine::encode_fp4_e2m1_nearest(row_f32[static_cast<size_t>(base + 2 * j + 1)] * inv_eff);
                dst_nib[b * 8 + j] = static_cast<uint8_t>((hi << 4) | (lo & 0x0Fu));
            }
        }
    }

    KimiV7FastEngine::ResidentNvfp4Matrix mat{};
    mat.out_dim = out_dim;
    mat.in_dim  = in_dim;
    if (cudaMalloc(&mat.d_w_nibbles, nib_bytes) != cudaSuccess ||
        cudaMalloc(&mat.d_sc_fp8, sc_bytes) != cudaSuccess ||
        cudaMalloc(&mat.d_row_scale2, rs2_bytes) != cudaSuccess) {
        if (mat.d_w_nibbles) cudaFree(mat.d_w_nibbles);
        if (mat.d_sc_fp8) cudaFree(mat.d_sc_fp8);
        if (mat.d_row_scale2) cudaFree(mat.d_row_scale2);
        return -3;
    }
    if (cudaMemcpy(mat.d_w_nibbles, h_nib.data(), nib_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(mat.d_sc_fp8, h_sc.data(), sc_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(mat.d_row_scale2, h_rs2.data(), rs2_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(mat.d_w_nibbles);
        cudaFree(mat.d_sc_fp8);
        cudaFree(mat.d_row_scale2);
        return -4;
    }
    const int32_t wid = static_cast<int32_t>(eng->resident_nvfp4.size());
    eng->resident_nvfp4.push_back(mat);
    eng->resident_nvfp4_bytes += static_cast<int64_t>(nib_bytes + sc_bytes + rs2_bytes);
    return wid;
}

int32_t kimi_v7_engine_nvfp4_resident_linear(
    void* handle,
    int32_t wid,
    const float* x_host,
    float* y_host,
    int32_t n_tok) {
    if (!handle || !x_host || !y_host || n_tok <= 0) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (wid < 0 || wid >= static_cast<int32_t>(eng->resident_nvfp4.size())) return -2;
    const auto& mat = eng->resident_nvfp4[static_cast<size_t>(wid)];
    const int32_t in_dim = mat.in_dim;
    const int32_t out_dim = mat.out_dim;
    if (static_cast<size_t>(std::max(in_dim, out_dim)) > eng->act_buf_floats) return -3;
    cudaSetDevice(eng->gpu_idx);

    const int32_t max_t_batch = std::max(
        1, static_cast<int32_t>(eng->act_buf_floats / static_cast<size_t>(std::max(in_dim, out_dim))));
    for (int32_t tb = 0; tb < n_tok; tb += max_t_batch) {
        const int32_t cur_t = std::min(max_t_batch, n_tok - tb);
        h2d_floats_async(eng, eng->d_x_buf,
                         x_host + static_cast<size_t>(tb) * static_cast<size_t>(in_dim),
                         static_cast<size_t>(cur_t) * static_cast<size_t>(in_dim));
        const int32_t rc = dispatch_resident_linear_dev(
            eng, kWeightKindNvfp4, wid, eng->d_x_buf, eng->d_y_buf, cur_t, eng->compute_stream);
        if (rc != 0 || cudaGetLastError() != cudaSuccess) return -4;
        if (d2h_floats_sync(eng, y_host + static_cast<size_t>(tb) * static_cast<size_t>(out_dim),
                            eng->d_y_buf,
                            static_cast<size_t>(cur_t) * static_cast<size_t>(out_dim)) != cudaSuccess) {
            return -5;
        }
    }
    return 0;
}

// DSA Absorbed MLA の `q_abs = q_nope @ k_b` を BF16 生重みから GPU 直計算する (24 MiB -> 1 スロット収容)
int32_t kimi_v7_engine_dsa_kvb_qabs(
    void* handle,
    const float* q_nope_host,        // [n_tok, 96, 128]
    const uint16_t* kv_b_bf16_host,  // [96, 256, 512]
    float* q_abs_host,               // [n_tok, 96, 512]
    int32_t n_tok) {
    if (!handle || !q_nope_host || !kv_b_bf16_host || !q_abs_host || n_tok <= 0) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (!eng->has_streaming_slots) return -5;
    cudaSetDevice(eng->gpu_idx);

    const size_t kvb_bytes = static_cast<size_t>(kDsaKvbTotalRows) * kDsaKvbInDim * sizeof(uint16_t);
    if (kvb_bytes > kGpuWeightSlotBytes) return -2;
    parallel_memcpy_to_pinned(eng->h_pin_w[0], kv_b_bf16_host, kvb_bytes);
    cudaMemcpyAsync(eng->d_w_slot[0], eng->h_pin_w[0], kvb_bytes, cudaMemcpyHostToDevice, eng->lin_streams[0]);

    const size_t out_tok_elems = static_cast<size_t>(kNumHeads) * kMlaKvLoraRank;
    const size_t in_tok_elems = static_cast<size_t>(kNumHeads) * kDsaKvbHeadDim;
    const int32_t max_t_batch = std::max(1, static_cast<int32_t>(eng->act_buf_floats / out_tok_elems));
    for (int32_t tb = 0; tb < n_tok; tb += max_t_batch) {
        const int32_t cur_t = std::min(max_t_batch, n_tok - tb);
        cudaMemcpyAsync(eng->d_x_buf, q_nope_host + static_cast<size_t>(tb) * in_tok_elems,
                        static_cast<size_t>(cur_t) * in_tok_elems * sizeof(float),
                        cudaMemcpyHostToDevice, eng->lin_streams[0]);
        for (int32_t t0 = 0; t0 < cur_t; t0 += 8) {
            if (cur_t - t0 == 1) {
                kimi_dsa_kvb_qabs_kernel<1><<<dim3(4, kNumHeads), 128, 0, eng->lin_streams[0]>>>(
                    eng->d_x_buf, reinterpret_cast<const uint16_t*>(eng->d_w_slot[0]), eng->d_y_buf, cur_t, t0);
            } else {
                kimi_dsa_kvb_qabs_kernel<8><<<dim3(4, kNumHeads), 128, 0, eng->lin_streams[0]>>>(
                    eng->d_x_buf, reinterpret_cast<const uint16_t*>(eng->d_w_slot[0]), eng->d_y_buf, cur_t, t0);
            }
        }
        cudaStreamSynchronize(eng->lin_streams[0]);
        if (cudaGetLastError() != cudaSuccess) return -4;
        cudaMemcpy(q_abs_host + static_cast<size_t>(tb) * out_tok_elems, eng->d_y_buf,
                   static_cast<size_t>(cur_t) * out_tok_elems * sizeof(float), cudaMemcpyDeviceToHost);
    }
    return 0;
}

// DSA Absorbed MLA の `v_out = ctx_lat @ v_b^T` を BF16 生重みから GPU 直計算する
int32_t kimi_v7_engine_dsa_kvb_vout(
    void* handle,
    const float* ctx_lat_host,       // [n_tok, 96, 512]
    const uint16_t* kv_b_bf16_host,  // [96, 256, 512]
    float* v_out_host,               // [n_tok, 96, 128]
    int32_t n_tok) {
    if (!handle || !ctx_lat_host || !kv_b_bf16_host || !v_out_host || n_tok <= 0) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (!eng->has_streaming_slots) return -5;
    cudaSetDevice(eng->gpu_idx);

    const size_t kvb_bytes = static_cast<size_t>(kDsaKvbTotalRows) * kDsaKvbInDim * sizeof(uint16_t);
    if (kvb_bytes > kGpuWeightSlotBytes) return -2;
    parallel_memcpy_to_pinned(eng->h_pin_w[0], kv_b_bf16_host, kvb_bytes);
    cudaMemcpyAsync(eng->d_w_slot[0], eng->h_pin_w[0], kvb_bytes, cudaMemcpyHostToDevice, eng->lin_streams[0]);

    const size_t in_tok_elems = static_cast<size_t>(kNumHeads) * kMlaKvLoraRank;
    const size_t out_tok_elems = static_cast<size_t>(kNumHeads) * kDsaKvbHeadDim;
    const int32_t max_t_batch = std::max(1, static_cast<int32_t>(eng->act_buf_floats / in_tok_elems));
    for (int32_t tb = 0; tb < n_tok; tb += max_t_batch) {
        const int32_t cur_t = std::min(max_t_batch, n_tok - tb);
        cudaMemcpyAsync(eng->d_x_buf, ctx_lat_host + static_cast<size_t>(tb) * in_tok_elems,
                        static_cast<size_t>(cur_t) * in_tok_elems * sizeof(float),
                        cudaMemcpyHostToDevice, eng->lin_streams[0]);
        for (int32_t t0 = 0; t0 < cur_t; t0 += 8) {
            if (cur_t - t0 == 1) {
                kimi_dsa_kvb_vout_kernel<1><<<dim3(16, kNumHeads), 256, 0, eng->lin_streams[0]>>>(
                    eng->d_x_buf, reinterpret_cast<const uint16_t*>(eng->d_w_slot[0]), eng->d_y_buf, cur_t, t0);
            } else {
                kimi_dsa_kvb_vout_kernel<8><<<dim3(16, kNumHeads), 256, 0, eng->lin_streams[0]>>>(
                    eng->d_x_buf, reinterpret_cast<const uint16_t*>(eng->d_w_slot[0]), eng->d_y_buf, cur_t, t0);
            }
        }
        cudaStreamSynchronize(eng->lin_streams[0]);
        if (cudaGetLastError() != cudaSuccess) return -4;
        cudaMemcpy(v_out_host + static_cast<size_t>(tb) * out_tok_elems, eng->d_y_buf,
                   static_cast<size_t>(cur_t) * out_tok_elems * sizeof(float), cudaMemcpyDeviceToHost);
    }
    return 0;
}

// ============================================================================
// 100% VRAM 常駐 Spine API (オプトイン: MXFP8 / BF16 / DSA kv_b_proj + テレメトリ)
//   - 既存の sm_70 完全互換カーネル (`kimi_mxfp8_linear_kernel<1/8>`,
//     `kimi_bf16_linear_kernel<1/8>`, `kimi_dsa_kvb_{qabs,vout}_kernel<1/8>`) を
//     常駐デバイスポインタ (`row_offset=0, chunk_out_dim=out_dim`) へ直接起動する。
//   - ストリーミングスロット (`h_pin_w / d_w_slot`) を一切使用しないため、
//     `alloc_streaming_slots=0, alloc_kv_kda_states=0` のスリム二次 GPU でも動作する。
//   - すべての登録 API は `eng->min_free_after_alloc_bytes` を厳守し、空き不足または
//     cudaMalloc/cudaMemcpy 失敗時はリークゼロで `-1` を返す。
// ============================================================================

int32_t kimi_v7_engine_register_mxfp8(
    void* handle,
    const uint8_t* w_fp8_host,   // [out_dim, in_dim] F8_E4M3
    const uint8_t* s_e8m0_host,  // [out_dim, in_dim / 32] U8 E8M0
    int32_t out_dim,
    int32_t in_dim) {
    if (!handle || !w_fp8_host || !s_e8m0_host || out_dim <= 0 || in_dim <= 0 ||
        (in_dim % kMxfp8GroupSize) != 0) {
        return -1;
    }
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -1;

    const size_t s_cols = static_cast<size_t>(in_dim / kMxfp8GroupSize);
    const size_t w_bytes = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim);
    const size_t s_bytes = static_cast<size_t>(out_dim) * s_cols;
    size_t vfree = 0, vtot = 0;
    if (query_device_free_bytes_unified_aware(eng->gpu_idx, &vfree, &vtot) != cudaSuccess) return -1;
    if (vfree < w_bytes + s_bytes + eng->min_free_after_alloc_bytes) {
        return -1;
    }

    KimiV7FastEngine::ResidentMxfp8Matrix mat{};
    mat.out_dim = out_dim;
    mat.in_dim = in_dim;
    if (cudaMalloc(&mat.d_w_fp8, w_bytes) != cudaSuccess ||
        cudaMalloc(&mat.d_s_e8m0, s_bytes) != cudaSuccess) {
        if (mat.d_w_fp8) cudaFree(mat.d_w_fp8);
        if (mat.d_s_e8m0) cudaFree(mat.d_s_e8m0);
        return -1;
    }
    if (cudaMemcpy(mat.d_w_fp8, w_fp8_host, w_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(mat.d_s_e8m0, s_e8m0_host, s_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(mat.d_w_fp8);
        cudaFree(mat.d_s_e8m0);
        return -1;
    }
    const int32_t wid = static_cast<int32_t>(eng->resident_mxfp8.size());
    eng->resident_mxfp8.push_back(mat);
    eng->resident_mxfp8_bytes += static_cast<int64_t>(w_bytes + s_bytes);
    return wid;
}

int32_t kimi_v7_engine_mxfp8_resident_linear(
    void* handle,
    int32_t wid,
    const float* x_host,   // [n_tok, in_dim]
    float* y_host,         // [n_tok, out_dim]
    int32_t n_tok) {
    if (!handle || !x_host || !y_host || n_tok <= 0) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (wid < 0 || wid >= static_cast<int32_t>(eng->resident_mxfp8.size())) return -2;
    const auto& mat = eng->resident_mxfp8[static_cast<size_t>(wid)];
    const int32_t in_dim = mat.in_dim;
    const int32_t out_dim = mat.out_dim;
    if (static_cast<size_t>(std::max(in_dim, out_dim)) > eng->act_buf_floats) return -3;
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    const int32_t max_t_batch = std::max(
        1, static_cast<int32_t>(eng->act_buf_floats / static_cast<size_t>(std::max(in_dim, out_dim))));

    for (int32_t tb = 0; tb < n_tok; tb += max_t_batch) {
        const int32_t cur_t = std::min(max_t_batch, n_tok - tb);
        h2d_floats_async(eng, eng->d_x_buf,
                         x_host + static_cast<size_t>(tb) * static_cast<size_t>(in_dim),
                         static_cast<size_t>(cur_t) * static_cast<size_t>(in_dim));
        const int32_t rc = dispatch_resident_linear_dev(
            eng, kWeightKindMxfp8, wid, eng->d_x_buf, eng->d_y_buf, cur_t, eng->compute_stream);
        if (rc != 0) return rc;
        if (cudaGetLastError() != cudaSuccess) return -4;
        if (d2h_floats_sync(eng, y_host + static_cast<size_t>(tb) * static_cast<size_t>(out_dim),
                            eng->d_y_buf, static_cast<size_t>(cur_t) * static_cast<size_t>(out_dim)) != cudaSuccess) {
            return -4;
        }
    }
    return 0;
}

int32_t kimi_v7_engine_register_bf16(
    void* handle,
    const uint16_t* w_bf16_host,  // [out_dim, in_dim] BF16 (kv_b_proj は out_dim=24576, in_dim=512)
    int32_t out_dim,
    int32_t in_dim) {
    if (!handle || !w_bf16_host || out_dim <= 0 || in_dim <= 0) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -1;

    const size_t w_bytes = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim) * sizeof(uint16_t);
    size_t vfree = 0, vtot = 0;
    if (query_device_free_bytes_unified_aware(eng->gpu_idx, &vfree, &vtot) != cudaSuccess) return -1;
    if (vfree < w_bytes + eng->min_free_after_alloc_bytes) {
        return -1;
    }

    KimiV7FastEngine::ResidentBf16Matrix mat{};
    mat.out_dim = out_dim;
    mat.in_dim = in_dim;
    if (cudaMalloc(&mat.d_w_bf16, w_bytes) != cudaSuccess) {
        return -1;
    }
    if (cudaMemcpy(mat.d_w_bf16, w_bf16_host, w_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(mat.d_w_bf16);
        return -1;
    }
    const int32_t wid = static_cast<int32_t>(eng->resident_bf16.size());
    eng->resident_bf16.push_back(mat);
    eng->resident_bf16_bytes += static_cast<int64_t>(w_bytes);
    return wid;
}

int32_t kimi_v7_engine_bf16_resident_linear(
    void* handle,
    int32_t wid,
    const float* x_host,   // [n_tok, in_dim]
    float* y_host,         // [n_tok, out_dim]
    int32_t n_tok) {
    if (!handle || !x_host || !y_host || n_tok <= 0) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (wid < 0 || wid >= static_cast<int32_t>(eng->resident_bf16.size())) return -2;
    const auto& mat = eng->resident_bf16[static_cast<size_t>(wid)];
    const int32_t in_dim = mat.in_dim;
    const int32_t out_dim = mat.out_dim;
    if (static_cast<size_t>(std::max(in_dim, out_dim)) > eng->act_buf_floats) return -3;
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    const int32_t max_t_batch = std::max(
        1, static_cast<int32_t>(eng->act_buf_floats / static_cast<size_t>(std::max(in_dim, out_dim))));

    for (int32_t tb = 0; tb < n_tok; tb += max_t_batch) {
        const int32_t cur_t = std::min(max_t_batch, n_tok - tb);
        h2d_floats_async(eng, eng->d_x_buf,
                         x_host + static_cast<size_t>(tb) * static_cast<size_t>(in_dim),
                         static_cast<size_t>(cur_t) * static_cast<size_t>(in_dim));
        const int32_t rc = dispatch_resident_linear_dev(
            eng, kWeightKindBf16, wid, eng->d_x_buf, eng->d_y_buf, cur_t, eng->compute_stream);
        if (rc != 0) return rc;
        if (cudaGetLastError() != cudaSuccess) return -4;
        if (d2h_floats_sync(eng, y_host + static_cast<size_t>(tb) * static_cast<size_t>(out_dim),
                            eng->d_y_buf, static_cast<size_t>(cur_t) * static_cast<size_t>(out_dim)) != cudaSuccess) {
            return -4;
        }
    }
    return 0;
}

// 常駐 BF16 `kv_b_proj.weight` ([96, 256, 512] = [24576, 512] BF16 = 24 MiB) を用いた
// DSA Absorbed MLA `q_abs = q_nope @ k_b` のゼロ転送 GPU 実行
int32_t kimi_v7_engine_dsa_kvb_resident_qabs(
    void* handle,
    int32_t bf16_wid,
    const float* q_nope_host,  // [n_tok, 96, 128]
    float* q_abs_host,         // [n_tok, 96, 512]
    int32_t n_tok) {
    if (!handle || !q_nope_host || !q_abs_host || n_tok <= 0) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (bf16_wid < 0 || bf16_wid >= static_cast<int32_t>(eng->resident_bf16.size())) return -2;
    const auto& mat = eng->resident_bf16[static_cast<size_t>(bf16_wid)];
    const size_t expected_elems = static_cast<size_t>(kDsaKvbTotalRows) * static_cast<size_t>(kDsaKvbInDim);
    if (static_cast<size_t>(mat.out_dim) * static_cast<size_t>(mat.in_dim) != expected_elems) return -3;
    const size_t in_tok_elems = static_cast<size_t>(kNumHeads) * kDsaKvbHeadDim;
    const size_t out_tok_elems = static_cast<size_t>(kNumHeads) * kMlaKvLoraRank;
    if (out_tok_elems > eng->act_buf_floats) return -3;
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    const int32_t max_t_batch = std::max(1, static_cast<int32_t>(eng->act_buf_floats / out_tok_elems));
    for (int32_t tb = 0; tb < n_tok; tb += max_t_batch) {
        const int32_t cur_t = std::min(max_t_batch, n_tok - tb);
        cudaMemcpy(eng->d_x_buf, q_nope_host + static_cast<size_t>(tb) * in_tok_elems,
                   static_cast<size_t>(cur_t) * in_tok_elems * sizeof(float),
                   cudaMemcpyHostToDevice);
        for (int32_t t0 = 0; t0 < cur_t; t0 += kLinearTileTokens) {
            if (cur_t - t0 == 1) {
                kimi_dsa_kvb_qabs_kernel<1><<<dim3(kDsaKvbQabsGridX, kNumHeads), kDsaKvbHeadDim>>>(
                    eng->d_x_buf, mat.d_w_bf16, eng->d_y_buf, cur_t, t0);
            } else {
                kimi_dsa_kvb_qabs_kernel<8><<<dim3(kDsaKvbQabsGridX, kNumHeads), kDsaKvbHeadDim>>>(
                    eng->d_x_buf, mat.d_w_bf16, eng->d_y_buf, cur_t, t0);
            }
        }
        if (cudaGetLastError() != cudaSuccess) return -4;
        cudaMemcpy(q_abs_host + static_cast<size_t>(tb) * out_tok_elems, eng->d_y_buf,
                   static_cast<size_t>(cur_t) * out_tok_elems * sizeof(float),
                   cudaMemcpyDeviceToHost);
    }
    return 0;
}

// 常駐 BF16 `kv_b_proj.weight` ([96, 256, 512] = [24576, 512] BF16 = 24 MiB) を用いた
// DSA Absorbed MLA `v_out = wv @ v_b^T` のゼロ転送 GPU 実行
int32_t kimi_v7_engine_dsa_kvb_resident_vout(
    void* handle,
    int32_t bf16_wid,
    const float* wv_host,      // [n_tok, 96, 512]
    float* out_host,           // [n_tok, 96, 128]
    int32_t n_tok) {
    if (!handle || !wv_host || !out_host || n_tok <= 0) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (bf16_wid < 0 || bf16_wid >= static_cast<int32_t>(eng->resident_bf16.size())) return -2;
    const auto& mat = eng->resident_bf16[static_cast<size_t>(bf16_wid)];
    const size_t expected_elems = static_cast<size_t>(kDsaKvbTotalRows) * static_cast<size_t>(kDsaKvbInDim);
    if (static_cast<size_t>(mat.out_dim) * static_cast<size_t>(mat.in_dim) != expected_elems) return -3;
    const size_t in_tok_elems = static_cast<size_t>(kNumHeads) * kMlaKvLoraRank;
    const size_t out_tok_elems = static_cast<size_t>(kNumHeads) * kDsaKvbHeadDim;
    if (in_tok_elems > eng->act_buf_floats) return -3;
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    const int32_t max_t_batch = std::max(1, static_cast<int32_t>(eng->act_buf_floats / in_tok_elems));
    for (int32_t tb = 0; tb < n_tok; tb += max_t_batch) {
        const int32_t cur_t = std::min(max_t_batch, n_tok - tb);
        cudaMemcpy(eng->d_x_buf, wv_host + static_cast<size_t>(tb) * in_tok_elems,
                   static_cast<size_t>(cur_t) * in_tok_elems * sizeof(float),
                   cudaMemcpyHostToDevice);
        for (int32_t t0 = 0; t0 < cur_t; t0 += kLinearTileTokens) {
            if (cur_t - t0 == 1) {
                kimi_dsa_kvb_vout_kernel<1><<<dim3(kDsaKvbVoutGridX, kNumHeads), kLinearThreadsPerCta>>>(
                    eng->d_x_buf, mat.d_w_bf16, eng->d_y_buf, cur_t, t0);
            } else {
                kimi_dsa_kvb_vout_kernel<8><<<dim3(kDsaKvbVoutGridX, kNumHeads), kLinearThreadsPerCta>>>(
                    eng->d_x_buf, mat.d_w_bf16, eng->d_y_buf, cur_t, t0);
            }
        }
        if (cudaGetLastError() != cudaSuccess) return -4;
        cudaMemcpy(out_host + static_cast<size_t>(tb) * out_tok_elems, eng->d_y_buf,
                   static_cast<size_t>(cur_t) * out_tok_elems * sizeof(float),
                   cudaMemcpyDeviceToHost);
    }
    return 0;
}

// 透明な VRAM テレメトリ: 当該 GPU エンジンへ常駐登録済みの MXFP8 / BF16 / INT8 バイト数を返す (既存互換)
int32_t kimi_v7_engine_get_resident_stats(
    void* handle,
    int64_t* out_mxfp8_bytes,
    int64_t* out_bf16_bytes,
    int64_t* out_int8_bytes) {
    if (!handle) return -1;
    const auto* eng = static_cast<const KimiV7FastEngine*>(handle);
    if (out_mxfp8_bytes) *out_mxfp8_bytes = eng->resident_mxfp8_bytes;
    if (out_bf16_bytes)  *out_bf16_bytes  = eng->resident_bf16_bytes;
    if (out_int8_bytes)  *out_int8_bytes  = eng->resident_int8_bytes;
    return 0;
}

// 拡張 VRAM テレメトリ: 既存 3 種に加え FP32 / NVFP4 常駐バイト数も返す
int32_t kimi_v7_engine_get_resident_stats_ex(
    void* handle,
    int64_t* out_mxfp8_bytes,
    int64_t* out_bf16_bytes,
    int64_t* out_int8_bytes,
    int64_t* out_f32_bytes,
    int64_t* out_nvfp4_bytes) {
    if (!handle) return -1;
    const auto* eng = static_cast<const KimiV7FastEngine*>(handle);
    if (out_mxfp8_bytes) *out_mxfp8_bytes = eng->resident_mxfp8_bytes;
    if (out_bf16_bytes)  *out_bf16_bytes  = eng->resident_bf16_bytes;
    if (out_int8_bytes)  *out_int8_bytes  = eng->resident_int8_bytes;
    if (out_f32_bytes)   *out_f32_bytes   = eng->resident_f32_bytes;
    if (out_nvfp4_bytes) *out_nvfp4_bytes = eng->resident_nvfp4_bytes;
    return 0;
}

// GB10 (sm >= 80) オプトイン L2 永続化フック:
//   - `sm >= 80` かつ `persistingL2CacheMaxSize > 0` の場合、`compute_stream` に対し
//     活性バッファ (`d_x_buf`) を最大 `pin_mib` MiB まで L2 優先保持する。
//   - `sm_70` や非対応／失敗時は副作用ゼロの安全 no-op (`0`) を返す。
int32_t kimi_v7_engine_enable_gb10_l2_pin(void* handle, int32_t pin_mib) {
    if (!handle) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (pin_mib <= 0 || !eng->compute_stream || !eng->d_x_buf) return 0;
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return 0;

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, eng->gpu_idx) != cudaSuccess) return 0;
    if (prop.major < 8 || prop.persistingL2CacheMaxSize <= 0) return 0;

    const size_t act_bytes = eng->act_buf_floats * sizeof(float);
    const size_t req_bytes = static_cast<size_t>(pin_mib) * kBytesPerMib;
    const size_t max_bytes = static_cast<size_t>(prop.persistingL2CacheMaxSize);
    const size_t pin_bytes = std::min(act_bytes, std::min(req_bytes, max_bytes));
    if (pin_bytes == 0u) return 0;

    if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, pin_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr  = eng->d_x_buf;
    attr.accessPolicyWindow.num_bytes = pin_bytes;
    attr.accessPolicyWindow.hitRatio  = 1.0f;
    attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
    if (cudaStreamSetAttribute(eng->compute_stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    eng->gb10_l2_pin_enabled = true;
    return 0;
}

// 診断・A/B 検証用トグル: WMMA モード切替 (0=SIMT, 1=WMMA-v1 TileK64, 2=WMMA-v2 TileK128+SplitK)
int32_t kimi_v7_engine_set_wmma_mode(void* handle, int32_t mode) {
    if (!handle) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (mode <= kWmmaModeSimt) {
        eng->use_wmma = false;
        eng->wmma_mode = kWmmaModeSimt;
    } else if (mode == kWmmaModeV1Tile64) {
        eng->use_wmma = true;
        eng->wmma_mode = kWmmaModeV1Tile64;
    } else {
        eng->use_wmma = true;
        eng->wmma_mode = kWmmaModeV2SplitK;
    }
    return 0;
}

// 既存互換トグル: 0=SIMT, 非0=WMMA-v2 (TileK128+SplitK)
int32_t kimi_v7_engine_set_wmma_enabled(void* handle, int32_t enabled) {
    return kimi_v7_engine_set_wmma_mode(handle, (enabled != 0) ? kWmmaModeV2SplitK : kWmmaModeSimt);
}

// オプトイン A/B 検証用トグル: T=1 高帯域 GEMV (0=既存 SIMT, 非0=SMEM+2行+Split-K 高帯域 GEMV)
int32_t kimi_v7_engine_set_fast_gemv_t1(void* handle, int32_t enabled) {
    if (!handle) return -1;
    static_cast<KimiV7FastEngine*>(handle)->use_fast_gemv_t1 = (enabled != 0);
    return 0;
}

int32_t kimi_v7_engine_get_fast_gemv_t1(const void* handle) {
    if (!handle) return 0;
    return static_cast<const KimiV7FastEngine*>(handle)->use_fast_gemv_t1 ? 1 : 0;
}

// オプトイン: KDA 69 層の `delta_s` (828 MiB) + `conv1d` 状態 (58.2 MiB) + 作業領域 (~1 MiB) = 計 ~887 MiB を
// 主 GPU VRAM へ常駐移行し、毎層 6 MiB の H2D/D2H PCIe 往復・CPU 単スレッド `expf`/`memmove`・ホスト重複 RAM を排除する。
// - 安全空き VRAM 下限 (`eng->min_free_after_alloc_bytes`) を厳守し、空き不足時は `-2` で従来ホスト経路を維持。
// - 既存状態が存在する場合も H2D 移行後にホスト配列を解放するため、任意時点で呼出可能かつ厳密一致。
int32_t kimi_v7_engine_enable_resident_kda_states(void* handle) {
    if (!handle) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (!eng->has_kv_kda_states) return -5;
    if (eng->n_resident_kda_slots == kNumKdaLayers) return 0;
    if (eng->n_resident_kda_slots > 0) return -6;  // 既に局所 KDA プール確保済みのため 69 層重複確保を防止
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    const size_t s_pool_bytes = static_cast<size_t>(kNumKdaLayers) * kKdaStateBytesPerLayer;
    const size_t c_pool_bytes = static_cast<size_t>(kNumKdaLayers) * kKdaConvBytesPerLayer;
    const size_t total_need = (s_pool_bytes * 2ULL) + (c_pool_bytes * 2ULL) +
                              kKdaConvBytesPerLayer + kKdaConvWeightBytesAll;
    size_t vfree = 0, vtot = 0;
    if (query_device_free_bytes_unified_aware(eng->gpu_idx, &vfree, &vtot) != cudaSuccess) return -4;
    if (vfree < total_need + eng->min_free_after_alloc_bytes) {
        return -2;
    }

    float* d_s_pool = nullptr;
    float* d_s_snap = nullptr;
    float* d_c_pool = nullptr;
    float* d_c_snap = nullptr;
    float* d_c_work = nullptr;
    float* d_c_w    = nullptr;
    auto cleanup_alloc = [&]() {
        if (d_s_pool) cudaFree(d_s_pool);
        if (d_s_snap) cudaFree(d_s_snap);
        if (d_c_pool) cudaFree(d_c_pool);
        if (d_c_snap) cudaFree(d_c_snap);
        if (d_c_work) cudaFree(d_c_work);
        if (d_c_w)    cudaFree(d_c_w);
    };
    if (cudaMalloc(&d_s_pool, s_pool_bytes) != cudaSuccess ||
        cudaMalloc(&d_s_snap, s_pool_bytes) != cudaSuccess ||
        cudaMalloc(&d_c_pool, c_pool_bytes) != cudaSuccess ||
        cudaMalloc(&d_c_snap, c_pool_bytes) != cudaSuccess ||
        cudaMalloc(&d_c_work, kKdaConvBytesPerLayer) != cudaSuccess ||
        cudaMalloc(&d_c_w, kKdaConvWeightBytesAll) != cudaSuccess) {
        cleanup_alloc();
        return -3;
    }

    auto copy_or_zero_conv = [](float* dst_layer,
                                const std::vector<float>& cq,
                                const std::vector<float>& ck,
                                const std::vector<float>& cv) -> cudaError_t {
        const size_t one_bytes = kKdaConvElemsPerStream * sizeof(float);
        if (cq.size() == kKdaConvElemsPerStream &&
            ck.size() == kKdaConvElemsPerStream &&
            cv.size() == kKdaConvElemsPerStream) {
            cudaError_t e0 = cudaMemcpy(dst_layer + 0 * kKdaConvElemsPerStream, cq.data(), one_bytes, cudaMemcpyHostToDevice);
            cudaError_t e1 = cudaMemcpy(dst_layer + 1 * kKdaConvElemsPerStream, ck.data(), one_bytes, cudaMemcpyHostToDevice);
            cudaError_t e2 = cudaMemcpy(dst_layer + 2 * kKdaConvElemsPerStream, cv.data(), one_bytes, cudaMemcpyHostToDevice);
            if (e0 != cudaSuccess) return e0;
            if (e1 != cudaSuccess) return e1;
            return e2;
        }
        return cudaMemset(dst_layer, 0, kKdaConvBytesPerLayer);
    };

    for (int s = 0; s < kNumKdaLayers; ++s) {
        float* dst_s = d_s_pool + static_cast<size_t>(s) * kKdaStateElemsPerLayer;
        float* dst_snap = d_s_snap + static_cast<size_t>(s) * kKdaStateElemsPerLayer;
        float* dst_c = d_c_pool + static_cast<size_t>(s) * kKdaConvElemsPerLayer;
        float* dst_c_snap = d_c_snap + static_cast<size_t>(s) * kKdaConvElemsPerLayer;
        const KdaLayerState& st = eng->kda_states[s];
        cudaError_t err1 = (st.delta_s.size() == kKdaStateElemsPerLayer)
            ? cudaMemcpy(dst_s, st.delta_s.data(), kKdaStateBytesPerLayer, cudaMemcpyHostToDevice)
            : cudaMemset(dst_s, 0, kKdaStateBytesPerLayer);
        cudaError_t err2 = (st.has_snapshot && st.snap_delta_s.size() == kKdaStateElemsPerLayer)
            ? cudaMemcpy(dst_snap, st.snap_delta_s.data(), kKdaStateBytesPerLayer, cudaMemcpyHostToDevice)
            : cudaMemset(dst_snap, 0, kKdaStateBytesPerLayer);
        cudaError_t err3 = copy_or_zero_conv(dst_c, st.conv_q, st.conv_k, st.conv_v);
        cudaError_t err4 = st.has_snapshot
            ? copy_or_zero_conv(dst_c_snap, st.snap_conv_q, st.snap_conv_k, st.snap_conv_v)
            : cudaMemset(dst_c_snap, 0, kKdaConvBytesPerLayer);
        if (err1 != cudaSuccess || err2 != cudaSuccess || err3 != cudaSuccess || err4 != cudaSuccess) {
            cleanup_alloc();
            return -4;
        }
    }

    eng->d_kda_delta_s_pool = d_s_pool;
    eng->d_kda_delta_s_snap_pool = d_s_snap;
    eng->d_kda_conv_pool = d_c_pool;
    eng->d_kda_conv_snap_pool = d_c_snap;
    eng->d_kda_conv_work = d_c_work;
    eng->d_kda_conv_w = d_c_w;
    eng->resident_kda_states = true;
    eng->n_resident_kda_slots = kNumKdaLayers;
    for (int s = 0; s < kNumKdaLayers; ++s) eng->kda_pool_slot[s] = s;
    // ホスト側の重複 delta_s / conv 配列 (~470-940 MiB) を即座に解放
    for (int s = 0; s < kNumKdaLayers; ++s) {
        std::vector<float>().swap(eng->kda_states[s].delta_s);
        std::vector<float>().swap(eng->kda_states[s].snap_delta_s);
        std::vector<float>().swap(eng->kda_states[s].conv_q);
        std::vector<float>().swap(eng->kda_states[s].conv_k);
        std::vector<float>().swap(eng->kda_states[s].conv_v);
        std::vector<float>().swap(eng->kda_states[s].snap_conv_q);
        std::vector<float>().swap(eng->kda_states[s].snap_conv_k);
        std::vector<float>().swap(eng->kda_states[s].snap_conv_v);
    }
    return 0;
}

// Fused Resident MXFP8 Shared-Expert SiTU-GLU MLP:
//   `y = down(situ_glu(gate(x), up(x)))` を 1 H2D + 0 中間 PCIe 往復 + 1 D2H で完結させる。
//   全 3 本の線形に WMMA-v2 (`TileK=128` + Deterministic Split-K) を自動適用する。
//   `*_kind` により MXFP8 / BF16 / F32 / NVFP4 / INT8 の任意組み合わせに対応する。
int32_t kimi_v7_engine_resident_situ_mlp_ex(
    void* handle,
    int32_t gate_kind,
    int32_t gate_wid,
    int32_t up_kind,
    int32_t up_wid,
    int32_t down_kind,
    int32_t down_wid,
    const float* x_host,   // [n_tok, in_dim]
    float* y_host,         // [n_tok, out_dim]
    int32_t n_tok) {
    if (!handle || !x_host || !y_host || n_tok <= 0) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    int32_t inter_dim = 0, in_dim = 0;
    int32_t up_out = 0, up_in = 0;
    int32_t out_dim = 0, down_in = 0;
    if (!get_resident_weight_dims(eng, gate_kind, gate_wid, &inter_dim, &in_dim) ||
        !get_resident_weight_dims(eng, up_kind, up_wid, &up_out, &up_in) ||
        !get_resident_weight_dims(eng, down_kind, down_wid, &out_dim, &down_in)) {
        return -2;
    }
    if (up_in != in_dim || up_out != inter_dim || down_in != inter_dim) {
        return -3;
    }
    const size_t max_io_dim = static_cast<size_t>(std::max(in_dim, out_dim));
    const size_t two_inter = static_cast<size_t>(inter_dim) * 2ULL;
    const size_t max_tok_floats = std::max(max_io_dim, two_inter);
    if (max_tok_floats > eng->act_buf_floats) return -3;
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    const int32_t max_t_batch = std::max(1, static_cast<int32_t>(eng->act_buf_floats / max_tok_floats));

    for (int32_t tb = 0; tb < n_tok; tb += max_t_batch) {
        const int32_t cur_t = std::min(max_t_batch, n_tok - tb);
        const size_t inter_elems = static_cast<size_t>(cur_t) * static_cast<size_t>(inter_dim);
        float* d_mlp_gate = eng->d_y_buf;
        float* d_mlp_up   = eng->d_y_buf + inter_elems;

        h2d_floats_async(eng, eng->d_x_buf,
                         x_host + static_cast<size_t>(tb) * static_cast<size_t>(in_dim),
                         static_cast<size_t>(cur_t) * static_cast<size_t>(in_dim));

        // 1) gate_proj & up_proj (d_x_buf -> d_mlp_gate / d_mlp_up)
        if (dispatch_resident_linear_dev(eng, gate_kind, gate_wid, eng->d_x_buf, d_mlp_gate, cur_t, eng->compute_stream) != 0 ||
            dispatch_resident_linear_dev(eng, up_kind, up_wid, eng->d_x_buf, d_mlp_up, cur_t, eng->compute_stream) != 0) {
            return -4;
        }

        // 2) In-place SiTU-GLU on GPU: d_mlp_gate = situ_glu(d_mlp_gate, d_mlp_up)
        const unsigned int situ_blocks = static_cast<unsigned int>(
            (inter_elems + static_cast<size_t>(kElementwiseBlockThreads) - 1ULL) /
            static_cast<size_t>(kElementwiseBlockThreads));
        kimi_situ_glu_inplace_kernel<<<situ_blocks, kElementwiseBlockThreads, 0, eng->compute_stream>>>(
            d_mlp_gate, d_mlp_up, inter_elems);

        // 3) down_proj (d_mlp_gate -> d_x_buf; d_x_buf は step 1 終了済みのため競合なし)
        if (dispatch_resident_linear_dev(eng, down_kind, down_wid, d_mlp_gate, eng->d_x_buf, cur_t, eng->compute_stream) != 0) {
            return -4;
        }

        if (cudaGetLastError() != cudaSuccess) return -4;
        if (d2h_floats_sync(eng, y_host + static_cast<size_t>(tb) * static_cast<size_t>(out_dim),
                            eng->d_x_buf, static_cast<size_t>(cur_t) * static_cast<size_t>(out_dim)) != cudaSuccess) {
            return -4;
        }
    }
    return 0;
}

int32_t kimi_v7_engine_mxfp8_resident_situ_mlp(
    void* handle,
    int32_t gate_wid,
    int32_t up_wid,
    int32_t down_wid,
    const float* x_host,   // [n_tok, in_dim]
    float* y_host,         // [n_tok, out_dim]
    int32_t n_tok) {
    return kimi_v7_engine_resident_situ_mlp_ex(
        handle, kWeightKindMxfp8, gate_wid, kWeightKindMxfp8, up_wid, kWeightKindMxfp8, down_wid,
        x_host, y_host, n_tok);
}

// ============================================================================
// オプトイン 局所 GPU 所有 KDA 常駐 + 1-Call 完全融合 KDA ブロック API
//   - 各 Spine GPU が自身の担当 KDA 層 (~7 層 = ~136 MiB/GPU) だけローカル VRAM 常駐所有し、
//     GPU 0 への 69 層集中 (887 MiB) と毎層 24 回の同期 PCIe 往復を完全撤廃する。
//   - すべての KDA 射影・ゲート算出・Conv1d+SiLU+L2・Delta 再帰・o_proj・ロールバック履歴を
//     1 本の `compute_stream` 内で完結させ、ホスト往復を `x` 1 H2D + `attn_out` 1 D2H へ最小化。
// ============================================================================

int32_t kimi_v7_engine_enable_kda_resident_layers(
    void* handle,
    const int32_t* layer_ids,
    int32_t n_layers) {
    if (!handle || n_layers < 0 || (n_layers > 0 && !layer_ids)) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (n_layers == 0) return 0;
    if (eng->n_resident_kda_slots > 0) return -6;  // 既に初期化済み (二重確保防止)
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    std::vector<int32_t> kslots;
    kslots.reserve(static_cast<size_t>(n_layers));
    bool seen[kNumKdaLayers] = {false};
    for (int32_t i = 0; i < n_layers; ++i) {
        const int32_t ks = layer_to_kda_slot(layer_ids[i]);
        if (ks < 0 || seen[ks]) return -1;
        seen[ks] = true;
        kslots.push_back(ks);
    }

    const size_t n_u = static_cast<size_t>(n_layers);
    const size_t s_pool_bytes = n_u * kKdaStateBytesPerLayer;
    const size_t c_pool_bytes = n_u * kKdaConvBytesPerLayer;
    const size_t h_pool_bytes = n_u * kKdaHistBytesPerLayer;
    const size_t scratch_bytes = compute_missing_kda_scratch_bytes(eng);
    const size_t branch_bytes = static_cast<size_t>(kKdaTreeDefaultBranchDepth) *
                                (kKdaStateBytesPerLayer + kKdaConvBytesPerLayer);
    const size_t total_need = (s_pool_bytes * 2ULL) + (c_pool_bytes * 2ULL) +
                              h_pool_bytes + scratch_bytes + branch_bytes;

    size_t vfree = 0, vtot = 0;
    if (query_device_free_bytes_unified_aware(eng->gpu_idx, &vfree, &vtot) != cudaSuccess) return -4;
    if (vfree < total_need + eng->min_free_after_alloc_bytes) {
        return -2;
    }

    float* d_s_pool = nullptr;
    float* d_s_snap = nullptr;
    float* d_c_pool = nullptr;
    float* d_c_snap = nullptr;
    float* d_h_pool = nullptr;
    auto cleanup = [&]() {
        if (d_s_pool) cudaFree(d_s_pool);
        if (d_s_snap) cudaFree(d_s_snap);
        if (d_c_pool) cudaFree(d_c_pool);
        if (d_c_snap) cudaFree(d_c_snap);
        if (d_h_pool) cudaFree(d_h_pool);
    };
    if (cudaMalloc(&d_s_pool, s_pool_bytes) != cudaSuccess ||
        cudaMalloc(&d_s_snap, s_pool_bytes) != cudaSuccess ||
        cudaMalloc(&d_c_pool, c_pool_bytes) != cudaSuccess ||
        cudaMalloc(&d_c_snap, c_pool_bytes) != cudaSuccess ||
        cudaMalloc(&d_h_pool, h_pool_bytes) != cudaSuccess ||
        !ensure_kda_scratch_buffers_gpu(eng)) {
        cleanup();
        return -3;
    }

    if (cudaMemset(d_s_pool, 0, s_pool_bytes) != cudaSuccess ||
        cudaMemset(d_s_snap, 0, s_pool_bytes) != cudaSuccess ||
        cudaMemset(d_c_pool, 0, c_pool_bytes) != cudaSuccess ||
        cudaMemset(d_c_snap, 0, c_pool_bytes) != cudaSuccess) {
        cleanup();
        return -4;
    }

    // ツリー分岐用既定スタック (2 段 = 12.8 MiB) を事前確保し推論ホットパス上の cudaMalloc をゼロ化
    while (static_cast<int32_t>(eng->d_kda_tree_branch_s.size()) < kKdaTreeDefaultBranchDepth) {
        float* tmp_s = nullptr;
        if (cudaMalloc(&tmp_s, kKdaStateBytesPerLayer) != cudaSuccess) break;
        eng->d_kda_tree_branch_s.push_back(tmp_s);
    }
    while (static_cast<int32_t>(eng->d_kda_tree_branch_conv.size()) < kKdaTreeDefaultBranchDepth) {
        float* tmp_c = nullptr;
        if (cudaMalloc(&tmp_c, kKdaConvBytesPerLayer) != cudaSuccess) break;
        eng->d_kda_tree_branch_conv.push_back(tmp_c);
    }

    eng->d_kda_delta_s_pool = d_s_pool;
    eng->d_kda_delta_s_snap_pool = d_s_snap;
    eng->d_kda_conv_pool = d_c_pool;
    eng->d_kda_conv_snap_pool = d_c_snap;
    eng->d_kda_hist_pool = d_h_pool;
    eng->resident_kda_states = true;
    eng->n_resident_kda_slots = n_layers;
    for (int32_t pslot = 0; pslot < n_layers; ++pslot) {
        const int32_t ks = kslots[static_cast<size_t>(pslot)];
        eng->kda_pool_slot[ks] = pslot;
        eng->kda_states[ks].init(false);  // 該当層のホスト重複配列を解放
    }
    return 0;
}

int32_t kimi_v7_engine_register_kda_layer_params(
    void* handle,
    int32_t layer_idx,
    int32_t q_kind,  int32_t q_wid,
    int32_t k_kind,  int32_t k_wid,
    int32_t v_kind,  int32_t v_wid,
    int32_t fa_kind, int32_t fa_wid,
    int32_t fb_kind, int32_t fb_wid,
    int32_t b_kind,  int32_t b_wid,
    int32_t g_kind,  int32_t g_wid,
    int32_t o_kind,  int32_t o_wid,
    const float* q_conv_w,
    const float* k_conv_w,
    const float* v_conv_w,
    const float* o_norm_w,
    const float* dt_bias,
    const float* a_log_96,
    float gate_lower_bound) {
    if (!handle || !q_conv_w || !k_conv_w || !v_conv_w || !o_norm_w || !dt_bias || !a_log_96) return -1;
    const int32_t kslot = layer_to_kda_slot(layer_idx);
    if (kslot < 0) return -2;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (eng->kda_pool_slot[kslot] < 0 || !eng->d_kda_hist_pool || !eng->d_kda_fa_buf) return -6;
    if (!validate_resident_weight_dims(eng, q_kind,  q_wid,  kKdaInnerDim, kHiddenDim) ||
        !validate_resident_weight_dims(eng, k_kind,  k_wid,  kKdaInnerDim, kHiddenDim) ||
        !validate_resident_weight_dims(eng, v_kind,  v_wid,  kKdaInnerDim, kHiddenDim) ||
        !validate_resident_weight_dims(eng, fa_kind, fa_wid, kKdaFaDim,    kHiddenDim) ||
        !validate_resident_weight_dims(eng, fb_kind, fb_wid, kKdaInnerDim, kKdaFaDim)  ||
        !validate_resident_weight_dims(eng, b_kind,  b_wid,  kNumHeads,    kHiddenDim) ||
        !validate_resident_weight_dims(eng, g_kind,  g_wid,  kKdaInnerDim, kHiddenDim) ||
        !validate_resident_weight_dims(eng, o_kind,  o_wid,  kHiddenDim,   kKdaInnerDim)) {
        return -3;
    }
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    const size_t need_bytes = kKdaConvWeightBytesAll +
                              static_cast<size_t>(kKdaHeadDim + kKdaInnerDim + kNumHeads) * sizeof(float);
    size_t vfree = 0, vtot = 0;
    if (query_device_free_bytes_unified_aware(eng->gpu_idx, &vfree, &vtot) != cudaSuccess) return -4;
    if (vfree < need_bytes + eng->min_free_after_alloc_bytes) return -5;

    KdaFusedLayerParams& fp = eng->kda_fused_params[kslot];
    if (fp.d_conv_w) { cudaFree(fp.d_conv_w); fp.d_conv_w = nullptr; }
    if (fp.d_o_norm_w) { cudaFree(fp.d_o_norm_w); fp.d_o_norm_w = nullptr; }
    if (fp.d_dt_bias) { cudaFree(fp.d_dt_bias); fp.d_dt_bias = nullptr; }
    if (fp.d_exp_a_log) { cudaFree(fp.d_exp_a_log); fp.d_exp_a_log = nullptr; }
    fp.registered = false;

    float h_exp_a_log[kNumHeads];
    for (int32_t h = 0; h < kNumHeads; ++h) h_exp_a_log[h] = std::exp(a_log_96[h]);

    if (cudaMalloc(&fp.d_conv_w, kKdaConvWeightBytesAll) != cudaSuccess ||
        cudaMalloc(&fp.d_o_norm_w, static_cast<size_t>(kKdaHeadDim) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&fp.d_dt_bias, static_cast<size_t>(kKdaInnerDim) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&fp.d_exp_a_log, static_cast<size_t>(kNumHeads) * sizeof(float)) != cudaSuccess) {
        if (fp.d_conv_w) { cudaFree(fp.d_conv_w); fp.d_conv_w = nullptr; }
        if (fp.d_o_norm_w) { cudaFree(fp.d_o_norm_w); fp.d_o_norm_w = nullptr; }
        if (fp.d_dt_bias) { cudaFree(fp.d_dt_bias); fp.d_dt_bias = nullptr; }
        if (fp.d_exp_a_log) { cudaFree(fp.d_exp_a_log); fp.d_exp_a_log = nullptr; }
        return -3;
    }

    const size_t one_cw_bytes = kKdaConvWeightElemsOne * sizeof(float);
    if (cudaMemcpy(fp.d_conv_w + 0 * kKdaConvWeightElemsOne, q_conv_w, one_cw_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(fp.d_conv_w + 1 * kKdaConvWeightElemsOne, k_conv_w, one_cw_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(fp.d_conv_w + 2 * kKdaConvWeightElemsOne, v_conv_w, one_cw_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(fp.d_o_norm_w, o_norm_w, static_cast<size_t>(kKdaHeadDim) * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(fp.d_dt_bias, dt_bias, static_cast<size_t>(kKdaInnerDim) * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(fp.d_exp_a_log, h_exp_a_log, static_cast<size_t>(kNumHeads) * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(fp.d_conv_w); fp.d_conv_w = nullptr;
        cudaFree(fp.d_o_norm_w); fp.d_o_norm_w = nullptr;
        cudaFree(fp.d_dt_bias); fp.d_dt_bias = nullptr;
        cudaFree(fp.d_exp_a_log); fp.d_exp_a_log = nullptr;
        return -4;
    }

    fp.layer_idx = layer_idx;
    fp.q_kind = q_kind;   fp.q_wid = q_wid;
    fp.k_kind = k_kind;   fp.k_wid = k_wid;
    fp.v_kind = v_kind;   fp.v_wid = v_wid;
    fp.fa_kind = fa_kind; fp.fa_wid = fa_wid;
    fp.fb_kind = fb_kind; fp.fb_wid = fb_wid;
    fp.b_kind = b_kind;   fp.b_wid = b_wid;
    fp.g_kind = g_kind;   fp.g_wid = g_wid;
    fp.o_kind = o_kind;   fp.o_wid = o_wid;
    fp.gate_lower_bound = gate_lower_bound;
    fp.registered = true;
    return 0;
}

int32_t kimi_v7_engine_kda_layer_fused_step(
    void* handle,
    int32_t layer_idx,
    const float* x_host,
    float* out_host,
    int32_t n_tok,
    int32_t save_snapshot) {
    if (!handle || !x_host || !out_host || n_tok <= 0) return -1;
    if (save_snapshot && n_tok > kMaxVerifySnapshotTok) return -3;
    const int32_t kslot = layer_to_kda_slot(layer_idx);
    if (kslot < 0) return -2;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    const int32_t pslot = eng->kda_pool_slot[kslot];
    const KdaFusedLayerParams& fp = eng->kda_fused_params[kslot];
    if (pslot < 0 || !fp.registered || !eng->d_kda_hist_pool) return -6;
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    KdaLayerState& st = eng->kda_states[kslot];
    if (save_snapshot) {
        st.has_snapshot = true;
        st.hist_on_device = true;
        st.tree_active = false;
        st.snap_ctx_len = st.cur_ctx_len;
        st.snap_n_tok = n_tok;
        cudaMemcpyAsync(kda_resident_snap_ptr(eng, pslot), kda_resident_state_ptr(eng, pslot),
                        kKdaStateBytesPerLayer, cudaMemcpyDeviceToDevice, eng->compute_stream);
        cudaMemcpyAsync(kda_resident_conv_snap_ptr(eng, pslot), kda_resident_conv_ptr(eng, pslot),
                        kKdaConvBytesPerLayer, cudaMemcpyDeviceToDevice, eng->compute_stream);
    }

    for (int32_t t0 = 0; t0 < n_tok; t0 += kMaxStepTokens) {
        const int32_t cur_t = std::min(kMaxStepTokens, n_tok - t0);
        const size_t io_elems = static_cast<size_t>(cur_t) * kHiddenDim;
        h2d_floats_async(eng, eng->d_x_buf, x_host + static_cast<size_t>(t0) * kHiddenDim, io_elems);

        // save_snapshot 時: 生射影を直接 d_hist_* へ出力し、d_kda_* へ 1 カーネル複製 (ロールバック用 raw 保存)
        float* p_q    = save_snapshot ? kda_hist_q_ptr(eng, pslot)    : eng->d_kda_q;
        float* p_k    = save_snapshot ? kda_hist_k_ptr(eng, pslot)    : eng->d_kda_k;
        float* p_v    = save_snapshot ? kda_hist_v_ptr(eng, pslot)    : eng->d_kda_v;
        float* p_g1   = save_snapshot ? kda_hist_g1_ptr(eng, pslot)   : eng->d_kda_g1;
        float* p_g2   = save_snapshot ? kda_hist_g2_ptr(eng, pslot)   : eng->d_kda_g2;
        float* p_beta = save_snapshot ? kda_hist_beta_ptr(eng, pslot) : eng->d_kda_beta;

        if (dispatch_resident_linear_dev(eng, fp.q_kind,  fp.q_wid,  eng->d_x_buf, p_q,             cur_t, eng->compute_stream) != 0 ||
            dispatch_resident_linear_dev(eng, fp.k_kind,  fp.k_wid,  eng->d_x_buf, p_k,             cur_t, eng->compute_stream) != 0 ||
            dispatch_resident_linear_dev(eng, fp.v_kind,  fp.v_wid,  eng->d_x_buf, p_v,             cur_t, eng->compute_stream) != 0 ||
            dispatch_resident_linear_dev(eng, fp.fa_kind, fp.fa_wid, eng->d_x_buf, eng->d_kda_fa_buf, cur_t, eng->compute_stream) != 0 ||
            dispatch_resident_linear_dev(eng, fp.fb_kind, fp.fb_wid, eng->d_kda_fa_buf, p_g1,       cur_t, eng->compute_stream) != 0 ||
            dispatch_resident_linear_dev(eng, fp.b_kind,  fp.b_wid,  eng->d_x_buf, p_beta,          cur_t, eng->compute_stream) != 0 ||
            dispatch_resident_linear_dev(eng, fp.g_kind,  fp.g_wid,  eng->d_x_buf, p_g2,            cur_t, eng->compute_stream) != 0) {
            return -4;
        }

        const size_t inner_elems = static_cast<size_t>(cur_t) * kKdaInnerDim;
        const unsigned int elem_blocks = static_cast<unsigned int>(
            (inner_elems + kElementwiseBlockThreads - 1ULL) / kElementwiseBlockThreads);
        kimi_kda_prep_gates_kernel<<<elem_blocks, kElementwiseBlockThreads, 0, eng->compute_stream>>>(
            p_g1, p_beta, fp.d_dt_bias, fp.d_exp_a_log, fp.gate_lower_bound, cur_t);

        if (save_snapshot) {
            KdaNodeIdList seq_ids{};
            for (int32_t i = 0; i < cur_t; ++i) seq_ids.ids[i] = i;
            kimi_kda_gather_nodes_kernel<<<elem_blocks, kElementwiseBlockThreads, 0, eng->compute_stream>>>(
                p_q, p_k, p_v, p_g1, p_g2, p_beta,
                eng->d_kda_q, eng->d_kda_k, eng->d_kda_v, eng->d_kda_g1, eng->d_kda_g2, eng->d_kda_beta,
                seq_ids, cur_t);
        }

        kimi_kda_conv1d_silu_l2_kernel<<<dim3(kNumHeads, kKdaConvNumStreams), kKdaHeadDim, 0, eng->compute_stream>>>(
            eng->d_kda_q, eng->d_kda_k, eng->d_kda_v, fp.d_conv_w, kda_resident_conv_ptr(eng, pslot), cur_t);
        kimi_kda_delta_recurrence_kernel<<<kNumHeads, kKdaDeltaBlockThreads, 0, eng->compute_stream>>>(
            eng->d_kda_q, eng->d_kda_k, eng->d_kda_v, eng->d_kda_g1, eng->d_kda_beta,
            fp.d_o_norm_w, eng->d_kda_g2, kda_resident_state_ptr(eng, pslot), eng->d_kda_out, cur_t);

        if (dispatch_resident_linear_dev(eng, fp.o_kind, fp.o_wid, eng->d_kda_out, eng->d_y_buf, cur_t, eng->compute_stream) != 0) {
            return -4;
        }
        if (cudaGetLastError() != cudaSuccess) return -4;
        if (d2h_floats_sync(eng, out_host + static_cast<size_t>(t0) * kHiddenDim, eng->d_y_buf, io_elems) != cudaSuccess) {
            return -4;
        }
        st.cur_ctx_len += cur_t;
    }

    if (st.cur_ctx_len > eng->cur_ctx_len) eng->cur_ctx_len = st.cur_ctx_len;
    eng->last_step_tokens = std::min(n_tok, kMaxStepTokens);
    eng->kv_generation_id += 1;
    return 0;
}

int32_t kimi_v7_engine_kda_layer_fused_tree_step(
    void* handle,
    int32_t layer_idx,
    const KisnTreeVerifyPlan* plan,
    const float* x_host,
    float* out_host) {
    uint16_t valid_masks[kKimiTreeMaxNodes];
    if (!handle || !x_host || !out_host || !validate_tree_verify_plan(plan, valid_masks)) return -1;
    const int32_t kslot = layer_to_kda_slot(layer_idx);
    if (kslot < 0) return -2;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    const int32_t pslot = eng->kda_pool_slot[kslot];
    const KdaFusedLayerParams& fp = eng->kda_fused_params[kslot];
    if (pslot < 0 || !fp.registered || !eng->d_kda_hist_pool) return -6;
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    const int32_t n_nodes = plan->n_nodes;
    const size_t io_elems = static_cast<size_t>(n_nodes) * kHiddenDim;
    KdaLayerState& st = eng->kda_states[kslot];
    const int32_t base_ctx = st.tree_active ? st.snap_ctx_len : st.cur_ctx_len;
    st.has_snapshot = true;
    st.hist_on_device = true;
    st.tree_active = true;
    st.tree_n_nodes = n_nodes;
    st.snap_ctx_len = base_ctx;
    st.snap_n_tok = n_nodes;

    // 1) 1 回だけ H2D -> 7 本の射影を直接 d_hist_* へ格納 (commit_tree_path 用の生履歴を 0 追加コピーで確保!)
    h2d_floats_async(eng, eng->d_x_buf, x_host, io_elems);
    float* h_q    = kda_hist_q_ptr(eng, pslot);
    float* h_k    = kda_hist_k_ptr(eng, pslot);
    float* h_v    = kda_hist_v_ptr(eng, pslot);
    float* h_g1   = kda_hist_g1_ptr(eng, pslot);
    float* h_g2   = kda_hist_g2_ptr(eng, pslot);
    float* h_beta = kda_hist_beta_ptr(eng, pslot);

    if (dispatch_resident_linear_dev(eng, fp.q_kind,  fp.q_wid,  eng->d_x_buf, h_q,              n_nodes, eng->compute_stream) != 0 ||
        dispatch_resident_linear_dev(eng, fp.k_kind,  fp.k_wid,  eng->d_x_buf, h_k,              n_nodes, eng->compute_stream) != 0 ||
        dispatch_resident_linear_dev(eng, fp.v_kind,  fp.v_wid,  eng->d_x_buf, h_v,              n_nodes, eng->compute_stream) != 0 ||
        dispatch_resident_linear_dev(eng, fp.fa_kind, fp.fa_wid, eng->d_x_buf, eng->d_kda_fa_buf, n_nodes, eng->compute_stream) != 0 ||
        dispatch_resident_linear_dev(eng, fp.fb_kind, fp.fb_wid, eng->d_kda_fa_buf, h_g1,        n_nodes, eng->compute_stream) != 0 ||
        dispatch_resident_linear_dev(eng, fp.b_kind,  fp.b_wid,  eng->d_x_buf, h_beta,           n_nodes, eng->compute_stream) != 0 ||
        dispatch_resident_linear_dev(eng, fp.g_kind,  fp.g_wid,  eng->d_x_buf, h_g2,             n_nodes, eng->compute_stream) != 0) {
        return -4;
    }

    const size_t inner_all = static_cast<size_t>(n_nodes) * kKdaInnerDim;
    const unsigned int prep_blocks = static_cast<unsigned int>(
        (inner_all + kElementwiseBlockThreads - 1ULL) / kElementwiseBlockThreads);
    kimi_kda_prep_gates_kernel<<<prep_blocks, kElementwiseBlockThreads, 0, eng->compute_stream>>>(
        h_g1, h_beta, fp.d_dt_bias, fp.d_exp_a_log, fp.gate_lower_bound, n_nodes);

    // 2-3) スナップショット退避 + 1 起動融合 Tree Conv1d & Tree Gated Delta Recurrence (-> d_y_buf)
    const int32_t tree_rc = run_kda_fused_tree_conv_and_delta(eng, kslot, pslot, plan, eng->compute_stream);
    if (tree_rc != 0) return tree_rc;

    // 4) o_proj (eng->d_y_buf [n_nodes, 12288] -> eng->d_x_buf [n_nodes, 7168]) -> 1 D2H
    if (dispatch_resident_linear_dev(eng, fp.o_kind, fp.o_wid, eng->d_y_buf, eng->d_x_buf, n_nodes, eng->compute_stream) != 0) {
        return -4;
    }
    if (cudaGetLastError() != cudaSuccess) return -4;
    if (d2h_floats_sync(eng, out_host, eng->d_x_buf, io_elems) != cudaSuccess) {
        return -4;
    }

    st.cur_ctx_len = st.snap_ctx_len + n_nodes;
    eng->tree_step_pending = true;
    eng->tree_pending_n_nodes = n_nodes;
    eng->tree_pending_base_ctx = st.snap_ctx_len;
    eng->cur_ctx_len = st.cur_ctx_len;
    eng->last_step_tokens = n_nodes;
    eng->kv_generation_id += 1;
    return 0;
}

// ============================================================================
// オプトイン DSA 共有入力融合射影 API (`pre_attn_fused` + `post_attn_fused`)
//   - 24 層の DSA について、12 回の Python->C++ 同期往復と中間 `[T, 12288]` / `[T, 18432]` /
//     `[T, 49152]` ホスト往復を撤廃し、`g_sig = sigmoid(g_proj(x))` も VRAM に直接保持する。
// ============================================================================

int32_t kimi_v7_engine_register_dsa_layer_params(
    void* handle,
    int32_t layer_idx,
    int32_t qa_kind,  int32_t qa_wid,
    int32_t qb_kind,  int32_t qb_wid,
    int32_t kva_kind, int32_t kva_wid,
    int32_t kvb_bf16_wid,
    int32_t wqb_kind, int32_t wqb_wid,
    int32_t wk_kind,  int32_t wk_wid,
    int32_t wp_kind,  int32_t wp_wid,
    int32_t g_kind,   int32_t g_wid,
    int32_t o_kind,   int32_t o_wid,
    const float* qa_norm_w,
    const float* kva_norm_w,
    const float* ik_norm_w,
    const float* ik_norm_b) {
    if (!handle || !qa_norm_w || !kva_norm_w || !ik_norm_w || !ik_norm_b) return -1;
    const int32_t dslot = layer_to_dsa_slot(layer_idx);
    if (dslot < 0) return -2;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (!validate_resident_weight_dims(eng, qa_kind,  qa_wid,  kMlaQLoraRank,   kHiddenDim)   ||
        !validate_resident_weight_dims(eng, qb_kind,  qb_wid,  kMlaQFullDim,    kMlaQLoraRank)||
        !validate_resident_weight_dims(eng, kva_kind, kva_wid, kMlaKvADim,      kHiddenDim)   ||
        !validate_resident_weight_dims(eng, kWeightKindBf16, kvb_bf16_wid, kDsaKvbTotalRows, kDsaKvbInDim) ||
        !validate_resident_weight_dims(eng, wqb_kind, wqb_wid, kIdxQDim,        kMlaQLoraRank)||
        !validate_resident_weight_dims(eng, wk_kind,  wk_wid,  kIdxHeadDim,     kHiddenDim)   ||
        !validate_resident_weight_dims(eng, g_kind,   g_wid,   kKdaInnerDim,    kHiddenDim)   ||
        !validate_resident_weight_dims(eng, o_kind,   o_wid,   kHiddenDim,      kKdaInnerDim)) {
        return -3;
    }
    if (wp_kind != kWeightKindNone &&
        !validate_resident_weight_dims(eng, wp_kind, wp_wid, kIdxNumHeads, kHiddenDim)) {
        return -3;
    }
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    const size_t g_sig_bytes = eng->d_dsa_g_sig ? 0ULL : (static_cast<size_t>(kMaxStepTokens) * kKdaInnerDim * sizeof(float));
    const size_t norm_bytes = static_cast<size_t>(kMlaQLoraRank + kMlaKvLoraRank + kIdxHeadDim * 2) * sizeof(float);
    size_t vfree = 0, vtot = 0;
    if (query_device_free_bytes_unified_aware(eng->gpu_idx, &vfree, &vtot) != cudaSuccess) return -4;
    if (vfree < g_sig_bytes + norm_bytes + eng->min_free_after_alloc_bytes) return -5;

    if (!eng->d_dsa_g_sig) {
        if (cudaMalloc(&eng->d_dsa_g_sig, static_cast<size_t>(kMaxStepTokens) * kKdaInnerDim * sizeof(float)) != cudaSuccess) {
            return -3;
        }
    }

    DsaFusedLayerParams& dp = eng->dsa_fused_params[dslot];
    if (dp.d_qa_norm_w)  { cudaFree(dp.d_qa_norm_w);  dp.d_qa_norm_w = nullptr; }
    if (dp.d_kva_norm_w) { cudaFree(dp.d_kva_norm_w); dp.d_kva_norm_w = nullptr; }
    if (dp.d_ik_norm_w)  { cudaFree(dp.d_ik_norm_w);  dp.d_ik_norm_w = nullptr; }
    if (dp.d_ik_norm_b)  { cudaFree(dp.d_ik_norm_b);  dp.d_ik_norm_b = nullptr; }
    dp.registered = false;

    if (cudaMalloc(&dp.d_qa_norm_w,  static_cast<size_t>(kMlaQLoraRank)  * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&dp.d_kva_norm_w, static_cast<size_t>(kMlaKvLoraRank) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&dp.d_ik_norm_w,  static_cast<size_t>(kIdxHeadDim)    * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&dp.d_ik_norm_b,  static_cast<size_t>(kIdxHeadDim)    * sizeof(float)) != cudaSuccess) {
        if (dp.d_qa_norm_w)  { cudaFree(dp.d_qa_norm_w);  dp.d_qa_norm_w = nullptr; }
        if (dp.d_kva_norm_w) { cudaFree(dp.d_kva_norm_w); dp.d_kva_norm_w = nullptr; }
        if (dp.d_ik_norm_w)  { cudaFree(dp.d_ik_norm_w);  dp.d_ik_norm_w = nullptr; }
        if (dp.d_ik_norm_b)  { cudaFree(dp.d_ik_norm_b);  dp.d_ik_norm_b = nullptr; }
        return -3;
    }
    if (cudaMemcpy(dp.d_qa_norm_w,  qa_norm_w,  static_cast<size_t>(kMlaQLoraRank)  * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(dp.d_kva_norm_w, kva_norm_w, static_cast<size_t>(kMlaKvLoraRank) * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(dp.d_ik_norm_w,  ik_norm_w,  static_cast<size_t>(kIdxHeadDim)    * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(dp.d_ik_norm_b,  ik_norm_b,  static_cast<size_t>(kIdxHeadDim)    * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(dp.d_qa_norm_w);  dp.d_qa_norm_w = nullptr;
        cudaFree(dp.d_kva_norm_w); dp.d_kva_norm_w = nullptr;
        cudaFree(dp.d_ik_norm_w);  dp.d_ik_norm_w = nullptr;
        cudaFree(dp.d_ik_norm_b);  dp.d_ik_norm_b = nullptr;
        return -4;
    }

    dp.layer_idx = layer_idx;
    dp.qa_kind = qa_kind;   dp.qa_wid = qa_wid;
    dp.qb_kind = qb_kind;   dp.qb_wid = qb_wid;
    dp.kva_kind = kva_kind; dp.kva_wid = kva_wid;
    dp.kvb_bf16_wid = kvb_bf16_wid;
    dp.wqb_kind = wqb_kind; dp.wqb_wid = wqb_wid;
    dp.wk_kind = wk_kind;   dp.wk_wid = wk_wid;
    dp.wp_kind = wp_kind;   dp.wp_wid = wp_wid;
    dp.g_kind = g_kind;     dp.g_wid = g_wid;
    dp.o_kind = o_kind;     dp.o_wid = o_wid;
    dp.registered = true;
    return 0;
}

int32_t kimi_v7_engine_dsa_pre_attn_fused(
    void* handle,
    int32_t layer_idx,
    const float* x_host,
    float* q_cat_host,
    float* kv_cmpr_host,
    float* k_pe_host,
    float* iq_host,
    float* ik_host,
    float* iw_host,
    int32_t n_tok) {
    if (!handle || !x_host || !q_cat_host || !kv_cmpr_host || !k_pe_host || !iq_host || !ik_host ||
        n_tok <= 0 || n_tok > kMaxStepTokens) {
        return -1;
    }
    const int32_t dslot = layer_to_dsa_slot(layer_idx);
    if (dslot < 0) return -2;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    const DsaFusedLayerParams& dp = eng->dsa_fused_params[dslot];
    if (!dp.registered || !eng->d_dsa_g_sig) return -6;
    if (dp.wp_kind != kWeightKindNone && !iw_host) return -1;
    if (eng->act_buf_floats < kGpuActBufSlimFloats) return -3;
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    const size_t t_u = static_cast<size_t>(n_tok);
    // d_x_buf (16+ MiB) 内の非重複固定オフセット (すべて 256 KiB 整列, T<=32 で合計 3.67M < 4.19M floats)
    float* d_x      = eng->d_x_buf + 0ULL;
    float* d_qr     = eng->d_x_buf + 262144ULL;
    float* d_q_full = eng->d_x_buf + 524288ULL;
    float* d_q_nope = eng->d_x_buf + 1572864ULL;
    float* d_q_abs  = eng->d_x_buf + 2097152ULL;

    // d_y_buf (16+ MiB) 内のパック出力領域 ([q_cat | kv_cmpr | k_pe | iq | ik | iw]) + 後方一時領域
    const size_t n_q_cat   = t_u * kNumHeads * kMlaQCatDim;
    const size_t n_kv_cmpr = t_u * kMlaKvLoraRank;
    const size_t n_k_pe    = t_u * kMlaKPeDim;
    const size_t n_iq      = t_u * kIdxQDim;
    const size_t n_ik      = t_u * kIdxHeadDim;
    const size_t n_iw      = t_u * kIdxNumHeads;
    const size_t total_packed = t_u * kDsaPrePackedElemsPerTok;

    float* d_q_cat   = eng->d_y_buf;
    float* d_kv_cmpr = d_q_cat + n_q_cat;
    float* d_k_pe    = d_kv_cmpr + n_kv_cmpr;
    float* d_iq      = d_k_pe + n_k_pe;
    float* d_ik      = d_iq + n_iq;
    float* d_iw      = d_ik + n_ik;
    float* d_kv_a    = eng->d_y_buf + 2097152ULL;
    float* d_ik_raw  = eng->d_y_buf + 2162688ULL;

    // 1) 1 回だけ H2D(x)
    h2d_floats_async(eng, d_x, x_host, t_u * kHiddenDim);

    // 2) q_a -> RMSNorm -> qr -> q_b -> q_nope -> kvb_qabs -> q_cat & indexer.wq_b(qr) -> iq
    if (dispatch_resident_linear_dev(eng, dp.qa_kind, dp.qa_wid, d_x, d_qr, n_tok, eng->compute_stream) != 0) return -4;
    kimi_rms_norm_rows_strided_kernel<<<static_cast<unsigned int>(n_tok), 256, 0, eng->compute_stream>>>(
        d_qr, dp.d_qa_norm_w, d_qr, kMlaQLoraRank, kMlaQLoraRank, kMlaQLoraRank, kRmsNormEps);
    if (dispatch_resident_linear_dev(eng, dp.qb_kind, dp.qb_wid, d_qr, d_q_full, n_tok, eng->compute_stream) != 0 ||
        dispatch_resident_linear_dev(eng, dp.wqb_kind, dp.wqb_wid, d_qr, d_iq, n_tok, eng->compute_stream) != 0) {
        return -4;
    }

    const size_t n_q_nope = t_u * kNumHeads * kMlaQkNopeDim;
    kimi_dsa_extract_q_nope_kernel<<<static_cast<unsigned int>((n_q_nope + 255ULL) / 256ULL), 256, 0, eng->compute_stream>>>(
        d_q_full, d_q_nope, n_tok);
    const auto& kvb_mat = eng->resident_bf16[static_cast<size_t>(dp.kvb_bf16_wid)];
    for (int32_t t0 = 0; t0 < n_tok; t0 += kLinearTileTokens) {
        if (n_tok - t0 == 1) {
            kimi_dsa_kvb_qabs_kernel<1><<<dim3(kDsaKvbQabsGridX, kNumHeads), kDsaKvbHeadDim, 0, eng->compute_stream>>>(
                d_q_nope, kvb_mat.d_w_bf16, d_q_abs, n_tok, t0);
        } else {
            kimi_dsa_kvb_qabs_kernel<8><<<dim3(kDsaKvbQabsGridX, kNumHeads), kDsaKvbHeadDim, 0, eng->compute_stream>>>(
                d_q_nope, kvb_mat.d_w_bf16, d_q_abs, n_tok, t0);
        }
    }
    kimi_dsa_concat_qcat_kernel<<<static_cast<unsigned int>((n_q_cat + 255ULL) / 256ULL), 256, 0, eng->compute_stream>>>(
        d_q_abs, d_q_full, d_q_cat, n_tok);

    // 3) kv_a -> kv_cmpr (RMSNorm) + k_pe / indexer.wk -> LayerNorm(eps=1e-6) -> ik
    if (dispatch_resident_linear_dev(eng, dp.kva_kind, dp.kva_wid, d_x, d_kv_a, n_tok, eng->compute_stream) != 0 ||
        dispatch_resident_linear_dev(eng, dp.wk_kind, dp.wk_wid, d_x, d_ik_raw, n_tok, eng->compute_stream) != 0) {
        return -4;
    }
    kimi_rms_norm_rows_strided_kernel<<<static_cast<unsigned int>(n_tok), 256, 0, eng->compute_stream>>>(
        d_kv_a, dp.d_kva_norm_w, d_kv_cmpr, kMlaKvLoraRank, kMlaKvADim, kMlaKvLoraRank, kRmsNormEps);
    kimi_copy_kpe_from_kva_kernel<<<static_cast<unsigned int>((n_k_pe + 255ULL) / 256ULL), 256, 0, eng->compute_stream>>>(
        d_kv_a, d_k_pe, n_tok);
    kimi_layer_norm_rows_kernel<<<static_cast<unsigned int>(n_tok), 128, 0, eng->compute_stream>>>(
        d_ik_raw, dp.d_ik_norm_w, dp.d_ik_norm_b, d_ik, kIdxHeadDim, kLayerNormEps);

    // 4) indexer.weights_proj (GPU 登録時のみ) & g_proj -> sigmoid -> VRAM 保持 (`d_dsa_g_sig`, D2H 不要!)
    if (dp.wp_kind != kWeightKindNone) {
        if (dispatch_resident_linear_dev(eng, dp.wp_kind, dp.wp_wid, d_x, d_iw, n_tok, eng->compute_stream) != 0) return -4;
        kimi_scale_inplace_kernel<<<static_cast<unsigned int>((n_iw + 255ULL) / 256ULL), 256, 0, eng->compute_stream>>>(
            d_iw, kIdxWeightsInvSqrtDim, n_iw);
    }
    if (dispatch_resident_linear_dev(eng, dp.g_kind, dp.g_wid, d_x, eng->d_dsa_g_sig, n_tok, eng->compute_stream) != 0) {
        return -4;
    }
    const size_t n_g = t_u * kKdaInnerDim;
    kimi_sigmoid_inplace_kernel<<<static_cast<unsigned int>((n_g + 255ULL) / 256ULL), 256, 0, eng->compute_stream>>>(
        eng->d_dsa_g_sig, n_g);
    eng->dsa_cached_g_layer = layer_idx;
    eng->dsa_cached_g_ntok = n_tok;

    if (cudaGetLastError() != cudaSuccess) return -4;

    // 5) 1 パック D2H (`T<=16` では単一ピン留め DMA + 1 同期!)
    if (eng->h_pin_act_out && total_packed <= kPinActStagingFloats) {
        cudaMemcpyAsync(eng->h_pin_act_out, eng->d_y_buf, total_packed * sizeof(float),
                        cudaMemcpyDeviceToHost, eng->compute_stream);
        if (cudaStreamSynchronize(eng->compute_stream) != cudaSuccess) return -4;
        const float* p = eng->h_pin_act_out;
        std::memcpy(q_cat_host,   p, n_q_cat * sizeof(float));   p += n_q_cat;
        std::memcpy(kv_cmpr_host, p, n_kv_cmpr * sizeof(float)); p += n_kv_cmpr;
        std::memcpy(k_pe_host,    p, n_k_pe * sizeof(float));    p += n_k_pe;
        std::memcpy(iq_host,      p, n_iq * sizeof(float));      p += n_iq;
        std::memcpy(ik_host,      p, n_ik * sizeof(float));      p += n_ik;
        if (dp.wp_kind != kWeightKindNone && iw_host) {
            std::memcpy(iw_host, p, n_iw * sizeof(float));
        }
    } else {
        cudaMemcpyAsync(q_cat_host,   d_q_cat,   n_q_cat * sizeof(float),   cudaMemcpyDeviceToHost, eng->compute_stream);
        cudaMemcpyAsync(kv_cmpr_host, d_kv_cmpr, n_kv_cmpr * sizeof(float), cudaMemcpyDeviceToHost, eng->compute_stream);
        cudaMemcpyAsync(k_pe_host,    d_k_pe,    n_k_pe * sizeof(float),    cudaMemcpyDeviceToHost, eng->compute_stream);
        cudaMemcpyAsync(iq_host,      d_iq,      n_iq * sizeof(float),      cudaMemcpyDeviceToHost, eng->compute_stream);
        cudaMemcpyAsync(ik_host,      d_ik,      n_ik * sizeof(float),      cudaMemcpyDeviceToHost, eng->compute_stream);
        if (dp.wp_kind != kWeightKindNone && iw_host) {
            cudaMemcpyAsync(iw_host, d_iw, n_iw * sizeof(float), cudaMemcpyDeviceToHost, eng->compute_stream);
        }
        if (cudaStreamSynchronize(eng->compute_stream) != cudaSuccess) return -4;
    }
    return 0;
}

int32_t kimi_v7_engine_dsa_post_attn_fused(
    void* handle,
    int32_t layer_idx,
    const float* ctx_lat_host,
    float* attn_out_host,
    int32_t n_tok) {
    if (!handle || !ctx_lat_host || !attn_out_host || n_tok <= 0 || n_tok > kMaxStepTokens) return -1;
    const int32_t dslot = layer_to_dsa_slot(layer_idx);
    if (dslot < 0) return -2;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    const DsaFusedLayerParams& dp = eng->dsa_fused_params[dslot];
    if (!dp.registered || !eng->d_dsa_g_sig) return -6;
    if (eng->dsa_cached_g_layer != layer_idx || eng->dsa_cached_g_ntok != n_tok) return -7;
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    const size_t t_u = static_cast<size_t>(n_tok);
    const size_t in_elems = t_u * kNumHeads * kMlaKvLoraRank;
    const size_t mid_elems = t_u * kKdaInnerDim;
    const size_t out_elems = t_u * kHiddenDim;

    // 1) H2D(ctx_lat) -> kvb_vout -> * cached d_dsa_g_sig -> o_proj -> D2H(attn_out)
    h2d_floats_async(eng, eng->d_x_buf, ctx_lat_host, in_elems);
    const auto& kvb_mat = eng->resident_bf16[static_cast<size_t>(dp.kvb_bf16_wid)];
    for (int32_t t0 = 0; t0 < n_tok; t0 += kLinearTileTokens) {
        if (n_tok - t0 == 1) {
            kimi_dsa_kvb_vout_kernel<1><<<dim3(kDsaKvbVoutGridX, kNumHeads), kLinearThreadsPerCta, 0, eng->compute_stream>>>(
                eng->d_x_buf, kvb_mat.d_w_bf16, eng->d_y_buf, n_tok, t0);
        } else {
            kimi_dsa_kvb_vout_kernel<8><<<dim3(kDsaKvbVoutGridX, kNumHeads), kLinearThreadsPerCta, 0, eng->compute_stream>>>(
                eng->d_x_buf, kvb_mat.d_w_bf16, eng->d_y_buf, n_tok, t0);
        }
    }
    kimi_mul_inplace_kernel<<<static_cast<unsigned int>((mid_elems + 255ULL) / 256ULL), 256, 0, eng->compute_stream>>>(
        eng->d_y_buf, eng->d_dsa_g_sig, mid_elems);
    if (dispatch_resident_linear_dev(eng, dp.o_kind, dp.o_wid, eng->d_y_buf, eng->d_x_buf, n_tok, eng->compute_stream) != 0) {
        return -4;
    }
    if (cudaGetLastError() != cudaSuccess) return -4;
    if (d2h_floats_sync(eng, attn_out_host, eng->d_x_buf, out_elems) != cudaSuccess) return -4;
    return 0;
}

// ============================================================================
// Wave V3: GPU 常駐 FP32 線形 (ルータ `gate` / `weights_proj` 向け) +
//          1-Call 融合 Pre-MoE / Cached-Cur Zero-PCIe Shared MLP / Post-MoE
// ============================================================================

int32_t kimi_v7_engine_register_f32(
    void* handle,
    const float* w_f32_host,  // [out_dim, in_dim]
    int32_t out_dim,
    int32_t in_dim) {
    if (!handle || !w_f32_host || out_dim <= 0 || in_dim <= 0) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -1;

    const size_t w_bytes = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim) * sizeof(float);
    size_t vfree = 0, vtot = 0;
    if (query_device_free_bytes_unified_aware(eng->gpu_idx, &vfree, &vtot) != cudaSuccess) return -1;
    if (vfree < w_bytes + eng->min_free_after_alloc_bytes) return -1;

    KimiV7FastEngine::ResidentF32Matrix mat{};
    mat.out_dim = out_dim;
    mat.in_dim = in_dim;
    if (cudaMalloc(&mat.d_w_f32, w_bytes) != cudaSuccess) return -1;
    if (cudaMemcpy(mat.d_w_f32, w_f32_host, w_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(mat.d_w_f32);
        return -1;
    }
    const int32_t wid = static_cast<int32_t>(eng->resident_f32.size());
    eng->resident_f32.push_back(mat);
    eng->resident_f32_bytes += static_cast<int64_t>(w_bytes);
    return wid;
}

int32_t kimi_v7_engine_f32_resident_linear(
    void* handle,
    int32_t wid,
    const float* x_host,
    float* y_host,
    int32_t n_tok) {
    if (!handle || !x_host || !y_host || n_tok <= 0) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (wid < 0 || wid >= static_cast<int32_t>(eng->resident_f32.size())) return -2;
    const auto& mat = eng->resident_f32[static_cast<size_t>(wid)];
    const int32_t in_dim = mat.in_dim;
    const int32_t out_dim = mat.out_dim;
    if (static_cast<size_t>(std::max(in_dim, out_dim)) > eng->act_buf_floats) return -3;
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    const int32_t max_t_batch = std::max(
        1, static_cast<int32_t>(eng->act_buf_floats / static_cast<size_t>(std::max(in_dim, out_dim))));
    for (int32_t tb = 0; tb < n_tok; tb += max_t_batch) {
        const int32_t cur_t = std::min(max_t_batch, n_tok - tb);
        h2d_floats_async(eng, eng->d_x_buf,
                         x_host + static_cast<size_t>(tb) * static_cast<size_t>(in_dim),
                         static_cast<size_t>(cur_t) * static_cast<size_t>(in_dim));
        const int32_t rc = dispatch_resident_linear_dev(
            eng, kWeightKindF32, wid, eng->d_x_buf, eng->d_y_buf, cur_t, eng->compute_stream);
        if (rc != 0) return rc;
        if (cudaGetLastError() != cudaSuccess) return -4;
        if (d2h_floats_sync(eng, y_host + static_cast<size_t>(tb) * static_cast<size_t>(out_dim),
                            eng->d_y_buf, static_cast<size_t>(cur_t) * static_cast<size_t>(out_dim)) != cudaSuccess) {
            return -4;
        }
    }
    return 0;
}

int32_t kimi_v7_engine_register_moe_routed_norm(
    void* handle,
    int32_t layer_idx,
    const float* norm_w_host,
    int32_t dim) {
    if (!handle || !norm_w_host || layer_idx < 0 || layer_idx >= kNumLayersTotal || dim <= 0) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    const size_t bytes = static_cast<size_t>(dim) * sizeof(float);
    size_t vfree = 0, vtot = 0;
    if (query_device_free_bytes_unified_aware(eng->gpu_idx, &vfree, &vtot) != cudaSuccess) return -4;
    if (vfree < bytes + eng->min_free_after_alloc_bytes) return -5;

    if (eng->d_moe_routed_norm_w[layer_idx]) {
        cudaFree(eng->d_moe_routed_norm_w[layer_idx]);
        eng->d_moe_routed_norm_w[layer_idx] = nullptr;
        eng->moe_routed_norm_dim[layer_idx] = 0;
    }
    float* d_ptr = nullptr;
    if (cudaMalloc(&d_ptr, bytes) != cudaSuccess) return -3;
    if (cudaMemcpy(d_ptr, norm_w_host, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d_ptr);
        return -4;
    }
    eng->d_moe_routed_norm_w[layer_idx] = d_ptr;
    eng->moe_routed_norm_dim[layer_idx] = dim;
    return 0;
}

// 1-Call 融合 Pre-MoE: 1 回だけ `cur_host` を `d_moe_cur_buf` へ H2D 保持し、
//   `gate(cur)` (任意: `gate_kind != 0`) と `routed_expert_down_proj(cur)` を VRAM 連続実行 -> 1 パック D2H。
int32_t kimi_v7_engine_moe_pre_proj_fused(
    void* handle,
    int32_t gate_kind,
    int32_t gate_wid,
    int32_t down_kind,
    int32_t down_wid,
    const float* cur_host,       // [n_tok, in_dim] (実モデル: [T, 7168])
    float* out_r_logits_host,    // [n_tok, gate_out] (gate_kind==0 時は nullptr 可)
    float* out_x_lat_host,       // [n_tok, down_out] (実モデル: [T, 3584])
    int32_t n_tok) {
    if (!handle || !cur_host || !out_x_lat_host || n_tok <= 0 || n_tok > kMaxStepTokens) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    int32_t down_out = 0, down_in = 0;
    if (!get_resident_weight_dims(eng, down_kind, down_wid, &down_out, &down_in)) return -2;
    if (down_in > kHiddenDim) return -3;
    int32_t gate_out = 0, gate_in = 0;
    const bool run_gate = (gate_kind != kWeightKindNone);
    if (run_gate) {
        if (!out_r_logits_host) return -1;
        if (!get_resident_weight_dims(eng, gate_kind, gate_wid, &gate_out, &gate_in) || gate_in != down_in) return -2;
    }
    const size_t t_u = static_cast<size_t>(n_tok);
    const size_t n_gate = run_gate ? (t_u * static_cast<size_t>(gate_out)) : 0ULL;
    const size_t n_lat  = t_u * static_cast<size_t>(down_out);
    const size_t total_out = n_gate + n_lat;
    if (total_out > eng->act_buf_floats) return -3;
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    // `d_moe_cur_buf` / `d_moe_shared_buf` (計 1.75 MiB) を初回のみ安全確保
    if (!eng->d_moe_cur_buf || !eng->d_moe_shared_buf) {
        const size_t buf_bytes = static_cast<size_t>(kMaxStepTokens) * kHiddenDim * sizeof(float);
        size_t vfree = 0, vtot = 0;
        if (query_device_free_bytes_unified_aware(eng->gpu_idx, &vfree, &vtot) != cudaSuccess) return -4;
        if (vfree < buf_bytes * 2ULL + eng->min_free_after_alloc_bytes) return -5;
        if (!eng->d_moe_cur_buf && cudaMalloc(&eng->d_moe_cur_buf, buf_bytes) != cudaSuccess) return -3;
        if (!eng->d_moe_shared_buf && cudaMalloc(&eng->d_moe_shared_buf, buf_bytes) != cudaSuccess) return -3;
    }

    // 1) `cur_host` を 1 回だけ H2D して `d_moe_cur_buf` へ保持 (後続 shared_experts が H2D ゼロで直読!)
    h2d_floats_async(eng, eng->d_moe_cur_buf, cur_host, t_u * static_cast<size_t>(down_in));
    eng->moe_cached_cur_ntok = n_tok;
    eng->moe_cached_shared_ntok = 0;

    // 2) `gate` および `routed_expert_down_proj` を同一ストリーム上で連続実行 (パック配置)
    float* d_r_logits = eng->d_y_buf;
    float* d_x_lat    = eng->d_y_buf + n_gate;
    if (run_gate) {
        if (dispatch_resident_linear_dev(eng, gate_kind, gate_wid, eng->d_moe_cur_buf, d_r_logits, n_tok, eng->compute_stream) != 0) {
            return -4;
        }
    }
    if (dispatch_resident_linear_dev(eng, down_kind, down_wid, eng->d_moe_cur_buf, d_x_lat, n_tok, eng->compute_stream) != 0) {
        return -4;
    }
    if (cudaGetLastError() != cudaSuccess) return -4;

    // 3) 1 回のパック D2H + 1 回のストリーム同期
    if (eng->h_pin_act_out && total_out <= kPinActStagingFloats) {
        cudaMemcpyAsync(eng->h_pin_act_out, eng->d_y_buf, total_out * sizeof(float),
                        cudaMemcpyDeviceToHost, eng->compute_stream);
        if (cudaStreamSynchronize(eng->compute_stream) != cudaSuccess) return -4;
        if (run_gate) {
            std::memcpy(out_r_logits_host, eng->h_pin_act_out, n_gate * sizeof(float));
        }
        std::memcpy(out_x_lat_host, eng->h_pin_act_out + n_gate, n_lat * sizeof(float));
    } else {
        if (run_gate) {
            cudaMemcpyAsync(out_r_logits_host, d_r_logits, n_gate * sizeof(float),
                            cudaMemcpyDeviceToHost, eng->compute_stream);
        }
        cudaMemcpyAsync(out_x_lat_host, d_x_lat, n_lat * sizeof(float),
                        cudaMemcpyDeviceToHost, eng->compute_stream);
        if (cudaStreamSynchronize(eng->compute_stream) != cudaSuccess) return -4;
    }
    return 0;
}

// 0-PCIe Shared-Expert SiTU-GLU MLP (任意常駐種別 MXFP8 / NVFP4 / INT8 / BF16 / F32 対応):
//   直前 `moe_pre_proj_fused` が VRAM 保持した `d_moe_cur_buf` を H2D ゼロで直接読み、
//   `y_shared` を `d_moe_shared_buf` へ VRAM 保持する (D2H もゼロ!)。
//   `sync_stream == 0` 時は 4 カーネル投入後 ~15 us で即復帰し、Routed MoE と完全非同期重複する。
int32_t kimi_v7_engine_resident_situ_mlp_cached_cur_ex(
    void* handle,
    int32_t gate_kind,
    int32_t gate_wid,
    int32_t up_kind,
    int32_t up_wid,
    int32_t down_kind,
    int32_t down_wid,
    int32_t n_tok,
    int32_t sync_stream) {
    if (!handle || n_tok <= 0 || n_tok > kMaxStepTokens) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (!eng->d_moe_cur_buf || !eng->d_moe_shared_buf || eng->moe_cached_cur_ntok != n_tok) return -6;
    int32_t inter_dim = 0, in_dim = 0;
    int32_t up_out = 0, up_in = 0;
    int32_t out_dim = 0, down_in = 0;
    if (!get_resident_weight_dims(eng, gate_kind, gate_wid, &inter_dim, &in_dim) ||
        !get_resident_weight_dims(eng, up_kind, up_wid, &up_out, &up_in) ||
        !get_resident_weight_dims(eng, down_kind, down_wid, &out_dim, &down_in)) {
        return -2;
    }
    if (up_in != in_dim || up_out != inter_dim || down_in != inter_dim ||
        in_dim > kHiddenDim || out_dim > kHiddenDim) {
        return -3;
    }
    const size_t inter_elems = static_cast<size_t>(n_tok) * static_cast<size_t>(inter_dim);
    if (inter_elems * 2ULL > eng->act_buf_floats) return -3;
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    float* d_mlp_gate = eng->d_y_buf;
    float* d_mlp_up   = eng->d_y_buf + inter_elems;
    if (dispatch_resident_linear_dev(eng, gate_kind, gate_wid, eng->d_moe_cur_buf, d_mlp_gate, n_tok, eng->compute_stream) != 0 ||
        dispatch_resident_linear_dev(eng, up_kind,   up_wid,   eng->d_moe_cur_buf, d_mlp_up,   n_tok, eng->compute_stream) != 0) {
        return -4;
    }
    const unsigned int situ_blocks = static_cast<unsigned int>(
        (inter_elems + static_cast<size_t>(kElementwiseBlockThreads) - 1ULL) /
        static_cast<size_t>(kElementwiseBlockThreads));
    kimi_situ_glu_inplace_kernel<<<situ_blocks, kElementwiseBlockThreads, 0, eng->compute_stream>>>(
        d_mlp_gate, d_mlp_up, inter_elems);
    if (dispatch_resident_linear_dev(eng, down_kind, down_wid, d_mlp_gate, eng->d_moe_shared_buf, n_tok, eng->compute_stream) != 0) {
        return -4;
    }
    if (cudaGetLastError() != cudaSuccess) return -4;
    eng->moe_cached_shared_ntok = n_tok;
    if (sync_stream != 0) {
        if (cudaStreamSynchronize(eng->compute_stream) != cudaSuccess) return -4;
    }
    return 0;
}

int32_t kimi_v7_engine_mxfp8_resident_situ_mlp_cached_cur(
    void* handle,
    int32_t gate_wid,
    int32_t up_wid,
    int32_t down_wid,
    int32_t n_tok,
    int32_t sync_stream) {
    return kimi_v7_engine_resident_situ_mlp_cached_cur_ex(
        handle, kWeightKindMxfp8, gate_wid, kWeightKindMxfp8, up_wid, kWeightKindMxfp8, down_wid,
        n_tok, sync_stream);
}

// 1-Call 融合 Post-MoE: `y_lat` 1 H2D -> GPU `rms_norm` -> `routed_expert_up_proj` WMMA-v2
//   -> `+ d_moe_shared_buf` (VRAM 内加算) -> `ffn_out` 1 D2H。
//   同一 `compute_stream` 順序保証により直前の非同期 `situ_mlp_cached_cur` 完了後に安全加算される。
int32_t kimi_v7_engine_moe_post_proj_fused(
    void* handle,
    int32_t up_kind,
    int32_t up_wid,
    const float* y_lat_host,       // [n_tok, lat_dim]
    const float* routed_norm_w,    // [lat_dim] (norm_layer_idx >= 0 の登録済み時は無視可)
    int32_t norm_layer_idx,        // >=0 -> 事前登録 d_moe_routed_norm_w[layer_idx] を直読 (0 H2D)
    int32_t add_cached_shared,     // 1 -> d_moe_shared_buf を GPU 加算
    float* out_ffn_host,           // [n_tok, out_dim]
    int32_t n_tok) {
    if (!handle || !y_lat_host || !out_ffn_host || n_tok <= 0 || n_tok > kMaxStepTokens) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    int32_t out_dim = 0, lat_dim = 0;
    if (!get_resident_weight_dims(eng, up_kind, up_wid, &out_dim, &lat_dim)) return -2;
    if (add_cached_shared != 0) {
        if (!eng->d_moe_shared_buf || eng->moe_cached_shared_ntok != n_tok || out_dim > kHiddenDim) return -6;
    }
    const size_t t_u = static_cast<size_t>(n_tok);
    const size_t in_elems  = t_u * static_cast<size_t>(lat_dim);
    const size_t out_elems = t_u * static_cast<size_t>(out_dim);
    if (std::max(in_elems, out_elems) > eng->act_buf_floats) return -3;
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    const float* d_norm_w = nullptr;
    if (norm_layer_idx >= 0 && norm_layer_idx < kNumLayersTotal &&
        eng->d_moe_routed_norm_w[norm_layer_idx] != nullptr &&
        eng->moe_routed_norm_dim[norm_layer_idx] == lat_dim) {
        d_norm_w = eng->d_moe_routed_norm_w[norm_layer_idx];
    } else {
        if (!routed_norm_w) return -1;
        if (eng->moe_norm_tmp_dim < lat_dim) {
            if (eng->d_moe_norm_tmp) { cudaFree(eng->d_moe_norm_tmp); eng->d_moe_norm_tmp = nullptr; }
            if (cudaMalloc(&eng->d_moe_norm_tmp, static_cast<size_t>(lat_dim) * sizeof(float)) != cudaSuccess) return -3;
            eng->moe_norm_tmp_dim = lat_dim;
        }
        // `h_pin_act_in` とは独立した同期コピーを先行完了させてから y_lat H2D を発行
        if (cudaMemcpy(eng->d_moe_norm_tmp, routed_norm_w, static_cast<size_t>(lat_dim) * sizeof(float),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            return -4;
        }
        d_norm_w = eng->d_moe_norm_tmp;
    }

    h2d_floats_async(eng, eng->d_x_buf, y_lat_host, in_elems);
    kimi_rms_norm_rows_strided_kernel<<<static_cast<unsigned int>(n_tok), 256, 0, eng->compute_stream>>>(
        eng->d_x_buf, d_norm_w, eng->d_x_buf, lat_dim, lat_dim, lat_dim, kRmsNormEps);
    if (dispatch_resident_linear_dev(eng, up_kind, up_wid, eng->d_x_buf, eng->d_y_buf, n_tok, eng->compute_stream) != 0) {
        return -4;
    }
    if (add_cached_shared != 0) {
        const unsigned int add_blocks = static_cast<unsigned int>(
            (out_elems + static_cast<size_t>(kElementwiseBlockThreads) - 1ULL) /
            static_cast<size_t>(kElementwiseBlockThreads));
        kimi_add_inplace_kernel<<<add_blocks, kElementwiseBlockThreads, 0, eng->compute_stream>>>(
            eng->d_y_buf, eng->d_moe_shared_buf, out_elems);
    }
    if (cudaGetLastError() != cudaSuccess) return -4;
    if (d2h_floats_sync(eng, out_ffn_host, eng->d_y_buf, out_elems) != cudaSuccess) return -4;
    return 0;
}

// ============================================================================
// Wave V3: 局所 GPU 所有 DSA 圧縮 KV キャッシュ + 1-Call 完全融合 DSA ブロック
//   - 各 Spine GPU が担当 DSA 層 (2〜3 層 × 4.5 MiB = ~13.5 MiB/GPU) の圧縮 FP16 KV
//     (`kv_cmpr[512]`, `k_pe[64]`) をローカル所有し、`q_cat` (3.54 MB) + `ctx_lat` (3.15 MB)
//     の毎層 PCIe 往復をゼロ化する。
//   - `L92` (エクスポート層) は従来通り主 GPU (`self.fast`) のゼロコピー契約を維持し、
//     直前 3 DSA 層 (`L83/L87/L91`) のみ軽量 `iq/ik/iw` (133 KB) を `dsa_record_indexer_only`
//     へ同期することで 4 層 Multi-DSA Top-8 (98.96% hit) も 100% 厳密維持する。
// ============================================================================

int32_t kimi_v7_engine_enable_dsa_resident_layers(
    void* handle,
    const int32_t* layer_ids,
    int32_t n_layers,
    int32_t max_ctx_len) {
    if (!handle || n_layers < 0 || (n_layers > 0 && !layer_ids)) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (n_layers == 0) return 0;
    const int32_t ctx_cap = std::max(64, max_ctx_len);
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    std::vector<int32_t> to_alloc;
    bool seen[kNumDsaLayers] = {false};
    for (int32_t i = 0; i < n_layers; ++i) {
        const int32_t ds = layer_to_dsa_slot(layer_ids[i]);
        if (ds < 0 || seen[ds]) return -1;
        seen[ds] = true;
        if (eng->d_dsa_kv_cmpr[ds] != nullptr && eng->d_dsa_k_pe[ds] != nullptr) {
            // 主 GPU 等で既に確保済みの場合は既存バッファをゼロ追加消費で再利用
            if (ctx_cap > eng->max_ctx_len && eng->has_kv_kda_states) return -3;
            eng->dsa_owned[ds] = true;
            continue;
        }
        to_alloc.push_back(ds);
    }

    const size_t one_layer_bytes = static_cast<size_t>(ctx_cap) *
                                   static_cast<size_t>(kMlaKvLoraRank + kMlaKPeDim) * sizeof(__half);
    const size_t mask_bytes = eng->d_tree_masks ? 0ULL : (static_cast<size_t>(kKimiTreeMaxNodes) * sizeof(uint16_t));
    const size_t total_need = to_alloc.size() * one_layer_bytes + mask_bytes;
    if (total_need > 0) {
        size_t vfree = 0, vtot = 0;
        if (query_device_free_bytes_unified_aware(eng->gpu_idx, &vfree, &vtot) != cudaSuccess) return -4;
        if (vfree < total_need + eng->min_free_after_alloc_bytes) return -2;
    }

    if (!eng->d_tree_masks) {
        if (cudaMalloc(&eng->d_tree_masks, static_cast<size_t>(kKimiTreeMaxNodes) * sizeof(uint16_t)) != cudaSuccess) {
            return -3;
        }
    }
    std::vector<int32_t> allocated_now;
    for (int32_t ds : to_alloc) {
        if (cudaMalloc(&eng->d_dsa_kv_cmpr[ds], static_cast<size_t>(ctx_cap) * kMlaKvLoraRank * sizeof(__half)) != cudaSuccess ||
            cudaMalloc(&eng->d_dsa_k_pe[ds],    static_cast<size_t>(ctx_cap) * kMlaKPeDim     * sizeof(__half)) != cudaSuccess) {
            if (eng->d_dsa_kv_cmpr[ds]) { cudaFree(eng->d_dsa_kv_cmpr[ds]); eng->d_dsa_kv_cmpr[ds] = nullptr; }
            if (eng->d_dsa_k_pe[ds])    { cudaFree(eng->d_dsa_k_pe[ds]);    eng->d_dsa_k_pe[ds] = nullptr; }
            for (int32_t prev : allocated_now) {
                cudaFree(eng->d_dsa_kv_cmpr[prev]); eng->d_dsa_kv_cmpr[prev] = nullptr;
                cudaFree(eng->d_dsa_k_pe[prev]);    eng->d_dsa_k_pe[prev] = nullptr;
                eng->dsa_owned[prev] = false;
            }
            return -3;
        }
        eng->dsa_owned[ds] = true;
        eng->dsa_layer_ctx[ds] = 0;
        eng->dsa_tree_active[ds] = false;
        allocated_now.push_back(ds);
    }

    int32_t cnt = 0;
    for (int s = 0; s < kNumDsaLayers; ++s) {
        if (eng->dsa_owned[s]) ++cnt;
    }
    eng->n_local_dsa_layers = cnt;
    eng->local_dsa_max_ctx = eng->has_kv_kda_states ? eng->max_ctx_len : ctx_cap;
    return 0;
}

// 1-Call 完全融合 DSA ブロック内部共通コア (`is_tree == false`: 通常増分、`is_tree == true`: Adaptive Tree)
static int32_t run_dsa_layer_fused_core(
    KimiV7FastEngine* eng,
    int32_t layer_idx,
    int32_t dslot,
    const KisnTreeVerifyPlan* plan,
    const DsaTreeMaskList* mask_list,
    const float* x_host,
    float* out_attn_host,
    float* out_iq_host,
    float* out_ik_host,
    float* out_iw_host,
    int32_t n_tok) {
    const DsaFusedLayerParams& dp = eng->dsa_fused_params[dslot];
    if (!dp.registered || !eng->d_dsa_g_sig || !eng->dsa_owned[dslot] ||
        !eng->d_dsa_kv_cmpr[dslot] || !eng->d_dsa_k_pe[dslot]) {
        return -6;
    }
    if (eng->act_buf_floats < kGpuActBufSlimFloats) return -3;
    const int32_t ctx_limit = (eng->local_dsa_max_ctx > 0) ? eng->local_dsa_max_ctx : eng->max_ctx_len;
    if (eng->dsa_layer_ctx[dslot] + n_tok > ctx_limit) return -3;
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    const bool is_tree = (plan != nullptr && mask_list != nullptr);
    const bool want_idx = (out_iq_host != nullptr && out_ik_host != nullptr);
    const auto& kvb_mat = eng->resident_bf16[static_cast<size_t>(dp.kvb_bf16_wid)];

    for (int32_t t0 = 0; t0 < n_tok; t0 += kMaxStepTokens) {
        const int32_t cur_t = std::min(kMaxStepTokens, n_tok - t0);
        const int32_t prev_len = (is_tree && t0 == 0 && eng->dsa_tree_active[dslot])
            ? eng->dsa_tree_prev_len[dslot]
            : eng->dsa_layer_ctx[dslot];
        const size_t t_u = static_cast<size_t>(cur_t);

        // 非重複固定レイアウト (すべて 256 KiB 整列, `T<=32` で `d_x_buf` / `d_y_buf` 16 MiB 以内に完全収容)
        float* d_x        = eng->d_x_buf + 0ULL;
        float* d_qr       = eng->d_x_buf + 262144ULL;
        float* d_q_full   = eng->d_x_buf + 524288ULL;
        float* d_q_nope   = eng->d_x_buf + 1572864ULL;
        float* d_q_abs    = eng->d_x_buf + 2097152ULL;
        float* d_ctx_lat  = eng->d_x_buf + 2097152ULL;  // d_q_abs 消費後に再利用
        float* d_attn_out = eng->d_x_buf + 0ULL;        // Pre-Attn 完了後に再利用

        float* d_q_cat    = eng->d_y_buf + 0ULL;
        float* d_v_out    = eng->d_y_buf + 0ULL;        // MLA 注意完了後に再利用
        float* d_kv_cmpr  = eng->d_y_buf + 1835008ULL;
        float* d_k_pe     = eng->d_y_buf + 1900544ULL;
        float* d_kv_a     = eng->d_y_buf + 1966080ULL;
        float* d_iq       = eng->d_y_buf + 2097152ULL;
        float* d_ik       = d_iq + t_u * kIdxQDim;
        float* d_iw       = d_ik + t_u * kIdxHeadDim;
        float* d_ik_raw   = eng->d_y_buf + 2359296ULL;

        // 1) 1 回だけ H2D(x)
        h2d_floats_async(eng, d_x, x_host + static_cast<size_t>(t0) * kHiddenDim, t_u * kHiddenDim);

        // 2) Pre-Attention (q_a -> rms -> q_b -> kvb_qabs -> q_cat, kv_a -> rms/k_pe, g_proj -> sig)
        if (dispatch_resident_linear_dev(eng, dp.qa_kind, dp.qa_wid, d_x, d_qr, cur_t, eng->compute_stream) != 0) return -4;
        kimi_rms_norm_rows_strided_kernel<<<static_cast<unsigned int>(cur_t), 256, 0, eng->compute_stream>>>(
            d_qr, dp.d_qa_norm_w, d_qr, kMlaQLoraRank, kMlaQLoraRank, kMlaQLoraRank, kRmsNormEps);
        if (dispatch_resident_linear_dev(eng, dp.qb_kind, dp.qb_wid, d_qr, d_q_full, cur_t, eng->compute_stream) != 0 ||
            dispatch_resident_linear_dev(eng, dp.kva_kind, dp.kva_wid, d_x, d_kv_a, cur_t, eng->compute_stream) != 0 ||
            dispatch_resident_linear_dev(eng, dp.g_kind, dp.g_wid, d_x, eng->d_dsa_g_sig, cur_t, eng->compute_stream) != 0) {
            return -4;
        }
        const size_t n_q_nope = t_u * kNumHeads * kMlaQkNopeDim;
        const size_t n_q_cat  = t_u * kNumHeads * kMlaQCatDim;
        const size_t n_k_pe   = t_u * kMlaKPeDim;
        const size_t n_g      = t_u * kKdaInnerDim;
        kimi_dsa_extract_q_nope_kernel<<<static_cast<unsigned int>((n_q_nope + 255ULL) / 256ULL), 256, 0, eng->compute_stream>>>(
            d_q_full, d_q_nope, cur_t);
        for (int32_t tk = 0; tk < cur_t; tk += kLinearTileTokens) {
            if (cur_t - tk == 1) {
                kimi_dsa_kvb_qabs_kernel<1><<<dim3(kDsaKvbQabsGridX, kNumHeads), kDsaKvbHeadDim, 0, eng->compute_stream>>>(
                    d_q_nope, kvb_mat.d_w_bf16, d_q_abs, cur_t, tk);
            } else {
                kimi_dsa_kvb_qabs_kernel<8><<<dim3(kDsaKvbQabsGridX, kNumHeads), kDsaKvbHeadDim, 0, eng->compute_stream>>>(
                    d_q_nope, kvb_mat.d_w_bf16, d_q_abs, cur_t, tk);
            }
        }
        kimi_dsa_concat_qcat_kernel<<<static_cast<unsigned int>((n_q_cat + 255ULL) / 256ULL), 256, 0, eng->compute_stream>>>(
            d_q_abs, d_q_full, d_q_cat, cur_t);
        kimi_rms_norm_rows_strided_kernel<<<static_cast<unsigned int>(cur_t), 256, 0, eng->compute_stream>>>(
            d_kv_a, dp.d_kva_norm_w, d_kv_cmpr, kMlaKvLoraRank, kMlaKvADim, kMlaKvLoraRank, kRmsNormEps);
        kimi_copy_kpe_from_kva_kernel<<<static_cast<unsigned int>((n_k_pe + 255ULL) / 256ULL), 256, 0, eng->compute_stream>>>(
            d_kv_a, d_k_pe, cur_t);
        kimi_sigmoid_inplace_kernel<<<static_cast<unsigned int>((n_g + 255ULL) / 256ULL), 256, 0, eng->compute_stream>>>(
            eng->d_dsa_g_sig, n_g);

        // 任意: 直近 4 層集約 (`L83/L87/L91`) 用にのみ Indexer `iq/ik/iw` を算出 (他 20 層では省略し完全ゼロコスト!)
        if (want_idx) {
            if (dispatch_resident_linear_dev(eng, dp.wqb_kind, dp.wqb_wid, d_qr, d_iq, cur_t, eng->compute_stream) != 0 ||
                dispatch_resident_linear_dev(eng, dp.wk_kind, dp.wk_wid, d_x, d_ik_raw, cur_t, eng->compute_stream) != 0) {
                return -4;
            }
            kimi_layer_norm_rows_kernel<<<static_cast<unsigned int>(cur_t), 128, 0, eng->compute_stream>>>(
                d_ik_raw, dp.d_ik_norm_w, dp.d_ik_norm_b, d_ik, kIdxHeadDim, kLayerNormEps);
            if (dp.wp_kind != kWeightKindNone && out_iw_host != nullptr) {
                const size_t n_iw = t_u * kIdxNumHeads;
                if (dispatch_resident_linear_dev(eng, dp.wp_kind, dp.wp_wid, d_x, d_iw, cur_t, eng->compute_stream) != 0) {
                    return -4;
                }
                kimi_scale_inplace_kernel<<<static_cast<unsigned int>((n_iw + 255ULL) / 256ULL), 256, 0, eng->compute_stream>>>(
                    d_iw, kIdxWeightsInvSqrtDim, n_iw);
            }
        }

        // 3) ローカル GPU 圧縮 FP16 KV 追記 + Absorbed MLA 注意 (VRAM 完結、`q_cat`/`ctx_lat` ホスト転送 0 B!)
        const size_t kc_n = t_u * kMlaKvLoraRank;
        const size_t kp_n = t_u * kMlaKPeDim;
        copy_f32_to_fp16_kernel<<<static_cast<unsigned int>((kc_n + 255ULL) / 256ULL), 256, 0, eng->compute_stream>>>(
            d_kv_cmpr, eng->d_dsa_kv_cmpr[dslot] + static_cast<size_t>(prev_len) * kMlaKvLoraRank, kc_n);
        copy_f32_to_fp16_kernel<<<static_cast<unsigned int>((kp_n + 255ULL) / 256ULL), 256, 0, eng->compute_stream>>>(
            d_k_pe, eng->d_dsa_k_pe[dslot] + static_cast<size_t>(prev_len) * kMlaKPeDim, kp_n);
        if (is_tree) {
            kimi_dsa_mla_tree_attn_val_kernel<<<dim3(kNumHeads, static_cast<unsigned int>(cur_t)), 128, 0, eng->compute_stream>>>(
                d_q_cat, eng->d_dsa_kv_cmpr[dslot], eng->d_dsa_k_pe[dslot],
                *mask_list, d_ctx_lat, prev_len, cur_t);
        } else {
            kimi_dsa_mla_attn_kernel<<<dim3(kNumHeads, static_cast<unsigned int>(cur_t)), 128, 0, eng->compute_stream>>>(
                d_q_cat, eng->d_dsa_kv_cmpr[dslot], eng->d_dsa_k_pe[dslot],
                d_ctx_lat, prev_len, cur_t);
        }

        // 4) Post-Attention (`kvb_vout * d_dsa_g_sig -> o_proj`) -> 1 D2H (`attn_out`)
        for (int32_t tk = 0; tk < cur_t; tk += kLinearTileTokens) {
            if (cur_t - tk == 1) {
                kimi_dsa_kvb_vout_kernel<1><<<dim3(kDsaKvbVoutGridX, kNumHeads), kLinearThreadsPerCta, 0, eng->compute_stream>>>(
                    d_ctx_lat, kvb_mat.d_w_bf16, d_v_out, cur_t, tk);
            } else {
                kimi_dsa_kvb_vout_kernel<8><<<dim3(kDsaKvbVoutGridX, kNumHeads), kLinearThreadsPerCta, 0, eng->compute_stream>>>(
                    d_ctx_lat, kvb_mat.d_w_bf16, d_v_out, cur_t, tk);
            }
        }
        kimi_mul_inplace_kernel<<<static_cast<unsigned int>((n_g + 255ULL) / 256ULL), 256, 0, eng->compute_stream>>>(
            d_v_out, eng->d_dsa_g_sig, n_g);
        if (dispatch_resident_linear_dev(eng, dp.o_kind, dp.o_wid, d_v_out, d_attn_out, cur_t, eng->compute_stream) != 0) {
            return -4;
        }
        if (cudaGetLastError() != cudaSuccess) return -4;

        if (want_idx) {
            cudaMemcpyAsync(out_iq_host + static_cast<size_t>(t0) * kIdxQDim,
                            d_iq, t_u * kIdxQDim * sizeof(float), cudaMemcpyDeviceToHost, eng->compute_stream);
            cudaMemcpyAsync(out_ik_host + static_cast<size_t>(t0) * kIdxHeadDim,
                            d_ik, t_u * kIdxHeadDim * sizeof(float), cudaMemcpyDeviceToHost, eng->compute_stream);
            if (dp.wp_kind != kWeightKindNone && out_iw_host != nullptr) {
                cudaMemcpyAsync(out_iw_host + static_cast<size_t>(t0) * kIdxNumHeads,
                                d_iw, t_u * kIdxNumHeads * sizeof(float), cudaMemcpyDeviceToHost, eng->compute_stream);
            }
        }
        if (d2h_floats_sync(eng, out_attn_host + static_cast<size_t>(t0) * kHiddenDim,
                            d_attn_out, t_u * kHiddenDim) != cudaSuccess) {
            return -4;
        }

        eng->dsa_layer_ctx[dslot] = prev_len + cur_t;
        if (is_tree) {
            eng->dsa_tree_active[dslot] = true;
            eng->dsa_tree_prev_len[dslot] = prev_len;
            eng->dsa_tree_n_nodes[dslot] = cur_t;
            eng->tree_step_pending = true;
            eng->tree_pending_n_nodes = cur_t;
            eng->tree_pending_base_ctx = prev_len;
        }
    }

    if (eng->dsa_layer_ctx[dslot] > eng->cur_ctx_len) eng->cur_ctx_len = eng->dsa_layer_ctx[dslot];
    eng->last_step_tokens = std::min(n_tok, kMaxStepTokens);
    eng->kv_generation_id += 1;
    (void)layer_idx;
    return 0;
}

int32_t kimi_v7_engine_dsa_layer_fused_step(
    void* handle,
    int32_t layer_idx,
    const float* x_host,
    float* out_attn_host,
    float* out_iq_host,
    float* out_ik_host,
    float* out_iw_host,
    int32_t n_tok) {
    if (!handle || !x_host || !out_attn_host || n_tok <= 0) return -1;
    const int32_t dslot = layer_to_dsa_slot(layer_idx);
    if (dslot < 0) return -2;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    return run_dsa_layer_fused_core(eng, layer_idx, dslot, nullptr, nullptr,
                                    x_host, out_attn_host, out_iq_host, out_ik_host, out_iw_host, n_tok);
}

int32_t kimi_v7_engine_dsa_layer_fused_tree_step(
    void* handle,
    int32_t layer_idx,
    const KisnTreeVerifyPlan* plan,
    const float* x_host,
    float* out_attn_host,
    float* out_iq_host,
    float* out_ik_host,
    float* out_iw_host) {
    DsaTreeMaskList mask_list{};
    if (!handle || !x_host || !out_attn_host || !validate_tree_verify_plan(plan, mask_list.masks)) return -1;
    const int32_t dslot = layer_to_dsa_slot(layer_idx);
    if (dslot < 0) return -2;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    return run_dsa_layer_fused_core(eng, layer_idx, dslot, plan, &mask_list,
                                    x_host, out_attn_host, out_iq_host, out_ik_host, out_iw_host, plan->n_nodes);
}

// 直近 4 層 Multi-DSA Top-8 集約用 (L83/L87/L91) の軽量ホストメタデータ記録 (GPU 演算なし、~10 us)
// `advance_ctx == 0` は同一エンジン (`sb == self.fast`) 上で既に `dsa_layer_ctx` が前進済みの場合に使用し二重加算を防ぐ。
int32_t kimi_v7_engine_dsa_record_indexer_only(
    void* handle,
    int32_t layer_idx,
    const float* iq_host,
    const float* ik_host,
    const float* iw_host,
    int32_t n_tok,
    int32_t is_tree_step,
    int32_t advance_ctx) {
    if (!handle || !iq_host || !ik_host || !iw_host || n_tok <= 0) return -1;
    const int32_t dslot = layer_to_dsa_slot(layer_idx);
    if (dslot < 0) return -2;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (!eng->has_kv_kda_states) return -5;
    const bool superseding_tree = (is_tree_step != 0) && eng->dsa_tree_active[dslot];
    const int32_t prev_len = superseding_tree
        ? eng->dsa_tree_prev_len[dslot]
        : (advance_ctx ? eng->dsa_layer_ctx[dslot] : (eng->dsa_layer_ctx[dslot] - n_tok));
    if (prev_len < 0 || prev_len + n_tok > eng->max_ctx_len) return -3;

    const int32_t keep_n = std::min(n_tok, kMaxStepTokens);
    const int32_t keep_start = n_tok - keep_n;
    eng->dsa_snap_prev_len[dslot] = prev_len + keep_start;
    eng->dsa_snap_n_tok[dslot] = keep_n;
    eng->dsa_snap_iq[dslot].assign(
        iq_host + static_cast<size_t>(keep_start) * kIdxNumHeads * kIdxHeadDim,
        iq_host + static_cast<size_t>(n_tok) * kIdxNumHeads * kIdxHeadDim);
    eng->dsa_snap_iw[dslot].assign(
        iw_host + static_cast<size_t>(keep_start) * kIdxNumHeads,
        iw_host + static_cast<size_t>(n_tok) * kIdxNumHeads);
    std::memcpy(eng->h_dsa_ik[dslot].data() + static_cast<size_t>(prev_len) * kIdxHeadDim,
                ik_host, static_cast<size_t>(n_tok) * kIdxHeadDim * sizeof(float));
    if (advance_ctx) {
        eng->dsa_layer_ctx[dslot] = prev_len + n_tok;
    }
    if (is_tree_step != 0) {
        eng->dsa_tree_active[dslot] = true;
        eng->dsa_tree_prev_len[dslot] = prev_len;
        eng->dsa_tree_n_nodes[dslot] = n_tok;
    }
    return 0;
}

// ============================================================================
// Wave V7.3 Track 1: 単一 GPU C++ 93 層シングルループ Spine ABI (`KimiTp8LoopSpineApi` 完全互換)
//   - GB10 (`sm_121a`) 等の単一 GPU 環境で `libkimi_v7_tp8_loop.so` の 93 層 C++ ループへ
//     そのまま接続できる 10 関数 + 登録 API + デバッグ読出 API を提供する。
//   - 隠れ状態 `d_single_h_cur` ([32, 7168]), `d_single_prefix_sum`, `d_single_resi_stack` ([12, 32, 7168])
//     を全 93 層にわたって 100% GPU VRAM 上に常駐保持し、層ごとの CPU `attn_res_mix` / `rms_norm` /
//     残差加算および `h` の Host<->GPU 往復をゼロ化する。
//   - 既存 `kimi_v7_engine_*` API・GB10 NVFP4-b16 / INT8-g128 常駐重み・Unified Memory 空き容量検査と
//     100% 互換であり、未使用時の追加 VRAM 消費は 0 バイト (初回 `kimi_fast_single_begin_step` で遅延確保)。
// ============================================================================

static int32_t ensure_single_loop_buffers(KimiV7FastEngine* eng) {
    if (eng->d_single_h_cur && eng->d_single_prefix_sum && eng->d_single_resi_stack &&
        eng->d_single_tmp_cur && eng->d_single_attn_out && eng->d_single_pre_out &&
        eng->d_moe_cur_buf && eng->d_moe_shared_buf &&
        eng->d_aux_hidden && eng->d_l92_top_page_ids &&
        eng->single_copy_stream && eng->ev_single_pre_done && eng->ev_single_h2d_done) {
        return 0;
    }
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    const size_t act_bytes      = static_cast<size_t>(kMaxStepTokens) * kHiddenDim * sizeof(float);
    const size_t stack_bytes    = static_cast<size_t>(kSingleLoopMaxResiStackSlots) * act_bytes;
    const size_t pre_bytes      = kSingleLoopPreOutFloats * sizeof(float);
    const size_t aux_bytes      = static_cast<size_t>(kMaxStepTokens) * kKimiDsparkAuxLayerCount * kHiddenDim * sizeof(__half);
    const size_t top_page_bytes = static_cast<size_t>(kKimiDsparkMaxSelectedPages) * sizeof(int32_t);

    size_t need_bytes = 0ULL;
    if (!eng->d_single_h_cur)      need_bytes += act_bytes;
    if (!eng->d_single_prefix_sum) need_bytes += act_bytes;
    if (!eng->d_single_resi_stack) need_bytes += stack_bytes;
    if (!eng->d_single_tmp_cur)    need_bytes += act_bytes;
    if (!eng->d_single_attn_out)   need_bytes += act_bytes;
    if (!eng->d_single_pre_out)    need_bytes += pre_bytes;
    if (!eng->d_moe_cur_buf)       need_bytes += act_bytes;
    if (!eng->d_moe_shared_buf)    need_bytes += act_bytes;
    if (!eng->d_aux_hidden)        need_bytes += aux_bytes;
    if (!eng->d_l92_top_page_ids)  need_bytes += top_page_bytes;

    size_t vfree = 0ULL, vtot = 0ULL;
    if (query_device_free_bytes_unified_aware(eng->gpu_idx, &vfree, &vtot) != cudaSuccess) return -4;
    if (vfree < need_bytes + eng->min_free_after_alloc_bytes) return -5;

    auto alloc_dev = [](auto** ptr, size_t bytes) -> bool {
        if (*ptr != nullptr) return true;
        return cudaMalloc(ptr, bytes) == cudaSuccess;
    };
    if (!alloc_dev(&eng->d_single_h_cur, act_bytes) ||
        !alloc_dev(&eng->d_single_prefix_sum, act_bytes) ||
        !alloc_dev(&eng->d_single_resi_stack, stack_bytes) ||
        !alloc_dev(&eng->d_single_tmp_cur, act_bytes) ||
        !alloc_dev(&eng->d_single_attn_out, act_bytes) ||
        !alloc_dev(&eng->d_single_pre_out, pre_bytes) ||
        !alloc_dev(&eng->d_moe_cur_buf, act_bytes) ||
        !alloc_dev(&eng->d_moe_shared_buf, act_bytes) ||
        !alloc_dev(&eng->d_aux_hidden, aux_bytes) ||
        !alloc_dev(&eng->d_l92_top_page_ids, top_page_bytes)) {
        return -3;
    }
    if (!eng->single_copy_stream && cudaStreamCreate(&eng->single_copy_stream) != cudaSuccess) return -3;
    if (!eng->ev_single_pre_done &&
        cudaEventCreateWithFlags(&eng->ev_single_pre_done, cudaEventDisableTiming) != cudaSuccess) {
        return -3;
    }
    if (!eng->ev_single_h2d_done &&
        cudaEventCreateWithFlags(&eng->ev_single_h2d_done, cudaEventDisableTiming) != cudaSuccess) {
        return -3;
    }
    if (!eng->h_pin_single_in) {
        // 全 GPU 共有ピン留め領域 (ベストエフォート確保: 失敗時は同期フォールバック)
        if (cudaHostAlloc(&eng->h_pin_single_in, act_bytes, cudaHostAllocPortable) != cudaSuccess) {
            (void)cudaGetLastError();
            eng->h_pin_single_in = nullptr;
        }
    }
    eng->single_loop_state_bytes += static_cast<int64_t>(need_bytes);
    return 0;
}

// `h_pin_single_in` の前回非同期 H2D 完了を `ev_single_h2d_done` で保証してからコピーする (上書き競合ゼロ)
static int32_t single_h2d_floats_async(
    KimiV7FastEngine* eng,
    float* d_dst,
    const float* h_src,
    size_t n_floats) {
    const size_t bytes = n_floats * sizeof(float);
    const size_t max_pin_floats = static_cast<size_t>(kMaxStepTokens) * kHiddenDim;
    if (eng->h_pin_single_in && n_floats <= max_pin_floats) {
        if (eng->single_h2d_event_armed) {
            if (cudaEventSynchronize(eng->ev_single_h2d_done) != cudaSuccess) return -4;
            eng->single_h2d_event_armed = false;
        }
        std::memcpy(eng->h_pin_single_in, h_src, bytes);
        if (cudaMemcpyAsync(d_dst, eng->h_pin_single_in, bytes, cudaMemcpyHostToDevice, eng->compute_stream) != cudaSuccess ||
            cudaEventRecord(eng->ev_single_h2d_done, eng->compute_stream) != cudaSuccess) {
            return -4;
        }
        eng->single_h2d_event_armed = true;
        return 0;
    }
    if (cudaMemcpyAsync(d_dst, h_src, bytes, cudaMemcpyHostToDevice, eng->compute_stream) != cudaSuccess ||
        cudaStreamSynchronize(eng->compute_stream) != cudaSuccess) {
        return -4;
    }
    return 0;
}

// 共通 Attention 層入口処理:
//   1) 公式 DSpark 5 層 [76, 80, 84, 88, 92] 入口の `d_single_h_cur` を GPU 上で D2D FP16 記録
//   2) `d_single_prefix_sum = d_single_h_cur` 保存
//   3) `kimi_single_attn_res_mix_rms_kernel` (attn_res_mix + input_layernorm) -> `d_single_tmp_cur`
//   4) `layer_idx % 8 == 0` 時に `d_single_prefix_sum` を `d_single_resi_stack` へ退避 (`*out_banked = true`)
static int32_t prepare_single_attention_layer_inputs(
    KimiV7FastEngine* eng,
    int32_t layer_idx,
    bool* out_banked) {
    if (layer_idx < 0 || layer_idx >= kNumLayersTotal) return -1;
    const SingleLoopLayerParams& sl = eng->single_loop_layers[layer_idx];
    if (!sl.norms_registered || !sl.d_norms_slab) return -6;
    const int32_t n_tok = eng->single_step_n_tok;
    if (n_tok <= 0 || n_tok > kMaxStepTokens || !eng->d_single_h_cur) return -1;
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    cudaStream_t st = eng->compute_stream;
    const int32_t aux_slot = single_loop_layer_to_aux_slot(layer_idx);
    if (aux_slot >= 0 && eng->d_aux_hidden != nullptr) {
        const unsigned int tb = static_cast<unsigned int>((kHiddenDim + kElementwiseBlockThreads - 1) / kElementwiseBlockThreads);
        for (int32_t t = 0; t < n_tok; ++t) {
            __half* dst = eng->d_aux_hidden +
                          (static_cast<size_t>(t) * kKimiDsparkAuxLayerCount + static_cast<size_t>(aux_slot)) * kHiddenDim;
            const float* src = eng->d_single_h_cur + static_cast<size_t>(t) * kHiddenDim;
            copy_f32_to_fp16_kernel<<<tb, kElementwiseBlockThreads, 0, st>>>(src, dst, kHiddenDim);
        }
    }

    const size_t h_bytes = static_cast<size_t>(n_tok) * kHiddenDim * sizeof(float);
    if (cudaMemcpyAsync(eng->d_single_prefix_sum, eng->d_single_h_cur, h_bytes, cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return -4;
    }

    const float* d_res_norm_w  = sl.d_norms_slab + 0ULL * kHiddenDim;
    const float* d_res_proj_w  = sl.d_norms_slab + 1ULL * kHiddenDim;
    const float* d_input_norm  = sl.d_norms_slab + 2ULL * kHiddenDim;
    kimi_single_attn_res_mix_rms_kernel<<<static_cast<unsigned int>(n_tok), kSingleLoopResMixThreads, 0, st>>>(
        eng->d_single_prefix_sum, eng->d_single_resi_stack, eng->single_resi_stack_len,
        d_res_norm_w, d_res_proj_w, d_input_norm, eng->d_single_tmp_cur, n_tok);

    const bool banked = ((layer_idx % kAttnResBlockSize) == 0);
    *out_banked = banked;
    if (banked && eng->single_resi_stack_len < kSingleLoopMaxResiStackSlots) {
        const size_t slot_stride = static_cast<size_t>(kMaxStepTokens) * kHiddenDim;
        float* bank_dst = eng->d_single_resi_stack + static_cast<size_t>(eng->single_resi_stack_len) * slot_stride;
        if (cudaMemcpyAsync(bank_dst, eng->d_single_prefix_sum, h_bytes, cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
            return -4;
        }
        eng->single_resi_stack_len += 1;
    }
    return 0;
}

// Attention 出力 (`d_single_attn_out`) を `d_single_prefix_sum` へ反映 (`banked ? attn_out : prefix_sum + attn_out`)
static int32_t finish_single_attention_residual(
    KimiV7FastEngine* eng,
    int32_t n_tok,
    bool banked) {
    cudaStream_t st = eng->compute_stream;
    const size_t h_elems = static_cast<size_t>(n_tok) * kHiddenDim;
    if (banked) {
        if (cudaMemcpyAsync(eng->d_single_prefix_sum, eng->d_single_attn_out,
                            h_elems * sizeof(float), cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
            return -4;
        }
    } else {
        const unsigned int add_blocks = static_cast<unsigned int>(
            (h_elems + static_cast<size_t>(kElementwiseBlockThreads) - 1ULL) /
            static_cast<size_t>(kElementwiseBlockThreads));
        kimi_add_inplace_kernel<<<add_blocks, kElementwiseBlockThreads, 0, st>>>(
            eng->d_single_prefix_sum, eng->d_single_attn_out, h_elems);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

static int32_t run_single_dsa_layer_core(
    KimiV7FastEngine* eng,
    int32_t layer_idx,
    const KisnTreeVerifyPlan* plan,
    int32_t is_export_layer,
    int32_t anchor_token_id) {
    const int32_t dslot = layer_to_dsa_slot(layer_idx);
    if (dslot < 0) return -2;
    const DsaFusedLayerParams& dp = eng->dsa_fused_params[dslot];
    if (!dp.registered || !eng->d_dsa_g_sig || !eng->dsa_owned[dslot] ||
        !eng->d_dsa_kv_cmpr[dslot] || !eng->d_dsa_k_pe[dslot]) {
        return -6;
    }
    if (eng->act_buf_floats < kGpuActBufSlimFloats) return -3;

    DsaTreeMaskList mask_list{};
    const bool is_tree = (plan != nullptr);
    if (is_tree && !validate_tree_verify_plan(plan, mask_list.masks)) return -1;
    const int32_t n_tok = is_tree ? plan->n_nodes : eng->single_step_n_tok;
    if (n_tok <= 0 || n_tok > kMaxStepTokens || eng->single_step_n_tok != n_tok) return -1;

    const bool superseding_tree = is_tree && eng->dsa_tree_active[dslot];
    const int32_t prev_len = superseding_tree ? eng->dsa_tree_prev_len[dslot] : eng->dsa_layer_ctx[dslot];
    const int32_t ctx_limit = (eng->local_dsa_max_ctx > 0) ? eng->local_dsa_max_ctx : eng->max_ctx_len;
    if (prev_len + n_tok > ctx_limit) return -3;

    bool banked = false;
    const int32_t prep_rc = prepare_single_attention_layer_inputs(eng, layer_idx, &banked);
    if (prep_rc != 0) return prep_rc;

    const int32_t idx_mode = eng->single_loop_layers[layer_idx].enable_dsa_indexer;
    const bool auto_idx = (dslot >= kNumDsaLayers - eng->top_page_agg_layers);
    const bool want_idx_req = (is_export_layer != 0) || (idx_mode > 0) || (idx_mode < 0 && auto_idx);
    bool want_idx = (eng->has_kv_kda_states || eng->d_l92_top_page_ids != nullptr) && want_idx_req;
    if (want_idx && (dp.wqb_kind == kWeightKindNone || dp.wk_kind == kWeightKindNone || dp.wp_kind == kWeightKindNone)) {
        if (eng->has_kv_kda_states) return -6;
        want_idx = false;
    }

    const auto& kvb_mat = eng->resident_bf16[static_cast<size_t>(dp.kvb_bf16_wid)];
    const size_t t_u = static_cast<size_t>(n_tok);
    cudaStream_t st = eng->compute_stream;

    // 非重複スクラッチ配置 (入力 `d_single_tmp_cur` と出力 `d_single_attn_out` は完全分離)
    const float* d_x  = eng->d_single_tmp_cur;
    float* d_qr       = eng->d_x_buf + 262144ULL;
    float* d_q_full   = eng->d_x_buf + 524288ULL;
    float* d_q_nope   = eng->d_x_buf + 1572864ULL;
    float* d_q_abs    = eng->d_x_buf + 2097152ULL;
    float* d_ctx_lat  = eng->d_x_buf + 2097152ULL;  // d_q_abs 消費後に再利用

    float* d_q_cat    = eng->d_y_buf + 0ULL;
    float* d_v_out    = eng->d_y_buf + 0ULL;        // MLA 注意完了後に再利用
    float* d_kv_cmpr  = eng->d_y_buf + 1835008ULL;
    float* d_k_pe     = eng->d_y_buf + 1900544ULL;
    float* d_kv_a     = eng->d_y_buf + 1966080ULL;
    float* d_iq       = eng->d_y_buf + 2097152ULL;
    float* d_ik       = d_iq + t_u * kIdxQDim;
    float* d_iw       = d_ik + t_u * kIdxHeadDim;
    float* d_ik_raw   = eng->d_y_buf + 2359296ULL;

    // 1) Pre-Attention (q_a -> rms -> q_b -> kvb_qabs -> q_cat, kv_a -> rms/k_pe, g_proj -> sig)
    if (dispatch_resident_linear_dev(eng, dp.qa_kind, dp.qa_wid, d_x, d_qr, n_tok, st) != 0) return -4;
    kimi_rms_norm_rows_strided_kernel<<<static_cast<unsigned int>(n_tok), 256, 0, st>>>(
        d_qr, dp.d_qa_norm_w, d_qr, kMlaQLoraRank, kMlaQLoraRank, kMlaQLoraRank, kRmsNormEps);
    if (dispatch_resident_linear_dev(eng, dp.qb_kind, dp.qb_wid, d_qr, d_q_full, n_tok, st) != 0 ||
        dispatch_resident_linear_dev(eng, dp.kva_kind, dp.kva_wid, d_x, d_kv_a, n_tok, st) != 0 ||
        dispatch_resident_linear_dev(eng, dp.g_kind, dp.g_wid, d_x, eng->d_dsa_g_sig, n_tok, st) != 0) {
        return -4;
    }

    const size_t n_q_nope = t_u * kNumHeads * kMlaQkNopeDim;
    const size_t n_q_cat  = t_u * kNumHeads * kMlaQCatDim;
    const size_t n_k_pe   = t_u * kMlaKPeDim;
    const size_t n_g      = t_u * kKdaInnerDim;
    kimi_dsa_extract_q_nope_kernel<<<static_cast<unsigned int>((n_q_nope + 255ULL) / 256ULL), 256, 0, st>>>(
        d_q_full, d_q_nope, n_tok);
    for (int32_t tk = 0; tk < n_tok;) {
        const int32_t rem = n_tok - tk;
        if (rem == 1) {
            kimi_dsa_kvb_qabs_kernel<1><<<dim3(kDsaKvbQabsGridX, kNumHeads), kDsaKvbHeadDim, 0, st>>>(
                d_q_nope, kvb_mat.d_w_bf16, d_q_abs, n_tok, tk);
            tk += 1;
        } else if (rem <= kLinearTileTokens) {
            kimi_dsa_kvb_qabs_kernel<8><<<dim3(kDsaKvbQabsGridX, kNumHeads), kDsaKvbHeadDim, 0, st>>>(
                d_q_nope, kvb_mat.d_w_bf16, d_q_abs, n_tok, tk);
            tk += rem;
        } else {
            kimi_dsa_kvb_qabs_kernel<kDsaKvbTileTokens16><<<dim3(kDsaKvbQabsGridX, kNumHeads), kDsaKvbHeadDim, 0, st>>>(
                d_q_nope, kvb_mat.d_w_bf16, d_q_abs, n_tok, tk);
            tk += std::min(rem, kDsaKvbTileTokens16);
        }
    }
    kimi_dsa_concat_qcat_kernel<<<static_cast<unsigned int>((n_q_cat + 255ULL) / 256ULL), 256, 0, st>>>(
        d_q_abs, d_q_full, d_q_cat, n_tok);
    kimi_rms_norm_rows_strided_kernel<<<static_cast<unsigned int>(n_tok), 256, 0, st>>>(
        d_kv_a, dp.d_kva_norm_w, d_kv_cmpr, kMlaKvLoraRank, kMlaKvADim, kMlaKvLoraRank, kRmsNormEps);
    kimi_copy_kpe_from_kva_kernel<<<static_cast<unsigned int>((n_k_pe + 255ULL) / 256ULL), 256, 0, st>>>(
        d_kv_a, d_k_pe, n_tok);
    kimi_sigmoid_inplace_kernel<<<static_cast<unsigned int>((n_g + 255ULL) / 256ULL), 256, 0, st>>>(
        eng->d_dsa_g_sig, n_g);

    // 2) Lightning Indexer (対象 4 層 L83/L87/L91/L92 または is_export_layer のみ実行)
    if (want_idx) {
        if (dispatch_resident_linear_dev(eng, dp.wqb_kind, dp.wqb_wid, d_qr, d_iq, n_tok, st) != 0 ||
            dispatch_resident_linear_dev(eng, dp.wk_kind, dp.wk_wid, d_x, d_ik_raw, n_tok, st) != 0 ||
            dispatch_resident_linear_dev(eng, dp.wp_kind, dp.wp_wid, d_x, d_iw, n_tok, st) != 0) {
            return -4;
        }
        kimi_layer_norm_rows_kernel<<<static_cast<unsigned int>(n_tok), 128, 0, st>>>(
            d_ik_raw, dp.d_ik_norm_w, dp.d_ik_norm_b, d_ik, kIdxHeadDim, kLayerNormEps);
        const size_t n_iw = t_u * kIdxNumHeads;
        kimi_scale_inplace_kernel<<<static_cast<unsigned int>((n_iw + 255ULL) / 256ULL), 256, 0, st>>>(
            d_iw, kIdxWeightsInvSqrtDim, n_iw);
    }

    // 3) 圧縮 FP16 KV 追記 + Absorbed MLA 注意 (通常 / Adaptive Tree)
    const size_t kc_n = t_u * kMlaKvLoraRank;
    const size_t kp_n = t_u * kMlaKPeDim;
    copy_f32_to_fp16_kernel<<<static_cast<unsigned int>((kc_n + 255ULL) / 256ULL), 256, 0, st>>>(
        d_kv_cmpr, eng->d_dsa_kv_cmpr[dslot] + static_cast<size_t>(prev_len) * kMlaKvLoraRank, kc_n);
    copy_f32_to_fp16_kernel<<<static_cast<unsigned int>((kp_n + 255ULL) / 256ULL), 256, 0, st>>>(
        d_k_pe, eng->d_dsa_k_pe[dslot] + static_cast<size_t>(prev_len) * kMlaKPeDim, kp_n);
    if (is_tree) {
        kimi_dsa_mla_tree_attn_val_kernel<<<dim3(kNumHeads, static_cast<unsigned int>(n_tok)), 128, 0, st>>>(
            d_q_cat, eng->d_dsa_kv_cmpr[dslot], eng->d_dsa_k_pe[dslot],
            mask_list, d_ctx_lat, prev_len, n_tok);
    } else {
        kimi_dsa_mla_attn_kernel<<<dim3(kNumHeads, static_cast<unsigned int>(n_tok)), 128, 0, st>>>(
            d_q_cat, eng->d_dsa_kv_cmpr[dslot], eng->d_dsa_k_pe[dslot],
            d_ctx_lat, prev_len, n_tok);
    }

    // 4) Post-Attention (`kvb_vout * d_dsa_g_sig -> o_proj -> d_single_attn_out`) + 残差更新
    for (int32_t tk = 0; tk < n_tok;) {
        const int32_t rem = n_tok - tk;
        if (rem == 1) {
            kimi_dsa_kvb_vout_kernel<1><<<dim3(kDsaKvbVoutGridX, kNumHeads), kLinearThreadsPerCta, 0, st>>>(
                d_ctx_lat, kvb_mat.d_w_bf16, d_v_out, n_tok, tk);
            tk += 1;
        } else if (rem <= kLinearTileTokens) {
            kimi_dsa_kvb_vout_kernel<8><<<dim3(kDsaKvbVoutGridX, kNumHeads), kLinearThreadsPerCta, 0, st>>>(
                d_ctx_lat, kvb_mat.d_w_bf16, d_v_out, n_tok, tk);
            tk += rem;
        } else {
            kimi_dsa_kvb_vout_kernel<kDsaKvbTileTokens16><<<dim3(kDsaKvbVoutGridX, kNumHeads), kLinearThreadsPerCta, 0, st>>>(
                d_ctx_lat, kvb_mat.d_w_bf16, d_v_out, n_tok, tk);
            tk += std::min(rem, kDsaKvbTileTokens16);
        }
    }
    kimi_mul_inplace_kernel<<<static_cast<unsigned int>((n_g + 255ULL) / 256ULL), 256, 0, st>>>(
        d_v_out, eng->d_dsa_g_sig, n_g);
    if (dispatch_resident_linear_dev(eng, dp.o_kind, dp.o_wid, d_v_out, eng->d_single_attn_out, n_tok, st) != 0) {
        return -4;
    }
    if (finish_single_attention_residual(eng, n_tok, banked) != 0) return -4;

    // 5) 状態前進 + Indexer スナップショット回収 (対象 4 層のみ) + DSpark Top-Page 更新
    if (is_export_layer != 0 && !superseding_tree) {
        eng->prev_n_selected_pages = eng->n_selected_pages;
        std::memcpy(eng->prev_top_page_ids, eng->h_l92_top_page_ids,
                    static_cast<size_t>(eng->n_selected_pages) * sizeof(int32_t));
        eng->prev_anchor_token_id = eng->last_anchor_token_id;
    }
    eng->dsa_layer_ctx[dslot] = prev_len + n_tok;
    if (is_tree) {
        eng->dsa_tree_active[dslot] = true;
        eng->dsa_tree_prev_len[dslot] = prev_len;
        eng->dsa_tree_n_nodes[dslot] = n_tok;
        eng->tree_step_pending = true;
        eng->tree_pending_n_nodes = n_tok;
        eng->tree_pending_base_ctx = prev_len;
    } else {
        eng->dsa_tree_active[dslot] = false;
    }

    if (want_idx) {
        eng->dsa_snap_prev_len[dslot] = prev_len;
        eng->dsa_snap_n_tok[dslot] = n_tok;
        eng->dsa_snap_iq[dslot].resize(t_u * kIdxQDim);
        eng->dsa_snap_iw[dslot].resize(t_u * kIdxNumHeads);
        if (eng->h_dsa_ik[dslot].size() < static_cast<size_t>(prev_len + n_tok) * kIdxHeadDim) {
            eng->h_dsa_ik[dslot].resize(static_cast<size_t>(ctx_limit) * kIdxHeadDim, 0.0f);
        }
        if (cudaMemcpyAsync(eng->dsa_snap_iq[dslot].data(), d_iq, t_u * kIdxQDim * sizeof(float),
                            cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaMemcpyAsync(eng->h_dsa_ik[dslot].data() + static_cast<size_t>(prev_len) * kIdxHeadDim,
                            d_ik, t_u * kIdxHeadDim * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaMemcpyAsync(eng->dsa_snap_iw[dslot].data(), d_iw, t_u * kIdxNumHeads * sizeof(float),
                            cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
            return -4;
        }
    }

    if (is_export_layer != 0) {
        eng->export_dsa_slot = dslot;
        eng->export_dsa_layer_idx = layer_idx;
        if (!is_tree) {
            if (anchor_token_id >= 0) eng->last_anchor_token_id = anchor_token_id;
            refresh_aggregated_dspark_top_pages(eng, eng->dsa_layer_ctx[dslot]);
        }
    }

    if (eng->dsa_layer_ctx[dslot] > eng->cur_ctx_len) eng->cur_ctx_len = eng->dsa_layer_ctx[dslot];
    eng->last_step_tokens = n_tok;
    eng->kv_generation_id += 1ULL;
    return 0;
}

// ---- 登録 / 設定 C ABI (6 関数, すべてオプトイン) ----

int32_t kimi_fast_pin_single_loop_layer_norms(
    void* handle,
    int32_t layer_idx,
    const float* self_attn_res_norm_w,   // [7168]
    const float* self_attn_res_proj_w,   // [7168]
    const float* input_layernorm_w,      // [7168]
    const float* mlp_res_norm_w,         // [7168]
    const float* mlp_res_proj_w,         // [7168]
    const float* post_attn_layernorm_w,  // [7168]
    const float* routed_expert_norm_w,   // [routed_norm_dim] (L0 や登録済み時は nullptr 可)
    int32_t routed_norm_dim) {
    if (!handle || layer_idx < 0 || layer_idx >= kNumLayersTotal ||
        !self_attn_res_norm_w || !self_attn_res_proj_w || !input_layernorm_w ||
        !mlp_res_norm_w || !mlp_res_proj_w || !post_attn_layernorm_w) {
        return -1;
    }
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    const size_t vec_bytes  = static_cast<size_t>(kHiddenDim) * sizeof(float);
    const size_t slab_bytes = kSingleLoopLayerNormSlabElems * sizeof(float);

    SingleLoopLayerParams& sl = eng->single_loop_layers[layer_idx];
    const bool already_alloc = (sl.d_norms_slab != nullptr);
    if (!already_alloc) {
        size_t vfree = 0ULL, vtot = 0ULL;
        if (query_device_free_bytes_unified_aware(eng->gpu_idx, &vfree, &vtot) != cudaSuccess) return -4;
        if (vfree < slab_bytes + eng->min_free_after_alloc_bytes) return -5;
        if (cudaMalloc(&sl.d_norms_slab, slab_bytes) != cudaSuccess) return -3;
        eng->single_loop_norm_bytes += static_cast<int64_t>(slab_bytes);
    }

    const float* const ptrs[kSingleLoopNormVectorsPerLayer] = {
        self_attn_res_norm_w, self_attn_res_proj_w, input_layernorm_w,
        mlp_res_norm_w,       mlp_res_proj_w,       post_attn_layernorm_w,
    };
    for (int32_t i = 0; i < kSingleLoopNormVectorsPerLayer; ++i) {
        if (cudaMemcpy(sl.d_norms_slab + static_cast<size_t>(i) * kHiddenDim,
                       ptrs[i], vec_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            return -4;
        }
    }
    sl.norms_registered = true;

    if (routed_expert_norm_w != nullptr) {
        const int32_t rdim = (routed_norm_dim > 0) ? routed_norm_dim : kSingleLoopLatentDim;
        const int32_t rc = kimi_v7_engine_register_moe_routed_norm(handle, layer_idx, routed_expert_norm_w, rdim);
        if (rc != 0) return rc;
    }
    // 全パイプライン Spine GPU が MoE LRU 確保前に単一ループ状態スラブ (14.55–16.74 MiB) を先行予約する (冪等)
    const int32_t buf_rc = ensure_single_loop_buffers(eng);
    if (buf_rc != 0) return buf_rc;
    return 0;
}

int32_t kimi_fast_set_single_loop_dsa_indexer_mode(
    void* handle,
    int32_t layer_idx,
    int32_t mode) {
    if (!handle || layer_idx < 0 || layer_idx >= kNumLayersTotal) return -1;
    if (layer_to_dsa_slot(layer_idx) < 0) return -2;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    eng->single_loop_layers[layer_idx].enable_dsa_indexer = mode;
    return 0;
}

int32_t kimi_fast_pin_single_loop_final_norm(
    void* handle,
    const float* final_norm_w) {
    if (!handle || !final_norm_w) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    const size_t vec_bytes = static_cast<size_t>(kHiddenDim) * sizeof(float);
    if (!eng->d_single_final_norm_w) {
        size_t vfree = 0ULL, vtot = 0ULL;
        if (query_device_free_bytes_unified_aware(eng->gpu_idx, &vfree, &vtot) != cudaSuccess) return -4;
        if (vfree < vec_bytes + eng->min_free_after_alloc_bytes) return -5;
        if (cudaMalloc(&eng->d_single_final_norm_w, vec_bytes) != cudaSuccess) return -3;
        eng->single_loop_norm_bytes += static_cast<int64_t>(vec_bytes);
    }
    if (cudaMemcpy(eng->d_single_final_norm_w, final_norm_w, vec_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        return -4;
    }
    return 0;
}

int32_t kimi_fast_pin_single_loop_output_norms(
    void* handle,
    const float* output_res_norm_w,
    const float* output_res_proj_w,
    const float* final_norm_w) {
    if (!handle || !output_res_norm_w || !output_res_proj_w || !final_norm_w) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    const size_t vec_bytes = static_cast<size_t>(kHiddenDim) * sizeof(float);
    size_t need = 0ULL;
    if (!eng->d_single_out_res_norm_w) need += vec_bytes;
    if (!eng->d_single_out_res_proj_w) need += vec_bytes;
    if (!eng->d_single_final_norm_w)   need += vec_bytes;
    if (need > 0ULL) {
        size_t vfree = 0ULL, vtot = 0ULL;
        if (query_device_free_bytes_unified_aware(eng->gpu_idx, &vfree, &vtot) != cudaSuccess) return -4;
        if (vfree < need + eng->min_free_after_alloc_bytes) return -5;
        if (!eng->d_single_out_res_norm_w && cudaMalloc(&eng->d_single_out_res_norm_w, vec_bytes) != cudaSuccess) return -3;
        if (!eng->d_single_out_res_proj_w && cudaMalloc(&eng->d_single_out_res_proj_w, vec_bytes) != cudaSuccess) return -3;
        if (!eng->d_single_final_norm_w   && cudaMalloc(&eng->d_single_final_norm_w,   vec_bytes) != cudaSuccess) return -3;
        eng->single_loop_norm_bytes += static_cast<int64_t>(need);
    }
    if (cudaMemcpy(eng->d_single_out_res_norm_w, output_res_norm_w, vec_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(eng->d_single_out_res_proj_w, output_res_proj_w, vec_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(eng->d_single_final_norm_w,   final_norm_w,      vec_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        return -4;
    }
    // MoE LRU 自動容量確保の前に 14.55 MiB の単一ループ状態スラブを先行確保し、
    // 初回 `begin_step` 時の空き容量不足 (`-5`) を防止する (未使用時は本関数自体が呼ばれないため 0 B 維持)
    const int32_t buf_rc = ensure_single_loop_buffers(eng);
    if (buf_rc != 0) return buf_rc;
    return 0;
}

int32_t kimi_fast_register_single_loop_dense_mlp(
    void* handle,
    int32_t layer_idx,
    int32_t gate_kind, int32_t gate_wid,
    int32_t up_kind,   int32_t up_wid,
    int32_t down_kind, int32_t down_wid) {
    if (!handle || layer_idx < 0 || layer_idx >= kNumLayersTotal) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    int32_t g_out = 0, g_in = 0, u_out = 0, u_in = 0, d_out = 0, d_in = 0;
    if (!get_resident_weight_dims(eng, gate_kind, gate_wid, &g_out, &g_in) ||
        !get_resident_weight_dims(eng, up_kind,   up_wid,   &u_out, &u_in) ||
        !get_resident_weight_dims(eng, down_kind, down_wid, &d_out, &d_in)) {
        return -2;
    }
    if (g_in != kHiddenDim || u_in != kHiddenDim || u_out != g_out || d_in != g_out || d_out != kHiddenDim) {
        return -3;
    }
    SingleLoopLayerParams& sl = eng->single_loop_layers[layer_idx];
    sl.is_dense_mlp    = true;
    sl.dense_gate_kind = gate_kind; sl.dense_gate_wid = gate_wid;
    sl.dense_up_kind   = up_kind;   sl.dense_up_wid   = up_wid;
    sl.dense_down_kind = down_kind; sl.dense_down_wid = down_wid;
    sl.mlp_registered  = true;
    return 0;
}

int32_t kimi_fast_register_single_loop_moe_layer(
    void* handle,
    int32_t layer_idx,
    int32_t gate_kind,        int32_t gate_wid,
    int32_t routed_down_kind, int32_t routed_down_wid,
    int32_t routed_up_kind,   int32_t routed_up_wid,
    int32_t shared_gate_kind, int32_t shared_gate_wid,
    int32_t shared_up_kind,   int32_t shared_up_wid,
    int32_t shared_down_kind, int32_t shared_down_wid) {
    if (!handle || layer_idx < 0 || layer_idx >= kNumLayersTotal) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    int32_t g_out = 0, g_in = 0;
    int32_t rd_out = 0, rd_in = 0, ru_out = 0, ru_in = 0;
    int32_t sg_out = 0, sg_in = 0, su_out = 0, su_in = 0, sd_out = 0, sd_in = 0;
    if (!get_resident_weight_dims(eng, gate_kind,        gate_wid,        &g_out,  &g_in)  ||
        !get_resident_weight_dims(eng, routed_down_kind, routed_down_wid, &rd_out, &rd_in) ||
        !get_resident_weight_dims(eng, routed_up_kind,   routed_up_wid,   &ru_out, &ru_in) ||
        !get_resident_weight_dims(eng, shared_gate_kind, shared_gate_wid, &sg_out, &sg_in) ||
        !get_resident_weight_dims(eng, shared_up_kind,   shared_up_wid,   &su_out, &su_in) ||
        !get_resident_weight_dims(eng, shared_down_kind, shared_down_wid, &sd_out, &sd_in)) {
        return -2;
    }
    if (g_in != kHiddenDim || rd_in != kHiddenDim || ru_out != kHiddenDim || ru_in != rd_out ||
        sg_in != kHiddenDim || su_in != kHiddenDim || su_out != sg_out || sd_in != sg_out || sd_out != kHiddenDim) {
        return -3;
    }
    if (static_cast<size_t>(kMaxStepTokens) * static_cast<size_t>(g_out + rd_out) > kSingleLoopPreOutFloats) {
        return -3;
    }
    SingleLoopLayerParams& sl = eng->single_loop_layers[layer_idx];
    sl.is_dense_mlp         = false;
    sl.moe_gate_kind        = gate_kind;        sl.moe_gate_wid        = gate_wid;
    sl.moe_routed_down_kind = routed_down_kind; sl.moe_routed_down_wid = routed_down_wid;
    sl.moe_routed_up_kind   = routed_up_kind;   sl.moe_routed_up_wid   = routed_up_wid;
    sl.moe_shared_gate_kind = shared_gate_kind; sl.moe_shared_gate_wid = shared_gate_wid;
    sl.moe_shared_up_kind   = shared_up_kind;   sl.moe_shared_up_wid   = shared_up_wid;
    sl.moe_shared_down_kind = shared_down_kind; sl.moe_shared_down_wid = shared_down_wid;
    sl.mlp_registered       = true;
    return 0;
}

// ---- `KimiTp8LoopSpineApi` 厳密互換 10 関数 + デバッグ読出 ----

int32_t kimi_fast_single_begin_step(
    void* handle,
    const float* h_embed_host,
    int32_t n_tok,
    int32_t anchor_token_id) {
    if (!handle || !h_embed_host || n_tok <= 0 || n_tok > kMaxStepTokens) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    const int32_t alloc_rc = ensure_single_loop_buffers(eng);
    if (alloc_rc != 0) return alloc_rc;
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    const size_t elems = static_cast<size_t>(n_tok) * kHiddenDim;
    if (single_h2d_floats_async(eng, eng->d_single_h_cur, h_embed_host, elems) != 0) return -4;
    if (cudaMemcpyAsync(eng->d_single_prefix_sum, eng->d_single_h_cur, elems * sizeof(float),
                        cudaMemcpyDeviceToDevice, eng->compute_stream) != cudaSuccess) {
        return -4;
    }

    eng->single_step_n_tok = n_tok;
    eng->single_resi_stack_len = 0;
    eng->last_anchor_token_id = anchor_token_id;
    eng->last_step_tokens = n_tok;
    // GPU 上 `d_aux_hidden` へ直接記録するためホスト退避カウンタを 0 にして古い値参照を防止
    eng->aux_hidden_full_tokens = 0;
    eng->moe_cached_cur_ntok = 0;
    eng->moe_cached_shared_ntok = 0;
    return 0;
}

int32_t kimi_fast_single_record_aux_hidden_slot(
    void* handle,
    int32_t aux_slot) {
    if (!handle || aux_slot < 0 || aux_slot >= kKimiDsparkAuxLayerCount) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (eng->single_step_n_tok <= 0 || eng->single_step_n_tok > kMaxStepTokens) return -1;
    if (!eng->d_aux_hidden || !eng->d_single_h_cur) return -5;
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    const unsigned int tb = static_cast<unsigned int>((kHiddenDim + kElementwiseBlockThreads - 1) / kElementwiseBlockThreads);
    for (int32_t t = 0; t < eng->single_step_n_tok; ++t) {
        __half* dst = eng->d_aux_hidden +
                      (static_cast<size_t>(t) * kKimiDsparkAuxLayerCount + static_cast<size_t>(aux_slot)) * kHiddenDim;
        const float* src = eng->d_single_h_cur + static_cast<size_t>(t) * kHiddenDim;
        copy_f32_to_fp16_kernel<<<tb, kElementwiseBlockThreads, 0, eng->compute_stream>>>(src, dst, kHiddenDim);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

int32_t kimi_fast_single_kda_layer_step(
    void* handle,
    int32_t layer_idx,
    int32_t save_snapshot) {
    if (!handle) return -1;
    const int32_t kslot = layer_to_kda_slot(layer_idx);
    if (kslot < 0) return -2;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    const int32_t pslot = eng->kda_pool_slot[kslot];
    const KdaFusedLayerParams& fp = eng->kda_fused_params[kslot];
    if (pslot < 0 || !fp.registered || !eng->d_kda_hist_pool || !eng->d_kda_fa_buf) return -6;
    const int32_t n_tok = eng->single_step_n_tok;
    if (n_tok <= 0 || n_tok > kMaxStepTokens) return -1;

    bool banked = false;
    const int32_t prep_rc = prepare_single_attention_layer_inputs(eng, layer_idx, &banked);
    if (prep_rc != 0) return prep_rc;

    const bool do_snap = (save_snapshot != 0) && (n_tok <= kMaxVerifySnapshotTok);
    KdaLayerState& st = eng->kda_states[kslot];
    st.has_snapshot = do_snap;
    st.hist_on_device = do_snap;
    st.tree_active = false;
    st.snap_ctx_len = st.cur_ctx_len;
    st.snap_n_tok = do_snap ? n_tok : 0;

    cudaStream_t cst = eng->compute_stream;
    if (do_snap) {
        cudaMemcpyAsync(kda_resident_snap_ptr(eng, pslot), kda_resident_state_ptr(eng, pslot),
                        kKdaStateBytesPerLayer, cudaMemcpyDeviceToDevice, cst);
        cudaMemcpyAsync(kda_resident_conv_snap_ptr(eng, pslot), kda_resident_conv_ptr(eng, pslot),
                        kKdaConvBytesPerLayer, cudaMemcpyDeviceToDevice, cst);
    }

    float* p_q    = do_snap ? kda_hist_q_ptr(eng, pslot)    : eng->d_kda_q;
    float* p_k    = do_snap ? kda_hist_k_ptr(eng, pslot)    : eng->d_kda_k;
    float* p_v    = do_snap ? kda_hist_v_ptr(eng, pslot)    : eng->d_kda_v;
    float* p_g1   = do_snap ? kda_hist_g1_ptr(eng, pslot)   : eng->d_kda_g1;
    float* p_g2   = do_snap ? kda_hist_g2_ptr(eng, pslot)   : eng->d_kda_g2;
    float* p_beta = do_snap ? kda_hist_beta_ptr(eng, pslot) : eng->d_kda_beta;

    const float* d_in = eng->d_single_tmp_cur;
    if (dispatch_resident_linear_dev(eng, fp.q_kind,  fp.q_wid,  d_in,              p_q,             n_tok, cst) != 0 ||
        dispatch_resident_linear_dev(eng, fp.k_kind,  fp.k_wid,  d_in,              p_k,             n_tok, cst) != 0 ||
        dispatch_resident_linear_dev(eng, fp.v_kind,  fp.v_wid,  d_in,              p_v,             n_tok, cst) != 0 ||
        dispatch_resident_linear_dev(eng, fp.fa_kind, fp.fa_wid, d_in,              eng->d_kda_fa_buf, n_tok, cst) != 0 ||
        dispatch_resident_linear_dev(eng, fp.fb_kind, fp.fb_wid, eng->d_kda_fa_buf, p_g1,            n_tok, cst) != 0 ||
        dispatch_resident_linear_dev(eng, fp.b_kind,  fp.b_wid,  d_in,              p_beta,          n_tok, cst) != 0 ||
        dispatch_resident_linear_dev(eng, fp.g_kind,  fp.g_wid,  d_in,              p_g2,            n_tok, cst) != 0) {
        return -4;
    }

    const size_t inner_elems = static_cast<size_t>(n_tok) * kKdaInnerDim;
    const unsigned int elem_blocks = static_cast<unsigned int>(
        (inner_elems + static_cast<size_t>(kElementwiseBlockThreads) - 1ULL) /
        static_cast<size_t>(kElementwiseBlockThreads));
    kimi_kda_prep_gates_kernel<<<elem_blocks, kElementwiseBlockThreads, 0, cst>>>(
        p_g1, p_beta, fp.d_dt_bias, fp.d_exp_a_log, fp.gate_lower_bound, n_tok);

    if (do_snap) {
        KdaNodeIdList seq_ids{};
        for (int32_t i = 0; i < n_tok; ++i) seq_ids.ids[i] = i;
        kimi_kda_gather_nodes_kernel<<<elem_blocks, kElementwiseBlockThreads, 0, cst>>>(
            p_q, p_k, p_v, p_g1, p_g2, p_beta,
            eng->d_kda_q, eng->d_kda_k, eng->d_kda_v, eng->d_kda_g1, eng->d_kda_g2, eng->d_kda_beta,
            seq_ids, n_tok);
    }

    kimi_kda_conv1d_silu_l2_kernel<<<dim3(kNumHeads, kKdaConvNumStreams), kKdaHeadDim, 0, cst>>>(
        eng->d_kda_q, eng->d_kda_k, eng->d_kda_v, fp.d_conv_w, kda_resident_conv_ptr(eng, pslot), n_tok);
    kimi_kda_delta_recurrence_kernel<<<kNumHeads, kKdaDeltaBlockThreads, 0, cst>>>(
        eng->d_kda_q, eng->d_kda_k, eng->d_kda_v, eng->d_kda_g1, eng->d_kda_beta,
        fp.d_o_norm_w, eng->d_kda_g2, kda_resident_state_ptr(eng, pslot), eng->d_kda_out, n_tok);

    if (dispatch_resident_linear_dev(eng, fp.o_kind, fp.o_wid, eng->d_kda_out, eng->d_single_attn_out, n_tok, cst) != 0) {
        return -4;
    }
    if (finish_single_attention_residual(eng, n_tok, banked) != 0) return -4;

    st.cur_ctx_len += n_tok;
    if (st.cur_ctx_len > eng->cur_ctx_len) eng->cur_ctx_len = st.cur_ctx_len;
    eng->last_step_tokens = n_tok;
    eng->kv_generation_id += 1ULL;
    return 0;
}

int32_t kimi_fast_single_kda_layer_tree_step(
    void* handle,
    int32_t layer_idx,
    const void* tree_plan) {
    const auto* plan = static_cast<const KisnTreeVerifyPlan*>(tree_plan);
    uint16_t valid_masks[kKimiTreeMaxNodes];
    if (!handle || !validate_tree_verify_plan(plan, valid_masks)) return -1;
    const int32_t kslot = layer_to_kda_slot(layer_idx);
    if (kslot < 0) return -2;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    const int32_t pslot = eng->kda_pool_slot[kslot];
    const KdaFusedLayerParams& fp = eng->kda_fused_params[kslot];
    if (pslot < 0 || !fp.registered || !eng->d_kda_hist_pool || !eng->d_kda_fa_buf) return -6;
    const int32_t n_nodes = plan->n_nodes;
    if (eng->single_step_n_tok != n_nodes) return -1;

    bool banked = false;
    const int32_t prep_rc = prepare_single_attention_layer_inputs(eng, layer_idx, &banked);
    if (prep_rc != 0) return prep_rc;

    KdaLayerState& st = eng->kda_states[kslot];
    const int32_t base_ctx = st.tree_active ? st.snap_ctx_len : st.cur_ctx_len;
    st.has_snapshot = true;
    st.hist_on_device = true;
    st.tree_active = true;
    st.tree_n_nodes = n_nodes;
    st.snap_ctx_len = base_ctx;
    st.snap_n_tok = n_nodes;

    cudaStream_t cst = eng->compute_stream;
    float* h_q    = kda_hist_q_ptr(eng, pslot);
    float* h_k    = kda_hist_k_ptr(eng, pslot);
    float* h_v    = kda_hist_v_ptr(eng, pslot);
    float* h_g1   = kda_hist_g1_ptr(eng, pslot);
    float* h_g2   = kda_hist_g2_ptr(eng, pslot);
    float* h_beta = kda_hist_beta_ptr(eng, pslot);

    const float* d_in = eng->d_single_tmp_cur;
    if (dispatch_resident_linear_dev(eng, fp.q_kind,  fp.q_wid,  d_in,              h_q,              n_nodes, cst) != 0 ||
        dispatch_resident_linear_dev(eng, fp.k_kind,  fp.k_wid,  d_in,              h_k,              n_nodes, cst) != 0 ||
        dispatch_resident_linear_dev(eng, fp.v_kind,  fp.v_wid,  d_in,              h_v,              n_nodes, cst) != 0 ||
        dispatch_resident_linear_dev(eng, fp.fa_kind, fp.fa_wid, d_in,              eng->d_kda_fa_buf, n_nodes, cst) != 0 ||
        dispatch_resident_linear_dev(eng, fp.fb_kind, fp.fb_wid, eng->d_kda_fa_buf, h_g1,             n_nodes, cst) != 0 ||
        dispatch_resident_linear_dev(eng, fp.b_kind,  fp.b_wid,  d_in,              h_beta,           n_nodes, cst) != 0 ||
        dispatch_resident_linear_dev(eng, fp.g_kind,  fp.g_wid,  d_in,              h_g2,             n_nodes, cst) != 0) {
        return -4;
    }

    const size_t inner_all = static_cast<size_t>(n_nodes) * kKdaInnerDim;
    const unsigned int prep_blocks = static_cast<unsigned int>(
        (inner_all + static_cast<size_t>(kElementwiseBlockThreads) - 1ULL) /
        static_cast<size_t>(kElementwiseBlockThreads));
    kimi_kda_prep_gates_kernel<<<prep_blocks, kElementwiseBlockThreads, 0, cst>>>(
        h_g1, h_beta, fp.d_dt_bias, fp.d_exp_a_log, fp.gate_lower_bound, n_nodes);

    const int32_t tree_rc = run_kda_fused_tree_conv_and_delta(eng, kslot, pslot, plan, cst);
    if (tree_rc != 0) return tree_rc;
    if (dispatch_resident_linear_dev(eng, fp.o_kind, fp.o_wid, eng->d_y_buf, eng->d_single_attn_out, n_nodes, cst) != 0) {
        return -4;
    }
    if (finish_single_attention_residual(eng, n_nodes, banked) != 0) return -4;

    st.cur_ctx_len = st.snap_ctx_len + n_nodes;
    eng->tree_step_pending = true;
    eng->tree_pending_n_nodes = n_nodes;
    eng->tree_pending_base_ctx = st.snap_ctx_len;
    eng->cur_ctx_len = st.cur_ctx_len;
    eng->last_step_tokens = n_nodes;
    eng->kv_generation_id += 1ULL;
    return 0;
}

int32_t kimi_fast_single_dsa_layer_step(
    void* handle,
    int32_t layer_idx,
    int32_t is_export_layer,
    int32_t anchor_token_id) {
    if (!handle) return -1;
    return run_single_dsa_layer_core(
        static_cast<KimiV7FastEngine*>(handle), layer_idx, nullptr, is_export_layer, anchor_token_id);
}

int32_t kimi_fast_single_dsa_layer_tree_step(
    void* handle,
    int32_t layer_idx,
    const void* tree_plan,
    int32_t is_export_layer) {
    if (!handle || !tree_plan) return -1;
    return run_single_dsa_layer_core(
        static_cast<KimiV7FastEngine*>(handle), layer_idx,
        static_cast<const KisnTreeVerifyPlan*>(tree_plan), is_export_layer, -1);
}

int32_t kimi_fast_single_dense_mlp_step(
    void* handle,
    int32_t layer_idx) {
    if (!handle || layer_idx < 0 || layer_idx >= kNumLayersTotal) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    const SingleLoopLayerParams& sl = eng->single_loop_layers[layer_idx];
    if (!sl.norms_registered || !sl.d_norms_slab || !sl.mlp_registered || !sl.is_dense_mlp) return -6;
    const int32_t n_tok = eng->single_step_n_tok;
    if (n_tok <= 0 || n_tok > kMaxStepTokens || !eng->d_single_h_cur) return -1;

    int32_t inter_dim = 0, in_dim = 0;
    if (!get_resident_weight_dims(eng, sl.dense_gate_kind, sl.dense_gate_wid, &inter_dim, &in_dim)) return -2;
    const size_t inter_elems = static_cast<size_t>(n_tok) * static_cast<size_t>(inter_dim);
    if (inter_elems * 2ULL > eng->act_buf_floats) return -3;
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    cudaStream_t st = eng->compute_stream;
    const float* d_mlp_res_norm = sl.d_norms_slab + 3ULL * kHiddenDim;
    const float* d_mlp_res_proj = sl.d_norms_slab + 4ULL * kHiddenDim;
    const float* d_post_norm    = sl.d_norms_slab + 5ULL * kHiddenDim;

    kimi_single_attn_res_mix_rms_kernel<<<static_cast<unsigned int>(n_tok), kSingleLoopResMixThreads, 0, st>>>(
        eng->d_single_prefix_sum, eng->d_single_resi_stack, eng->single_resi_stack_len,
        d_mlp_res_norm, d_mlp_res_proj, d_post_norm, eng->d_single_tmp_cur, n_tok);

    float* d_mlp_gate = eng->d_y_buf;
    float* d_mlp_up   = eng->d_y_buf + inter_elems;
    if (dispatch_resident_linear_dev(eng, sl.dense_gate_kind, sl.dense_gate_wid, eng->d_single_tmp_cur, d_mlp_gate, n_tok, st) != 0 ||
        dispatch_resident_linear_dev(eng, sl.dense_up_kind,   sl.dense_up_wid,   eng->d_single_tmp_cur, d_mlp_up,   n_tok, st) != 0) {
        return -4;
    }
    const unsigned int situ_blocks = static_cast<unsigned int>(
        (inter_elems + static_cast<size_t>(kElementwiseBlockThreads) - 1ULL) /
        static_cast<size_t>(kElementwiseBlockThreads));
    kimi_situ_glu_inplace_kernel<<<situ_blocks, kElementwiseBlockThreads, 0, st>>>(d_mlp_gate, d_mlp_up, inter_elems);
    if (dispatch_resident_linear_dev(eng, sl.dense_down_kind, sl.dense_down_wid, d_mlp_gate, eng->d_single_attn_out, n_tok, st) != 0) {
        return -4;
    }

    const size_t h_elems = static_cast<size_t>(n_tok) * kHiddenDim;
    const unsigned int add_blocks = static_cast<unsigned int>(
        (h_elems + static_cast<size_t>(kElementwiseBlockThreads) - 1ULL) /
        static_cast<size_t>(kElementwiseBlockThreads));
    kimi_add_two_kernel<<<add_blocks, kElementwiseBlockThreads, 0, st>>>(
        eng->d_single_prefix_sum, eng->d_single_attn_out, eng->d_single_h_cur, h_elems);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

int32_t kimi_fast_single_moe_pre_step(
    void* handle,
    int32_t layer_idx,
    float* out_r_logits_host,
    float* out_x_lat_host,
    int32_t launch_shared_async) {
    if (!handle || layer_idx < 0 || layer_idx >= kNumLayersTotal || !out_r_logits_host || !out_x_lat_host) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    const SingleLoopLayerParams& sl = eng->single_loop_layers[layer_idx];
    if (!sl.norms_registered || !sl.d_norms_slab || !sl.mlp_registered || sl.is_dense_mlp) return -6;
    const int32_t n_tok = eng->single_step_n_tok;
    if (n_tok <= 0 || n_tok > kMaxStepTokens || !eng->d_single_pre_out || !eng->d_moe_cur_buf) return -1;

    int32_t gate_out = 0, gate_in = 0, down_out = 0, down_in = 0, sh_inter = 0, sh_in = 0;
    if (!get_resident_weight_dims(eng, sl.moe_gate_kind,        sl.moe_gate_wid,        &gate_out, &gate_in) ||
        !get_resident_weight_dims(eng, sl.moe_routed_down_kind, sl.moe_routed_down_wid, &down_out, &down_in) ||
        !get_resident_weight_dims(eng, sl.moe_shared_gate_kind, sl.moe_shared_gate_wid, &sh_inter, &sh_in)) {
        return -2;
    }
    const size_t t_u         = static_cast<size_t>(n_tok);
    const size_t n_gate      = t_u * static_cast<size_t>(gate_out);
    const size_t n_lat       = t_u * static_cast<size_t>(down_out);
    const size_t sh_elems    = t_u * static_cast<size_t>(sh_inter);
    if (n_gate + n_lat > kSingleLoopPreOutFloats) return -3;
    if (launch_shared_async != 0 && sh_elems * 2ULL > eng->act_buf_floats) return -3;
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    cudaStream_t st = eng->compute_stream;
    const float* d_mlp_res_norm = sl.d_norms_slab + 3ULL * kHiddenDim;
    const float* d_mlp_res_proj = sl.d_norms_slab + 4ULL * kHiddenDim;
    const float* d_post_norm    = sl.d_norms_slab + 5ULL * kHiddenDim;

    // 1) attn_res_mix + post_attention_layernorm -> d_moe_cur_buf
    kimi_single_attn_res_mix_rms_kernel<<<static_cast<unsigned int>(n_tok), kSingleLoopResMixThreads, 0, st>>>(
        eng->d_single_prefix_sum, eng->d_single_resi_stack, eng->single_resi_stack_len,
        d_mlp_res_norm, d_mlp_res_proj, d_post_norm, eng->d_moe_cur_buf, n_tok);

    // 2) gate + routed_down -> 非重複専用バッファ `d_single_pre_out` -> イベント記録
    float* d_r_logits = eng->d_single_pre_out;
    float* d_x_lat    = eng->d_single_pre_out + n_gate;
    if (dispatch_resident_linear_dev(eng, sl.moe_gate_kind,        sl.moe_gate_wid,        eng->d_moe_cur_buf, d_r_logits, n_tok, st) != 0 ||
        dispatch_resident_linear_dev(eng, sl.moe_routed_down_kind, sl.moe_routed_down_wid, eng->d_moe_cur_buf, d_x_lat,    n_tok, st) != 0) {
        return -4;
    }
    if (cudaEventRecord(eng->ev_single_pre_done, st) != cudaSuccess) return -4;

    // 3) 専用 `single_copy_stream` で r_logits / x_lat を非同期 D2H (shared_experts 完了を待たない!)
    if (cudaStreamWaitEvent(eng->single_copy_stream, eng->ev_single_pre_done, 0) != cudaSuccess ||
        cudaMemcpyAsync(out_r_logits_host, d_r_logits, n_gate * sizeof(float), cudaMemcpyDeviceToHost, eng->single_copy_stream) != cudaSuccess ||
        cudaMemcpyAsync(out_x_lat_host,    d_x_lat,    n_lat * sizeof(float),  cudaMemcpyDeviceToHost, eng->single_copy_stream) != cudaSuccess) {
        return -4;
    }

    // 4) `compute_stream` へ `shared_experts` を即投入 (`d_y_buf` 使用・`d_single_pre_out` と非重複で完全競合ゼロ!)
    eng->moe_cached_cur_ntok = n_tok;
    eng->moe_cached_shared_ntok = 0;
    if (launch_shared_async != 0) {
        float* d_mlp_gate = eng->d_y_buf;
        float* d_mlp_up   = eng->d_y_buf + sh_elems;
        if (dispatch_resident_linear_dev(eng, sl.moe_shared_gate_kind, sl.moe_shared_gate_wid, eng->d_moe_cur_buf, d_mlp_gate, n_tok, st) != 0 ||
            dispatch_resident_linear_dev(eng, sl.moe_shared_up_kind,   sl.moe_shared_up_wid,   eng->d_moe_cur_buf, d_mlp_up,   n_tok, st) != 0) {
            return -4;
        }
        const unsigned int situ_blocks = static_cast<unsigned int>(
            (sh_elems + static_cast<size_t>(kElementwiseBlockThreads) - 1ULL) /
            static_cast<size_t>(kElementwiseBlockThreads));
        kimi_situ_glu_inplace_kernel<<<situ_blocks, kElementwiseBlockThreads, 0, st>>>(d_mlp_gate, d_mlp_up, sh_elems);
        if (dispatch_resident_linear_dev(eng, sl.moe_shared_down_kind, sl.moe_shared_down_wid, d_mlp_gate, eng->d_moe_shared_buf, n_tok, st) != 0) {
            return -4;
        }
        eng->moe_cached_shared_ntok = n_tok;
    }
    if (cudaGetLastError() != cudaSuccess) return -4;

    // 5) `single_copy_stream` のみ完了同期して復帰 (`shared_experts` は裏で実行継続!)
    if (cudaStreamSynchronize(eng->single_copy_stream) != cudaSuccess) return -4;
    return 0;
}

int32_t kimi_fast_single_moe_post_step(
    void* handle,
    int32_t layer_idx,
    const float* y_lat_host,
    int32_t add_cached_shared) {
    if (!handle || layer_idx < 0 || layer_idx >= kNumLayersTotal || !y_lat_host) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    const SingleLoopLayerParams& sl = eng->single_loop_layers[layer_idx];
    if (!sl.norms_registered || !sl.mlp_registered || sl.is_dense_mlp) return -6;
    const int32_t n_tok = eng->single_step_n_tok;
    if (n_tok <= 0 || n_tok > kMaxStepTokens || !eng->d_single_h_cur) return -1;

    int32_t out_dim = 0, lat_dim = 0;
    if (!get_resident_weight_dims(eng, sl.moe_routed_up_kind, sl.moe_routed_up_wid, &out_dim, &lat_dim)) return -2;
    if (out_dim != kHiddenDim) return -3;
    const float* d_norm_w = eng->d_moe_routed_norm_w[layer_idx];
    if (!d_norm_w || eng->moe_routed_norm_dim[layer_idx] != lat_dim) return -6;
    if (add_cached_shared != 0) {
        if (!eng->d_moe_shared_buf || eng->moe_cached_shared_ntok != n_tok) return -6;
    }
    const size_t in_elems = static_cast<size_t>(n_tok) * static_cast<size_t>(lat_dim);
    const size_t h_elems  = static_cast<size_t>(n_tok) * kHiddenDim;
    if (in_elems > eng->act_buf_floats) return -3;
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    cudaStream_t st = eng->compute_stream;
    // 1) 生 `y_lat` を 1 回だけ安全非同期 H2D -> GPU 上で 1 回だけ RMSNorm (二重 RMSNorm 厳禁!)
    if (single_h2d_floats_async(eng, eng->d_x_buf, y_lat_host, in_elems) != 0) return -4;
    kimi_rms_norm_rows_strided_kernel<<<static_cast<unsigned int>(n_tok), 256, 0, st>>>(
        eng->d_x_buf, d_norm_w, eng->d_x_buf, lat_dim, lat_dim, lat_dim, kRmsNormEps);
    // 2) `routed_expert_up_proj` -> `+ d_moe_shared_buf` (同一 compute_stream 順序保証) -> `d_single_h_cur` 更新
    if (dispatch_resident_linear_dev(eng, sl.moe_routed_up_kind, sl.moe_routed_up_wid,
                                     eng->d_x_buf, eng->d_single_attn_out, n_tok, st) != 0) {
        return -4;
    }
    const unsigned int add_blocks = static_cast<unsigned int>(
        (h_elems + static_cast<size_t>(kElementwiseBlockThreads) - 1ULL) /
        static_cast<size_t>(kElementwiseBlockThreads));
    if (add_cached_shared != 0) {
        kimi_add_inplace_kernel<<<add_blocks, kElementwiseBlockThreads, 0, st>>>(
            eng->d_single_attn_out, eng->d_moe_shared_buf, h_elems);
    }
    kimi_add_two_kernel<<<add_blocks, kElementwiseBlockThreads, 0, st>>>(
        eng->d_single_prefix_sum, eng->d_single_attn_out, eng->d_single_h_cur, h_elems);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

int32_t kimi_fast_single_finalize_hidden(
    void* handle,
    float* out_h_normed_host,
    int32_t last_token_only) {
    if (!handle || !out_h_normed_host) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (!eng->d_single_final_norm_w || !eng->d_single_h_cur) return -6;
    const int32_t n_tok = eng->single_step_n_tok;
    if (n_tok <= 0 || n_tok > kMaxStepTokens) return -1;
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    cudaStream_t st = eng->compute_stream;
    const bool has_out_res = (eng->d_single_out_res_norm_w != nullptr && eng->d_single_out_res_proj_w != nullptr);
    const int32_t eff_n_resi = has_out_res ? eng->single_resi_stack_len : 0;
    kimi_single_attn_res_mix_rms_kernel<<<static_cast<unsigned int>(n_tok), kSingleLoopResMixThreads, 0, st>>>(
        eng->d_single_h_cur, eng->d_single_resi_stack, eff_n_resi,
        eng->d_single_out_res_norm_w, eng->d_single_out_res_proj_w,
        eng->d_single_final_norm_w, eng->d_single_tmp_cur, n_tok);
    if (cudaGetLastError() != cudaSuccess) return -4;

    const float* src = (last_token_only != 0)
        ? (eng->d_single_tmp_cur + static_cast<size_t>(n_tok - 1) * kHiddenDim)
        : eng->d_single_tmp_cur;
    const size_t out_elems = static_cast<size_t>(last_token_only != 0 ? 1 : n_tok) * kHiddenDim;
    if (d2h_floats_sync(eng, out_h_normed_host, src, out_elems) != cudaSuccess) return -4;
    return 0;
}

int32_t kimi_fast_single_read_h_host(
    void* handle,
    float* out_h_host,
    int32_t n_tok) {
    if (!handle || !out_h_host || n_tok <= 0 || n_tok > kMaxStepTokens) return -1;
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (!eng->d_single_h_cur || n_tok > eng->single_step_n_tok) return -6;
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;
    if (d2h_floats_sync(eng, out_h_host, eng->d_single_h_cur, static_cast<size_t>(n_tok) * kHiddenDim) != cudaSuccess) {
        return -4;
    }
    return 0;
}

int32_t kimi_fast_single_get_vram_bytes(
    void* handle,
    int64_t* out_state_bytes,
    int64_t* out_norm_bytes) {
    if (!handle) return -1;
    const auto* eng = static_cast<const KimiV7FastEngine*>(handle);
    if (out_state_bytes) *out_state_bytes = eng->single_loop_state_bytes;
    if (out_norm_bytes)  *out_norm_bytes  = eng->single_loop_norm_bytes;
    return 0;
}

// 異なる GPU 間 (例: RTX 3090 <-> Tesla V100, P2P 有無双方対応) で連続バイト列を安全コピーする。
// 所有権・同期不変条件:
//   - 呼出前に `src->compute_stream` の完了同期が完了していること。
//   - P2P 不可 GPU ペアでは `src->h_pin_single_in` (896 KiB ピン留め領域) をチャンク再利用し、
//     各チャンクで `dst->compute_stream` を同期完了してから次チャンクを上書きする (上書き競合ゼロ)。
static int32_t copy_cross_gpu_chunked_bytes(
    KimiV7FastEngine* src,
    const void* d_src,
    KimiV7FastEngine* dst,
    void* d_dst,
    size_t total_bytes) {
    if (total_bytes == 0ULL) return 0;
    if (!src || !dst || !d_src || !d_dst) return -1;

    int can_peer = 0;
    if (src->gpu_idx != dst->gpu_idx &&
        cudaDeviceCanAccessPeer(&can_peer, dst->gpu_idx, src->gpu_idx) == cudaSuccess &&
        can_peer != 0) {
        if (cudaSetDevice(dst->gpu_idx) != cudaSuccess) return -4;
        // 初回のみ NVLink / PCIe P2P アクセスを有効化 (既有効エラーは無視してクリア)
        const cudaError_t peer_err = cudaDeviceEnablePeerAccess(src->gpu_idx, 0);
        if (peer_err == cudaErrorPeerAccessAlreadyEnabled) {
            (void)cudaGetLastError();
        }
        if (cudaMemcpyPeerAsync(d_dst, dst->gpu_idx, d_src, src->gpu_idx, total_bytes, dst->compute_stream) == cudaSuccess) {
            return 0;
        }
        // Peer 転送がドライバ側で拒否された場合はホストピン留め中継へ安全フォールバック
        (void)cudaGetLastError();
    }

    const size_t max_chunk_bytes = static_cast<size_t>(kMaxStepTokens) * kHiddenDim * sizeof(float);
    uint8_t* stage_ptr = reinterpret_cast<uint8_t*>(src->h_pin_single_in);
    std::vector<uint8_t> fallback_buf;
    if (stage_ptr != nullptr) {
        if (cudaSetDevice(src->gpu_idx) != cudaSuccess) return -4;
        if (src->single_h2d_event_armed) {
            if (cudaEventSynchronize(src->ev_single_h2d_done) != cudaSuccess) return -4;
            src->single_h2d_event_armed = false;
        }
    } else {
        fallback_buf.resize(std::min(total_bytes, max_chunk_bytes));
        stage_ptr = fallback_buf.data();
    }

    const auto* src_bytes = static_cast<const uint8_t*>(d_src);
    auto* dst_bytes = static_cast<uint8_t*>(d_dst);
    for (size_t off = 0ULL; off < total_bytes; ) {
        const size_t chunk = std::min(max_chunk_bytes, total_bytes - off);
        cudaError_t err = cudaSetDevice(src->gpu_idx);
        if (err != cudaSuccess) {
            std::fprintf(stderr, "[V7-FAST][ERR] cross_gpu set src=%d failed: %s\n", src->gpu_idx, cudaGetErrorString(err));
            return -4;
        }
        err = cudaMemcpyAsync(stage_ptr, src_bytes + off, chunk, cudaMemcpyDeviceToHost, src->compute_stream);
        if (err == cudaSuccess) err = cudaStreamSynchronize(src->compute_stream);
        if (err != cudaSuccess) {
            std::fprintf(stderr, "[V7-FAST][ERR] cross_gpu D2H src=%d bytes=%zu failed: %s\n",
                         src->gpu_idx, chunk, cudaGetErrorString(err));
            return -4;
        }
        err = cudaSetDevice(dst->gpu_idx);
        if (err != cudaSuccess) {
            std::fprintf(stderr, "[V7-FAST][ERR] cross_gpu set dst=%d failed: %s\n", dst->gpu_idx, cudaGetErrorString(err));
            return -4;
        }
        err = cudaMemcpyAsync(dst_bytes + off, stage_ptr, chunk, cudaMemcpyHostToDevice, dst->compute_stream);
        if (err == cudaSuccess) err = cudaStreamSynchronize(dst->compute_stream);
        if (err != cudaSuccess) {
            std::fprintf(stderr, "[V7-FAST][ERR] cross_gpu H2D dst=%d bytes=%zu failed: %s\n",
                         dst->gpu_idx, chunk, cudaGetErrorString(err));
            return -4;
        }
        off += chunk;
    }
    return 0;
}

// マルチ GPU パイプライン Spine 状態引継 (`src_handle` -> `dst_handle`):
//   1 ステップあたり GPU 境界回数だけ (例: 3 GPU Spine なら L31 / L62 の僅か 2 回) 呼ばれ、
//   `d_single_h_cur` / `d_single_prefix_sum` / `d_single_resi_stack[0..len-1]` / `d_aux_hidden` と
//   スカラー進行メタデータを次段 GPU へ引き継ぐ。同一ハンドルなら安全 no-op。
int32_t kimi_fast_single_handoff_state(void* src_handle, void* dst_handle) {
    if (!src_handle || !dst_handle) return -1;
    if (src_handle == dst_handle) return 0;

    auto* src = static_cast<KimiV7FastEngine*>(src_handle);
    auto* dst = static_cast<KimiV7FastEngine*>(dst_handle);
    const int32_t n_tok = src->single_step_n_tok;
    if (n_tok <= 0 || n_tok > kMaxStepTokens) return -1;
    if (!src->d_single_h_cur || !src->d_single_prefix_sum || !src->d_single_resi_stack) return -6;
    if (src->single_resi_stack_len < 0 || src->single_resi_stack_len > kSingleLoopMaxResiStackSlots) return -6;

    const int32_t alloc_rc = ensure_single_loop_buffers(dst);
    if (alloc_rc != 0) return alloc_rc;

    // 前段 GPU の最終層計算完了を保証してから GPU 間転送を行う
    if (cudaSetDevice(src->gpu_idx) != cudaSuccess) return -4;
    if (cudaStreamSynchronize(src->compute_stream) != cudaSuccess) return -4;

    const size_t h_bytes = static_cast<size_t>(n_tok) * kHiddenDim * sizeof(float);
    if (copy_cross_gpu_chunked_bytes(src, src->d_single_h_cur, dst, dst->d_single_h_cur, h_bytes) != 0) return -4;
    if (copy_cross_gpu_chunked_bytes(src, src->d_single_prefix_sum, dst, dst->d_single_prefix_sum, h_bytes) != 0) return -4;

    const size_t slot_stride_floats = static_cast<size_t>(kMaxStepTokens) * kHiddenDim;
    for (int32_t s = 0; s < src->single_resi_stack_len; ++s) {
        const float* s_src = src->d_single_resi_stack + static_cast<size_t>(s) * slot_stride_floats;
        float* s_dst       = dst->d_single_resi_stack + static_cast<size_t>(s) * slot_stride_floats;
        if (copy_cross_gpu_chunked_bytes(src, s_src, dst, s_dst, h_bytes) != 0) return -4;
    }

    if (src->d_aux_hidden != nullptr && dst->d_aux_hidden != nullptr) {
        const size_t aux_bytes =
            static_cast<size_t>(n_tok) * kKimiDsparkAuxLayerCount * kHiddenDim * sizeof(__half);
        if (copy_cross_gpu_chunked_bytes(src, src->d_aux_hidden, dst, dst->d_aux_hidden, aux_bytes) != 0) return -4;
    }

    dst->single_step_n_tok      = n_tok;
    dst->single_resi_stack_len  = src->single_resi_stack_len;
    dst->last_anchor_token_id   = src->last_anchor_token_id;
    dst->last_step_tokens       = n_tok;
    dst->aux_hidden_full_tokens = 0;
    dst->moe_cached_cur_ntok    = 0;
    dst->moe_cached_shared_ntok = 0;
    return 0;
}

// 最終段 Spine GPU の `d_aux_hidden` (`[n_tok, 5, 7168]` FP16) と L92 選択ページ表を
// 主 GPU (`self.fast`) へ同期し、既存の DFlash2 / DSpark 読出経路を無変更で維持する。
int32_t kimi_fast_single_sync_aux_to(void* src_handle, void* dst_handle) {
    if (!src_handle || !dst_handle) return -1;
    if (src_handle == dst_handle) return 0;

    auto* src = static_cast<KimiV7FastEngine*>(src_handle);
    auto* dst = static_cast<KimiV7FastEngine*>(dst_handle);
    const int32_t n_tok = src->single_step_n_tok;
    if (n_tok <= 0 || n_tok > kMaxStepTokens) return -1;

    if (cudaSetDevice(src->gpu_idx) != cudaSuccess) return -4;
    if (cudaStreamSynchronize(src->compute_stream) != cudaSuccess) return -4;

    if (src->d_aux_hidden != nullptr && dst->d_aux_hidden != nullptr) {
        const size_t aux_bytes =
            static_cast<size_t>(n_tok) * kKimiDsparkAuxLayerCount * kHiddenDim * sizeof(__half);
        if (copy_cross_gpu_chunked_bytes(src, src->d_aux_hidden, dst, dst->d_aux_hidden, aux_bytes) != 0) return -4;
    }

    dst->last_step_tokens       = n_tok;
    dst->last_anchor_token_id   = src->last_anchor_token_id;
    dst->aux_hidden_full_tokens = 0;
    dst->export_dsa_slot        = src->export_dsa_slot;
    dst->export_dsa_layer_idx   = src->export_dsa_layer_idx;
    if (src->cur_ctx_len > dst->cur_ctx_len) {
        dst->cur_ctx_len = src->cur_ctx_len;
    }
    if (src->export_dsa_slot >= 0 && src->export_dsa_slot < kNumDsaLayers) {
        dst->dsa_layer_ctx[src->export_dsa_slot] = src->dsa_layer_ctx[src->export_dsa_slot];
    }
    dst->n_selected_pages       = src->n_selected_pages;
    if (src->n_selected_pages > 0) {
        const int32_t n_cp = std::min(src->n_selected_pages, kKimiDsparkMaxSelectedPages);
        std::memcpy(dst->h_l92_top_page_ids, src->h_l92_top_page_ids, static_cast<size_t>(n_cp) * sizeof(int32_t));
        if (dst->d_l92_top_page_ids != nullptr) {
            if (cudaSetDevice(dst->gpu_idx) != cudaSuccess) return -4;
            if (cudaMemcpyAsync(dst->d_l92_top_page_ids, dst->h_l92_top_page_ids,
                                static_cast<size_t>(n_cp) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, dst->compute_stream) != cudaSuccess) {
                return -4;
            }
        }
    }
    return 0;
}

// ============================================================================
// DFlash2 / DSpark ドラフタ専用 GPU オンライン Softmax GQA Attention (オプトイン)
// 責務 (Responsibility):
//   - Python/CPU 側 `np.matmul` + `np.exp` (ctx=720 で ~341 ms/round) を GPU 上の
//     4-warp 協調オンライン Softmax カーネル (< 0.5 ms/round) へ完全置換する。
// 前提条件:
//   - `head_dim == kDsparkGqaHeadDim64` (64)、`n_q_heads % n_kv_heads == 0`。
//   - 各スレッドが 2 次元 (`lane`, `lane + 32`) のみをレジスタ保持し、4 ワープでキー方向を並列走査する。
// ============================================================================
constexpr int32_t kDsparkGqaHeadDim64       = 64;
constexpr int32_t kDsparkGqaWarpsPerBlock   = 4;
constexpr int32_t kDsparkGqaThreadsPerBlock = kDsparkGqaWarpsPerBlock * 32; // 128
constexpr int32_t kDsparkGqaMaxLayers       = 16;
constexpr int32_t kDsparkGqaMaxBlockTokens  = 64;
constexpr int32_t kDsparkGqaMaxQHeads       = 128;
constexpr int32_t kDsparkGqaMaxKvHeads      = 64;
constexpr float   kDsparkGqaNegInfSentinel  = -1.0e30f;

__global__ void kimi_dspark_gqa_attn_f32_kernel(
    const float* __restrict__ q_blk,       // [n_blk, n_q_heads, 64]
    const float* __restrict__ k_cache_l,   // [kv_cap, n_kv_heads, 64]
    const float* __restrict__ v_cache_l,   // [kv_cap, n_kv_heads, 64]
    const float* __restrict__ k_blk,       // [n_blk, n_kv_heads, 64]
    const float* __restrict__ v_blk,       // [n_blk, n_kv_heads, 64]
    float* __restrict__ out_blk,           // [n_blk, n_q_heads, 64]
    int32_t kv_start,
    int32_t n_ctx,
    int32_t n_blk,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t gqa_ratio,
    float   kq_scale,
    int32_t causal_in_block) {
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    const int32_t qh = static_cast<int32_t>(blockIdx.y);
    if (b >= n_blk || qh >= n_q_heads) return;

    const int32_t kvh = qh / gqa_ratio;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;

    const float* q_ptr = q_blk + (static_cast<size_t>(b) * n_q_heads + qh) * kDsparkGqaHeadDim64;
    const float q0 = q_ptr[lane];
    const float q1 = q_ptr[lane + 32];

    const int32_t seq_total = n_ctx + n_blk;
    float m_w = kDsparkGqaNegInfSentinel;
    float l_w = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;

    for (int32_t s = warp_id; s < seq_total; s += kDsparkGqaWarpsPerBlock) {
        const bool is_blk = (s >= n_ctx);
        if (causal_in_block != 0 && is_blk && (s - n_ctx) > b) {
            continue;
        }
        const float* k_ptr = nullptr;
        const float* v_ptr = nullptr;
        if (!is_blk) {
            const size_t off = (static_cast<size_t>(kv_start + s) * n_kv_heads + kvh) * kDsparkGqaHeadDim64;
            k_ptr = k_cache_l + off;
            v_ptr = v_cache_l + off;
        } else {
            const size_t off = (static_cast<size_t>(s - n_ctx) * n_kv_heads + kvh) * kDsparkGqaHeadDim64;
            k_ptr = k_blk + off;
            v_ptr = v_blk + off;
        }

        float dot = fmaf(q0, k_ptr[lane], q1 * k_ptr[lane + 32]);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, offset);
        }
        const float score = dot * kq_scale;

        if (l_w <= 0.0f) {
            m_w = score;
            l_w = 1.0f;
            o0 = v_ptr[lane];
            o1 = v_ptr[lane + 32];
        } else {
            const float m_new = fmaxf(m_w, score);
            const float alpha = expf(m_w - m_new);
            const float p = expf(score - m_new);
            o0 = fmaf(o0, alpha, p * v_ptr[lane]);
            o1 = fmaf(o1, alpha, p * v_ptr[lane + 32]);
            l_w = fmaf(l_w, alpha, p);
            m_w = m_new;
        }
    }

    __shared__ float s_m[kDsparkGqaWarpsPerBlock];
    __shared__ float s_l[kDsparkGqaWarpsPerBlock];
    __shared__ float s_o[kDsparkGqaWarpsPerBlock][kDsparkGqaHeadDim64];
    if (lane == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    s_o[warp_id][lane] = o0;
    s_o[warp_id][lane + 32] = o1;
    __syncthreads();

    if (warp_id == 0) {
        float m_all = kDsparkGqaNegInfSentinel;
        #pragma unroll
        for (int w = 0; w < kDsparkGqaWarpsPerBlock; ++w) {
            if (s_l[w] > 0.0f) {
                m_all = fmaxf(m_all, s_m[w]);
            }
        }
        float l_all = 0.0f;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < kDsparkGqaWarpsPerBlock; ++w) {
            if (s_l[w] > 0.0f) {
                const float scale = expf(s_m[w] - m_all);
                l_all = fmaf(s_l[w], scale, l_all);
                acc0 = fmaf(s_o[w][lane], scale, acc0);
                acc1 = fmaf(s_o[w][lane + 32], scale, acc1);
            }
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        float* o_ptr = out_blk + (static_cast<size_t>(b) * n_q_heads + qh) * kDsparkGqaHeadDim64;
        o_ptr[lane] = acc0 * inv_l;
        o_ptr[lane + 32] = acc1 * inv_l;
    }
}

static int32_t ensure_dspark_kv_gpu_buffers(
    KimiV7FastEngine* eng,
    int32_t n_layers,
    int32_t min_cap,
    int32_t n_kv_heads,
    int32_t head_dim) {
    if (!eng || n_layers <= 0 || n_layers > kDsparkGqaMaxLayers ||
        min_cap <= 0 || n_kv_heads <= 0 || n_kv_heads > kDsparkGqaMaxKvHeads ||
        head_dim != kDsparkGqaHeadDim64) {
        return -1;
    }
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    const bool shape_changed =
        (eng->d_dspark_k == nullptr || eng->d_dspark_v == nullptr ||
         eng->dspark_kv_layers != n_layers ||
         eng->dspark_kv_heads != n_kv_heads ||
         eng->dspark_head_dim != head_dim);
    if (!shape_changed && min_cap <= eng->dspark_kv_cap) {
        return 0;
    }

    int32_t new_cap = (eng->dspark_kv_cap > 0 && !shape_changed) ? eng->dspark_kv_cap : 1024;
    while (new_cap < min_cap) {
        new_cap *= 2;
    }
    const size_t layer_elems_new = static_cast<size_t>(new_cap) * static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim);
    const size_t total_bytes_new = static_cast<size_t>(n_layers) * layer_elems_new * sizeof(float);

    float* new_k = nullptr;
    float* new_v = nullptr;
    if (cudaMalloc(&new_k, total_bytes_new) != cudaSuccess ||
        cudaMalloc(&new_v, total_bytes_new) != cudaSuccess) {
        if (new_k) cudaFree(new_k);
        if (new_v) cudaFree(new_v);
        return -3;
    }

    if (!shape_changed && eng->d_dspark_k != nullptr && eng->d_dspark_v != nullptr && eng->dspark_kv_cap > 0) {
        const size_t layer_elems_old =
            static_cast<size_t>(eng->dspark_kv_cap) * static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim);
        const size_t copy_bytes = layer_elems_old * sizeof(float);
        for (int32_t l = 0; l < n_layers; ++l) {
            if (cudaMemcpyAsync(new_k + static_cast<size_t>(l) * layer_elems_new,
                                eng->d_dspark_k + static_cast<size_t>(l) * layer_elems_old,
                                copy_bytes, cudaMemcpyDeviceToDevice, eng->compute_stream) != cudaSuccess ||
                cudaMemcpyAsync(new_v + static_cast<size_t>(l) * layer_elems_new,
                                eng->d_dspark_v + static_cast<size_t>(l) * layer_elems_old,
                                copy_bytes, cudaMemcpyDeviceToDevice, eng->compute_stream) != cudaSuccess) {
                cudaFree(new_k);
                cudaFree(new_v);
                return -4;
            }
        }
        if (cudaStreamSynchronize(eng->compute_stream) != cudaSuccess) {
            cudaFree(new_k);
            cudaFree(new_v);
            return -4;
        }
    }

    if (eng->d_dspark_k) cudaFree(eng->d_dspark_k);
    if (eng->d_dspark_v) cudaFree(eng->d_dspark_v);
    eng->d_dspark_k = new_k;
    eng->d_dspark_v = new_v;
    eng->dspark_kv_layers = n_layers;
    eng->dspark_kv_cap = new_cap;
    eng->dspark_kv_heads = n_kv_heads;
    eng->dspark_head_dim = head_dim;
    return 0;
}

static int32_t ensure_dspark_scratch_gpu_buffers(
    KimiV7FastEngine* eng,
    int32_t n_blk,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim) {
    if (n_blk <= 0 || n_blk > kDsparkGqaMaxBlockTokens ||
        n_q_heads <= 0 || n_q_heads > kDsparkGqaMaxQHeads ||
        n_kv_heads <= 0 || n_kv_heads > kDsparkGqaMaxKvHeads ||
        head_dim != kDsparkGqaHeadDim64) {
        return -1;
    }
    if (eng->d_dspark_q != nullptr &&
        eng->d_dspark_k_blk != nullptr &&
        eng->d_dspark_v_blk != nullptr &&
        eng->d_dspark_out != nullptr &&
        n_blk <= eng->dspark_max_blk &&
        n_q_heads <= eng->dspark_max_q_heads &&
        n_kv_heads <= eng->dspark_kv_heads) {
        return 0;
    }
    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;

    const int32_t alloc_blk = std::max(n_blk, std::max(eng->dspark_max_blk, 16));
    const int32_t alloc_qh  = std::max(n_q_heads, eng->dspark_max_q_heads);
    const size_t q_bytes  = static_cast<size_t>(alloc_blk) * static_cast<size_t>(alloc_qh) * head_dim * sizeof(float);
    const size_t kv_bytes = static_cast<size_t>(alloc_blk) * static_cast<size_t>(n_kv_heads) * head_dim * sizeof(float);

    float* nq = nullptr;
    float* nk = nullptr;
    float* nv = nullptr;
    float* no = nullptr;
    if (cudaMalloc(&nq, q_bytes) != cudaSuccess ||
        cudaMalloc(&nk, kv_bytes) != cudaSuccess ||
        cudaMalloc(&nv, kv_bytes) != cudaSuccess ||
        cudaMalloc(&no, q_bytes) != cudaSuccess) {
        if (nq) cudaFree(nq);
        if (nk) cudaFree(nk);
        if (nv) cudaFree(nv);
        if (no) cudaFree(no);
        return -3;
    }
    if (eng->d_dspark_q)     cudaFree(eng->d_dspark_q);
    if (eng->d_dspark_k_blk) cudaFree(eng->d_dspark_k_blk);
    if (eng->d_dspark_v_blk) cudaFree(eng->d_dspark_v_blk);
    if (eng->d_dspark_out)   cudaFree(eng->d_dspark_out);
    eng->d_dspark_q = nq;
    eng->d_dspark_k_blk = nk;
    eng->d_dspark_v_blk = nv;
    eng->d_dspark_out = no;
    eng->dspark_max_blk = alloc_blk;
    eng->dspark_max_q_heads = alloc_qh;
    return 0;
}

int32_t kimi_fast_dspark_kv_write(
    void* handle,
    int32_t layer_idx,
    int32_t pos_slot_start,
    int32_t n_tok,
    int32_t n_layers,
    int32_t min_ctx_cap,
    int32_t n_kv_heads,
    int32_t head_dim,
    const float* h_k,
    const float* h_v) {
    if (!handle || !h_k || !h_v || layer_idx < 0 || layer_idx >= n_layers ||
        pos_slot_start < 0 || n_tok <= 0) {
        return -1;
    }
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    const int32_t req_cap = std::max(min_ctx_cap, pos_slot_start + n_tok);
    const int32_t rc = ensure_dspark_kv_gpu_buffers(eng, n_layers, req_cap, n_kv_heads, head_dim);
    if (rc != 0) return rc;

    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;
    const size_t layer_stride =
        static_cast<size_t>(eng->dspark_kv_cap) * static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim);
    const size_t slot_off =
        static_cast<size_t>(pos_slot_start) * static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim);
    const size_t copy_bytes =
        static_cast<size_t>(n_tok) * static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim) * sizeof(float);

    const size_t dst_off = static_cast<size_t>(layer_idx) * layer_stride + slot_off;
    if (cudaMemcpyAsync(eng->d_dspark_k + dst_off, h_k, copy_bytes, cudaMemcpyHostToDevice, eng->compute_stream) != cudaSuccess ||
        cudaMemcpyAsync(eng->d_dspark_v + dst_off, h_v, copy_bytes, cudaMemcpyHostToDevice, eng->compute_stream) != cudaSuccess ||
        cudaStreamSynchronize(eng->compute_stream) != cudaSuccess) {
        return -4;
    }
    return 0;
}

int32_t kimi_fast_dspark_gqa_attn(
    void* handle,
    int32_t layer_idx,
    const float* h_q,
    const float* h_k_blk,
    const float* h_v_blk,
    int32_t kv_start,
    int32_t n_ctx,
    int32_t n_blk,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    float   kq_scale,
    int32_t causal_in_block,
    float* h_out) {
    if (!handle || !h_q || !h_k_blk || !h_v_blk || !h_out ||
        layer_idx < 0 || kv_start < 0 || n_ctx < 0 || n_blk <= 0 ||
        n_q_heads <= 0 || n_kv_heads <= 0 || (n_q_heads % n_kv_heads) != 0 ||
        head_dim != kDsparkGqaHeadDim64) {
        return -1;
    }
    auto* eng = static_cast<KimiV7FastEngine*>(handle);
    if (n_ctx > 0) {
        if (!eng->d_dspark_k || !eng->d_dspark_v ||
            layer_idx >= eng->dspark_kv_layers ||
            kv_start + n_ctx > eng->dspark_kv_cap ||
            n_kv_heads != eng->dspark_kv_heads) {
            return -5;
        }
    }
    const int32_t s_rc = ensure_dspark_scratch_gpu_buffers(eng, n_blk, n_q_heads, n_kv_heads, head_dim);
    if (s_rc != 0) return s_rc;

    if (cudaSetDevice(eng->gpu_idx) != cudaSuccess) return -4;
    const size_t q_bytes  = static_cast<size_t>(n_blk) * static_cast<size_t>(n_q_heads) * head_dim * sizeof(float);
    const size_t kv_bytes = static_cast<size_t>(n_blk) * static_cast<size_t>(n_kv_heads) * head_dim * sizeof(float);
    if (cudaMemcpyAsync(eng->d_dspark_q, h_q, q_bytes, cudaMemcpyHostToDevice, eng->compute_stream) != cudaSuccess ||
        cudaMemcpyAsync(eng->d_dspark_k_blk, h_k_blk, kv_bytes, cudaMemcpyHostToDevice, eng->compute_stream) != cudaSuccess ||
        cudaMemcpyAsync(eng->d_dspark_v_blk, h_v_blk, kv_bytes, cudaMemcpyHostToDevice, eng->compute_stream) != cudaSuccess) {
        return -4;
    }

    const size_t layer_stride =
        (eng->d_dspark_k != nullptr)
            ? (static_cast<size_t>(eng->dspark_kv_cap) * static_cast<size_t>(n_kv_heads) * head_dim)
            : 0u;
    const float* k_cache_l = (eng->d_dspark_k != nullptr) ? (eng->d_dspark_k + static_cast<size_t>(layer_idx) * layer_stride) : nullptr;
    const float* v_cache_l = (eng->d_dspark_v != nullptr) ? (eng->d_dspark_v + static_cast<size_t>(layer_idx) * layer_stride) : nullptr;

    kimi_dspark_gqa_attn_f32_kernel<<<
        dim3(static_cast<unsigned int>(n_blk), static_cast<unsigned int>(n_q_heads)),
        kDsparkGqaThreadsPerBlock, 0, eng->compute_stream>>>(
        eng->d_dspark_q,
        k_cache_l,
        v_cache_l,
        eng->d_dspark_k_blk,
        eng->d_dspark_v_blk,
        eng->d_dspark_out,
        kv_start,
        n_ctx,
        n_blk,
        n_q_heads,
        n_kv_heads,
        n_q_heads / n_kv_heads,
        kq_scale,
        causal_in_block);

    if (cudaMemcpyAsync(h_out, eng->d_dspark_out, q_bytes, cudaMemcpyDeviceToHost, eng->compute_stream) != cudaSuccess ||
        cudaStreamSynchronize(eng->compute_stream) != cudaSuccess) {
        return -4;
    }
    return 0;
}

}  // extern "C"
