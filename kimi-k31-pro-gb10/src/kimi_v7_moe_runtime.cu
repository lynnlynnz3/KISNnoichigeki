// ============================================================================
// KISNnoichigeki V7 — Streaming GPU 4 Hybrid H64-SQ2 + Top-M Nested H64-SQ4
// MoE Runtime Shared Library (`libkimi_v7_moe.so`, C ABI)
// ============================================================================
// 責務 (Responsibility):
//   - Python 推論ランナー (`kimi_v7_fast_proto.py` / `kimi_v7_inference_proto.py`) から
//     `ctypes` 経由で呼び出される単一 MoE 層ストリーミング実行エンジンを提供する:
//       1) `kimi_v7_moe_create` / `kimi_v7_moe_create_ex` / `kimi_v7_moe_destroy`:
//          指定 GPU 上に再利用可能なストリーミング作業バッファと永続 read-only `fd`
//          キャッシュを確保・解放する。`kimi_v7_moe_create_ex` はホスト側ピン留めステージング
//          容量 (`max_batch_slots`, `max_fine_staging`) と安全空き VRAM 下限 (`min_free_mib`)
//          を明示設定でき、8〜10 GPU 構成のホスト RAM 消費を ~2.6 GiB へ抑制する。
//       1B) `kimi_v7_moe_init_expert_lru_cache` / `kimi_v7_moe_get_lru_stats` /
//          `kimi_v7_moe_set_min_free_mib`:
//          スキャン耐性付き頻度保護 VRAM Hot-Expert キャッシュ (`d_sq2_cache` + `d_fine_cache`) を
//          オプトイン確保する (`-1` 指定時は残余空き VRAM から 80% SQ2 / 20% Fine で自動割当)。
//          各キャッシュを [0..hot_cap-1] (頻度保護 Hot Zone) と [hot_cap..cap-1] (Scratch Tail)
//          に分離し、92 層巡回時の Belady スキャンスラッシングを防止する。
//          既存 SQ2/SQ4 カーネルの間接スロット表 (`slot_ids`, `fine_slot_idx`) を無改変で
//          再利用するため、非キャッシュ実行と 100% ビット一致のまま NVMe pread / PCIe H2D を削減する。
//       2) `kimi_v7_moe_forward_layer`:
//          バッチ内全トークン (`T <= 16`) のアクティブ Top-16 エキスパートを
//          1 パス Batch-Union で重複排除・ファイルオフセット昇順ソートし、永続 `fd`
//          経由の OpenMP 並列 `pread` で `layer_LL_h64sq2.bin` (Base 2-bit) を読込後、
//          GPU 4 上で以下を融合実行する:
//            - Input 64-pt FWHT -> SQ2 Gate+Up+Score (`s_byte_lut[256]`)
//            - Shared-Memory 4-Pass Parallel Radix Top-M + Fused Zero-Mask
//            - Coalesced 64-Neuron Tail W2 + Fused Output FWHT
//            - 選出された Top-M `(expert, neuron)` ペアをバッチ全体で重複排除し、
//              ファイルオフセット昇順でユニーク分のみ `layer_LL_h64sq4_fine.bin` から
//              並列 `pread` 収集・コンパクト H2D 転送して Nested H64-SQ4 高精度置換加算
//       3) `kimi_v7_moe_set_store_root` / `kimi_v7_moe_prefetch_hint`:
//          Speculative Router / Neuron Prefetch (V7 MoE Prefetch ABI 合意 ABI)
//          向けに、次ステップ予測エキスパート・ニューロン範囲を完全非ブロッキング
//          (`posix_fadvise(POSIX_FADV_WILLNEED)`) で OS ページキャッシュへ先読み通知する。
//       4) `kimi_v7_moe_forward_exact_nvfp4_arrays`:
//          実精度比較用 (A/B 監査): 元 safetensors シャードから指定 Top-16
//          エキスパートの全 3,072 ニューロン Exact NVFP4 出力を CPU OpenMP で厳密計算する。
//
// ここでは扱わないこと (Out of Scope):
//   - Attention (KDA/DSA)、AttnRes、Latent 射影、Shared Expert、LM Head (`libkimi_v7_fast_engine.so` 等が担当)。
//   - 複数 GPU 分散やネットワーク RPC。
// ============================================================================

#include "kimi_v7_dspark_export.h"
#include "kimi_v7_moe_shared_fd.h"
#include "kimi_v7_nvfp4_format.h"
#include "kimi_v7_rdma_client.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
// FP16 WMMA Tensor Core (`nvcuda::wmma`, sm_70+ / sm_86 3090 / sm_121a GB10):
//   - 実 nvcc ビルド (`__CUDACC__`) および Gate-1 WMMA 型監査 (`-DKIMI_TEST_STUB_WMMA`) で有効化。
//   - 旧スタブ検査 (`test_kimi_nozo_cpu.py`) 等では自動的に Wave V4 高速 SIMT 経路へフォールバック。
#if defined(__CUDACC__) || defined(KIMI_TEST_STUB_WMMA)
#include <mma.h>
#define KIMI_HAS_WMMA 1
#else
#define KIMI_HAS_WMMA 0
#endif
#include <fcntl.h>
#include <omp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// `m_active == 0` 集約ディスパッチ用メタデータ + 1-DMA ピン留め H2D パック (~229 KiB):
// CUDA `__global__` 引数および `cudaMalloc<T>` の外部リンケージ要件を満たすため無名名前空間外へ配置する。
static constexpr int32_t kLatentDim             = 3584;
static constexpr int32_t kMaxRuntimeTokens      = 16;
static constexpr int32_t kMaxRuntimeK           = 16;
static constexpr int32_t kMaxGroupedActivePairs = kMaxRuntimeTokens * kMaxRuntimeK;  // 256
static constexpr int32_t kMaxGroupedUniqueExps  = kMaxGroupedActivePairs;            // 256

struct Sq2GroupedDispatchMeta {
    int32_t exp_vram_slot[kMaxGroupedUniqueExps];         // [n_unique] -> d_sq2 / d_sq2_cache スロット
    int32_t exp_pair_off[kMaxGroupedUniqueExps + 1];      // [n_unique + 1] CSR オフセット
    int32_t grouped_tok[kMaxGroupedActivePairs];          // [n_active_pairs] トークン添字 0..T-1
    float   grouped_rw[kMaxGroupedActivePairs];           // [n_active_pairs] ルーティング重み
    int32_t pair_to_grouped_rank[kMaxGroupedActivePairs]; // [T * K] -> 集約順位 0..P-1 (<0 は非担当)
};

// `meta` を先頭、`x_lat` を 256 B 整列で後続配置することで、任意の `n_tokens` (`1..16`) に対し
// `offsetof(Sq2FastH2DPack, x_lat) + n_tokens * 3584 * 4 B` を 1 回のピン留め非同期 H2D DMA で転送する。
struct alignas(256) Sq2FastH2DPack {
    Sq2GroupedDispatchMeta meta;
    alignas(256) float x_lat[kMaxRuntimeTokens * kLatentDim];
};

namespace {

constexpr int32_t  kNumLayersTotal            = 93;
constexpr int32_t  kNumExpertsTotal           = 896;
constexpr int32_t  kFfnNeurons                = 3072;
constexpr int32_t  kHadamardBlockElems        = 64;
constexpr int32_t  kHadamardBlocksPerVec      = kLatentDim / kHadamardBlockElems;   // 56
constexpr int32_t  kPaddedBlockFloat4s        = (kHadamardBlockElems / 4) + 1;      // 17
constexpr size_t   kHeaderBytes               = 64;
constexpr size_t   kSq2BlockCodeBytes         = kHadamardBlockElems / 4;            // 16 B
constexpr size_t   kSq2VecCodeBytes           = kHadamardBlocksPerVec * kSq2BlockCodeBytes; // 896 B
constexpr size_t   kSq2VecScaleBytes          = kHadamardBlocksPerVec * sizeof(uint16_t);   // 112 B
constexpr size_t   kSq2VecTotalBytes          = kSq2VecCodeBytes + kSq2VecScaleBytes;       // 1,008 B
constexpr size_t   kSq2W13NeuronBytes         = 2 * kSq2VecTotalBytes;                      // 2,016 B
constexpr size_t   kSq2W2ColNormExpertBytes   = static_cast<size_t>(kFfnNeurons) * sizeof(uint16_t);
constexpr size_t   kSq2W13ExpertBytes         = static_cast<size_t>(kFfnNeurons) * kSq2W13NeuronBytes;
constexpr size_t   kSq2W2BlockCodesBytes      = static_cast<size_t>(kFfnNeurons) * kSq2BlockCodeBytes;
constexpr size_t   kSq2W2BlockScalesBytes     = static_cast<size_t>(kFfnNeurons) * sizeof(uint16_t);
constexpr size_t   kSq2W2BlockStrideBytes     = kSq2W2BlockCodesBytes + kSq2W2BlockScalesBytes;
constexpr size_t   kSq2W2ExpertBytes          = kHadamardBlocksPerVec * kSq2W2BlockStrideBytes;
constexpr size_t   kSq2ExpertStrideBytes      = kSq2W2ColNormExpertBytes + kSq2W13ExpertBytes + kSq2W2ExpertBytes;
constexpr size_t   kFineNeuronRecordBytes     = 3 * kSq2VecCodeBytes;               // 2,688 B
constexpr size_t   kFineExpertStrideBytes     = static_cast<size_t>(kFfnNeurons) * kFineNeuronRecordBytes;

constexpr int32_t  kMaxRuntimeTopM            = 512;
// T=8 (最大 128 unique) および Adaptive Tree B=16 拡張 (最大 192 unique) まで同一 ABI で許容
constexpr int32_t  kMinBatchStagingSlots      = 16;
constexpr int32_t  kMaxUniqueSlots            = 192;
// ユニーク Fine ステージングバッファ上限・下限 (1 レコード = 2,688 B)
//   - 既定 65,536 レコード (= 168 MiB) で T=8/M=512 と T=16/M=256 の両方を 1-pass 収容
//   - 8〜10 GPU スリム構成時は 16,384 レコード (= 42 MiB/GPU) へ縮小可能
constexpr int32_t  kMinFineStagingRecords     = 1024;
constexpr int32_t  kDefaultMaxFineRecords     = 8 * kMaxRuntimeK * kMaxRuntimeTopM; // 65,536
constexpr size_t   kMaxFineSlotIndices        = static_cast<size_t>(kMaxRuntimeTokens) * kMaxRuntimeK * kMaxRuntimeTopM;
constexpr int32_t  kMaxFineStagingRecords     = static_cast<int32_t>(kMaxFineSlotIndices); // 131,072
// VRAM Hot-Expert LRU キャッシュ定数（単位付き）
constexpr size_t   kBytesPerMiB               = 1024ULL * 1024ULL;
constexpr size_t   kLruAutoSq2SharePercent    = 80u;  // 自動割当時の SQ2 比率 (80%)
constexpr size_t   kLruAutoPercentDenom       = 100u;
// モデル全 92 MoE 層 × 896 エキスパート = 82,432 が理論最大 (単一 GPU でこれ以上は不要)
constexpr int32_t  kMaxLruSq2Experts          = (kNumLayersTotal - 1) * kNumExpertsTotal; // 82,432
// 単一 GPU あたり Fine LRU 上限: 1,048,576 ニューロン (~2.625 GiB VRAM, ホスト側索引 ~72 MiB)
constexpr int32_t  kMaxLruFineNeurons         = 1048576;
// スキャン耐性頻度保護キャッシュ定数 (Belady 92 層巡回スラッシング防止)
//   - 16 ラウンド (92 層 × 16 = 1,472 層呼出) ごとに頻度を半減し長期話題変化へ追従
constexpr uint16_t kSq2FreqMaxCount           = 65535u;
constexpr uint8_t  kFineFreqMaxCount          = 255u;
constexpr uint64_t kCacheFreqAgingLayerCalls  = static_cast<uint64_t>(kNumLayersTotal - 1) * 16ULL; // 1,472 calls
constexpr size_t   kFineFreqSketchBuckets     = 1ULL << 20;  // 1,048,576 バケット (1.0 MiB/GPU)
constexpr int32_t  kFineClockProbeSteps       = 16;          // O(1) 上界プローブ幅 (<50 ns)
// Fine ミス 1-DMA + GPU Scatter カーネル定数 (2,688 B = 168 × uint4 16 B 整列保証)
static_assert(kFineNeuronRecordBytes % sizeof(uint4) == 0u,
              "kFineNeuronRecordBytes must be 16-byte aligned for uint4 scatter");
constexpr size_t   kFineRecordUint4Count      = kFineNeuronRecordBytes / sizeof(uint4); // 168
constexpr int32_t  kFineScatterBlockThreads   = 128;
// 同期非ブロッキング Chunked SQ2 pread || Async H2D DMA チャンク幅 (8 experts = ~71 MiB / チャンク)
constexpr int32_t  kSq2PipeChunkExperts       = 8;
// 冷 NVMe RAID-0 (512 KiB stripe) 向け Fine (e, u) ギャップ結合スパン pread 定数
// 同一エキスパート内でギャップ <= 12 ニューロン (32 KiB) なら最大 128 ニューロン (344 KiB) を
// 1 回の連続 pread へ結合し、60,000 回級のランダム 4 KiB IOPS を ~10〜20 分の 1 へ圧縮する。
// 選択済み (e, u) レコードのみ正確に抽出するため数値は 100% ビット一致。
constexpr size_t   kFineCoalesceMaxGapNeurons  = 12;
constexpr size_t   kFineCoalesceMaxSpanNeurons = 128;
// 1 ブリッジあたり最小 Fine pread スレッド数 (8 GPU 並列時に合計 24〜32 スレッドへ収め NVMe 過飽和を防止)
constexpr int32_t  kFineIoMinThreadsPerBridge  = 3;
// C++ OpenMP 一括マルチ GPU ファンアウトの上限 GPU 基数および出力累算タイル定数 [要素数]
constexpr int32_t  kMaxMultiGpuFanoutDevices   = 16;
constexpr int32_t  kMultiGpuAccumTileElems     = 512;  // 512 * 8 B = 4 KiB (L1d 常駐 + 連続 SIMD 累算)
constexpr int32_t  kMultiGpuAccumOmpMinElems   = 8192;
// `m_active == 0` 専用ユニークエキスパート集約 SQ2-Only カーネル定数 (Wave V7.3):
//   - `max_g <= 1` (`sm_major == 7`): Wave V5 専用 `t1` SIMT (SMEM 4 KiB・260.8 GB/s @ sm_70) を保持
//   - `max_g <= 1` (`sm_major != 7`, GB10 `sm_121a` / RTX 3090 `sm_86` 等):
//     専用 0-SMEM・0-バリア・1 ニューロン/warp `t1_nosmem` SIMT (`tile<1>` のみ実体化・`maxrregcount=64` 強制スピル排除)
//     -> GB10 `sm_121a` で `t1` のローカルメモリスピル劣化 (`4.364 ms`) を解消し Wave V4 実測水準 (`<= 0.429 ms / >= 173 GB/s`) へ回復
//   - `max_g >= 2` (`sm_major >= 7`, WMMA 有効): FP16 WMMA 16x16x16 Tensor Core で `G=2..16` を重み 1 パスで一括演算
//   - `max_g >= 2` (`sm_major < 7` / 非 WMMA ビルド): Wave V4 高速 SIMT フォールバック (SMEM 0 B Gate+Up + 128-neuron W2)
constexpr int32_t  kSq2SimtGateUpNeuronsPerCta = 8;                                 // V4/V7.3 SIMT: 8 warps x 1 neuron (SMEM 0 B)
constexpr int32_t  kSq2Sm70SmMajor             = 7;                                 // Volta (Volta `sm_70`) アーキテクチャ識別子
constexpr int32_t  kSq2WmmaMinSmMajor          = 7;                                 // FP16 WMMA 16x16x16 最小アーキテクチャ (`sm_70+`)
constexpr int32_t  kSq2SimtGateUpMaxTile       = 8;                                 // V4 SIMT: 8/4/2/1 タイル分割
constexpr int32_t  kSq2T1GateUpNeuronsPerWarp  = 2;                                 // V5 t1: 1 warp = 2 ニューロン (x_rot 16x 再利用)
constexpr int32_t  kSq2T1GateUpNeuronsPerCta   = 8 * kSq2T1GateUpNeuronsPerWarp;    // 16 (3072 / 16 = 192 exact)
constexpr int32_t  kSq2W2TileNeurons           = 128;                               // 128 ニューロン = 128 x uint4 (2 KiB) 一括 LDG.128
constexpr int32_t  kSq2W2SimtMaxTile           = 4;                                 // SIMT W2 タイル上限 (4/2/1・スピル 0)
constexpr int32_t  kSq2W2Split4UniqueThreshold = 4;                                 // n_unique <= 4 時は 4 分割 (768/split) で sm_70 (80 SM) 飽和
constexpr int32_t  kSq2W2Split2UniqueThreshold = 12;                                // n_unique < 12 時は 2 分割 (1536/split)
constexpr int32_t  kSq2W2QuadNeuronSplits      = 4;
constexpr int32_t  kSq2W2DualNeuronSplits      = 2;
static_assert(kFfnNeurons % kSq2SimtGateUpNeuronsPerCta == 0,
              "kFfnNeurons must be divisible by kSq2SimtGateUpNeuronsPerCta");
static_assert(kFfnNeurons % kSq2T1GateUpNeuronsPerCta == 0,
              "kFfnNeurons must be divisible by kSq2T1GateUpNeuronsPerCta");
static_assert(kFfnNeurons % (kSq2W2TileNeurons * kSq2W2QuadNeuronSplits) == 0,
              "kFfnNeurons must be divisible by kSq2W2TileNeurons * 4");
#if KIMI_HAS_WMMA
constexpr int32_t  kSq2WmmaTileM               = 16;                                // 16-row WMMA タイル (G=2..16 を 1 パス収容)
constexpr int32_t  kSq2WmmaTileN               = 16;
constexpr int32_t  kSq2WmmaTileK               = 16;
constexpr int32_t  kSq2GateUpWmmaNeuronsPerCta = 32;                                // 3072 / 32 = 96 CTAs/expert (4 warps: 2 Gate + 2 Up)
constexpr int32_t  kSq2GateUpWmmaBlocksPerIter = 2;                                 // 2 Hadamard blocks = 128 K-elems/iter (28 iters, 32 B/neuron L2 sector)
constexpr int32_t  kSq2WmmaSmemRowStride       = kHadamardBlockElems + 8;           // 72 __half (144 B = 16 B 整列・バンク競合ゼロ)
constexpr int32_t  kSq2WmmaBlk1BankShift       = 16;                                // Block 1 開始位置 +16 __half (+8 banks) で 8-thread STS.128 完全無競合
constexpr int32_t  kSq2W2WmmaTileNeurons       = 64;                                // 64 ニューロン = 4 WMMA K-steps (1024 B 一括 LDG.64)
static_assert(kFfnNeurons % kSq2GateUpWmmaNeuronsPerCta == 0,
              "kFfnNeurons must be divisible by kSq2GateUpWmmaNeuronsPerCta");
static_assert(kHadamardBlocksPerVec % kSq2GateUpWmmaBlocksPerIter == 0,
              "kHadamardBlocksPerVec must be divisible by kSq2GateUpWmmaBlocksPerIter");
static_assert(kFfnNeurons % (kSq2W2WmmaTileNeurons * kSq2W2QuadNeuronSplits) == 0,
              "kFfnNeurons must be divisible by kSq2W2WmmaTileNeurons * 4");
static_assert((kSq2WmmaSmemRowStride * sizeof(__half)) % 16u == 0u,
              "kSq2WmmaSmemRowStride must be 16-byte aligned for WMMA and STS.128");
#endif
#ifdef __CUDACC__
#define KIMI_LAUNCH_BOUNDS(max_t, min_b) __launch_bounds__(max_t, min_b)
#else
#define KIMI_LAUNCH_BOUNDS(max_t, min_b)
#endif
// 非同期 posix_fadvise 先読みチャンク幅 (2 experts = ~18 MiB で即座キャンセル <1 ms を維持)
constexpr size_t   kSq2FadviseMaxChunkExperts  = 2;
constexpr int32_t  kWdownExpertSplits          = 8;

constexpr float    kSituBetaGate              = 4.0f;
constexpr float    kSituInvBetaGate           = 1.0f / kSituBetaGate;
constexpr float    kSituBetaUp                = 25.0f;
constexpr float    kSituInvBetaUp             = 1.0f / kSituBetaUp;

__constant__ float c_nested_sq4_levels[16] = {
    -2.65970f, -1.98157f, -1.51860f, -1.14502f,
    -0.84483f, -0.59098f, -0.34985f, -0.11598f,
     0.11598f,  0.34985f,  0.59098f,  0.84483f,
     1.14502f,  1.51860f,  1.98157f,  2.65970f,
};

static inline double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

__host__ __device__ static inline float eval_situ_glu(float g, float u) {
    const float sig_g = 1.0f / (1.0f + expf(-fminf(fmaxf(g, -40.0f), 40.0f)));
    const float g_act = (kSituBetaGate * tanhf(g * kSituInvBetaGate)) * sig_g;
    const float u_act = kSituBetaUp * tanhf(u * kSituInvBetaUp);
    return g_act * u_act;
}

__device__ __forceinline__ float decode_sq2_fast(uint32_t c) {
    const float mag = ((c ^ (c >> 1)) & 1u) ? 0.4527800f : 1.5104176f;
    return (c & 2u) ? mag : -mag;
}

// ---- GPU Kernels (kimi_v7_hybrid_h64_exact_lab.cu で CPU vs GPU cos=1.0000000000 検証済み) ----
__global__ void rt_fwht64_input_kernel(const float* __restrict__ x_in, float* __restrict__ x_rot) {
    const int blk = blockIdx.x;
    const int tok = blockIdx.y;
    const int lane = threadIdx.x;
    const size_t base = static_cast<size_t>(tok) * kLatentDim + static_cast<size_t>(blk) * kHadamardBlockElems;
    float a = x_in[base + lane];
    float b = x_in[base + lane + 32];
    #pragma unroll
    for (int len = 1; len < 32; len <<= 1) {
        const float ap = __shfl_xor_sync(0xFFFFFFFFu, a, len);
        const float bp = __shfl_xor_sync(0xFFFFFFFFu, b, len);
        const bool upper = (lane & len) != 0;
        a = upper ? (ap - a) : (a + ap);
        b = upper ? (bp - b) : (b + bp);
    }
    x_rot[base + lane]      = (a + b) * 0.125f;
    x_rot[base + lane + 32] = (a - b) * 0.125f;
}

__global__ void rt_sq2_gate_up_score_kernel(
    const uint8_t* __restrict__ sq2_slots,   // [n_unique, kSq2ExpertStrideBytes]
    const float* __restrict__ x_rot,         // [T, 3584]
    const int32_t* __restrict__ slot_ids,    // [T, K] (local compact index 0..n_unique-1)
    float* __restrict__ act_sq2_out,         // [T, K, 3072]
    float* __restrict__ score_out,           // [T, K, 3072]
    int32_t k_active) {
    __shared__ float4 s_x4[kHadamardBlocksPerVec][kPaddedBlockFloat4s];
    __shared__ float4 s_byte_lut[256];
    const int tok = blockIdx.z;
    const float4* x4_src = reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(tok) * kLatentDim);
    for (int i = threadIdx.x; i < kLatentDim / 4; i += blockDim.x) {
        s_x4[i >> 4][i & 15] = x4_src[i];
    }
    {
        const uint32_t b = static_cast<uint32_t>(threadIdx.x);
        s_byte_lut[b] = make_float4(
            decode_sq2_fast((b >> 0) & 3u), decode_sq2_fast((b >> 2) & 3u),
            decode_sq2_fast((b >> 4) & 3u), decode_sq2_fast((b >> 6) & 3u));
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int u = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (u >= kFfnNeurons) return;

    const int slot = blockIdx.y;
    const int pair_idx = tok * k_active + slot;
    const int loc_e = slot_ids[pair_idx];
    if (loc_e < 0) return;  // マルチ GPU エキスパートシャーディング時の非担当スロット (CTA 全スレッド同一分岐)
    const uint8_t* exp_base = sq2_slots + static_cast<size_t>(loc_e) * kSq2ExpertStrideBytes;
    const __half* col_norm = reinterpret_cast<const __half*>(exp_base);
    const uint8_t* w13_rec = exp_base + kSq2W2ColNormExpertBytes + static_cast<size_t>(u) * kSq2W13NeuronBytes;
    const uint4* w1_c4 = reinterpret_cast<const uint4*>(w13_rec);
    const __half* w1_sc = reinterpret_cast<const __half*>(w13_rec + kSq2VecCodeBytes);
    const uint4* w3_c4 = reinterpret_cast<const uint4*>(w13_rec + kSq2VecTotalBytes);
    const __half* w3_sc = reinterpret_cast<const __half*>(w13_rec + kSq2VecTotalBytes + kSq2VecCodeBytes);

    float sum_g = 0.0f, sum_u = 0.0f;
    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const int blk = iter * 32 + lane;
        if (blk < kHadamardBlocksPerVec) {
            const uint4 c1 = w1_c4[blk], c3 = w3_c4[blk];
            const float sc1 = __half2float(w1_sc[blk]), sc3 = __half2float(w3_sc[blk]);
            const float4* xb = s_x4[blk];
            const uint32_t w1w[4] = {c1.x, c1.y, c1.z, c1.w};
            const uint32_t w3w[4] = {c3.x, c3.y, c3.z, c3.w};
            float dot1 = 0.0f, dot3 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t p1 = w1w[w], p3 = w3w[w];
                const float4 x0 = xb[w * 4 + 0], x1 = xb[w * 4 + 1], x2 = xb[w * 4 + 2], x3 = xb[w * 4 + 3];
                #define D4B(D, L, X) D = fmaf((L).x,(X).x,fmaf((L).y,(X).y,fmaf((L).z,(X).z,fmaf((L).w,(X).w,D))))
                D4B(dot1, s_byte_lut[(p1 >>  0) & 0xFFu], x0); D4B(dot1, s_byte_lut[(p1 >>  8) & 0xFFu], x1);
                D4B(dot1, s_byte_lut[(p1 >> 16) & 0xFFu], x2); D4B(dot1, s_byte_lut[(p1 >> 24) & 0xFFu], x3);
                D4B(dot3, s_byte_lut[(p3 >>  0) & 0xFFu], x0); D4B(dot3, s_byte_lut[(p3 >>  8) & 0xFFu], x1);
                D4B(dot3, s_byte_lut[(p3 >> 16) & 0xFFu], x2); D4B(dot3, s_byte_lut[(p3 >> 24) & 0xFFu], x3);
                #undef D4B
            }
            sum_g = fmaf(dot1, sc1, sum_g);
            sum_u = fmaf(dot3, sc3, sum_u);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_g += __shfl_down_sync(0xFFFFFFFFu, sum_g, off);
        sum_u += __shfl_down_sync(0xFFFFFFFFu, sum_u, off);
    }
    if (lane == 0) {
        const float act = eval_situ_glu(sum_g, sum_u);
        const size_t off = static_cast<size_t>(pair_idx) * kFfnNeurons + u;
        act_sq2_out[off] = act;
        score_out[off] = fabsf(act) * __half2float(col_norm[u]);
    }
}

__global__ void rt_radix_topm_mask_kernel(
    const float* __restrict__ score_in,
    const int32_t* __restrict__ slot_ids,
    float* __restrict__ act_sq2_inout,
    uint16_t* __restrict__ top_ids_out,
    int32_t m_active,
    int32_t k_active) {
    __shared__ uint32_t s_keys[kFfnNeurons];
    __shared__ uint32_t s_hist[8][256];
    __shared__ uint32_t s_warp_tot[8];
    __shared__ uint32_t s_prefix, s_k_rem;

    const int pair_idx = blockIdx.y * k_active + blockIdx.x;
    if (slot_ids[pair_idx] < 0) return;  // 非担当スロットは即終了 (CTA 全スレッド同一分岐)
    const size_t ff_base = static_cast<size_t>(pair_idx) * kFfnNeurons;
    const size_t top_base = static_cast<size_t>(pair_idx) * m_active;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    for (int u = threadIdx.x; u < kFfnNeurons; u += blockDim.x) {
        const float v = score_in[ff_base + u];
        s_keys[u] = (v > 0.0f && !isnan(v)) ? __float_as_uint(v) : 0u;
    }
    if (threadIdx.x == 0) { s_prefix = 0u; s_k_rem = static_cast<uint32_t>(m_active); }
    __syncthreads();

    uint32_t prefix_mask = 0u;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s_hist[w][threadIdx.x] = 0u;
        __syncthreads();
        // 同期不変条件: パス内の共有変数更新 (s_prefix / s_k_rem) との warp 間データ競合を防ぐため、
        // 全スレッドが __syncthreads() 完了直後に現在値をレジスタへ確定スナップショットする。
        const uint32_t cur_prefix = s_prefix;
        const uint32_t need = s_k_rem;
        for (int u = threadIdx.x; u < kFfnNeurons; u += blockDim.x) {
            const uint32_t k = s_keys[u];
            if ((k & prefix_mask) == cur_prefix) atomicAdd(&s_hist[warp_id][(k >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        const int bin = 255 - threadIdx.x;
        uint32_t c = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) c += s_hist[w][bin];
        uint32_t w_inc = c;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
            if (lane >= off) w_inc += up;
        }
        if (lane == 31) s_warp_tot[warp_id] = w_inc;
        __syncthreads();
        if (warp_id == 0) {
            uint32_t wt = (lane < 8) ? s_warp_tot[lane] : 0u;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                if (lane >= off) wt += up;
            }
            if (lane < 8) s_warp_tot[lane] = wt;
        }
        __syncthreads();
        const uint32_t inc = ((warp_id > 0) ? s_warp_tot[warp_id - 1] : 0u) + w_inc;
        const uint32_t exc = inc - c;
        if (exc < need && inc >= need) {
            s_prefix = cur_prefix | (static_cast<uint32_t>(bin) << shift);
            s_k_rem = need - exc;
        }
        __syncthreads();
        prefix_mask |= (0xFFu << shift);
    }
    const uint32_t thresh = s_prefix;
    // 完全決定的 Top-M 抽出 (atomicAdd 廃止): u 昇順の __ballot_sync スキャンで格納順序を固定し、
    // 後段 Nested SQ4 W_down 加算の FP32 丸め順まで全 93 層にわたって 100% ビット再現する。
    uint32_t out_base = 0u;
    for (int u_blk = 0; u_blk < kFfnNeurons; u_blk += 256) {
        const int u = u_blk + threadIdx.x;
        const bool sel = (s_keys[u] > thresh);
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, sel);
        const uint32_t w_cnt = static_cast<uint32_t>(__popc(mask));
        const uint32_t lane_off = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
        if (lane == 31) s_warp_tot[warp_id] = w_cnt;
        __syncthreads();
        if (warp_id == 0) {
            uint32_t wt = (lane < 8) ? s_warp_tot[lane] : 0u;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                if (lane >= off) wt += up;
            }
            if (lane < 8) s_warp_tot[lane] = wt;
        }
        __syncthreads();
        if (sel) {
            const uint32_t idx = out_base + ((warp_id > 0) ? s_warp_tot[warp_id - 1] : 0u) + lane_off;
            if (idx < static_cast<uint32_t>(m_active)) {
                top_ids_out[top_base + idx] = static_cast<uint16_t>(u);
                act_sq2_inout[ff_base + u] = 0.0f;
            }
        }
        out_base += s_warp_tot[7];
        __syncthreads();
    }
    if (threadIdx.x == 0 && out_base < static_cast<uint32_t>(m_active)) {
        uint32_t cur = out_base;
        for (int u = 0; u < kFfnNeurons && cur < static_cast<uint32_t>(m_active); ++u) {
            if (s_keys[u] == thresh) {
                top_ids_out[top_base + cur] = static_cast<uint16_t>(u);
                act_sq2_inout[ff_base + u] = 0.0f;
                ++cur;
            }
        }
    }
}

__global__ void rt_sq2_w2_tail_fused_fwht_kernel(
    const uint8_t* __restrict__ sq2_slots,
    const float* __restrict__ act_sq2,
    const int32_t* __restrict__ slot_ids,
    const float* __restrict__ route_w,
    float* __restrict__ y_out,
    int32_t k_active) {
    __shared__ float s_a_eff[kFfnNeurons];
    __shared__ float4 s_byte_lut[256];
    __shared__ float s_warp_sum[8][kHadamardBlockElems];
    __shared__ float s_blk[kHadamardBlockElems];

    const int blk = blockIdx.x, split_id = blockIdx.y, tok = blockIdx.z, tid = threadIdx.x;
    {
        const uint32_t b = static_cast<uint32_t>(tid);
        s_byte_lut[b] = make_float4(
            decode_sq2_fast((b >> 0) & 3u), decode_sq2_fast((b >> 2) & 3u),
            decode_sq2_fast((b >> 4) & 3u), decode_sq2_fast((b >> 6) & 3u));
    }
    const int u_sub = tid >> 2, word_idx = tid & 3, warp_id = tid >> 5, lane = tid & 31;
    const int slots_per_split = (k_active + kWdownExpertSplits - 1) / kWdownExpertSplits;
    const int s_beg = split_id * slots_per_split;
    const int s_end = min(k_active, s_beg + slots_per_split);

    float acc[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) acc[j] = 0.0f;

    for (int slot = s_beg; slot < s_end; ++slot) {
        const int pair_idx = tok * k_active + slot;
        const int loc_e = slot_ids[pair_idx];
        if (loc_e < 0) continue;  // 非担当スロットをスキップ (CTA 全スレッド同一分岐)
        const float rw = route_w[pair_idx];
        const uint8_t* exp_base = sq2_slots + static_cast<size_t>(loc_e) * kSq2ExpertStrideBytes;
        const uint8_t* blk_base = exp_base + kSq2W2ColNormExpertBytes + kSq2W13ExpertBytes +
                                  static_cast<size_t>(blk) * kSq2W2BlockStrideBytes;
        const uint32_t* blk_codes_u32 = reinterpret_cast<const uint32_t*>(blk_base);
        const __half* blk_scales = reinterpret_cast<const __half*>(blk_base + kSq2W2BlockCodesBytes);
        const float* act_e = act_sq2 + static_cast<size_t>(pair_idx) * kFfnNeurons;

        for (int u = tid; u < kFfnNeurons; u += blockDim.x) {
            const float a = act_e[u];
            s_a_eff[u] = (a != 0.0f) ? (a * __half2float(blk_scales[u]) * rw) : 0.0f;
        }
        __syncthreads();
        for (int u_base = 0; u_base < kFfnNeurons; u_base += 64) {
            const int u = u_base + u_sub;
            const float a = s_a_eff[u];
            const uint32_t w = blk_codes_u32[static_cast<size_t>(u) * 4 + word_idx];
            if (a != 0.0f) {
                const float4 q0 = s_byte_lut[(w >>  0) & 0xFFu], q1 = s_byte_lut[(w >>  8) & 0xFFu];
                const float4 q2 = s_byte_lut[(w >> 16) & 0xFFu], q3 = s_byte_lut[(w >> 24) & 0xFFu];
                acc[ 0] = fmaf(a, q0.x, acc[ 0]); acc[ 1] = fmaf(a, q0.y, acc[ 1]);
                acc[ 2] = fmaf(a, q0.z, acc[ 2]); acc[ 3] = fmaf(a, q0.w, acc[ 3]);
                acc[ 4] = fmaf(a, q1.x, acc[ 4]); acc[ 5] = fmaf(a, q1.y, acc[ 5]);
                acc[ 6] = fmaf(a, q1.z, acc[ 6]); acc[ 7] = fmaf(a, q1.w, acc[ 7]);
                acc[ 8] = fmaf(a, q2.x, acc[ 8]); acc[ 9] = fmaf(a, q2.y, acc[ 9]);
                acc[10] = fmaf(a, q2.z, acc[10]); acc[11] = fmaf(a, q2.w, acc[11]);
                acc[12] = fmaf(a, q3.x, acc[12]); acc[13] = fmaf(a, q3.y, acc[13]);
                acc[14] = fmaf(a, q3.z, acc[14]); acc[15] = fmaf(a, q3.w, acc[15]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float v = acc[j];
        v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
        if (lane < 4) s_warp_sum[warp_id][lane * 16 + j] = v;
    }
    __syncthreads();
    if (tid < kHadamardBlockElems) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += s_warp_sum[w][tid];
        s_blk[tid] = s;
    }
    __syncthreads();
    #pragma unroll
    for (int len = 1; len < kHadamardBlockElems; len <<= 1) {
        float nv = 0.0f;
        if (tid < kHadamardBlockElems) {
            const float mv = s_blk[tid], pv = s_blk[tid ^ len];
            nv = (tid & len) ? (pv - mv) : (mv + pv);
        }
        __syncthreads();
        if (tid < kHadamardBlockElems) s_blk[tid] = nv;
        __syncthreads();
    }
    if (tid < kHadamardBlockElems) {
        const size_t split_base = (static_cast<size_t>(tok) * kWdownExpertSplits + split_id) * kLatentDim;
        y_out[split_base + blk * kHadamardBlockElems + tid] = s_blk[tid] * 0.125f;
    }
}

// 重複排除済みコンパクト Fine バッファ `fine_unique[n_unique_fine, 2688]` を
// `fine_slot_idx[T*K*M]` 経由で参照する Nested SQ4 Gate+Up (ビット一致のまま H2D・I/O 削減)
__global__ void rt_nested_sq4_gathered_gate_up_kernel(
    const uint8_t* __restrict__ sq2_slots,
    const uint8_t* __restrict__ fine_unique,     // [n_unique_fine, 2688] (重複排除・昇順収集済み)
    const int32_t* __restrict__ fine_slot_idx,   // [T*K*M] -> unique index
    const float* __restrict__ x_rot,
    const int32_t* __restrict__ slot_ids,
    const uint16_t* __restrict__ top_ids,
    float* __restrict__ act_sq4_out,
    int32_t m_active,
    int32_t k_active) {
    __shared__ float4 s_x4[kHadamardBlocksPerVec][kPaddedBlockFloat4s];
    __shared__ float s_sq4[16];
    const int tok = blockIdx.z;
    const float4* x4_src = reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(tok) * kLatentDim);
    for (int i = threadIdx.x; i < kLatentDim / 4; i += blockDim.x) s_x4[i >> 4][i & 15] = x4_src[i];
    if (threadIdx.x < 16) s_sq4[threadIdx.x] = c_nested_sq4_levels[threadIdx.x];
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int m_idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (m_idx >= m_active) return;

    const int pair_idx = tok * k_active + blockIdx.y;
    const int loc_e = slot_ids[pair_idx];
    if (loc_e < 0) return;  // 非担当スロット
    const size_t flat_m = static_cast<size_t>(pair_idx) * m_active + m_idx;
    const int u = static_cast<int>(top_ids[flat_m]);

    const uint8_t* w13_rec = sq2_slots + static_cast<size_t>(loc_e) * kSq2ExpertStrideBytes +
                             kSq2W2ColNormExpertBytes + static_cast<size_t>(u) * kSq2W13NeuronBytes;
    const uint4* w1_b4 = reinterpret_cast<const uint4*>(w13_rec);
    const __half* w1_sc = reinterpret_cast<const __half*>(w13_rec + kSq2VecCodeBytes);
    const uint4* w3_b4 = reinterpret_cast<const uint4*>(w13_rec + kSq2VecTotalBytes);
    const __half* w3_sc = reinterpret_cast<const __half*>(w13_rec + kSq2VecTotalBytes + kSq2VecCodeBytes);

    const size_t fine_uid = static_cast<size_t>(fine_slot_idx[flat_m]);
    const uint8_t* fine_rec = fine_unique + fine_uid * kFineNeuronRecordBytes;
    const uint4* w1_f4 = reinterpret_cast<const uint4*>(fine_rec);
    const uint4* w3_f4 = reinterpret_cast<const uint4*>(fine_rec + kSq2VecCodeBytes);

    float sum_g = 0.0f, sum_u = 0.0f;
    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const int blk = iter * 32 + lane;
        if (blk < kHadamardBlocksPerVec) {
            const uint4 b1 = w1_b4[blk], f1 = w1_f4[blk], b3 = w3_b4[blk], f3 = w3_f4[blk];
            const float sc1 = __half2float(w1_sc[blk]), sc3 = __half2float(w3_sc[blk]);
            const float4* xb = s_x4[blk];
            const uint32_t b1w[4] = {b1.x, b1.y, b1.z, b1.w}, f1w[4] = {f1.x, f1.y, f1.z, f1.w};
            const uint32_t b3w[4] = {b3.x, b3.y, b3.z, b3.w}, f3w[4] = {f3.x, f3.y, f3.z, f3.w};
            float dot1 = 0.0f, dot3 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t pb1 = b1w[w], pf1 = f1w[w], pb3 = b3w[w], pf3 = f3w[w];
                const float4 x0 = xb[w*4+0], x1 = xb[w*4+1], x2 = xb[w*4+2], x3 = xb[w*4+3];
                #define A4(D,PB,PF,SH,XV) D = fmaf(s_sq4[((((PB)>>(SH))&3u)<<2)|(((PF)>>(SH))&3u)], (XV), D)
                A4(dot1,pb1,pf1, 0,x0.x); A4(dot1,pb1,pf1, 2,x0.y); A4(dot1,pb1,pf1, 4,x0.z); A4(dot1,pb1,pf1, 6,x0.w);
                A4(dot1,pb1,pf1, 8,x1.x); A4(dot1,pb1,pf1,10,x1.y); A4(dot1,pb1,pf1,12,x1.z); A4(dot1,pb1,pf1,14,x1.w);
                A4(dot1,pb1,pf1,16,x2.x); A4(dot1,pb1,pf1,18,x2.y); A4(dot1,pb1,pf1,20,x2.z); A4(dot1,pb1,pf1,22,x2.w);
                A4(dot1,pb1,pf1,24,x3.x); A4(dot1,pb1,pf1,26,x3.y); A4(dot1,pb1,pf1,28,x3.z); A4(dot1,pb1,pf1,30,x3.w);
                A4(dot3,pb3,pf3, 0,x0.x); A4(dot3,pb3,pf3, 2,x0.y); A4(dot3,pb3,pf3, 4,x0.z); A4(dot3,pb3,pf3, 6,x0.w);
                A4(dot3,pb3,pf3, 8,x1.x); A4(dot3,pb3,pf3,10,x1.y); A4(dot3,pb3,pf3,12,x1.z); A4(dot3,pb3,pf3,14,x1.w);
                A4(dot3,pb3,pf3,16,x2.x); A4(dot3,pb3,pf3,18,x2.y); A4(dot3,pb3,pf3,20,x2.z); A4(dot3,pb3,pf3,22,x2.w);
                A4(dot3,pb3,pf3,24,x3.x); A4(dot3,pb3,pf3,26,x3.y); A4(dot3,pb3,pf3,28,x3.z); A4(dot3,pb3,pf3,30,x3.w);
                #undef A4
            }
            sum_g = fmaf(dot1, sc1, sum_g);
            sum_u = fmaf(dot3, sc3, sum_u);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_g += __shfl_down_sync(0xFFFFFFFFu, sum_g, off);
        sum_u += __shfl_down_sync(0xFFFFFFFFu, sum_u, off);
    }
    if (lane == 0) act_sq4_out[flat_m] = eval_situ_glu(sum_g, sum_u);
}

__global__ void rt_nested_sq4_gathered_wdown_fused_fwht_kernel(
    const uint8_t* __restrict__ sq2_slots,
    const uint8_t* __restrict__ fine_unique,     // [n_unique_fine, 2688]
    const int32_t* __restrict__ fine_slot_idx,   // [T*K*M] -> unique index
    const float* __restrict__ act_sq4,
    const uint16_t* __restrict__ top_ids,
    const int32_t* __restrict__ slot_ids,
    const float* __restrict__ route_w,
    float* __restrict__ y_out,
    int32_t m_active,
    int32_t k_active) {
    __shared__ float s_sq4[16];
    __shared__ float s_warp_sum[8][kHadamardBlockElems];
    __shared__ float s_blk[kHadamardBlockElems];
    if (threadIdx.x < 16) s_sq4[threadIdx.x] = c_nested_sq4_levels[threadIdx.x];
    __syncthreads();

    const int blk = blockIdx.x, split_id = blockIdx.y, tok = blockIdx.z, tid = threadIdx.x;
    const int idx_sub = tid >> 2, word_idx = tid & 3, warp_id = tid >> 5, lane = tid & 31;
    const int slots_per_split = (k_active + kWdownExpertSplits - 1) / kWdownExpertSplits;
    const int s_beg = split_id * slots_per_split;
    const int s_end = min(k_active, s_beg + slots_per_split);

    float acc[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) acc[j] = 0.0f;

    for (int slot = s_beg; slot < s_end; ++slot) {
        const int pair_idx = tok * k_active + slot;
        const int loc_e = slot_ids[pair_idx];
        if (loc_e < 0) continue;  // 非担当スロット
        const float rw = route_w[pair_idx];
        const uint8_t* exp_sq2 = sq2_slots + static_cast<size_t>(loc_e) * kSq2ExpertStrideBytes;
        const uint8_t* blk_base = exp_sq2 + kSq2W2ColNormExpertBytes + kSq2W13ExpertBytes +
                                  static_cast<size_t>(blk) * kSq2W2BlockStrideBytes;
        const uint32_t* blk_codes_u32 = reinterpret_cast<const uint32_t*>(blk_base);
        const __half* blk_scales = reinterpret_cast<const __half*>(blk_base + kSq2W2BlockCodesBytes);

        const size_t pair_m_base = static_cast<size_t>(pair_idx) * m_active;
        for (int idx = idx_sub; idx < m_active; idx += 64) {
            const size_t flat_m = pair_m_base + idx;
            const int u = static_cast<int>(top_ids[flat_m]);
            const float a = act_sq4[flat_m] * __half2float(blk_scales[u]) * rw;
            const uint32_t wb = blk_codes_u32[static_cast<size_t>(u) * 4 + word_idx];
            const size_t fine_uid = static_cast<size_t>(fine_slot_idx[flat_m]);
            const uint32_t* fine_u32 = reinterpret_cast<const uint32_t*>(
                fine_unique + fine_uid * kFineNeuronRecordBytes +
                2 * kSq2VecCodeBytes + static_cast<size_t>(blk) * kSq2BlockCodeBytes);
            const uint32_t wf = fine_u32[word_idx];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int sh = j * 2;
                acc[j] = fmaf(a, s_sq4[(((wb >> sh) & 3u) << 2) | ((wf >> sh) & 3u)], acc[j]);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float v = acc[j];
        v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
        if (lane < 4) s_warp_sum[warp_id][lane * 16 + j] = v;
    }
    __syncthreads();
    if (tid < kHadamardBlockElems) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += s_warp_sum[w][tid];
        s_blk[tid] = s;
    }
    __syncthreads();
    #pragma unroll
    for (int len = 1; len < kHadamardBlockElems; len <<= 1) {
        float nv = 0.0f;
        if (tid < kHadamardBlockElems) {
            const float mv = s_blk[tid], pv = s_blk[tid ^ len];
            nv = (tid & len) ? (pv - mv) : (mv + pv);
        }
        __syncthreads();
        if (tid < kHadamardBlockElems) s_blk[tid] = nv;
        __syncthreads();
    }
    if (tid < kHadamardBlockElems) {
        const size_t split_base = (static_cast<size_t>(tok) * kWdownExpertSplits + split_id) * kLatentDim;
        y_out[split_base + blk * kHadamardBlockElems + tid] += s_blk[tid] * 0.125f;
    }
}

// 決定的 W_down リダクション: `atomicAdd` の非決定的加算順序による 93 層累積ドリフトを完全排除し、
// [T, kWdownExpertSplits, 3584] の固定順序加算で 100% ビット再現性を保証する。
__global__ void rt_reduce_y_splits_kernel(
    const float* __restrict__ y_splits,
    float* __restrict__ y_out) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int tok = blockIdx.y;
    if (d >= kLatentDim) return;
    const size_t base = static_cast<size_t>(tok) * kWdownExpertSplits * kLatentDim + d;
    float sum = 0.0f;
    #pragma unroll
    for (int s = 0; s < kWdownExpertSplits; ++s) {
        sum += y_splits[base + static_cast<size_t>(s) * kLatentDim];
    }
    y_out[static_cast<size_t>(tok) * kLatentDim + d] = sum;
}

// ============================================================================
// `m_active == 0` (Kimi-Nozo SQ2-Only) 専用ユニークエキスパート集約カーネル群 (Wave V6)
// `sm_70` / GB10 (`sm_121a`) 実機ベンチマークに基づく 3 経路最適ディスパッチ:
//   1. `max_group_size <= 1` (`T=1` 単一トークン decode):
//      Wave V5 実測最速 `t1` SIMT 経路 (`0.285 ms / 260.8 GB/s @ sm_70`, SMEM 4 KiB・低レジスタ) を完全維持。
//   2. `max_group_size >= 2` (`T=2..16` 検証バッチ, `sm_70+` Tensor Core 搭載 GPU):
//      **FP16 WMMA (`nvcuda::wmma::mma_sync`, `16x16x16`) Tensor Core** 経路を起動!
//      - `G = 2..16` トークンを単一 `M = 16` WMMA タイルへ収容し、各ユニークエキスパートの 2-bit SQ2 重みを
//        **1 回だけロード・復号**して sm_70+ / GB10 Tensor Core で全トークン同時乗算する。
//      - Gate+Up: 2 Hadamard blocks (`128` K-elems, 32 B/neuron = 正確 1 L2 セクタ) 単位で 4 スケール済み
//        `__half` セントロイドを事前算出し (`__float2half` 呼出 16x 削減)、バンク競合ゼロ `STS.128` で
//        `s_w1/s_w3` (`col_major`, 転置ゼロ) へ展開して FP32 累算。
//      - W2: 4 個の無スケール `__half` セントロイド定数をループ外へ完全昇格 (`__float2half` 0 回/コード!)、
//        `A = __float2half(act * blk_scales)` (`route_w` は乗じず FP16 アンダーフロー完全防止) との
//        FP32 WMMA 累算後、4 warp 並列 `__shfl_xor_sync` FP32 FWHT64 へ `route_w * 0.125f` を融合。
//   3. `max_group_size >= 2` (`sm < 70` または非 WMMA ビルド):
//      Wave V4 実測高速 SIMT 経路 (SMEM 0 B・バリア 0 回の Gate+Up + 128-ニューロン `uint4` タイル W2)
//      へ自動フォールバックし、旧世代 GPU でも回帰ゼロを保証する。
//   - 全経路で `atomicAdd` ゼロ・固定昇順リダクションにより `repeat_bit_diffs == 0` を保証。
// ============================================================================

// レジスタ完結 2-bit Lloyd-Max 復号 (SMEM 0 B・バンク競合 0・シフト 0):
//   `m_bits = p ^ (p >> 1)` を事前計算しておき、コンパイル時定数 `kBitPos` (`0, 2, ..., 30`) で
//   振幅 (0.4527800f / 1.5104176f) と符号を直接選択する。`decode_sq2_fast` と完全ビット一致。
template <int kBitPos>
__device__ __forceinline__ float decode_sq2_masked(uint32_t m_bits, uint32_t p) {
    const float mag = (m_bits & (1u << kBitPos)) ? 0.4527800f : 1.5104176f;
    return (p & (2u << kBitPos)) ? mag : -mag;
}

template <int kBaseBit>
__device__ __forceinline__ float4 decode_sq2_quad_reg(uint32_t m_bits, uint32_t p) {
    return make_float4(
        decode_sq2_masked<kBaseBit + 0>(m_bits, p),
        decode_sq2_masked<kBaseBit + 2>(m_bits, p),
        decode_sq2_masked<kBaseBit + 4>(m_bits, p),
        decode_sq2_masked<kBaseBit + 6>(m_bits, p));
}

// `m_active == 0` 集約 SQ2-Only 4 経路アーキテクチャ適応ディスパッチ選択器 (Wave V7.3):
//   - `max_group_size <= 1`:
//       - `sm_major == 7` (sm_70): `kT1SmemSm70` (実機 0.285 ms / 260.8 GB/s を完全維持)
//       - `sm_major != 7` (GB10 `sm_121a` / 3090 `sm_86` 等): `kT1NoSmemSimt` (0-SMEM・0-バリア・スピルゼロ)
//   - `max_group_size >= 2`:
//       - `has_wmma && sm_major >= 7`: `kWmmaFp16` (FP16 WMMA 16x16x16 Tensor Core)
//       - それ以外: `kSimtMultiFallback`
enum class Sq2GroupedDispatchPath : int32_t {
    kT1SmemSm70        = 0,
    kT1NoSmemSimt      = 1,
    kWmmaFp16          = 2,
    kSimtMultiFallback = 3,
};

static inline Sq2GroupedDispatchPath select_sq2_grouped_dispatch_path(
    int32_t max_group_size,
    int32_t sm_major,
    bool has_wmma) {
    if (max_group_size <= 1) {
        return (sm_major == kSq2Sm70SmMajor)
                   ? Sq2GroupedDispatchPath::kT1SmemSm70
                   : Sq2GroupedDispatchPath::kT1NoSmemSimt;
    }
    if (has_wmma && sm_major >= kSq2WmmaMinSmMajor) {
        return Sq2GroupedDispatchPath::kWmmaFp16;
    }
    return Sq2GroupedDispatchPath::kSimtMultiFallback;
}

// `m_active == 0` SIMT 集約経路専用: FWHT64 出力を `x_rot_t[sub16][tok][blk]` (`float4`, [16, T, 56])
// へ転置書出しし、後段 SIMT Gate+Up (`t1` / V4 フォールバック) の 32 レーン `LDG.128` を 100% コアレス化する。
__global__ void rt_fwht64_input_grouped_kernel(
    const float* __restrict__ x_in,
    float4* __restrict__ x_rot_t_out,
    int32_t n_tokens) {
    __shared__ float s_v[kHadamardBlockElems];
    const int32_t blk = static_cast<int32_t>(blockIdx.x);
    const int32_t tok = static_cast<int32_t>(blockIdx.y);
    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    const size_t base = static_cast<size_t>(tok) * kLatentDim + static_cast<size_t>(blk) * kHadamardBlockElems;
    float a = x_in[base + static_cast<size_t>(lane)];
    float b = x_in[base + static_cast<size_t>(lane + 32)];
    #pragma unroll
    for (int len = 1; len < 32; len <<= 1) {
        const float ap = __shfl_xor_sync(0xFFFFFFFFu, a, len);
        const float bp = __shfl_xor_sync(0xFFFFFFFFu, b, len);
        const bool upper = (lane & len) != 0;
        a = upper ? (ap - a) : (a + ap);
        b = upper ? (bp - b) : (b + bp);
    }
    s_v[lane]      = (a + b) * 0.125f;
    s_v[lane + 32] = (a - b) * 0.125f;
    __syncthreads();
    if (lane < 16) {
        const size_t dst_idx =
            (static_cast<size_t>(lane) * static_cast<size_t>(n_tokens) + static_cast<size_t>(tok)) *
            static_cast<size_t>(kHadamardBlocksPerVec) + static_cast<size_t>(blk);
        x_rot_t_out[dst_idx] = make_float4(
            s_v[lane * 4 + 0], s_v[lane * 4 + 1], s_v[lane * 4 + 2], s_v[lane * 4 + 3]);
    }
}

// ---- Path A (`max_g == 1`): Wave V5 実測最速 `t1` Gate+Up (SMEM 4 KiB・260.8 GB/s @ sm_70) ----
template <int kElemBase, int kBaseBit>
__device__ __forceinline__ void rt_sq2_gate_up_t1_sx_quad(
    uint32_t m1,
    uint32_t p1,
    uint32_t m3,
    uint32_t p3,
    const float (&s_x)[32][32],
    int32_t lane,
    float& dot1,
    float& dot3) {
    const float4 l1 = decode_sq2_quad_reg<kBaseBit>(m1, p1);
    const float4 l3 = decode_sq2_quad_reg<kBaseBit>(m3, p3);
    const float x0 = s_x[kElemBase + 0][lane];
    const float x1 = s_x[kElemBase + 1][lane];
    const float x2 = s_x[kElemBase + 2][lane];
    const float x3 = s_x[kElemBase + 3][lane];
    dot1 = fmaf(l1.x, x0, fmaf(l1.y, x1, fmaf(l1.z, x2, fmaf(l1.w, x3, dot1))));
    dot3 = fmaf(l3.x, x0, fmaf(l3.y, x1, fmaf(l3.z, x2, fmaf(l3.w, x3, dot3))));
}

__device__ __forceinline__ void rt_sq2_gate_up_t1_half_neuron(
    uint32_t w1_lo,
    uint32_t w1_hi,
    uint32_t w3_lo,
    uint32_t w3_hi,
    float sc1,
    float sc3,
    const float (&s_x)[32][32],
    int32_t lane,
    float& sum_g,
    float& sum_u) {
    float dot1 = 0.0f;
    float dot3 = 0.0f;
    {
        const uint32_t m1 = w1_lo ^ (w1_lo >> 1), m3 = w3_lo ^ (w3_lo >> 1);
        rt_sq2_gate_up_t1_sx_quad< 0,  0>(m1, w1_lo, m3, w3_lo, s_x, lane, dot1, dot3);
        rt_sq2_gate_up_t1_sx_quad< 4,  8>(m1, w1_lo, m3, w3_lo, s_x, lane, dot1, dot3);
        rt_sq2_gate_up_t1_sx_quad< 8, 16>(m1, w1_lo, m3, w3_lo, s_x, lane, dot1, dot3);
        rt_sq2_gate_up_t1_sx_quad<12, 24>(m1, w1_lo, m3, w3_lo, s_x, lane, dot1, dot3);
    }
    {
        const uint32_t m1 = w1_hi ^ (w1_hi >> 1), m3 = w3_hi ^ (w3_hi >> 1);
        rt_sq2_gate_up_t1_sx_quad<16,  0>(m1, w1_hi, m3, w3_hi, s_x, lane, dot1, dot3);
        rt_sq2_gate_up_t1_sx_quad<20,  8>(m1, w1_hi, m3, w3_hi, s_x, lane, dot1, dot3);
        rt_sq2_gate_up_t1_sx_quad<24, 16>(m1, w1_hi, m3, w3_hi, s_x, lane, dot1, dot3);
        rt_sq2_gate_up_t1_sx_quad<28, 24>(m1, w1_hi, m3, w3_hi, s_x, lane, dot1, dot3);
    }
    sum_g = fmaf(dot1, sc1, sum_g);
    sum_u = fmaf(dot3, sc3, sum_u);
}

// `max_g == 1` 専用 Gate+Up (16 neurons/CTA, SMEM 4 KiB・低レジスタ -> sm_70 SIMT 保持)
__global__ KIMI_LAUNCH_BOUNDS(256, 4) void rt_sq2_grouped_gate_up_only_t1_kernel(
    const uint8_t* __restrict__ sq2_slots,
    const float4* __restrict__ x_rot_t,
    const Sq2GroupedDispatchMeta* __restrict__ meta,
    float* __restrict__ act_grouped_out,
    int32_t n_tokens) {
    __shared__ float s_x[32][32];
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t warp_id = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t u0 = static_cast<int32_t>(blockIdx.x) * kSq2T1GateUpNeuronsPerCta +
                       warp_id * kSq2T1GateUpNeuronsPerWarp;

    const int32_t u_idx = static_cast<int32_t>(blockIdx.y);
    const int32_t p_beg = meta->exp_pair_off[u_idx];
    const int32_t p_end = meta->exp_pair_off[u_idx + 1];
    if (p_beg >= p_end) return;

    const int32_t vram_slot = meta->exp_vram_slot[u_idx];
    const uint8_t* exp_base = sq2_slots + static_cast<size_t>(vram_slot) * kSq2ExpertStrideBytes;
    const uint8_t* w13_0 = exp_base + kSq2W2ColNormExpertBytes + static_cast<size_t>(u0) * kSq2W13NeuronBytes;
    const uint8_t* w13_1 = w13_0 + kSq2W13NeuronBytes;
    const uint4* w1_c4_0 = reinterpret_cast<const uint4*>(w13_0);
    const __half* w1_sc_0 = reinterpret_cast<const __half*>(w13_0 + kSq2VecCodeBytes);
    const uint4* w3_c4_0 = reinterpret_cast<const uint4*>(w13_0 + kSq2VecTotalBytes);
    const __half* w3_sc_0 = reinterpret_cast<const __half*>(w13_0 + kSq2VecTotalBytes + kSq2VecCodeBytes);
    const uint4* w1_c4_1 = reinterpret_cast<const uint4*>(w13_1);
    const __half* w1_sc_1 = reinterpret_cast<const __half*>(w13_1 + kSq2VecCodeBytes);
    const uint4* w3_c4_1 = reinterpret_cast<const uint4*>(w13_1 + kSq2VecTotalBytes);
    const __half* w3_sc_1 = reinterpret_cast<const __half*>(w13_1 + kSq2VecTotalBytes + kSq2VecCodeBytes);

    for (int32_t p = p_beg; p < p_end; ++p) {
        const int32_t tok = meta->grouped_tok[p];
        float sum_g0 = 0.0f, sum_u0 = 0.0f;
        float sum_g1 = 0.0f, sum_u1 = 0.0f;

        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int32_t blk = iter * 32 + lane;
            const bool valid_blk = (blk < kHadamardBlocksPerVec);

            uint4 c1_0 = {0u, 0u, 0u, 0u}, c3_0 = {0u, 0u, 0u, 0u};
            uint4 c1_1 = {0u, 0u, 0u, 0u}, c3_1 = {0u, 0u, 0u, 0u};
            float sc1_0 = 0.0f, sc3_0 = 0.0f, sc1_1 = 0.0f, sc3_1 = 0.0f;
            if (valid_blk) {
                c1_0 = w1_c4_0[blk]; c3_0 = w3_c4_0[blk];
                sc1_0 = __half2float(w1_sc_0[blk]); sc3_0 = __half2float(w3_sc_0[blk]);
                c1_1 = w1_c4_1[blk]; c3_1 = w3_c4_1[blk];
                sc1_1 = __half2float(w1_sc_1[blk]); sc3_1 = __half2float(w3_sc_1[blk]);

                const size_t sub_base0 =
                    (static_cast<size_t>(warp_id) * static_cast<size_t>(n_tokens) + static_cast<size_t>(tok)) *
                    static_cast<size_t>(kHadamardBlocksPerVec) + static_cast<size_t>(blk);
                const float4 xv0 = x_rot_t[sub_base0];
                s_x[warp_id * 4 + 0][lane] = xv0.x;
                s_x[warp_id * 4 + 1][lane] = xv0.y;
                s_x[warp_id * 4 + 2][lane] = xv0.z;
                s_x[warp_id * 4 + 3][lane] = xv0.w;
            }
            __syncthreads();
            if (valid_blk) {
                rt_sq2_gate_up_t1_half_neuron(c1_0.x, c1_0.y, c3_0.x, c3_0.y, sc1_0, sc3_0, s_x, lane, sum_g0, sum_u0);
                rt_sq2_gate_up_t1_half_neuron(c1_1.x, c1_1.y, c3_1.x, c3_1.y, sc1_1, sc3_1, s_x, lane, sum_g1, sum_u1);
            }
            __syncthreads();

            if (valid_blk) {
                const size_t sub_base1 =
                    (static_cast<size_t>(8 + warp_id) * static_cast<size_t>(n_tokens) + static_cast<size_t>(tok)) *
                    static_cast<size_t>(kHadamardBlocksPerVec) + static_cast<size_t>(blk);
                const float4 xv1 = x_rot_t[sub_base1];
                s_x[warp_id * 4 + 0][lane] = xv1.x;
                s_x[warp_id * 4 + 1][lane] = xv1.y;
                s_x[warp_id * 4 + 2][lane] = xv1.z;
                s_x[warp_id * 4 + 3][lane] = xv1.w;
            }
            __syncthreads();
            if (valid_blk) {
                rt_sq2_gate_up_t1_half_neuron(c1_0.z, c1_0.w, c3_0.z, c3_0.w, sc1_0, sc3_0, s_x, lane, sum_g0, sum_u0);
                rt_sq2_gate_up_t1_half_neuron(c1_1.z, c1_1.w, c3_1.z, c3_1.w, sc1_1, sc3_1, s_x, lane, sum_g1, sum_u1);
            }
            __syncthreads();
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_g0 += __shfl_down_sync(0xFFFFFFFFu, sum_g0, off);
            sum_u0 += __shfl_down_sync(0xFFFFFFFFu, sum_u0, off);
            sum_g1 += __shfl_down_sync(0xFFFFFFFFu, sum_g1, off);
            sum_u1 += __shfl_down_sync(0xFFFFFFFFu, sum_u1, off);
        }
        if (lane == 0) {
            const size_t base_off = static_cast<size_t>(p) * kFfnNeurons + static_cast<size_t>(u0);
            act_grouped_out[base_off + 0u] = eval_situ_glu(sum_g0, sum_u0);
            act_grouped_out[base_off + 1u] = eval_situ_glu(sum_g1, sum_u1);
        }
    }
}

// ---- Path B (`max_g >= 2`, 非 WMMA / sm < 70 フォールバック): Wave V4 高速 SIMT Gate+Up (SMEM 0 B) ----
template <int kTile, int kSub16, int kBaseBit>
__device__ __forceinline__ void rt_sq2_simt_gate_up_quad(
    uint32_t m1,
    uint32_t p1,
    uint32_t m3,
    uint32_t p3,
    const float4* __restrict__ x_rot_t,
    const int32_t (&tok_ids)[kTile],
    int32_t n_tokens,
    int32_t blk,
    float (&dot1)[kTile],
    float (&dot3)[kTile]) {
    const float4 l1 = decode_sq2_quad_reg<kBaseBit>(m1, p1);
    const float4 l3 = decode_sq2_quad_reg<kBaseBit>(m3, p3);
    const size_t sub_base =
        static_cast<size_t>(kSub16) * static_cast<size_t>(n_tokens) * static_cast<size_t>(kHadamardBlocksPerVec) +
        static_cast<size_t>(blk);
    #pragma unroll
    for (int g = 0; g < kTile; ++g) {
        const float4 xv = x_rot_t[sub_base + static_cast<size_t>(tok_ids[g]) * static_cast<size_t>(kHadamardBlocksPerVec)];
        dot1[g] = fmaf(l1.x, xv.x, fmaf(l1.y, xv.y, fmaf(l1.z, xv.z, fmaf(l1.w, xv.w, dot1[g]))));
        dot3[g] = fmaf(l3.x, xv.x, fmaf(l3.y, xv.y, fmaf(l3.z, xv.z, fmaf(l3.w, xv.w, dot3[g]))));
    }
}

template <int kTile, int kWordIdx>
__device__ __forceinline__ void rt_sq2_simt_gate_up_word(
    uint32_t p1,
    uint32_t p3,
    const float4* __restrict__ x_rot_t,
    const int32_t (&tok_ids)[kTile],
    int32_t n_tokens,
    int32_t blk,
    float (&dot1)[kTile],
    float (&dot3)[kTile]) {
    const uint32_t m1 = p1 ^ (p1 >> 1);
    const uint32_t m3 = p3 ^ (p3 >> 1);
    rt_sq2_simt_gate_up_quad<kTile, kWordIdx * 4 + 0,  0>(m1, p1, m3, p3, x_rot_t, tok_ids, n_tokens, blk, dot1, dot3);
    rt_sq2_simt_gate_up_quad<kTile, kWordIdx * 4 + 1,  8>(m1, p1, m3, p3, x_rot_t, tok_ids, n_tokens, blk, dot1, dot3);
    rt_sq2_simt_gate_up_quad<kTile, kWordIdx * 4 + 2, 16>(m1, p1, m3, p3, x_rot_t, tok_ids, n_tokens, blk, dot1, dot3);
    rt_sq2_simt_gate_up_quad<kTile, kWordIdx * 4 + 3, 24>(m1, p1, m3, p3, x_rot_t, tok_ids, n_tokens, blk, dot1, dot3);
}

template <int kTile>
__device__ __forceinline__ void rt_sq2_simt_gate_up_tile(
    const uint4* __restrict__ w1_c4,
    const __half* __restrict__ w1_sc,
    const uint4* __restrict__ w3_c4,
    const __half* __restrict__ w3_sc,
    const float4* __restrict__ x_rot_t,
    const Sq2GroupedDispatchMeta* __restrict__ meta,
    int32_t n_tokens,
    int32_t p_base,
    int32_t g_cnt,
    int32_t u,
    int32_t lane,
    float* __restrict__ act_grouped_out) {
    int32_t tok_ids[kTile];
    #pragma unroll
    for (int g = 0; g < kTile; ++g) {
        tok_ids[g] = meta->grouped_tok[p_base + ((g < g_cnt) ? g : 0)];
    }

    float sum_g[kTile];
    float sum_u[kTile];
    #pragma unroll
    for (int g = 0; g < kTile; ++g) {
        sum_g[g] = 0.0f;
        sum_u[g] = 0.0f;
    }

    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const int32_t blk = iter * 32 + lane;
        if (blk < kHadamardBlocksPerVec) {
            const uint4 c1 = w1_c4[blk];
            const uint4 c3 = w3_c4[blk];
            const float sc1 = __half2float(w1_sc[blk]);
            const float sc3 = __half2float(w3_sc[blk]);
            float dot1[kTile];
            float dot3[kTile];
            #pragma unroll
            for (int g = 0; g < kTile; ++g) {
                dot1[g] = 0.0f;
                dot3[g] = 0.0f;
            }
            rt_sq2_simt_gate_up_word<kTile, 0>(c1.x, c3.x, x_rot_t, tok_ids, n_tokens, blk, dot1, dot3);
            rt_sq2_simt_gate_up_word<kTile, 1>(c1.y, c3.y, x_rot_t, tok_ids, n_tokens, blk, dot1, dot3);
            rt_sq2_simt_gate_up_word<kTile, 2>(c1.z, c3.z, x_rot_t, tok_ids, n_tokens, blk, dot1, dot3);
            rt_sq2_simt_gate_up_word<kTile, 3>(c1.w, c3.w, x_rot_t, tok_ids, n_tokens, blk, dot1, dot3);
            #pragma unroll
            for (int g = 0; g < kTile; ++g) {
                sum_g[g] = fmaf(dot1[g], sc1, sum_g[g]);
                sum_u[g] = fmaf(dot3[g], sc3, sum_u[g]);
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        #pragma unroll
        for (int g = 0; g < kTile; ++g) {
            sum_g[g] += __shfl_down_sync(0xFFFFFFFFu, sum_g[g], off);
            sum_u[g] += __shfl_down_sync(0xFFFFFFFFu, sum_u[g], off);
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int g = 0; g < kTile; ++g) {
            if (g < g_cnt) {
                act_grouped_out[static_cast<size_t>(p_base + g) * kFfnNeurons + static_cast<size_t>(u)] =
                    eval_situ_glu(sum_g[g], sum_u[g]);
            }
        }
    }
}

// Wave V7.3: `sm_80+` (GB10 `sm_121a` / RTX 3090 `sm_86`) 向け `max_g <= 1` 専用 0-SMEM・0-バリア Gate+Up:
//   - `rt_sq2_grouped_gate_up_only_t1_kernel` は 2 ニューロン/warp + 4 `__syncthreads()` + `KIMI_LAUNCH_BOUNDS(256, 4)`
//     (`maxrregcount=64`) により Blackwell `sm_121a` でローカルメモリスピル (`4.364 ms / 17.0 GB/s`) を引き起こした。
//   - 本カーネルは `rt_sq2_simt_gate_up_tile<1>` のみを単体実体化 (`tile<8>/tile<4>` のレジスタ膨張も排除) し、
//     SMEM 0 B・バリア 0 回・1 ニューロン/warp (~36 regs/thread・スピル 0)・`dim3(384, n_unique)` 高並列グリッドで
//     GB10 `sm_121a` 実測 `<= 0.429 ms (>= 173 GB/s)` と `repeat_bit_diffs == 0` を両立する。
__global__ void rt_sq2_grouped_gate_up_simt_t1_nosmem_kernel(
    const uint8_t* __restrict__ sq2_slots,
    const float4* __restrict__ x_rot_t,
    const Sq2GroupedDispatchMeta* __restrict__ meta,
    float* __restrict__ act_grouped_out,
    int32_t n_tokens) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t warp_id = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t u = static_cast<int32_t>(blockIdx.x) * kSq2SimtGateUpNeuronsPerCta + warp_id;

    const int32_t u_idx = static_cast<int32_t>(blockIdx.y);
    const int32_t p_beg = meta->exp_pair_off[u_idx];
    const int32_t p_end = meta->exp_pair_off[u_idx + 1];
    if (p_beg >= p_end) return;

    const int32_t vram_slot = meta->exp_vram_slot[u_idx];
    const uint8_t* exp_base = sq2_slots + static_cast<size_t>(vram_slot) * kSq2ExpertStrideBytes;
    const uint8_t* w13_n = exp_base + kSq2W2ColNormExpertBytes + static_cast<size_t>(u) * kSq2W13NeuronBytes;
    const uint4* w1_c4 = reinterpret_cast<const uint4*>(w13_n);
    const __half* w1_sc = reinterpret_cast<const __half*>(w13_n + kSq2VecCodeBytes);
    const uint4* w3_c4 = reinterpret_cast<const uint4*>(w13_n + kSq2VecTotalBytes);
    const __half* w3_sc = reinterpret_cast<const __half*>(w13_n + kSq2VecTotalBytes + kSq2VecCodeBytes);

    for (int32_t p = p_beg; p < p_end; ++p) {
        rt_sq2_simt_gate_up_tile<1>(
            w1_c4, w1_sc, w3_c4, w3_sc, x_rot_t, meta, n_tokens, p, 1, u, lane, act_grouped_out);
    }
}

// Wave V4 復元高速 SIMT Gate+Up (SMEM 0 B・バリア 0 回・8/4/2/1 タイル分割、sm < 70 フォールバック用)
__global__ void rt_sq2_grouped_gate_up_only_kernel(
    const uint8_t* __restrict__ sq2_slots,
    const float4* __restrict__ x_rot_t,
    const Sq2GroupedDispatchMeta* __restrict__ meta,
    float* __restrict__ act_grouped_out,
    int32_t n_tokens) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t warp_id = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t u = static_cast<int32_t>(blockIdx.x) * kSq2SimtGateUpNeuronsPerCta + warp_id;

    const int32_t u_idx = static_cast<int32_t>(blockIdx.y);
    const int32_t p_beg = meta->exp_pair_off[u_idx];
    const int32_t p_end = meta->exp_pair_off[u_idx + 1];
    if (p_beg >= p_end) return;

    const int32_t vram_slot = meta->exp_vram_slot[u_idx];
    const uint8_t* exp_base = sq2_slots + static_cast<size_t>(vram_slot) * kSq2ExpertStrideBytes;
    const uint8_t* w13_n = exp_base + kSq2W2ColNormExpertBytes + static_cast<size_t>(u) * kSq2W13NeuronBytes;
    const uint4* w1_c4 = reinterpret_cast<const uint4*>(w13_n);
    const __half* w1_sc = reinterpret_cast<const __half*>(w13_n + kSq2VecCodeBytes);
    const uint4* w3_c4 = reinterpret_cast<const uint4*>(w13_n + kSq2VecTotalBytes);
    const __half* w3_sc = reinterpret_cast<const __half*>(w13_n + kSq2VecTotalBytes + kSq2VecCodeBytes);

    int32_t p = p_beg;
    while (p < p_end) {
        const int32_t rem = p_end - p;
        if (rem >= 5) {
            const int32_t cnt = min(rem, kSq2SimtGateUpMaxTile);
            rt_sq2_simt_gate_up_tile<kSq2SimtGateUpMaxTile>(
                w1_c4, w1_sc, w3_c4, w3_sc, x_rot_t, meta, n_tokens, p, cnt, u, lane, act_grouped_out);
            p += cnt;
        } else if (rem >= 3) {
            const int32_t cnt = min(rem, 4);
            rt_sq2_simt_gate_up_tile<4>(
                w1_c4, w1_sc, w3_c4, w3_sc, x_rot_t, meta, n_tokens, p, cnt, u, lane, act_grouped_out);
            p += cnt;
        } else if (rem >= 2) {
            rt_sq2_simt_gate_up_tile<2>(
                w1_c4, w1_sc, w3_c4, w3_sc, x_rot_t, meta, n_tokens, p, 2, u, lane, act_grouped_out);
            p += 2;
        } else {
            rt_sq2_simt_gate_up_tile<1>(
                w1_c4, w1_sc, w3_c4, w3_sc, x_rot_t, meta, n_tokens, p, 1, u, lane, act_grouped_out);
            p += 1;
        }
    }
}

template <int kTile, int kMaxTile>
__device__ __forceinline__ void rt_sq2_grouped_w2_tile(
    const uint4* __restrict__ blk_codes_u4,
    const __half* __restrict__ blk_scales,
    const float* __restrict__ act_grouped,
    const Sq2GroupedDispatchMeta* __restrict__ meta,
    uint4 (&s_w2_codes)[kSq2W2TileNeurons],
    float (&s_a_tile)[kMaxTile][kSq2W2TileNeurons],
    float (&s_warp_sum)[8][kHadamardBlockElems],
    int32_t blk,
    int32_t u_beg,
    int32_t u_end,
    int32_t nsplit,
    int32_t w2_nsplits,
    int32_t p_base,
    int32_t g_cnt,
    float* __restrict__ y_grouped_splits) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t u_sub = tid >> 3;        // 0..31 (32 neurons/step x 4 steps = 128 neurons/tile)
    const int32_t hw_idx = tid & 7;        // 0..7 (8 dims/thread * 8 threads = 64 Hadamard dims)
    const int32_t lane_half = tid >> 7;    // 0 or 1 (256 threads = 2 x 128 cooperative loaders)
    const int32_t u_load = tid & 127;      // 0..127

    constexpr int kHalfTile = (kTile + 1) / 2;
    const float* my_act[kHalfTile];
    float my_rw[kHalfTile];
    #pragma unroll
    for (int h = 0; h < kHalfTile; ++h) {
        const int32_t g_idx = h * 2 + lane_half;
        const int32_t eff_rank = p_base + ((g_idx < g_cnt) ? g_idx : 0);
        my_act[h] = act_grouped + static_cast<size_t>(eff_rank) * kFfnNeurons;
        my_rw[h] = meta->grouped_rw[eff_rank];
    }

    float acc[kTile][8];
    #pragma unroll
    for (int g = 0; g < kTile; ++g) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[g][j] = 0.0f;
        }
    }

    const uint16_t* s_codes_u16 = reinterpret_cast<const uint16_t*>(s_w2_codes);

    for (int32_t u_base = u_beg; u_base < u_end; u_base += kSq2W2TileNeurons) {
        if (tid < kSq2W2TileNeurons) {
            s_w2_codes[tid] = blk_codes_u4[u_base + tid];
        }
        const float sc_u = __half2float(blk_scales[u_base + u_load]);
        #pragma unroll
        for (int h = 0; h < kHalfTile; ++h) {
            const int32_t g_idx = h * 2 + lane_half;
            if (g_idx < kTile) {
                const float a = my_act[h][u_base + u_load];
                s_a_tile[g_idx][u_load] = (a != 0.0f) ? (a * sc_u * my_rw[h]) : 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int32_t u_loc = step * 32 + u_sub;
            const uint32_t hw = static_cast<uint32_t>(s_codes_u16[u_loc * 8 + hw_idx]);
            const uint32_t m_bits = hw ^ (hw >> 1);
            const float q0 = decode_sq2_masked< 0>(m_bits, hw);
            const float q1 = decode_sq2_masked< 2>(m_bits, hw);
            const float q2 = decode_sq2_masked< 4>(m_bits, hw);
            const float q3 = decode_sq2_masked< 6>(m_bits, hw);
            const float q4 = decode_sq2_masked< 8>(m_bits, hw);
            const float q5 = decode_sq2_masked<10>(m_bits, hw);
            const float q6 = decode_sq2_masked<12>(m_bits, hw);
            const float q7 = decode_sq2_masked<14>(m_bits, hw);

            #pragma unroll
            for (int g = 0; g < kTile; ++g) {
                const float a = s_a_tile[g][u_loc];
                acc[g][0] = fmaf(a, q0, acc[g][0]);
                acc[g][1] = fmaf(a, q1, acc[g][1]);
                acc[g][2] = fmaf(a, q2, acc[g][2]);
                acc[g][3] = fmaf(a, q3, acc[g][3]);
                acc[g][4] = fmaf(a, q4, acc[g][4]);
                acc[g][5] = fmaf(a, q5, acc[g][5]);
                acc[g][6] = fmaf(a, q6, acc[g][6]);
                acc[g][7] = fmaf(a, q7, acc[g][7]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int g = 0; g < kTile; ++g) {
        if (g >= g_cnt) break;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = acc[g][j];
            v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
            if (lane < 8) {
                s_warp_sum[warp_id][lane * 8 + j] = v;
            }
        }
        __syncthreads();
        if (tid < 32) {
            float a = 0.0f;
            float b = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                a += s_warp_sum[w][tid];
                b += s_warp_sum[w][tid + 32];
            }
            #pragma unroll
            for (int len = 1; len < 32; len <<= 1) {
                const float ap = __shfl_xor_sync(0xFFFFFFFFu, a, len);
                const float bp = __shfl_xor_sync(0xFFFFFFFFu, b, len);
                const bool upper = (tid & len) != 0;
                a = upper ? (ap - a) : (a + ap);
                b = upper ? (bp - b) : (b + bp);
            }
            const size_t row_idx = static_cast<size_t>(p_base + g) * static_cast<size_t>(w2_nsplits) +
                                   static_cast<size_t>(nsplit);
            const size_t out_base = row_idx * kLatentDim + static_cast<size_t>(blk) * kHadamardBlockElems;
            y_grouped_splits[out_base + static_cast<size_t>(tid)]      = (a + b) * 0.125f;
            y_grouped_splits[out_base + static_cast<size_t>(tid + 32)] = (a - b) * 0.125f;
        }
        __syncthreads();
    }
}

template <int kMaxTile>
__device__ __forceinline__ void rt_sq2_grouped_w2_dispatch(
    const uint8_t* __restrict__ sq2_slots,
    const float* __restrict__ act_grouped,
    const Sq2GroupedDispatchMeta* __restrict__ meta,
    float* __restrict__ y_grouped_splits,
    int32_t w2_nsplits,
    uint4 (&s_w2_codes)[kSq2W2TileNeurons],
    float (&s_a_tile)[kMaxTile][kSq2W2TileNeurons],
    float (&s_warp_sum)[8][kHadamardBlockElems]) {
    const int32_t blk = static_cast<int32_t>(blockIdx.x);
    const int32_t u_idx = static_cast<int32_t>(blockIdx.y);
    const int32_t nsplit = static_cast<int32_t>(blockIdx.z);
    const int32_t p_beg = meta->exp_pair_off[u_idx];
    const int32_t p_end = meta->exp_pair_off[u_idx + 1];
    if (p_beg >= p_end) return;

    const int32_t neurons_per_split = kFfnNeurons / w2_nsplits;
    const int32_t u_beg = nsplit * neurons_per_split;
    const int32_t u_end = u_beg + neurons_per_split;

    const int32_t vram_slot = meta->exp_vram_slot[u_idx];
    const uint8_t* exp_base = sq2_slots + static_cast<size_t>(vram_slot) * kSq2ExpertStrideBytes;
    const uint8_t* blk_base = exp_base + kSq2W2ColNormExpertBytes + kSq2W13ExpertBytes +
                              static_cast<size_t>(blk) * kSq2W2BlockStrideBytes;
    const uint4* blk_codes_u4 = reinterpret_cast<const uint4*>(blk_base);
    const __half* blk_scales = reinterpret_cast<const __half*>(blk_base + kSq2W2BlockCodesBytes);

    int32_t p = p_beg;
    while (p < p_end) {
        const int32_t rem = p_end - p;
        if constexpr (kMaxTile >= kSq2W2SimtMaxTile) {
            if (rem >= 3) {
                const int32_t cnt = min(rem, kSq2W2SimtMaxTile);
                rt_sq2_grouped_w2_tile<kSq2W2SimtMaxTile, kMaxTile>(
                    blk_codes_u4, blk_scales, act_grouped, meta, s_w2_codes, s_a_tile, s_warp_sum,
                    blk, u_beg, u_end, nsplit, w2_nsplits, p, cnt, y_grouped_splits);
                p += cnt;
                continue;
            }
        }
        if constexpr (kMaxTile >= 2) {
            if (rem >= 2) {
                rt_sq2_grouped_w2_tile<2, kMaxTile>(
                    blk_codes_u4, blk_scales, act_grouped, meta, s_w2_codes, s_a_tile, s_warp_sum,
                    blk, u_beg, u_end, nsplit, w2_nsplits, p, 2, y_grouped_splits);
                p += 2;
                continue;
            }
        }
        rt_sq2_grouped_w2_tile<1, kMaxTile>(
            blk_codes_u4, blk_scales, act_grouped, meta, s_w2_codes, s_a_tile, s_warp_sum,
            blk, u_beg, u_end, nsplit, w2_nsplits, p, 1, y_grouped_splits);
        p += 1;
    }
}

// `max_g <= 1` 専用 W2 (SMEM 4.5 KiB・`KIMI_LAUNCH_BOUNDS(256, 3)` で `sm_121a` 含む全世代スピルゼロ保証、
// 自然レジスタ数 ~44 regs のため sm_70 でも 4-5 CTA/SM の高占有率をそのまま維持)
__global__ KIMI_LAUNCH_BOUNDS(256, 3) void rt_sq2_grouped_w2_fused_fwht_t1_kernel(
    const uint8_t* __restrict__ sq2_slots,
    const float* __restrict__ act_grouped,
    const Sq2GroupedDispatchMeta* __restrict__ meta,
    float* __restrict__ y_grouped_splits,
    int32_t w2_nsplits) {
    __shared__ uint4 s_w2_codes[kSq2W2TileNeurons];
    __shared__ float s_a_tile[1][kSq2W2TileNeurons];
    __shared__ float s_warp_sum[8][kHadamardBlockElems];
    rt_sq2_grouped_w2_dispatch<1>(
        sq2_slots, act_grouped, meta, y_grouped_splits, w2_nsplits, s_w2_codes, s_a_tile, s_warp_sum);
}

// Wave V4 SIMT W2 フォールバック (SMEM 6.0 KiB・4/2/1 厳密タイル分割・スピル 0)
__global__ KIMI_LAUNCH_BOUNDS(256, 3) void rt_sq2_grouped_w2_fused_fwht_kernel(
    const uint8_t* __restrict__ sq2_slots,
    const float* __restrict__ act_grouped,
    const Sq2GroupedDispatchMeta* __restrict__ meta,
    float* __restrict__ y_grouped_splits,
    int32_t w2_nsplits) {
    __shared__ uint4 s_w2_codes[kSq2W2TileNeurons];
    __shared__ float s_a_tile[kSq2W2SimtMaxTile][kSq2W2TileNeurons];
    __shared__ float s_warp_sum[8][kHadamardBlockElems];
    rt_sq2_grouped_w2_dispatch<kSq2W2SimtMaxTile>(
        sq2_slots, act_grouped, meta, y_grouped_splits, w2_nsplits, s_w2_codes, s_a_tile, s_warp_sum);
}

#if KIMI_HAS_WMMA
// ---- Path C (`max_g >= 2`, sm_70+): FP16 WMMA (`16x16x16`) Tensor Core Grouped SQ2 Gate+Up & W2 ----
struct alignas(4) Half2Pack {
    __half h[2];
};
struct alignas(8) Half4Pack {
    __half h[4];
};
struct alignas(16) Half8Pack {
    __half h[8];
};

template <int kBitPos>
__device__ __forceinline__ __half select_sq2_half(
    uint32_t m_bits,
    uint32_t p,
    __half h_neg_hi,
    __half h_neg_lo,
    __half h_pos_lo,
    __half h_pos_hi) {
    const bool is_small = (m_bits & (1u << kBitPos)) != 0u;
    const bool is_pos = (p & (2u << kBitPos)) != 0u;
    return is_pos ? (is_small ? h_pos_lo : h_pos_hi) : (is_small ? h_neg_lo : h_neg_hi);
}

// 16 bit (= 8 要素) を事前算出済み 4 セントロイド `__half` から無乗算・無変換で 128-bit パック展開する。
template <int kBaseBit>
__device__ __forceinline__ void unpack_sq2_8half(
    uint32_t m_bits,
    uint32_t p,
    __half h_neg_hi,
    __half h_neg_lo,
    __half h_pos_lo,
    __half h_pos_hi,
    Half8Pack* dst) {
    Half8Pack pk;
    pk.h[0] = select_sq2_half<kBaseBit +  0>(m_bits, p, h_neg_hi, h_neg_lo, h_pos_lo, h_pos_hi);
    pk.h[1] = select_sq2_half<kBaseBit +  2>(m_bits, p, h_neg_hi, h_neg_lo, h_pos_lo, h_pos_hi);
    pk.h[2] = select_sq2_half<kBaseBit +  4>(m_bits, p, h_neg_hi, h_neg_lo, h_pos_lo, h_pos_hi);
    pk.h[3] = select_sq2_half<kBaseBit +  6>(m_bits, p, h_neg_hi, h_neg_lo, h_pos_lo, h_pos_hi);
    pk.h[4] = select_sq2_half<kBaseBit +  8>(m_bits, p, h_neg_hi, h_neg_lo, h_pos_lo, h_pos_hi);
    pk.h[5] = select_sq2_half<kBaseBit + 10>(m_bits, p, h_neg_hi, h_neg_lo, h_pos_lo, h_pos_hi);
    pk.h[6] = select_sq2_half<kBaseBit + 12>(m_bits, p, h_neg_hi, h_neg_lo, h_pos_lo, h_pos_hi);
    pk.h[7] = select_sq2_half<kBaseBit + 14>(m_bits, p, h_neg_hi, h_neg_lo, h_pos_lo, h_pos_hi);
    *dst = pk;
}

// FP16 WMMA Grouped SQ2 Gate+Up (`dim3(96, n_unique)`, 128 threads = 4 warps, SMEM 22.56 KiB -> 4 CTAs/SM @ sm_70):
//   - warp 0,1 = Gate (W1) neurons [0..15, 16..31], warp 2,3 = Up (W3) neurons [0..15, 16..31]
//   - `G <= 16` トークンを単一 `M=16` タイルで一括処理し、全 56 Hadamard blocks (28 iters x 2 blocks) を
//     FP32 accumulator へ直接累算する (`cos >= 0.99999`, `repeat_bit_diffs == 0`)。
//   - 共有メモリは POD `uint8_t` 生配列でエイリアシングし、旧 nvcc での非トリビアル `__half` union 制約を回避。
__global__ KIMI_LAUNCH_BOUNDS(128, 4) void rt_sq2_grouped_gate_up_wmma_kernel(
    const uint8_t* __restrict__ sq2_slots,
    const float* __restrict__ x_rot,                 // [T, 3584] row-major (`rt_fwht64_input_kernel` 出力)
    const Sq2GroupedDispatchMeta* __restrict__ meta,
    float* __restrict__ act_grouped_out) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700)
    using namespace nvcuda;
    constexpr int32_t kBlkHalfs = kSq2GateUpWmmaNeuronsPerCta * kSq2WmmaSmemRowStride;      // 32 * 72 = 2,304
    constexpr int32_t kBlk1OffHalfs = kBlkHalfs + kSq2WmmaBlk1BankShift;                    // 2,320 (16 B 整列)
    constexpr int32_t kMatHalfs = kBlk1OffHalfs + kBlkHalfs;                                // 4,624
    constexpr size_t  kSmemWBytes = static_cast<size_t>(2 * kMatHalfs) * sizeof(__half);    // 18,496 B
    static_assert(
        kSmemWBytes >= static_cast<size_t>(2 * kSq2WmmaTileM * kSq2GateUpWmmaNeuronsPerCta) * sizeof(float),
        "s_w_raw must be large enough for FP32 epilogue");

    __shared__ alignas(16) __half s_a[kSq2GateUpWmmaBlocksPerIter][kSq2WmmaTileM][kSq2WmmaSmemRowStride];
    __shared__ alignas(16) uint8_t s_w_raw[kSmemWBytes];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id = tid >> 5;   // 0..3
    const int32_t lane = tid & 31;      // 0..31
    const int32_t u_base = static_cast<int32_t>(blockIdx.x) * kSq2GateUpWmmaNeuronsPerCta;
    const int32_t u_idx = static_cast<int32_t>(blockIdx.y);

    const int32_t p_beg = meta->exp_pair_off[u_idx];
    const int32_t p_end = meta->exp_pair_off[u_idx + 1];
    if (p_beg >= p_end) return;

    const int32_t vram_slot = meta->exp_vram_slot[u_idx];
    const uint8_t* exp_base = sq2_slots + static_cast<size_t>(vram_slot) * kSq2ExpertStrideBytes;

    // 128 スレッド = 32 ニューロン x 4 スレッド (`sub_b=0,1` x `half_b=0,1` -> 連続 32 B = 正確 1 L2 セクタ!)
    const int32_t n_loc = tid >> 2;         // 0..31
    const int32_t t_in_n = tid & 3;         // 0..3
    const int32_t sub_b = t_in_n >> 1;      // 0 or 1
    const int32_t half_b = t_in_n & 1;      // 0 or 1
    const uint8_t* w13_n = exp_base + kSq2W2ColNormExpertBytes +
                           static_cast<size_t>(u_base + n_loc) * kSq2W13NeuronBytes;
    const uint2* w1_u2 = reinterpret_cast<const uint2*>(w13_n);
    const __half* w1_sc_n = reinterpret_cast<const __half*>(w13_n + kSq2VecCodeBytes);
    const uint2* w3_u2 = reinterpret_cast<const uint2*>(w13_n + kSq2VecTotalBytes);
    const __half* w3_sc_n = reinterpret_cast<const __half*>(w13_n + kSq2VecTotalBytes + kSq2VecCodeBytes);

    __half* const s_w1_b0 = reinterpret_cast<__half*>(s_w_raw);
    __half* const s_w1_b1 = s_w1_b0 + kBlk1OffHalfs;
    __half* const s_w3_b0 = s_w1_b0 + kMatHalfs;
    __half* const s_w3_b1 = s_w3_b0 + kBlk1OffHalfs;
    __half* const dst_w1 = ((sub_b == 0) ? s_w1_b0 : s_w1_b1) + n_loc * kSq2WmmaSmemRowStride + half_b * 32;
    __half* const dst_w3 = ((sub_b == 0) ? s_w3_b0 : s_w3_b1) + n_loc * kSq2WmmaSmemRowStride + half_b * 32;

    const __half* const warp_w_b0 = ((warp_id < 2) ? s_w1_b0 : s_w3_b0) +
                                    ((warp_id & 1) * kSq2WmmaTileN) * kSq2WmmaSmemRowStride;
    const __half* const warp_w_b1 = ((warp_id < 2) ? s_w1_b1 : s_w3_b1) +
                                    ((warp_id & 1) * kSq2WmmaTileN) * kSq2WmmaSmemRowStride;

    const int32_t lane_sub_b = lane >> 4;          // 0 or 1
    const int32_t lane_col4 = (lane & 15) * 4;     // 0, 4, ..., 60
    const __half h_zero = __float2half(0.0f);
    Half4Pack zero4;
    zero4.h[0] = h_zero;
    zero4.h[1] = h_zero;
    zero4.h[2] = h_zero;
    zero4.h[3] = h_zero;

    for (int32_t p = p_beg; p < p_end; p += kSq2WmmaTileM) {
        const int32_t g_cnt = min(kSq2WmmaTileM, p_end - p);
        const float4* my_x4[4];
        #pragma unroll
        for (int idx = 0; idx < 4; ++idx) {
            const int32_t g = warp_id + idx * 4;
            const int32_t tok = (g < g_cnt) ? meta->grouped_tok[p + g] : 0;
            my_x4[idx] = reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(tok) * kLatentDim);
        }

        // パディング行 (`g_cnt .. 15`) は 1 回だけゼロ初期化し、28 回ループ内の無駄な読込を排除
        for (int32_t g = g_cnt + warp_id; g < kSq2WmmaTileM; g += 4) {
            *reinterpret_cast<Half4Pack*>(&s_a[lane_sub_b][g][lane_col4]) = zero4;
        }

        wmma::fragment<wmma::accumulator, kSq2WmmaTileM, kSq2WmmaTileN, kSq2WmmaTileK, float> frag_c;
        wmma::fill_fragment(frag_c, 0.0f);

        for (int32_t blk2 = 0; blk2 < kHadamardBlocksPerVec; blk2 += kSq2GateUpWmmaBlocksPerIter) {
            // Phase 1A: 100% コアレス `LDG.128` -> バンク競合ゼロ `STS.64` で `s_a[0..1][0..g_cnt-1]` 充填
            #pragma unroll
            for (int idx = 0; idx < 4; ++idx) {
                const int32_t g = warp_id + idx * 4;
                if (g < g_cnt) {
                    const float4 xv = my_x4[idx][static_cast<size_t>(blk2) * 16u + static_cast<size_t>(lane)];
                    Half4Pack hp;
                    hp.h[0] = __float2half(xv.x);
                    hp.h[1] = __float2half(xv.y);
                    hp.h[2] = __float2half(xv.z);
                    hp.h[3] = __float2half(xv.w);
                    *reinterpret_cast<Half4Pack*>(&s_a[lane_sub_b][g][lane_col4]) = hp;
                }
            }

            // Phase 1B: 32 ニューロン分の W1/W3 を 32 B L2 セクタ単位で読込 -> 4 セントロイド事前算出 -> 無競合 `STS.128`
            const int32_t blk_cur = blk2 + sub_b;
            const size_t code_idx = static_cast<size_t>(blk_cur) * 2u + static_cast<size_t>(half_b);
            const uint2 c1 = w1_u2[code_idx];
            const uint2 c3 = w3_u2[code_idx];
            const float sc1 = __half2float(w1_sc_n[blk_cur]);
            const float sc3 = __half2float(w3_sc_n[blk_cur]);

            {
                const __half h_nh = __float2half(-1.5104176f * sc1);
                const __half h_nl = __float2half(-0.4527800f * sc1);
                const __half h_pl = __float2half( 0.4527800f * sc1);
                const __half h_ph = __float2half( 1.5104176f * sc1);
                const uint32_t m0 = c1.x ^ (c1.x >> 1);
                const uint32_t m1 = c1.y ^ (c1.y >> 1);
                unpack_sq2_8half< 0>(m0, c1.x, h_nh, h_nl, h_pl, h_ph, reinterpret_cast<Half8Pack*>(dst_w1 +  0));
                unpack_sq2_8half<16>(m0, c1.x, h_nh, h_nl, h_pl, h_ph, reinterpret_cast<Half8Pack*>(dst_w1 +  8));
                unpack_sq2_8half< 0>(m1, c1.y, h_nh, h_nl, h_pl, h_ph, reinterpret_cast<Half8Pack*>(dst_w1 + 16));
                unpack_sq2_8half<16>(m1, c1.y, h_nh, h_nl, h_pl, h_ph, reinterpret_cast<Half8Pack*>(dst_w1 + 24));
            }
            {
                const __half h_nh = __float2half(-1.5104176f * sc3);
                const __half h_nl = __float2half(-0.4527800f * sc3);
                const __half h_pl = __float2half( 0.4527800f * sc3);
                const __half h_ph = __float2half( 1.5104176f * sc3);
                const uint32_t m0 = c3.x ^ (c3.x >> 1);
                const uint32_t m1 = c3.y ^ (c3.y >> 1);
                unpack_sq2_8half< 0>(m0, c3.x, h_nh, h_nl, h_pl, h_ph, reinterpret_cast<Half8Pack*>(dst_w3 +  0));
                unpack_sq2_8half<16>(m0, c3.x, h_nh, h_nl, h_pl, h_ph, reinterpret_cast<Half8Pack*>(dst_w3 +  8));
                unpack_sq2_8half< 0>(m1, c3.y, h_nh, h_nl, h_pl, h_ph, reinterpret_cast<Half8Pack*>(dst_w3 + 16));
                unpack_sq2_8half<16>(m1, c3.y, h_nh, h_nl, h_pl, h_ph, reinterpret_cast<Half8Pack*>(dst_w3 + 24));
            }
            __syncthreads();

            // Phase 2: 8 WMMA K-steps (2 blocks x 4 steps) をダブルバッファ先読みで Tensor Core 連続投入
            wmma::fragment<wmma::matrix_a, kSq2WmmaTileM, kSq2WmmaTileN, kSq2WmmaTileK, __half, wmma::row_major> fa0, fa1;
            wmma::fragment<wmma::matrix_b, kSq2WmmaTileM, kSq2WmmaTileN, kSq2WmmaTileK, __half, wmma::col_major> fb0, fb1;
            #pragma unroll
            for (int sb = 0; sb < kSq2GateUpWmmaBlocksPerIter; ++sb) {
                const __half* const wb = (sb == 0) ? warp_w_b0 : warp_w_b1;
                wmma::load_matrix_sync(fa0, &s_a[sb][0][ 0], static_cast<unsigned int>(kSq2WmmaSmemRowStride));
                wmma::load_matrix_sync(fb0, wb +  0,         static_cast<unsigned int>(kSq2WmmaSmemRowStride));
                wmma::load_matrix_sync(fa1, &s_a[sb][0][16], static_cast<unsigned int>(kSq2WmmaSmemRowStride));
                wmma::load_matrix_sync(fb1, wb + 16,         static_cast<unsigned int>(kSq2WmmaSmemRowStride));
                wmma::mma_sync(frag_c, fa0, fb0, frag_c);

                wmma::load_matrix_sync(fa0, &s_a[sb][0][32], static_cast<unsigned int>(kSq2WmmaSmemRowStride));
                wmma::load_matrix_sync(fb0, wb + 32,         static_cast<unsigned int>(kSq2WmmaSmemRowStride));
                wmma::mma_sync(frag_c, fa1, fb1, frag_c);

                wmma::load_matrix_sync(fa1, &s_a[sb][0][48], static_cast<unsigned int>(kSq2WmmaSmemRowStride));
                wmma::load_matrix_sync(fb1, wb + 48,         static_cast<unsigned int>(kSq2WmmaSmemRowStride));
                wmma::mma_sync(frag_c, fa0, fb0, frag_c);
                wmma::mma_sync(frag_c, fa1, fb1, frag_c);
            }
            __syncthreads();
        }

        // Epilogue: `s_w_raw` を FP32 `s_gate[16][32]` + `s_up[16][32]` へ再利用 -> SiTU-GLU -> コアレス書出し
        float* const s_gate = reinterpret_cast<float*>(s_w_raw);
        float* const s_up = s_gate + (kSq2WmmaTileM * kSq2GateUpWmmaNeuronsPerCta);
        float* const warp_epi_dst = ((warp_id < 2) ? s_gate : s_up) + ((warp_id & 1) * kSq2WmmaTileN);
        wmma::store_matrix_sync(
            warp_epi_dst, frag_c, static_cast<unsigned int>(kSq2GateUpWmmaNeuronsPerCta), wmma::mem_row_major);
        __syncthreads();

        for (int32_t g = warp_id; g < g_cnt; g += 4) {
            const int32_t idx_smem = g * kSq2GateUpWmmaNeuronsPerCta + lane;
            const float act = eval_situ_glu(s_gate[idx_smem], s_up[idx_smem]);
            act_grouped_out[static_cast<size_t>(p + g) * kFfnNeurons + static_cast<size_t>(u_base + lane)] = act;
        }
        if (p + kSq2WmmaTileM < p_end) {
            __syncthreads();
        }
    }
#else
    (void)sq2_slots;
    (void)x_rot;
    (void)meta;
    (void)act_grouped_out;
#endif
}

// FP16 WMMA Grouped SQ2 W2 + 4-Warp 並列 FP32 FWHT64 (`dim3(56, n_unique, w2_nsplits)`, 128 threads, SMEM 11.25 KiB):
//   - warp 0..3 が Hadamard block 64 列を [0..15, 16..31, 32..47, 48..63] 分担し、1024 B 一括コアレス `LDG.64`
//     + 無変換 4 定数展開 (`__float2half` 0 回/W2 コード!) + 無競合 `STS.128` で `s_b[64][72]` へ展開。
//   - `route_w` は FP16 化前に乗算せず、WMMA 完了後の FP32 FWHT64 へ `* (grouped_rw[p + g] * 0.125f)` として融合し
//     極小ルーティング重みでの FP16 アンダーフローを構造的にゼロ化。
__global__ KIMI_LAUNCH_BOUNDS(128, 4) void rt_sq2_grouped_w2_wmma_fused_fwht_kernel(
    const uint8_t* __restrict__ sq2_slots,
    const float* __restrict__ act_grouped,
    const Sq2GroupedDispatchMeta* __restrict__ meta,
    float* __restrict__ y_grouped_splits,
    int32_t w2_nsplits) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700)
    using namespace nvcuda;
    constexpr size_t kSmemBBytes = static_cast<size_t>(kSq2W2WmmaTileNeurons * kSq2WmmaSmemRowStride) * sizeof(__half); // 9,216 B
    static_assert(
        kSmemBBytes >= static_cast<size_t>(kSq2WmmaTileM * kHadamardBlockElems) * sizeof(float),
        "s_b_raw must be large enough for FP32 FWHT epilogue");

    __shared__ alignas(16) __half s_a[kSq2WmmaTileM][kSq2WmmaSmemRowStride];
    __shared__ alignas(16) uint8_t s_b_raw[kSmemBBytes];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id = tid >> 5;   // 0..3
    const int32_t lane = tid & 31;      // 0..31
    const int32_t blk = static_cast<int32_t>(blockIdx.x);
    const int32_t u_idx = static_cast<int32_t>(blockIdx.y);
    const int32_t nsplit = static_cast<int32_t>(blockIdx.z);

    const int32_t p_beg = meta->exp_pair_off[u_idx];
    const int32_t p_end = meta->exp_pair_off[u_idx + 1];
    if (p_beg >= p_end) return;

    const int32_t neurons_per_split = kFfnNeurons / w2_nsplits;  // 3072 / 1536 / 768 (全て 64 の倍数)
    const int32_t u_beg = nsplit * neurons_per_split;
    const int32_t u_end = u_beg + neurons_per_split;

    const int32_t vram_slot = meta->exp_vram_slot[u_idx];
    const uint8_t* exp_base = sq2_slots + static_cast<size_t>(vram_slot) * kSq2ExpertStrideBytes;
    const uint8_t* blk_base = exp_base + kSq2W2ColNormExpertBytes + kSq2W13ExpertBytes +
                              static_cast<size_t>(blk) * kSq2W2BlockStrideBytes;
    const uint2* blk_codes_u2 = reinterpret_cast<const uint2*>(blk_base);
    const __half* blk_scales = reinterpret_cast<const __half*>(blk_base + kSq2W2BlockCodesBytes);

    __half* const s_b = reinterpret_cast<__half*>(s_b_raw);
    const int32_t u_loc = tid >> 1;    // 0..63
    const int32_t half_d = tid & 1;    // 0 or 1
    __half* const dst_b = s_b + u_loc * kSq2WmmaSmemRowStride + half_d * 32;

    // 4 個の無スケール 2-bit セントロイドをループ外へ完全昇格 (`__float2half` 0 回/コード!)
    const __half h_neg_hi = __float2half(-1.5104176f);
    const __half h_neg_lo = __float2half(-0.4527800f);
    const __half h_pos_lo = __float2half( 0.4527800f);
    const __half h_pos_hi = __float2half( 1.5104176f);
    const __half h_zero = __float2half(0.0f);
    Half2Pack zero2;
    zero2.h[0] = h_zero;
    zero2.h[1] = h_zero;

    for (int32_t p = p_beg; p < p_end; p += kSq2WmmaTileM) {
        const int32_t g_cnt = min(kSq2WmmaTileM, p_end - p);
        const float* my_act[4];
        #pragma unroll
        for (int idx = 0; idx < 4; ++idx) {
            const int32_t g = warp_id + idx * 4;
            const int32_t eff_rank = p + ((g < g_cnt) ? g : 0);
            my_act[idx] = act_grouped + static_cast<size_t>(eff_rank) * kFfnNeurons;
        }

        for (int32_t g = g_cnt + warp_id; g < kSq2WmmaTileM; g += 4) {
            *reinterpret_cast<Half2Pack*>(&s_a[g][lane * 2]) = zero2;
        }

        wmma::fragment<wmma::accumulator, kSq2WmmaTileM, kSq2WmmaTileN, kSq2WmmaTileK, float> frag_c;
        wmma::fill_fragment(frag_c, 0.0f);

        for (int32_t u_base = u_beg; u_base < u_end; u_base += kSq2W2WmmaTileNeurons) {
            // Phase 1A: 128 スレッド全員で 64 ニューロン x 16 B = 1024 B 連続 `LDG.64` -> 無競合 `STS.128`
            const uint2 code2 = blk_codes_u2[static_cast<size_t>(u_base) * 2u + static_cast<size_t>(tid)];
            const uint32_t m0 = code2.x ^ (code2.x >> 1);
            const uint32_t m1 = code2.y ^ (code2.y >> 1);
            unpack_sq2_8half< 0>(m0, code2.x, h_neg_hi, h_neg_lo, h_pos_lo, h_pos_hi, reinterpret_cast<Half8Pack*>(dst_b +  0));
            unpack_sq2_8half<16>(m0, code2.x, h_neg_hi, h_neg_lo, h_pos_lo, h_pos_hi, reinterpret_cast<Half8Pack*>(dst_b +  8));
            unpack_sq2_8half< 0>(m1, code2.y, h_neg_hi, h_neg_lo, h_pos_lo, h_pos_hi, reinterpret_cast<Half8Pack*>(dst_b + 16));
            unpack_sq2_8half<16>(m1, code2.y, h_neg_hi, h_neg_lo, h_pos_lo, h_pos_hi, reinterpret_cast<Half8Pack*>(dst_b + 24));

            // Phase 1B: 4 warps x 32 lanes (`float2` コアレス読込) で `act * blk_scales` を無競合 `STS.32`
            const int32_t u_pair = u_base + lane * 2;
            const float sc0 = __half2float(blk_scales[u_pair + 0]);
            const float sc1 = __half2float(blk_scales[u_pair + 1]);
            #pragma unroll
            for (int idx = 0; idx < 4; ++idx) {
                const int32_t g = warp_id + idx * 4;
                if (g < g_cnt) {
                    const float2 a2 = *reinterpret_cast<const float2*>(my_act[idx] + u_pair);
                    Half2Pack hp;
                    hp.h[0] = __float2half(a2.x * sc0);
                    hp.h[1] = __float2half(a2.y * sc1);
                    *reinterpret_cast<Half2Pack*>(&s_a[g][lane * 2]) = hp;
                }
            }
            __syncthreads();

            // Phase 2: 4 WMMA K-steps (`k = 0, 16, 32, 48`) ダブルバッファ先読み実行
            const int32_t col_off = warp_id * kSq2WmmaTileN;
            wmma::fragment<wmma::matrix_a, kSq2WmmaTileM, kSq2WmmaTileN, kSq2WmmaTileK, __half, wmma::row_major> fa0, fa1;
            wmma::fragment<wmma::matrix_b, kSq2WmmaTileM, kSq2WmmaTileN, kSq2WmmaTileK, __half, wmma::row_major> fb0, fb1;

            wmma::load_matrix_sync(fa0, &s_a[0][ 0], static_cast<unsigned int>(kSq2WmmaSmemRowStride));
            wmma::load_matrix_sync(fb0, s_b +  0 * kSq2WmmaSmemRowStride + col_off, static_cast<unsigned int>(kSq2WmmaSmemRowStride));
            wmma::load_matrix_sync(fa1, &s_a[0][16], static_cast<unsigned int>(kSq2WmmaSmemRowStride));
            wmma::load_matrix_sync(fb1, s_b + 16 * kSq2WmmaSmemRowStride + col_off, static_cast<unsigned int>(kSq2WmmaSmemRowStride));
            wmma::mma_sync(frag_c, fa0, fb0, frag_c);

            wmma::load_matrix_sync(fa0, &s_a[0][32], static_cast<unsigned int>(kSq2WmmaSmemRowStride));
            wmma::load_matrix_sync(fb0, s_b + 32 * kSq2WmmaSmemRowStride + col_off, static_cast<unsigned int>(kSq2WmmaSmemRowStride));
            wmma::mma_sync(frag_c, fa1, fb1, frag_c);

            wmma::load_matrix_sync(fa1, &s_a[0][48], static_cast<unsigned int>(kSq2WmmaSmemRowStride));
            wmma::load_matrix_sync(fb1, s_b + 48 * kSq2WmmaSmemRowStride + col_off, static_cast<unsigned int>(kSq2WmmaSmemRowStride));
            wmma::mma_sync(frag_c, fa0, fb0, frag_c);
            wmma::mma_sync(frag_c, fa1, fb1, frag_c);
            __syncthreads();
        }

        // Epilogue: `s_b_raw` を FP32 `s_out[16][64]` へ再利用 -> 4 warp 並列 FP32 FWHT64 + `route_w * 0.125f` 融合出力
        float* const s_out = reinterpret_cast<float*>(s_b_raw);
        wmma::store_matrix_sync(
            s_out + warp_id * kSq2WmmaTileN, frag_c, static_cast<unsigned int>(kHadamardBlockElems), wmma::mem_row_major);
        __syncthreads();

        for (int32_t g = warp_id; g < g_cnt; g += 4) {
            const float* row_ptr = s_out + g * kHadamardBlockElems;
            float a = row_ptr[lane];
            float b = row_ptr[lane + 32];
            #pragma unroll
            for (int len = 1; len < 32; len <<= 1) {
                const float ap = __shfl_xor_sync(0xFFFFFFFFu, a, len);
                const float bp = __shfl_xor_sync(0xFFFFFFFFu, b, len);
                const bool upper = (lane & len) != 0;
                a = upper ? (ap - a) : (a + ap);
                b = upper ? (bp - b) : (b + bp);
            }
            const float scale = meta->grouped_rw[p + g] * 0.125f;
            const size_t row_idx = static_cast<size_t>(p + g) * static_cast<size_t>(w2_nsplits) +
                                   static_cast<size_t>(nsplit);
            const size_t out_base = row_idx * kLatentDim + static_cast<size_t>(blk) * kHadamardBlockElems;
            y_grouped_splits[out_base + static_cast<size_t>(lane)]      = (a + b) * scale;
            y_grouped_splits[out_base + static_cast<size_t>(lane + 32)] = (a - b) * scale;
        }
        if (p + kSq2WmmaTileM < p_end) {
            __syncthreads();
        }
    }
#else
    (void)sq2_slots;
    (void)act_grouped;
    (void)meta;
    (void)y_grouped_splits;
    (void)w2_nsplits;
#endif
}
#endif  // KIMI_HAS_WMMA

// 集約済み W2 出力をトークン毎の固定昇順 (`slot = 0..k_active-1`, `sp = 0..w2_nsplits-1`) で
// 決定的加算する (atomicAdd ゼロ、`bit_diffs == 0` 再現性保証)。
__global__ void rt_reduce_grouped_y_kernel(
    const float* __restrict__ y_grouped_splits,
    const Sq2GroupedDispatchMeta* __restrict__ meta,
    float* __restrict__ y_out,
    int32_t k_active,
    int32_t w2_nsplits) {
    const int32_t d = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t tok = static_cast<int32_t>(blockIdx.y);
    if (d >= kLatentDim) return;

    float sum = 0.0f;
    const int32_t base_pair = tok * k_active;
    for (int32_t slot = 0; slot < k_active; ++slot) {
        const int32_t rank = meta->pair_to_grouped_rank[base_pair + slot];
        if (rank < 0) continue;
        for (int32_t sp = 0; sp < w2_nsplits; ++sp) {
            const size_t row = static_cast<size_t>(rank) * static_cast<size_t>(w2_nsplits) + static_cast<size_t>(sp);
            sum += y_grouped_splits[row * kLatentDim + static_cast<size_t>(d)];
        }
    }
    y_out[static_cast<size_t>(tok) * kLatentDim + static_cast<size_t>(d)] = sum;
}

// Fine VRAM LRU ミス分散コピーカーネル (1 回の連続 H2D DMA + 1 回のデバイス内 uint4 並列コピー):
//   - 数千回の細かい `cudaMemcpyAsync` (2,688 B/回) による CUDA API 起動遅延を排除する。
//   - 妥当性: `dst_slots[0..n_misses-1]` は `fine_lru.lookup_or_allocate_pinned()` が
//     同一バッチ内の全ユニークミスへ互いに素なスロット番号を割り当てるため書き込み競合ゼロ。
//   - 整列性: `cudaMalloc` 256 B 整列かつ `kFineNeuronRecordBytes = 2,688 = 168 * 16 B` のため
//     全スロットが 16 B (`uint4`) 整列を常に満たす。
__global__ void rt_scatter_fine_records_kernel(
    const uint8_t* __restrict__ src_staging,     // [n_misses, kFineNeuronRecordBytes]
    uint8_t* __restrict__ dst_cache,             // [fine_cache_cap, kFineNeuronRecordBytes]
    const int32_t* __restrict__ dst_slots,       // [n_misses] -> [0, fine_cache_cap)
    int32_t n_misses) {
    const int32_t miss_idx = static_cast<int32_t>(blockIdx.x);
    if (miss_idx >= n_misses) return;
    const int32_t dst_slot = dst_slots[miss_idx];
    if (dst_slot < 0) return;

    const uint4* src_u4 = reinterpret_cast<const uint4*>(
        src_staging + static_cast<size_t>(miss_idx) * kFineNeuronRecordBytes);
    uint4* dst_u4 = reinterpret_cast<uint4*>(
        dst_cache + static_cast<size_t>(dst_slot) * kFineNeuronRecordBytes);

    for (size_t i = static_cast<size_t>(threadIdx.x); i < kFineRecordUint4Count;
         i += static_cast<size_t>(blockDim.x)) {
        dst_u4[i] = src_u4[i];
    }
}

// ============================================================================
// Production NVFP4 6,048 B/Neuron Unit Kernels (`KISNV7N4`, sm_70 + sm_86 両対応)
//   - Stage 1 (`rt_nvfp4_unit_gate_up_situ_kernel`):
//       1 warp (32 lanes) = 1 アクティブニューロン。VRAM ユニットキャッシュ
//       `unit_cache[slot_id, 6048]` を `slot_unit_idx[T, K, M]` 経由で参照し、
//       __shfl_sync FP4 E2M1 LUT + shared-memory FP8 E4M3fn LUT + exact SiTU-GLU
//       (beta1=4.0, beta2=25.0) を計算する。
//   - Stage 2 (`rt_nvfp4_unit_wdown_splits_kernel`):
//       FP32 `atomicAdd` を一切使わず `y_splits[T, kWdownExpertSplits, 3584]` へ
//       独立書出しし、Stage 3 の既存 `rt_reduce_y_splits_kernel` で固定順加算する。
//       全スレッドがトークン独立のため T=1 vs T=K 検証バッチで完全ビット一致。
// ============================================================================
__global__ void rt_nvfp4_unit_gate_up_situ_kernel(
    const uint8_t* __restrict__ unit_cache,   // [cache_cap, 6048]
    const int32_t* __restrict__ slot_unit_idx,// [T, K, M] -> cache slot (<0 はスキップ)
    const float* __restrict__ scales2,        // [n_experts, 3] (w1_s2, w3_s2, w2_s2)
    const float* __restrict__ x_in,           // [T, 3584]
    const int32_t* __restrict__ exp_ids,      // [T, K] (<0 は非担当スロット)
    float* __restrict__ act_out,              // [T, K, M]
    int32_t m_active,
    int32_t k_active) {
    __shared__ float s_fp8[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        s_fp8[i] = kimi_v7::decode_nvfp4_fp8_e4m3fn(static_cast<uint8_t>(i));
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp_in_cta = threadIdx.x >> 5;
    const int warps_per_cta = blockDim.x >> 5;
    const int m_idx = blockIdx.x * warps_per_cta + warp_in_cta;
    if (m_idx >= m_active) return;

    const int slot = blockIdx.y;
    const int tok = blockIdx.z;
    const int pair_idx = tok * k_active + slot;
    const int e = exp_ids[pair_idx];
    if (e < 0) return;

    const size_t flat_m = static_cast<size_t>(pair_idx) * static_cast<size_t>(m_active) + static_cast<size_t>(m_idx);
    const int32_t uid = slot_unit_idx[flat_m];
    if (uid < 0) {
        if (lane == 0) act_out[flat_m] = 0.0f;
        return;
    }

    // 1-cycle warp-register FP4 E2M1 LUT (lane 0..15 が 16 エントリを保持、sm_70/sm_86 両互換)
    const float my_fp4 = kimi_v7::decode_nvfp4_e2m1(lane & 15);

    const uint8_t* rec = unit_cache + static_cast<size_t>(uid) * kimi_v7::kNvfp4NeuronRecordBytes;
    const uint8_t* w1_nib = rec + kimi_v7::kNvfp4OffW1NibBytes;
    const uint8_t* w1_sc  = rec + kimi_v7::kNvfp4OffW1ScBytes;
    const uint8_t* w3_nib = rec + kimi_v7::kNvfp4OffW3NibBytes;
    const uint8_t* w3_sc  = rec + kimi_v7::kNvfp4OffW3ScBytes;
    const float* x_tok = x_in + static_cast<size_t>(tok) * kLatentDim;

    float sum_g = 0.0f;
    float sum_u = 0.0f;

    #pragma unroll
    for (int blk = lane; blk < kimi_v7::kNvfp4ScalesPerVecBytes; blk += 32) {
        const float sc1 = s_fp8[w1_sc[blk]];
        const float sc3 = s_fp8[w3_sc[blk]];
        const uint2 p1 = *reinterpret_cast<const uint2*>(w1_nib + blk * 8);
        const uint2 p3 = *reinterpret_cast<const uint2*>(w3_nib + blk * 8);
        const float4 x0 = *reinterpret_cast<const float4*>(x_tok + blk * 16 + 0);
        const float4 x1 = *reinterpret_cast<const float4*>(x_tok + blk * 16 + 4);
        const float4 x2 = *reinterpret_cast<const float4*>(x_tok + blk * 16 + 8);
        const float4 x3 = *reinterpret_cast<const float4*>(x_tok + blk * 16 + 12);

        float dot1 = 0.0f;
        float dot3 = 0.0f;

        dot1 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p1.x >>  0) & 0xFu), x0.x, dot1);
        dot1 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p1.x >>  4) & 0xFu), x0.y, dot1);
        dot1 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p1.x >>  8) & 0xFu), x0.z, dot1);
        dot1 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p1.x >> 12) & 0xFu), x0.w, dot1);
        dot1 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p1.x >> 16) & 0xFu), x1.x, dot1);
        dot1 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p1.x >> 20) & 0xFu), x1.y, dot1);
        dot1 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p1.x >> 24) & 0xFu), x1.z, dot1);
        dot1 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p1.x >> 28) & 0xFu), x1.w, dot1);

        dot3 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p3.x >>  0) & 0xFu), x0.x, dot3);
        dot3 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p3.x >>  4) & 0xFu), x0.y, dot3);
        dot3 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p3.x >>  8) & 0xFu), x0.z, dot3);
        dot3 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p3.x >> 12) & 0xFu), x0.w, dot3);
        dot3 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p3.x >> 16) & 0xFu), x1.x, dot3);
        dot3 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p3.x >> 20) & 0xFu), x1.y, dot3);
        dot3 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p3.x >> 24) & 0xFu), x1.z, dot3);
        dot3 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p3.x >> 28) & 0xFu), x1.w, dot3);

        dot1 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p1.y >>  0) & 0xFu), x2.x, dot1);
        dot1 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p1.y >>  4) & 0xFu), x2.y, dot1);
        dot1 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p1.y >>  8) & 0xFu), x2.z, dot1);
        dot1 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p1.y >> 12) & 0xFu), x2.w, dot1);
        dot1 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p1.y >> 16) & 0xFu), x3.x, dot1);
        dot1 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p1.y >> 20) & 0xFu), x3.y, dot1);
        dot1 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p1.y >> 24) & 0xFu), x3.z, dot1);
        dot1 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p1.y >> 28) & 0xFu), x3.w, dot1);

        dot3 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p3.y >>  0) & 0xFu), x2.x, dot3);
        dot3 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p3.y >>  4) & 0xFu), x2.y, dot3);
        dot3 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p3.y >>  8) & 0xFu), x2.z, dot3);
        dot3 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p3.y >> 12) & 0xFu), x2.w, dot3);
        dot3 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p3.y >> 16) & 0xFu), x3.x, dot3);
        dot3 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p3.y >> 20) & 0xFu), x3.y, dot3);
        dot3 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p3.y >> 24) & 0xFu), x3.z, dot3);
        dot3 = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4, (p3.y >> 28) & 0xFu), x3.w, dot3);

        sum_g = fmaf(dot1, sc1, sum_g);
        sum_u = fmaf(dot3, sc3, sum_u);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_g += __shfl_down_sync(0xFFFFFFFFu, sum_g, off);
        sum_u += __shfl_down_sync(0xFFFFFFFFu, sum_u, off);
    }

    if (lane == 0) {
        const float g_final = sum_g * scales2[e * 3 + 0];
        const float u_final = sum_u * scales2[e * 3 + 1];
        act_out[flat_m] = kimi_v7::eval_nvfp4_situ_glu(g_final, u_final);
    }
}

__global__ void rt_nvfp4_unit_wdown_splits_kernel(
    const uint8_t* __restrict__ unit_cache,   // [cache_cap, 6048]
    const int32_t* __restrict__ slot_unit_idx,// [T, K, M]
    const float* __restrict__ scales2,        // [n_experts, 3]
    const float* __restrict__ act_in,         // [T, K, M]
    const int32_t* __restrict__ exp_ids,      // [T, K]
    const float* __restrict__ route_w,        // [T, K]
    float* __restrict__ y_splits_out,         // [T, kWdownExpertSplits, 3584] (atomicAdd ゼロ)
    int32_t m_active,
    int32_t k_active) {
    __shared__ float s_fp8[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        s_fp8[i] = kimi_v7::decode_nvfp4_fp8_e4m3fn(static_cast<uint8_t>(i));
    }
    __syncthreads();

    const int d = blockIdx.x * kimi_v7::kNvfp4WdownTileDims + threadIdx.x;  // 0..3583
    const int split_id = blockIdx.y;                                        // 0..7
    const int tok = blockIdx.z;

    const float my_fp4 = kimi_v7::decode_nvfp4_e2m1(threadIdx.x & 15);
    const int nib_byte_off = d >> 1;
    const int nib_shift = (d & 1) << 2;
    const int blk_idx = d >> 4;  // d / 16

    const int slots_per_split = (k_active + kWdownExpertSplits - 1) / kWdownExpertSplits;
    const int s_beg = split_id * slots_per_split;
    const int s_end = min(k_active, s_beg + slots_per_split);

    float acc = 0.0f;
    for (int slot = s_beg; slot < s_end; ++slot) {
        const int pair_idx = tok * k_active + slot;
        const int e = exp_ids[pair_idx];
        if (e < 0) continue;
        const float coeff = route_w[pair_idx] * scales2[e * 3 + 2];
        const size_t pair_m_base = static_cast<size_t>(pair_idx) * static_cast<size_t>(m_active);

        float exp_acc = 0.0f;
        for (int m = 0; m < m_active; ++m) {
            const size_t flat_m = pair_m_base + static_cast<size_t>(m);
            const int32_t uid = slot_unit_idx[flat_m];
            if (uid < 0) continue;
            const uint8_t* rec = unit_cache + static_cast<size_t>(uid) * kimi_v7::kNvfp4NeuronRecordBytes;
            const uint8_t b = rec[kimi_v7::kNvfp4OffW2NibBytes + static_cast<size_t>(nib_byte_off)];
            const int nib = (b >> nib_shift) & 0x0F;
            const float w_q = __shfl_sync(0xFFFFFFFFu, my_fp4, nib);
            const float sc = s_fp8[rec[kimi_v7::kNvfp4OffW2ScBytes + static_cast<size_t>(blk_idx)]];
            exp_acc = fmaf(act_in[flat_m] * sc, w_q, exp_acc);
        }
        acc = fmaf(exp_acc, coeff, acc);
    }

    const size_t split_base = (static_cast<size_t>(tok) * kWdownExpertSplits + static_cast<size_t>(split_id)) * kLatentDim;
    y_splits_out[split_base + static_cast<size_t>(d)] = acc;
}

// ============================================================================
// スキャン耐性付き頻度保護 VRAM キャッシュ索引 (SQ2 厳密頻度表 + Fine 1 MiB CLOCK スケッチ)
// 設計理由 (Why this defeats the 92-layer Belady scan cliff):
//   - 92 層の 1 ラウンド合計ユニークエキスパート数 (~6,737) が VRAM 容量 (~4,597) を上回る場合、
//     単純 LRU は Layer 1 のエントリが Layer 92 終了前に必ず追い出され 0% ヒットへ墜落する。
//   - そこで同一連続 VRAM 配列 `[0..cap-1]` を以下 2 領域へ論理分割する (CUDA カーネル無改変):
//       1) Protected Hot Zone `[0 .. hot_cap - 1]` (`cap - scratch_cap` スロット)
//       2) Scratch Tail `[hot_cap .. cap - 1]` (`scratch_cap = min(cap, staging_slots)`)
//   - 厳密頻度昇格規則 (`incoming_freq > victim_freq`):
//       - Round 1 で Hot Zone が満杯になると、後続層の 1 回限りミス (`freq=1`) は Scratch Tail へ
//         逃がし Hot Zone の先頭層群を破壊しない -> Round 2 で即座ヒット開始!
//       - Round 2 以降、再出現したホットエントリ (`freq >= 2`) のみが `freq == 1` 等の低頻度枠を
//         追い出して Hot Zone へ昇格し、同頻度帯同士の Belady 追い出し連鎖も厳密不等号 `>` で完全防止する。
//   - 2 パス Hit-First ピン留め (`begin_batch()` -> Pass 1 `lookup_hit_pinned()` -> Pass 2
//     `allocate_miss_pinned()`) により同一バッチ内の使用中スロット破壊を数学的に禁止する。
// ============================================================================
class ScanResistantSq2Cache {
public:
    static constexpr int32_t  kInvalidSlot             = -1;
    // W-TinyLFU 4-bit 頻度上限 & 自動エイジング定数 (長期セッション後の話題切替居座り防止):
    //   - `freq` を 15 で飽和させることで、17〜50 ラウンド続いた旧話題でも 1〜2 回の半減で新話題が昇格可能。
    //   - `max(cap * 6, 3072)` 照会ごと、または `kCacheFreqAgingLayerCalls` 層呼出ごとに緩やかに半減する。
    static constexpr uint16_t kWtinyLfuFreqCap         = 15u;
    static constexpr uint64_t kAutoAgeCapMult          = 6u;
    static constexpr uint64_t kAutoAgeMinLookups       = 3072u;
    static constexpr int32_t  kFullResetShiftThreshold = 8;
    // 層飢餓防止フロア定数 (単位付き):
    //   92 層横断で特定層 (特に先頭 L1..L18) が `k_active=8` 未満へ追い出されると
    //   `cold_guard_active` が解除され全層無制限コールド取得連鎖 (数十 GiB RDMA スパイク) を招く。
    //   実用容量 (`hot_cap / 92 > 2`) では層あたり最低 `kMinProtectedHotPerLayer (12)` 枠を保護し、
    //   下限超過層または同一層からのみ優先追い出しする (小容量単体テストでは 0 = 従来互換)。
    static constexpr int32_t  kNumMoeLayersForFloor    = kNumLayersTotal - 1;
    static constexpr int32_t  kMinProtectedHotPerLayer = 12;
    static constexpr int32_t  kFloorHeadroomPerLayer   = 2;

    void reset(int32_t total_cap, int32_t max_batch_slots) {
        cap_ = std::max<int32_t>(0, total_cap);
        scratch_cap_ = std::min<int32_t>(cap_, std::max<int32_t>(0, max_batch_slots));
        hot_cap_ = cap_ - scratch_cap_;
        hot_slots_.assign(static_cast<size_t>(hot_cap_), HotSlot{});
        key_to_slot_.clear();
        if (hot_cap_ > 0) {
            key_to_slot_.reserve(static_cast<size_t>(hot_cap_) * 2u + 16u);
        }
        freq_table_.assign(static_cast<size_t>(kNumLayersTotal) * static_cast<size_t>(kNumExpertsTotal), 0u);
        std::memset(layer_hot_count_, 0, sizeof(layer_hot_count_));
        hot_used_ = 0;
        scratch_cursor_ = 0;
        cur_epoch_ = 1u;
        touch_seq_ = 0u;
        min_hot_freq_hint_ = 0u;
        calls_since_aging_ = 0u;
        lookups_since_aging_ = 0u;
    }

    // I/O 失敗や防御的フォールバック時: 未充填スロットが次バッチで誤ヒットするのを防ぐため
    // VRAM スロット対応のみ全消去する (学習済み頻度表 `freq_table_` は保持可能だが安全側で維持)。
    void clear_slots() {
        hot_slots_.assign(static_cast<size_t>(hot_cap_), HotSlot{});
        key_to_slot_.clear();
        std::memset(layer_hot_count_, 0, sizeof(layer_hot_count_));
        hot_used_ = 0;
        scratch_cursor_ = 0;
        min_hot_freq_hint_ = 0u;
    }

    void begin_batch() {
        ++cur_epoch_;
        if (cur_epoch_ == 0u) {
            for (auto& hs : hot_slots_) {
                hs.pin_epoch = 0u;
            }
            cur_epoch_ = 1u;
        }
        scratch_cursor_ = 0;
        ++calls_since_aging_;
        const uint64_t auto_age_lookups =
            std::max<uint64_t>(static_cast<uint64_t>(cap_) * kAutoAgeCapMult, kAutoAgeMinLookups);
        if (calls_since_aging_ >= kCacheFreqAgingLayerCalls || lookups_since_aging_ >= auto_age_lookups) {
            decay_frequencies(1);
        }
    }

    uint16_t record_access_freq(int32_t layer_idx, int32_t exp_id) {
        ++lookups_since_aging_;
        const size_t idx =
            static_cast<size_t>(layer_idx) * static_cast<size_t>(kNumExpertsTotal) + static_cast<size_t>(exp_id);
        if (idx >= freq_table_.size()) return 1u;
        uint16_t& f = freq_table_[idx];
        if (f < kWtinyLfuFreqCap) ++f;
        return f;
    }

    // W-TinyLFU 頻度エイジング (話題・セッション切替時の LFU 居座り解消):
    //   - `shift_bits == 0` または `shift_bits >= 8`: 全頻度を 0 にリセット (VRAM 常駐ペイロードは保持したまま、
    //     新プロンプトの初回プリフィル `freq=1 > 0` が即座に Protected Hot Zone へ昇格可能)。
    //   - `1 <= shift_bits <= 7`: 全頻度表と常駐スロット頻度を `>>= shift_bits` で減衰。
    void decay_frequencies(int32_t shift_bits = 1) {
        if (shift_bits == 0 || shift_bits >= kFullResetShiftThreshold) {
            std::fill(freq_table_.begin(), freq_table_.end(), static_cast<uint16_t>(0u));
            for (HotSlot& hs : hot_slots_) {
                if (hs.occupied) {
                    hs.freq = 0u;
                }
            }
        } else if (shift_bits > 0) {
            for (uint16_t& f : freq_table_) {
                f = static_cast<uint16_t>(f >> shift_bits);
            }
            for (HotSlot& hs : hot_slots_) {
                if (hs.occupied) {
                    hs.freq = static_cast<uint16_t>(hs.freq >> shift_bits);
                }
            }
        }
        min_hot_freq_hint_ = 0u;
        calls_since_aging_ = 0u;
        lookups_since_aging_ = 0u;
    }

    int32_t hot_zone_slots() const { return hot_cap_; }
    int32_t hot_used() const { return hot_used_; }
    int32_t effective_min_hot_per_layer() const {
        const int32_t avg_per_layer = hot_cap_ / kNumMoeLayersForFloor;
        if (avg_per_layer <= kFloorHeadroomPerLayer) {
            return 0;
        }
        return std::min<int32_t>(kMinProtectedHotPerLayer, avg_per_layer - kFloorHeadroomPerLayer);
    }

    // Pass 1: 既存在ヒットのみ検索し、現バッチへピン留め + 頻度/時刻更新してスロット番号を返す。
    int32_t lookup_hit_pinned(uint64_t key, uint16_t cur_freq) {
        const auto it = key_to_slot_.find(key);
        if (it == key_to_slot_.end()) return kInvalidSlot;
        const int32_t slot = it->second;
        HotSlot& hs = hot_slots_[static_cast<size_t>(slot)];
        hs.pin_epoch = cur_epoch_;
        hs.last_touch_seq = ++touch_seq_;
        hs.freq = cur_freq;
        return slot;
    }

    // プリロード向けヒット照会: 既に Protected Hot Zone に常駐中であれば I/O ゼロでピン留めし、
    // 頻度を少なくとも `min_freq` (上限 `kWtinyLfuFreqCap`) まで引き上げて直後の追い出しを防ぐ。
    int32_t lookup_hit_pinned_min_freq(uint64_t key, uint16_t min_freq) {
        const auto it = key_to_slot_.find(key);
        if (it == key_to_slot_.end()) return kInvalidSlot;
        const int32_t slot = it->second;
        HotSlot& hs = hot_slots_[static_cast<size_t>(slot)];
        const uint16_t boosted = std::min<uint16_t>(
            kWtinyLfuFreqCap, std::max<uint16_t>(hs.freq, min_freq));
        set_min_key_freq(key, boosted);
        return lookup_hit_pinned(key, boosted);
    }

    // 強制昇格割当 (Neural Scout / 事前プリロード専用):
    //   - 既に `key_to_slot_` にある場合は `lookup_hit_pinned` 経路で頻度・時刻のみ更新 (I/O ゼロ)。
    //   - `hot_used_ < hot_cap_` なら空き枠へ直接登録。
    //   - Hot Zone が満杯でも揮発性 `scratch_tail` へ逃がさず、未ピン留め (`pin_epoch != cur_epoch_`) の
    //     うち最低 `freq`・最古 `last_touch_seq` の被害者スロットを確実に追い出して
    //     `admit_freq = min(15, max(min_admit_freq, victim_freq + 1))` で Protected Hot Zone へ登録する。
    int32_t allocate_forced_hot_pinned(
        uint64_t key,
        uint16_t min_admit_freq = 2u,
        bool* out_was_hit = nullptr) {
        if (out_was_hit) *out_was_hit = false;
        if (hot_cap_ <= 0) return kInvalidSlot;

        const int32_t hit_slot = lookup_hit_pinned_min_freq(key, min_admit_freq);
        if (hit_slot != kInvalidSlot) {
            if (out_was_hit) *out_was_hit = true;
            return hit_slot;
        }

        const uint16_t base_admit = std::min<uint16_t>(
            kWtinyLfuFreqCap, std::max<uint16_t>(min_admit_freq, static_cast<uint16_t>(1u)));

        if (hot_used_ < hot_cap_) {
            const int32_t slot = hot_used_++;
            evict_and_install_hot(slot, key, base_admit);
            set_min_key_freq(key, base_admit);
            if (hot_used_ == hot_cap_) {
                min_hot_freq_hint_ = 0u;
            }
            return slot;
        }

        uint16_t victim_freq = kSq2FreqMaxCount;
        const int32_t victim = find_eviction_victim(key, /*allow_below_floor_fallback=*/true, &victim_freq, nullptr);
        if (victim == kInvalidSlot) return kInvalidSlot;

        const uint16_t next_victim_freq =
            (victim_freq < kWtinyLfuFreqCap) ? static_cast<uint16_t>(victim_freq + 1u) : kWtinyLfuFreqCap;
        const uint16_t admit_freq = std::min<uint16_t>(
            kWtinyLfuFreqCap, std::max<uint16_t>(base_admit, next_victim_freq));
        set_min_key_freq(key, admit_freq);
        evict_and_install_hot(victim, key, admit_freq);
        return victim;
    }

    // Pass 2: ミス分のスロット割当 (Hot Zone 空き -> 層フロア保護付き厳密頻度昇格 `cur_freq > victim.freq` ->
    //         Scratch Tail 逃がし -> 稀な偏り超過時のみ最低頻度未ピン留め枠へ緊急退避)。
    int32_t allocate_miss_pinned(uint64_t key, uint16_t cur_freq) {
        if (cap_ <= 0) return kInvalidSlot;

        if (hot_used_ < hot_cap_) {
            const int32_t slot = hot_used_++;
            evict_and_install_hot(slot, key, cur_freq);
            if (hot_used_ == hot_cap_) {
                min_hot_freq_hint_ = 0u;
            }
            return slot;
        }

        // O(1) 高速棄却: Hot Zone 最小頻度が `cur_freq` 以上ならスキャンせず Scratch Tail へ直行
        if (hot_cap_ > 0 && cur_freq > min_hot_freq_hint_) {
            uint16_t victim_freq = kSq2FreqMaxCount;
            uint16_t global_min_freq = kSq2FreqMaxCount;
            // 通常ミス昇格では他層の最低保護枠 (`effective_min_hot_per_layer`) を絶対に割らない
            const int32_t victim =
                find_eviction_victim(key, /*allow_below_floor_fallback=*/false, &victim_freq, &global_min_freq);
            min_hot_freq_hint_ = global_min_freq;
            if (victim != kInvalidSlot && cur_freq > victim_freq) {
                evict_and_install_hot(victim, key, cur_freq);
                return victim;
            }
        }

        // 厳密頻度昇格を満たさない冷ミスは Scratch Tail へ格納し Hot Zone を一切汚染しない
        if (scratch_cursor_ < scratch_cap_) {
            return hot_cap_ + (scratch_cursor_++);
        }

        // 稀な緊急退避 (単一バッチの冷ミス数 > scratch_cap): 層フロア超過枠を優先し無ければ全体最低頻度枠を確保
        uint16_t victim_freq = kSq2FreqMaxCount;
        const int32_t victim = find_eviction_victim(key, /*allow_below_floor_fallback=*/true, &victim_freq, nullptr);
        if (victim == kInvalidSlot) return kInvalidSlot;
        evict_and_install_hot(victim, key, cur_freq);
        return victim;
    }

    // 指定層 `layer_idx` で Protected Hot Zone に常駐中のエキスパート番号を `out_bitmap_896[e] = 1`
    // として OR 出力する (Kimi-Nozo キャッシュ認識ルーティング向け、`<= hot_cap_` ループで < 1 us)。
    // Scratch Tail は単一バッチ限りの揮発枠のため常駐ビットマップへ含めない。
    void fill_layer_hot_bitmap(int32_t layer_idx, uint8_t* out_bitmap_896) const {
        if (!out_bitmap_896 || layer_idx < 1 || layer_idx >= kNumLayersTotal) return;
        const uint64_t layer_tag = static_cast<uint64_t>(static_cast<uint32_t>(layer_idx));
        for (int32_t s = 0; s < hot_cap_; ++s) {
            const HotSlot& hs = hot_slots_[static_cast<size_t>(s)];
            if (!hs.occupied) continue;
            if ((hs.key >> 16) == layer_tag) {
                const uint32_t exp_id = static_cast<uint32_t>(hs.key & 0xFFFFu);
                if (exp_id < static_cast<uint32_t>(kNumExpertsTotal)) {
                    out_bitmap_896[exp_id] = 1u;
                }
            }
        }
    }

private:
    struct HotSlot {
        uint64_t key = UINT64_MAX;
        uint64_t pin_epoch = 0u;
        uint64_t last_touch_seq = 0u;
        uint16_t freq = 0u;
        bool     occupied = false;
    };

    void set_min_key_freq(uint64_t key, uint16_t target_freq) {
        const uint32_t layer_idx = static_cast<uint32_t>(key >> 16);
        const uint32_t exp_id = static_cast<uint32_t>(key & 0xFFFFu);
        if (layer_idx >= static_cast<uint32_t>(kNumLayersTotal) ||
            exp_id >= static_cast<uint32_t>(kNumExpertsTotal)) {
            return;
        }
        const size_t idx =
            static_cast<size_t>(layer_idx) * static_cast<size_t>(kNumExpertsTotal) +
            static_cast<size_t>(exp_id);
        if (idx < freq_table_.size()) {
            const uint16_t clamped = std::min<uint16_t>(kWtinyLfuFreqCap, target_freq);
            if (freq_table_[idx] < clamped) {
                freq_table_[idx] = clamped;
            }
        }
    }

    static inline uint32_t key_layer_idx(uint64_t key) {
        return static_cast<uint32_t>(key >> 16);
    }

    // 層飢餓防止フロアを考慮した 1 パス被害者探索:
    //   - 優先候補 (`safe_victim`): 同一層置換 (`v_layer == in_layer`) または常駐数が
    //     `effective_min_hot_per_layer()` を超える層の未ピン留め枠のうち最低 `(freq, last_touch_seq)`。
    //   - `allow_below_floor_fallback == true` かつ優先候補ゼロの場合のみ全体最低枠へフォールバック。
    int32_t find_eviction_victim(
        uint64_t incoming_key,
        bool allow_below_floor_fallback,
        uint16_t* out_victim_freq,
        uint16_t* out_global_min_freq) const {
        const uint32_t in_layer = key_layer_idx(incoming_key);
        const int32_t min_floor = effective_min_hot_per_layer();
        int32_t safe_victim = kInvalidSlot;
        uint16_t safe_freq = kSq2FreqMaxCount;
        uint64_t safe_seq = UINT64_MAX;
        int32_t any_victim = kInvalidSlot;
        uint16_t any_freq = kSq2FreqMaxCount;
        uint64_t any_seq = UINT64_MAX;
        uint16_t global_min_freq = kSq2FreqMaxCount;

        for (int32_t s = 0; s < hot_cap_; ++s) {
            const HotSlot& hs = hot_slots_[static_cast<size_t>(s)];
            if (hs.freq < global_min_freq) {
                global_min_freq = hs.freq;
            }
            if (hs.pin_epoch == cur_epoch_) continue;
            if (any_victim == kInvalidSlot ||
                hs.freq < any_freq ||
                (hs.freq == any_freq && hs.last_touch_seq < any_seq)) {
                any_victim = s;
                any_freq = hs.freq;
                any_seq = hs.last_touch_seq;
            }
            const uint32_t v_layer = hs.occupied ? key_layer_idx(hs.key) : static_cast<uint32_t>(kNumLayersTotal);
            const bool floor_safe =
                (min_floor <= 0) ||
                (!hs.occupied) ||
                (v_layer == in_layer) ||
                (v_layer < static_cast<uint32_t>(kNumLayersTotal) &&
                 static_cast<int32_t>(layer_hot_count_[v_layer]) > min_floor);
            if (floor_safe) {
                if (safe_victim == kInvalidSlot ||
                    hs.freq < safe_freq ||
                    (hs.freq == safe_freq && hs.last_touch_seq < safe_seq)) {
                    safe_victim = s;
                    safe_freq = hs.freq;
                    safe_seq = hs.last_touch_seq;
                }
            }
        }
        if (out_global_min_freq != nullptr) {
            *out_global_min_freq = global_min_freq;
        }
        if (safe_victim != kInvalidSlot) {
            if (out_victim_freq != nullptr) *out_victim_freq = safe_freq;
            return safe_victim;
        }
        if (allow_below_floor_fallback && any_victim != kInvalidSlot) {
            if (out_victim_freq != nullptr) *out_victim_freq = any_freq;
            return any_victim;
        }
        return kInvalidSlot;
    }

    void evict_and_install_hot(int32_t victim, uint64_t key, uint16_t cur_freq) {
        HotSlot& hs = hot_slots_[static_cast<size_t>(victim)];
        if (hs.occupied) {
            const uint32_t old_layer = key_layer_idx(hs.key);
            if (old_layer < static_cast<uint32_t>(kNumLayersTotal) && layer_hot_count_[old_layer] > 0u) {
                --layer_hot_count_[old_layer];
            }
            key_to_slot_.erase(hs.key);
        }
        const uint32_t new_layer = key_layer_idx(key);
        if (new_layer < static_cast<uint32_t>(kNumLayersTotal)) {
            ++layer_hot_count_[new_layer];
        }
        hs.key = key;
        hs.pin_epoch = cur_epoch_;
        hs.last_touch_seq = ++touch_seq_;
        hs.freq = cur_freq;
        hs.occupied = true;
        key_to_slot_.emplace(key, victim);
        min_hot_freq_hint_ = 0u;
    }

    int32_t cap_ = 0;
    int32_t hot_cap_ = 0;
    int32_t scratch_cap_ = 0;
    int32_t hot_used_ = 0;
    int32_t scratch_cursor_ = 0;
    uint64_t cur_epoch_ = 1u;
    uint64_t touch_seq_ = 0u;
    uint16_t min_hot_freq_hint_ = 0u;
    uint64_t calls_since_aging_ = 0u;
    uint64_t lookups_since_aging_ = 0u;
    uint16_t layer_hot_count_[kNumLayersTotal] = {};
    std::vector<HotSlot> hot_slots_;
    std::unordered_map<uint64_t, int32_t> key_to_slot_;
    std::vector<uint16_t> freq_table_;
};

// Fine ニューロン向け O(1) スキャン耐性頻度保護 CLOCK キャッシュ (1 MiB 頻度スケッチ + Scratch Tail)
class ScanResistantFineCache {
public:
    static constexpr int32_t  kInvalidSlot             = -1;
    static constexpr uint8_t  kWtinyLfuFreqCap         = 15u;
    static constexpr uint64_t kAutoAgeCapMult          = 4u;
    static constexpr uint64_t kAutoAgeMinLookups       = 65536u;
    static constexpr int32_t  kFullResetShiftThreshold = 8;

    void reset(int32_t total_cap, int32_t max_fine_staging) {
        cap_ = std::max<int32_t>(0, total_cap);
        scratch_cap_ = std::min<int32_t>(cap_, std::max<int32_t>(0, max_fine_staging));
        hot_cap_ = cap_ - scratch_cap_;
        hot_slots_.assign(static_cast<size_t>(hot_cap_), HotSlot{});
        key_to_slot_.clear();
        if (hot_cap_ > 0) {
            key_to_slot_.reserve(static_cast<size_t>(hot_cap_) * 2u + 16u);
            freq_sketch_.assign(kFineFreqSketchBuckets, 0u);
        } else {
            freq_sketch_.clear();
        }
        hot_used_ = 0;
        scratch_cursor_ = 0;
        clock_hand_ = 0;
        cur_epoch_ = 1u;
        calls_since_aging_ = 0u;
        lookups_since_aging_ = 0u;
    }

    void clear_slots() {
        hot_slots_.assign(static_cast<size_t>(hot_cap_), HotSlot{});
        key_to_slot_.clear();
        hot_used_ = 0;
        scratch_cursor_ = 0;
        clock_hand_ = 0;
    }

    void begin_batch() {
        ++cur_epoch_;
        if (cur_epoch_ == 0u) {
            for (auto& hs : hot_slots_) {
                hs.pin_epoch = 0u;
            }
            cur_epoch_ = 1u;
        }
        scratch_cursor_ = 0;
        ++calls_since_aging_;
        const uint64_t auto_age_lookups =
            std::max<uint64_t>(static_cast<uint64_t>(cap_) * kAutoAgeCapMult, kAutoAgeMinLookups);
        if (calls_since_aging_ >= kCacheFreqAgingLayerCalls || lookups_since_aging_ >= auto_age_lookups) {
            decay_frequencies(1);
        }
    }

    uint8_t record_access_freq(uint64_t key) {
        ++lookups_since_aging_;
        if (freq_sketch_.empty()) return 1u;
        const size_t b = sketch_bucket(key);
        uint8_t& f = freq_sketch_[b];
        if (f < kWtinyLfuFreqCap) ++f;
        return f;
    }

    void decay_frequencies(int32_t shift_bits = 1) {
        if (shift_bits == 0 || shift_bits >= kFullResetShiftThreshold) {
            std::fill(freq_sketch_.begin(), freq_sketch_.end(), static_cast<uint8_t>(0u));
            for (HotSlot& hs : hot_slots_) {
                if (hs.occupied) {
                    hs.freq = 0u;
                }
            }
        } else if (shift_bits > 0) {
            for (uint8_t& f : freq_sketch_) {
                f = static_cast<uint8_t>(f >> shift_bits);
            }
            for (HotSlot& hs : hot_slots_) {
                if (hs.occupied) {
                    hs.freq = static_cast<uint8_t>(hs.freq >> shift_bits);
                }
            }
        }
        calls_since_aging_ = 0u;
        lookups_since_aging_ = 0u;
    }

    int32_t lookup_hit_pinned(uint64_t key, uint8_t cur_freq) {
        const auto it = key_to_slot_.find(key);
        if (it == key_to_slot_.end()) return kInvalidSlot;
        const int32_t slot = it->second;
        HotSlot& hs = hot_slots_[static_cast<size_t>(slot)];
        hs.pin_epoch = cur_epoch_;
        hs.freq = cur_freq;
        return slot;
    }

    int32_t allocate_miss_pinned(uint64_t key, uint8_t cur_freq) {
        if (cap_ <= 0) return kInvalidSlot;

        if (hot_used_ < hot_cap_) {
            const int32_t slot = hot_used_++;
            HotSlot& hs = hot_slots_[static_cast<size_t>(slot)];
            hs.key = key;
            hs.pin_epoch = cur_epoch_;
            hs.freq = cur_freq;
            hs.occupied = true;
            key_to_slot_.emplace(key, slot);
            return slot;
        }

        // O(1) CLOCK プローブ: `cur_freq >= 2` の再出現ニューロンのみ低頻度スロット (`freq < cur_freq`) と置換
        if (hot_cap_ > 0 && cur_freq > 1u) {
            int32_t best_victim = kInvalidSlot;
            uint8_t best_freq = cur_freq;
            const int32_t steps = std::min<int32_t>(kFineClockProbeSteps, hot_cap_);
            for (int32_t p = 0; p < steps; ++p) {
                const int32_t s = clock_hand_;
                clock_hand_ = (clock_hand_ + 1 >= hot_cap_) ? 0 : (clock_hand_ + 1);
                const HotSlot& hs = hot_slots_[static_cast<size_t>(s)];
                if (hs.pin_epoch == cur_epoch_) continue;
                if (hs.freq < best_freq) {
                    best_victim = s;
                    best_freq = hs.freq;
                    if (best_freq <= 1u) break;
                }
            }
            if (best_victim != kInvalidSlot) {
                evict_and_install_hot(best_victim, key, cur_freq);
                return best_victim;
            }
        }

        // 冷ミス (`cur_freq == 1`) や置換候補なしの場合は Scratch Tail へ逃がし Hot Zone を保護
        if (scratch_cursor_ < scratch_cap_) {
            return hot_cap_ + (scratch_cursor_++);
        }

        // 稀な緊急退避 (単一バッチの冷ミス数 > scratch_cap): 未ピン留め枠を CLOCK 探索
        int32_t fallback_victim = kInvalidSlot;
        uint8_t fallback_freq = kFineFreqMaxCount;
        const int32_t probe_steps = std::min<int32_t>(kFineClockProbeSteps, hot_cap_);
        for (int32_t p = 0; p < probe_steps; ++p) {
            const int32_t s = clock_hand_;
            clock_hand_ = (clock_hand_ + 1 >= hot_cap_) ? 0 : (clock_hand_ + 1);
            const HotSlot& hs = hot_slots_[static_cast<size_t>(s)];
            if (hs.pin_epoch == cur_epoch_) continue;
            if (fallback_victim == kInvalidSlot || hs.freq < fallback_freq) {
                fallback_victim = s;
                fallback_freq = hs.freq;
            }
        }
        if (fallback_victim == kInvalidSlot) {
            for (int32_t p = 0; p < hot_cap_; ++p) {
                const int32_t s = clock_hand_;
                clock_hand_ = (clock_hand_ + 1 >= hot_cap_) ? 0 : (clock_hand_ + 1);
                if (hot_slots_[static_cast<size_t>(s)].pin_epoch != cur_epoch_) {
                    fallback_victim = s;
                    break;
                }
            }
        }
        if (fallback_victim == kInvalidSlot) return kInvalidSlot;
        evict_and_install_hot(fallback_victim, key, cur_freq);
        return fallback_victim;
    }

private:
    struct HotSlot {
        uint64_t key = UINT64_MAX;
        uint64_t pin_epoch = 0u;
        uint8_t  freq = 0u;
        bool     occupied = false;
    };

    static inline size_t sketch_bucket(uint64_t key) {
        uint64_t x = key ^ 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        x = x ^ (x >> 31);
        return static_cast<size_t>(x & (kFineFreqSketchBuckets - 1u));
    }

    void evict_and_install_hot(int32_t victim, uint64_t key, uint8_t cur_freq) {
        HotSlot& hs = hot_slots_[static_cast<size_t>(victim)];
        if (hs.occupied) {
            key_to_slot_.erase(hs.key);
        }
        hs.key = key;
        hs.pin_epoch = cur_epoch_;
        hs.freq = cur_freq;
        hs.occupied = true;
        key_to_slot_.emplace(key, victim);
    }

    int32_t cap_ = 0;
    int32_t hot_cap_ = 0;
    int32_t scratch_cap_ = 0;
    int32_t hot_used_ = 0;
    int32_t scratch_cursor_ = 0;
    int32_t clock_hand_ = 0;
    uint64_t cur_epoch_ = 1u;
    uint64_t calls_since_aging_ = 0u;
    uint64_t lookups_since_aging_ = 0u;
    std::vector<HotSlot> hot_slots_;
    std::unordered_map<uint64_t, int32_t> key_to_slot_;
    std::vector<uint8_t> freq_sketch_;
};

struct KimiV7MoeRuntime {
    int32_t gpu_idx = 0;
    int32_t sm_major = 0;
    int32_t sm_minor = 0;
    int32_t max_slots = 128;  // ステージング容量 (8 GPU スリム時は 32 = 284 MiB pinned RAM/GPU)
    int32_t max_fine_records = kDefaultMaxFineRecords; // Fine ステージング容量 (8 GPU 時は 16,384 = 42 MiB/GPU)
    int32_t io_threads = 12;
    // GPU 確保後に必ず残すべき安全空き VRAM 下限 [bytes] (既定: sm_70=1 GiB, sm_86+=2 GiB; min_free_mib > 0 で上書可)
    size_t  min_free_after_alloc_bytes = kGpu4MinFreeAfterAllocBytes;
    // 非ブロッキング専用 CUDA ストリーム (他 GPU / Spine エンジンとのストリーム 0 直列化を防止し、
    // SQ2 チャンク pread || Async H2D DMA パイプラインを実行する)
    cudaStream_t stream = nullptr;
    // P2P 島内リダクション用完了イベント (Timing 無効・軽量):
    // 各 GPU が `d_y` 計算完了後に記録し、島リーダ GPU のストリームが `cudaStreamWaitEvent` で
    // CPU 同期なしに直接待機する。所有権: KimiV7MoeRuntime が所有し `kimi_v7_moe_destroy` で解放。
    cudaEvent_t ev_y_ready = nullptr;

    // MoE パック格納ディレクトリ保護用ミューテックス (read-only FD 本体はプロセス共有シングルトン
    // `kimi_v7::SharedReadOnlyFdCache` が所有・参照カウント管理し、4 GPU 構成でも FD 数を 1/4 に抑制する)。
    std::mutex fd_mutex;
    std::string moe_dir;
    std::atomic<bool> moe_dir_learned{false};
    bool shared_fd_acquired = false;

    // 直近バッチの重複排除・先読みヒット統計 (デバッグ・ベンチ検証用)
    int32_t last_unique_experts = 0;
    int32_t last_total_fine_slots = 0;
    int32_t last_unique_fine_records = 0;
    int32_t last_sq2_prefetch_hits = 0;

    // Pre-Attention Self-Router 非同期 SQ2 OS 先読みワーカー (1 スレッド、追加ピン留め RAM 0 B)
    // 所有権・同期不変条件:
    //   - `prefetch_worker` は単一スレッドで `posix_fadvise(POSIX_FADV_WILLNEED)` を 2-expert チャンク発行し、
    //     Attention の CPU/RAM 帯域と一切競合せずに NVMe コントローラ側でページキャッシュを温める。
    //   - `forward_layer` / 次回 `start_sq2_prefetch` / `destroy` は必ず `stop_sq2_prefetch_worker()` で
    //     `prefetch_cancel=true` + `join()` 完了後にのみ状態を参照・破棄する。
    std::thread prefetch_worker;
    std::atomic<bool> has_active_prefetch{false};
    std::atomic<bool> prefetch_cancel{false};
    std::string prefetch_sq2_path;
    std::vector<int32_t> prefetch_exps;
    std::vector<uint8_t> prefetch_ready;  // [n_pred] 1 iff posix_fadvise 発行完了

    // 非同期ページキャッシュ退去ワーカー (1 スレッド):
    // 同期 `posix_fadvise(POSIX_FADV_DONTNEED)` は ~115 ms/層 (= 92 層で 10.6 秒) メインスレッドを
    // ブロックするため専用スレッドで次層の実行裏へ完全隠蔽する。
    // 同一層再読込時は `wait_pending_evict_for_layer()` で退去完了まで安全待機しレースを防止。
    std::mutex evict_mutex;
    std::condition_variable evict_cv;
    std::condition_variable evict_done_cv;
    std::deque<int32_t> evict_queue;
    std::unordered_set<int32_t> evict_pending_layers;
    std::atomic<bool> has_pending_evict{false};
    bool evict_stop = false;
    std::thread evict_worker;

    uint8_t* h_sq2_pinned = nullptr;
    uint8_t* h_fine_pinned = nullptr;
    uint16_t* h_top_ids = nullptr;
    int32_t* h_fine_slot_idx = nullptr;
    // 1-DMA ピン留め H2D パック (`meta` + `x_lat`, ~229 KiB) およびピン留め D2H 出力 (`h_y_pinned`, 224 KiB):
    // 所有権: KimiV7MoeRuntime が所有し `kimi_v7_moe_destroy()` で解放。
    // ページドメモリ経由のドライババウンス同期を排除し 10 GPU 並列 DMA を完全非同期化する。
    Sq2FastH2DPack* h_fast_h2d = nullptr;
    float* h_y_pinned = nullptr;

    uint8_t* d_sq2 = nullptr;
    uint8_t* d_fine_gathered = nullptr;
    int32_t* d_fine_slot_idx = nullptr;
    Sq2FastH2DPack* d_fast_h2d = nullptr;
    float* d_x = nullptr;
    float* d_x_rot = nullptr;
    int32_t* d_slot_ids = nullptr;
    float* d_route_w = nullptr;
    float* d_act_sq2 = nullptr;
    float* d_score = nullptr;
    uint16_t* d_top_ids = nullptr;
    float* d_act_sq4 = nullptr;
    float* d_y_splits = nullptr;
    float* d_y = nullptr;

    // ---- スキャン耐性付き頻度保護 VRAM Hot-Expert キャッシュ (SQ2 + Fine、オプトイン) ----
    // 所有権: KimiV7MoeRuntime が所有し `free_expert_lru_buffers()` / `kimi_v7_moe_destroy()` で全解放。
    // 同期不変条件:
    //   - `sq2_cache` / `fine_cache` は `[0..hot_cap-1]` (厳密頻度保護 Hot Zone) と
    //     `[hot_cap..cap-1]` (バッチ冷ミス用 Scratch Tail) を管理し、2 パス Hit-First ピン留めにより
    //     92 層巡回 Belady スキャンスラッシングと同バッチ内退去衝突を両方完全に排除する。
    //   - ミス分のみ NVMe pread -> ステージング (`max_slots` / `max_fine_records` 幅チャンク) ->
    //     `d_sq2_cache` / `d_fine_cache` へ転送し、既存 4 カーネルへ直接渡す (100% ビット一致)。
    uint8_t* d_sq2_cache = nullptr;
    ScanResistantSq2Cache sq2_cache;
    int32_t  sq2_cache_cap = 0;

    uint8_t* d_fine_cache = nullptr;
    ScanResistantFineCache fine_cache;
    int32_t  fine_cache_cap = 0;

    // Fine ミス 1-DMA + GPU Scatter 用ステージング目標スロット表 ([max_fine_records])
    int32_t* h_fine_scatter_dst = nullptr;
    int32_t* d_fine_scatter_dst = nullptr;

    // 累積ヒット／ミス統計 (64-bit)
    int64_t  sq2_lru_hits = 0;
    int64_t  sq2_lru_misses = 0;
    int64_t  fine_lru_hits = 0;
    int64_t  fine_lru_misses = 0;

    // ---- Production NVFP4 6,048 B/neuron ユニットキャッシュ & ステージング領域 (オプトイン遅延確保) ----
    // 所有権: KimiV7MoeRuntime が所有し kimi_v7_moe_destroy で全解放。
    // 既定未確保 (0 B 追加 VRAM) で既存 SQ2/Fine パスの discrete GPU VRAM ヘッドルームを一切圧迫しない。
    int32_t nvfp4_cache_cap = 0;
    uint32_t next_nvfp4_pack_id = 1u;
    uint32_t last_nvfp4_scales2_pack_id = 0u;
    std::unordered_map<std::string, kimi_v7::Nvfp4PackMeta> nvfp4_meta_cache;
    kimi_v7::Nvfp4SlotCacheIndex nvfp4_slot_cache;
    uint8_t* h_nvfp4_pinned = nullptr;    // [nvfp4_cache_cap, 6048] ミス読み込みステージング
    int32_t* h_nvfp4_unit_idx = nullptr;  // [kMaxRuntimeTokens * kMaxRuntimeK * kFfnNeurons]
    uint8_t* d_nvfp4_units = nullptr;     // [nvfp4_cache_cap, 6048] VRAM LRU ユニットキャッシュ
    int32_t* d_nvfp4_unit_idx = nullptr;  // [kMaxRuntimeTokens * kMaxRuntimeK * kFfnNeurons]
    float*   d_nvfp4_scales2 = nullptr;   // [kNumExpertsTotal, 3]
    int32_t  last_nvfp4_unique_units = 0;
    int32_t  last_nvfp4_cache_hits = 0;
    int32_t  last_nvfp4_cache_misses = 0;

    // ---- 100GbE RoCEv2 RDMA リモート NVMe ストリーミングクライアント (オプトイン、既定 OFF) ----
    // 所有権: KimiV7MoeRuntime が所有し `disconnect_rdma_internal()` / `kimi_v7_moe_destroy()` で解放。
    // 既定 `nullptr` 時は既存ローカル POSIX `pread` 高速パスを 0% 無改変で実行する。
    kimi_v7::rdma::KimiV7RdmaClient* rdma_client = nullptr;
    bool     rdma_staging_cuda_pinned = false;
    int64_t  rdma_batches = 0;
    int64_t  rdma_bytes = 0;
    double   rdma_pread_ms = 0.0;
    double   rdma_wire_ms = 0.0;
};

// ============================================================================
// プロセス共有 Host DRAM SQ2 ステージングキャッシュ (オプトイン、既定 max_experts = 0 = 0 B)
// 責務 (Responsibility):
//   - 余剰 Host RAM (例: Host 32-48 GiB = 3,600-5,400 experts) を全 GPU 共有の L2 ステージング
//     プールとして活用し、VRAM から追い出された SQ2 エキスパートを SSD/RDMA ではなく DRAM memcpy
//     (~0.5 ms) で高速復帰させる。
// 同期・所有権不変条件:
//   - 既定 `cap == 0` 時は `cap_atomic_` 1 読込でロック取得ゼロ・メモリ確保 0 B。
//   - 9.29 MiB ペイロードの `memcpy` はスロット毎の `readers`/`writing` ピンで保護しつつロック外で
//     並列実行し、10 GPU OpenMP ファンアウト時のロック直列化を回避する。
//   - `init()` による再確保／解放は `inflight_ops_ == 0` まで安全待機し、`std::nothrow` 確保失敗時は
//     `-2` を返して既存プール・索引・統計を完全に無傷維持する。
// ============================================================================
class HostDramSq2Cache {
public:
    static constexpr int32_t kInvalidSlot            = -1;
    // 安全上限: 16,384 experts (~141.8 GiB) で整数オーバーフローと異常指定を防止
    static constexpr int32_t kMaxHostDramSq2Experts  = 16384;

    HostDramSq2Cache() = default;
    ~HostDramSq2Cache() {
        delete[] pool_;
        pool_ = nullptr;
    }

    HostDramSq2Cache(const HostDramSq2Cache&) = delete;
    HostDramSq2Cache& operator=(const HostDramSq2Cache&) = delete;

    static HostDramSq2Cache& instance() {
        static HostDramSq2Cache g_instance;
        return g_instance;
    }

    bool enabled() const {
        return cap_atomic_.load(std::memory_order_acquire) > 0;
    }

    // O(1) 軽量存在確認 (ペイロードコピーを行わない・裏スレッドのプリステージ重複スキップ用)。
    bool contains(uint64_t key) const {
        if (cap_atomic_.load(std::memory_order_acquire) <= 0) {
            return false;
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (!pool_ || cap_ <= 0) {
            return false;
        }
        const auto it = key_to_slot_.find(key);
        if (it == key_to_slot_.end()) {
            return false;
        }
        const Node& nd = nodes_[static_cast<size_t>(it->second)];
        return nd.occupied && !nd.writing;
    }

    int32_t init(int32_t max_experts, size_t entry_bytes = kSq2ExpertStrideBytes) {
        if (max_experts < 0 || max_experts > kMaxHostDramSq2Experts || entry_bytes == 0u) {
            return -1;
        }
        std::unique_lock<std::mutex> lk(mu_);
        idle_cv_.wait(lk, [this]() { return inflight_ops_ == 0; });

        if (max_experts == 0) {
            delete[] pool_;
            pool_ = nullptr;
            cap_ = 0;
            used_ = 0;
            entry_bytes_ = entry_bytes;
            head_ = kInvalidSlot;
            tail_ = kInvalidSlot;
            nodes_.clear();
            key_to_slot_.clear();
            hits_ = 0;
            misses_ = 0;
            cap_atomic_.store(0, std::memory_order_release);
            return 0;
        }

        const size_t total_bytes = static_cast<size_t>(max_experts) * entry_bytes;
        uint8_t* new_pool = new (std::nothrow) uint8_t[total_bytes];
        if (!new_pool) {
            return -2;
        }

        delete[] pool_;
        pool_ = new_pool;
        cap_ = max_experts;
        used_ = 0;
        entry_bytes_ = entry_bytes;
        head_ = kInvalidSlot;
        tail_ = kInvalidSlot;
        nodes_.assign(static_cast<size_t>(cap_), Node{});
        key_to_slot_.clear();
        key_to_slot_.reserve(static_cast<size_t>(cap_) * 2u + 16u);
        hits_ = 0;
        misses_ = 0;
        cap_atomic_.store(cap_, std::memory_order_release);
        return 0;
    }

    bool lookup_copy(uint64_t key, void* dst, size_t n_bytes) {
        if (!dst || cap_atomic_.load(std::memory_order_acquire) <= 0) {
            return false;
        }
        int32_t slot = kInvalidSlot;
        const uint8_t* src = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!pool_ || cap_ <= 0 || n_bytes != entry_bytes_) {
                return false;
            }
            const auto it = key_to_slot_.find(key);
            if (it == key_to_slot_.end()) {
                ++misses_;
                return false;
            }
            slot = it->second;
            Node& nd = nodes_[static_cast<size_t>(slot)];
            if (!nd.occupied || nd.writing) {
                ++misses_;
                return false;
            }
            move_to_front(slot);
            ++nd.readers;
            ++inflight_ops_;
            ++hits_;
            src = pool_ + static_cast<size_t>(slot) * entry_bytes_;
        }

        std::memcpy(dst, src, n_bytes);

        {
            std::lock_guard<std::mutex> lk(mu_);
            --nodes_[static_cast<size_t>(slot)].readers;
            if (--inflight_ops_ == 0) {
                idle_cv_.notify_all();
            }
        }
        return true;
    }

    bool insert_copy(uint64_t key, const void* src, size_t n_bytes) {
        if (!src || cap_atomic_.load(std::memory_order_acquire) <= 0) {
            return false;
        }
        int32_t slot = kInvalidSlot;
        uint8_t* dst = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!pool_ || cap_ <= 0 || n_bytes != entry_bytes_) {
                return false;
            }
            const auto it = key_to_slot_.find(key);
            if (it != key_to_slot_.end()) {
                move_to_front(it->second);
                return true;
            }
            if (used_ < cap_) {
                slot = used_++;
                Node& nd = nodes_[static_cast<size_t>(slot)];
                nd.key = key;
                nd.occupied = true;
                nd.writing = true;
                nd.readers = 0u;
                push_front_node(slot);
                key_to_slot_.emplace(key, slot);
            } else {
                int32_t cand = tail_;
                while (cand != kInvalidSlot) {
                    const Node& cnd = nodes_[static_cast<size_t>(cand)];
                    if (cnd.readers == 0u && !cnd.writing) {
                        slot = cand;
                        break;
                    }
                    cand = cnd.prev;
                }
                if (slot == kInvalidSlot) {
                    return false;
                }
                Node& nd = nodes_[static_cast<size_t>(slot)];
                if (nd.occupied) {
                    key_to_slot_.erase(nd.key);
                }
                nd.key = key;
                nd.occupied = true;
                nd.writing = true;
                move_to_front(slot);
                key_to_slot_.emplace(key, slot);
            }
            ++inflight_ops_;
            dst = pool_ + static_cast<size_t>(slot) * entry_bytes_;
        }

        std::memcpy(dst, src, n_bytes);

        {
            std::lock_guard<std::mutex> lk(mu_);
            nodes_[static_cast<size_t>(slot)].writing = false;
            if (--inflight_ops_ == 0) {
                idle_cv_.notify_all();
            }
        }
        return true;
    }

    void get_stats(
        int32_t* out_cap_experts,
        int32_t* out_used_experts,
        int64_t* out_hits,
        int64_t* out_misses) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (out_cap_experts)  *out_cap_experts  = cap_;
        if (out_used_experts) *out_used_experts = used_;
        if (out_hits)         *out_hits         = hits_;
        if (out_misses)       *out_misses       = misses_;
    }

private:
    struct Node {
        uint64_t key = UINT64_MAX;
        int32_t  prev = kInvalidSlot;
        int32_t  next = kInvalidSlot;
        uint32_t readers = 0u;
        bool     occupied = false;
        bool     writing = false;
    };

    void detach_node(int32_t s) {
        Node& nd = nodes_[static_cast<size_t>(s)];
        if (nd.prev != kInvalidSlot) {
            nodes_[static_cast<size_t>(nd.prev)].next = nd.next;
        } else if (head_ == s) {
            head_ = nd.next;
        }
        if (nd.next != kInvalidSlot) {
            nodes_[static_cast<size_t>(nd.next)].prev = nd.prev;
        } else if (tail_ == s) {
            tail_ = nd.prev;
        }
        nd.prev = kInvalidSlot;
        nd.next = kInvalidSlot;
    }

    void push_front_node(int32_t s) {
        Node& nd = nodes_[static_cast<size_t>(s)];
        nd.prev = kInvalidSlot;
        nd.next = head_;
        if (head_ != kInvalidSlot) {
            nodes_[static_cast<size_t>(head_)].prev = s;
        } else {
            tail_ = s;
        }
        head_ = s;
    }

    void move_to_front(int32_t s) {
        if (head_ == s) return;
        detach_node(s);
        push_front_node(s);
    }

    mutable std::mutex mu_;
    std::condition_variable idle_cv_;
    std::atomic<int32_t> cap_atomic_{0};
    uint8_t* pool_ = nullptr;
    int32_t  cap_ = 0;
    int32_t  used_ = 0;
    size_t   entry_bytes_ = kSq2ExpertStrideBytes;
    int32_t  head_ = kInvalidSlot;
    int32_t  tail_ = kInvalidSlot;
    int32_t  inflight_ops_ = 0;
    int64_t  hits_ = 0;
    int64_t  misses_ = 0;
    std::vector<Node> nodes_;
    std::unordered_map<uint64_t, int32_t> key_to_slot_;
};

static void disconnect_rdma_internal(KimiV7MoeRuntime* rt) {
    if (!rt || !rt->rdma_client) return;
#if defined(__CUDACC__)
    if (rt->rdma_staging_cuda_pinned && rt->rdma_client->staging_ptr() != nullptr) {
        cudaSetDevice(rt->gpu_idx);
        (void)cudaHostUnregister(rt->rdma_client->staging_ptr());
        (void)cudaGetLastError();
    }
#endif
    rt->rdma_staging_cuda_pinned = false;
    rt->rdma_client->disconnect();
    delete rt->rdma_client;
    rt->rdma_client = nullptr;
}

static int get_or_open_readonly_fd(KimiV7MoeRuntime* /*rt*/, const std::string& path) {
    // 複数 GPU インスタンス間で同一 read-only FD を安全共有する (pread/posix_fadvise は stateless)。
    const int fd = kimi_v7::SharedReadOnlyFdCache::instance().get_or_open(path);
#if defined(__linux__) && defined(POSIX_FADV_RANDOM)
    // root 不要の Linux PageCache 制御: 新規オープン FD へ 1 回だけ `POSIX_FADV_RANDOM` を発行し、
    // カーネルの不要な 2 MiB 先読み水増しを停止する (エラーは無視して安全続行)。
    if (fd >= 0) {
        static std::mutex g_fadvise_mu;
        static std::unordered_map<std::string, int> g_fadvise_random_fd;
        bool need_advise = false;
        {
            std::lock_guard<std::mutex> lk(g_fadvise_mu);
            const auto it = g_fadvise_random_fd.find(path);
            if (it == g_fadvise_random_fd.end() || it->second != fd) {
                g_fadvise_random_fd[path] = fd;
                need_advise = true;
            }
        }
        if (need_advise) {
            (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
        }
    }
#endif
    return fd;
}

static inline void advise_dontneed_slice(int fd, off_t off, size_t len_bytes) {
#ifdef POSIX_FADV_DONTNEED
    if (fd >= 0 && len_bytes > 0u) {
        (void)::posix_fadvise(fd, off, static_cast<off_t>(len_bytes), POSIX_FADV_DONTNEED);
    }
#else
    (void)fd;
    (void)off;
    (void)len_bytes;
#endif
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

static void learn_moe_dir_from_path(KimiV7MoeRuntime* rt, const char* sq2_path) {
    if (!sq2_path || sq2_path[0] == '\0') return;
    std::lock_guard<std::mutex> lk(rt->fd_mutex);
    if (!rt->moe_dir.empty()) {
        rt->moe_dir_learned.store(true, std::memory_order_release);
        return;
    }
    const std::string p(sq2_path);
    const size_t slash = p.find_last_of('/');
    if (slash != std::string::npos && slash > 0) {
        rt->moe_dir = p.substr(0, slash);
        rt->moe_dir_learned.store(true, std::memory_order_release);
    }
}

static std::string format_layer_pack_path(const std::string& moe_dir, int32_t layer_idx, const char* suffix) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "/layer_%02d_%s", layer_idx, suffix);
    return moe_dir + buf;
}

static bool pread_exact(int fd, void* dst, size_t n, off_t off) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::pread(fd, p + got, n - got, off + static_cast<off_t>(got));
        if (r <= 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
}

static void stop_sq2_prefetch_worker(KimiV7MoeRuntime* rt) {
    rt->prefetch_cancel.store(true, std::memory_order_release);
    if (rt->prefetch_worker.joinable()) {
        rt->prefetch_worker.join();
    }
    rt->has_active_prefetch.store(false, std::memory_order_release);
}

static int32_t parse_layer_idx_from_path(const char* path) {
    if (!path) return -1;
    // パス途中のディレクトリ名に "layer_" が含まれても誤認識しないようベースネームを優先検索する
    const char* slash = std::strrchr(path, '/');
    const char* search_base = slash ? (slash + 1) : path;
    const char* p = std::strstr(search_base, "layer_");
    if (!p) p = std::strstr(path, "layer_");
    if (!p) return -1;
    p += 6;
    if (p[0] < '0' || p[0] > '9' || p[1] < '0' || p[1] > '9') return -1;
    const int32_t il = (p[0] - '0') * 10 + (p[1] - '0');
    return (il >= 1 && il < kNumLayersTotal) ? il : -1;
}

static void wait_pending_evict_for_layer(KimiV7MoeRuntime* rt, int32_t layer_idx) {
    if (layer_idx < 1 || layer_idx >= kNumLayersTotal) return;
    std::unique_lock<std::mutex> lk(rt->evict_mutex);
    rt->evict_done_cv.wait(lk, [rt, layer_idx]() {
        return rt->evict_pending_layers.find(layer_idx) == rt->evict_pending_layers.end();
    });
}

static void evict_worker_loop(KimiV7MoeRuntime* rt) {
    for (;;) {
        int32_t layer_idx = -1;
        {
            std::unique_lock<std::mutex> lk(rt->evict_mutex);
            rt->evict_cv.wait(lk, [rt]() {
                return rt->evict_stop || !rt->evict_queue.empty();
            });
            if (rt->evict_queue.empty()) {
                if (rt->evict_stop) break;
                continue;
            }
            layer_idx = rt->evict_queue.front();
            rt->evict_queue.pop_front();
        }
        std::string dir_copy;
        {
            std::lock_guard<std::mutex> lk(rt->fd_mutex);
            dir_copy = rt->moe_dir;
        }
#ifdef POSIX_FADV_DONTNEED
        if (!dir_copy.empty() && layer_idx >= 1 && layer_idx < kNumLayersTotal) {
            const int fd_sq2 = get_or_open_readonly_fd(rt, format_layer_pack_path(dir_copy, layer_idx, "h64sq2.bin"));
            if (fd_sq2 >= 0) (void)::posix_fadvise(fd_sq2, 0, 0, POSIX_FADV_DONTNEED);
            const int fd_fine = get_or_open_readonly_fd(rt, format_layer_pack_path(dir_copy, layer_idx, "h64sq4_fine.bin"));
            if (fd_fine >= 0) (void)::posix_fadvise(fd_fine, 0, 0, POSIX_FADV_DONTNEED);
        }
#else
        (void)dir_copy;
#endif
        {
            std::lock_guard<std::mutex> lk(rt->evict_mutex);
            rt->evict_pending_layers.erase(layer_idx);
            if (rt->evict_pending_layers.empty()) {
                rt->has_pending_evict.store(false, std::memory_order_release);
            }
        }
        rt->evict_done_cv.notify_all();
    }
}

static void free_expert_lru_buffers(KimiV7MoeRuntime* rt) {
    if (!rt) return;
    cudaSetDevice(rt->gpu_idx);
    if (rt->d_sq2_cache) {
        cudaFree(rt->d_sq2_cache);
        rt->d_sq2_cache = nullptr;
    }
    if (rt->d_fine_cache) {
        cudaFree(rt->d_fine_cache);
        rt->d_fine_cache = nullptr;
    }
    if (rt->h_fine_scatter_dst) {
        cudaFreeHost(rt->h_fine_scatter_dst);
        rt->h_fine_scatter_dst = nullptr;
    }
    if (rt->d_fine_scatter_dst) {
        cudaFree(rt->d_fine_scatter_dst);
        rt->d_fine_scatter_dst = nullptr;
    }
    rt->sq2_cache_cap = 0;
    rt->fine_cache_cap = 0;
    rt->sq2_cache.reset(0, 0);
    rt->fine_cache.reset(0, 0);
}

static void free_nvfp4_buffers(KimiV7MoeRuntime* rt) {
    if (!rt) return;
    cudaSetDevice(rt->gpu_idx);
    if (rt->h_nvfp4_pinned) {
        cudaFreeHost(rt->h_nvfp4_pinned);
        rt->h_nvfp4_pinned = nullptr;
    }
    if (rt->h_nvfp4_unit_idx) {
        cudaFreeHost(rt->h_nvfp4_unit_idx);
        rt->h_nvfp4_unit_idx = nullptr;
    }
    if (rt->d_nvfp4_units) {
        cudaFree(rt->d_nvfp4_units);
        rt->d_nvfp4_units = nullptr;
    }
    if (rt->d_nvfp4_unit_idx) {
        cudaFree(rt->d_nvfp4_unit_idx);
        rt->d_nvfp4_unit_idx = nullptr;
    }
    if (rt->d_nvfp4_scales2) {
        cudaFree(rt->d_nvfp4_scales2);
        rt->d_nvfp4_scales2 = nullptr;
    }
    rt->nvfp4_cache_cap = 0;
    rt->last_nvfp4_scales2_pack_id = 0u;
    rt->nvfp4_slot_cache.reset_capacity(0);
}

static bool get_or_load_nvfp4_meta(
    KimiV7MoeRuntime* rt,
    const std::string& path,
    int* out_fd,
    const kimi_v7::Nvfp4PackMeta** out_meta) {
    const int fd = get_or_open_readonly_fd(rt, path);
    if (fd < 0) return false;
    auto it = rt->nvfp4_meta_cache.find(path);
    if (it == rt->nvfp4_meta_cache.end()) {
        kimi_v7::Nvfp4PackMeta parsed{};
        if (!kimi_v7::parse_nvfp4_pack_meta(fd, rt->next_nvfp4_pack_id, &parsed) ||
            parsed.n_experts > static_cast<uint32_t>(kNumExpertsTotal)) {
            std::fprintf(stderr, "[V7-NVFP4] Invalid KISNV7N4 pack header or truncated file: '%s'\n", path.c_str());
            return false;
        }
        rt->next_nvfp4_pack_id += 1u;
        it = rt->nvfp4_meta_cache.emplace(path, std::move(parsed)).first;
    }
    if (out_fd) *out_fd = fd;
    if (out_meta) *out_meta = &it->second;
    return true;
}

static void stop_evict_worker(KimiV7MoeRuntime* rt) {
    {
        std::lock_guard<std::mutex> lk(rt->evict_mutex);
        rt->evict_stop = true;
    }
    rt->evict_cv.notify_all();
    if (rt->evict_worker.joinable()) {
        rt->evict_worker.join();
    }
}

static inline float decode_fp8_e4m3fn_host(uint8_t b) {
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const int exp = (b >> 3) & 0x0F;
    const int mant = b & 0x07;
    if (exp == 0) return sign * (static_cast<float>(mant) * 0.125f) * 0.015625f;
    if (exp == 15 && mant == 7) return 0.0f;
    return sign * std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
}

static inline float decode_fp4_host(int nib) {
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f,
    };
    return kLut[nib & 0x0F];
}

struct Sq2TransferItem {
    int32_t exp_id;
    int32_t vram_slot;
};

constexpr uint16_t kForcedPreloadMinAdmitFreq = 2u;
// オートマトン裏スレッドの純 CPU プリステージ並列度上限 (GPU 順伝播中の CPU 干渉防止)
constexpr int32_t  kWarmDramMaxIoThreads      = 4;

static inline uint64_t make_sq2_cache_key(int32_t layer_idx, int32_t exp_id) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(layer_idx)) << 16) |
           static_cast<uint64_t>(static_cast<uint32_t>(exp_id) & 0xFFFFu);
}

// SQ2 ミスエントリ群を Host DRAM キャッシュ -> (RDMA またはローカル POSIX pread) -> 結合 Async H2D の順で
// VRAM (`dst_vram_base`) へ転送する共通ヘルパ (`forward_layer` と `preload_hot_experts` の双方で使用)。
//   - DRAM キャッシュ既定 OFF (`cap == 0`) 時は `dram_cache.enabled()` 1 回のみ確認し追加オーバーヘッドゼロ。
//   - `use_dram == true` かつローカル `pread_exact` 成功時は該当スライスへ即 `POSIX_FADV_DONTNEED` を発行し、
//     OS PageCache との二重キャッシュおよび Swap 圧迫を根絶する (`use_dram == false` 時は呼ばない)。
//   - `insert_into_dram_on_miss == false` (起動プレウォーム等の VRAM 初期充填段階) では VRAM 常駐分を
//     DRAM へ重複複製せず、満杯後の追い出し／話題切替分のみを排他格納する。
//   - `sync_at_end == true` 時は最終 `cudaStreamSynchronize` + `cudaGetLastError` 検査まで実施し、
//     `out_io_ms` (DRAM+SSD/RDMA) と `out_h2d_ms` (H2D DMA 発行+待機) を分離計測する。
//   - 戻り値: `0` = 成功, `-3` = `sq2_path` open 失敗/無効層, `-5` = 読込/RDMA 失敗, `-8` = CUDA 失敗。
static int32_t fetch_sq2_entries_to_vram(
    KimiV7MoeRuntime* rt,
    const char* sq2_path,
    int32_t layer_idx,
    const Sq2TransferItem* sq2_misses,
    int32_t n_items,
    uint8_t* dst_vram_base,
    bool sync_at_end,
    bool insert_into_dram_on_miss,
    double* out_io_ms,
    double* out_h2d_ms) {
    if (out_io_ms) *out_io_ms = 0.0;
    if (out_h2d_ms) *out_h2d_ms = 0.0;
    if (n_items <= 0) return 0;

    const bool use_rdma = (rt->rdma_client != nullptr && rt->rdma_client->is_connected());
    HostDramSq2Cache& dram_cache = HostDramSq2Cache::instance();
    const bool use_dram = (dram_cache.enabled() && layer_idx >= 1 && layer_idx < kNumLayersTotal);

    double io_ms = 0.0;
    double h2d_ms = 0.0;
    int io_err = 0;

    auto submit_coalesced_h2d = [&](const uint8_t* src_base, int32_t w_beg, int32_t c_beg, int32_t c_end) {
        const double t_h0 = now_ms();
        for (int32_t i = c_beg; i < c_end; ) {
            int32_t j = i + 1;
            while (j < c_end && sq2_misses[j].vram_slot == sq2_misses[j - 1].vram_slot + 1) {
                ++j;
            }
            const size_t dst_off = static_cast<size_t>(sq2_misses[i].vram_slot) * kSq2ExpertStrideBytes;
            const size_t src_off = static_cast<size_t>(i - w_beg) * kSq2ExpertStrideBytes;
            const size_t copy_bytes = static_cast<size_t>(j - i) * kSq2ExpertStrideBytes;
            cudaMemcpyAsync(dst_vram_base + dst_off,
                            src_base + src_off,
                            copy_bytes,
                            cudaMemcpyHostToDevice,
                            rt->stream);
            i = j;
        }
        h2d_ms += (now_ms() - t_h0);
    };

    if (use_rdma) {
        if (layer_idx < 1 || layer_idx >= kNumLayersTotal) {
            return -3;
        }
        const int32_t max_rdma_sq2 = static_cast<int32_t>(
            rt->rdma_client->staging_bytes() / kSq2ExpertStrideBytes);
        if (max_rdma_sq2 <= 0) {
            return -5;
        }
        const uint32_t sq2_fid = kimi_v7::rdma::make_rdma_file_id(
            static_cast<uint32_t>(layer_idx), kimi_v7::rdma::kRdmaFileKindSq2);
        std::vector<kimi_v7::rdma::BatchItem> batch;
        batch.reserve(static_cast<size_t>(std::min(n_items, max_rdma_sq2)));
        std::vector<int32_t> rdma_miss_local;
        if (use_dram) {
            rdma_miss_local.reserve(static_cast<size_t>(std::min(n_items, max_rdma_sq2)));
        }

        for (int32_t w_beg = 0; w_beg < n_items; w_beg += max_rdma_sq2) {
            if (w_beg > 0) {
                const double t_s0 = now_ms();
                cudaStreamSynchronize(rt->stream);
                h2d_ms += (now_ms() - t_s0);
            }
            const int32_t w_end = std::min(n_items, w_beg + max_rdma_sq2);
            const int32_t chunk_n = w_end - w_beg;
            uint8_t* staging_base = rt->rdma_client->staging_ptr();
            const double t_i0 = now_ms();
            batch.clear();

            if (use_dram) {
                std::vector<uint8_t> dram_hit(static_cast<size_t>(chunk_n), 0u);
                #pragma omp parallel for num_threads(rt->io_threads) schedule(static)
                for (int32_t k = 0; k < chunk_n; ++k) {
                    const uint64_t dkey = make_sq2_cache_key(layer_idx, sq2_misses[w_beg + k].exp_id);
                    uint8_t* dst_ptr = staging_base + static_cast<size_t>(k) * kSq2ExpertStrideBytes;
                    if (dram_cache.lookup_copy(dkey, dst_ptr, kSq2ExpertStrideBytes)) {
                        dram_hit[static_cast<size_t>(k)] = 1u;
                    }
                }
                rdma_miss_local.clear();
                for (int32_t k = 0; k < chunk_n; ++k) {
                    if (dram_hit[static_cast<size_t>(k)]) continue;
                    rdma_miss_local.push_back(k);
                    const int32_t eid = sq2_misses[w_beg + k].exp_id;
                    const uint64_t f_off = static_cast<uint64_t>(kHeaderBytes) +
                                           static_cast<uint64_t>(eid) * static_cast<uint64_t>(kSq2ExpertStrideBytes);
                    const uint64_t d_off = static_cast<uint64_t>(k) * static_cast<uint64_t>(kSq2ExpertStrideBytes);
                    batch.push_back(kimi_v7::rdma::BatchItem{
                        sq2_fid, 0u, f_off, static_cast<uint64_t>(kSq2ExpertStrideBytes), d_off});
                }
            } else {
                for (int32_t i = w_beg; i < w_end; ++i) {
                    const int32_t eid = sq2_misses[i].exp_id;
                    const uint64_t f_off = static_cast<uint64_t>(kHeaderBytes) +
                                           static_cast<uint64_t>(eid) * static_cast<uint64_t>(kSq2ExpertStrideBytes);
                    const uint64_t d_off = static_cast<uint64_t>(i - w_beg) *
                                           static_cast<uint64_t>(kSq2ExpertStrideBytes);
                    batch.push_back(kimi_v7::rdma::BatchItem{
                        sq2_fid, 0u, f_off, static_cast<uint64_t>(kSq2ExpertStrideBytes), d_off});
                }
            }

            if (!batch.empty()) {
                kimi_v7::rdma::BatchDone done{};
                const int32_t r_rc = rt->rdma_client->fetch_batch(
                    batch.data(), static_cast<uint32_t>(batch.size()), &done);
                if (r_rc != kimi_v7::rdma::kRdmaStatusOk) {
                    io_ms += (now_ms() - t_i0);
                    io_err = 1;
                    break;
                }
                rt->rdma_batches += 1;
                rt->rdma_bytes += static_cast<int64_t>(done.total_bytes);
                rt->rdma_pread_ms += static_cast<double>(done.pread_ns) * 1e-6;
                rt->rdma_wire_ms += static_cast<double>(done.rdma_ns) * 1e-6;

                if (use_dram && insert_into_dram_on_miss && !rdma_miss_local.empty()) {
                    const int32_t n_ins = static_cast<int32_t>(rdma_miss_local.size());
                    #pragma omp parallel for num_threads(rt->io_threads) schedule(static)
                    for (int32_t m = 0; m < n_ins; ++m) {
                        const int32_t k = rdma_miss_local[static_cast<size_t>(m)];
                        const uint64_t dkey = make_sq2_cache_key(layer_idx, sq2_misses[w_beg + k].exp_id);
                        const uint8_t* src_ptr = staging_base + static_cast<size_t>(k) * kSq2ExpertStrideBytes;
                        (void)dram_cache.insert_copy(dkey, src_ptr, kSq2ExpertStrideBytes);
                    }
                }
            }
            io_ms += (now_ms() - t_i0);
            submit_coalesced_h2d(staging_base, w_beg, w_beg, w_end);
        }
    } else {
        int fd_sq2 = -1;
        if (!use_dram) {
            fd_sq2 = get_or_open_readonly_fd(rt, std::string(sq2_path));
            if (fd_sq2 < 0) {
                return -3;
            }
        }
        int32_t open_err = 0;
        for (int32_t w_beg = 0; w_beg < n_items; w_beg += rt->max_slots) {
            if (w_beg > 0) {
                const double t_s0 = now_ms();
                cudaStreamSynchronize(rt->stream);
                h2d_ms += (now_ms() - t_s0);
            }
            const int32_t w_end = std::min(n_items, w_beg + rt->max_slots);
            for (int32_t c_beg = w_beg; c_beg < w_end; c_beg += kSq2PipeChunkExperts) {
                const int32_t c_end = std::min(w_end, c_beg + kSq2PipeChunkExperts);
                const int32_t c_len = c_end - c_beg;
                const double t_i0 = now_ms();

                if (use_dram) {
                    uint8_t dram_hit[kSq2PipeChunkExperts] = {};
                    #pragma omp parallel for num_threads(rt->io_threads) schedule(static)
                    for (int32_t k = 0; k < c_len; ++k) {
                        const int32_t idx = c_beg + k;
                        const size_t stage_slot = static_cast<size_t>(idx - w_beg);
                        uint8_t* dst_ptr = rt->h_sq2_pinned + stage_slot * kSq2ExpertStrideBytes;
                        const uint64_t dkey = make_sq2_cache_key(layer_idx, sq2_misses[idx].exp_id);
                        if (dram_cache.lookup_copy(dkey, dst_ptr, kSq2ExpertStrideBytes)) {
                            dram_hit[k] = 1u;
                        }
                    }
                    int32_t disk_misses[kSq2PipeChunkExperts];
                    int32_t n_disk_misses = 0;
                    for (int32_t k = 0; k < c_len; ++k) {
                        if (!dram_hit[k]) {
                            disk_misses[n_disk_misses++] = c_beg + k;
                        }
                    }
                    if (n_disk_misses > 0) {
                        if (fd_sq2 < 0) {
                            fd_sq2 = get_or_open_readonly_fd(rt, std::string(sq2_path));
                            if (fd_sq2 < 0) {
                                io_ms += (now_ms() - t_i0);
                                open_err = 1;
                                break;
                            }
                        }
                        #pragma omp parallel for num_threads(rt->io_threads) schedule(dynamic, 1)
                        for (int32_t m = 0; m < n_disk_misses; ++m) {
                            const int32_t idx = disk_misses[m];
                            const size_t stage_slot = static_cast<size_t>(idx - w_beg);
                            uint8_t* dst_ptr = rt->h_sq2_pinned + stage_slot * kSq2ExpertStrideBytes;
                            const off_t off = static_cast<off_t>(
                                kHeaderBytes + static_cast<size_t>(sq2_misses[idx].exp_id) * kSq2ExpertStrideBytes);
                            if (!pread_exact(fd_sq2, dst_ptr, kSq2ExpertStrideBytes, off)) {
                                #pragma omp atomic write
                                io_err = 1;
                            } else {
                                advise_dontneed_slice(fd_sq2, off, kSq2ExpertStrideBytes);
                                if (insert_into_dram_on_miss) {
                                    const uint64_t dkey = make_sq2_cache_key(layer_idx, sq2_misses[idx].exp_id);
                                    (void)dram_cache.insert_copy(dkey, dst_ptr, kSq2ExpertStrideBytes);
                                }
                            }
                        }
                    }
                } else {
                    #pragma omp parallel for num_threads(rt->io_threads) schedule(dynamic, 1)
                    for (int32_t i = c_beg; i < c_end; ++i) {
                        const off_t off = static_cast<off_t>(
                            kHeaderBytes + static_cast<size_t>(sq2_misses[i].exp_id) * kSq2ExpertStrideBytes);
                        const size_t stage_slot = static_cast<size_t>(i - w_beg);
                        if (!pread_exact(fd_sq2,
                                         rt->h_sq2_pinned + stage_slot * kSq2ExpertStrideBytes,
                                         kSq2ExpertStrideBytes, off)) {
                            #pragma omp atomic write
                            io_err = 1;
                        }
                    }
                }

                io_ms += (now_ms() - t_i0);
                if (io_err) break;
                submit_coalesced_h2d(rt->h_sq2_pinned, w_beg, c_beg, c_end);
            }
            if (open_err || io_err) break;
        }
        if (open_err) {
            cudaStreamSynchronize(rt->stream);
            if (out_io_ms) *out_io_ms = io_ms;
            if (out_h2d_ms) *out_h2d_ms = h2d_ms;
            return -3;
        }
    }

    if (io_err) {
        cudaStreamSynchronize(rt->stream);
        if (out_io_ms) *out_io_ms = io_ms;
        if (out_h2d_ms) *out_h2d_ms = h2d_ms;
        return -5;
    }

    if (sync_at_end) {
        const double t_s0 = now_ms();
        cudaStreamSynchronize(rt->stream);
        h2d_ms += (now_ms() - t_s0);
        if (cudaGetLastError() != cudaSuccess) {
            if (out_io_ms) *out_io_ms = io_ms;
            if (out_h2d_ms) *out_h2d_ms = h2d_ms;
            return -8;
        }
    }

    if (out_io_ms) *out_io_ms = io_ms;
    if (out_h2d_ms) *out_h2d_ms = h2d_ms;
    return 0;
}

}  // namespace

extern "C" {

void kimi_v7_moe_destroy(void* handle);

// 拡張作成 ABI: ホスト側ピン留めステージング容量 (`max_batch_slots`, `max_fine_staging`) と
// 安全空き VRAM 下限 (`min_free_mib`, 0 時は既定 VRAM 安全保護フロア) を個別に制御する。
// 所有権: 返却ハンドルは呼び出し側が所有し、`kimi_v7_moe_destroy()` で必ず解放する。
void* kimi_v7_moe_create_ex(
    int32_t gpu_idx,
    int32_t max_batch_slots,
    int32_t max_fine_staging,
    int32_t num_io_threads,
    int32_t min_free_mib) {
    if (cudaSetDevice(gpu_idx) != cudaSuccess) return nullptr;
    auto* rt = new KimiV7MoeRuntime();
    rt->gpu_idx = gpu_idx;
    rt->max_slots = std::max(kMinBatchStagingSlots, std::min(max_batch_slots, kMaxUniqueSlots));
    rt->max_fine_records = (max_fine_staging <= 0)
                               ? kDefaultMaxFineRecords
                               : std::max(kMinFineStagingRecords,
                                          std::min(max_fine_staging, kMaxFineStagingRecords));
    rt->io_threads = std::max(1, num_io_threads);
    // プロセス共有 read-only FD キャッシュの参照カウントを確保 (失敗時・破棄時に必ず release_runtime)
    kimi_v7::SharedReadOnlyFdCache::instance().acquire_runtime();
    rt->shared_fd_acquired = true;

    const size_t sq2_cap = static_cast<size_t>(rt->max_slots) * kSq2ExpertStrideBytes;
    const size_t fine_cap = static_cast<size_t>(rt->max_fine_records) * kFineNeuronRecordBytes;

    // GPU アーキテクチャ別の既定安全空き VRAM 下限 (sm_70: >= 1.0 GiB, sm_86+: >= 2.0 GiB)
    // 複数専用 GPU 等で `min_free_mib > 0` が明示された場合は指定下限を採用する。
    cudaDeviceProp dev_prop{};
    size_t default_min_free_bytes = kGpu4MinFreeAfterAllocBytes;
    if (cudaGetDeviceProperties(&dev_prop, gpu_idx) == cudaSuccess) {
        rt->sm_major = dev_prop.major;
        rt->sm_minor = dev_prop.minor;
        if (dev_prop.major == 7) {
            default_min_free_bytes = kSm70MinFreeAfterAllocBytes;
        }
    }
    rt->min_free_after_alloc_bytes = (min_free_mib > 0)
                                         ? (static_cast<size_t>(min_free_mib) * kBytesPerMiB)
                                         : default_min_free_bytes;

    size_t vfree = 0, vtot = 0;
    query_device_free_bytes_unified_aware(rt->gpu_idx, &vfree, &vtot);
    if (vfree < sq2_cap + fine_cap + rt->min_free_after_alloc_bytes) {
        std::fprintf(stderr, "[V7-RT] Insufficient GPU %d (sm_%d%d) VRAM headroom (free=%.2f GiB, need=%.2f GiB + %.2f GiB)\n",
                     gpu_idx, dev_prop.major, dev_prop.minor,
                     vfree / (1024.0 * 1024.0 * 1024.0),
                     (sq2_cap + fine_cap) / (1024.0 * 1024.0 * 1024.0),
                     rt->min_free_after_alloc_bytes / (1024.0 * 1024.0 * 1024.0));
        if (rt->shared_fd_acquired) {
            kimi_v7::SharedReadOnlyFdCache::instance().release_runtime();
            rt->shared_fd_acquired = false;
        }
        delete rt;
        return nullptr;
    }

    if (cudaStreamCreateWithFlags(&rt->stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&rt->ev_y_ready, cudaEventDisableTiming) != cudaSuccess ||
        cudaMallocHost(&rt->h_sq2_pinned, sq2_cap) != cudaSuccess ||
        cudaMallocHost(&rt->h_fine_pinned, fine_cap) != cudaSuccess ||
        cudaMallocHost(&rt->h_top_ids, kMaxFineSlotIndices * sizeof(uint16_t)) != cudaSuccess ||
        cudaMallocHost(&rt->h_fine_slot_idx, kMaxFineSlotIndices * sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&rt->h_fast_h2d, sizeof(Sq2FastH2DPack)) != cudaSuccess ||
        cudaMallocHost(&rt->h_y_pinned, static_cast<size_t>(kMaxRuntimeTokens) * kLatentDim * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&rt->d_sq2, sq2_cap) != cudaSuccess ||
        cudaMalloc(&rt->d_fine_gathered, fine_cap) != cudaSuccess ||
        cudaMalloc(&rt->d_fine_slot_idx, kMaxFineSlotIndices * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&rt->d_fast_h2d, sizeof(Sq2FastH2DPack)) != cudaSuccess ||
        cudaMalloc(&rt->d_x, static_cast<size_t>(kMaxRuntimeTokens) * kLatentDim * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&rt->d_x_rot, static_cast<size_t>(kMaxRuntimeTokens) * kLatentDim * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&rt->d_slot_ids, static_cast<size_t>(kMaxRuntimeTokens) * kMaxRuntimeK * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&rt->d_route_w, static_cast<size_t>(kMaxRuntimeTokens) * kMaxRuntimeK * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&rt->d_act_sq2, static_cast<size_t>(kMaxRuntimeTokens) * kMaxRuntimeK * kFfnNeurons * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&rt->d_score, static_cast<size_t>(kMaxRuntimeTokens) * kMaxRuntimeK * kFfnNeurons * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&rt->d_top_ids, kMaxFineSlotIndices * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc(&rt->d_act_sq4, kMaxFineSlotIndices * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&rt->d_y_splits, static_cast<size_t>(kMaxRuntimeTokens) * kWdownExpertSplits * kLatentDim * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&rt->d_y, static_cast<size_t>(kMaxRuntimeTokens) * kLatentDim * sizeof(float)) != cudaSuccess) {
        std::fprintf(stderr, "[V7-RT] cudaMalloc / cudaMallocHost failed\n");
        kimi_v7_moe_destroy(static_cast<void*>(rt));
        return nullptr;
    }
    rt->evict_worker = std::thread(evict_worker_loop, rt);
    return static_cast<void*>(rt);
}

// 100% 後方互換ラッパ (既定 Fine 65,536 レコード・既定の安全空き VRAM フロアを使用)
void* kimi_v7_moe_create(int32_t gpu_idx, int32_t max_unique_experts, int32_t io_threads) {
    return kimi_v7_moe_create_ex(
        gpu_idx, max_unique_experts, kDefaultMaxFineRecords, io_threads, 0);
}

void kimi_v7_moe_destroy(void* handle) {
    if (!handle) return;
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    // 必ず非同期先読み・退去スレッドを完全停止してから共有 FD 参照カウントとピン留めメモリを解放する。
    // 最後のランタイム破棄時のみ共有 FD キャッシュが全 close されるため、他 GPU ランタイムの FD 参照を壊さない。
    stop_sq2_prefetch_worker(rt);
    stop_evict_worker(rt);
    disconnect_rdma_internal(rt);
    if (rt->shared_fd_acquired) {
        kimi_v7::SharedReadOnlyFdCache::instance().release_runtime();
        rt->shared_fd_acquired = false;
    }
    cudaSetDevice(rt->gpu_idx);
    if (rt->ev_y_ready) cudaEventDestroy(rt->ev_y_ready);
    if (rt->stream) cudaStreamDestroy(rt->stream);
    if (rt->h_sq2_pinned) cudaFreeHost(rt->h_sq2_pinned);
    if (rt->h_fine_pinned) cudaFreeHost(rt->h_fine_pinned);
    if (rt->h_top_ids) cudaFreeHost(rt->h_top_ids);
    if (rt->h_fine_slot_idx) cudaFreeHost(rt->h_fine_slot_idx);
    if (rt->h_fast_h2d) cudaFreeHost(rt->h_fast_h2d);
    if (rt->h_y_pinned) cudaFreeHost(rt->h_y_pinned);
    if (rt->d_sq2) cudaFree(rt->d_sq2);
    if (rt->d_fine_gathered) cudaFree(rt->d_fine_gathered);
    if (rt->d_fine_slot_idx) cudaFree(rt->d_fine_slot_idx);
    if (rt->d_fast_h2d) cudaFree(rt->d_fast_h2d);
    if (rt->d_x) cudaFree(rt->d_x);
    if (rt->d_x_rot) cudaFree(rt->d_x_rot);
    if (rt->d_slot_ids) cudaFree(rt->d_slot_ids);
    if (rt->d_route_w) cudaFree(rt->d_route_w);
    if (rt->d_act_sq2) cudaFree(rt->d_act_sq2);
    if (rt->d_score) cudaFree(rt->d_score);
    if (rt->d_top_ids) cudaFree(rt->d_top_ids);
    if (rt->d_act_sq4) cudaFree(rt->d_act_sq4);
    if (rt->d_y_splits) cudaFree(rt->d_y_splits);
    if (rt->d_y) cudaFree(rt->d_y);
    free_expert_lru_buffers(rt);
    free_nvfp4_buffers(rt);
    rt->nvfp4_meta_cache.clear();
    delete rt;
}

// 安全空き VRAM 下限 (`min_free_mib`) を後から更新する (0 以下で既定 VRAM 安全保護フロアへ復帰)。
// Spine 常駐後に LRU キャッシュを自動確保する構成で専用 GPU ヘッドルームを反映するために用いる。
int32_t kimi_v7_moe_set_min_free_mib(void* handle, int32_t min_free_mib) {
    if (!handle) return -1;
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    if (min_free_mib > 0) {
        rt->min_free_after_alloc_bytes = static_cast<size_t>(min_free_mib) * kBytesPerMiB;
    } else {
        rt->min_free_after_alloc_bytes =
            (rt->sm_major == 7) ? kSm70MinFreeAfterAllocBytes : kGpu4MinFreeAfterAllocBytes;
    }
    return 0;
}

// O(1) VRAM Hot-Expert LRU キャッシュ (`d_sq2_cache` + `d_fine_cache`) を初期化する。
// 入力仕様:
//   - `sq2_cache_experts`: 0=無効, >0=明示スロット数 (>= rt->max_slots 必須), <0=残余空き VRAM から自動計算
//   - `fine_cache_neurons`: 0=無効, >0=明示ニューロン数 (>= rt->max_fine_records 必須), <0=残余空き VRAM から自動計算
//   - 両方 <0 の場合は `(free_vram - min_free_after_alloc_bytes)` を 80% SQ2 / 20% Fine で分割する。
// 失敗条件:
//   - `rt->min_free_after_alloc_bytes` を下回る明示指定、下限未満の明示指定、または `cudaMalloc` 失敗時は
//     負エラーコードを返し既存の不完全確保を全解放する (非キャッシュ経路は無傷維持)。
int32_t kimi_v7_moe_init_expert_lru_cache(
    void* handle,
    int32_t sq2_cache_experts,
    int32_t fine_cache_neurons) {
    if (!handle) return -1;
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);

    if (sq2_cache_experts > 0 && sq2_cache_experts < rt->max_slots) {
        std::fprintf(stderr,
                     "[V7-LRU] GPU %d sq2_cache_experts (%d) must be 0 or >= max_batch_slots (%d)\n",
                     rt->gpu_idx, sq2_cache_experts, rt->max_slots);
        return -2;
    }
    if (fine_cache_neurons > 0 && fine_cache_neurons < rt->max_fine_records) {
        std::fprintf(stderr,
                     "[V7-LRU] GPU %d fine_cache_neurons (%d) must be 0 or >= max_fine_staging (%d)\n",
                     rt->gpu_idx, fine_cache_neurons, rt->max_fine_records);
        return -2;
    }

    cudaSetDevice(rt->gpu_idx);
    if (rt->stream) cudaStreamSynchronize(rt->stream);
    free_expert_lru_buffers(rt);
    rt->sq2_lru_hits = 0;
    rt->sq2_lru_misses = 0;
    rt->fine_lru_hits = 0;
    rt->fine_lru_misses = 0;

    if (sq2_cache_experts == 0 && fine_cache_neurons == 0) {
        return 0;
    }

    size_t vfree = 0, vtot = 0;
    query_device_free_bytes_unified_aware(rt->gpu_idx, &vfree, &vtot);
    const size_t budget_bytes =
        (vfree > rt->min_free_after_alloc_bytes) ? (vfree - rt->min_free_after_alloc_bytes) : 0u;
    const size_t scatter_dst_bytes = static_cast<size_t>(rt->max_fine_records) * sizeof(int32_t);

    int32_t target_sq2 = 0;
    int32_t target_fine = 0;

    if (sq2_cache_experts < 0 && fine_cache_neurons < 0) {
        const size_t usable_with_scatter =
            (budget_bytes > scatter_dst_bytes) ? (budget_bytes - scatter_dst_bytes) : 0u;
        const size_t sq2_budget = (usable_with_scatter * kLruAutoSq2SharePercent) / kLruAutoPercentDenom;
        const size_t fine_budget = usable_with_scatter - sq2_budget;
        int64_t calc_fine = static_cast<int64_t>(fine_budget / kFineNeuronRecordBytes);
        if (calc_fine < static_cast<int64_t>(rt->max_fine_records)) {
            target_fine = 0;
        } else {
            target_fine = static_cast<int32_t>(std::min<int64_t>(calc_fine, kMaxLruFineNeurons));
        }
        const size_t fine_used_bytes =
            (target_fine > 0)
                ? (static_cast<size_t>(target_fine) * kFineNeuronRecordBytes + scatter_dst_bytes)
                : 0u;
        const size_t sq2_rem_bytes = (budget_bytes > fine_used_bytes) ? (budget_bytes - fine_used_bytes) : 0u;
        const int64_t calc_sq2 = static_cast<int64_t>(sq2_rem_bytes / kSq2ExpertStrideBytes);
        if (calc_sq2 >= static_cast<int64_t>(rt->max_slots)) {
            target_sq2 = static_cast<int32_t>(std::min<int64_t>(calc_sq2, kMaxLruSq2Experts));
        }
    } else if (sq2_cache_experts < 0) {
        target_fine = fine_cache_neurons;
        const size_t fine_need =
            (target_fine > 0)
                ? (static_cast<size_t>(target_fine) * kFineNeuronRecordBytes + scatter_dst_bytes)
                : 0u;
        if (fine_need > budget_bytes) {
            std::fprintf(stderr,
                         "[V7-LRU] GPU %d insufficient VRAM for explicit fine_cache_neurons=%d (budget=%.2f GiB, need=%.2f GiB)\n",
                         rt->gpu_idx, target_fine,
                         budget_bytes / (1024.0 * 1024.0 * 1024.0),
                         fine_need / (1024.0 * 1024.0 * 1024.0));
            return -3;
        }
        const size_t sq2_rem_bytes = budget_bytes - fine_need;
        const int64_t calc_sq2 = static_cast<int64_t>(sq2_rem_bytes / kSq2ExpertStrideBytes);
        if (calc_sq2 >= static_cast<int64_t>(rt->max_slots)) {
            target_sq2 = static_cast<int32_t>(std::min<int64_t>(calc_sq2, kMaxLruSq2Experts));
        }
    } else if (fine_cache_neurons < 0) {
        target_sq2 = sq2_cache_experts;
        const size_t sq2_need = static_cast<size_t>(target_sq2) * kSq2ExpertStrideBytes;
        if (sq2_need > budget_bytes) {
            std::fprintf(stderr,
                         "[V7-LRU] GPU %d insufficient VRAM for explicit sq2_cache_experts=%d (budget=%.2f GiB, need=%.2f GiB)\n",
                         rt->gpu_idx, target_sq2,
                         budget_bytes / (1024.0 * 1024.0 * 1024.0),
                         sq2_need / (1024.0 * 1024.0 * 1024.0));
            return -3;
        }
        const size_t fine_rem = budget_bytes - sq2_need;
        const size_t fine_avail = (fine_rem > scatter_dst_bytes) ? (fine_rem - scatter_dst_bytes) : 0u;
        const int64_t calc_fine = static_cast<int64_t>(fine_avail / kFineNeuronRecordBytes);
        if (calc_fine >= static_cast<int64_t>(rt->max_fine_records)) {
            target_fine = static_cast<int32_t>(std::min<int64_t>(calc_fine, kMaxLruFineNeurons));
        }
    } else {
        target_sq2 = std::min(sq2_cache_experts, kMaxLruSq2Experts);
        target_fine = std::min(fine_cache_neurons, kMaxLruFineNeurons);
        const size_t total_need =
            static_cast<size_t>(target_sq2) * kSq2ExpertStrideBytes +
            ((target_fine > 0)
                 ? (static_cast<size_t>(target_fine) * kFineNeuronRecordBytes + scatter_dst_bytes)
                 : 0u);
        if (total_need > budget_bytes) {
            std::fprintf(stderr,
                         "[V7-LRU] GPU %d insufficient VRAM for sq2=%d + fine=%d (free=%.2f GiB, budget=%.2f GiB, need=%.2f GiB, safety=%.2f GiB)\n",
                         rt->gpu_idx, target_sq2, target_fine,
                         vfree / (1024.0 * 1024.0 * 1024.0),
                         budget_bytes / (1024.0 * 1024.0 * 1024.0),
                         total_need / (1024.0 * 1024.0 * 1024.0),
                         rt->min_free_after_alloc_bytes / (1024.0 * 1024.0 * 1024.0));
            return -3;
        }
    }

    if (target_sq2 > 0) {
        const size_t sq2_bytes = static_cast<size_t>(target_sq2) * kSq2ExpertStrideBytes;
        if (cudaMalloc(&rt->d_sq2_cache, sq2_bytes) != cudaSuccess) {
            std::fprintf(stderr, "[V7-LRU] GPU %d cudaMalloc failed for d_sq2_cache (%d experts, %.2f GiB)\n",
                         rt->gpu_idx, target_sq2, sq2_bytes / (1024.0 * 1024.0 * 1024.0));
            free_expert_lru_buffers(rt);
            return -4;
        }
        rt->sq2_cache_cap = target_sq2;
        rt->sq2_cache.reset(target_sq2, rt->max_slots);
    }

    if (target_fine > 0) {
        const size_t fine_bytes = static_cast<size_t>(target_fine) * kFineNeuronRecordBytes;
        if (cudaMalloc(&rt->d_fine_cache, fine_bytes) != cudaSuccess ||
            cudaMallocHost(&rt->h_fine_scatter_dst, scatter_dst_bytes) != cudaSuccess ||
            cudaMalloc(&rt->d_fine_scatter_dst, scatter_dst_bytes) != cudaSuccess) {
            std::fprintf(stderr, "[V7-LRU] GPU %d cudaMalloc failed for d_fine_cache (%d neurons, %.2f GiB)\n",
                         rt->gpu_idx, target_fine, fine_bytes / (1024.0 * 1024.0 * 1024.0));
            free_expert_lru_buffers(rt);
            return -4;
        }
        rt->fine_cache_cap = target_fine;
        rt->fine_cache.reset(target_fine, rt->max_fine_records);
    }

    return 0;
}

// 累積 VRAM Hot-Expert LRU 統計 (ヒット数・ミス数・確保スロット容量) を返す。
int32_t kimi_v7_moe_get_lru_stats(
    void* handle,
    int64_t* sq2_hits,
    int64_t* sq2_misses,
    int64_t* fine_hits,
    int64_t* fine_misses,
    int32_t* sq2_cap,
    int32_t* fine_cap) {
    if (!handle) return -1;
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    if (sq2_hits) *sq2_hits = rt->sq2_lru_hits;
    if (sq2_misses) *sq2_misses = rt->sq2_lru_misses;
    if (fine_hits) *fine_hits = rt->fine_lru_hits;
    if (fine_misses) *fine_misses = rt->fine_lru_misses;
    if (sq2_cap) *sq2_cap = rt->sq2_cache_cap;
    if (fine_cap) *fine_cap = rt->fine_cache_cap;
    return 0;
}

// Kimi-Nozo キャッシュ認識ルーティング向け C ABI:
// 指定層 `layer_idx` (`1..92`) で本 GPU の SQ2 Protected Hot Zone に常駐中のエキスパートを
// `out_bitmap_896[e] = 1` として OR 書き出しする (複数 GPU 間で同一 896 B バッファへ直接集約可能)。
int32_t kimi_v7_moe_get_layer_hot_bitmap(
    void* handle,
    int32_t layer_idx,
    uint8_t* out_bitmap_896) {
    if (!handle || !out_bitmap_896) return -1;
    if (layer_idx < 1 || layer_idx >= kNumLayersTotal) return -2;
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    if (rt->sq2_cache_cap > 0 && rt->d_sq2_cache != nullptr) {
        rt->sq2_cache.fill_layer_hot_bitmap(layer_idx, out_bitmap_896);
    }
    return 0;
}

// W-TinyLFU 頻度エイジング C ABI (話題・セッション切替時の LFU 居座り防止):
//   - `shift_bits == 0` または `shift_bits >= 8`: SQ2/Fine 双方の頻度を 0 へリセット
//     (VRAM 常駐ペイロードは保持しつつ、次プロンプトの初回プリフィル `freq=1 > 0` を即昇格許可)。
//   - `1 <= shift_bits <= 7`: 頻度を `>>= shift_bits` で減衰 (既定 `shift_bits = 1` で半減)。
//   - 戻り値: `0` = 正常, `-1` = handle NULL, `-2` = `shift_bits < 0`。
int32_t kimi_v7_moe_decay_lru_freq(void* handle, int32_t shift_bits) {
    if (!handle) return -1;
    if (shift_bits < 0) return -2;
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    if (rt->sq2_cache_cap > 0) {
        rt->sq2_cache.decay_frequencies(shift_bits);
    }
    if (rt->fine_cache_cap > 0) {
        rt->fine_cache.decay_frequencies(shift_bits);
    }
    return 0;
}

// `kimi_v7_moe_prefetch_hint` が層番号から SQ2/Fine ファイルを解決できるよう
// MoE パック格納ディレクトリ (`.../kimi-k31-v7-store/moe`) を事前登録する。
int32_t kimi_v7_moe_set_store_root(void* handle, const char* moe_dir) {
    if (!handle || !moe_dir || moe_dir[0] == '\0') return -1;
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    std::lock_guard<std::mutex> lk(rt->fd_mutex);
    rt->moe_dir = moe_dir;
    while (rt->moe_dir.size() > 1 && rt->moe_dir.back() == '/') {
        rt->moe_dir.pop_back();
    }
    rt->moe_dir_learned.store(true, std::memory_order_release);
    return 0;
}

int32_t kimi_v7_moe_get_last_batch_stats(
    void* handle,
    int32_t* out_unique_exps,
    int32_t* out_total_fine_slots,
    int32_t* out_unique_fine_records) {
    if (!handle) return -1;
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    if (out_unique_exps) *out_unique_exps = rt->last_unique_experts;
    if (out_total_fine_slots) *out_total_fine_slots = rt->last_total_fine_slots;
    if (out_unique_fine_records) *out_unique_fine_records = rt->last_unique_fine_records;
    return 0;
}

int32_t kimi_v7_moe_get_device_sm(void* handle) {
    if (!handle) return 0;
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    return rt->sm_major * 10 + rt->sm_minor;
}

int32_t kimi_v7_moe_get_last_prefetch_hits(void* handle) {
    if (!handle) return 0;
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    return rt->last_sq2_prefetch_hits;
}

// 運用テレメトリ・単体テスト用: プロセス共有 read-only FD キャッシュの現在オープン FD 数を返す。
int32_t kimi_v7_moe_get_shared_fd_cache_count(void) {
    return kimi_v7::SharedReadOnlyFdCache::instance().open_fd_count();
}

// マルチ GPU 実行直前に単一先読みスレッドを安全停止し、全 GPU 合算ユニークエキスパートの
// うち先読み発行完了済みだった正確な件数を返す。
int32_t kimi_v7_moe_stop_and_count_prefetch_hits(
    void* handle,
    const char* sq2_path,
    const int32_t* unique_exps,
    int32_t n_unique) {
    if (!handle || !sq2_path || !unique_exps || n_unique <= 0) return 0;
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    stop_sq2_prefetch_worker(rt);
    int32_t n_hits = 0;
    if (rt->prefetch_sq2_path == sq2_path && rt->prefetch_ready.size() == rt->prefetch_exps.size()) {
        std::unordered_set<int32_t> ready_set;
        ready_set.reserve(rt->prefetch_exps.size() * 2);
        for (size_t pi = 0; pi < rt->prefetch_exps.size(); ++pi) {
            if (rt->prefetch_ready[pi]) ready_set.insert(rt->prefetch_exps[pi]);
        }
        for (int32_t i = 0; i < n_unique; ++i) {
            if (ready_set.find(unique_exps[i]) != ready_set.end()) ++n_hits;
        }
    }
    rt->last_sq2_prefetch_hits = n_hits;
    rt->prefetch_sq2_path.clear();
    return n_hits;
}

// オプトイン: Attention 実行 (~53 ms) の裏で単一軽量バックグラウンドスレッドから
// `posix_fadvise(POSIX_FADV_WILLNEED)` を 2-expert チャンクで発行する。
// CPU/OpenMP 競合・追加ピン留め RAM 消費ゼロで OS/NVMe 側の先読みを走らせ、
// `forward_layer` 到達時は即座キャンセル合流する。数値は 100% ビット一致。
int32_t kimi_v7_moe_start_sq2_prefetch(
    void* handle,
    const char* sq2_path,
    const int32_t* pred_expert_ids,
    int32_t n_pred) {
    if (!handle || !sq2_path || sq2_path[0] == '\0' || !pred_expert_ids || n_pred <= 0) return 0;
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    stop_sq2_prefetch_worker(rt);
    learn_moe_dir_from_path(rt, sq2_path);
    wait_pending_evict_for_layer(rt, parse_layer_idx_from_path(sq2_path));

    std::vector<int32_t> uniq;
    uniq.reserve(static_cast<size_t>(n_pred));
    for (int32_t i = 0; i < n_pred; ++i) {
        const int32_t e = pred_expert_ids[i];
        if (e >= 0 && e < kNumExpertsTotal) uniq.push_back(e);
    }
    if (uniq.empty()) return 0;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());

    const int fd_sq2 = get_or_open_readonly_fd(rt, std::string(sq2_path));
    if (fd_sq2 < 0) return 0;

    rt->prefetch_sq2_path = sq2_path;
    rt->prefetch_exps = std::move(uniq);
    rt->prefetch_ready.assign(rt->prefetch_exps.size(), 0u);
    rt->prefetch_cancel.store(false, std::memory_order_release);
    rt->has_active_prefetch.store(true, std::memory_order_release);

    rt->prefetch_worker = std::thread([rt, fd_sq2]() {
#ifdef POSIX_FADV_WILLNEED
        const size_t n = rt->prefetch_exps.size();
        size_t i = 0;
        while (i < n) {
            if (rt->prefetch_cancel.load(std::memory_order_acquire)) break;
            size_t j = i + 1;
            while (j < n &&
                   (j - i) < kSq2FadviseMaxChunkExperts &&
                   rt->prefetch_exps[j] == rt->prefetch_exps[j - 1] + 1) {
                ++j;
            }
            const off_t off = static_cast<off_t>(
                kHeaderBytes + static_cast<size_t>(rt->prefetch_exps[i]) * kSq2ExpertStrideBytes);
            const off_t len = static_cast<off_t>((j - i) * kSq2ExpertStrideBytes);
            (void)::posix_fadvise(fd_sq2, off, len, POSIX_FADV_WILLNEED);
            for (size_t k = i; k < j; ++k) {
                rt->prefetch_ready[k] = 1u;
            }
            i = j;
        }
#else
        (void)rt;
        (void)fd_sq2;
#endif
    });
    return 0;
}

// V7 MoE Prefetch ABI 厳密互換 ABI:
// 次ステップの予測エキスパート (および任意で Top-M ニューロン) を OS ページキャッシュへ
// 完全非ブロッキング先読み通知する。範囲外 ID・NULL・未存在ファイルは無視し常に 0 を返す。
int32_t kimi_v7_moe_prefetch_hint(
    void*          moe_handle,
    int32_t        layer_idx,          // 対象 MoE 層 [1..92]
    const int32_t* expert_ids,         // [n_experts] 重複・順不同許容
    int32_t        n_experts,
    const int32_t* neuron_ids,         // NULL 許容 (非 NULL 時は [n_experts, n_neurons_per_exp] 想定)
    int32_t        n_neurons_per_exp,  // neuron_ids == NULL 時は 0
    uint32_t       flags) {
    if (!moe_handle || layer_idx < 1 || layer_idx >= kNumLayersTotal || !expert_ids || n_experts <= 0) {
        return 0;
    }
    auto* rt = static_cast<KimiV7MoeRuntime*>(moe_handle);
    std::string dir_copy;
    {
        std::lock_guard<std::mutex> lk(rt->fd_mutex);
        dir_copy = rt->moe_dir;
    }
    if (dir_copy.empty()) return 0;

    const uint32_t eff_flags = (flags == 0u) ? (kKisnPrefetchSq2Only | kKisnPrefetchFadvise) : flags;
#ifdef POSIX_FADV_WILLNEED
    if (eff_flags & (kKisnPrefetchSq2Only | kKisnPrefetchFadvise)) {
        std::vector<int32_t> uniq_exps;
        uniq_exps.reserve(static_cast<size_t>(n_experts));
        for (int32_t i = 0; i < n_experts; ++i) {
            const int32_t e = expert_ids[i];
            if (e >= 0 && e < kNumExpertsTotal) uniq_exps.push_back(e);
        }
        if (!uniq_exps.empty()) {
            std::sort(uniq_exps.begin(), uniq_exps.end());
            uniq_exps.erase(std::unique(uniq_exps.begin(), uniq_exps.end()), uniq_exps.end());
            const int fd_sq2 = get_or_open_readonly_fd(rt, format_layer_pack_path(dir_copy, layer_idx, "h64sq2.bin"));
            if (fd_sq2 >= 0) {
                // 連続するエキスパート範囲をまとめて 1 回の posix_fadvise へ結合する
                size_t i = 0;
                while (i < uniq_exps.size()) {
                    size_t j = i + 1;
                    while (j < uniq_exps.size() && uniq_exps[j] == uniq_exps[j - 1] + 1) ++j;
                    const off_t off = static_cast<off_t>(
                        kHeaderBytes + static_cast<size_t>(uniq_exps[i]) * kSq2ExpertStrideBytes);
                    const off_t len = static_cast<off_t>((j - i) * kSq2ExpertStrideBytes);
                    (void)::posix_fadvise(fd_sq2, off, len, POSIX_FADV_WILLNEED);
                    i = j;
                }
            }
        }
    }

    if ((eff_flags & kKisnPrefetchFine) && neuron_ids != nullptr && n_neurons_per_exp > 0) {
        const int fd_fine = get_or_open_readonly_fd(rt, format_layer_pack_path(dir_copy, layer_idx, "h64sq4_fine.bin"));
        if (fd_fine >= 0) {
            std::vector<uint64_t> pairs;
            pairs.reserve(static_cast<size_t>(n_experts) * static_cast<size_t>(n_neurons_per_exp));
            for (int32_t i = 0; i < n_experts; ++i) {
                const int32_t e = expert_ids[i];
                if (e < 0 || e >= kNumExpertsTotal) continue;
                const int32_t* n_row = neuron_ids + static_cast<size_t>(i) * static_cast<size_t>(n_neurons_per_exp);
                for (int32_t j = 0; j < n_neurons_per_exp; ++j) {
                    const int32_t u = n_row[j];
                    if (u >= 0 && u < kFfnNeurons) {
                        pairs.push_back((static_cast<uint64_t>(e) * static_cast<uint64_t>(kFfnNeurons)) + static_cast<uint64_t>(u));
                    }
                }
            }
            if (!pairs.empty()) {
                std::sort(pairs.begin(), pairs.end());
                pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
                size_t i = 0;
                while (i < pairs.size()) {
                    size_t j = i + 1;
                    while (j < pairs.size() && pairs[j] == pairs[j - 1] + 1) ++j;
                    const off_t off = static_cast<off_t>(kHeaderBytes + pairs[i] * kFineNeuronRecordBytes);
                    const off_t len = static_cast<off_t>((j - i) * kFineNeuronRecordBytes);
                    (void)::posix_fadvise(fd_fine, off, len, POSIX_FADV_WILLNEED);
                    i = j;
                }
            }
        }
    }
#else
    (void)eff_flags;
    (void)neuron_ids;
    (void)n_neurons_per_exp;
#endif
    return 0;
}

// オプトイン: 全 92 層 (1.36 TB) 推論時に、読込済みの MoE 層ページキャッシュを専用バックグラウンド
// スレッドへ投入して非同期解放する (<0.01 ms で即帰還し、115 ms/層 = 10.6 秒の同期ブロックを排除)。
int32_t kimi_v7_moe_evict_layer_pagecache(void* moe_handle, int32_t layer_idx) {
    if (!moe_handle || layer_idx < 1 || layer_idx >= kNumLayersTotal) return 0;
    auto* rt = static_cast<KimiV7MoeRuntime*>(moe_handle);
    {
        std::lock_guard<std::mutex> lk(rt->evict_mutex);
        if (rt->evict_pending_layers.insert(layer_idx).second) {
            rt->evict_queue.push_back(layer_idx);
            rt->has_pending_evict.store(true, std::memory_order_release);
        }
    }
    rt->evict_cv.notify_one();
    return 0;
}

// 投入済みの全バックグラウンド退去タスクが完了するまで待機する（冷 NVMe ベンチ前準備用）。
int32_t kimi_v7_moe_flush_evict_queue(void* moe_handle) {
    if (!moe_handle) return 0;
    auto* rt = static_cast<KimiV7MoeRuntime*>(moe_handle);
    std::unique_lock<std::mutex> lk(rt->evict_mutex);
    rt->evict_done_cv.wait(lk, [rt]() {
        return rt->evict_pending_layers.empty();
    });
    return 0;
}

// 1 MoE 層をディスク上の SQ2 + Fine パックからアクティブ Top-K のみ Batch-Union ストリーミング実行する。
// 最適化の妥当性:
//   - SQ2 のユニークエキスパート昇順ソートは slot_ids 写像を同時更新するため数値は完全ビット一致。
//   - Fine `(e, u)` の重複排除 + 昇順ソートは全スロットが fine_slot_idx 経由で同一 2,688 B を参照するため
//     計算結果は完全ビット一致のまま NVMe ランダム read 回数と PCIe H2D 転送量を削減する。
// out_stats_ms[3] (任意): [0]=sq2_pread_ms, [1]=fine_pread_ms, [2]=gpu_total_ms
// 島内 GPU P2P 決定的 `double` リダクションカーネル (`KIMI_V7_MOE_P2P_REDUCE=1` オプトイン):
//   - 同一 P2P 島 (例: Orchestra の V100x5 島、RTX 3090x2 NV4 NVLink 島) のメンバ GPU の `d_y` を
//     ホスト DRAM を一切経由せず GPU P2P / NVLink 経由で直接読み込み、固定昇順で `double` 累算する。
//   - 同期不変条件: 呼出前に島リーダの `stream` が全メンバの `ev_y_ready` を `cudaStreamWaitEvent` 済みであり、
//     本カーネル＋リーダ D2H 完了後の `cudaStreamSynchronize(leader->stream)` 完了まで次層へ進まないため、
//     メンバ GPU の `d_y` 上書き競合は発生しない。
constexpr int32_t kMoeP2pReduceBlockThreads = 256;
constexpr const char* kMoeP2pReduceEnvName  = "KIMI_V7_MOE_P2P_REDUCE";

struct P2pPeerPtrPack {
    const float* ptrs[kMaxMultiGpuFanoutDevices];
    int32_t      count;
};

__global__ void rt_p2p_island_reduce_y_kernel(
    float* __restrict__ leader_y,
    P2pPeerPtrPack peers,
    int32_t n_elems) {
    const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n_elems) return;
    double acc = static_cast<double>(leader_y[i]);
    for (int32_t m = 0; m < peers.count; ++m) {
        acc += static_cast<double>(peers.ptrs[m][i]);
    }
    leader_y[i] = static_cast<float>(acc);
}

static bool is_moe_p2p_reduce_enabled() {
    static const bool kEnabled = []() -> bool {
        const char* env = std::getenv(kMoeP2pReduceEnvName);
        if (!env || env[0] == '\0') return false;
        return std::atoi(env) != 0;
    }();
    return kEnabled;
}

struct P2pIslandTopology {
    int32_t n_gpus = 0;
    int32_t dev_ids[kMaxMultiGpuFanoutDevices] = {};
    int32_t island_of_slot[kMaxMultiGpuFanoutDevices] = {};
    int32_t n_islands = 0;
    bool    has_multi_member_island = false;
};

// GPU 集合ごとの P2P 島トポロジを初回のみ検出・有効化しキャッシュする (92 層ホットループ内での syscall ゼロ)
static P2pIslandTopology resolve_p2p_island_topology(void* const* handles, int32_t n_gpus) {
    static std::mutex s_topo_mu;
    static std::vector<P2pIslandTopology> s_topo_cache;

    int32_t devs[kMaxMultiGpuFanoutDevices] = {};
    for (int32_t g = 0; g < n_gpus; ++g) {
        devs[g] = static_cast<const KimiV7MoeRuntime*>(handles[g])->gpu_idx;
    }

    std::lock_guard<std::mutex> lk(s_topo_mu);
    for (const auto& entry : s_topo_cache) {
        if (entry.n_gpus == n_gpus && std::memcmp(entry.dev_ids, devs, static_cast<size_t>(n_gpus) * sizeof(int32_t)) == 0) {
            return entry;
        }
    }

    P2pIslandTopology topo{};
    topo.n_gpus = n_gpus;
    std::memcpy(topo.dev_ids, devs, static_cast<size_t>(n_gpus) * sizeof(int32_t));
    for (int32_t g = 0; g < n_gpus; ++g) {
        topo.island_of_slot[g] = -1;
    }

    int32_t island_leader_dev[kMaxMultiGpuFanoutDevices] = {};
    int32_t island_member_cnt[kMaxMultiGpuFanoutDevices] = {};

    for (int32_t g = 0; g < n_gpus; ++g) {
        const int32_t d_cur = devs[g];
        int32_t joined = -1;
        for (int32_t isl = 0; isl < topo.n_islands; ++isl) {
            const int32_t d_lead = island_leader_dev[isl];
            if (d_lead == d_cur) {
                joined = isl;
                break;
            }
            int can_access = 0;
            if (cudaDeviceCanAccessPeer(&can_access, d_lead, d_cur) == cudaSuccess && can_access != 0) {
                if (cudaSetDevice(d_lead) == cudaSuccess) {
                    cudaError_t perr = cudaDeviceEnablePeerAccess(d_cur, 0);
                    if (perr == cudaErrorPeerAccessAlreadyEnabled) {
                        (void)cudaGetLastError();
                        perr = cudaSuccess;
                    }
                    if (perr == cudaSuccess) {
                        joined = isl;
                        break;
                    }
                    (void)cudaGetLastError();
                }
            }
        }
        if (joined < 0) {
            joined = topo.n_islands++;
            island_leader_dev[joined] = d_cur;
            island_member_cnt[joined] = 1;
        } else {
            island_member_cnt[joined] += 1;
            topo.has_multi_member_island = true;
        }
        topo.island_of_slot[g] = joined;
    }

    std::fprintf(stderr, "[V7-MOE-P2P] Resolved %d P2P island(s) across %d MoE GPUs (multi_member=%d):",
                 topo.n_islands, n_gpus, topo.has_multi_member_island ? 1 : 0);
    for (int32_t isl = 0; isl < topo.n_islands; ++isl) {
        std::fprintf(stderr, " [island%d:", isl);
        for (int32_t g = 0; g < n_gpus; ++g) {
            if (topo.island_of_slot[g] == isl) {
                std::fprintf(stderr, " gpu%d", devs[g]);
            }
        }
        std::fprintf(stderr, "]");
    }
    std::fprintf(stderr, "\n");

    s_topo_cache.push_back(topo);
    return topo;
}

static int32_t kimi_v7_moe_forward_layer_impl(
    void* handle,
    const char* sq2_path,
    const char* fine_path,
    const float* x_lat,        // [n_tokens, 3584]
    const int32_t* exp_ids,    // [n_tokens, k_active]
    const float* route_w,      // [n_tokens, k_active]
    float* y_lat_out,          // [n_tokens, 3584] (copy_y_to_host_and_sync=false 時は nullptr 可)
    int32_t n_tokens,
    int32_t k_active,
    int32_t m_active,
    bool copy_y_to_host_and_sync,
    double* out_stats_ms) {
    if (!handle || !sq2_path || n_tokens <= 0 || n_tokens > kMaxRuntimeTokens ||
        k_active <= 0 || k_active > kMaxRuntimeK || m_active < 0 || m_active > kMaxRuntimeTopM) {
        return -1;
    }
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    const int32_t layer_idx = parse_layer_idx_from_path(sq2_path);
    // 100%-hit 定常パスではロック・スレッド合流を原子的フラグ 1 読込で完全スキップ
    if (rt->has_active_prefetch.load(std::memory_order_acquire)) {
        stop_sq2_prefetch_worker(rt);
    }
    cudaSetDevice(rt->gpu_idx);
    if (!rt->moe_dir_learned.load(std::memory_order_acquire)) {
        learn_moe_dir_from_path(rt, sq2_path);
    }
    if (rt->has_pending_evict.load(std::memory_order_acquire)) {
        wait_pending_evict_for_layer(rt, layer_idx);
    }

    // 1) スタック配列のみでユニークなアクティブエキスパート集合を構築・昇順ソート (ヒープ確保 0 回)
    //    `exp_ids[i] < 0` はマルチ GPU シャーディング時の非担当スロットとして安全スキップする。
    const int32_t total_pairs = n_tokens * k_active;
    int32_t unique_exps[kMaxGroupedActivePairs];
    uint8_t exp_seen[kNumExpertsTotal] = {};
    int32_t n_uexp_i32 = 0;
    int32_t n_active_pairs = 0;
    for (int32_t i = 0; i < total_pairs; ++i) {
        const int32_t e = exp_ids[i];
        if (e < 0) continue;
        if (e >= kNumExpertsTotal) return -1;
        ++n_active_pairs;
        if (!exp_seen[e]) {
            exp_seen[e] = 1u;
            unique_exps[n_uexp_i32++] = e;
        }
    }
    if (n_uexp_i32 == 0) {
        const size_t zero_bytes = static_cast<size_t>(n_tokens) * kLatentDim * sizeof(float);
        if (copy_y_to_host_and_sync) {
            if (y_lat_out) std::memset(y_lat_out, 0, zero_bytes);
        } else {
            cudaMemsetAsync(rt->d_y, 0, zero_bytes, rt->stream);
            if (rt->ev_y_ready) cudaEventRecord(rt->ev_y_ready, rt->stream);
        }
        rt->last_unique_experts = 0;
        rt->last_total_fine_slots = 0;
        rt->last_unique_fine_records = 0;
        rt->last_sq2_prefetch_hits = 0;
        if (!rt->prefetch_sq2_path.empty()) rt->prefetch_sq2_path.clear();
        if (out_stats_ms) {
            out_stats_ms[0] = 0.0;
            out_stats_ms[1] = 0.0;
            out_stats_ms[2] = 0.0;
        }
        return 0;
    }
    std::sort(unique_exps, unique_exps + n_uexp_i32);

    const bool can_use_sq2_lru =
        (rt->sq2_cache_cap > 0 && rt->d_sq2_cache != nullptr &&
         layer_idx >= 0 &&
         n_uexp_i32 <= rt->sq2_cache_cap);
    if (!can_use_sq2_lru && n_uexp_i32 > rt->max_slots) {
        std::fprintf(stderr, "[V7-RT] unique experts %d exceeds max_slots %d\n", n_uexp_i32, rt->max_slots);
        return -2;
    }

    // `m_active > 0` のみ Fine FD を事前確保 (100%-hit `m_active == 0` ではグローバル FD キャッシュの
    // ミューテックスを一切取得しないため 10 GPU 並列実行時のロック競合が完全ゼロとなる)。
    // RDMA 接続時はローカル POSIX FD を一切開かず Remote RDMA サーバへ委譲する。
    const bool use_rdma = (rt->rdma_client != nullptr && rt->rdma_client->is_connected());
    if (use_rdma && layer_idx < 1) return -3;
    const int fd_fine = (!use_rdma && m_active > 0 && fine_path && fine_path[0] != '\0')
                            ? get_or_open_readonly_fd(rt, std::string(fine_path))
                            : -1;
    if (!use_rdma && m_active > 0 && fd_fine < 0) return -4;

    // 1B) SQ2 VRAM Hot-Expert LRU 照合 (完全スタック動作・ヒープ確保 0 回・ヒットは pread 0 / H2D 0 B)
    Sq2TransferItem sq2_misses[kMaxGroupedActivePairs];
    int32_t n_sq2_misses = 0;
    int32_t exp_to_slot[kNumExpertsTotal];
    const uint8_t* sq2_dev_ptr = rt->d_sq2;
    bool use_sq2_lru = false;
    bool insert_into_dram_on_miss = true;

    if (can_use_sq2_lru) {
        // 起動プレウォーム等まだ VRAM Hot Zone に空きがある段階 (`hot_used < hot_zone_slots`) では
        // VRAM 常駐分を Host DRAM へ重複コピーしない (満杯後の追い出し／話題切替分のみ排他格納)。
        const bool vram_hot_was_full =
            (rt->sq2_cache.hot_used() >= rt->sq2_cache.hot_zone_slots());
        rt->sq2_cache.begin_batch();
        uint16_t batch_freqs[kMaxGroupedActivePairs];
        uint8_t hit_flags[kMaxGroupedActivePairs] = {};
        for (int32_t s = 0; s < n_uexp_i32; ++s) {
            batch_freqs[s] = rt->sq2_cache.record_access_freq(layer_idx, unique_exps[s]);
        }

        int64_t batch_sq2_hits = 0;
        int64_t batch_sq2_misses = 0;
        bool sq2_alloc_ok = true;

        // Pass 1 (Hit-First Pinning): Hot Zone 内の既存ヒットを全ピン留めし頻度・時刻を更新
        for (int32_t s = 0; s < n_uexp_i32; ++s) {
            const int32_t e = unique_exps[s];
            const uint64_t cache_key =
                (static_cast<uint64_t>(static_cast<uint32_t>(layer_idx)) << 16) |
                static_cast<uint64_t>(static_cast<uint32_t>(e) & 0xFFFFu);
            const int32_t vram_slot = rt->sq2_cache.lookup_hit_pinned(cache_key, batch_freqs[s]);
            if (vram_slot >= 0) {
                exp_to_slot[e] = vram_slot;
                hit_flags[s] = 1u;
                ++batch_sq2_hits;
            }
        }

        // Pass 2 (Scan-Resistant Miss Allocation): 厳密頻度昇格 (`freq > victim.freq`) または Scratch Tail へ割当
        // `unique_exps` 昇順で走査するため `sq2_misses` も自動的にファイルオフセット昇順となる。
        for (int32_t s = 0; s < n_uexp_i32; ++s) {
            if (hit_flags[s]) continue;
            const int32_t e = unique_exps[s];
            const uint64_t cache_key =
                (static_cast<uint64_t>(static_cast<uint32_t>(layer_idx)) << 16) |
                static_cast<uint64_t>(static_cast<uint32_t>(e) & 0xFFFFu);
            const int32_t vram_slot = rt->sq2_cache.allocate_miss_pinned(cache_key, batch_freqs[s]);
            if (vram_slot < 0) {
                sq2_alloc_ok = false;
                break;
            }
            exp_to_slot[e] = vram_slot;
            ++batch_sq2_misses;
            sq2_misses[n_sq2_misses++] = {e, vram_slot};
        }

        if (sq2_alloc_ok) {
            use_sq2_lru = true;
            insert_into_dram_on_miss = vram_hot_was_full;
            sq2_dev_ptr = rt->d_sq2_cache;
            rt->sq2_lru_hits += batch_sq2_hits;
            rt->sq2_lru_misses += batch_sq2_misses;
        } else {
            // 防御的フォールバック: 未充填スロットが次バッチで誤ヒットするのを防ぐためスロット索引のみ消去
            rt->sq2_cache.clear_slots();
            n_sq2_misses = 0;
            if (n_uexp_i32 > rt->max_slots) {
                std::fprintf(stderr, "[V7-RT] SQ2 LRU fallback: unique experts %d exceeds max_slots %d\n",
                             n_uexp_i32, rt->max_slots);
                return -2;
            }
        }
    }
    if (!use_sq2_lru) {
        for (int32_t s = 0; s < n_uexp_i32; ++s) {
            exp_to_slot[unique_exps[s]] = s;
        }
    }

    // 2) チャンク並列 SQ2 pread || 非同期 H2D DMA (100% ヒット時は FD 参照・ミューテックス・pread 全ゼロ!)
    int32_t n_hits = 0;
    if (!rt->prefetch_sq2_path.empty()) {
        if (rt->prefetch_sq2_path == sq2_path && rt->prefetch_ready.size() == rt->prefetch_exps.size()) {
            std::unordered_set<int32_t> ready_set;
            ready_set.reserve(rt->prefetch_exps.size() * 2);
            for (size_t pi = 0; pi < rt->prefetch_exps.size(); ++pi) {
                if (rt->prefetch_ready[pi]) ready_set.insert(rt->prefetch_exps[pi]);
            }
            for (int32_t s = 0; s < n_uexp_i32; ++s) {
                if (ready_set.find(unique_exps[s]) != ready_set.end()) ++n_hits;
            }
        }
        rt->prefetch_sq2_path.clear();
    }
    rt->last_sq2_prefetch_hits = n_hits;

    double sq2_io_ms = 0.0;
    if (!use_sq2_lru || n_sq2_misses > 0) {
        double sq2_io_only_ms = 0.0;
        double sq2_h2d_submit_ms = 0.0;
        int32_t fetch_rc = 0;
        if (use_sq2_lru) {
            fetch_rc = fetch_sq2_entries_to_vram(
                rt,
                sq2_path,
                layer_idx,
                sq2_misses,
                n_sq2_misses,
                rt->d_sq2_cache,
                false,
                insert_into_dram_on_miss,
                &sq2_io_only_ms,
                &sq2_h2d_submit_ms);
        } else {
            Sq2TransferItem direct_items[kMaxGroupedActivePairs];
            for (int32_t i = 0; i < n_uexp_i32; ++i) {
                direct_items[i] = {unique_exps[i], i};
            }
            fetch_rc = fetch_sq2_entries_to_vram(
                rt,
                sq2_path,
                layer_idx,
                direct_items,
                n_uexp_i32,
                rt->d_sq2,
                false,
                true,
                &sq2_io_only_ms,
                &sq2_h2d_submit_ms);
        }
        sq2_io_ms = sq2_io_only_ms + sq2_h2d_submit_ms;
        if (fetch_rc != 0) {
            if (use_sq2_lru) {
                // I/O 途中失敗による未充填スロット残留を防止するためキャッシュスロット索引を全消去
                rt->sq2_cache.clear_slots();
            }
            return fetch_rc;
        }
    }

    // 3) GPU 実行:
    //    - `m_active == 0` かつ `n_active_pairs <= 128`: Wave V4 高帯域ユニークエキスパート集約経路
    //      (1-DMA ピン留め H2D + 転置コアレス FWHT64 + SMEM 0 B レジスタ復号 Gate+Up +
    //       uint4 128-ニューロンタイル W2 [4/2/1 適応分割] + 1-DMA ピン留め D2H)
    //    - それ以外 (`m_active > 0` または 1-GPU 巨大バッチ): 既存 4 カーネル経路を完全無改変維持
    const double t_g0 = now_ms();
    const int32_t max_grouped_y_rows = kMaxRuntimeTokens * kWdownExpertSplits;  // 128 rows in existing d_y_splits
    const bool use_grouped_sq2_only =
        (m_active == 0 &&
         rt->h_fast_h2d != nullptr &&
         rt->d_fast_h2d != nullptr &&
         n_active_pairs > 0 &&
         n_active_pairs <= max_grouped_y_rows &&
         n_uexp_i32 > 0 &&
         n_uexp_i32 <= kMaxGroupedUniqueExps);

    double fine_io_ms = 0.0;
    int32_t n_total_fine_slots = 0;
    int32_t n_unique_fine_records = 0;
    const size_t x_bytes = static_cast<size_t>(n_tokens) * kLatentDim * sizeof(float);

    if (use_grouped_sq2_only) {
        // O(T*K + U) でスタック配列のみから CSR グルーピングを構築 (ヒープ確保・ハッシュ表 0 回)
        Sq2GroupedDispatchMeta* gm = &rt->h_fast_h2d->meta;
        int32_t exp_counts[kMaxGroupedUniqueExps] = {};
        int32_t exp_write_pos[kMaxGroupedUniqueExps] = {};
        int32_t exp_to_uid[kNumExpertsTotal];
        int32_t pair_to_uid[kMaxGroupedActivePairs];

        for (int32_t uid = 0; uid < n_uexp_i32; ++uid) {
            const int32_t e = unique_exps[uid];
            exp_to_uid[e] = uid;
            gm->exp_vram_slot[uid] = exp_to_slot[e];
        }
        for (int32_t i = 0; i < total_pairs; ++i) {
            const int32_t e = exp_ids[i];
            if (e < 0) {
                pair_to_uid[i] = -1;
                gm->pair_to_grouped_rank[i] = -1;
            } else {
                const int32_t uid = exp_to_uid[e];
                pair_to_uid[i] = uid;
                ++exp_counts[uid];
            }
        }
        int32_t acc_off = 0;
        int32_t max_group_size = 0;
        for (int32_t uid = 0; uid < n_uexp_i32; ++uid) {
            gm->exp_pair_off[uid] = acc_off;
            exp_write_pos[uid] = acc_off;
            if (exp_counts[uid] > max_group_size) max_group_size = exp_counts[uid];
            acc_off += exp_counts[uid];
        }
        gm->exp_pair_off[n_uexp_i32] = acc_off;

        for (int32_t i = 0; i < total_pairs; ++i) {
            const int32_t uid = pair_to_uid[i];
            if (uid < 0) continue;
            const int32_t rank = exp_write_pos[uid]++;
            gm->grouped_tok[rank] = i / k_active;
            gm->grouped_rw[rank] = route_w[i];
            gm->pair_to_grouped_rank[i] = rank;
        }

        // sm_70 (80 SM) を少数ユニーク時 (1〜4 個/GPU) でも完全飽和させる適応 4 / 2 / 1 ニューロン分割
        int32_t w2_nsplits = 1;
        if (n_uexp_i32 <= kSq2W2Split4UniqueThreshold &&
            n_active_pairs * kSq2W2QuadNeuronSplits <= max_grouped_y_rows) {
            w2_nsplits = kSq2W2QuadNeuronSplits;
        } else if (n_uexp_i32 < kSq2W2Split2UniqueThreshold &&
                   n_active_pairs * kSq2W2DualNeuronSplits <= max_grouped_y_rows) {
            w2_nsplits = kSq2W2DualNeuronSplits;
        }

        // 1 回のピン留め非同期 H2D DMA で `meta` + `x_lat` を一括転送 (ページドバウンス同期ゼロ!)
        std::memcpy(rt->h_fast_h2d->x_lat, x_lat, x_bytes);
        const size_t h2d_bytes = offsetof(Sq2FastH2DPack, x_lat) + x_bytes;
        cudaMemcpyAsync(rt->d_fast_h2d, rt->h_fast_h2d, h2d_bytes, cudaMemcpyHostToDevice, rt->stream);

        // Wave V7.3 アーキテクチャ適応 4 経路ディスパッチ:
        //   - `kT1SmemSm70` (`max_group_size <= 1 && sm_major == 7`): sm_70 最速 `t1` (0.285 ms / 260.8 GB/s 保持)
        //   - `kT1NoSmemSimt` (`max_group_size <= 1 && sm_major != 7`): GB10 `sm_121a` / 3090 `sm_86` 向け
        //     0-SMEM・0-バリア・スピルゼロ `t1_nosmem` (GB10 `4.364 ms -> <= 0.43 ms` 解消!)
        //   - `kWmmaFp16` (`max_group_size >= 2 && sm_major >= 7`): FP16 WMMA 16x16x16 Tensor Core (1 パス重み読込)
        //   - `kSimtMultiFallback`: Wave V4 高速 SIMT フォールバック
        const dim3 w2_grid(kHadamardBlocksPerVec, n_uexp_i32, w2_nsplits);
        const Sq2GroupedDispatchPath dispatch_path =
            select_sq2_grouped_dispatch_path(max_group_size, rt->sm_major, KIMI_HAS_WMMA != 0);
        if (dispatch_path == Sq2GroupedDispatchPath::kT1SmemSm70) {
            rt_fwht64_input_grouped_kernel<<<dim3(kHadamardBlocksPerVec, n_tokens), 32, 0, rt->stream>>>(
                rt->d_fast_h2d->x_lat, reinterpret_cast<float4*>(rt->d_x_rot), n_tokens);
            const dim3 t1_gate_up_grid(kFfnNeurons / kSq2T1GateUpNeuronsPerCta, n_uexp_i32);
            rt_sq2_grouped_gate_up_only_t1_kernel<<<t1_gate_up_grid, 256, 0, rt->stream>>>(
                sq2_dev_ptr, reinterpret_cast<const float4*>(rt->d_x_rot), &rt->d_fast_h2d->meta, rt->d_act_sq2, n_tokens);
            rt_sq2_grouped_w2_fused_fwht_t1_kernel<<<w2_grid, 256, 0, rt->stream>>>(
                sq2_dev_ptr, rt->d_act_sq2, &rt->d_fast_h2d->meta, rt->d_y_splits, w2_nsplits);
        } else if (dispatch_path == Sq2GroupedDispatchPath::kT1NoSmemSimt) {
            rt_fwht64_input_grouped_kernel<<<dim3(kHadamardBlocksPerVec, n_tokens), 32, 0, rt->stream>>>(
                rt->d_fast_h2d->x_lat, reinterpret_cast<float4*>(rt->d_x_rot), n_tokens);
            const dim3 t1_nosmem_grid(kFfnNeurons / kSq2SimtGateUpNeuronsPerCta, n_uexp_i32);
            rt_sq2_grouped_gate_up_simt_t1_nosmem_kernel<<<t1_nosmem_grid, 256, 0, rt->stream>>>(
                sq2_dev_ptr, reinterpret_cast<const float4*>(rt->d_x_rot), &rt->d_fast_h2d->meta, rt->d_act_sq2, n_tokens);
            rt_sq2_grouped_w2_fused_fwht_t1_kernel<<<w2_grid, 256, 0, rt->stream>>>(
                sq2_dev_ptr, rt->d_act_sq2, &rt->d_fast_h2d->meta, rt->d_y_splits, w2_nsplits);
        } else if (dispatch_path == Sq2GroupedDispatchPath::kWmmaFp16) {
#if KIMI_HAS_WMMA
            rt_fwht64_input_kernel<<<dim3(kHadamardBlocksPerVec, n_tokens), 32, 0, rt->stream>>>(
                rt->d_fast_h2d->x_lat, rt->d_x_rot);
            const dim3 wmma_gate_up_grid(kFfnNeurons / kSq2GateUpWmmaNeuronsPerCta, n_uexp_i32);
            rt_sq2_grouped_gate_up_wmma_kernel<<<wmma_gate_up_grid, 128, 0, rt->stream>>>(
                sq2_dev_ptr, rt->d_x_rot, &rt->d_fast_h2d->meta, rt->d_act_sq2);
            rt_sq2_grouped_w2_wmma_fused_fwht_kernel<<<w2_grid, 128, 0, rt->stream>>>(
                sq2_dev_ptr, rt->d_act_sq2, &rt->d_fast_h2d->meta, rt->d_y_splits, w2_nsplits);
#endif
        } else {
            rt_fwht64_input_grouped_kernel<<<dim3(kHadamardBlocksPerVec, n_tokens), 32, 0, rt->stream>>>(
                rt->d_fast_h2d->x_lat, reinterpret_cast<float4*>(rt->d_x_rot), n_tokens);
            const dim3 simt_gate_up_grid(kFfnNeurons / kSq2SimtGateUpNeuronsPerCta, n_uexp_i32);
            rt_sq2_grouped_gate_up_only_kernel<<<simt_gate_up_grid, 256, 0, rt->stream>>>(
                sq2_dev_ptr, reinterpret_cast<const float4*>(rt->d_x_rot), &rt->d_fast_h2d->meta, rt->d_act_sq2, n_tokens);
            rt_sq2_grouped_w2_fused_fwht_kernel<<<w2_grid, 256, 0, rt->stream>>>(
                sq2_dev_ptr, rt->d_act_sq2, &rt->d_fast_h2d->meta, rt->d_y_splits, w2_nsplits);
        }
        rt_reduce_grouped_y_kernel<<<dim3((kLatentDim + 255) / 256, n_tokens), 256, 0, rt->stream>>>(
            rt->d_y_splits, &rt->d_fast_h2d->meta, rt->d_y, k_active, w2_nsplits);
    } else {
        int32_t local_slot_ids[kMaxGroupedActivePairs];
        for (int32_t i = 0; i < total_pairs; ++i) {
            local_slot_ids[i] = (exp_ids[i] < 0) ? -1 : exp_to_slot[exp_ids[i]];
        }
        std::memcpy(rt->h_fast_h2d->x_lat, x_lat, x_bytes);
        cudaMemcpyAsync(rt->d_x, rt->h_fast_h2d->x_lat, x_bytes, cudaMemcpyHostToDevice, rt->stream);
        cudaMemcpyAsync(rt->d_slot_ids, local_slot_ids, static_cast<size_t>(total_pairs) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, rt->stream);
        cudaMemcpyAsync(rt->d_route_w, route_w, static_cast<size_t>(total_pairs) * sizeof(float),
                        cudaMemcpyHostToDevice, rt->stream);

        rt_fwht64_input_kernel<<<dim3(kHadamardBlocksPerVec, n_tokens), 32, 0, rt->stream>>>(rt->d_x, rt->d_x_rot);
        rt_sq2_gate_up_score_kernel<<<dim3(kFfnNeurons / 8, k_active, n_tokens), 256, 0, rt->stream>>>(
            sq2_dev_ptr, rt->d_x_rot, rt->d_slot_ids, rt->d_act_sq2, rt->d_score, k_active);
        if (m_active > 0) {
            rt_radix_topm_mask_kernel<<<dim3(k_active, n_tokens), 256, 0, rt->stream>>>(
                rt->d_score, rt->d_slot_ids, rt->d_act_sq2, rt->d_top_ids, m_active, k_active);
        }
        rt_sq2_w2_tail_fused_fwht_kernel<<<dim3(kHadamardBlocksPerVec, kWdownExpertSplits, n_tokens), 256, 0, rt->stream>>>(
            sq2_dev_ptr, rt->d_act_sq2, rt->d_slot_ids, rt->d_route_w, rt->d_y_splits, k_active);

        if (m_active > 0) {
        const size_t n_top_total = static_cast<size_t>(total_pairs) * static_cast<size_t>(m_active);
        cudaMemcpyAsync(rt->h_top_ids, rt->d_top_ids, n_top_total * sizeof(uint16_t),
                        cudaMemcpyDeviceToHost, rt->stream);
        cudaStreamSynchronize(rt->stream);

        // 4) 担当スロットの (expert, neuron) のみ重複排除 + ファイルオフセット昇順ソート
        const double t_f0 = now_ms();
        std::vector<std::pair<uint64_t, int32_t>> fine_items;
        fine_items.reserve(n_top_total);
        for (size_t flat = 0; flat < n_top_total; ++flat) {
            const int32_t pair_idx = static_cast<int32_t>(flat / static_cast<size_t>(m_active));
            const int32_t e_signed = exp_ids[pair_idx];
            if (e_signed < 0) {
                rt->h_fine_slot_idx[flat] = -1;
                continue;
            }
            const uint64_t e = static_cast<uint64_t>(e_signed);
            const uint64_t u = static_cast<uint64_t>(rt->h_top_ids[flat]);
            fine_items.push_back({(e << 16) | u, static_cast<int32_t>(flat)});
        }
        n_total_fine_slots = static_cast<int32_t>(fine_items.size());
        std::sort(fine_items.begin(), fine_items.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        std::vector<uint64_t> uniq_fine_keys;
        uniq_fine_keys.reserve(fine_items.size());
        uint64_t prev_key = UINT64_MAX;
        int32_t cur_uid = -1;
        for (size_t i = 0; i < fine_items.size(); ++i) {
            const uint64_t key = fine_items[i].first;
            if (key != prev_key) {
                prev_key = key;
                cur_uid = static_cast<int32_t>(uniq_fine_keys.size());
                uniq_fine_keys.push_back(key);
            }
            rt->h_fine_slot_idx[fine_items[i].second] = cur_uid;
        }
        n_unique_fine_records = static_cast<int32_t>(uniq_fine_keys.size());

        // 4A) Fine VRAM LRU 照合 (オプトイン: ヒット分は NVMe pread 0 回・PCIe H2D 0 B)
        struct FineMissEntry {
            uint64_t eu_key;     // (e << 16) | u (昇順 == ファイルオフセット昇順)
            int32_t  vram_slot;  // [0, fine_cache_cap)
        };
        std::vector<FineMissEntry> fine_misses;
        const uint8_t* fine_dev_ptr = rt->d_fine_gathered;
        bool use_fine_lru = false;

        const bool can_use_fine_lru =
            (rt->fine_cache_cap > 0 && rt->d_fine_cache != nullptr &&
             rt->h_fine_scatter_dst != nullptr && rt->d_fine_scatter_dst != nullptr &&
             layer_idx >= 0 &&
             n_unique_fine_records <= rt->fine_cache_cap);

        if (can_use_fine_lru && n_unique_fine_records > 0) {
            rt->fine_cache.begin_batch();
            std::vector<int32_t> uid_to_vram_slot(uniq_fine_keys.size(), -1);
            std::vector<uint8_t> fine_freqs(uniq_fine_keys.size(), 1u);
            fine_misses.reserve(uniq_fine_keys.size());
            int64_t batch_fine_hits = 0;
            int64_t batch_fine_misses = 0;
            bool fine_alloc_ok = true;

            // Pass 1 (Hit-First Pinning): 1 MiB 頻度スケッチ更新 + Hot Zone 既存ヒット全ピン留め
            for (size_t uid = 0; uid < uniq_fine_keys.size(); ++uid) {
                const uint64_t cache_key =
                    (static_cast<uint64_t>(static_cast<uint32_t>(layer_idx)) << 32) | uniq_fine_keys[uid];
                fine_freqs[uid] = rt->fine_cache.record_access_freq(cache_key);
                const int32_t vram_slot = rt->fine_cache.lookup_hit_pinned(cache_key, fine_freqs[uid]);
                if (vram_slot >= 0) {
                    uid_to_vram_slot[uid] = vram_slot;
                    ++batch_fine_hits;
                }
            }

            // Pass 2 (Scan-Resistant CLOCK Miss Allocation): 頻度保護 Hot Zone 昇格または Scratch Tail へ割当
            for (size_t uid = 0; uid < uniq_fine_keys.size(); ++uid) {
                if (uid_to_vram_slot[uid] >= 0) continue;
                const uint64_t eu_key = uniq_fine_keys[uid];
                const uint64_t cache_key =
                    (static_cast<uint64_t>(static_cast<uint32_t>(layer_idx)) << 32) | eu_key;
                const int32_t vram_slot = rt->fine_cache.allocate_miss_pinned(cache_key, fine_freqs[uid]);
                if (vram_slot < 0) {
                    fine_alloc_ok = false;
                    break;
                }
                uid_to_vram_slot[uid] = vram_slot;
                ++batch_fine_misses;
                fine_misses.push_back({eu_key, vram_slot});
            }

            if (fine_alloc_ok) {
                use_fine_lru = true;
                fine_dev_ptr = rt->d_fine_cache;
                rt->fine_lru_hits += batch_fine_hits;
                rt->fine_lru_misses += batch_fine_misses;
                for (size_t i = 0; i < fine_items.size(); ++i) {
                    const int32_t flat_idx = fine_items[i].second;
                    const int32_t uid = rt->h_fine_slot_idx[flat_idx];
                    rt->h_fine_slot_idx[flat_idx] = uid_to_vram_slot[static_cast<size_t>(uid)];
                }
            } else {
                // 防御的フォールバック: 未充填スロットが次バッチで誤ヒットするのを防ぐためスロット索引のみ消去
                rt->fine_cache.clear_slots();
                fine_misses.clear();
            }
        }

        // 4B) ギャップ結合スパン pread (LRU 時はミス分のみを `max_fine_records` 幅チャンクで読込 ->
        //     1 回の連続 H2D DMA + 1 回の GPU Scatter カーネルで `d_fine_cache` へ格納)
        struct FineReadSpan {
            size_t exp_id;
            size_t u_beg;
            size_t u_end;       // inclusive
            size_t key_idx_beg; // [beg, end) in staging chunk
            size_t key_idx_end;
        };
        const int32_t fine_threads = std::max(rt->io_threads, kFineIoMinThreadsPerBridge);
        int io_err = 0;

        if (use_rdma) {
            const uint32_t fine_fid = kimi_v7::rdma::make_rdma_file_id(
                static_cast<uint32_t>(layer_idx), kimi_v7::rdma::kRdmaFileKindFine);
            const int32_t max_rdma_fine = std::min<int32_t>(
                rt->max_fine_records,
                std::min<int32_t>(
                    static_cast<int32_t>(rt->rdma_client->staging_bytes() / kFineNeuronRecordBytes),
                    static_cast<int32_t>(kimi_v7::rdma::kMaxBatchItemsPerRequest)));
            if (use_fine_lru) {
                fine_io_ms = now_ms() - t_f0;
                const int32_t n_fine_misses = static_cast<int32_t>(fine_misses.size());
                if (n_fine_misses > 0 && max_rdma_fine <= 0) {
                    io_err = 1;
                } else {
                    std::vector<kimi_v7::rdma::BatchItem> batch;
                    for (int32_t w_beg = 0; w_beg < n_fine_misses; w_beg += max_rdma_fine) {
                        if (w_beg > 0) {
                            cudaStreamSynchronize(rt->stream);
                        }
                        const double t_chunk_io0 = now_ms();
                        const int32_t w_end = std::min(n_fine_misses, w_beg + max_rdma_fine);
                        const int32_t chunk_n = w_end - w_beg;
                        batch.clear();
                        batch.reserve(static_cast<size_t>(chunk_n));
                        for (int32_t idx = w_beg; idx < w_end; ++idx) {
                            const size_t local_idx = static_cast<size_t>(idx - w_beg);
                            const FineMissEntry& me = fine_misses[static_cast<size_t>(idx)];
                            rt->h_fine_scatter_dst[local_idx] = me.vram_slot;
                            const uint64_t e = static_cast<uint64_t>(me.eu_key >> 16);
                            const uint64_t u = static_cast<uint64_t>(me.eu_key & 0xFFFFu);
                            const uint64_t f_off = static_cast<uint64_t>(kHeaderBytes) +
                                                   e * static_cast<uint64_t>(kFineExpertStrideBytes) +
                                                   u * static_cast<uint64_t>(kFineNeuronRecordBytes);
                            const uint64_t d_off = static_cast<uint64_t>(local_idx) *
                                                   static_cast<uint64_t>(kFineNeuronRecordBytes);
                            batch.push_back(kimi_v7::rdma::BatchItem{
                                fine_fid, 0u, f_off, static_cast<uint64_t>(kFineNeuronRecordBytes), d_off});
                        }
                        kimi_v7::rdma::BatchDone done{};
                        const int32_t r_rc = rt->rdma_client->fetch_batch(
                            batch.data(), static_cast<uint32_t>(batch.size()), &done);
                        fine_io_ms += (now_ms() - t_chunk_io0);
                        if (r_rc != kimi_v7::rdma::kRdmaStatusOk) {
                            io_err = 1;
                            break;
                        }
                        rt->rdma_batches += 1;
                        rt->rdma_bytes += static_cast<int64_t>(done.total_bytes);
                        rt->rdma_pread_ms += static_cast<double>(done.pread_ns) * 1e-6;
                        rt->rdma_wire_ms += static_cast<double>(done.rdma_ns) * 1e-6;

                        cudaMemcpyAsync(rt->d_fine_gathered,
                                        rt->rdma_client->staging_ptr(),
                                        static_cast<size_t>(chunk_n) * kFineNeuronRecordBytes,
                                        cudaMemcpyHostToDevice,
                                        rt->stream);
                        cudaMemcpyAsync(rt->d_fine_scatter_dst,
                                        rt->h_fine_scatter_dst,
                                        static_cast<size_t>(chunk_n) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice,
                                        rt->stream);
                        rt_scatter_fine_records_kernel<<<dim3(static_cast<unsigned int>(chunk_n)),
                                                         kFineScatterBlockThreads, 0, rt->stream>>>(
                            rt->d_fine_gathered, rt->d_fine_cache, rt->d_fine_scatter_dst, chunk_n);
                    }
                }
                if (io_err) {
                    cudaStreamSynchronize(rt->stream);
                    rt->fine_cache.clear_slots();
                    return -6;
                }
            } else {
                if (n_unique_fine_records > rt->max_fine_records) {
                    std::fprintf(stderr, "[V7-RT] unique fine records %d exceeds max_fine_records %d\n",
                                 n_unique_fine_records, rt->max_fine_records);
                    return -7;
                }
                if (n_unique_fine_records > 0) {
                    if (max_rdma_fine <= 0) {
                        io_err = 1;
                    } else {
                        std::vector<kimi_v7::rdma::BatchItem> batch;
                        for (int32_t w_beg = 0; w_beg < n_unique_fine_records; w_beg += max_rdma_fine) {
                            if (w_beg > 0) {
                                cudaStreamSynchronize(rt->stream);
                            }
                            const int32_t w_end = std::min(n_unique_fine_records, w_beg + max_rdma_fine);
                            const int32_t chunk_n = w_end - w_beg;
                            batch.clear();
                            batch.reserve(static_cast<size_t>(chunk_n));
                            for (int32_t idx = w_beg; idx < w_end; ++idx) {
                                const uint64_t key = uniq_fine_keys[static_cast<size_t>(idx)];
                                const uint64_t e = static_cast<uint64_t>(key >> 16);
                                const uint64_t u = static_cast<uint64_t>(key & 0xFFFFu);
                                const uint64_t f_off = static_cast<uint64_t>(kHeaderBytes) +
                                                       e * static_cast<uint64_t>(kFineExpertStrideBytes) +
                                                       u * static_cast<uint64_t>(kFineNeuronRecordBytes);
                                const uint64_t d_off = static_cast<uint64_t>(idx - w_beg) *
                                                       static_cast<uint64_t>(kFineNeuronRecordBytes);
                                batch.push_back(kimi_v7::rdma::BatchItem{
                                    fine_fid, 0u, f_off, static_cast<uint64_t>(kFineNeuronRecordBytes), d_off});
                            }
                            kimi_v7::rdma::BatchDone done{};
                            const int32_t r_rc = rt->rdma_client->fetch_batch(
                                batch.data(), static_cast<uint32_t>(batch.size()), &done);
                            if (r_rc != kimi_v7::rdma::kRdmaStatusOk) {
                                io_err = 1;
                                break;
                            }
                            rt->rdma_batches += 1;
                            rt->rdma_bytes += static_cast<int64_t>(done.total_bytes);
                            rt->rdma_pread_ms += static_cast<double>(done.pread_ns) * 1e-6;
                            rt->rdma_wire_ms += static_cast<double>(done.rdma_ns) * 1e-6;

                            cudaMemcpyAsync(rt->d_fine_gathered + static_cast<size_t>(w_beg) * kFineNeuronRecordBytes,
                                            rt->rdma_client->staging_ptr(),
                                            static_cast<size_t>(chunk_n) * kFineNeuronRecordBytes,
                                            cudaMemcpyHostToDevice,
                                            rt->stream);
                        }
                    }
                }
                fine_io_ms = now_ms() - t_f0;
                if (io_err) {
                    cudaStreamSynchronize(rt->stream);
                    return -6;
                }
            }
        } else if (use_fine_lru) {
            fine_io_ms = now_ms() - t_f0;
            const int32_t n_fine_misses = static_cast<int32_t>(fine_misses.size());
            for (int32_t w_beg = 0; w_beg < n_fine_misses; w_beg += rt->max_fine_records) {
                if (w_beg > 0) {
                    // 前チャンクの H2D + Scatter カーネル完了を待機してからステージング領域を再利用
                    cudaStreamSynchronize(rt->stream);
                }
                const double t_chunk_io0 = now_ms();
                const int32_t w_end = std::min(n_fine_misses, w_beg + rt->max_fine_records);
                const int32_t chunk_n = w_end - w_beg;

                std::vector<FineReadSpan> spans;
                spans.reserve(static_cast<size_t>(chunk_n) / 4u + 1u);
                for (int32_t idx = w_beg; idx < w_end; ++idx) {
                    const size_t local_idx = static_cast<size_t>(idx - w_beg);
                    const FineMissEntry& me = fine_misses[static_cast<size_t>(idx)];
                    rt->h_fine_scatter_dst[local_idx] = me.vram_slot;
                    const size_t e = static_cast<size_t>(me.eu_key >> 16);
                    const size_t u = static_cast<size_t>(me.eu_key & 0xFFFFu);
                    if (!spans.empty()) {
                        FineReadSpan& cur = spans.back();
                        if (e == cur.exp_id &&
                            (u - cur.u_end) <= kFineCoalesceMaxGapNeurons &&
                            (u - cur.u_beg + 1) <= kFineCoalesceMaxSpanNeurons) {
                            cur.u_end = u;
                            cur.key_idx_end = local_idx + 1u;
                            continue;
                        }
                    }
                    spans.push_back({e, u, u, local_idx, local_idx + 1u});
                }

                #pragma omp parallel num_threads(fine_threads)
                {
                    std::vector<uint8_t> span_buf(kFineCoalesceMaxSpanNeurons * kFineNeuronRecordBytes);
                    #pragma omp for schedule(dynamic, 4)
                    for (int64_t s = 0; s < static_cast<int64_t>(spans.size()); ++s) {
                        const FineReadSpan& sp = spans[static_cast<size_t>(s)];
                        const off_t off = static_cast<off_t>(
                            kHeaderBytes + sp.exp_id * kFineExpertStrideBytes + sp.u_beg * kFineNeuronRecordBytes);
                        if (sp.u_beg == sp.u_end) {
                            if (!pread_exact(fd_fine,
                                             rt->h_fine_pinned + sp.key_idx_beg * kFineNeuronRecordBytes,
                                             kFineNeuronRecordBytes, off)) {
                                #pragma omp atomic write
                                io_err = 1;
                            }
                        } else {
                            const size_t n_span = sp.u_end - sp.u_beg + 1u;
                            const size_t span_bytes = n_span * kFineNeuronRecordBytes;
                            if (!pread_exact(fd_fine, span_buf.data(), span_bytes, off)) {
                                #pragma omp atomic write
                                io_err = 1;
                            } else {
                                for (size_t k = sp.key_idx_beg; k < sp.key_idx_end; ++k) {
                                    const uint64_t eu = fine_misses[static_cast<size_t>(w_beg) + k].eu_key;
                                    const size_t u = static_cast<size_t>(eu & 0xFFFFu);
                                    std::memcpy(rt->h_fine_pinned + k * kFineNeuronRecordBytes,
                                                span_buf.data() + (u - sp.u_beg) * kFineNeuronRecordBytes,
                                                kFineNeuronRecordBytes);
                                }
                            }
                        }
                    }
                }
                fine_io_ms += (now_ms() - t_chunk_io0);
                if (io_err) break;

                // 1 回の連続 H2D DMA + 1 回の GPU Scatter カーネルで全ミスレコードを `d_fine_cache` へ格納
                cudaMemcpyAsync(rt->d_fine_gathered,
                                rt->h_fine_pinned,
                                static_cast<size_t>(chunk_n) * kFineNeuronRecordBytes,
                                cudaMemcpyHostToDevice,
                                rt->stream);
                cudaMemcpyAsync(rt->d_fine_scatter_dst,
                                rt->h_fine_scatter_dst,
                                static_cast<size_t>(chunk_n) * sizeof(int32_t),
                                cudaMemcpyHostToDevice,
                                rt->stream);
                rt_scatter_fine_records_kernel<<<dim3(static_cast<unsigned int>(chunk_n)),
                                                 kFineScatterBlockThreads, 0, rt->stream>>>(
                    rt->d_fine_gathered, rt->d_fine_cache, rt->d_fine_scatter_dst, chunk_n);
            }
            if (io_err) {
                cudaStreamSynchronize(rt->stream);
                rt->fine_cache.clear_slots();
                return -6;
            }
        } else {
            if (n_unique_fine_records > rt->max_fine_records) {
                std::fprintf(stderr, "[V7-RT] unique fine records %d exceeds max_fine_records %d\n",
                             n_unique_fine_records, rt->max_fine_records);
                return -7;
            }
            std::vector<FineReadSpan> spans;
            spans.reserve(uniq_fine_keys.size() / 4 + 1);
            for (size_t idx = 0; idx < uniq_fine_keys.size(); ++idx) {
                const uint64_t key = uniq_fine_keys[idx];
                const size_t e = static_cast<size_t>(key >> 16);
                const size_t u = static_cast<size_t>(key & 0xFFFFu);
                if (!spans.empty()) {
                    FineReadSpan& cur = spans.back();
                    if (e == cur.exp_id &&
                        (u - cur.u_end) <= kFineCoalesceMaxGapNeurons &&
                        (u - cur.u_beg + 1) <= kFineCoalesceMaxSpanNeurons) {
                        cur.u_end = u;
                        cur.key_idx_end = idx + 1;
                        continue;
                    }
                }
                spans.push_back({e, u, u, idx, idx + 1});
            }

            #pragma omp parallel num_threads(fine_threads)
            {
                std::vector<uint8_t> span_buf(kFineCoalesceMaxSpanNeurons * kFineNeuronRecordBytes);
                #pragma omp for schedule(dynamic, 4)
                for (int64_t s = 0; s < static_cast<int64_t>(spans.size()); ++s) {
                    const FineReadSpan& sp = spans[static_cast<size_t>(s)];
                    const off_t off = static_cast<off_t>(
                        kHeaderBytes + sp.exp_id * kFineExpertStrideBytes + sp.u_beg * kFineNeuronRecordBytes);
                    if (sp.u_beg == sp.u_end) {
                        if (!pread_exact(fd_fine,
                                         rt->h_fine_pinned + sp.key_idx_beg * kFineNeuronRecordBytes,
                                         kFineNeuronRecordBytes, off)) {
                            #pragma omp atomic write
                            io_err = 1;
                        }
                    } else {
                        const size_t n_span = sp.u_end - sp.u_beg + 1;
                        const size_t span_bytes = n_span * kFineNeuronRecordBytes;
                        if (!pread_exact(fd_fine, span_buf.data(), span_bytes, off)) {
                            #pragma omp atomic write
                            io_err = 1;
                        } else {
                            for (size_t k = sp.key_idx_beg; k < sp.key_idx_end; ++k) {
                                const size_t u = static_cast<size_t>(uniq_fine_keys[k] & 0xFFFFu);
                                std::memcpy(rt->h_fine_pinned + k * kFineNeuronRecordBytes,
                                            span_buf.data() + (u - sp.u_beg) * kFineNeuronRecordBytes,
                                            kFineNeuronRecordBytes);
                            }
                        }
                    }
                }
            }
            fine_io_ms = now_ms() - t_f0;
            if (io_err) return -6;

            if (n_unique_fine_records > 0) {
                cudaMemcpyAsync(rt->d_fine_gathered, rt->h_fine_pinned,
                                static_cast<size_t>(n_unique_fine_records) * kFineNeuronRecordBytes,
                                cudaMemcpyHostToDevice, rt->stream);
            }
        }

        if (n_unique_fine_records > 0) {
            cudaMemcpyAsync(rt->d_fine_slot_idx, rt->h_fine_slot_idx,
                            n_top_total * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream);
            rt_nested_sq4_gathered_gate_up_kernel<<<dim3((m_active + 7) / 8, k_active, n_tokens), 256, 0, rt->stream>>>(
                sq2_dev_ptr, fine_dev_ptr, rt->d_fine_slot_idx, rt->d_x_rot, rt->d_slot_ids, rt->d_top_ids,
                rt->d_act_sq4, m_active, k_active);
            rt_nested_sq4_gathered_wdown_fused_fwht_kernel<<<dim3(kHadamardBlocksPerVec, kWdownExpertSplits, n_tokens), 256, 0, rt->stream>>>(
                sq2_dev_ptr, fine_dev_ptr, rt->d_fine_slot_idx, rt->d_act_sq4, rt->d_top_ids, rt->d_slot_ids,
                rt->d_route_w, rt->d_y_splits, m_active, k_active);
        }
        }

        rt_reduce_y_splits_kernel<<<dim3((kLatentDim + 255) / 256, n_tokens), 256, 0, rt->stream>>>(
            rt->d_y_splits, rt->d_y);
    }

    rt->last_unique_experts = n_uexp_i32;
    rt->last_total_fine_slots = n_total_fine_slots;
    rt->last_unique_fine_records = n_unique_fine_records;

    if (copy_y_to_host_and_sync) {
        // ピン留め D2H (`rt->h_y_pinned`) 経由で完全非同期転送 (マルチ GPU 時は直接 `h_y_pinned` を指定し memcpy 0 回)
        float* d2h_dst = rt->h_y_pinned ? rt->h_y_pinned : y_lat_out;
        cudaMemcpyAsync(d2h_dst, rt->d_y, x_bytes, cudaMemcpyDeviceToHost, rt->stream);
        cudaStreamSynchronize(rt->stream);
        if (cudaGetLastError() != cudaSuccess) return -8;
        if (d2h_dst != y_lat_out) {
            std::memcpy(y_lat_out, d2h_dst, x_bytes);
        }
    } else {
        // P2P 島内リダクション用: D2H・CPU 同期を省略し、島リーダ GPU が待機する完了イベントのみ記録する
        if (!rt->ev_y_ready || cudaEventRecord(rt->ev_y_ready, rt->stream) != cudaSuccess) {
            return -8;
        }
    }
    const double gpu_plus_fine_ms = now_ms() - t_g0;
    if (out_stats_ms) {
        out_stats_ms[0] = sq2_io_ms;
        out_stats_ms[1] = fine_io_ms;
        out_stats_ms[2] = gpu_plus_fine_ms - fine_io_ms;
    }
    return 0;
}

int32_t kimi_v7_moe_forward_layer(
    void* handle,
    const char* sq2_path,
    const char* fine_path,
    const float* x_lat,
    const int32_t* exp_ids,
    const float* route_w,
    float* y_lat_out,
    int32_t n_tokens,
    int32_t k_active,
    int32_t m_active,
    double* out_stats_ms) {
    return kimi_v7_moe_forward_layer_impl(
        handle, sq2_path, fine_path, x_lat, exp_ids, route_w, y_lat_out,
        n_tokens, k_active, m_active, /*copy_y_to_host_and_sync=*/true, out_stats_ms);
}

// ============================================================================
// C++ OpenMP 一括マルチ GPU MoE ファンアウト (`kimi_v7_moe_multi_gpu_forward`)
// ============================================================================
// 責務 (Responsibility):
//   - Python 側の 92 層 × 10 GPU (= 920 回/round) `ThreadPoolExecutor` + ctypes + NumPy 往復を
//     1 回の C++ 呼び出しへ統合する。
//   - `owner_lut[896]` を用いて O(T*K) で全 GPU 分の `(e_gpu, w_gpu)` をスタック上へ構築し、
//     担当エキスパート数が 0 の GPU をスキップした上で `#pragma omp parallel for` により
//     GIL ゼロ・Python スレッド起動ゼロで各 GPU の `kimi_v7_moe_forward_layer` を並列実行する。
//   - 完了後、固定 GPU 順 (`g = 0..n_gpus-1`) で `double` 累算して `y_out` (`float`) へ書き出し、
//     既存 Python `float64` 累算と厳密決定論的一致を保証する。
// 失敗条件・フォールバック契約:
//   - いずれかの GPU で担当ユニークエキスパート数が `max(max_slots, sq2_cache_cap)` を超える場合、
//     いずれの GPU 状態も変更せず即座 `-2` を返し、呼び出し側 (Python) の既存安全フォールバックへ委譲する。
int32_t kimi_v7_moe_multi_gpu_forward(
    void* const* handles,
    int32_t n_gpus,
    const int32_t* owner_lut,
    const char* sq2_path,
    const char* fine_path,
    const float* x_lat,
    const int32_t* exp_ids,
    const float* route_w,
    int32_t n_tok,
    int32_t top_k,
    int32_t m_active,
    float* y_out,
    double* out_max_sq2_ms,
    double* out_max_fine_ms,
    double* out_max_gpu_ms,
    int32_t* out_total_unique_experts) {
    if (!handles || !owner_lut || !sq2_path || !x_lat || !exp_ids || !route_w || !y_out ||
        n_gpus <= 0 || n_gpus > kMaxMultiGpuFanoutDevices ||
        n_tok <= 0 || n_tok > kMaxRuntimeTokens ||
        top_k <= 0 || top_k > kMaxRuntimeK ||
        m_active < 0 || m_active > kMaxRuntimeTopM) {
        return -1;
    }

    const int32_t total_pairs = n_tok * top_k;
    const size_t out_elems = static_cast<size_t>(n_tok) * static_cast<size_t>(kLatentDim);
    for (int32_t g = 0; g < n_gpus; ++g) {
        if (!handles[g]) return -1;
    }

    // 1) スタック上での O(T*K) 一括パーティション + 全 GPU の事前容量検査 (ヒープ確保ゼロ)
    int32_t e_gpu[kMaxMultiGpuFanoutDevices][kMaxRuntimeTokens * kMaxRuntimeK];
    float   w_gpu[kMaxMultiGpuFanoutDevices][kMaxRuntimeTokens * kMaxRuntimeK];
    int32_t gpu_active_pairs[kMaxMultiGpuFanoutDevices] = {};
    int32_t gpu_unique_exps[kMaxMultiGpuFanoutDevices] = {};
    uint8_t seen_exp[kNumExpertsTotal] = {};
    int32_t total_unique_experts = 0;

    for (int32_t g = 0; g < n_gpus; ++g) {
        for (int32_t i = 0; i < total_pairs; ++i) {
            e_gpu[g][i] = -1;
            w_gpu[g][i] = 0.0f;
        }
    }

    for (int32_t i = 0; i < total_pairs; ++i) {
        const int32_t e = exp_ids[i];
        if (e < 0) continue;
        if (e >= kNumExpertsTotal) return -1;
        const int32_t g = owner_lut[e];
        if (g < 0 || g >= n_gpus) return -1;
        e_gpu[g][i] = e;
        w_gpu[g][i] = route_w[i];
        ++gpu_active_pairs[g];
        if (!seen_exp[e]) {
            seen_exp[e] = 1u;
            ++total_unique_experts;
            ++gpu_unique_exps[g];
        }
    }

    if (total_unique_experts == 0) {
        std::memset(y_out, 0, out_elems * sizeof(float));
        if (out_max_sq2_ms) *out_max_sq2_ms = 0.0;
        if (out_max_fine_ms) *out_max_fine_ms = 0.0;
        if (out_max_gpu_ms) *out_max_gpu_ms = 0.0;
        if (out_total_unique_experts) *out_total_unique_experts = 0;
        return 0;
    }

    // いずれかの GPU が SQ2 または未キャッシュ Fine の容量上限を超過する場合は、
    // どの GPU の状態も変更する前に `-2` で Python 側の安全フォールバックへ委譲する。
    int32_t active_gpus[kMaxMultiGpuFanoutDevices];
    int32_t n_active = 0;
    for (int32_t g = 0; g < n_gpus; ++g) {
        if (gpu_active_pairs[g] == 0) continue;
        auto* rt_g = static_cast<KimiV7MoeRuntime*>(handles[g]);
        const int32_t eff_sq2_cap = std::max(rt_g->max_slots, rt_g->sq2_cache_cap);
        if (gpu_unique_exps[g] > eff_sq2_cap) {
            return -2;
        }
        if (m_active > 0) {
            const int32_t eff_fine_cap = std::max(rt_g->max_fine_records, rt_g->fine_cache_cap);
            if (static_cast<int64_t>(gpu_active_pairs[g]) * static_cast<int64_t>(m_active) >
                static_cast<int64_t>(eff_fine_cap)) {
                return -2;
            }
        }
        active_gpus[n_active++] = g;
    }

    // 全 GPU 容量確認通過後: 非担当 GPU の前層統計クリアを実施 (各アクティブ GPU は事前確保 `h_y_pinned` へ直接 D2H)
    for (int32_t g = 0; g < n_gpus; ++g) {
        if (gpu_active_pairs[g] == 0) {
            auto* rt_g = static_cast<KimiV7MoeRuntime*>(handles[g]);
            rt_g->last_unique_experts = 0;
            rt_g->last_total_fine_slots = 0;
            rt_g->last_unique_fine_records = 0;
            rt_g->last_sq2_prefetch_hits = 0;
        }
    }

    // 2) OpenMP 並列ファンアウト + オプトイン GPU P2P 島内リダクション (`KIMI_V7_MOE_P2P_REDUCE=1`)
    //    - 同一 P2P 島内 (例: V100x5 フルメッシュ P2P、RTX 3090x2 NV4 NVLink) のメンバ GPU は
    //      ホスト D2H / CPU 同期を一切行わず、島リーダ GPU が P2P 経由で直接 `d_y` を加算する。
    //    - CPU DRAM を経由して同期するのは異種アーキテクチャ島間 (3090 島 <-> V100 島) のリーダ 2 本のみ。
    int32_t gpu_rc[kMaxMultiGpuFanoutDevices] = {};
    double  gpu_sq2_ms[kMaxMultiGpuFanoutDevices] = {};
    double  gpu_fine_ms[kMaxMultiGpuFanoutDevices] = {};
    double  gpu_comp_ms[kMaxMultiGpuFanoutDevices] = {};

    const bool try_p2p_reduce = (is_moe_p2p_reduce_enabled() && m_active == 0 && n_active > 1);
    P2pIslandTopology p2p_topo{};
    bool use_p2p_reduce = false;
    if (try_p2p_reduce) {
        p2p_topo = resolve_p2p_island_topology(handles, n_gpus);
        use_p2p_reduce = p2p_topo.has_multi_member_island;
    }

    int32_t reduce_host_slots[kMaxMultiGpuFanoutDevices] = {};
    int32_t n_reduce_host = 0;

    if (use_p2p_reduce) {
        const double t_p2p_all0 = now_ms();
        // Phase A: 全アクティブ GPU で非同期 MoE 実行 -> `ev_y_ready` 記録のみ (メンバ GPU の D2H/同期ゼロ)
        #pragma omp parallel for num_threads(n_active) schedule(static)
        for (int32_t idx = 0; idx < n_active; ++idx) {
            const int32_t g = active_gpus[idx];
            double st[3] = {0.0, 0.0, 0.0};
            const int32_t rc = kimi_v7_moe_forward_layer_impl(
                handles[g],
                sq2_path,
                fine_path,
                x_lat,
                e_gpu[g],
                w_gpu[g],
                nullptr,
                n_tok,
                top_k,
                m_active,
                /*copy_y_to_host_and_sync=*/false,
                st);
            gpu_rc[g] = rc;
            gpu_sq2_ms[g] = st[0];
            gpu_fine_ms[g] = st[1];
            gpu_comp_ms[g] = st[2];
        }

        for (int32_t idx = 0; idx < n_active; ++idx) {
            const int32_t g = active_gpus[idx];
            if (gpu_rc[g] != 0) {
                return gpu_rc[g];
            }
        }

        // Phase B: アクティブ GPU を P2P 島ごとに集約し、各島リーダ GPU 上で P2P `double` 加算 + リーダのみ D2H
        int32_t island_members[kMaxMultiGpuFanoutDevices][kMaxMultiGpuFanoutDevices];
        int32_t island_counts[kMaxMultiGpuFanoutDevices] = {};
        int32_t active_islands[kMaxMultiGpuFanoutDevices] = {};
        int32_t n_active_islands = 0;
        for (int32_t idx = 0; idx < n_active; ++idx) {
            const int32_t g = active_gpus[idx];
            const int32_t isl = p2p_topo.island_of_slot[g];
            if (island_counts[isl] == 0) {
                active_islands[n_active_islands++] = isl;
            }
            island_members[isl][island_counts[isl]++] = g;
        }

        int32_t isl_rc[kMaxMultiGpuFanoutDevices] = {};
        double  isl_comp_ms[kMaxMultiGpuFanoutDevices] = {};
        const size_t out_bytes = out_elems * sizeof(float);
        const int32_t out_elems_i32 = static_cast<int32_t>(out_elems);

        #pragma omp parallel for num_threads(n_active_islands) schedule(static)
        for (int32_t ai = 0; ai < n_active_islands; ++ai) {
            const int32_t isl = active_islands[ai];
            const int32_t cnt = island_counts[isl];
            const int32_t lead_g = island_members[isl][0];
            auto* rt_lead = static_cast<KimiV7MoeRuntime*>(handles[lead_g]);

            if (cudaSetDevice(rt_lead->gpu_idx) != cudaSuccess) {
                isl_rc[ai] = -8;
                continue;
            }
            if (cnt > 1) {
                P2pPeerPtrPack peers{};
                peers.count = cnt - 1;
                bool wait_ok = true;
                for (int32_t m = 1; m < cnt; ++m) {
                    auto* rt_m = static_cast<KimiV7MoeRuntime*>(handles[island_members[isl][m]]);
                    peers.ptrs[m - 1] = rt_m->d_y;
                    if (cudaStreamWaitEvent(rt_lead->stream, rt_m->ev_y_ready, 0) != cudaSuccess) {
                        wait_ok = false;
                        break;
                    }
                }
                if (!wait_ok) {
                    isl_rc[ai] = -8;
                    continue;
                }
                const dim3 red_grid(static_cast<unsigned int>(
                    (out_elems_i32 + kMoeP2pReduceBlockThreads - 1) / kMoeP2pReduceBlockThreads));
                rt_p2p_island_reduce_y_kernel<<<red_grid, kMoeP2pReduceBlockThreads, 0, rt_lead->stream>>>(
                    rt_lead->d_y, peers, out_elems_i32);
            }
            if (cudaMemcpyAsync(rt_lead->h_y_pinned, rt_lead->d_y, out_bytes,
                                cudaMemcpyDeviceToHost, rt_lead->stream) != cudaSuccess ||
                cudaStreamSynchronize(rt_lead->stream) != cudaSuccess ||
                cudaGetLastError() != cudaSuccess) {
                isl_rc[ai] = -8;
                continue;
            }
            isl_comp_ms[ai] = now_ms() - t_p2p_all0;
        }

        for (int32_t ai = 0; ai < n_active_islands; ++ai) {
            if (isl_rc[ai] != 0) {
                return isl_rc[ai];
            }
            const int32_t isl = active_islands[ai];
            const int32_t lead_g = island_members[isl][0];
            reduce_host_slots[n_reduce_host++] = lead_g;
            if (isl_comp_ms[ai] > gpu_comp_ms[lead_g]) {
                gpu_comp_ms[lead_g] = isl_comp_ms[ai];
            }
        }
    } else {
        #pragma omp parallel for num_threads(n_active) schedule(static)
        for (int32_t idx = 0; idx < n_active; ++idx) {
            const int32_t g = active_gpus[idx];
            auto* rt_g = static_cast<KimiV7MoeRuntime*>(handles[g]);
            double st[3] = {0.0, 0.0, 0.0};
            const int32_t rc = kimi_v7_moe_forward_layer_impl(
                handles[g],
                sq2_path,
                fine_path,
                x_lat,
                e_gpu[g],
                w_gpu[g],
                rt_g->h_y_pinned,
                n_tok,
                top_k,
                m_active,
                /*copy_y_to_host_and_sync=*/true,
                st);
            gpu_rc[g] = rc;
            gpu_sq2_ms[g] = st[0];
            gpu_fine_ms[g] = st[1];
            gpu_comp_ms[g] = st[2];
        }
        for (int32_t idx = 0; idx < n_active; ++idx) {
            reduce_host_slots[n_reduce_host++] = active_gpus[idx];
        }
    }

    double max_sq2 = 0.0;
    double max_fine = 0.0;
    double max_gpu = 0.0;
    for (int32_t idx = 0; idx < n_active; ++idx) {
        const int32_t g = active_gpus[idx];
        if (gpu_rc[g] != 0) {
            return gpu_rc[g];
        }
        if (gpu_sq2_ms[g] > max_sq2) max_sq2 = gpu_sq2_ms[g];
        if (gpu_fine_ms[g] > max_fine) max_fine = gpu_fine_ms[g];
        if (gpu_comp_ms[g] > max_gpu) max_gpu = gpu_comp_ms[g];
    }

    // 3) 決定論的固定順 (`reduce_host_slots[0..n_reduce_host-1]`) の L1d タイル化 `double` 累算 -> `float` 書出し
    //    P2P 有効時は各島のリーダ (Orchestra なら 3090 島 + V100 島の 2 本のみ!) を合算する。
    if (n_reduce_host == 1) {
        const auto* rt0 = static_cast<const KimiV7MoeRuntime*>(handles[reduce_host_slots[0]]);
        std::memcpy(y_out, rt0->h_y_pinned, out_elems * sizeof(float));
    } else {
        const float* y_ptrs[kMaxMultiGpuFanoutDevices];
        for (int32_t idx = 0; idx < n_reduce_host; ++idx) {
            y_ptrs[idx] = static_cast<const KimiV7MoeRuntime*>(handles[reduce_host_slots[idx]])->h_y_pinned;
        }
        const int32_t n_elems_i32 = static_cast<int32_t>(out_elems);
        const int32_t n_tiles = (n_elems_i32 + kMultiGpuAccumTileElems - 1) / kMultiGpuAccumTileElems;
        const bool use_omp_accum = (n_elems_i32 >= kMultiGpuAccumOmpMinElems);
        (void)use_omp_accum;
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (use_omp_accum)
        #endif
        for (int32_t tile = 0; tile < n_tiles; ++tile) {
            const int32_t i_beg = tile * kMultiGpuAccumTileElems;
            const int32_t tile_len = std::min(kMultiGpuAccumTileElems, n_elems_i32 - i_beg);
            alignas(64) double tile_acc[kMultiGpuAccumTileElems];
            const float* __restrict__ src0 = y_ptrs[0] + i_beg;
            for (int32_t k = 0; k < tile_len; ++k) {
                tile_acc[k] = static_cast<double>(src0[k]);
            }
            for (int32_t idx = 1; idx < n_reduce_host; ++idx) {
                const float* __restrict__ src = y_ptrs[idx] + i_beg;
                for (int32_t k = 0; k < tile_len; ++k) {
                    tile_acc[k] += static_cast<double>(src[k]);
                }
            }
            float* __restrict__ dst = y_out + i_beg;
            for (int32_t k = 0; k < tile_len; ++k) {
                dst[k] = static_cast<float>(tile_acc[k]);
            }
        }
    }

    if (out_max_sq2_ms) *out_max_sq2_ms = max_sq2;
    if (out_max_fine_ms) *out_max_fine_ms = max_fine;
    if (out_max_gpu_ms) *out_max_gpu_ms = max_gpu;
    if (out_total_unique_experts) *out_total_unique_experts = total_unique_experts;
    return 0;
}

// ============================================================================
// Production NVFP4 6,048 B/Neuron Unit Runtime C ABI (100% Opt-In & Backward Compatible)
// ============================================================================

// オプトイン: NVFP4 ユニットキャッシュ (VRAM + pinned ステージング) を明示容量で初期化/再構成する。
// GPU アーキテクチャ別の安全空き VRAM ヘッドルーム (>= 2.0 GiB on sm_86+, >= 1.0 GiB on sm_70) を
// 下回る場合は確保を拒否し負エラーを返す (既存 SQ2/Fine バッファは無傷維持)。
int32_t kimi_v7_moe_init_nvfp4_cache(void* handle, int32_t max_nvfp4_units) {
    if (!handle) return -1;
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    const int32_t req_units = (max_nvfp4_units <= 0)
                                  ? kimi_v7::kNvfp4DefaultCacheUnits
                                  : std::max(kimi_v7::kNvfp4MinCacheUnits,
                                             std::min(max_nvfp4_units, kimi_v7::kNvfp4MaxCacheUnits));
    if (rt->nvfp4_cache_cap == req_units && rt->d_nvfp4_units != nullptr) {
        return 0;
    }

    cudaSetDevice(rt->gpu_idx);
    cudaStreamSynchronize(rt->stream);
    free_nvfp4_buffers(rt);

    const size_t unit_buf_bytes = static_cast<size_t>(req_units) * kimi_v7::kNvfp4NeuronRecordBytes;
    const size_t max_idx_elems = static_cast<size_t>(kMaxRuntimeTokens) * kMaxRuntimeK * kFfnNeurons;
    const size_t idx_bytes = max_idx_elems * sizeof(int32_t);
    const size_t scales2_bytes = static_cast<size_t>(kNumExpertsTotal) * 3u * sizeof(float);
    const size_t need_vram = unit_buf_bytes + idx_bytes + scales2_bytes;
    const size_t min_free_bytes = rt->min_free_after_alloc_bytes;

    size_t vfree = 0, vtot = 0;
    query_device_free_bytes_unified_aware(rt->gpu_idx, &vfree, &vtot);
    if (vfree < need_vram + min_free_bytes) {
        std::fprintf(
            stderr,
            "[V7-NVFP4] Insufficient GPU %d VRAM for %d units (free=%.2f GiB, need=%.2f MiB + %.2f GiB safety)\n",
            rt->gpu_idx,
            req_units,
            vfree / (1024.0 * 1024.0 * 1024.0),
            need_vram / (1024.0 * 1024.0),
            min_free_bytes / (1024.0 * 1024.0 * 1024.0));
        return -2;
    }

    if (cudaMallocHost(&rt->h_nvfp4_pinned, unit_buf_bytes) != cudaSuccess ||
        cudaMallocHost(&rt->h_nvfp4_unit_idx, idx_bytes) != cudaSuccess ||
        cudaMalloc(&rt->d_nvfp4_units, unit_buf_bytes) != cudaSuccess ||
        cudaMalloc(&rt->d_nvfp4_unit_idx, idx_bytes) != cudaSuccess ||
        cudaMalloc(&rt->d_nvfp4_scales2, scales2_bytes) != cudaSuccess) {
        std::fprintf(stderr, "[V7-NVFP4] cudaMalloc / cudaMallocHost failed for %d units\n", req_units);
        free_nvfp4_buffers(rt);
        return -3;
    }

    rt->nvfp4_cache_cap = req_units;
    rt->nvfp4_slot_cache.reset_capacity(req_units);
    rt->last_nvfp4_scales2_pack_id = 0u;
    return 0;
}

int32_t kimi_v7_moe_clear_nvfp4_cache(void* handle) {
    if (!handle) return -1;
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    cudaSetDevice(rt->gpu_idx);
    cudaStreamSynchronize(rt->stream);
    rt->nvfp4_slot_cache.clear();
    rt->last_nvfp4_scales2_pack_id = 0u;
    rt->last_nvfp4_unique_units = 0;
    rt->last_nvfp4_cache_hits = 0;
    rt->last_nvfp4_cache_misses = 0;
    return 0;
}

int32_t kimi_v7_moe_get_last_nvfp4_stats(
    void* handle,
    int32_t* out_unique_units,
    int32_t* out_cache_hits,
    int32_t* out_cache_misses,
    int32_t* out_cache_entries,
    int32_t* out_cache_capacity) {
    if (!handle) return -1;
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    if (out_unique_units) *out_unique_units = rt->last_nvfp4_unique_units;
    if (out_cache_hits) *out_cache_hits = rt->last_nvfp4_cache_hits;
    if (out_cache_misses) *out_cache_misses = rt->last_nvfp4_cache_misses;
    if (out_cache_entries) *out_cache_entries = rt->nvfp4_slot_cache.size();
    if (out_cache_capacity) *out_cache_capacity = rt->nvfp4_slot_cache.capacity();
    return 0;
}

// 1 MoE 層を `KISNV7N4` (6,048 B/neuron) パックからニューロン単位 VRAM キャッシュ + 決定的
// `SiTU-GLU (beta1=4.0, beta2=25.0)` + 固定順 `W_down` で実行する。
//   - `neuron_ids`: [n_tokens, k_active, m_active] (NULL の場合は各エキスパートの先頭 0..m_active-1 を使用)
//   - `out_stats_ms[3]` (任意): [0]=nvfp4_io_ms, [1]=nvfp4_h2d_ms, [2]=gpu_compute_ms
int32_t kimi_v7_moe_forward_nvfp4_units(
    void* handle,
    const char* nvfp4_pack_path,
    const float* x_lat,          // [n_tokens, 3584]
    const int32_t* exp_ids,      // [n_tokens, k_active] (<0 は非担当スロット)
    const float* route_w,        // [n_tokens, k_active]
    const uint16_t* neuron_ids,  // [n_tokens, k_active, m_active] (NULL 許容)
    float* y_lat_out,            // [n_tokens, 3584]
    int32_t n_tokens,
    int32_t k_active,
    int32_t m_active,
    double* out_stats_ms) {
    if (!handle || !nvfp4_pack_path || nvfp4_pack_path[0] == '\0' || !x_lat || !exp_ids || !route_w || !y_lat_out ||
        n_tokens <= 0 || n_tokens > kMaxRuntimeTokens ||
        k_active <= 0 || k_active > kMaxRuntimeK ||
        m_active < 0 || m_active > kFfnNeurons) {
        return -1;
    }
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    if (m_active == 0) {
        std::memset(y_lat_out, 0, static_cast<size_t>(n_tokens) * kLatentDim * sizeof(float));
        rt->last_nvfp4_unique_units = 0;
        rt->last_nvfp4_cache_hits = 0;
        rt->last_nvfp4_cache_misses = 0;
        if (out_stats_ms) {
            out_stats_ms[0] = 0.0;
            out_stats_ms[1] = 0.0;
            out_stats_ms[2] = 0.0;
        }
        return 0;
    }

    // 初回呼び出し時は安全 VRAM ヘッドルーム検査付きで既定容量を遅延確保する
    if (rt->d_nvfp4_units == nullptr || rt->nvfp4_cache_cap <= 0) {
        const int32_t init_rc = kimi_v7_moe_init_nvfp4_cache(handle, kimi_v7::kNvfp4DefaultCacheUnits);
        if (init_rc != 0) return init_rc - 10;
    }

    stop_sq2_prefetch_worker(rt);
    cudaSetDevice(rt->gpu_idx);

    int fd_nvfp4 = -1;
    const kimi_v7::Nvfp4PackMeta* meta = nullptr;
    if (!get_or_load_nvfp4_meta(rt, std::string(nvfp4_pack_path), &fd_nvfp4, &meta)) {
        return -3;
    }

    const int32_t total_pairs = n_tokens * k_active;
    const size_t total_slots = static_cast<size_t>(total_pairs) * static_cast<size_t>(m_active);

    // 1) バッチ内の担当 (expert, neuron) を重複排除 + ファイルオフセット昇順ソート
    std::vector<std::pair<uint64_t, size_t>> req_items;
    req_items.reserve(total_slots);
    for (int32_t pair_idx = 0; pair_idx < total_pairs; ++pair_idx) {
        const int32_t e = exp_ids[pair_idx];
        const size_t base = static_cast<size_t>(pair_idx) * static_cast<size_t>(m_active);
        if (e < 0) {
            for (int32_t m = 0; m < m_active; ++m) {
                rt->h_nvfp4_unit_idx[base + static_cast<size_t>(m)] = -1;
            }
            continue;
        }
        if (static_cast<uint32_t>(e) >= meta->n_experts) {
            return -4;
        }
        for (int32_t m = 0; m < m_active; ++m) {
            const uint32_t u = neuron_ids ? static_cast<uint32_t>(neuron_ids[base + static_cast<size_t>(m)])
                                          : static_cast<uint32_t>(m);
            if (u >= meta->n_ff) {
                return -5;
            }
            const uint64_t eu_key = (static_cast<uint64_t>(static_cast<uint32_t>(e)) << 16) | static_cast<uint64_t>(u);
            req_items.push_back({eu_key, base + static_cast<size_t>(m)});
        }
    }

    if (req_items.empty()) {
        std::memset(y_lat_out, 0, static_cast<size_t>(n_tokens) * kLatentDim * sizeof(float));
        rt->last_nvfp4_unique_units = 0;
        rt->last_nvfp4_cache_hits = 0;
        rt->last_nvfp4_cache_misses = 0;
        if (out_stats_ms) {
            out_stats_ms[0] = 0.0;
            out_stats_ms[1] = 0.0;
            out_stats_ms[2] = 0.0;
        }
        return 0;
    }

    std::sort(req_items.begin(), req_items.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    // 2) VRAM LRU スロットキャッシュ照合 (現バッチ使用中スロットをピン留め保護)
    struct MissUnit {
        int32_t exp_id;
        int32_t neuron_id;
        int32_t vram_slot;
        int32_t stage_idx;
    };
    std::vector<MissUnit> misses;
    misses.reserve(req_items.size() / 2 + 1);

    rt->nvfp4_slot_cache.begin_batch();
    uint64_t prev_eu = UINT64_MAX;
    int32_t cur_slot = -1;
    int32_t n_unique = 0;
    int32_t n_hits = 0;
    int32_t n_misses = 0;

    for (size_t i = 0; i < req_items.size(); ++i) {
        const uint64_t eu = req_items[i].first;
        if (eu != prev_eu) {
            prev_eu = eu;
            ++n_unique;
            const int32_t e = static_cast<int32_t>(eu >> 16);
            const int32_t u = static_cast<int32_t>(eu & 0xFFFFu);
            const uint64_t cache_key = kimi_v7::make_nvfp4_unit_cache_key(meta->pack_id, e, u);
            bool is_hit = false;
            cur_slot = rt->nvfp4_slot_cache.lookup_or_allocate_pinned(cache_key, &is_hit);
            if (cur_slot < 0) {
                std::fprintf(stderr, "[V7-NVFP4] Batch unique units exceed cache capacity (%d)\n", rt->nvfp4_cache_cap);
                return -11;
            }
            if (is_hit) {
                ++n_hits;
            } else {
                const int32_t st_idx = n_misses;
                ++n_misses;
                misses.push_back({e, u, cur_slot, st_idx});
            }
        }
        rt->h_nvfp4_unit_idx[req_items[i].second] = cur_slot;
    }

    // 3) キャッシュミス分のみギャップ結合スパン pread で共有 FD から読込
    const double t_io0 = now_ms();
    int io_err = 0;
    if (!misses.empty()) {
        struct Nvfp4ReadSpan {
            int32_t exp_id;
            int32_t u_beg;
            int32_t u_end;
            size_t  miss_beg;
            size_t  miss_end;
        };
        std::vector<Nvfp4ReadSpan> spans;
        spans.reserve(misses.size() / 4 + 1);
        for (size_t i = 0; i < misses.size(); ++i) {
            const MissUnit& mu = misses[i];
            if (!spans.empty()) {
                Nvfp4ReadSpan& cur = spans.back();
                if (mu.exp_id == cur.exp_id &&
                    static_cast<size_t>(mu.neuron_id - cur.u_end) <= kimi_v7::kNvfp4CoalesceMaxGapUnits &&
                    static_cast<size_t>(mu.neuron_id - cur.u_beg + 1) <= kimi_v7::kNvfp4CoalesceMaxSpanUnits) {
                    cur.u_end = mu.neuron_id;
                    cur.miss_end = i + 1;
                    continue;
                }
            }
            spans.push_back({mu.exp_id, mu.neuron_id, mu.neuron_id, i, i + 1});
        }

        const int32_t n_threads = std::max(rt->io_threads, kFineIoMinThreadsPerBridge);
        #pragma omp parallel num_threads(n_threads)
        {
            std::vector<uint8_t> span_buf(kimi_v7::kNvfp4CoalesceMaxSpanUnits * kimi_v7::kNvfp4NeuronRecordBytes);
            #pragma omp for schedule(dynamic, 4)
            for (int64_t s = 0; s < static_cast<int64_t>(spans.size()); ++s) {
                const Nvfp4ReadSpan& sp = spans[static_cast<size_t>(s)];
                off_t file_off = 0;
                if (!kimi_v7::compute_nvfp4_neuron_file_offset(*meta, sp.exp_id, sp.u_beg, &file_off)) {
                    #pragma omp atomic write
                    io_err = 1;
                    continue;
                }
                if (sp.u_beg == sp.u_end) {
                    const size_t st_off =
                        static_cast<size_t>(misses[sp.miss_beg].stage_idx) * kimi_v7::kNvfp4NeuronRecordBytes;
                    if (!pread_exact(fd_nvfp4, rt->h_nvfp4_pinned + st_off, kimi_v7::kNvfp4NeuronRecordBytes, file_off)) {
                        #pragma omp atomic write
                        io_err = 1;
                    }
                } else {
                    const size_t n_span = static_cast<size_t>(sp.u_end - sp.u_beg + 1);
                    const size_t span_bytes = n_span * kimi_v7::kNvfp4NeuronRecordBytes;
                    if (!pread_exact(fd_nvfp4, span_buf.data(), span_bytes, file_off)) {
                        #pragma omp atomic write
                        io_err = 1;
                    } else {
                        for (size_t k = sp.miss_beg; k < sp.miss_end; ++k) {
                            const size_t src_off =
                                static_cast<size_t>(misses[k].neuron_id - sp.u_beg) * kimi_v7::kNvfp4NeuronRecordBytes;
                            const size_t dst_off =
                                static_cast<size_t>(misses[k].stage_idx) * kimi_v7::kNvfp4NeuronRecordBytes;
                            std::memcpy(rt->h_nvfp4_pinned + dst_off, span_buf.data() + src_off,
                                        kimi_v7::kNvfp4NeuronRecordBytes);
                        }
                    }
                }
            }
        }
    }
    const double nvfp4_io_ms = now_ms() - t_io0;
    if (io_err) return -6;

    // 4) ミスユニットを VRAM キャッシュスロットへ非同期 H2D 転送 (連続スロットは 1 DMA へ結合)
    const double t_h2d0 = now_ms();
    if (rt->last_nvfp4_scales2_pack_id != meta->pack_id) {
        cudaMemcpyAsync(rt->d_nvfp4_scales2, meta->scales2.data(),
                        meta->scales2.size() * sizeof(float), cudaMemcpyHostToDevice, rt->stream);
        rt->last_nvfp4_scales2_pack_id = meta->pack_id;
    }
    for (size_t i = 0; i < misses.size(); ) {
        size_t j = i + 1;
        while (j < misses.size() &&
               misses[j].vram_slot == misses[j - 1].vram_slot + 1 &&
               misses[j].stage_idx == misses[j - 1].stage_idx + 1) {
            ++j;
        }
        const size_t dst_off = static_cast<size_t>(misses[i].vram_slot) * kimi_v7::kNvfp4NeuronRecordBytes;
        const size_t src_off = static_cast<size_t>(misses[i].stage_idx) * kimi_v7::kNvfp4NeuronRecordBytes;
        const size_t copy_bytes = (j - i) * kimi_v7::kNvfp4NeuronRecordBytes;
        cudaMemcpyAsync(rt->d_nvfp4_units + dst_off, rt->h_nvfp4_pinned + src_off, copy_bytes,
                        cudaMemcpyHostToDevice, rt->stream);
        i = j;
    }
    cudaMemcpyAsync(rt->d_nvfp4_unit_idx, rt->h_nvfp4_unit_idx, total_slots * sizeof(int32_t),
                    cudaMemcpyHostToDevice, rt->stream);
    cudaMemcpyAsync(rt->d_x, x_lat, static_cast<size_t>(n_tokens) * kLatentDim * sizeof(float),
                    cudaMemcpyHostToDevice, rt->stream);
    cudaMemcpyAsync(rt->d_slot_ids, exp_ids, static_cast<size_t>(total_pairs) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, rt->stream);
    cudaMemcpyAsync(rt->d_route_w, route_w, static_cast<size_t>(total_pairs) * sizeof(float),
                    cudaMemcpyHostToDevice, rt->stream);
    const double nvfp4_h2d_submit_ms = now_ms() - t_h2d0;

    // 5) 決定的 NVFP4 2 段カーネル + 固定順 W_down リダクション (FP32 atomicAdd 完全ゼロ)
    const double t_g0 = now_ms();
    constexpr int32_t kGateUpThreads = 256;  // 8 warps = 8 neurons/CTA
    constexpr int32_t kWarpsPerCta = kGateUpThreads / 32;
    rt_nvfp4_unit_gate_up_situ_kernel<<<dim3((m_active + kWarpsPerCta - 1) / kWarpsPerCta, k_active, n_tokens),
                                        kGateUpThreads, 0, rt->stream>>>(
        rt->d_nvfp4_units, rt->d_nvfp4_unit_idx, rt->d_nvfp4_scales2,
        rt->d_x, rt->d_slot_ids, rt->d_act_sq2, m_active, k_active);

    rt_nvfp4_unit_wdown_splits_kernel<<<dim3(kimi_v7::kNvfp4WdownNumTiles, kWdownExpertSplits, n_tokens),
                                        kimi_v7::kNvfp4WdownTileDims, 0, rt->stream>>>(
        rt->d_nvfp4_units, rt->d_nvfp4_unit_idx, rt->d_nvfp4_scales2,
        rt->d_act_sq2, rt->d_slot_ids, rt->d_route_w, rt->d_y_splits, m_active, k_active);

    rt_reduce_y_splits_kernel<<<dim3((kLatentDim + 255) / 256, n_tokens), 256, 0, rt->stream>>>(
        rt->d_y_splits, rt->d_y);

    cudaMemcpyAsync(y_lat_out, rt->d_y, static_cast<size_t>(n_tokens) * kLatentDim * sizeof(float),
                    cudaMemcpyDeviceToHost, rt->stream);
    cudaStreamSynchronize(rt->stream);
    if (cudaGetLastError() != cudaSuccess) return -8;
    const double gpu_compute_ms = now_ms() - t_g0;

    rt->last_nvfp4_unique_units = n_unique;
    rt->last_nvfp4_cache_hits = n_hits;
    rt->last_nvfp4_cache_misses = n_misses;
    if (out_stats_ms) {
        out_stats_ms[0] = nvfp4_io_ms;
        out_stats_ms[1] = nvfp4_h2d_submit_ms;
        out_stats_ms[2] = gpu_compute_ms;
    }
    return 0;
}

// 地上真値検証用: 生 safetensors から指定 Top-K エキスパートの全 3,072 Exact NVFP4 出力を CPU 計算
int32_t kimi_v7_moe_forward_exact_nvfp4_arrays(
    const uint8_t* w1_u8, const uint8_t* w1_s8, float w1_s2,
    const uint8_t* w3_u8, const uint8_t* w3_s8, float w3_s2,
    const uint8_t* w2_u8, const uint8_t* w2_s8, float w2_s2,
    const float* x_lat,        // [n_tokens, 3584]
    float route_weight,
    float* y_lat_accum,        // [n_tokens, 3584] (加算)
    int32_t n_tokens,
    int32_t num_threads) {
    static float fp8_lut[256];
    static bool lut_init = false;
    if (!lut_init) {
        for (int i = 0; i < 256; ++i) fp8_lut[i] = decode_fp8_e4m3fn_host(static_cast<uint8_t>(i));
        lut_init = true;
    }
    std::vector<float> act(static_cast<size_t>(n_tokens) * kFfnNeurons, 0.0f);
    #pragma omp parallel for collapse(2) num_threads(num_threads) schedule(static)
    for (int tok = 0; tok < n_tokens; ++tok) {
        for (int u = 0; u < kFfnNeurons; ++u) {
            const float* xt = x_lat + static_cast<size_t>(tok) * kLatentDim;
            const uint8_t* nib1 = w1_u8 + static_cast<size_t>(u) * (kLatentDim / 2);
            const uint8_t* sc1p = w1_s8 + static_cast<size_t>(u) * (kLatentDim / 16);
            const uint8_t* nib3 = w3_u8 + static_cast<size_t>(u) * (kLatentDim / 2);
            const uint8_t* sc3p = w3_s8 + static_cast<size_t>(u) * (kLatentDim / 16);
            float sg = 0.0f, su = 0.0f;
            for (int blk = 0; blk < kLatentDim / 16; ++blk) {
                const float s1 = fp8_lut[sc1p[blk]], s3 = fp8_lut[sc3p[blk]];
                float d1 = 0.0f, d3 = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t b1 = nib1[blk * 8 + j], b3 = nib3[blk * 8 + j];
                    const float x0 = xt[blk * 16 + 2 * j], x1 = xt[blk * 16 + 2 * j + 1];
                    d1 += decode_fp4_host(b1 & 0x0F) * x0 + decode_fp4_host(b1 >> 4) * x1;
                    d3 += decode_fp4_host(b3 & 0x0F) * x0 + decode_fp4_host(b3 >> 4) * x1;
                }
                sg += d1 * s1;
                su += d3 * s3;
            }
            act[static_cast<size_t>(tok) * kFfnNeurons + u] = eval_situ_glu(sg * w1_s2, su * w3_s2);
        }
    }
    const float w2_coeff = route_weight * w2_s2;
    #pragma omp parallel for collapse(2) num_threads(num_threads) schedule(static)
    for (int tok = 0; tok < n_tokens; ++tok) {
        for (int d = 0; d < kLatentDim; ++d) {
            const float* at = act.data() + static_cast<size_t>(tok) * kFfnNeurons;
            const uint8_t* nib2 = w2_u8 + static_cast<size_t>(d) * (kFfnNeurons / 2);
            const uint8_t* sc2p = w2_s8 + static_cast<size_t>(d) * (kFfnNeurons / 16);
            float sum = 0.0f;
            for (int blk = 0; blk < kFfnNeurons / 16; ++blk) {
                const float s2 = fp8_lut[sc2p[blk]];
                float acc = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t b = nib2[blk * 8 + j];
                    acc += decode_fp4_host(b & 0x0F) * at[blk * 16 + 2 * j] +
                           decode_fp4_host(b >> 4)   * at[blk * 16 + 2 * j + 1];
                }
                sum += acc * s2;
            }
            y_lat_accum[static_cast<size_t>(tok) * kLatentDim + d] += sum * w2_coeff;
        }
    }
    return 0;
}

// ---- 100GbE RoCEv2 RDMA オプトイン接続・切断・統計 C ABI (既定 OFF) ----
int32_t kimi_v7_moe_connect_rdma(
    void* handle,
    const char* host,
    int32_t port,
    const char* dev_name,
    int32_t gid_index,
    int32_t staging_mib,
    int32_t tcp_only) {
    if (!handle || !host || host[0] == '\0' || port <= 0 || port > 65535) {
        return -1;
    }
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    disconnect_rdma_internal(rt);

    auto* cli = new kimi_v7::rdma::KimiV7RdmaClient();
    const uint32_t st_mib = (staging_mib > 0)
                                ? static_cast<uint32_t>(staging_mib)
                                : kimi_v7::rdma::kDefaultStagingMib;
    std::string err;
    if (!cli->connect_server(
            std::string(host),
            static_cast<uint16_t>(port),
            dev_name ? std::string(dev_name) : std::string(),
            gid_index,
            st_mib,
            tcp_only != 0,
            &err)) {
        std::fprintf(stderr, "[V7-RT][RDMA] connect failed (%s:%d): %s\n", host, port, err.c_str());
        delete cli;
        return -2;
    }

    rt->rdma_client = cli;
    rt->rdma_staging_cuda_pinned = false;
#if defined(__CUDACC__)
    if (cli->staging_ptr() != nullptr && cli->staging_bytes() > 0) {
        cudaSetDevice(rt->gpu_idx);
        if (cudaHostRegister(cli->staging_ptr(), cli->staging_bytes(), cudaHostRegisterDefault) == cudaSuccess) {
            rt->rdma_staging_cuda_pinned = true;
        } else {
            (void)cudaGetLastError();
        }
    }
#endif
    return 0;
}

void kimi_v7_moe_disconnect_rdma(void* handle) {
    if (!handle) return;
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    disconnect_rdma_internal(rt);
}

int32_t kimi_v7_moe_get_rdma_stats(
    void* handle,
    int64_t* out_batches,
    int64_t* out_bytes,
    double* out_pread_ms,
    double* out_rdma_ms) {
    if (!handle) return -1;
    const auto* rt = static_cast<const KimiV7MoeRuntime*>(handle);
    if (out_batches)  *out_batches  = rt->rdma_batches;
    if (out_bytes)    *out_bytes    = rt->rdma_bytes;
    if (out_pread_ms) *out_pread_ms = rt->rdma_pread_ms;
    if (out_rdma_ms)  *out_rdma_ms  = rt->rdma_wire_ms;
    return (rt->rdma_client != nullptr && rt->rdma_client->is_connected()) ? 1 : 0;
}

// ============================================================================
// Wave V7-C: Protected Hot Zone 強制昇格プリロード ABI & Host DRAM SQ2 ステージング ABI
// ============================================================================

// オプトイン: プロセス共有 Host DRAM SQ2 ステージングキャッシュを初期化する (既定 0 = OFF・0 B)。
// `max_experts == 0` で解放、`> 0` で `max_experts * 9,295,872 B` を `std::nothrow` 確保。
// 失敗時は `-1` (引数不正) または `-2` (メモリ不足、既存状態無傷) を返す。
int32_t kimi_v7_moe_init_dram_sq2_cache(int32_t max_experts) {
    return HostDramSq2Cache::instance().init(max_experts, kSq2ExpertStrideBytes);
}

// プロセス共有 Host DRAM SQ2 キャッシュの容量・使用数・累積ヒット／ミス統計を返す。
int32_t kimi_v7_moe_get_dram_sq2_stats(
    int32_t* out_cap_experts,
    int32_t* out_used_experts,
    int64_t* out_hits,
    int64_t* out_misses) {
    HostDramSq2Cache::instance().get_stats(out_cap_experts, out_used_experts, out_hits, out_misses);
    return 0;
}

// 単一 GPU 向け Protected Hot Zone 強制昇格プリロード (ダミー GPU カーネル計算ゼロ):
//   - 既に Hot Zone にあるエキスパートは頻度・時刻のみ更新して I/O ゼロ (`out_already_hot_count`)。
//   - 未常駐分は `allocate_forced_hot_pinned` で必ず Protected Hot Zone へ昇格登録し、
//     DRAM キャッシュ -> (RDMA またはローカル POSIX pread) -> `cudaMemcpyAsync` + `cudaStreamSynchronize`
//     のみで高速充填する (`n_exps > max_slots` 時も内部で自動チャンク分割)。
int32_t kimi_v7_moe_preload_hot_experts(
    void* handle,
    const char* sq2_path,
    int32_t layer_idx,
    const int32_t* exp_ids,
    int32_t n_exps,
    int32_t* out_loaded_count,
    int32_t* out_already_hot_count,
    double* out_io_ms,
    double* out_h2d_ms) {
    if (out_loaded_count) *out_loaded_count = 0;
    if (out_already_hot_count) *out_already_hot_count = 0;
    if (out_io_ms) *out_io_ms = 0.0;
    if (out_h2d_ms) *out_h2d_ms = 0.0;
    if (!handle || !sq2_path || sq2_path[0] == '\0') return -1;

    const int32_t eff_layer = (layer_idx > 0) ? layer_idx : parse_layer_idx_from_path(sq2_path);
    if (eff_layer < 1 || eff_layer >= kNumLayersTotal) return -1;
    if (n_exps <= 0 || !exp_ids) return 0;

    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    const int32_t hot_cap = rt->sq2_cache.hot_zone_slots();
    if (rt->sq2_cache_cap <= 0 || rt->d_sq2_cache == nullptr || hot_cap <= 0) {
        return 0;
    }

    if (rt->has_active_prefetch.load(std::memory_order_acquire)) {
        stop_sq2_prefetch_worker(rt);
    }
    cudaSetDevice(rt->gpu_idx);
    if (!rt->moe_dir_learned.load(std::memory_order_acquire)) {
        learn_moe_dir_from_path(rt, sq2_path);
    }
    if (rt->has_pending_evict.load(std::memory_order_acquire)) {
        wait_pending_evict_for_layer(rt, eff_layer);
    }

    std::vector<int32_t> uniq;
    uniq.reserve(static_cast<size_t>(n_exps));
    for (int32_t i = 0; i < n_exps; ++i) {
        const int32_t e = exp_ids[i];
        if (e < 0) continue;
        if (e >= kNumExpertsTotal) return -1;
        uniq.push_back(e);
    }
    if (uniq.empty()) return 0;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());

    const bool use_rdma = (rt->rdma_client != nullptr && rt->rdma_client->is_connected());
    int32_t chunk_cap = std::min(rt->max_slots, hot_cap);
    if (use_rdma) {
        const int32_t max_rdma_sq2 = static_cast<int32_t>(
            rt->rdma_client->staging_bytes() / kSq2ExpertStrideBytes);
        if (max_rdma_sq2 <= 0) return -5;
        chunk_cap = std::min(chunk_cap, max_rdma_sq2);
    }
    if (chunk_cap <= 0) return -2;

    int32_t total_loaded = 0;
    int32_t total_already_hot = 0;
    double total_io_ms = 0.0;
    double total_h2d_ms = 0.0;

    std::vector<Sq2TransferItem> chunk_misses;
    chunk_misses.reserve(static_cast<size_t>(chunk_cap));
    std::vector<uint8_t> hit_flags;
    hit_flags.reserve(static_cast<size_t>(chunk_cap));

    const int32_t n_uniq = static_cast<int32_t>(uniq.size());
    for (int32_t beg = 0; beg < n_uniq; beg += chunk_cap) {
        const int32_t end = std::min(n_uniq, beg + chunk_cap);
        const int32_t c_len = end - beg;
        rt->sq2_cache.begin_batch();
        hit_flags.assign(static_cast<size_t>(c_len), 0u);
        chunk_misses.clear();

        // Pass 1 (Hit-First Pinning): 既に Hot Zone に存在するチャンク内項目を先にピン留め保護
        for (int32_t k = 0; k < c_len; ++k) {
            const uint64_t key = make_sq2_cache_key(eff_layer, uniq[static_cast<size_t>(beg + k)]);
            const int32_t slot = rt->sq2_cache.lookup_hit_pinned_min_freq(key, kForcedPreloadMinAdmitFreq);
            if (slot >= 0) {
                hit_flags[static_cast<size_t>(k)] = 1u;
                ++total_already_hot;
            }
        }

        // Pass 2 (Forced Hot Zone Promotion): 未常駐分を必ず Protected Hot Zone へ昇格割当
        const bool vram_hot_was_full = (rt->sq2_cache.hot_used() >= hot_cap);
        for (int32_t k = 0; k < c_len; ++k) {
            if (hit_flags[static_cast<size_t>(k)]) continue;
            const int32_t eid = uniq[static_cast<size_t>(beg + k)];
            const uint64_t key = make_sq2_cache_key(eff_layer, eid);
            bool was_hit = false;
            const int32_t slot = rt->sq2_cache.allocate_forced_hot_pinned(
                key, kForcedPreloadMinAdmitFreq, &was_hit);
            if (slot < 0) {
                rt->sq2_cache.clear_slots();
                return -2;
            }
            if (was_hit) {
                ++total_already_hot;
            } else {
                chunk_misses.push_back(Sq2TransferItem{eid, slot});
            }
        }

        if (!chunk_misses.empty()) {
            double chunk_io_ms = 0.0;
            double chunk_h2d_ms = 0.0;
            const int32_t fetch_rc = fetch_sq2_entries_to_vram(
                rt,
                sq2_path,
                eff_layer,
                chunk_misses.data(),
                static_cast<int32_t>(chunk_misses.size()),
                rt->d_sq2_cache,
                true,
                vram_hot_was_full,
                &chunk_io_ms,
                &chunk_h2d_ms);
            total_io_ms += chunk_io_ms;
            total_h2d_ms += chunk_h2d_ms;
            if (fetch_rc != 0) {
                rt->sq2_cache.clear_slots();
                return fetch_rc;
            }
            total_loaded += static_cast<int32_t>(chunk_misses.size());
        }
    }

    if (out_loaded_count) *out_loaded_count = total_loaded;
    if (out_already_hot_count) *out_already_hot_count = total_already_hot;
    if (out_io_ms) *out_io_ms = total_io_ms;
    if (out_h2d_ms) *out_h2d_ms = total_h2d_ms;
    return 0;
}

// マルチ GPU 並列 Protected Hot Zone 強制昇格プリロード:
// `owner_lut` で担当 GPU 別に分割し、`#pragma omp parallel for` で全アクティブ GPU 同時にプリロードする。
int32_t kimi_v7_moe_multi_gpu_preload_hot(
    void* const* handles,
    int32_t n_gpus,
    const int32_t* owner_lut,
    const char* sq2_path,
    int32_t layer_idx,
    const int32_t* exp_ids,
    int32_t n_exps,
    int32_t* out_loaded_count,
    int32_t* out_already_hot_count,
    double* out_max_io_ms,
    double* out_max_h2d_ms) {
    if (out_loaded_count) *out_loaded_count = 0;
    if (out_already_hot_count) *out_already_hot_count = 0;
    if (out_max_io_ms) *out_max_io_ms = 0.0;
    if (out_max_h2d_ms) *out_max_h2d_ms = 0.0;
    if (!handles || !owner_lut || !sq2_path || sq2_path[0] == '\0' ||
        n_gpus <= 0 || n_gpus > kMaxMultiGpuFanoutDevices) {
        return -1;
    }
    const int32_t eff_layer = (layer_idx > 0) ? layer_idx : parse_layer_idx_from_path(sq2_path);
    if (eff_layer < 1 || eff_layer >= kNumLayersTotal) return -1;
    for (int32_t g = 0; g < n_gpus; ++g) {
        if (!handles[g]) return -1;
    }
    if (n_exps <= 0 || !exp_ids) return 0;

    std::vector<int32_t> per_gpu_exps[kMaxMultiGpuFanoutDevices];
    uint8_t seen[kNumExpertsTotal] = {};
    for (int32_t i = 0; i < n_exps; ++i) {
        const int32_t e = exp_ids[i];
        if (e < 0) continue;
        if (e >= kNumExpertsTotal) return -1;
        if (seen[e]) continue;
        seen[e] = 1u;
        const int32_t g = owner_lut[e];
        if (g < 0 || g >= n_gpus) return -1;
        per_gpu_exps[g].push_back(e);
    }

    int32_t active_gpus[kMaxMultiGpuFanoutDevices];
    int32_t n_active = 0;
    for (int32_t g = 0; g < n_gpus; ++g) {
        if (!per_gpu_exps[g].empty()) {
            active_gpus[n_active++] = g;
        }
    }
    if (n_active == 0) return 0;

    int32_t gpu_rc[kMaxMultiGpuFanoutDevices] = {};
    int32_t gpu_loaded[kMaxMultiGpuFanoutDevices] = {};
    int32_t gpu_already_hot[kMaxMultiGpuFanoutDevices] = {};
    double  gpu_io_ms[kMaxMultiGpuFanoutDevices] = {};
    double  gpu_h2d_ms[kMaxMultiGpuFanoutDevices] = {};

    #pragma omp parallel for num_threads(n_active) schedule(static)
    for (int32_t idx = 0; idx < n_active; ++idx) {
        const int32_t g = active_gpus[idx];
        gpu_rc[g] = kimi_v7_moe_preload_hot_experts(
            handles[g],
            sq2_path,
            eff_layer,
            per_gpu_exps[g].data(),
            static_cast<int32_t>(per_gpu_exps[g].size()),
            &gpu_loaded[g],
            &gpu_already_hot[g],
            &gpu_io_ms[g],
            &gpu_h2d_ms[g]);
    }

    int32_t sum_loaded = 0;
    int32_t sum_already_hot = 0;
    double max_io_ms = 0.0;
    double max_h2d_ms = 0.0;
    for (int32_t idx = 0; idx < n_active; ++idx) {
        const int32_t g = active_gpus[idx];
        if (gpu_rc[g] != 0) {
            return gpu_rc[g];
        }
        sum_loaded += gpu_loaded[g];
        sum_already_hot += gpu_already_hot[g];
        if (gpu_io_ms[g] > max_io_ms) max_io_ms = gpu_io_ms[g];
        if (gpu_h2d_ms[g] > max_h2d_ms) max_h2d_ms = gpu_h2d_ms[g];
    }

    if (out_loaded_count) *out_loaded_count = sum_loaded;
    if (out_already_hot_count) *out_already_hot_count = sum_already_hot;
    if (out_max_io_ms) *out_max_io_ms = max_io_ms;
    if (out_max_h2d_ms) *out_max_h2d_ms = max_h2d_ms;
    return 0;
}

// オートマトン裏スレッド用・純 CPU Host DRAM SQ2 プリステージ ABI (CUDA API 呼出完全ゼロ):
//   - 絶対不変条件: `cudaSetDevice` / `cudaMemcpyAsync` / `rt->stream` / `rt->h_sq2_pinned` 等へ
//     一切触れず、GPU 順伝播スレッドと完全並走して次層エキスパートを Host DRAM へ先読み常駐させる。
//   - `HostDramSq2Cache` 無効 (`cap == 0`, 既定・GB10) 時は即座 0 を返す (no-op)。
//   - `pread_exact` 直後に該当スライスへ `POSIX_FADV_DONTNEED` を発行して Linux PageCache との
//     二重キャッシュを防止し、同時 I/O スレッド数は `kWarmDramMaxIoThreads (4)` 以下へ制限する。
int32_t kimi_v7_moe_warm_dram_sq2_layer(
    void* handle,
    const char* sq2_path,
    int32_t layer_idx,
    const int32_t* exp_ids,
    int32_t n_exps,
    int32_t* out_loaded_count,
    int32_t* out_already_cached_count) {
    if (out_loaded_count) *out_loaded_count = 0;
    if (out_already_cached_count) *out_already_cached_count = 0;

    HostDramSq2Cache& dram_cache = HostDramSq2Cache::instance();
    if (!dram_cache.enabled()) {
        return 0;
    }
    if (!sq2_path || sq2_path[0] == '\0') {
        return -1;
    }
    const int32_t eff_layer = (layer_idx > 0) ? layer_idx : parse_layer_idx_from_path(sq2_path);
    if (eff_layer < 1 || eff_layer >= kNumLayersTotal) {
        return -1;
    }
    if (n_exps <= 0 || !exp_ids) {
        return 0;
    }

    if (handle != nullptr) {
        auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
        // RDMA 接続時は GPU 順伝播スレッドと RDMA ステージング競合を避けるため安全に no-op 返却
        if (rt->rdma_client != nullptr && rt->rdma_client->is_connected()) {
            return 0;
        }
        if (rt->has_pending_evict.load(std::memory_order_acquire)) {
            wait_pending_evict_for_layer(rt, eff_layer);
        }
    }

    std::vector<int32_t> uniq;
    uniq.reserve(static_cast<size_t>(n_exps));
    for (int32_t i = 0; i < n_exps; ++i) {
        const int32_t e = exp_ids[i];
        if (e < 0) continue;
        if (e >= kNumExpertsTotal) return -1;
        uniq.push_back(e);
    }
    if (uniq.empty()) {
        return 0;
    }
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());

    std::vector<int32_t> to_load;
    to_load.reserve(uniq.size());
    int32_t already_cached = 0;
    for (int32_t eid : uniq) {
        if (dram_cache.contains(make_sq2_cache_key(eff_layer, eid))) {
            ++already_cached;
        } else {
            to_load.push_back(eid);
        }
    }
    if (out_already_cached_count) *out_already_cached_count = already_cached;
    if (to_load.empty()) {
        return 0;
    }

    const int fd_sq2 = get_or_open_readonly_fd(nullptr, std::string(sq2_path));
    if (fd_sq2 < 0) {
        return -3;
    }

    const int32_t n_miss = static_cast<int32_t>(to_load.size());
    const int32_t n_threads = std::min<int32_t>(kWarmDramMaxIoThreads, n_miss);
    std::atomic<int32_t> loaded_atomic{0};
    std::atomic<int32_t> io_err{0};

    if (n_threads <= 1) {
        std::vector<uint8_t> local_buf(kSq2ExpertStrideBytes);
        for (int32_t i = 0; i < n_miss; ++i) {
            const int32_t eid = to_load[static_cast<size_t>(i)];
            const off_t off = static_cast<off_t>(
                kHeaderBytes + static_cast<size_t>(eid) * kSq2ExpertStrideBytes);
            if (!pread_exact(fd_sq2, local_buf.data(), kSq2ExpertStrideBytes, off)) {
                io_err.store(1, std::memory_order_relaxed);
                break;
            }
            advise_dontneed_slice(fd_sq2, off, kSq2ExpertStrideBytes);
            if (dram_cache.insert_copy(make_sq2_cache_key(eff_layer, eid),
                                       local_buf.data(), kSq2ExpertStrideBytes)) {
                loaded_atomic.fetch_add(1, std::memory_order_relaxed);
            }
        }
    } else {
        #pragma omp parallel num_threads(n_threads)
        {
            std::vector<uint8_t> local_buf(kSq2ExpertStrideBytes);
            #pragma omp for schedule(dynamic, 1)
            for (int32_t i = 0; i < n_miss; ++i) {
                if (io_err.load(std::memory_order_relaxed) != 0) continue;
                const int32_t eid = to_load[static_cast<size_t>(i)];
                const off_t off = static_cast<off_t>(
                    kHeaderBytes + static_cast<size_t>(eid) * kSq2ExpertStrideBytes);
                if (!pread_exact(fd_sq2, local_buf.data(), kSq2ExpertStrideBytes, off)) {
                    io_err.store(1, std::memory_order_relaxed);
                    continue;
                }
                advise_dontneed_slice(fd_sq2, off, kSq2ExpertStrideBytes);
                if (dram_cache.insert_copy(make_sq2_cache_key(eff_layer, eid),
                                           local_buf.data(), kSq2ExpertStrideBytes)) {
                    loaded_atomic.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
    }

    if (out_loaded_count) *out_loaded_count = loaded_atomic.load(std::memory_order_relaxed);
    return (io_err.load(std::memory_order_relaxed) != 0) ? -5 : 0;
}

}  // extern "C"
