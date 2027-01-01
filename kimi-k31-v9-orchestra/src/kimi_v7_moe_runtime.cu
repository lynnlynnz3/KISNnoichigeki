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
//          Speculative Router / Neuron Prefetch (NEON_KIMI_NEXT_DECISION.md 3A 合意 ABI)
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
#if defined(__F16C__) || defined(__AVX2__)
#include <immintrin.h>
#endif
#include <cuda_runtime.h>
// FP16 WMMA Tensor Core (`nvcuda::wmma`, sm_70+ V100 / sm_86 3090 / sm_121a GB10):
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
    int32_t tier0_drop;                                   // 0=通常, 1=Tier-0 末尾ニューロン遮断 (追加 RAM 0 GiB)
    float   pm_cos;                                       // FWHT-64 相似位相変調 cos(theta) (既定 1.0)
    float   pm_sin;                                       // FWHT-64 相似位相変調 sin(theta) (既定 0.0 = OFF)
    int32_t probe_sub_ff;                                 // 0=全ニューロン, >0=プローブ縮小行列上位 N ニューロン (64 単位, 追加 RAM 0 GiB)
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
// Zero-Param Tier-0 Drop 変調定数 (追加 RAM 0 GiB):
//   - V8MB 専門家は既に Q4 コア [0..1023] + Q2 末尾 Tier-0 [1024..2159] に階層分割されているため u>=1024 を遮断する。
//   - 通常 SQ2 専門家は末尾 1/3 [2048..3071] (64 の倍数) を遮断し、決定論的かつ高速に不安定トークンを検知する。
constexpr int32_t  kSq2Tier0DropCutoff        = 2048;
// 非破壊オンデマンド Full-SQ4 補正用ステージング上限 (8 slots x 16.734 MiB = 133.9 MiB <= 384 MiB 空き VRAM 枠)
constexpr int32_t  kOnDemandFullSq4BufSlots   = 8;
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

// Wave V8 (Items 7 & 8): 活性校正・非対称 Mixed-Bit Candidate-D (`KISNV8MB`) スロット定数
//   - 既存 `kSq2ExpertStrideBytes (9,295,872 B)` 枠内に 16 B 整列で完全収容 (追加 VRAM 0 B)。
//   - 上位 1,024 ニューロン = 4-bit Nested Lloyd-Max、中位 1,136 ニューロン = 活性校正 2-bit、下位 912 = プルーニング。
constexpr uint32_t kV8MbSlotMagic             = 0x384D4256u;  // "VBM8"
constexpr uint32_t kV8MbFileMagic             = 0x314D3856u;  // "V8M1"
constexpr uint32_t kV8MbFormatVersion         = 1u;
constexpr int32_t  kV8MbNeuronsQ4             = 1024;
constexpr int32_t  kV8MbNeuronsQ2             = 1136;
constexpr int32_t  kV8MbNeuronsTotal          = kV8MbNeuronsQ4 + kV8MbNeuronsQ2;  // 2,160
constexpr size_t   kV8MbSlotHeaderBytes       = 64u;
constexpr size_t   kV8MbColNormOff            = kV8MbSlotHeaderBytes;                             // 64
constexpr size_t   kV8MbColNormBytes          = static_cast<size_t>(kV8MbNeuronsTotal) * 2u;      // 4,320
constexpr size_t   kV8MbOrigIdOff             = kV8MbColNormOff + kV8MbColNormBytes;              // 4,384
constexpr size_t   kV8MbOrigIdBytes           = static_cast<size_t>(kV8MbNeuronsTotal) * 2u;      // 4,320
constexpr size_t   kV8MbQ4VecCodeBytes        = static_cast<size_t>(kLatentDim) / 2u;             // 1,792
constexpr size_t   kV8MbQ4VecTotalBytes       = kV8MbQ4VecCodeBytes + kSq2VecScaleBytes;          // 1,904
constexpr size_t   kV8MbQ4W13NeuronBytes      = 2u * kV8MbQ4VecTotalBytes;                        // 3,808
constexpr size_t   kV8MbQ4W13Off              = kV8MbOrigIdOff + kV8MbOrigIdBytes;                // 8,704
constexpr size_t   kV8MbQ4W13Bytes            = static_cast<size_t>(kV8MbNeuronsQ4) * kV8MbQ4W13NeuronBytes;
constexpr size_t   kV8MbQ2W13Off              = kV8MbQ4W13Off + kV8MbQ4W13Bytes;                  // 3,908,096
constexpr size_t   kV8MbQ2W13Bytes            = static_cast<size_t>(kV8MbNeuronsQ2) * kSq2W13NeuronBytes;
constexpr size_t   kV8MbQ4W2BlockCodesBytes   = static_cast<size_t>(kV8MbNeuronsQ4) * 32u;        // 32,768
constexpr size_t   kV8MbQ4W2BlockScalesBytes  = static_cast<size_t>(kV8MbNeuronsQ4) * 2u;         // 2,048
constexpr size_t   kV8MbQ4W2BlockStrideBytes  = kV8MbQ4W2BlockCodesBytes + kV8MbQ4W2BlockScalesBytes; // 34,816
constexpr size_t   kV8MbQ4W2Off               = kV8MbQ2W13Off + kV8MbQ2W13Bytes;                  // 6,198,272
constexpr size_t   kV8MbQ4W2Bytes             = static_cast<size_t>(kHadamardBlocksPerVec) * kV8MbQ4W2BlockStrideBytes;
constexpr size_t   kV8MbQ2W2BlockCodesBytes   = static_cast<size_t>(kV8MbNeuronsQ2) * 16u;        // 18,176
constexpr size_t   kV8MbQ2W2BlockScalesBytes  = static_cast<size_t>(kV8MbNeuronsQ2) * 2u;         // 2,272
constexpr size_t   kV8MbQ2W2BlockStrideBytes  = kV8MbQ2W2BlockCodesBytes + kV8MbQ2W2BlockScalesBytes; // 20,448
constexpr size_t   kV8MbQ2W2Off               = kV8MbQ4W2Off + kV8MbQ4W2Bytes;                    // 8,147,968
constexpr size_t   kV8MbQ2W2Bytes             = static_cast<size_t>(kHadamardBlocksPerVec) * kV8MbQ2W2BlockStrideBytes;
constexpr size_t   kV8MbSlotUsedBytes         = kV8MbQ2W2Off + kV8MbQ2W2Bytes;                    // 9,293,056
constexpr size_t   kV8MbFileHeaderBytes       = 4096u;
constexpr uint16_t kV8MbSkipFineSentinel      = 0xFFFFu;
static_assert(kV8MbSlotUsedBytes <= kSq2ExpertStrideBytes, "KISNV8MB slot must fit inside SQ2 slot");
static_assert(kV8MbQ4W13Off % 16u == 0u && kV8MbQ2W13Off % 16u == 0u &&
              kV8MbQ4W2Off % 16u == 0u && kV8MbQ2W2Off % 16u == 0u,
              "All KISNV8MB sections must be 16-byte aligned");

// ============================================================================
// Selectable Full 4-bit Nested H64-SQ4 (全 3,072 ニューロン) リファレンスモード定数
//   - `layer_LL_h64sq2.bin` (上位 2-bit + fp16 scale) と `layer_LL_h64sq4_fine.bin` (下位 2-bit) を
//     ロード時に 100% 無損失インターリーブして単一 4-bit 連続パック (`17,547,264 B` = 16.734 MiB)
//     へ統合し、GPU HBM2 / GDDR6X VRAM LRU (`d_full_sq4_cache`) に直接常駐させる。
//   - W1/W3 はニューロン優先 `[u][blk][32 B] + [56 x fp16 scale]`、
//     W2 はブロック優先 `[blk][u][32 B] + [3072 x fp16 scale]` とすることで、
//     全 3 行列で 100% コアレス `uint4` (`LDG.128`) と L2 セクタ無駄ゼロを実現する。
// ============================================================================
constexpr size_t   kFullSq4BlockCodeBytes     = kHadamardBlockElems / 2u;                         // 32 B (64 x 4-bit)
constexpr size_t   kFullSq4VecCodeBytes       = kHadamardBlocksPerVec * kFullSq4BlockCodeBytes;   // 1,792 B
constexpr size_t   kFullSq4VecScaleBytes      = kSq2VecScaleBytes;                                // 112 B
constexpr size_t   kFullSq4VecTotalBytes      = kFullSq4VecCodeBytes + kFullSq4VecScaleBytes;     // 1,904 B (16 B 整列)
constexpr size_t   kFullSq4W13NeuronBytes     = 2u * kFullSq4VecTotalBytes;                       // 3,808 B (16 B 整列)
constexpr size_t   kFullSq4W13Off             = 0u;
constexpr size_t   kFullSq4W13Bytes           = static_cast<size_t>(kFfnNeurons) * kFullSq4W13NeuronBytes;
constexpr size_t   kFullSq4W2BlockCodesBytes  = static_cast<size_t>(kFfnNeurons) * kFullSq4BlockCodeBytes;
constexpr size_t   kFullSq4W2BlockScalesBytes = static_cast<size_t>(kFfnNeurons) * sizeof(uint16_t);
constexpr size_t   kFullSq4W2BlockStrideBytes = kFullSq4W2BlockCodesBytes + kFullSq4W2BlockScalesBytes;
constexpr size_t   kFullSq4W2Off              = kFullSq4W13Off + kFullSq4W13Bytes;
constexpr size_t   kFullSq4W2Bytes            = static_cast<size_t>(kHadamardBlocksPerVec) * kFullSq4W2BlockStrideBytes;
constexpr size_t   kFullSq4ExpertStrideBytes  = kFullSq4W2Off + kFullSq4W2Bytes;                  // 17,547,264 B
constexpr int32_t  kFullSq4PipeChunkExperts   = 4;    // 4 x 16.734 MiB = ~66.9 MiB/GPU ピン留めステージング
constexpr int32_t  kFullSq4T1NeuronsPerWarp   = 4;    // Arm 1: 1 warp あたり 4 ニューロンをレジスタ同時畳み込み
constexpr int32_t  kFullSq4T1WarpsPerCta      = 8;    // 256 スレッド = 8 warps -> 32 ニューロン/CTA
constexpr int32_t  kFullSq4T1NeuronsPerCta    = kFullSq4T1NeuronsPerWarp * kFullSq4T1WarpsPerCta; // 32
constexpr int32_t  kFullSq4T1W2TileNeurons    = 128;  // 256 スレッド x 16 B (`uint4`) = 128 ニューロン連続ロード
constexpr uint64_t kDramCacheV8MbKeyFlag      = (uint64_t{1} << 63);  // Host DRAM 内で V8MB と通常 SQ2 のキー衝突を防止
constexpr size_t   kFullSq4YSplitsBytes       =
    static_cast<size_t>(kMaxGroupedActivePairs) * static_cast<size_t>(kLatentDim) * sizeof(float); // 3,670,016 B (3.5 MiB)
static_assert(kFullSq4VecTotalBytes % 16u == 0u && kFullSq4W13NeuronBytes % 16u == 0u &&
              kFullSq4W2Off % 16u == 0u && kFullSq4W2BlockStrideBytes % 16u == 0u &&
              kFullSq4ExpertStrideBytes % 16u == 0u,
              "All Full-SQ4 sections must be 16-byte aligned for coalesced uint4 loads");

constexpr int32_t  kMaxRuntimeTopM            = 512;
constexpr int32_t  kMinProbeSubFfNeurons      = 64;     // 縮小行列プローブ最小ニューロン数 (W2 WMMA 64 タイル整合)
constexpr int32_t  kProbeSubFfAlignNeurons    = 64;     // 縮小行列プローブ整列単位 (neurons)
constexpr int32_t  kFirstMoeLayerIdx          = 1;      // Kimi MoE 先頭層番号 (layer_01)
constexpr int32_t  kLastMoeLayerIdx           = 92;     // Kimi MoE 最終層番号 (layer_92)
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
constexpr size_t   kFineCoalesceMaxGapNeurons      = 12;
constexpr size_t   kFineCoalesceMaxSpanNeurons     = 128;
// RDMA Fine ギャップ結合既定定数 (Orchestra NVMe RAID-0 + 100GbE RoCEv2 向け):
//   - 256 / 3,072 ニューロンの平均間隔は 12 ニューロン (32 KiB)。`gap <= 24` で ~86% の隙間を連続結合し、
//     層あたり 4,096 回の細かい 2.6 KB ランダム pread を ~400〜500 回の連続読込へ圧縮する (数値は完全ビット一致)。
constexpr int32_t  kDefaultRdmaFineCoalesceMaxGap  = 24;   // 既定 RDMA 結合ギャップ [neurons]
constexpr int32_t  kDefaultRdmaFineCoalesceMaxSpan = 512;  // 既定 RDMA 結合最大スパン [neurons] (1.37 MiB)
constexpr float    kNeuronAnomalyActiveEps         = 1e-4f; // 活性ニューロン判定しきい値
constexpr float    kDefaultNeuronSpikeThresh       = 0.08f; // 単一ニューロン異常支配率しきい値 (1/3072 = 0.00033 の ~240 倍)

// GPU ニューロン活性異常テレメトリ構造体 (Item 9: ゼロ追加 DRAM 読込・64 B C ABI)
struct KimiNeuronAnomalyDevice {
    uint32_t max_top1_ratio_bits;   // IEEE-754 non-negative float bits (atomicMax)
    uint32_t max_l2_norm_bits;      // IEEE-754 non-negative float bits (atomicMax)
    uint32_t min_active_frac_bits;  // IEEE-754 non-negative float bits (atomicMin)
    uint32_t observed_rows;         // 観測した (expert / pair) 行総数
    uint32_t spike_rows;            // top1_energy_ratio > spike_thresh となった異常スパイク行数
    uint32_t collapse_rows;         // active_frac < 0.05 となった表現崩壊行数
    uint32_t _pad[2];
};

}  // namespace

struct KimiNeuronAnomalySummary {
    float   max_top1_energy_ratio;  // 観測範囲内の最大 (max_u |act_u| / sum_u |act_u|)
    float   max_l2_norm;            // 観測範囲内の最大 L2 ノルム
    float   min_active_frac;        // 観測範囲内の最小活性ニューロン比率 [0..1]
    int32_t observed_rows;          // 観測総行数
    int32_t spike_rows;             // 異常スパイク検出行数
    int32_t collapse_rows;          // 活性崩壊検出行数
};

namespace {
// 1 ブリッジあたり最小 Fine pread スレッド数 (8 GPU 並列時に合計 24〜32 スレッドへ収め NVMe 過飽和を防止)
constexpr int32_t  kFineIoMinThreadsPerBridge  = 3;
// C++ OpenMP 一括マルチ GPU ファンアウトの上限 GPU 基数および出力累算タイル定数 [要素数]
constexpr int32_t  kMaxMultiGpuFanoutDevices   = 16;
constexpr int32_t  kMultiGpuAccumTileElems     = 512;  // 512 * 8 B = 4 KiB (L1d 常駐 + 連続 SIMD 累算)
constexpr int32_t  kMultiGpuAccumOmpMinElems   = 8192;
// `m_active == 0` 専用ユニークエキスパート集約 SQ2-Only カーネル定数 (Wave V7.3):
//   - `max_g <= 1` (`sm_major == 7`, V100): Wave V5 専用 `t1` SIMT (SMEM 4 KiB・260.8 GB/s @ V100) を保持
//   - `max_g <= 1` (`sm_major != 7`, GB10 `sm_121a` / RTX 3090 `sm_86` 等):
//     専用 0-SMEM・0-バリア・1 ニューロン/warp `t1_nosmem` SIMT (`tile<1>` のみ実体化・`maxrregcount=64` 強制スピル排除)
//     -> GB10 `sm_121a` で `t1` のローカルメモリスピル劣化 (`4.364 ms`) を解消し Wave V4 実測水準 (`<= 0.429 ms / >= 173 GB/s`) へ回復
//   - `max_g >= 2` (`sm_major >= 7`, WMMA 有効): FP16 WMMA 16x16x16 Tensor Core で `G=2..16` を重み 1 パスで一括演算
//   - `max_g >= 2` (`sm_major < 7` / 非 WMMA ビルド): Wave V4 高速 SIMT フォールバック (SMEM 0 B Gate+Up + 128-neuron W2)
constexpr int32_t  kSq2SimtGateUpNeuronsPerCta = 8;                                 // V4/V7.3 SIMT: 8 warps x 1 neuron (SMEM 0 B)
constexpr int32_t  kSq2V100SmMajor             = 7;                                 // Volta (Tesla V100 `sm_70`) アーキテクチャ識別子
constexpr int32_t  kSq2WmmaMinSmMajor          = 7;                                 // FP16 WMMA 16x16x16 最小アーキテクチャ (`sm_70+`)
constexpr int32_t  kSq2SimtGateUpMaxTile       = 8;                                 // V4 SIMT: 8/4/2/1 タイル分割
constexpr int32_t  kSq2T1GateUpNeuronsPerWarp  = 2;                                 // V5 t1: 1 warp = 2 ニューロン (x_rot 16x 再利用)
constexpr int32_t  kSq2T1GateUpNeuronsPerCta   = 8 * kSq2T1GateUpNeuronsPerWarp;    // 16 (3072 / 16 = 192 exact)
constexpr int32_t  kSq2W2TileNeurons           = 128;                               // 128 ニューロン = 128 x uint4 (2 KiB) 一括 LDG.128
constexpr int32_t  kSq2W2SimtMaxTile           = 4;                                 // SIMT W2 タイル上限 (4/2/1・スピル 0)
constexpr int32_t  kSq2W2Split4UniqueThreshold = 4;                                 // n_unique <= 4 時は 4 分割 (768/split) で V100 80 SM 飽和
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
// 状態駆動・引き算スパース SQ2 カーネル定数 (W1 単独走査 -> Top-M_sub 選出 -> W3/W2 スパース演算)
constexpr int32_t  kSq2SparseNeuronsPerCta     = 64;                                // 4 warps x 16 ニューロン (3072 / 64 = 48 CTAs/expert)
constexpr int32_t  kSq2SparseMinActiveNeurons  = 64;                                // 最小スパース活性ニューロン数 (64 の倍数) [neurons]
constexpr int32_t  kSq2SparseSelectThreads     = 256;                               // Radix Top-M_sub 選出ブロックのスレッド数 [threads]
constexpr int32_t  kSq2SparseSelectWarps       = kSq2SparseSelectThreads / 32;      // 8 warps
static_assert(kFfnNeurons % kSq2SparseNeuronsPerCta == 0,
              "kFfnNeurons must be divisible by kSq2SparseNeuronsPerCta");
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


// ---- v6.9 Orchestra All-Tech 最適化定数（単位付き） ----
constexpr uint8_t kV69DefaultClockMaxRef = 3u;     // 2-bit 飽和 CLOCK-LRU 最大参照カウント [0..3]
constexpr int32_t kV69ClockMaxSweepMult  = 4;      // CLOCK 針の最大走査倍率 (最大 4 * hot_cap 歩)

// 非同期 Hit||Miss オーバーラップ合算カーネル: `dst[i] += src[i]` (FP32 厳密加算)
__global__ void kernel_v69_add_f32_inplace(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int32_t n_elems) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_elems) {
        dst[i] += src[i];
    }
}

static inline int32_t v69_env_int(const char* name, int32_t def_val) {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return def_val;
    return std::atoi(v);
}

__constant__ float c_nested_sq4_levels[16] = {
    -2.65970f, -1.98157f, -1.51860f, -1.14502f,
    -0.84483f, -0.59098f, -0.34985f, -0.11598f,
     0.11598f,  0.34985f,  0.59098f,  0.84483f,
     1.14502f,  1.51860f,  1.98157f,  2.65970f,
};

// 先頭 16 B ヘッダの 4 語一致により KISNV8MB 候補 D スロットを O(1) 無分岐判定する (誤判定確率 < 10^-30)
__device__ __forceinline__ bool is_v8mb_slot_hdr(const uint8_t* __restrict__ exp_base) {
    const uint4 h0 = *reinterpret_cast<const uint4*>(exp_base);
    return (h0.x == kV8MbSlotMagic) &&
           (h0.y == kV8MbFormatVersion) &&
           (h0.z == static_cast<uint32_t>(kV8MbNeuronsQ4)) &&
           (h0.w == static_cast<uint32_t>(kV8MbNeuronsQ2));
}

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
__global__ void rt_fwht64_input_kernel(
    const float* __restrict__ x_in,
    float* __restrict__ x_rot,
    float pm_cos = 1.0f,
    float pm_sin = 0.0f) {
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
    float xa = (a + b) * 0.125f;
    float xb = (a - b) * 0.125f;
    if (pm_sin != 0.0f) {
        // PM6_Sim 入力ユニタリ Givens 回転 R_{+theta} (隣接 Hadamard ペア (2k, 2k+1), ノルム 100% 保存)
        const float xa_p = __shfl_xor_sync(0xFFFFFFFFu, xa, 1);
        const float xb_p = __shfl_xor_sync(0xFFFFFFFFu, xb, 1);
        const bool odd = (lane & 1) != 0;
        xa = odd ? fmaf(pm_sin, xa_p, pm_cos * xa) : fmaf(-pm_sin, xa_p, pm_cos * xa);
        xb = odd ? fmaf(pm_sin, xb_p, pm_cos * xb) : fmaf(-pm_sin, xb_p, pm_cos * xb);
    }
    x_rot[base + lane]      = xa;
    x_rot[base + lane + 32] = xb;
}

// Opt-in FP16 Activation DMA (`KIMI_V7_MOE_DMA_FP16=1`, default OFF):
//   Halves PCIe Gen3 x4 activation H2D (x_lat) + D2H (y_out) traffic across all MoE GPUs.
static inline bool moe_dma_fp16_enabled() {
    static const int cached = []() -> int {
        const char* v = std::getenv("KIMI_V7_MOE_DMA_FP16");
        if (!v || !v[0]) return 0;
        return (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
                std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0) ? 1 : 0;
    }();
    return cached != 0;
}

// オプトイン: Zero-OpenMP 2-Phase 非同期ヒットファンアウト + AVX2/F16C 厳密 double 還元
// (`KIMI_V7_MOE_ASYNC_FANOUT=1`, 既定 OFF):
//   - 全アクティブ GPU が 100% VRAM ヒットかつ `m_active == 0` の定常層において、
//     10 スレッド OpenMP による `libcuda.so` グローバルロック競合と
//     24 スレッド OpenMP 還元フォークを完全排除し、単一 CPU スレッドから全 GPU へ
//     非同期 H2D -> カーネル -> D2H を一括投入してから一括同期する。
//   - 計算内容・キャッシュ頻度更新順・GPU 昇順 double 還元順は既存経路と 100% ビット一致。
static constexpr int32_t kMultiGpuAccumAvx2SingleThreadMaxElems = 65536;

static inline bool moe_async_fanout_enabled() {
    static const int cached = []() -> int {
        const char* v = std::getenv("KIMI_V7_MOE_ASYNC_FANOUT");
        if (!v || !v[0]) return 0;
        return (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
                std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0) ? 1 : 0;
    }();
    return cached != 0;
}

// オプトイン: `kimi_v7_moe_multi_gpu_forward` のサブステージ内訳計測 (`KIMI_V7_MOE_FANOUT_PROF=1`, 既定 OFF)
static inline bool moe_fanout_prof_enabled() {
    static const int cached = []() -> int {
        const char* v = std::getenv("KIMI_V7_MOE_FANOUT_PROF");
        if (!v || !v[0]) return 0;
        return (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
                std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0) ? 1 : 0;
    }();
    return cached != 0;
}

struct MoeFanoutProfCollector {
    int64_t calls = 0;
    int64_t async_hit_calls = 0;
    int64_t omp_fallback_calls = 0;
    double  prep_ms = 0.0;
    double  launch_ms = 0.0;
    double  sync_ms = 0.0;
    double  omp_ms = 0.0;
    double  reduce_ms = 0.0;
    double  wall_ms = 0.0;

    ~MoeFanoutProfCollector() {
        if (calls > 0 && moe_fanout_prof_enabled()) {
            const double inv_steps = (calls >= 92) ? (92.0 / static_cast<double>(calls)) : 1.0;
            std::fprintf(
                stderr,
                "[KIMI-V7-MOE-FANOUT-PROF] calls=%lld (async_hit=%lld omp_fb=%lld) "
                "per92_ms: wall=%.2f (prep=%.2f launch=%.2f sync=%.2f omp=%.2f reduce=%.2f)\n",
                static_cast<long long>(calls),
                static_cast<long long>(async_hit_calls),
                static_cast<long long>(omp_fallback_calls),
                wall_ms * inv_steps,
                prep_ms * inv_steps,
                launch_ms * inv_steps,
                sync_ms * inv_steps,
                omp_ms * inv_steps,
                reduce_ms * inv_steps);
            std::fflush(stderr);
        }
    }
};

static MoeFanoutProfCollector& moe_fanout_prof() {
    static MoeFanoutProfCollector inst;
    return inst;
}

static inline uint16_t host_f32_to_f16_scalar(float f) {
#if defined(__F16C__)
    return static_cast<uint16_t>(_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT));
#else
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
#endif
}

static inline float host_f16_to_f32_scalar(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            float v = std::ldexp(static_cast<float>(mant), -24);
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
#endif
}

static inline void host_pack_f32_to_f16(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    size_t i = 0;
#if defined(__F16C__) && defined(__AVX2__)
    for (; i + 8 <= n; i += 8) {
        const __m256 vf = _mm256_loadu_ps(src + i);
        const __m128i vh = _mm256_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), vh);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = host_f32_to_f16_scalar(src[i]);
    }
}

static inline void host_unpack_f16_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t i = 0;
#if defined(__F16C__) && defined(__AVX2__)
    for (; i + 8 <= n; i += 8) {
        const __m128i vh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m256 vf = _mm256_cvtph_ps(vh);
        _mm256_storeu_ps(dst + i, vf);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = host_f16_to_f32_scalar(src[i]);
    }
}

__global__ void rt_fwht64_input_f16_kernel(
    const __half* __restrict__ x_in_f16,
    float* __restrict__ x_rot,
    float pm_cos = 1.0f,
    float pm_sin = 0.0f) {
    const int blk = blockIdx.x;
    const int tok = blockIdx.y;
    const int lane = threadIdx.x;
    const size_t base = static_cast<size_t>(tok) * kLatentDim + static_cast<size_t>(blk) * kHadamardBlockElems;
    float a = __half2float(x_in_f16[base + lane]);
    float b = __half2float(x_in_f16[base + lane + 32]);
    #pragma unroll
    for (int len = 1; len < 32; len <<= 1) {
        const float ap = __shfl_xor_sync(0xFFFFFFFFu, a, len);
        const float bp = __shfl_xor_sync(0xFFFFFFFFu, b, len);
        const bool upper = (lane & len) != 0;
        a = upper ? (ap - a) : (a + ap);
        b = upper ? (bp - b) : (b + bp);
    }
    float xa = (a + b) * 0.125f;
    float xb = (a - b) * 0.125f;
    if (pm_sin != 0.0f) {
        const float xa_p = __shfl_xor_sync(0xFFFFFFFFu, xa, 1);
        const float xb_p = __shfl_xor_sync(0xFFFFFFFFu, xb, 1);
        const bool odd = (lane & 1) != 0;
        xa = odd ? fmaf(pm_sin, xa_p, pm_cos * xa) : fmaf(-pm_sin, xa_p, pm_cos * xa);
        xb = odd ? fmaf(pm_sin, xb_p, pm_cos * xb) : fmaf(-pm_sin, xb_p, pm_cos * xb);
    }
    x_rot[base + lane]      = xa;
    x_rot[base + lane + 32] = xb;
}

__global__ void rt_reduce_grouped_y_f16_kernel(
    const float* __restrict__ y_grouped_splits,
    const Sq2GroupedDispatchMeta* __restrict__ meta,
    __half* __restrict__ y_out_f16,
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
    y_out_f16[static_cast<size_t>(tok) * kLatentDim + static_cast<size_t>(d)] = __float2half_rn(sum);
}

__global__ void rt_add_f32_to_f16_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    __half* __restrict__ dst_f16,
    int32_t n) {
    const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        dst_f16[i] = __float2half_rn(a[i] + b[i]);
    }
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
    const bool is_v8mb = is_v8mb_slot_hdr(exp_base);
    if (is_v8mb && u >= kV8MbNeuronsTotal) {
        if (lane == 0) {
            const size_t off = static_cast<size_t>(pair_idx) * kFfnNeurons + u;
            act_sq2_out[off] = 0.0f;
            score_out[off] = 0.0f;
        }
        return;
    }

    const __half* col_norm = reinterpret_cast<const __half*>(
        is_v8mb ? (exp_base + kV8MbColNormOff) : exp_base);

    float sum_g = 0.0f, sum_u = 0.0f;
    if (is_v8mb && u < kV8MbNeuronsQ4) {
        const uint8_t* w13_rec = exp_base + kV8MbQ4W13Off + static_cast<size_t>(u) * kV8MbQ4W13NeuronBytes;
        const uint4* w1_c4 = reinterpret_cast<const uint4*>(w13_rec);
        const __half* w1_sc = reinterpret_cast<const __half*>(w13_rec + kV8MbQ4VecCodeBytes);
        const uint4* w3_c4 = reinterpret_cast<const uint4*>(w13_rec + kV8MbQ4VecTotalBytes);
        const __half* w3_sc = reinterpret_cast<const __half*>(w13_rec + kV8MbQ4VecTotalBytes + kV8MbQ4VecCodeBytes);
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int blk = iter * 32 + lane;
            if (blk < kHadamardBlocksPerVec) {
                const float sc1 = __half2float(w1_sc[blk]), sc3 = __half2float(w3_sc[blk]);
                const float4* xb = s_x4[blk];
                float dot1 = 0.0f, dot3 = 0.0f;
                #pragma unroll
                for (int half_b = 0; half_b < 2; ++half_b) {
                    const uint4 c1 = w1_c4[blk * 2 + half_b];
                    const uint4 c3 = w3_c4[blk * 2 + half_b];
                    const uint32_t w1w[4] = {c1.x, c1.y, c1.z, c1.w};
                    const uint32_t w3w[4] = {c3.x, c3.y, c3.z, c3.w};
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const uint32_t p1 = w1w[w], p3 = w3w[w];
                        const float4 xa = xb[half_b * 8 + w * 2 + 0];
                        const float4 xb4 = xb[half_b * 8 + w * 2 + 1];
                        dot1 = fmaf(c_nested_sq4_levels[(p1 >>  0) & 0xFu], xa.x, dot1);
                        dot1 = fmaf(c_nested_sq4_levels[(p1 >>  4) & 0xFu], xa.y, dot1);
                        dot1 = fmaf(c_nested_sq4_levels[(p1 >>  8) & 0xFu], xa.z, dot1);
                        dot1 = fmaf(c_nested_sq4_levels[(p1 >> 12) & 0xFu], xa.w, dot1);
                        dot1 = fmaf(c_nested_sq4_levels[(p1 >> 16) & 0xFu], xb4.x, dot1);
                        dot1 = fmaf(c_nested_sq4_levels[(p1 >> 20) & 0xFu], xb4.y, dot1);
                        dot1 = fmaf(c_nested_sq4_levels[(p1 >> 24) & 0xFu], xb4.z, dot1);
                        dot1 = fmaf(c_nested_sq4_levels[(p1 >> 28) & 0xFu], xb4.w, dot1);
                        dot3 = fmaf(c_nested_sq4_levels[(p3 >>  0) & 0xFu], xa.x, dot3);
                        dot3 = fmaf(c_nested_sq4_levels[(p3 >>  4) & 0xFu], xa.y, dot3);
                        dot3 = fmaf(c_nested_sq4_levels[(p3 >>  8) & 0xFu], xa.z, dot3);
                        dot3 = fmaf(c_nested_sq4_levels[(p3 >> 12) & 0xFu], xa.w, dot3);
                        dot3 = fmaf(c_nested_sq4_levels[(p3 >> 16) & 0xFu], xb4.x, dot3);
                        dot3 = fmaf(c_nested_sq4_levels[(p3 >> 20) & 0xFu], xb4.y, dot3);
                        dot3 = fmaf(c_nested_sq4_levels[(p3 >> 24) & 0xFu], xb4.z, dot3);
                        dot3 = fmaf(c_nested_sq4_levels[(p3 >> 28) & 0xFu], xb4.w, dot3);
                    }
                }
                sum_g = fmaf(dot1, sc1, sum_g);
                sum_u = fmaf(dot3, sc3, sum_u);
            }
        }
    } else {
        const uint8_t* w13_rec = is_v8mb
            ? (exp_base + kV8MbQ2W13Off + static_cast<size_t>(u - kV8MbNeuronsQ4) * kSq2W13NeuronBytes)
            : (exp_base + kSq2W2ColNormExpertBytes + static_cast<size_t>(u) * kSq2W13NeuronBytes);
        const uint4* w1_c4 = reinterpret_cast<const uint4*>(w13_rec);
        const __half* w1_sc = reinterpret_cast<const __half*>(w13_rec + kSq2VecCodeBytes);
        const uint4* w3_c4 = reinterpret_cast<const uint4*>(w13_rec + kSq2VecTotalBytes);
        const __half* w3_sc = reinterpret_cast<const __half*>(w13_rec + kSq2VecTotalBytes + kSq2VecCodeBytes);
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
    const uint8_t* __restrict__ sq2_slots,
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
    const int loc_e = slot_ids[pair_idx];
    if (loc_e < 0) return;  // 非担当スロットは即終了 (CTA 全スレッド同一分岐)
    const size_t ff_base = static_cast<size_t>(pair_idx) * kFfnNeurons;
    const size_t top_base = static_cast<size_t>(pair_idx) * m_active;
    // V8MB ホットエキスパートは既に上位 1,024 ニューロンが VRAM 内で 4-bit 化済みのため、
    // 冗長な RDMA Fine 取得をスキップし (sentinel=0xFFFF) ベースパス結果をそのまま活かす。
    if (is_v8mb_slot_hdr(sq2_slots + static_cast<size_t>(loc_e) * kSq2ExpertStrideBytes)) {
        for (int m = threadIdx.x; m < m_active; m += blockDim.x) {
            top_ids_out[top_base + m] = kV8MbSkipFineSentinel;
        }
        return;
    }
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
        const float* act_e = act_sq2 + static_cast<size_t>(pair_idx) * kFfnNeurons;
        if (is_v8mb_slot_hdr(exp_base)) {
            const uint8_t* q4_blk = exp_base + kV8MbQ4W2Off + static_cast<size_t>(blk) * kV8MbQ4W2BlockStrideBytes;
            const uint32_t* q4_c32 = reinterpret_cast<const uint32_t*>(q4_blk);
            const __half* q4_sc = reinterpret_cast<const __half*>(q4_blk + kV8MbQ4W2BlockCodesBytes);
            const uint8_t* q2_blk = exp_base + kV8MbQ2W2Off + static_cast<size_t>(blk) * kV8MbQ2W2BlockStrideBytes;
            const uint32_t* q2_c32 = reinterpret_cast<const uint32_t*>(q2_blk);
            const __half* q2_sc = reinterpret_cast<const __half*>(q2_blk + kV8MbQ2W2BlockCodesBytes);
            for (int u = tid; u < kV8MbNeuronsTotal; u += blockDim.x) {
                const float a = act_e[u];
                const __half sc_h = (u < kV8MbNeuronsQ4) ? q4_sc[u] : q2_sc[u - kV8MbNeuronsQ4];
                s_a_eff[u] = (a != 0.0f) ? (a * __half2float(sc_h) * rw) : 0.0f;
            }
            __syncthreads();
            // Q4 section: 1,024 neurons (each neuron = 32 B = 8 uint32; each word_idx handles 2 uint32 = 16 elems!)
            for (int u_base = 0; u_base < kV8MbNeuronsQ4; u_base += 64) {
                const int u = u_base + u_sub;
                const float a = s_a_eff[u];
                if (a != 0.0f) {
                    const uint32_t w0 = q4_c32[static_cast<size_t>(u) * 8 + word_idx * 2 + 0];
                    const uint32_t w1 = q4_c32[static_cast<size_t>(u) * 8 + word_idx * 2 + 1];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc[j]     = fmaf(a, c_nested_sq4_levels[(w0 >> (j * 4)) & 0xFu], acc[j]);
                        acc[8 + j] = fmaf(a, c_nested_sq4_levels[(w1 >> (j * 4)) & 0xFu], acc[8 + j]);
                    }
                }
            }
            // Q2 section: 1,136 neurons (u = 1024..2159)
            for (int i2_base = 0; i2_base < kV8MbNeuronsQ2; i2_base += 64) {
                const int i2 = i2_base + u_sub;
                if (i2 < kV8MbNeuronsQ2) {
                    const float a = s_a_eff[kV8MbNeuronsQ4 + i2];
                    if (a != 0.0f) {
                        const uint32_t w = q2_c32[static_cast<size_t>(i2) * 4 + word_idx];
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
            }
            __syncthreads();
            continue;
        }
        const uint8_t* blk_base = exp_base + kSq2W2ColNormExpertBytes + kSq2W13ExpertBytes +
                                  static_cast<size_t>(blk) * kSq2W2BlockStrideBytes;
        const uint32_t* blk_codes_u32 = reinterpret_cast<const uint32_t*>(blk_base);
        const __half* blk_scales = reinterpret_cast<const __half*>(blk_base + kSq2W2BlockCodesBytes);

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
    const int32_t fine_uid_i = fine_slot_idx[flat_m];
    if (fine_uid_i < 0) {
        if (lane == 0) act_sq4_out[flat_m] = 0.0f;
        return;
    }
    const int u = static_cast<int>(top_ids[flat_m]);

    const uint8_t* w13_rec = sq2_slots + static_cast<size_t>(loc_e) * kSq2ExpertStrideBytes +
                             kSq2W2ColNormExpertBytes + static_cast<size_t>(u) * kSq2W13NeuronBytes;
    const uint4* w1_b4 = reinterpret_cast<const uint4*>(w13_rec);
    const __half* w1_sc = reinterpret_cast<const __half*>(w13_rec + kSq2VecCodeBytes);
    const uint4* w3_b4 = reinterpret_cast<const uint4*>(w13_rec + kSq2VecTotalBytes);
    const __half* w3_sc = reinterpret_cast<const __half*>(w13_rec + kSq2VecTotalBytes + kSq2VecCodeBytes);

    const size_t fine_uid = static_cast<size_t>(fine_uid_i);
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
            const int32_t fine_uid_i = fine_slot_idx[flat_m];
            if (fine_uid_i < 0) continue;
            const int u = static_cast<int>(top_ids[flat_m]);
            const float a = act_sq4[flat_m] * __half2float(blk_scales[u]) * rw;
            const uint32_t wb = blk_codes_u32[static_cast<size_t>(u) * 4 + word_idx];
            const size_t fine_uid = static_cast<size_t>(fine_uid_i);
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
// V100 (`sm_70`) / GB10 (`sm_121a`) 実機ベンチマークに基づく 3 経路最適ディスパッチ:
//   1. `max_group_size <= 1` (`T=1` 単一トークン decode):
//      Wave V5 実測最速 `t1` SIMT 経路 (`0.285 ms / 260.8 GB/s @ V100`, SMEM 4 KiB・低レジスタ) を完全維持。
//   2. `max_group_size >= 2` (`T=2..16` 検証バッチ, `sm_70+` Tensor Core 搭載 GPU):
//      **FP16 WMMA (`nvcuda::wmma::mma_sync`, `16x16x16`) Tensor Core** 経路を起動!
//      - `G = 2..16` トークンを単一 `M = 16` WMMA タイルへ収容し、各ユニークエキスパートの 2-bit SQ2 重みを
//        **1 回だけロード・復号**して V100 125 TFLOPS / GB10 Tensor Core で全トークン同時乗算する。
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
//       - `sm_major == 7` (V100): `kT1SmemV100` (実機 0.285 ms / 260.8 GB/s を完全維持)
//       - `sm_major != 7` (GB10 `sm_121a` / 3090 `sm_86` 等): `kT1NoSmemSimt` (0-SMEM・0-バリア・スピルゼロ)
//   - `max_group_size >= 2`:
//       - `has_wmma && sm_major >= 7`: `kWmmaFp16` (FP16 WMMA 16x16x16 Tensor Core)
//       - それ以外: `kSimtMultiFallback`
enum class Sq2GroupedDispatchPath : int32_t {
    kT1SmemV100        = 0,
    kT1NoSmemSimt      = 1,
    kWmmaFp16          = 2,
    kSimtMultiFallback = 3,
};

static inline Sq2GroupedDispatchPath select_sq2_grouped_dispatch_path(
    int32_t max_group_size,
    int32_t sm_major,
    bool has_wmma) {
    if (max_group_size <= 1) {
        return (sm_major == kSq2V100SmMajor)
                   ? Sq2GroupedDispatchPath::kT1SmemV100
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

// ---- Path A (`max_g == 1`): Wave V5 実測最速 `t1` Gate+Up (SMEM 4 KiB・260.8 GB/s @ V100) ----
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

// `max_g == 1` 専用 Gate+Up (16 neurons/CTA, SMEM 4 KiB・低レジスタ -> V100 260.8 GB/s 保持)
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

    int32_t eff_simt_limit = (meta->tier0_drop != 0) ? kSq2Tier0DropCutoff : kFfnNeurons;
    if (meta->probe_sub_ff > 0 && meta->probe_sub_ff < eff_simt_limit) {
        eff_simt_limit = meta->probe_sub_ff;
    }
    if (u0 >= eff_simt_limit) {
        if (lane == 0) {
            for (int32_t p = p_beg; p < p_end; ++p) {
                const size_t base_off = static_cast<size_t>(p) * kFfnNeurons + static_cast<size_t>(u0);
                act_grouped_out[base_off + 0u] = 0.0f;
                act_grouped_out[base_off + 1u] = 0.0f;
            }
        }
        return;
    }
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
    int32_t eff_simt_limit = (meta->tier0_drop != 0) ? kSq2Tier0DropCutoff : kFfnNeurons;
    if (meta->probe_sub_ff > 0 && meta->probe_sub_ff < eff_simt_limit) {
        eff_simt_limit = meta->probe_sub_ff;
    }
    if (u >= eff_simt_limit) {
        if (lane == 0) {
            for (int32_t p = p_beg; p < p_end; ++p) {
                act_grouped_out[static_cast<size_t>(p) * kFfnNeurons + static_cast<size_t>(u)] = 0.0f;
            }
        }
        return;
    }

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
    int32_t eff_simt_limit = (meta->tier0_drop != 0) ? kSq2Tier0DropCutoff : kFfnNeurons;
    if (meta->probe_sub_ff > 0 && meta->probe_sub_ff < eff_simt_limit) {
        eff_simt_limit = meta->probe_sub_ff;
    }
    if (u >= eff_simt_limit) {
        if (lane == 0) {
            for (int32_t p = p_beg; p < p_end; ++p) {
                act_grouped_out[static_cast<size_t>(p) * kFfnNeurons + static_cast<size_t>(u)] = 0.0f;
            }
        }
        return;
    }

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
// 自然レジスタ数 ~44 regs のため V100 でも 4-5 CTA/SM の高占有率をそのまま維持)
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

__device__ __forceinline__ void zero_32half(__half* dst) {
    const __half hz = __float2half(0.0f);
    Half8Pack z8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) z8.h[i] = hz;
    Half8Pack* d8 = reinterpret_cast<Half8Pack*>(dst);
    d8[0] = z8; d8[1] = z8; d8[2] = z8; d8[3] = z8;
}

__device__ __forceinline__ void unpack_q4_32half_scaled_lut(
    uint4 c4,
    __half2 h2_sc,
    const __half2* __restrict__ s_pair_lut,
    __half* dst) {
    const uint32_t words[4] = {c4.x, c4.y, c4.z, c4.w};
    __half2* d2 = reinterpret_cast<__half2*>(dst);
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t p = words[w];
        d2[w * 4 + 0] = __hmul2(s_pair_lut[(p >>  0) & 0xFFu], h2_sc);
        d2[w * 4 + 1] = __hmul2(s_pair_lut[(p >>  8) & 0xFFu], h2_sc);
        d2[w * 4 + 2] = __hmul2(s_pair_lut[(p >> 16) & 0xFFu], h2_sc);
        d2[w * 4 + 3] = __hmul2(s_pair_lut[(p >> 24) & 0xFFu], h2_sc);
    }
}

__device__ __forceinline__ void unpack_q4_32half_unscaled_lut(
    uint4 c4,
    const __half2* __restrict__ s_pair_lut,
    __half* dst) {
    const uint32_t words[4] = {c4.x, c4.y, c4.z, c4.w};
    __half2* d2 = reinterpret_cast<__half2*>(dst);
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t p = words[w];
        d2[w * 4 + 0] = s_pair_lut[(p >>  0) & 0xFFu];
        d2[w * 4 + 1] = s_pair_lut[(p >>  8) & 0xFFu];
        d2[w * 4 + 2] = s_pair_lut[(p >> 16) & 0xFFu];
        d2[w * 4 + 3] = s_pair_lut[(p >> 24) & 0xFFu];
    }
}

__device__ __forceinline__ void init_q4_pair_lut_128t(int32_t tid, __half2* s_pair_lut) {
    // 128 スレッドで 256 エントリの (lo_nibble, hi_nibble) -> __half2 LUT (1 KiB SMEM) を 2 ステップ充填
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const uint32_t b = static_cast<uint32_t>(tid + k * 128);
        s_pair_lut[b] = __halves2half2(
            __float2half(c_nested_sq4_levels[b & 0xFu]),
            __float2half(c_nested_sq4_levels[(b >> 4) & 0xFu]));
    }
}

// FP16 WMMA Grouped SQ2 Gate+Up (`dim3(96, n_unique)`, 128 threads = 4 warps, SMEM 22.56 KiB -> 4 CTAs/SM @ V100):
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
    __shared__ __half2 s_q4_pair_lut[256];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    init_q4_pair_lut_128t(tid, s_q4_pair_lut);
    __syncthreads();
    const int32_t warp_id = tid >> 5;   // 0..3
    const int32_t lane = tid & 31;      // 0..31
    const int32_t u_base = static_cast<int32_t>(blockIdx.x) * kSq2GateUpWmmaNeuronsPerCta;
    const int32_t u_idx = static_cast<int32_t>(blockIdx.y);

    const int32_t p_beg = meta->exp_pair_off[u_idx];
    const int32_t p_end = meta->exp_pair_off[u_idx + 1];
    if (p_beg >= p_end) return;

    const int32_t vram_slot = meta->exp_vram_slot[u_idx];
    const uint8_t* exp_base = sq2_slots + static_cast<size_t>(vram_slot) * kSq2ExpertStrideBytes;
    const bool is_v8mb = is_v8mb_slot_hdr(exp_base);
    int32_t eff_neuron_limit = is_v8mb
        ? ((meta->tier0_drop != 0) ? kV8MbNeuronsQ4 : kV8MbNeuronsTotal)
        : ((meta->tier0_drop != 0) ? kSq2Tier0DropCutoff : kFfnNeurons);
    if (meta->probe_sub_ff > 0 && meta->probe_sub_ff < eff_neuron_limit) {
        eff_neuron_limit = meta->probe_sub_ff;
    }
    if (u_base >= eff_neuron_limit) {
        for (int32_t p = p_beg + warp_id; p < p_end; p += 4) {
            act_grouped_out[static_cast<size_t>(p) * kFfnNeurons + static_cast<size_t>(u_base + lane)] = 0.0f;
        }
        return;
    }

    // 128 スレッド = 32 ニューロン x 4 スレッド (`sub_b=0,1` x `half_b=0,1` -> 連続 32 B = 正確 1 L2 セクタ!)
    const int32_t n_loc = tid >> 2;         // 0..31
    const int32_t t_in_n = tid & 3;         // 0..3
    const int32_t sub_b = t_in_n >> 1;      // 0 or 1
    const int32_t half_b = t_in_n & 1;      // 0 or 1
    const int32_t u_glob = u_base + n_loc;
    const bool v8mb_q4 = is_v8mb && (u_glob < kV8MbNeuronsQ4);
    const bool v8mb_oob = is_v8mb && (u_glob >= kV8MbNeuronsTotal);
    const uint8_t* w13_n = nullptr;
    const uint2* w1_u2 = nullptr;
    const __half* w1_sc_n = nullptr;
    const uint2* w3_u2 = nullptr;
    const __half* w3_sc_n = nullptr;
    const uint4* w1_q4 = nullptr;
    const uint4* w3_q4 = nullptr;
    if (v8mb_q4) {
        w13_n = exp_base + kV8MbQ4W13Off + static_cast<size_t>(u_glob) * kV8MbQ4W13NeuronBytes;
        w1_q4 = reinterpret_cast<const uint4*>(w13_n);
        w1_sc_n = reinterpret_cast<const __half*>(w13_n + kV8MbQ4VecCodeBytes);
        w3_q4 = reinterpret_cast<const uint4*>(w13_n + kV8MbQ4VecTotalBytes);
        w3_sc_n = reinterpret_cast<const __half*>(w13_n + kV8MbQ4VecTotalBytes + kV8MbQ4VecCodeBytes);
    } else if (!v8mb_oob) {
        w13_n = is_v8mb
            ? (exp_base + kV8MbQ2W13Off + static_cast<size_t>(u_glob - kV8MbNeuronsQ4) * kSq2W13NeuronBytes)
            : (exp_base + kSq2W2ColNormExpertBytes + static_cast<size_t>(u_glob) * kSq2W13NeuronBytes);
        w1_u2 = reinterpret_cast<const uint2*>(w13_n);
        w1_sc_n = reinterpret_cast<const __half*>(w13_n + kSq2VecCodeBytes);
        w3_u2 = reinterpret_cast<const uint2*>(w13_n + kSq2VecTotalBytes);
        w3_sc_n = reinterpret_cast<const __half*>(w13_n + kSq2VecTotalBytes + kSq2VecCodeBytes);
    }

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

            // Phase 1B: 32 ニューロン分の W1/W3 を 32 B L2 セクタ単位で読込 -> 展開 -> 無競合 `STS.128`
            const int32_t blk_cur = blk2 + sub_b;
            const size_t code_idx = static_cast<size_t>(blk_cur) * 2u + static_cast<size_t>(half_b);
            if (v8mb_oob) {
                zero_32half(dst_w1);
                zero_32half(dst_w3);
            } else if (v8mb_q4) {
                const __half2 h2_sc1 = __half2half2(w1_sc_n[blk_cur]);
                const __half2 h2_sc3 = __half2half2(w3_sc_n[blk_cur]);
                unpack_q4_32half_scaled_lut(w1_q4[code_idx], h2_sc1, s_q4_pair_lut, dst_w1);
                unpack_q4_32half_scaled_lut(w3_q4[code_idx], h2_sc3, s_q4_pair_lut, dst_w3);
            } else {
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
            const float act = (is_v8mb && (u_base + lane >= kV8MbNeuronsTotal))
                ? 0.0f
                : eval_situ_glu(s_gate[idx_smem], s_up[idx_smem]);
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
    __shared__ __half2 s_q4_pair_lut[256];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    init_q4_pair_lut_128t(tid, s_q4_pair_lut);
    __syncthreads();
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
    const bool is_v8mb = is_v8mb_slot_hdr(exp_base);
    const uint8_t* blk_base = exp_base + kSq2W2ColNormExpertBytes + kSq2W13ExpertBytes +
                              static_cast<size_t>(blk) * kSq2W2BlockStrideBytes;
    const uint2* blk_codes_u2 = reinterpret_cast<const uint2*>(blk_base);
    const __half* blk_scales = reinterpret_cast<const __half*>(blk_base + kSq2W2BlockCodesBytes);
    const uint8_t* q4_blk_base = exp_base + kV8MbQ4W2Off + static_cast<size_t>(blk) * kV8MbQ4W2BlockStrideBytes;
    const uint4* q4_codes_u4 = reinterpret_cast<const uint4*>(q4_blk_base);
    const __half* q4_scales = reinterpret_cast<const __half*>(q4_blk_base + kV8MbQ4W2BlockCodesBytes);
    const uint8_t* q2_blk_base = exp_base + kV8MbQ2W2Off + static_cast<size_t>(blk) * kV8MbQ2W2BlockStrideBytes;
    const uint2* q2_codes_u2 = reinterpret_cast<const uint2*>(q2_blk_base);
    const __half* q2_scales = reinterpret_cast<const __half*>(q2_blk_base + kV8MbQ2W2BlockCodesBytes);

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

        int32_t eff_w2_limit = is_v8mb
            ? ((meta->tier0_drop != 0) ? kV8MbNeuronsQ4 : kV8MbNeuronsTotal)
            : ((meta->tier0_drop != 0) ? kSq2Tier0DropCutoff : kFfnNeurons);
        if (meta->probe_sub_ff > 0 && meta->probe_sub_ff < eff_w2_limit) {
            eff_w2_limit = meta->probe_sub_ff;
        }
        for (int32_t u_base = u_beg; u_base < u_end; u_base += kSq2W2WmmaTileNeurons) {
            if (u_base >= eff_w2_limit) {
                break;
            }
            // Phase 1A: 128 スレッド全員で 64 ニューロンを連続読込 -> 無競合 `STS.128`
            const int32_t u_pair = u_base + lane * 2;
            float sc0 = 0.0f, sc1 = 0.0f;
            if (!is_v8mb) {
                const uint2 code2 = blk_codes_u2[static_cast<size_t>(u_base) * 2u + static_cast<size_t>(tid)];
                const uint32_t m0 = code2.x ^ (code2.x >> 1);
                const uint32_t m1 = code2.y ^ (code2.y >> 1);
                unpack_sq2_8half< 0>(m0, code2.x, h_neg_hi, h_neg_lo, h_pos_lo, h_pos_hi, reinterpret_cast<Half8Pack*>(dst_b +  0));
                unpack_sq2_8half<16>(m0, code2.x, h_neg_hi, h_neg_lo, h_pos_lo, h_pos_hi, reinterpret_cast<Half8Pack*>(dst_b +  8));
                unpack_sq2_8half< 0>(m1, code2.y, h_neg_hi, h_neg_lo, h_pos_lo, h_pos_hi, reinterpret_cast<Half8Pack*>(dst_b + 16));
                unpack_sq2_8half<16>(m1, code2.y, h_neg_hi, h_neg_lo, h_pos_lo, h_pos_hi, reinterpret_cast<Half8Pack*>(dst_b + 24));
                sc0 = __half2float(blk_scales[u_pair + 0]);
                sc1 = __half2float(blk_scales[u_pair + 1]);
            } else if (u_base < kV8MbNeuronsQ4) {
                const uint4 code4 = q4_codes_u4[static_cast<size_t>(u_base) * 2u + static_cast<size_t>(tid)];
                unpack_q4_32half_unscaled_lut(code4, s_q4_pair_lut, dst_b);
                sc0 = __half2float(q4_scales[u_pair + 0]);
                sc1 = __half2float(q4_scales[u_pair + 1]);
            } else {
                const int32_t i2_loc = (u_base - kV8MbNeuronsQ4) + u_loc;
                if (i2_loc < kV8MbNeuronsQ2) {
                    const uint2 code2 = q2_codes_u2[static_cast<size_t>(i2_loc) * 2u + static_cast<size_t>(half_d)];
                    const uint32_t m0 = code2.x ^ (code2.x >> 1);
                    const uint32_t m1 = code2.y ^ (code2.y >> 1);
                    unpack_sq2_8half< 0>(m0, code2.x, h_neg_hi, h_neg_lo, h_pos_lo, h_pos_hi, reinterpret_cast<Half8Pack*>(dst_b +  0));
                    unpack_sq2_8half<16>(m0, code2.x, h_neg_hi, h_neg_lo, h_pos_lo, h_pos_hi, reinterpret_cast<Half8Pack*>(dst_b +  8));
                    unpack_sq2_8half< 0>(m1, code2.y, h_neg_hi, h_neg_lo, h_pos_lo, h_pos_hi, reinterpret_cast<Half8Pack*>(dst_b + 16));
                    unpack_sq2_8half<16>(m1, code2.y, h_neg_hi, h_neg_lo, h_pos_lo, h_pos_hi, reinterpret_cast<Half8Pack*>(dst_b + 24));
                } else {
                    zero_32half(dst_b);
                }
                const int32_t i2_p0 = (u_pair + 0) - kV8MbNeuronsQ4;
                const int32_t i2_p1 = (u_pair + 1) - kV8MbNeuronsQ4;
                sc0 = (i2_p0 < kV8MbNeuronsQ2) ? __half2float(q2_scales[i2_p0]) : 0.0f;
                sc1 = (i2_p1 < kV8MbNeuronsQ2) ? __half2float(q2_scales[i2_p1]) : 0.0f;
            }

            // Phase 1B: 4 warps x 32 lanes (`float2` コアレス読込) で `act * blk_scales` を無競合 `STS.32`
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

        const float pm_c = meta->pm_cos;
        const float pm_s = meta->pm_sin;
        for (int32_t g = warp_id; g < g_cnt; g += 4) {
            const float* row_ptr = s_out + g * kHadamardBlockElems;
            float a = row_ptr[lane];
            float b = row_ptr[lane + 32];
            if (pm_s != 0.0f) {
                // PM6_Sim 出力逆ユニタリ Givens 回転 R_{-theta} (R_{+theta}^T: 等方成分を 100% 恒等保存)
                const float a_p = __shfl_xor_sync(0xFFFFFFFFu, a, 1);
                const float b_p = __shfl_xor_sync(0xFFFFFFFFu, b, 1);
                const bool odd = (lane & 1) != 0;
                a = odd ? fmaf(-pm_s, a_p, pm_c * a) : fmaf(pm_s, a_p, pm_c * a);
                b = odd ? fmaf(-pm_s, b_p, pm_c * b) : fmaf(pm_s, b_p, pm_c * b);
            }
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

// ============================================================================
// 状態駆動・引き算スパース SQ2 カーネル群 (既存 9,295,872 B パック無変換・帯域 -50〜-58% 削減)
//   - Stage 1 (`rt_sq2_grouped_w1_gate_only_wmma_kernel`):
//       W1 (gate_proj, 2.953 MiB) と先頭 W2 col_norm (6 KiB) のみ読込 (W3 は一切読まない)。
//       全 4 warp で 64 ニューロン/CTA を計算し `g_act` と `score[u] = max_g |g_act| * col_norm[u]` を算出。
//   - Stage 2 (`rt_sq2_grouped_select_topm_neurons_kernel`):
//       4-pass 8-bit Radix-Select で上位 `m_sub` ニューロン ID を厳密昇順 (`u_0 < ... < u_{m_sub-1}`) 出力。
//   - Stage 3 (`rt_sq2_grouped_sparse_w3_wmma_kernel`):
//       選出済み `m_sub` ニューロンのみ W3 (up_proj) を WMMA 計算し `g_act * u_act` を連続配列へ書出。
//   - Stage 4 (`rt_sq2_grouped_sparse_w2_wmma_fused_fwht_kernel`):
//       選出済み `m_sub` ニューロンのみ W2 (down_proj) を WMMA + FWHT64 で射影。
// 妥当性不変条件:
//   - `m_sub == kFfnNeurons (3072)` のとき、全ニューロンが昇順選出され既存 Dense SQ2 と数学的に完全一致する。
// ============================================================================
__global__ KIMI_LAUNCH_BOUNDS(128, 4) void rt_sq2_grouped_w1_gate_only_wmma_kernel(
    const uint8_t* __restrict__ sq2_slots,
    const float* __restrict__ x_rot,
    const Sq2GroupedDispatchMeta* __restrict__ meta,
    float* __restrict__ g_act_out,
    float* __restrict__ score_out) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700)
    using namespace nvcuda;
    constexpr int32_t kBlkHalfs = kSq2SparseNeuronsPerCta * kSq2WmmaSmemRowStride;          // 64 * 72 = 4,608
    constexpr int32_t kBlk1OffHalfs = kBlkHalfs + kSq2WmmaBlk1BankShift;                    // 4,624 (16 B 整列)
    constexpr size_t  kSmemWBytes = static_cast<size_t>(kBlk1OffHalfs + kBlkHalfs) * sizeof(__half); // 18,464 B
    static_assert(
        kSmemWBytes >= static_cast<size_t>(kSq2WmmaTileM * kSq2SparseNeuronsPerCta) * sizeof(float),
        "s_w_raw must be large enough for FP32 W1 epilogue");

    __shared__ alignas(16) __half  s_a[kSq2GateUpWmmaBlocksPerIter][kSq2WmmaTileM][kSq2WmmaSmemRowStride];
    __shared__ alignas(16) uint8_t s_w_raw[kSmemWBytes];
    __shared__ float s_max_abs[kSq2SparseNeuronsPerCta];
    __shared__ float s_half_max[2][kSq2SparseNeuronsPerCta];
    __shared__ __half2 s_q4_pair_lut[256];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    init_q4_pair_lut_128t(tid, s_q4_pair_lut);
    __syncthreads();
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t u_base = static_cast<int32_t>(blockIdx.x) * kSq2SparseNeuronsPerCta;
    const int32_t u_idx = static_cast<int32_t>(blockIdx.y);

    const int32_t p_beg = meta->exp_pair_off[u_idx];
    const int32_t p_end = meta->exp_pair_off[u_idx + 1];
    if (p_beg >= p_end) return;

    if (tid < kSq2SparseNeuronsPerCta) {
        s_max_abs[tid] = 0.0f;
    }

    const int32_t vram_slot = meta->exp_vram_slot[u_idx];
    const uint8_t* exp_base = sq2_slots + static_cast<size_t>(vram_slot) * kSq2ExpertStrideBytes;
    const bool is_v8mb = is_v8mb_slot_hdr(exp_base);
    if (is_v8mb && u_base >= kV8MbNeuronsTotal) {
        if (tid < kSq2SparseNeuronsPerCta) {
            score_out[static_cast<size_t>(u_idx) * kFfnNeurons + static_cast<size_t>(u_base + tid)] = 0.0f;
        }
        return;
    }
    const __half* w2_col_norms = reinterpret_cast<const __half*>(
        is_v8mb ? (exp_base + kV8MbColNormOff) : exp_base);

    // 128 スレッド = 64 ニューロン x 2 半ブロック (`half_b = 0, 1`)、W1 のみ読込 (W3 は完全スキップ)
    const int32_t n_loc = tid >> 1;      // 0..63
    const int32_t half_b = tid & 1;      // 0 or 1
    const int32_t u_glob = u_base + n_loc;
    const bool v8mb_q4 = is_v8mb && (u_glob < kV8MbNeuronsQ4);
    const bool v8mb_oob = is_v8mb && (u_glob >= kV8MbNeuronsTotal);
    const uint2*  w1_u2   = nullptr;
    const uint4*  w1_q4   = nullptr;
    const __half* w1_sc_n = nullptr;
    if (v8mb_q4) {
        const uint8_t* w13_n = exp_base + kV8MbQ4W13Off + static_cast<size_t>(u_glob) * kV8MbQ4W13NeuronBytes;
        w1_q4 = reinterpret_cast<const uint4*>(w13_n);
        w1_sc_n = reinterpret_cast<const __half*>(w13_n + kV8MbQ4VecCodeBytes);
    } else if (!v8mb_oob) {
        const uint8_t* w13_n = is_v8mb
            ? (exp_base + kV8MbQ2W13Off + static_cast<size_t>(u_glob - kV8MbNeuronsQ4) * kSq2W13NeuronBytes)
            : (exp_base + kSq2W2ColNormExpertBytes + static_cast<size_t>(u_glob) * kSq2W13NeuronBytes);
        w1_u2   = reinterpret_cast<const uint2*>(w13_n);
        w1_sc_n = reinterpret_cast<const __half*>(w13_n + kSq2VecCodeBytes);
    }

    __half* const s_w1_b0 = reinterpret_cast<__half*>(s_w_raw);
    __half* const s_w1_b1 = s_w1_b0 + kBlk1OffHalfs;
    __half* const dst_b0  = s_w1_b0 + n_loc * kSq2WmmaSmemRowStride + half_b * 32;
    __half* const dst_b1  = s_w1_b1 + n_loc * kSq2WmmaSmemRowStride + half_b * 32;

    const __half* const warp_w_b0 = s_w1_b0 + (warp_id * kSq2WmmaTileN) * kSq2WmmaSmemRowStride;
    const __half* const warp_w_b1 = s_w1_b1 + (warp_id * kSq2WmmaTileN) * kSq2WmmaSmemRowStride;

    const int32_t lane_sub_b = lane >> 4;
    const int32_t lane_col4  = (lane & 15) * 4;
    const __half h_zero = __float2half(0.0f);
    Half4Pack zero4;
    zero4.h[0] = h_zero; zero4.h[1] = h_zero; zero4.h[2] = h_zero; zero4.h[3] = h_zero;

    for (int32_t p = p_beg; p < p_end; p += kSq2WmmaTileM) {
        const int32_t g_cnt = min(kSq2WmmaTileM, p_end - p);
        const float4* my_x4[4];
        #pragma unroll
        for (int idx = 0; idx < 4; ++idx) {
            const int32_t g = warp_id + idx * 4;
            const int32_t tok = (g < g_cnt) ? meta->grouped_tok[p + g] : 0;
            my_x4[idx] = reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(tok) * kLatentDim);
        }
        for (int32_t g = g_cnt + warp_id; g < kSq2WmmaTileM; g += 4) {
            *reinterpret_cast<Half4Pack*>(&s_a[lane_sub_b][g][lane_col4]) = zero4;
        }

        wmma::fragment<wmma::accumulator, kSq2WmmaTileM, kSq2WmmaTileN, kSq2WmmaTileK, float> frag_c;
        wmma::fill_fragment(frag_c, 0.0f);

        for (int32_t blk2 = 0; blk2 < kHadamardBlocksPerVec; blk2 += kSq2GateUpWmmaBlocksPerIter) {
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
            if (v8mb_oob) {
                zero_32half(dst_b0);
                zero_32half(dst_b1);
            } else if (v8mb_q4) {
                const __half2 h2_sc0 = __half2half2(w1_sc_n[blk2]);
                const __half2 h2_sc1 = __half2half2(w1_sc_n[blk2 + 1]);
                unpack_q4_32half_scaled_lut(w1_q4[static_cast<size_t>(blk2) * 2u + static_cast<size_t>(half_b)], h2_sc0, s_q4_pair_lut, dst_b0);
                unpack_q4_32half_scaled_lut(w1_q4[static_cast<size_t>(blk2 + 1) * 2u + static_cast<size_t>(half_b)], h2_sc1, s_q4_pair_lut, dst_b1);
            } else {
                {
                    const uint2 c0 = w1_u2[static_cast<size_t>(blk2) * 2u + static_cast<size_t>(half_b)];
                    const float sc0 = __half2float(w1_sc_n[blk2]);
                    const __half h_nh = __float2half(-1.5104176f * sc0);
                    const __half h_nl = __float2half(-0.4527800f * sc0);
                    const __half h_pl = __float2half( 0.4527800f * sc0);
                    const __half h_ph = __float2half( 1.5104176f * sc0);
                    const uint32_t m0 = c0.x ^ (c0.x >> 1);
                    const uint32_t m1 = c0.y ^ (c0.y >> 1);
                    unpack_sq2_8half< 0>(m0, c0.x, h_nh, h_nl, h_pl, h_ph, reinterpret_cast<Half8Pack*>(dst_b0 +  0));
                    unpack_sq2_8half<16>(m0, c0.x, h_nh, h_nl, h_pl, h_ph, reinterpret_cast<Half8Pack*>(dst_b0 +  8));
                    unpack_sq2_8half< 0>(m1, c0.y, h_nh, h_nl, h_pl, h_ph, reinterpret_cast<Half8Pack*>(dst_b0 + 16));
                    unpack_sq2_8half<16>(m1, c0.y, h_nh, h_nl, h_pl, h_ph, reinterpret_cast<Half8Pack*>(dst_b0 + 24));
                }
                {
                    const uint2 c1 = w1_u2[static_cast<size_t>(blk2 + 1) * 2u + static_cast<size_t>(half_b)];
                    const float sc1 = __half2float(w1_sc_n[blk2 + 1]);
                    const __half h_nh = __float2half(-1.5104176f * sc1);
                    const __half h_nl = __float2half(-0.4527800f * sc1);
                    const __half h_pl = __float2half( 0.4527800f * sc1);
                    const __half h_ph = __float2half( 1.5104176f * sc1);
                    const uint32_t m0 = c1.x ^ (c1.x >> 1);
                    const uint32_t m1 = c1.y ^ (c1.y >> 1);
                    unpack_sq2_8half< 0>(m0, c1.x, h_nh, h_nl, h_pl, h_ph, reinterpret_cast<Half8Pack*>(dst_b1 +  0));
                    unpack_sq2_8half<16>(m0, c1.x, h_nh, h_nl, h_pl, h_ph, reinterpret_cast<Half8Pack*>(dst_b1 +  8));
                    unpack_sq2_8half< 0>(m1, c1.y, h_nh, h_nl, h_pl, h_ph, reinterpret_cast<Half8Pack*>(dst_b1 + 16));
                    unpack_sq2_8half<16>(m1, c1.y, h_nh, h_nl, h_pl, h_ph, reinterpret_cast<Half8Pack*>(dst_b1 + 24));
                }
            }
            __syncthreads();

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

        float* const s_gate = reinterpret_cast<float*>(s_w_raw);
        wmma::store_matrix_sync(
            s_gate + warp_id * kSq2WmmaTileN, frag_c, static_cast<unsigned int>(kSq2SparseNeuronsPerCta),
            wmma::mem_row_major);
        __syncthreads();

        const int32_t row_half = tid >> 6;  // 0 or 1
        const int32_t u_col    = tid & 63;  // 0..63
        float local_max = 0.0f;
        for (int32_t g = row_half; g < g_cnt; g += 2) {
            const float g_val = s_gate[g * kSq2SparseNeuronsPerCta + u_col];
            const float sig_g = 1.0f / (1.0f + expf(-fminf(fmaxf(g_val, -40.0f), 40.0f)));
            const float g_act = (kSituBetaGate * tanhf(g_val * kSituInvBetaGate)) * sig_g;
            g_act_out[static_cast<size_t>(p + g) * kFfnNeurons + static_cast<size_t>(u_base + u_col)] = g_act;
            local_max = fmaxf(local_max, fabsf(g_act));
        }
        s_half_max[row_half][u_col] = local_max;
        __syncthreads();
        if (tid < kSq2SparseNeuronsPerCta) {
            const float tile_max = fmaxf(s_half_max[0][tid], s_half_max[1][tid]);
            s_max_abs[tid] = fmaxf(s_max_abs[tid], tile_max);
        }
        if (p + kSq2WmmaTileM < p_end) {
            __syncthreads();
        }
    }

    if (tid < kSq2SparseNeuronsPerCta) {
        const float cn = (is_v8mb && (u_base + tid >= kV8MbNeuronsTotal))
            ? 0.0f
            : __half2float(w2_col_norms[u_base + tid]);
        score_out[static_cast<size_t>(u_idx) * kFfnNeurons + static_cast<size_t>(u_base + tid)] =
            s_max_abs[tid] * cn;
    }
#else
    (void)sq2_slots;
    (void)x_rot;
    (void)meta;
    (void)g_act_out;
    (void)score_out;
#endif
}

__device__ __forceinline__ void rt_record_anomaly_row_stats(
    KimiNeuronAnomalyDevice* dev_stats,
    float row_max,
    float row_sum,
    float row_sq_sum,
    uint32_t row_active_cnt,
    float spike_thresh) {
    if (dev_stats == nullptr || row_sum <= 1e-12f || isnan(row_sum) || isinf(row_sum)) {
        return;
    }
    const float top1_ratio = row_max / row_sum;
    const float l2_norm = sqrtf(fmaxf(0.0f, row_sq_sum));
    const float active_frac = static_cast<float>(row_active_cnt) * (1.0f / static_cast<float>(kFfnNeurons));
    atomicMax(&dev_stats->max_top1_ratio_bits, __float_as_uint(top1_ratio));
    atomicMax(&dev_stats->max_l2_norm_bits, __float_as_uint(l2_norm));
    atomicMin(&dev_stats->min_active_frac_bits, __float_as_uint(active_frac));
    atomicAdd(&dev_stats->observed_rows, 1u);
    if (top1_ratio > spike_thresh) {
        atomicAdd(&dev_stats->spike_rows, 1u);
    }
    if (active_frac < 0.05f) {
        atomicAdd(&dev_stats->collapse_rows, 1u);
    }
}

// 1 行 (3,072 ニューロン) の活性スコアまたは Dense `act_sq2` から異常テレメトリを軽量集計するカーネル (Item 9)。
__global__ void rt_neuron_anomaly_scan_kernel(
    const float* __restrict__ rows_in,
    int32_t n_rows,
    KimiNeuronAnomalyDevice* __restrict__ dev_stats,
    float spike_thresh) {
    const int32_t row_idx = static_cast<int32_t>(blockIdx.x);
    if (row_idx >= n_rows || dev_stats == nullptr) return;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;
    const float* row = rows_in + static_cast<size_t>(row_idx) * kFfnNeurons;

    float l_max = 0.0f;
    float l_sum = 0.0f;
    float l_sq = 0.0f;
    uint32_t l_act = 0u;
    for (int32_t u = tid; u < kFfnNeurons; u += kSq2SparseSelectThreads) {
        const float v = fabsf(row[u]);
        if (v > 0.0f && !isnan(v)) {
            if (v > l_max) l_max = v;
            l_sum += v;
            l_sq += v * v;
            if (v > kNeuronAnomalyActiveEps) ++l_act;
        }
    }
    #pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
        const float om = __shfl_down_sync(0xFFFFFFFFu, l_max, off);
        if (om > l_max) l_max = om;
        l_sum += __shfl_down_sync(0xFFFFFFFFu, l_sum, off);
        l_sq += __shfl_down_sync(0xFFFFFFFFu, l_sq, off);
        l_act += __shfl_down_sync(0xFFFFFFFFu, l_act, off);
    }
    __shared__ float s_max[kSq2SparseSelectWarps];
    __shared__ float s_sum[kSq2SparseSelectWarps];
    __shared__ float s_sq[kSq2SparseSelectWarps];
    __shared__ uint32_t s_act[kSq2SparseSelectWarps];
    if (lane == 0) {
        s_max[warp_id] = l_max;
        s_sum[warp_id] = l_sum;
        s_sq[warp_id] = l_sq;
        s_act[warp_id] = l_act;
    }
    __syncthreads();
    if (tid == 0) {
        float bm = 0.0f, bs = 0.0f, bq = 0.0f;
        uint32_t ba = 0u;
        for (int32_t w = 0; w < kSq2SparseSelectWarps; ++w) {
            if (s_max[w] > bm) bm = s_max[w];
            bs += s_sum[w];
            bq += s_sq[w];
            ba += s_act[w];
        }
        rt_record_anomaly_row_stats(dev_stats, bm, bs, bq, ba, spike_thresh);
    }
}

// 1 ユニークエキスパートにつき 1 ブロック (256 threads) で上位 `m_sub` ニューロン ID を厳密昇順選出する。
// 昇順整列により Stage 3 (W3) および Stage 4 (W2) の L2 プリフェッチと決定的加算順序 (bit_diffs == 0) を両立する。
// `dev_stats != nullptr` 時は追加 DRAM 読込ゼロでニューロン活性異常テレメトリも同時集計する。
__global__ void rt_sq2_grouped_select_topm_neurons_kernel(
    const float* __restrict__ score_in,
    uint16_t* __restrict__ active_u_out,
    int32_t m_sub,
    KimiNeuronAnomalyDevice* __restrict__ dev_stats,
    float spike_thresh) {
    const int32_t u_idx = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    uint16_t* out_row = active_u_out + static_cast<size_t>(u_idx) * static_cast<size_t>(m_sub);
    const float* score_row = score_in + static_cast<size_t>(u_idx) * kFfnNeurons;
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;

    // 全ニューロン選出 (`m_sub >= kFfnNeurons`, Gate-1 厳密検証用) は恒等写像を O(1) 書出
    if (m_sub >= kFfnNeurons) {
        for (int32_t u = tid; u < kFfnNeurons; u += kSq2SparseSelectThreads) {
            out_row[u] = static_cast<uint16_t>(u);
        }
        return;
    }

    __shared__ uint32_t s_keys[kFfnNeurons];
    __shared__ uint32_t s_hist[kSq2SparseSelectWarps][256];
    __shared__ uint32_t s_warp_tot[kSq2SparseSelectWarps];
    __shared__ uint8_t  s_sel[kFfnNeurons];
    __shared__ uint32_t s_prefix, s_k_rem;
    __shared__ float    s_am[kSq2SparseSelectWarps];
    __shared__ float    s_as[kSq2SparseSelectWarps];
    __shared__ float    s_aq[kSq2SparseSelectWarps];
    __shared__ uint32_t s_ac[kSq2SparseSelectWarps];

    float l_max = 0.0f;
    float l_sum = 0.0f;
    float l_sq = 0.0f;
    uint32_t l_act = 0u;
    for (int32_t u = tid; u < kFfnNeurons; u += kSq2SparseSelectThreads) {
        const float v = score_row[u];
        const bool ok = (v > 0.0f && !isnan(v));
        s_keys[u] = ok ? __float_as_uint(v) : 0u;
        if (dev_stats != nullptr && ok) {
            if (v > l_max) l_max = v;
            l_sum += v;
            l_sq += v * v;
            if (v > kNeuronAnomalyActiveEps) ++l_act;
        }
    }
    if (dev_stats != nullptr) {
        #pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1) {
            const float om = __shfl_down_sync(0xFFFFFFFFu, l_max, off);
            if (om > l_max) l_max = om;
            l_sum += __shfl_down_sync(0xFFFFFFFFu, l_sum, off);
            l_sq += __shfl_down_sync(0xFFFFFFFFu, l_sq, off);
            l_act += __shfl_down_sync(0xFFFFFFFFu, l_act, off);
        }
        if (lane == 0) {
            s_am[warp_id] = l_max;
            s_as[warp_id] = l_sum;
            s_aq[warp_id] = l_sq;
            s_ac[warp_id] = l_act;
        }
    }
    if (tid == 0) {
        s_prefix = 0u;
        s_k_rem = static_cast<uint32_t>(m_sub);
    }
    __syncthreads();
    if (dev_stats != nullptr && tid == 0) {
        float bm = 0.0f, bs = 0.0f, bq = 0.0f;
        uint32_t ba = 0u;
        for (int32_t w = 0; w < kSq2SparseSelectWarps; ++w) {
            if (s_am[w] > bm) bm = s_am[w];
            bs += s_as[w];
            bq += s_aq[w];
            ba += s_ac[w];
        }
        rt_record_anomaly_row_stats(dev_stats, bm, bs, bq, ba, spike_thresh);
    }

    uint32_t prefix_mask = 0u;
    for (int32_t pass = 0; pass < 4; ++pass) {
        const int32_t shift = 24 - 8 * pass;
        #pragma unroll
        for (int32_t w = 0; w < kSq2SparseSelectWarps; ++w) {
            s_hist[w][tid] = 0u;
        }
        __syncthreads();
        const uint32_t cur_prefix = s_prefix;
        const uint32_t need = s_k_rem;
        for (int32_t u = tid; u < kFfnNeurons; u += kSq2SparseSelectThreads) {
            const uint32_t k = s_keys[u];
            if ((k & prefix_mask) == cur_prefix) {
                atomicAdd(&s_hist[warp_id][(k >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        const int32_t bin = 255 - tid;
        uint32_t c = 0u;
        #pragma unroll
        for (int32_t w = 0; w < kSq2SparseSelectWarps; ++w) {
            c += s_hist[w][bin];
        }
        uint32_t w_inc = c;
        #pragma unroll
        for (int32_t off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
            if (lane >= off) w_inc += up;
        }
        if (lane == 31) s_warp_tot[warp_id] = w_inc;
        __syncthreads();
        if (warp_id == 0) {
            uint32_t wt = (lane < kSq2SparseSelectWarps) ? s_warp_tot[lane] : 0u;
            #pragma unroll
            for (int32_t off = 1; off < kSq2SparseSelectWarps; off <<= 1) {
                const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                if (lane >= off) wt += up;
            }
            if (lane < kSq2SparseSelectWarps) s_warp_tot[lane] = wt;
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
    // 1) `s_keys[u] > thresh` を全スレッドでマーキングし総数 `s_gt_count` を集計
    uint32_t local_gt = 0u;
    for (int32_t u = tid; u < kFfnNeurons; u += kSq2SparseSelectThreads) {
        const uint8_t gt = (s_keys[u] > thresh) ? 1u : 0u;
        s_sel[u] = gt;
        local_gt += gt;
    }
    #pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
        local_gt += __shfl_down_sync(0xFFFFFFFFu, local_gt, off);
    }
    if (lane == 0) s_warp_tot[warp_id] = local_gt;
    __syncthreads();
    if (tid == 0) {
        uint32_t tot_gt = 0u;
        for (int32_t w = 0; w < kSq2SparseSelectWarps; ++w) tot_gt += s_warp_tot[w];
        // 同値境界 `s_keys[u] == thresh` は若いニューロン ID 優先でちょうど `m_sub - tot_gt` 件補完
        uint32_t rem_eq = (static_cast<uint32_t>(m_sub) > tot_gt) ? (static_cast<uint32_t>(m_sub) - tot_gt) : 0u;
        for (int32_t u = 0; u < kFfnNeurons && rem_eq > 0u; ++u) {
            if (s_keys[u] == thresh) {
                s_sel[u] = 1u;
                --rem_eq;
            }
        }
    }
    __syncthreads();

    // 2) 昇順 `__ballot_sync` スキャンで厳密昇順 `u_0 < u_1 < ... < u_{m_sub-1}` へ 1 パス詰め込み
    uint32_t out_base = 0u;
    for (int32_t u_blk = 0; u_blk < kFfnNeurons; u_blk += kSq2SparseSelectThreads) {
        const int32_t u = u_blk + tid;
        const bool sel = (s_sel[u] != 0u);
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, sel);
        const uint32_t w_cnt = static_cast<uint32_t>(__popc(mask));
        const uint32_t lane_off = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
        if (lane == 31) s_warp_tot[warp_id] = w_cnt;
        __syncthreads();
        if (warp_id == 0) {
            uint32_t wt = (lane < kSq2SparseSelectWarps) ? s_warp_tot[lane] : 0u;
            #pragma unroll
            for (int32_t off = 1; off < kSq2SparseSelectWarps; off <<= 1) {
                const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                if (lane >= off) wt += up;
            }
            if (lane < kSq2SparseSelectWarps) s_warp_tot[lane] = wt;
        }
        __syncthreads();
        if (sel) {
            const uint32_t idx = out_base + ((warp_id > 0) ? s_warp_tot[warp_id - 1] : 0u) + lane_off;
            if (idx < static_cast<uint32_t>(m_sub)) {
                out_row[idx] = static_cast<uint16_t>(u);
            }
        }
        out_base += s_warp_tot[kSq2SparseSelectWarps - 1];
        __syncthreads();
    }
}

__global__ KIMI_LAUNCH_BOUNDS(128, 4) void rt_sq2_grouped_sparse_w3_wmma_kernel(
    const uint8_t* __restrict__ sq2_slots,
    const float* __restrict__ x_rot,
    const Sq2GroupedDispatchMeta* __restrict__ meta,
    const uint16_t* __restrict__ active_u,
    const float* __restrict__ g_act_in,
    float* __restrict__ act_sparse_out,
    int32_t m_sub) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700)
    using namespace nvcuda;
    constexpr int32_t kBlkHalfs = kSq2SparseNeuronsPerCta * kSq2WmmaSmemRowStride;
    constexpr int32_t kBlk1OffHalfs = kBlkHalfs + kSq2WmmaBlk1BankShift;
    constexpr size_t  kSmemWBytes = static_cast<size_t>(kBlk1OffHalfs + kBlkHalfs) * sizeof(__half);

    __shared__ alignas(16) __half  s_a[kSq2GateUpWmmaBlocksPerIter][kSq2WmmaTileM][kSq2WmmaSmemRowStride];
    __shared__ alignas(16) uint8_t s_w_raw[kSmemWBytes];
    __shared__ uint16_t s_u[kSq2SparseNeuronsPerCta];
    __shared__ __half2 s_q4_pair_lut[256];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    init_q4_pair_lut_128t(tid, s_q4_pair_lut);
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t m_base = static_cast<int32_t>(blockIdx.x) * kSq2SparseNeuronsPerCta;
    const int32_t u_idx = static_cast<int32_t>(blockIdx.y);

    const int32_t p_beg = meta->exp_pair_off[u_idx];
    const int32_t p_end = meta->exp_pair_off[u_idx + 1];
    if (p_beg >= p_end) return;

    if (tid < kSq2SparseNeuronsPerCta) {
        s_u[tid] = active_u[static_cast<size_t>(u_idx) * static_cast<size_t>(m_sub) + static_cast<size_t>(m_base + tid)];
    }
    __syncthreads();

    const int32_t vram_slot = meta->exp_vram_slot[u_idx];
    const uint8_t* exp_base = sq2_slots + static_cast<size_t>(vram_slot) * kSq2ExpertStrideBytes;
    const bool is_v8mb = is_v8mb_slot_hdr(exp_base);

    const int32_t n_loc = tid >> 1;
    const int32_t half_b = tid & 1;
    const uint16_t u_orig = s_u[n_loc];
    const bool v8mb_q4 = is_v8mb && (static_cast<int32_t>(u_orig) < kV8MbNeuronsQ4);
    const bool v8mb_oob = is_v8mb && (static_cast<int32_t>(u_orig) >= kV8MbNeuronsTotal);
    const uint2*  w3_u2   = nullptr;
    const uint4*  w3_q4   = nullptr;
    const __half* w3_sc_n = nullptr;
    if (v8mb_q4) {
        const uint8_t* w13_n = exp_base + kV8MbQ4W13Off + static_cast<size_t>(u_orig) * kV8MbQ4W13NeuronBytes;
        w3_q4 = reinterpret_cast<const uint4*>(w13_n + kV8MbQ4VecTotalBytes);
        w3_sc_n = reinterpret_cast<const __half*>(w13_n + kV8MbQ4VecTotalBytes + kV8MbQ4VecCodeBytes);
    } else if (!v8mb_oob) {
        const uint8_t* w13_n = is_v8mb
            ? (exp_base + kV8MbQ2W13Off + static_cast<size_t>(u_orig - kV8MbNeuronsQ4) * kSq2W13NeuronBytes)
            : (exp_base + kSq2W2ColNormExpertBytes + static_cast<size_t>(u_orig) * kSq2W13NeuronBytes);
        w3_u2   = reinterpret_cast<const uint2*>(w13_n + kSq2VecTotalBytes);
        w3_sc_n = reinterpret_cast<const __half*>(w13_n + kSq2VecTotalBytes + kSq2VecCodeBytes);
    }

    __half* const s_w3_b0 = reinterpret_cast<__half*>(s_w_raw);
    __half* const s_w3_b1 = s_w3_b0 + kBlk1OffHalfs;
    __half* const dst_b0  = s_w3_b0 + n_loc * kSq2WmmaSmemRowStride + half_b * 32;
    __half* const dst_b1  = s_w3_b1 + n_loc * kSq2WmmaSmemRowStride + half_b * 32;

    const __half* const warp_w_b0 = s_w3_b0 + (warp_id * kSq2WmmaTileN) * kSq2WmmaSmemRowStride;
    const __half* const warp_w_b1 = s_w3_b1 + (warp_id * kSq2WmmaTileN) * kSq2WmmaSmemRowStride;

    const int32_t lane_sub_b = lane >> 4;
    const int32_t lane_col4  = (lane & 15) * 4;
    const __half h_zero = __float2half(0.0f);
    Half4Pack zero4;
    zero4.h[0] = h_zero; zero4.h[1] = h_zero; zero4.h[2] = h_zero; zero4.h[3] = h_zero;

    for (int32_t p = p_beg; p < p_end; p += kSq2WmmaTileM) {
        const int32_t g_cnt = min(kSq2WmmaTileM, p_end - p);
        const float4* my_x4[4];
        #pragma unroll
        for (int idx = 0; idx < 4; ++idx) {
            const int32_t g = warp_id + idx * 4;
            const int32_t tok = (g < g_cnt) ? meta->grouped_tok[p + g] : 0;
            my_x4[idx] = reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(tok) * kLatentDim);
        }
        for (int32_t g = g_cnt + warp_id; g < kSq2WmmaTileM; g += 4) {
            *reinterpret_cast<Half4Pack*>(&s_a[lane_sub_b][g][lane_col4]) = zero4;
        }

        wmma::fragment<wmma::accumulator, kSq2WmmaTileM, kSq2WmmaTileN, kSq2WmmaTileK, float> frag_c;
        wmma::fill_fragment(frag_c, 0.0f);

        for (int32_t blk2 = 0; blk2 < kHadamardBlocksPerVec; blk2 += kSq2GateUpWmmaBlocksPerIter) {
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
            if (v8mb_oob) {
                zero_32half(dst_b0);
                zero_32half(dst_b1);
            } else if (v8mb_q4) {
                const __half2 h2_sc0 = __half2half2(w3_sc_n[blk2]);
                const __half2 h2_sc1 = __half2half2(w3_sc_n[blk2 + 1]);
                unpack_q4_32half_scaled_lut(w3_q4[static_cast<size_t>(blk2) * 2u + static_cast<size_t>(half_b)], h2_sc0, s_q4_pair_lut, dst_b0);
                unpack_q4_32half_scaled_lut(w3_q4[static_cast<size_t>(blk2 + 1) * 2u + static_cast<size_t>(half_b)], h2_sc1, s_q4_pair_lut, dst_b1);
            } else {
                {
                    const uint2 c0 = w3_u2[static_cast<size_t>(blk2) * 2u + static_cast<size_t>(half_b)];
                    const float sc0 = __half2float(w3_sc_n[blk2]);
                    const __half h_nh = __float2half(-1.5104176f * sc0);
                    const __half h_nl = __float2half(-0.4527800f * sc0);
                    const __half h_pl = __float2half( 0.4527800f * sc0);
                    const __half h_ph = __float2half( 1.5104176f * sc0);
                    const uint32_t m0 = c0.x ^ (c0.x >> 1);
                    const uint32_t m1 = c0.y ^ (c0.y >> 1);
                    unpack_sq2_8half< 0>(m0, c0.x, h_nh, h_nl, h_pl, h_ph, reinterpret_cast<Half8Pack*>(dst_b0 +  0));
                    unpack_sq2_8half<16>(m0, c0.x, h_nh, h_nl, h_pl, h_ph, reinterpret_cast<Half8Pack*>(dst_b0 +  8));
                    unpack_sq2_8half< 0>(m1, c0.y, h_nh, h_nl, h_pl, h_ph, reinterpret_cast<Half8Pack*>(dst_b0 + 16));
                    unpack_sq2_8half<16>(m1, c0.y, h_nh, h_nl, h_pl, h_ph, reinterpret_cast<Half8Pack*>(dst_b0 + 24));
                }
                {
                    const uint2 c1 = w3_u2[static_cast<size_t>(blk2 + 1) * 2u + static_cast<size_t>(half_b)];
                    const float sc1 = __half2float(w3_sc_n[blk2 + 1]);
                    const __half h_nh = __float2half(-1.5104176f * sc1);
                    const __half h_nl = __float2half(-0.4527800f * sc1);
                    const __half h_pl = __float2half( 0.4527800f * sc1);
                    const __half h_ph = __float2half( 1.5104176f * sc1);
                    const uint32_t m0 = c1.x ^ (c1.x >> 1);
                    const uint32_t m1 = c1.y ^ (c1.y >> 1);
                    unpack_sq2_8half< 0>(m0, c1.x, h_nh, h_nl, h_pl, h_ph, reinterpret_cast<Half8Pack*>(dst_b1 +  0));
                    unpack_sq2_8half<16>(m0, c1.x, h_nh, h_nl, h_pl, h_ph, reinterpret_cast<Half8Pack*>(dst_b1 +  8));
                    unpack_sq2_8half< 0>(m1, c1.y, h_nh, h_nl, h_pl, h_ph, reinterpret_cast<Half8Pack*>(dst_b1 + 16));
                    unpack_sq2_8half<16>(m1, c1.y, h_nh, h_nl, h_pl, h_ph, reinterpret_cast<Half8Pack*>(dst_b1 + 24));
                }
            }
            __syncthreads();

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

        float* const s_up = reinterpret_cast<float*>(s_w_raw);
        wmma::store_matrix_sync(
            s_up + warp_id * kSq2WmmaTileN, frag_c, static_cast<unsigned int>(kSq2SparseNeuronsPerCta),
            wmma::mem_row_major);
        __syncthreads();

        const int32_t row_half = tid >> 6;
        const int32_t u_col    = tid & 63;
        const uint16_t u_sel   = s_u[u_col];
        for (int32_t g = row_half; g < g_cnt; g += 2) {
            const float g_act = g_act_in[static_cast<size_t>(p + g) * kFfnNeurons + static_cast<size_t>(u_sel)];
            const float u_raw = s_up[g * kSq2SparseNeuronsPerCta + u_col];
            const float u_act = kSituBetaUp * tanhf(u_raw * kSituInvBetaUp);
            act_sparse_out[static_cast<size_t>(p + g) * static_cast<size_t>(m_sub) + static_cast<size_t>(m_base + u_col)] =
                g_act * u_act;
        }
        if (p + kSq2WmmaTileM < p_end) {
            __syncthreads();
        }
    }
#else
    (void)sq2_slots;
    (void)x_rot;
    (void)meta;
    (void)active_u;
    (void)g_act_in;
    (void)act_sparse_out;
    (void)m_sub;
#endif
}

__global__ KIMI_LAUNCH_BOUNDS(128, 4) void rt_sq2_grouped_sparse_w2_wmma_fused_fwht_kernel(
    const uint8_t* __restrict__ sq2_slots,
    const float* __restrict__ act_sparse,
    const uint16_t* __restrict__ active_u,
    const Sq2GroupedDispatchMeta* __restrict__ meta,
    float* __restrict__ y_grouped_splits,
    int32_t m_sub,
    int32_t w2_nsplits) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700)
    using namespace nvcuda;
    constexpr size_t kSmemBBytes = static_cast<size_t>(kSq2W2WmmaTileNeurons * kSq2WmmaSmemRowStride) * sizeof(__half);

    __shared__ alignas(16) __half  s_a[kSq2WmmaTileM][kSq2WmmaSmemRowStride];
    __shared__ alignas(16) uint8_t s_b_raw[kSmemBBytes];
    __shared__ uint16_t s_u[kSq2W2WmmaTileNeurons];
    __shared__ __half2 s_q4_pair_lut[256];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    init_q4_pair_lut_128t(tid, s_q4_pair_lut);
    __syncthreads();
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t blk = static_cast<int32_t>(blockIdx.x);
    const int32_t u_idx = static_cast<int32_t>(blockIdx.y);
    const int32_t nsplit = static_cast<int32_t>(blockIdx.z);

    const int32_t p_beg = meta->exp_pair_off[u_idx];
    const int32_t p_end = meta->exp_pair_off[u_idx + 1];
    if (p_beg >= p_end) return;

    const int32_t m_per_split = m_sub / w2_nsplits;  // 呼び出し側で 64 の倍数を保証
    const int32_t m_beg = nsplit * m_per_split;
    const int32_t m_end = m_beg + m_per_split;

    const int32_t vram_slot = meta->exp_vram_slot[u_idx];
    const uint8_t* exp_base = sq2_slots + static_cast<size_t>(vram_slot) * kSq2ExpertStrideBytes;
    const bool is_v8mb = is_v8mb_slot_hdr(exp_base);
    const uint8_t* blk_base = exp_base + kSq2W2ColNormExpertBytes + kSq2W13ExpertBytes +
                              static_cast<size_t>(blk) * kSq2W2BlockStrideBytes;
    const uint2*  blk_codes_u2 = reinterpret_cast<const uint2*>(blk_base);
    const __half* blk_scales   = reinterpret_cast<const __half*>(blk_base + kSq2W2BlockCodesBytes);
    const uint8_t* q4_blk_base = exp_base + kV8MbQ4W2Off + static_cast<size_t>(blk) * kV8MbQ4W2BlockStrideBytes;
    const uint4*  q4_codes_u4  = reinterpret_cast<const uint4*>(q4_blk_base);
    const __half* q4_scales    = reinterpret_cast<const __half*>(q4_blk_base + kV8MbQ4W2BlockCodesBytes);
    const uint8_t* q2_blk_base = exp_base + kV8MbQ2W2Off + static_cast<size_t>(blk) * kV8MbQ2W2BlockStrideBytes;
    const uint2*  q2_codes_u2  = reinterpret_cast<const uint2*>(q2_blk_base);
    const __half* q2_scales    = reinterpret_cast<const __half*>(q2_blk_base + kV8MbQ2W2BlockCodesBytes);
    const uint16_t* exp_active_u = active_u + static_cast<size_t>(u_idx) * static_cast<size_t>(m_sub);

    __half* const s_b = reinterpret_cast<__half*>(s_b_raw);
    const int32_t u_loc = tid >> 1;    // 0..63
    const int32_t half_d = tid & 1;    // 0 or 1
    __half* const dst_b = s_b + u_loc * kSq2WmmaSmemRowStride + half_d * 32;

    const __half h_neg_hi = __float2half(-1.5104176f);
    const __half h_neg_lo = __float2half(-0.4527800f);
    const __half h_pos_lo = __float2half( 0.4527800f);
    const __half h_pos_hi = __float2half( 1.5104176f);
    const __half h_zero   = __float2half(0.0f);
    Half2Pack zero2;
    zero2.h[0] = h_zero; zero2.h[1] = h_zero;

    for (int32_t p = p_beg; p < p_end; p += kSq2WmmaTileM) {
        const int32_t g_cnt = min(kSq2WmmaTileM, p_end - p);
        const float* my_act[4];
        #pragma unroll
        for (int idx = 0; idx < 4; ++idx) {
            const int32_t g = warp_id + idx * 4;
            const int32_t eff_rank = p + ((g < g_cnt) ? g : 0);
            my_act[idx] = act_sparse + static_cast<size_t>(eff_rank) * static_cast<size_t>(m_sub);
        }

        for (int32_t g = g_cnt + warp_id; g < kSq2WmmaTileM; g += 4) {
            *reinterpret_cast<Half2Pack*>(&s_a[g][lane * 2]) = zero2;
        }

        wmma::fragment<wmma::accumulator, kSq2WmmaTileM, kSq2WmmaTileN, kSq2WmmaTileK, float> frag_c;
        wmma::fill_fragment(frag_c, 0.0f);

        for (int32_t m_base = m_beg; m_base < m_end; m_base += kSq2W2WmmaTileNeurons) {
            if (tid < kSq2W2WmmaTileNeurons) {
                s_u[tid] = exp_active_u[m_base + tid];
            }
            __syncthreads();

            // Phase 1A: 選出済み 64 ニューロンの W2 コードのみ取得 (V8MB 時は Q4/Q2 透過展開)
            const uint16_t u_orig = s_u[u_loc];
            if (!is_v8mb) {
                const uint2 code2 = blk_codes_u2[static_cast<size_t>(u_orig) * 2u + static_cast<size_t>(half_d)];
                const uint32_t m0 = code2.x ^ (code2.x >> 1);
                const uint32_t m1 = code2.y ^ (code2.y >> 1);
                unpack_sq2_8half< 0>(m0, code2.x, h_neg_hi, h_neg_lo, h_pos_lo, h_pos_hi, reinterpret_cast<Half8Pack*>(dst_b +  0));
                unpack_sq2_8half<16>(m0, code2.x, h_neg_hi, h_neg_lo, h_pos_lo, h_pos_hi, reinterpret_cast<Half8Pack*>(dst_b +  8));
                unpack_sq2_8half< 0>(m1, code2.y, h_neg_hi, h_neg_lo, h_pos_lo, h_pos_hi, reinterpret_cast<Half8Pack*>(dst_b + 16));
                unpack_sq2_8half<16>(m1, code2.y, h_neg_hi, h_neg_lo, h_pos_lo, h_pos_hi, reinterpret_cast<Half8Pack*>(dst_b + 24));
            } else if (static_cast<int32_t>(u_orig) < kV8MbNeuronsQ4) {
                const uint4 code4 = q4_codes_u4[static_cast<size_t>(u_orig) * 2u + static_cast<size_t>(half_d)];
                unpack_q4_32half_unscaled_lut(code4, s_q4_pair_lut, dst_b);
            } else if (static_cast<int32_t>(u_orig) < kV8MbNeuronsTotal) {
                const size_t i2 = static_cast<size_t>(u_orig) - static_cast<size_t>(kV8MbNeuronsQ4);
                const uint2 code2 = q2_codes_u2[i2 * 2u + static_cast<size_t>(half_d)];
                const uint32_t m0 = code2.x ^ (code2.x >> 1);
                const uint32_t m1 = code2.y ^ (code2.y >> 1);
                unpack_sq2_8half< 0>(m0, code2.x, h_neg_hi, h_neg_lo, h_pos_lo, h_pos_hi, reinterpret_cast<Half8Pack*>(dst_b +  0));
                unpack_sq2_8half<16>(m0, code2.x, h_neg_hi, h_neg_lo, h_pos_lo, h_pos_hi, reinterpret_cast<Half8Pack*>(dst_b +  8));
                unpack_sq2_8half< 0>(m1, code2.y, h_neg_hi, h_neg_lo, h_pos_lo, h_pos_hi, reinterpret_cast<Half8Pack*>(dst_b + 16));
                unpack_sq2_8half<16>(m1, code2.y, h_neg_hi, h_neg_lo, h_pos_lo, h_pos_hi, reinterpret_cast<Half8Pack*>(dst_b + 24));
            } else {
                zero_32half(dst_b);
            }

            // Phase 1B: 連続 `act_sparse` と対応するスケールを乗算して `s_a` へ格納
            const int32_t m_pair = lane * 2;
            const uint16_t u0 = s_u[m_pair + 0];
            const uint16_t u1 = s_u[m_pair + 1];
            float sc0 = 0.0f, sc1 = 0.0f;
            if (!is_v8mb) {
                sc0 = __half2float(blk_scales[u0]);
                sc1 = __half2float(blk_scales[u1]);
            } else {
                if (static_cast<int32_t>(u0) < kV8MbNeuronsQ4) sc0 = __half2float(q4_scales[u0]);
                else if (static_cast<int32_t>(u0) < kV8MbNeuronsTotal) sc0 = __half2float(q2_scales[u0 - kV8MbNeuronsQ4]);
                if (static_cast<int32_t>(u1) < kV8MbNeuronsQ4) sc1 = __half2float(q4_scales[u1]);
                else if (static_cast<int32_t>(u1) < kV8MbNeuronsTotal) sc1 = __half2float(q2_scales[u1 - kV8MbNeuronsQ4]);
            }
            #pragma unroll
            for (int idx = 0; idx < 4; ++idx) {
                const int32_t g = warp_id + idx * 4;
                if (g < g_cnt) {
                    const float2 a2 = *reinterpret_cast<const float2*>(my_act[idx] + m_base + m_pair);
                    Half2Pack hp;
                    hp.h[0] = __float2half(a2.x * sc0);
                    hp.h[1] = __float2half(a2.y * sc1);
                    *reinterpret_cast<Half2Pack*>(&s_a[g][m_pair]) = hp;
                }
            }
            __syncthreads();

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
    (void)act_sparse;
    (void)active_u;
    (void)meta;
    (void)y_grouped_splits;
    (void)m_sub;
    (void)w2_nsplits;
#endif
}
#endif  // KIMI_HAS_WMMA

// ============================================================================
// Selectable Full 4-bit Nested H64-SQ4 (全 3,072 ニューロン) レジスタ＋L2 畳み込みカーネル群
//   - Arm 1 (`max_group_size == 1` または非 WMMA GPU):
//       1) `rt_full_sq4_grouped_gate_up_regfold4_t1_kernel`:
//          1 warp が連続 4 ニューロンをレジスタ同時畳み込み + `s_x4` (15 KiB SMEM) を 8x 再利用 +
//          `s_q4_pair_f2[256]` (2 KiB SMEM) + `LDG.128` (`uint4`) で FP32 厳密一致 (`cos = 1.0000000`)。
//       2) `rt_full_sq4_grouped_w2_regfold_t1_kernel`:
//          256 スレッド全員で 128 ニューロン x 32 B (`4 KiB`) を 100% コアレス `LDG.128` 読込し、
//          ループ内 `__syncthreads()` ゼロで `acc[32]` へ直接累算後、決定的ワープ縮約＋融合 FWHT64。
//   - Arm 2 (`max_group_size >= 2`, sm_70+ Tensor Core):
//       1) `rt_full_sq4_grouped_gate_up_wmma_kernel`:
//          32 ニューロン x 16 トークンを FP16 WMMA (`16x16x16`) + FP32 累算で分岐ゼロ実行。
//       2) `rt_full_sq4_grouped_w2_wmma_fused_fwht_kernel`:
//          64 ニューロン x 16 トークンを FP16 WMMA + 4-warp 並列 FP32 FWHT64 + `route_w * 0.125f` 融合。
//   - 全経路で `atomicAdd` ゼロ・固定順縮約により `repeat_bit_diffs == 0` を保証。
// ============================================================================
__device__ __forceinline__ void accumulate_q4_u32_f2(
    uint32_t packed_word,
    float4 xa,
    float4 xb,
    const float2* __restrict__ s_q4_pair_f2,
    float& dot_acc) {
    const float2 q0 = s_q4_pair_f2[(packed_word >>  0) & 0xFFu];
    const float2 q1 = s_q4_pair_f2[(packed_word >>  8) & 0xFFu];
    const float2 q2 = s_q4_pair_f2[(packed_word >> 16) & 0xFFu];
    const float2 q3 = s_q4_pair_f2[(packed_word >> 24) & 0xFFu];
    dot_acc = fmaf(q0.x, xa.x, dot_acc);
    dot_acc = fmaf(q0.y, xa.y, dot_acc);
    dot_acc = fmaf(q1.x, xa.z, dot_acc);
    dot_acc = fmaf(q1.y, xa.w, dot_acc);
    dot_acc = fmaf(q2.x, xb.x, dot_acc);
    dot_acc = fmaf(q2.y, xb.y, dot_acc);
    dot_acc = fmaf(q3.x, xb.z, dot_acc);
    dot_acc = fmaf(q3.y, xb.w, dot_acc);
}

// Arm 1 Stage 1: Full-SQ4 4-ニューロン/warp レジスタ畳み込み Gate+Up (`dim3(96, n_uexp)`, 256 threads, SMEM 16.9 KiB)
__global__ KIMI_LAUNCH_BOUNDS(256, 3) void rt_full_sq4_grouped_gate_up_regfold4_t1_kernel(
    const uint8_t* __restrict__ full_sq4_slots,
    const float* __restrict__ x_rot,                 // [T, 3584] row-major (`rt_fwht64_input_kernel` 出力)
    const Sq2GroupedDispatchMeta* __restrict__ meta,
    float* __restrict__ act_grouped_out) {
    __shared__ float4 s_x4[kHadamardBlocksPerVec][kPaddedBlockFloat4s];
    __shared__ float2 s_q4_pair_f2[256];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    {
        const uint32_t b = static_cast<uint32_t>(tid);
        s_q4_pair_f2[b] = make_float2(
            c_nested_sq4_levels[b & 0xFu],
            c_nested_sq4_levels[(b >> 4) & 0xFu]);
    }

    const int32_t warp_id = tid >> 5;   // 0..7
    const int32_t lane = tid & 31;      // 0..31
    const int32_t u0 = static_cast<int32_t>(blockIdx.x) * kFullSq4T1NeuronsPerCta +
                       warp_id * kFullSq4T1NeuronsPerWarp;
    const int32_t u_idx = static_cast<int32_t>(blockIdx.y);

    const int32_t p_beg = meta->exp_pair_off[u_idx];
    const int32_t p_end = meta->exp_pair_off[u_idx + 1];
    if (p_beg >= p_end) return;

    const int32_t vram_slot = meta->exp_vram_slot[u_idx];
    const uint8_t* exp_base = full_sq4_slots + static_cast<size_t>(vram_slot) * kFullSq4ExpertStrideBytes;

    const uint4* w1_q4[kFullSq4T1NeuronsPerWarp];
    const __half* w1_sc[kFullSq4T1NeuronsPerWarp];
    const uint4* w3_q4[kFullSq4T1NeuronsPerWarp];
    const __half* w3_sc[kFullSq4T1NeuronsPerWarp];
    #pragma unroll
    for (int m = 0; m < kFullSq4T1NeuronsPerWarp; ++m) {
        const uint8_t* rec = exp_base + kFullSq4W13Off +
                             static_cast<size_t>(u0 + m) * kFullSq4W13NeuronBytes;
        w1_q4[m] = reinterpret_cast<const uint4*>(rec);
        w1_sc[m] = reinterpret_cast<const __half*>(rec + kFullSq4VecCodeBytes);
        w3_q4[m] = reinterpret_cast<const uint4*>(rec + kFullSq4VecTotalBytes);
        w3_sc[m] = reinterpret_cast<const __half*>(rec + kFullSq4VecTotalBytes + kFullSq4VecCodeBytes);
    }

    for (int32_t p = p_beg; p < p_end; ++p) {
        const int32_t tok = meta->grouped_tok[p];
        const float4* x4_src = reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(tok) * kLatentDim);
        for (int32_t i = tid; i < kLatentDim / 4; i += 256) {
            s_x4[i >> 4][i & 15] = x4_src[i];
        }
        __syncthreads();

        float sum_g[kFullSq4T1NeuronsPerWarp] = {0.0f, 0.0f, 0.0f, 0.0f};
        float sum_u[kFullSq4T1NeuronsPerWarp] = {0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int32_t blk = iter * 32 + lane;
            if (blk < kHadamardBlocksPerVec) {
                const float4* xb = s_x4[blk];
                float dot1[kFullSq4T1NeuronsPerWarp] = {0.0f, 0.0f, 0.0f, 0.0f};
                float dot3[kFullSq4T1NeuronsPerWarp] = {0.0f, 0.0f, 0.0f, 0.0f};

                // 32 要素ハーフごとに W1 (4 ニューロン) -> W3 (4 ニューロン) の順で 16 レジスタを再利用し
                // スピルゼロのまま `s_x4` を 4 ニューロン間で完全共有する。
                #pragma unroll
                for (int hb = 0; hb < 2; ++hb) {
                    const int32_t c_idx = blk * 2 + hb;
                    uint4 c1[kFullSq4T1NeuronsPerWarp];
                    #pragma unroll
                    for (int m = 0; m < kFullSq4T1NeuronsPerWarp; ++m) {
                        c1[m] = __ldg(w1_q4[m] + c_idx);
                    }
                    {
                        const float4 xa = xb[hb * 8 + 0], xb4 = xb[hb * 8 + 1];
                        #pragma unroll
                        for (int m = 0; m < kFullSq4T1NeuronsPerWarp; ++m) {
                            accumulate_q4_u32_f2(c1[m].x, xa, xb4, s_q4_pair_f2, dot1[m]);
                        }
                    }
                    {
                        const float4 xa = xb[hb * 8 + 2], xb4 = xb[hb * 8 + 3];
                        #pragma unroll
                        for (int m = 0; m < kFullSq4T1NeuronsPerWarp; ++m) {
                            accumulate_q4_u32_f2(c1[m].y, xa, xb4, s_q4_pair_f2, dot1[m]);
                        }
                    }
                    {
                        const float4 xa = xb[hb * 8 + 4], xb4 = xb[hb * 8 + 5];
                        #pragma unroll
                        for (int m = 0; m < kFullSq4T1NeuronsPerWarp; ++m) {
                            accumulate_q4_u32_f2(c1[m].z, xa, xb4, s_q4_pair_f2, dot1[m]);
                        }
                    }
                    {
                        const float4 xa = xb[hb * 8 + 6], xb4 = xb[hb * 8 + 7];
                        #pragma unroll
                        for (int m = 0; m < kFullSq4T1NeuronsPerWarp; ++m) {
                            accumulate_q4_u32_f2(c1[m].w, xa, xb4, s_q4_pair_f2, dot1[m]);
                        }
                    }

                    uint4 c3[kFullSq4T1NeuronsPerWarp];
                    #pragma unroll
                    for (int m = 0; m < kFullSq4T1NeuronsPerWarp; ++m) {
                        c3[m] = __ldg(w3_q4[m] + c_idx);
                    }
                    {
                        const float4 xa = xb[hb * 8 + 0], xb4 = xb[hb * 8 + 1];
                        #pragma unroll
                        for (int m = 0; m < kFullSq4T1NeuronsPerWarp; ++m) {
                            accumulate_q4_u32_f2(c3[m].x, xa, xb4, s_q4_pair_f2, dot3[m]);
                        }
                    }
                    {
                        const float4 xa = xb[hb * 8 + 2], xb4 = xb[hb * 8 + 3];
                        #pragma unroll
                        for (int m = 0; m < kFullSq4T1NeuronsPerWarp; ++m) {
                            accumulate_q4_u32_f2(c3[m].y, xa, xb4, s_q4_pair_f2, dot3[m]);
                        }
                    }
                    {
                        const float4 xa = xb[hb * 8 + 4], xb4 = xb[hb * 8 + 5];
                        #pragma unroll
                        for (int m = 0; m < kFullSq4T1NeuronsPerWarp; ++m) {
                            accumulate_q4_u32_f2(c3[m].z, xa, xb4, s_q4_pair_f2, dot3[m]);
                        }
                    }
                    {
                        const float4 xa = xb[hb * 8 + 6], xb4 = xb[hb * 8 + 7];
                        #pragma unroll
                        for (int m = 0; m < kFullSq4T1NeuronsPerWarp; ++m) {
                            accumulate_q4_u32_f2(c3[m].w, xa, xb4, s_q4_pair_f2, dot3[m]);
                        }
                    }
                }

                #pragma unroll
                for (int m = 0; m < kFullSq4T1NeuronsPerWarp; ++m) {
                    sum_g[m] = fmaf(dot1[m], __half2float(__ldg(w1_sc[m] + blk)), sum_g[m]);
                    sum_u[m] = fmaf(dot3[m], __half2float(__ldg(w3_sc[m] + blk)), sum_u[m]);
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < kFullSq4T1NeuronsPerWarp; ++m) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sum_g[m] += __shfl_down_sync(0xFFFFFFFFu, sum_g[m], off);
                sum_u[m] += __shfl_down_sync(0xFFFFFFFFu, sum_u[m], off);
            }
        }
        if (lane == 0) {
            const size_t row_off = static_cast<size_t>(p) * kFfnNeurons + static_cast<size_t>(u0);
            #pragma unroll
            for (int m = 0; m < kFullSq4T1NeuronsPerWarp; ++m) {
                act_grouped_out[row_off + static_cast<size_t>(m)] = eval_situ_glu(sum_g[m], sum_u[m]);
            }
        }
        if (p + 1 < p_end) {
            __syncthreads();
        }
    }
}

// Arm 1 Stage 2: Full-SQ4 W2 128-ニューロン連続 `LDG.128` + レジスタ `acc[32]` + 融合 FWHT64
// (`dim3(56, n_uexp, w2_nsplits)`, 256 threads, SMEM 4.0 KiB, ループ内バリア 0 回!)
__global__ KIMI_LAUNCH_BOUNDS(256, 3) void rt_full_sq4_grouped_w2_regfold_t1_kernel(
    const uint8_t* __restrict__ full_sq4_slots,
    const float* __restrict__ act_grouped,
    const Sq2GroupedDispatchMeta* __restrict__ meta,
    float* __restrict__ y_grouped_splits,
    int32_t w2_nsplits) {
    __shared__ float2 s_q4_pair_f2[256];
    __shared__ float  s_warp_sum[8][kHadamardBlockElems];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    {
        const uint32_t b = static_cast<uint32_t>(tid);
        s_q4_pair_f2[b] = make_float2(
            c_nested_sq4_levels[b & 0xFu],
            c_nested_sq4_levels[(b >> 4) & 0xFu]);
    }
    __syncthreads();

    const int32_t blk = static_cast<int32_t>(blockIdx.x);
    const int32_t u_idx = static_cast<int32_t>(blockIdx.y);
    const int32_t nsplit = static_cast<int32_t>(blockIdx.z);
    const int32_t p_beg = meta->exp_pair_off[u_idx];
    const int32_t p_end = meta->exp_pair_off[u_idx + 1];
    if (p_beg >= p_end) return;

    const int32_t neurons_per_split = kFfnNeurons / w2_nsplits;  // 3072 / 1536 / 768 (全て 128 の倍数)
    const int32_t u_beg = nsplit * neurons_per_split;
    const int32_t u_end = u_beg + neurons_per_split;

    const int32_t vram_slot = meta->exp_vram_slot[u_idx];
    const uint8_t* exp_base = full_sq4_slots + static_cast<size_t>(vram_slot) * kFullSq4ExpertStrideBytes;
    const uint8_t* blk_base = exp_base + kFullSq4W2Off + static_cast<size_t>(blk) * kFullSq4W2BlockStrideBytes;
    const uint4* blk_codes_u4 = reinterpret_cast<const uint4*>(blk_base);
    const __half* blk_scales = reinterpret_cast<const __half*>(blk_base + kFullSq4W2BlockCodesBytes);

    const int32_t warp_id = tid >> 5;   // 0..7
    const int32_t lane = tid & 31;      // 0..31
    const int32_t u_loc = tid >> 1;     // 0..127 (偶数 lane: dims 0..31, 奇数 lane: dims 32..63)

    for (int32_t p = p_beg; p < p_end; ++p) {
        const float* act_row = act_grouped + static_cast<size_t>(p) * kFfnNeurons;
        float acc[32];
        #pragma unroll
        for (int j = 0; j < 32; ++j) acc[j] = 0.0f;

        for (int32_t u_base = u_beg; u_base < u_end; u_base += kFullSq4T1W2TileNeurons) {
            const int32_t u = u_base + u_loc;
            const float a = act_row[u] * __half2float(__ldg(blk_scales + u));
            const uint4 code4 = __ldg(blk_codes_u4 + static_cast<size_t>(u_base) * 2u + static_cast<size_t>(tid));
            const uint32_t words[4] = {code4.x, code4.y, code4.z, code4.w};
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t pw = words[w];
                const float2 q0 = s_q4_pair_f2[(pw >>  0) & 0xFFu];
                const float2 q1 = s_q4_pair_f2[(pw >>  8) & 0xFFu];
                const float2 q2 = s_q4_pair_f2[(pw >> 16) & 0xFFu];
                const float2 q3 = s_q4_pair_f2[(pw >> 24) & 0xFFu];
                acc[w * 8 + 0] = fmaf(a, q0.x, acc[w * 8 + 0]);
                acc[w * 8 + 1] = fmaf(a, q0.y, acc[w * 8 + 1]);
                acc[w * 8 + 2] = fmaf(a, q1.x, acc[w * 8 + 2]);
                acc[w * 8 + 3] = fmaf(a, q1.y, acc[w * 8 + 3]);
                acc[w * 8 + 4] = fmaf(a, q2.x, acc[w * 8 + 4]);
                acc[w * 8 + 5] = fmaf(a, q2.y, acc[w * 8 + 5]);
                acc[w * 8 + 6] = fmaf(a, q3.x, acc[w * 8 + 6]);
                acc[w * 8 + 7] = fmaf(a, q3.y, acc[w * 8 + 7]);
            }
        }

        // 偶数レーン (16 本 -> dims 0..31) と奇数レーン (16 本 -> dims 32..63) を固定順ワープ縮約
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            float v = acc[j];
            v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
            if (lane < 2) {
                s_warp_sum[warp_id][lane * 32 + j] = v;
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
            const float scale = meta->grouped_rw[p] * 0.125f;
            const size_t row_idx = static_cast<size_t>(p) * static_cast<size_t>(w2_nsplits) +
                                   static_cast<size_t>(nsplit);
            const size_t out_base = row_idx * kLatentDim + static_cast<size_t>(blk) * kHadamardBlockElems;
            y_grouped_splits[out_base + static_cast<size_t>(tid)]      = (a + b) * scale;
            y_grouped_splits[out_base + static_cast<size_t>(tid + 32)] = (a - b) * scale;
        }
        if (p + 1 < p_end) {
            __syncthreads();
        }
    }
}

#if KIMI_HAS_WMMA
// Arm 2 Stage 1: Full-SQ4 32 ニューロン x 16 トークン L2-WMMA Gate+Up (分岐ゼロ・全 3,072 本 4-bit)
__global__ KIMI_LAUNCH_BOUNDS(128, 4) void rt_full_sq4_grouped_gate_up_wmma_kernel(
    const uint8_t* __restrict__ full_sq4_slots,
    const float* __restrict__ x_rot,
    const Sq2GroupedDispatchMeta* __restrict__ meta,
    float* __restrict__ act_grouped_out) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700)
    using namespace nvcuda;
    constexpr int32_t kBlkHalfs = kSq2GateUpWmmaNeuronsPerCta * kSq2WmmaSmemRowStride;
    constexpr int32_t kBlk1OffHalfs = kBlkHalfs + kSq2WmmaBlk1BankShift;
    constexpr int32_t kMatHalfs = kBlk1OffHalfs + kBlkHalfs;
    constexpr size_t  kSmemWBytes = static_cast<size_t>(2 * kMatHalfs) * sizeof(__half);

    __shared__ alignas(16) __half s_a[kSq2GateUpWmmaBlocksPerIter][kSq2WmmaTileM][kSq2WmmaSmemRowStride];
    __shared__ alignas(16) uint8_t s_w_raw[kSmemWBytes];
    __shared__ __half2 s_q4_pair_lut[256];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    init_q4_pair_lut_128t(tid, s_q4_pair_lut);
    __syncthreads();
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t u_base = static_cast<int32_t>(blockIdx.x) * kSq2GateUpWmmaNeuronsPerCta;
    const int32_t u_idx = static_cast<int32_t>(blockIdx.y);

    const int32_t p_beg = meta->exp_pair_off[u_idx];
    const int32_t p_end = meta->exp_pair_off[u_idx + 1];
    if (p_beg >= p_end) return;

    const int32_t vram_slot = meta->exp_vram_slot[u_idx];
    const uint8_t* exp_base = full_sq4_slots + static_cast<size_t>(vram_slot) * kFullSq4ExpertStrideBytes;

    const int32_t n_loc = tid >> 2;
    const int32_t t_in_n = tid & 3;
    const int32_t sub_b = t_in_n >> 1;
    const int32_t half_b = t_in_n & 1;
    const int32_t u_glob = u_base + n_loc;

    const uint8_t* w13_n = exp_base + kFullSq4W13Off + static_cast<size_t>(u_glob) * kFullSq4W13NeuronBytes;
    const uint4* w1_q4 = reinterpret_cast<const uint4*>(w13_n);
    const __half* w1_sc_n = reinterpret_cast<const __half*>(w13_n + kFullSq4VecCodeBytes);
    const uint4* w3_q4 = reinterpret_cast<const uint4*>(w13_n + kFullSq4VecTotalBytes);
    const __half* w3_sc_n = reinterpret_cast<const __half*>(w13_n + kFullSq4VecTotalBytes + kFullSq4VecCodeBytes);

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

    const int32_t lane_sub_b = lane >> 4;
    const int32_t lane_col4 = (lane & 15) * 4;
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
        for (int32_t g = g_cnt + warp_id; g < kSq2WmmaTileM; g += 4) {
            *reinterpret_cast<Half4Pack*>(&s_a[lane_sub_b][g][lane_col4]) = zero4;
        }

        wmma::fragment<wmma::accumulator, kSq2WmmaTileM, kSq2WmmaTileN, kSq2WmmaTileK, float> frag_c;
        wmma::fill_fragment(frag_c, 0.0f);

        for (int32_t blk2 = 0; blk2 < kHadamardBlocksPerVec; blk2 += kSq2GateUpWmmaBlocksPerIter) {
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

            const int32_t blk_cur = blk2 + sub_b;
            const size_t code_idx = static_cast<size_t>(blk_cur) * 2u + static_cast<size_t>(half_b);
            const __half2 h2_sc1 = __half2half2(__ldg(w1_sc_n + blk_cur));
            const __half2 h2_sc3 = __half2half2(__ldg(w3_sc_n + blk_cur));
            unpack_q4_32half_scaled_lut(__ldg(w1_q4 + code_idx), h2_sc1, s_q4_pair_lut, dst_w1);
            unpack_q4_32half_scaled_lut(__ldg(w3_q4 + code_idx), h2_sc3, s_q4_pair_lut, dst_w3);
            __syncthreads();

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

        float* const s_gate = reinterpret_cast<float*>(s_w_raw);
        float* const s_up = s_gate + (kSq2WmmaTileM * kSq2GateUpWmmaNeuronsPerCta);
        float* const warp_epi_dst = ((warp_id < 2) ? s_gate : s_up) + ((warp_id & 1) * kSq2WmmaTileN);
        wmma::store_matrix_sync(
            warp_epi_dst, frag_c, static_cast<unsigned int>(kSq2GateUpWmmaNeuronsPerCta), wmma::mem_row_major);
        __syncthreads();

        for (int32_t g = warp_id; g < g_cnt; g += 4) {
            const int32_t idx_smem = g * kSq2GateUpWmmaNeuronsPerCta + lane;
            act_grouped_out[static_cast<size_t>(p + g) * kFfnNeurons + static_cast<size_t>(u_base + lane)] =
                eval_situ_glu(s_gate[idx_smem], s_up[idx_smem]);
        }
        if (p + kSq2WmmaTileM < p_end) {
            __syncthreads();
        }
    }
#else
    (void)full_sq4_slots;
    (void)x_rot;
    (void)meta;
    (void)act_grouped_out;
#endif
}

// Arm 2 Stage 2: Full-SQ4 64 ニューロン x 16 トークン L2-WMMA W2 + 4-Warp FP32 FWHT64 (分岐ゼロ・全 3,072 本 4-bit)
__global__ KIMI_LAUNCH_BOUNDS(128, 4) void rt_full_sq4_grouped_w2_wmma_fused_fwht_kernel(
    const uint8_t* __restrict__ full_sq4_slots,
    const float* __restrict__ act_grouped,
    const Sq2GroupedDispatchMeta* __restrict__ meta,
    float* __restrict__ y_grouped_splits,
    int32_t w2_nsplits) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700)
    using namespace nvcuda;
    constexpr size_t kSmemBBytes = static_cast<size_t>(kSq2W2WmmaTileNeurons * kSq2WmmaSmemRowStride) * sizeof(__half);

    __shared__ alignas(16) __half s_a[kSq2WmmaTileM][kSq2WmmaSmemRowStride];
    __shared__ alignas(16) uint8_t s_b_raw[kSmemBBytes];
    __shared__ __half2 s_q4_pair_lut[256];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    init_q4_pair_lut_128t(tid, s_q4_pair_lut);
    __syncthreads();
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;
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
    const uint8_t* exp_base = full_sq4_slots + static_cast<size_t>(vram_slot) * kFullSq4ExpertStrideBytes;
    const uint8_t* q4_blk_base = exp_base + kFullSq4W2Off + static_cast<size_t>(blk) * kFullSq4W2BlockStrideBytes;
    const uint4* q4_codes_u4 = reinterpret_cast<const uint4*>(q4_blk_base);
    const __half* q4_scales = reinterpret_cast<const __half*>(q4_blk_base + kFullSq4W2BlockCodesBytes);

    __half* const s_b = reinterpret_cast<__half*>(s_b_raw);
    const int32_t u_loc = tid >> 1;
    const int32_t half_d = tid & 1;
    __half* const dst_b = s_b + u_loc * kSq2WmmaSmemRowStride + half_d * 32;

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
            const int32_t u_pair = u_base + lane * 2;
            const uint4 code4 = __ldg(q4_codes_u4 + static_cast<size_t>(u_base) * 2u + static_cast<size_t>(tid));
            unpack_q4_32half_unscaled_lut(code4, s_q4_pair_lut, dst_b);
            const float sc0 = __half2float(__ldg(q4_scales + u_pair + 0));
            const float sc1 = __half2float(__ldg(q4_scales + u_pair + 1));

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
    (void)full_sq4_slots;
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
        std::memset(layer_hot_bitmap_, 0, sizeof(layer_hot_bitmap_));
        hot_used_ = 0;
        scratch_cursor_ = 0;
        clock_hand_ = 0;
        use_clock_lru_ = (v69_env_int("KIMI_V69_CLOCK_LRU", 0) != 0);
        const int32_t env_ref = v69_env_int("KIMI_V69_CLOCK_MAX_REF", static_cast<int32_t>(kV69DefaultClockMaxRef));
        clock_max_ref_ = static_cast<uint8_t>(std::max<int32_t>(1, std::min<int32_t>(3, env_ref)));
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
        std::memset(layer_hot_bitmap_, 0, sizeof(layer_hot_bitmap_));
        hot_used_ = 0;
        scratch_cursor_ = 0;
        clock_hand_ = 0;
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
        if (hs.clock_ref < clock_max_ref_) ++hs.clock_ref;
        return slot;
    }

    // 非破壊ヒット確認 (Zero-OpenMP Async Hit Fanout の全 GPU 事前判定専用):
    // 頻度表やピン世代を一切変更せず、既に VRAM Hot Zone に常駐していればスロット番号、
    // 未常駐なら kInvalidSlot (-1) を返す。
    int32_t peek_hit_slot(uint64_t key) const {
        const auto it = key_to_slot_.find(key);
        return (it == key_to_slot_.end()) ? kInvalidSlot : it->second;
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

    // Pass 1 (読取専用ピン留め): Tier-3 一時検証向けに Hot Zone の頻度やエイジングを一切動かさず既存ヒットをピン留めする。
    int32_t lookup_hit_pinned_readonly(uint64_t key) {
        const auto it = key_to_slot_.find(key);
        if (it == key_to_slot_.end()) return kInvalidSlot;
        const int32_t slot = it->second;
        hot_slots_[static_cast<size_t>(slot)].pin_epoch = cur_epoch_;
        return slot;
    }

    // Pass 2 (Scratch-Tail 専用割当): Tier-3 高精度再検証の冷ミスを揮発 Scratch Tail へ限定し
    // 45 GiB Protected Hot Zone からホットエキスパートを 1 件も追い出さない。
    int32_t allocate_miss_scratch_only(uint64_t key) {
        if (cap_ <= 0) return kInvalidSlot;
        if (scratch_cursor_ < scratch_cap_) {
            return hot_cap_ + (scratch_cursor_++);
        }
        return allocate_miss_pinned(key, 0u);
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

        // v6.9 O(1) 2-bit 飽和 CLOCK-LRU モード: 2回目以降の再出現 (cur_freq >= 2) または 1回許可時に
        // O(hot_cap) 全走査を撤廃し CLOCK 針で O(1) 償却追い出しを行う。
        if (use_clock_lru_ && hot_cap_ > 0) {
            const int32_t min_admit = std::max<int32_t>(1, v69_env_int("KIMI_V69_CLOCK_MIN_ADMIT_FREQ", 2));
            if (static_cast<int32_t>(cur_freq) >= min_admit) {
                const int32_t victim = find_clock_eviction_victim(key);
                if (victim != kInvalidSlot) {
                    evict_and_install_hot(victim, key, cur_freq);
                    return victim;
                }
            }
            if (scratch_cursor_ < scratch_cap_) {
                return hot_cap_ + (scratch_cursor_++);
            }
            const int32_t victim = find_clock_eviction_victim(key);
            if (victim != kInvalidSlot) {
                evict_and_install_hot(victim, key, cur_freq);
                return victim;
            }
            return kInvalidSlot;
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
        const uint8_t* __restrict__ src = layer_hot_bitmap_[layer_idx];
        for (int32_t e = 0; e < kNumExpertsTotal; ++e) {
            out_bitmap_896[e] |= src[e];
        }
    }

private:
    struct HotSlot {
        uint64_t key = UINT64_MAX;
        uint64_t pin_epoch = 0u;
        uint64_t last_touch_seq = 0u;
        uint16_t freq = 0u;
        uint8_t  clock_ref = 0u;
        bool     occupied = false;
    };

    // O(1) 償却 2-bit 飽和 CLOCK 被害者選択 (ピン留め中の現バッチ枠は必ずスキップ)
    int32_t find_clock_eviction_victim(uint64_t incoming_key) {
        if (hot_cap_ <= 0) return kInvalidSlot;
        const uint32_t in_layer = key_layer_idx(incoming_key);
        const int32_t min_floor = effective_min_hot_per_layer();
        const int32_t max_steps = hot_cap_ * kV69ClockMaxSweepMult;
        int32_t fallback_unpinned = kInvalidSlot;
        for (int32_t step = 0; step < max_steps; ++step) {
            const int32_t s = clock_hand_;
            clock_hand_ = (clock_hand_ + 1 < hot_cap_) ? (clock_hand_ + 1) : 0;
            HotSlot& hs = hot_slots_[static_cast<size_t>(s)];
            if (hs.pin_epoch == cur_epoch_) continue;
            if (fallback_unpinned == kInvalidSlot) fallback_unpinned = s;
            const uint32_t v_layer = hs.occupied ? key_layer_idx(hs.key) : static_cast<uint32_t>(kNumLayersTotal);
            const bool floor_safe =
                (min_floor <= 0) || (!hs.occupied) || (v_layer == in_layer) ||
                (v_layer < static_cast<uint32_t>(kNumLayersTotal) &&
                 static_cast<int32_t>(layer_hot_count_[v_layer]) > min_floor);
            if (!floor_safe && step < hot_cap_ * 2) continue;
            if (hs.clock_ref == 0u) {
                return s;
            }
            --hs.clock_ref;
        }
        return fallback_unpinned;
    }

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
            const uint32_t old_exp = static_cast<uint32_t>(hs.key & 0xFFFFu);
            if (old_layer < static_cast<uint32_t>(kNumLayersTotal)) {
                if (layer_hot_count_[old_layer] > 0u) --layer_hot_count_[old_layer];
                if (old_exp < static_cast<uint32_t>(kNumExpertsTotal)) layer_hot_bitmap_[old_layer][old_exp] = 0u;
            }
            key_to_slot_.erase(hs.key);
        }
        const uint32_t new_layer = key_layer_idx(key);
        const uint32_t new_exp = static_cast<uint32_t>(key & 0xFFFFu);
        if (new_layer < static_cast<uint32_t>(kNumLayersTotal)) {
            ++layer_hot_count_[new_layer];
            if (new_exp < static_cast<uint32_t>(kNumExpertsTotal)) layer_hot_bitmap_[new_layer][new_exp] = 1u;
        }
        hs.key = key;
        hs.pin_epoch = cur_epoch_;
        hs.last_touch_seq = ++touch_seq_;
        hs.freq = cur_freq;
        hs.clock_ref = static_cast<uint8_t>(std::min<uint16_t>(clock_max_ref_, std::max<uint16_t>(1u, cur_freq)));
        hs.occupied = true;
        key_to_slot_.emplace(key, victim);
        min_hot_freq_hint_ = 0u;
    }

    int32_t cap_ = 0;
    int32_t hot_cap_ = 0;
    int32_t scratch_cap_ = 0;
    int32_t hot_used_ = 0;
    int32_t scratch_cursor_ = 0;
    int32_t clock_hand_ = 0;
    bool use_clock_lru_ = false;
    uint8_t clock_max_ref_ = kV69DefaultClockMaxRef;
    uint64_t cur_epoch_ = 1u;
    uint64_t touch_seq_ = 0u;
    uint16_t min_hot_freq_hint_ = 0u;
    uint64_t calls_since_aging_ = 0u;
    uint64_t lookups_since_aging_ = 0u;
    uint16_t layer_hot_count_[kNumLayersTotal] = {};
    uint8_t  layer_hot_bitmap_[kNumLayersTotal][kNumExpertsTotal] = {};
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
    // PCIe リンク幅 <= 2 レーン (例: Gen3 x1 の GPU 6) を起動時に自動検出し、
    // Async Hit Fanout の Phase A で最優先投入して DMA 遅延を他 GPU の起動時間へ隠蔽する。
    bool    narrow_pcie_link = false;
    int32_t max_slots = 128;  // ステージング容量 (8 GPU スリム時は 32 = 284 MiB pinned RAM/GPU)
    int32_t max_fine_records = kDefaultMaxFineRecords; // Fine ステージング容量 (8 GPU 時は 16,384 = 42 MiB/GPU)
    int32_t io_threads = 12;
    // GPU 確保後に必ず残すべき安全空き VRAM 下限 [bytes] (既定: sm_70=1 GiB, sm_86+=2 GiB; min_free_mib > 0 で上書可)
    size_t  min_free_after_alloc_bytes = kGpu4MinFreeAfterAllocBytes;
    // 非ブロッキング専用 CUDA ストリーム (他 GPU / Spine エンジンとのストリーム 0 直列化を防止し、
    // SQ2 チャンク pread || Async H2D DMA パイプラインを実行する)
    cudaStream_t stream = nullptr;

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
    Sq2FastH2DPack* h_fast_h2d_miss = nullptr;  // v6.9 非同期 Hit||Miss ミス側メタパック
    float* h_y_pinned = nullptr;
    bool   last_h_y_is_f16 = false;
    // v6.9 非同期 Hit||Miss 専用 H2D ストリーム＆完了イベント (所有権: KimiV7MoeRuntime)
    cudaStream_t miss_h2d_stream = nullptr;
    cudaEvent_t  miss_h2d_done_ev = nullptr;
    Sq2FastH2DPack* d_fast_h2d_miss = nullptr;
    float* d_y_miss = nullptr;
    bool async_hit_miss_enabled = false;
    uint64_t stat_v69_async_overlap_layers = 0u;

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

    // 状態駆動・引き算スパース SQ2 作業領域 (オプトイン遅延確保: 既定 0 = 従来 Dense 経路・追加 VRAM 0 B)
    // 所有権: KimiV7MoeRuntime が所有し kimi_v7_moe_destroy で解放。
    int32_t   sq2_active_neurons = 0;  // 0=従来 Dense, 64..3072 (64 倍数)=引き算スパース SQ2 活性ニューロン数
    int32_t   layer_sq2_active_neurons[kNumLayersTotal] = {};  // 0=global継承, -1=Dense強制, >0=層別 M_sub
    int32_t   sq2_scratch_only_miss = 0;  // 1=Tier-3 冷ミスを Scratch Tail のみへ逃がし Hot Zone 非汚染
    int32_t   rdma_fine_coalesce_max_gap = kDefaultRdmaFineCoalesceMaxGap;    // <=0 で非結合 (Gate-1 対照用)
    int32_t   rdma_fine_coalesce_max_span = kDefaultRdmaFineCoalesceMaxSpan;  // 最大結合スパン [neurons]
    int32_t   anomaly_monitor_enabled = 0;  // 1=GPU ニューロン異常テレメトリ集計有効 (Item 9)
    float     anomaly_spike_thresh = kDefaultNeuronSpikeThresh;
    KimiNeuronAnomalyDevice* d_anomaly_dev = nullptr;
    uint16_t* d_sparse_u = nullptr;    // [kMaxGroupedUniqueExps, kFfnNeurons] (1.5 MiB)
    float*    d_act_sparse = nullptr;  // [kMaxGroupedActivePairs, kFfnNeurons] (3.0 MiB)

    // Wave V8 (Items 7 & 8): ローカル非破壊 KISNV8MB Candidate-D ホットオーバーレイ (オプトイン)
    // 所有権: KimiV7MoeRuntime が所有し `close_v8mb_overlay()` / `kimi_v7_moe_destroy()` で FD 全解放。
    int32_t   v8mb_overlay_loaded = 0;
    int32_t   v8mb_layer_fds[kNumLayersTotal] = {};
    std::vector<int32_t> v8mb_exp_to_slot;  // [kNumLayersTotal * kNumExpertsTotal], -1=非収録
    int64_t   v8mb_loaded_experts = 0;
    int64_t   v8mb_runtime_loads = 0;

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

    // ---- Selectable Full 4-bit Nested H64-SQ4 (全 3,072 ニューロン) リファレンスモード (オプトイン、既定 OFF) ----
    // 所有権: KimiV7MoeRuntime が所有する。
    //   - `d_full_sq4_cache` は `free_expert_lru_buffers()` (および `kimi_v7_moe_destroy()`) で解放する。
    //   - `h_full_sq4_pinned` / `d_full_sq4_fallback` / `d_full_sq4_y_splits` は `kimi_v7_moe_destroy()` で解放する。
    // 同期不変条件:
    //   - `full_sq4_mode != 0` 時は `sq2_cache` 索引を Full-SQ4 スロット番号 (`0..sq2_cache_cap-1`) の管理に共用し、
    //     実ペイロードは `d_full_sq4_cache` (`17,547,264 B`/slot) へ格納する。
    //   - `h_full_sq4_pinned` (`kFullSq4PipeChunkExperts = 4` スロット = ~66.9 MiB) は次チャンク書込前に
    //     `cudaStreamSynchronize(rt->stream)` で H2D DMA 読込完了を必ず待機してから再利用する。
    int32_t  full_sq4_mode = 0;
    // Zero-Param 補正オートマトン v2 用オプトイン制御 (既定 0 = OFF):
    //   - `tier0_drop_mode != 0`: 末尾プローブ用 Tier-0 遮断 (追加 RAM 0 B)
    //   - `ondemand_full_sq4 != 0`: `d_sq2_cache` を一切解放・汚染せず `d_ondemand_full_sq4_buf` (8 slots = 133.9 MiB)
    //     上でビット厳密 Full-SQ4 ロスレス補正を実行する (`kimi_v7_moe_destroy()` で解放)。
    int32_t  tier0_drop_mode = 0;
    float    pm_cos = 1.0f;
    float    pm_sin = 0.0f;
    int32_t  probe_sub_ff = 0;
    int32_t  ondemand_full_sq4 = 0;
    int32_t  ondemand_full_sq4_start_layer = kFirstMoeLayerIdx;
    int32_t  ondemand_full_sq4_end_layer = kLastMoeLayerIdx;
    uint8_t* h_full_sq4_pinned = nullptr;        // [kFullSq4PipeChunkExperts, kFullSq4ExpertStrideBytes] (~66.9 MiB)
    uint8_t* d_full_sq4_cache = nullptr;         // [sq2_cache_cap, kFullSq4ExpertStrideBytes] (HBM2/GDDR6X VRAM LRU)
    uint8_t* d_full_sq4_fallback = nullptr;      // [max_slots, kFullSq4ExpertStrideBytes] (非 LRU 実行時のみ遅延確保)
    uint8_t* d_ondemand_full_sq4_buf = nullptr;  // [kOnDemandFullSq4BufSlots, kFullSq4ExpertStrideBytes] (133.9 MiB)
    float*   d_full_sq4_y_splits = nullptr;      // [kMaxGroupedActivePairs, kLatentDim] (256 x 3584 x 4 B = 3.5 MiB)

    // ---- Production NVFP4 6,048 B/neuron ユニットキャッシュ & ステージング領域 (オプトイン遅延確保) ----
    // 所有権: KimiV7MoeRuntime が所有し kimi_v7_moe_destroy で全解放。
    // 既定未確保 (0 B 追加 VRAM) で既存 SQ2/Fine パスの V100/3090 VRAM ヘッドルームを一切圧迫しない。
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
//   - 余剰 Host RAM (例: Orchestra 32-48 GiB = 3,600-5,400 experts) を全 GPU 共有の L2 ステージング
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

    // Full 4-bit Nested H64-SQ4 (`kFullSq4ExpertStrideBytes = 17,547,264 B`) 専用の独立プロセス共有 Host DRAM プール。
    // 通常 SQ2 (`9,295,872 B`) プールと完全分離することでバイト幅不整合とキー衝突を構造的に排除する。
    static HostDramSq2Cache& full_sq4_instance() {
        static HostDramSq2Cache g_full_sq4_instance;
        return g_full_sq4_instance;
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
//   - 離散 GPU (Orchestra V100 / RTX 3090 等, `is_integrated == 0`) では 1 バイトも動作変更しない。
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
    if (rt->d_full_sq4_cache) {
        cudaFree(rt->d_full_sq4_cache);
        rt->d_full_sq4_cache = nullptr;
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
    double* out_h2d_ms,
    cudaStream_t h2d_stream_override = nullptr) {
    cudaStream_t const h2d_st = (h2d_stream_override != nullptr) ? h2d_stream_override : rt->stream;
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
                            h2d_st);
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
                cudaStreamSynchronize(h2d_st);
                h2d_ms += (now_ms() - t_s0);
            }
            const int32_t w_end = std::min(n_items, w_beg + max_rdma_sq2);
            const int32_t chunk_n = w_end - w_beg;
            uint8_t* staging_base = rt->rdma_client->staging_ptr();
            const double t_i0 = now_ms();
            batch.clear();

            // Wave V8 (Items 7 & 8): ローカル V8MB Candidate-D オーバーレイを最優先で並列 pread し RDMA を完全回避
            std::vector<uint8_t> v8mb_hit(static_cast<size_t>(chunk_n), 0u);
            if (rt->v8mb_overlay_loaded != 0 && layer_idx >= 1 && layer_idx < kNumLayersTotal &&
                rt->v8mb_layer_fds[layer_idx] > 0) {
                const int fd_v8 = rt->v8mb_layer_fds[layer_idx];
                const int32_t* map_l = rt->v8mb_exp_to_slot.data() + static_cast<size_t>(layer_idx) * kNumExpertsTotal;
                int32_t v8_cnt = 0;
                #pragma omp parallel for num_threads(rt->io_threads) schedule(dynamic, 1) reduction(+:v8_cnt)
                for (int32_t k = 0; k < chunk_n; ++k) {
                    const int32_t eid = sq2_misses[w_beg + k].exp_id;
                    const int32_t v_slot = (eid >= 0 && eid < kNumExpertsTotal) ? map_l[eid] : -1;
                    if (v_slot < 0) continue;
                    const off_t v_off = static_cast<off_t>(
                        kV8MbFileHeaderBytes + static_cast<size_t>(v_slot) * kSq2ExpertStrideBytes);
                    uint8_t* dst_ptr = staging_base + static_cast<size_t>(k) * kSq2ExpertStrideBytes;
                    if (pread_exact(fd_v8, dst_ptr, kSq2ExpertStrideBytes, v_off)) {
                        v8mb_hit[static_cast<size_t>(k)] = 1u;
                        ++v8_cnt;
                    } else {
                        #pragma omp atomic write
                        io_err = 1;
                    }
                }
                rt->v8mb_runtime_loads += v8_cnt;
                if (io_err) {
                    io_ms += (now_ms() - t_i0);
                    break;
                }
            }

            if (use_dram) {
                std::vector<uint8_t> dram_hit(static_cast<size_t>(chunk_n), 0u);
                #pragma omp parallel for num_threads(rt->io_threads) schedule(static)
                for (int32_t k = 0; k < chunk_n; ++k) {
                    if (v8mb_hit[static_cast<size_t>(k)]) {
                        dram_hit[static_cast<size_t>(k)] = 1u;
                        continue;
                    }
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
                    if (v8mb_hit[static_cast<size_t>(i - w_beg)]) continue;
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
        const int fd_v8 = (rt->v8mb_overlay_loaded != 0 && layer_idx >= 1 && layer_idx < kNumLayersTotal &&
                           rt->v8mb_layer_fds[layer_idx] > 0)
                              ? rt->v8mb_layer_fds[layer_idx]
                              : -1;
        const int32_t* map_l = (fd_v8 > 0)
                                   ? (rt->v8mb_exp_to_slot.data() + static_cast<size_t>(layer_idx) * kNumExpertsTotal)
                                   : nullptr;
        int fd_sq2 = -1;
        if (!use_dram && fd_v8 < 0) {
            fd_sq2 = get_or_open_readonly_fd(rt, std::string(sq2_path));
            if (fd_sq2 < 0) {
                return -3;
            }
        }
        int32_t open_err = 0;
        for (int32_t w_beg = 0; w_beg < n_items; w_beg += rt->max_slots) {
            if (w_beg > 0) {
                const double t_s0 = now_ms();
                cudaStreamSynchronize(h2d_st);
                h2d_ms += (now_ms() - t_s0);
            }
            const int32_t w_end = std::min(n_items, w_beg + rt->max_slots);
            for (int32_t c_beg = w_beg; c_beg < w_end; c_beg += kSq2PipeChunkExperts) {
                const int32_t c_end = std::min(w_end, c_beg + kSq2PipeChunkExperts);
                const int32_t c_len = c_end - c_beg;
                const double t_i0 = now_ms();

                if (use_dram) {
                    // Wave V8 修正: Host DRAM 有効時 (`use_dram == true`) も KISNV8MB オーバーレイを優先適用する。
                    // V8MB スロットの DRAM キーへ `kDramCacheV8MbKeyFlag` (bit 63) を付与し、通常 SQ2 との衝突を防ぐ。
                    uint8_t dram_hit[kSq2PipeChunkExperts] = {};
                    int32_t chunk_v_slots[kSq2PipeChunkExperts];
                    int32_t v8_dram_hits = 0;
                    for (int32_t k = 0; k < c_len; ++k) {
                        const int32_t eid = sq2_misses[c_beg + k].exp_id;
                        chunk_v_slots[k] = (map_l != nullptr && eid >= 0 && eid < kNumExpertsTotal) ? map_l[eid] : -1;
                    }
                    #pragma omp parallel for num_threads(rt->io_threads) schedule(static) reduction(+:v8_dram_hits)
                    for (int32_t k = 0; k < c_len; ++k) {
                        const int32_t idx = c_beg + k;
                        const size_t stage_slot = static_cast<size_t>(idx - w_beg);
                        uint8_t* dst_ptr = rt->h_sq2_pinned + stage_slot * kSq2ExpertStrideBytes;
                        const uint64_t dkey = make_sq2_cache_key(layer_idx, sq2_misses[idx].exp_id) |
                                              ((chunk_v_slots[k] >= 0) ? kDramCacheV8MbKeyFlag : 0ULL);
                        if (dram_cache.lookup_copy(dkey, dst_ptr, kSq2ExpertStrideBytes)) {
                            dram_hit[k] = 1u;
                            if (chunk_v_slots[k] >= 0) {
                                ++v8_dram_hits;
                            }
                        }
                    }
                    rt->v8mb_runtime_loads += v8_dram_hits;

                    int32_t disk_misses[kSq2PipeChunkExperts];
                    int32_t disk_miss_v_slots[kSq2PipeChunkExperts];
                    int32_t n_disk_misses = 0;
                    bool need_plain_sq2_fd = false;
                    for (int32_t k = 0; k < c_len; ++k) {
                        if (!dram_hit[k]) {
                            disk_misses[n_disk_misses] = c_beg + k;
                            disk_miss_v_slots[n_disk_misses] = chunk_v_slots[k];
                            if (chunk_v_slots[k] < 0) {
                                need_plain_sq2_fd = true;
                            }
                            ++n_disk_misses;
                        }
                    }
                    if (n_disk_misses > 0) {
                        if (need_plain_sq2_fd && fd_sq2 < 0) {
                            fd_sq2 = get_or_open_readonly_fd(rt, std::string(sq2_path));
                            if (fd_sq2 < 0) {
                                io_ms += (now_ms() - t_i0);
                                open_err = 1;
                                break;
                            }
                        }
                        int32_t v8_disk_cnt = 0;
                        #pragma omp parallel for num_threads(rt->io_threads) schedule(dynamic, 1) reduction(+:v8_disk_cnt)
                        for (int32_t m = 0; m < n_disk_misses; ++m) {
                            const int32_t idx = disk_misses[m];
                            const int32_t eid = sq2_misses[idx].exp_id;
                            const int32_t v_slot = disk_miss_v_slots[m];
                            const size_t stage_slot = static_cast<size_t>(idx - w_beg);
                            uint8_t* dst_ptr = rt->h_sq2_pinned + stage_slot * kSq2ExpertStrideBytes;
                            if (v_slot >= 0) {
                                const off_t v_off = static_cast<off_t>(
                                    kV8MbFileHeaderBytes + static_cast<size_t>(v_slot) * kSq2ExpertStrideBytes);
                                if (!pread_exact(fd_v8, dst_ptr, kSq2ExpertStrideBytes, v_off)) {
                                    #pragma omp atomic write
                                    io_err = 1;
                                } else {
                                    ++v8_disk_cnt;
                                    advise_dontneed_slice(fd_v8, v_off, kSq2ExpertStrideBytes);
                                    if (insert_into_dram_on_miss) {
                                        const uint64_t dkey =
                                            make_sq2_cache_key(layer_idx, eid) | kDramCacheV8MbKeyFlag;
                                        (void)dram_cache.insert_copy(dkey, dst_ptr, kSq2ExpertStrideBytes);
                                    }
                                }
                            } else {
                                const off_t off = static_cast<off_t>(
                                    kHeaderBytes + static_cast<size_t>(eid) * kSq2ExpertStrideBytes);
                                if (!pread_exact(fd_sq2, dst_ptr, kSq2ExpertStrideBytes, off)) {
                                    #pragma omp atomic write
                                    io_err = 1;
                                } else {
                                    advise_dontneed_slice(fd_sq2, off, kSq2ExpertStrideBytes);
                                    if (insert_into_dram_on_miss) {
                                        const uint64_t dkey = make_sq2_cache_key(layer_idx, eid);
                                        (void)dram_cache.insert_copy(dkey, dst_ptr, kSq2ExpertStrideBytes);
                                    }
                                }
                            }
                        }
                        rt->v8mb_runtime_loads += v8_disk_cnt;
                    }
                } else {
                    if (fd_sq2 < 0) {
                        bool need_plain = false;
                        for (int32_t i = c_beg; i < c_end; ++i) {
                            const int32_t eid = sq2_misses[i].exp_id;
                            const int32_t v_slot =
                                (map_l != nullptr && eid >= 0 && eid < kNumExpertsTotal) ? map_l[eid] : -1;
                            if (v_slot < 0) {
                                need_plain = true;
                                break;
                            }
                        }
                        if (need_plain) {
                            fd_sq2 = get_or_open_readonly_fd(rt, std::string(sq2_path));
                            if (fd_sq2 < 0) {
                                io_ms += (now_ms() - t_i0);
                                open_err = 1;
                                break;
                            }
                        }
                    }
                    int32_t v8_cnt = 0;
                    #pragma omp parallel for num_threads(rt->io_threads) schedule(dynamic, 1) reduction(+:v8_cnt)
                    for (int32_t i = c_beg; i < c_end; ++i) {
                        const int32_t eid = sq2_misses[i].exp_id;
                        const size_t stage_slot = static_cast<size_t>(i - w_beg);
                        uint8_t* dst_ptr = rt->h_sq2_pinned + stage_slot * kSq2ExpertStrideBytes;
                        const int32_t v_slot = (map_l != nullptr && eid >= 0 && eid < kNumExpertsTotal) ? map_l[eid] : -1;
                        if (v_slot >= 0) {
                            const off_t v_off = static_cast<off_t>(
                                kV8MbFileHeaderBytes + static_cast<size_t>(v_slot) * kSq2ExpertStrideBytes);
                            if (pread_exact(fd_v8, dst_ptr, kSq2ExpertStrideBytes, v_off)) {
                                ++v8_cnt;
                                continue;
                            }
                            #pragma omp atomic write
                            io_err = 1;
                            continue;
                        }
                        const off_t off = static_cast<off_t>(
                            kHeaderBytes + static_cast<size_t>(eid) * kSq2ExpertStrideBytes);
                        if (!pread_exact(fd_sq2, dst_ptr, kSq2ExpertStrideBytes, off)) {
                            #pragma omp atomic write
                            io_err = 1;
                        }
                    }
                    rt->v8mb_runtime_loads += v8_cnt;
                }

                io_ms += (now_ms() - t_i0);
                if (io_err) break;
                submit_coalesced_h2d(rt->h_sq2_pinned, w_beg, c_beg, c_end);
            }
            if (open_err || io_err) break;
        }
        if (open_err) {
            cudaStreamSynchronize(h2d_st);
            if (out_io_ms) *out_io_ms = io_ms;
            if (out_h2d_ms) *out_h2d_ms = h2d_ms;
            return -3;
        }
    }

    if (io_err) {
        cudaStreamSynchronize(h2d_st);
        if (out_io_ms) *out_io_ms = io_ms;
        if (out_h2d_ms) *out_h2d_ms = h2d_ms;
        return -5;
    }

    if (sync_at_end) {
        const double t_s0 = now_ms();
        cudaStreamSynchronize(h2d_st);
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

// ============================================================================
// Selectable Full 4-bit Nested H64-SQ4 パック・転送・ステージングヘルパ群
//   - `layer_LL_h64sq2.bin` (上位 2-bit + scale) と `layer_LL_h64sq4_fine.bin` (下位 2-bit) を
//     256-エントリ `uint16_t` LUT で 100% 無損失インターリーブし、`kFullSq4ExpertStrideBytes (17,547,264 B)` へ統合。
// ============================================================================
struct FullSq4InterleaveLuts {
    uint16_t sq2_lut[256];
    uint16_t fine_lut[256];
};

static const FullSq4InterleaveLuts& get_full_sq4_interleave_luts() {
    static const FullSq4InterleaveLuts kLuts = []() {
        FullSq4InterleaveLuts luts{};
        for (uint32_t v = 0u; v < 256u; ++v) {
            const uint16_t e0 = static_cast<uint16_t>((v >> 0) & 3u);
            const uint16_t e1 = static_cast<uint16_t>((v >> 2) & 3u);
            const uint16_t e2 = static_cast<uint16_t>((v >> 4) & 3u);
            const uint16_t e3 = static_cast<uint16_t>((v >> 6) & 3u);
            const uint16_t fine_spread = static_cast<uint16_t>(
                (e0 << 0) | (e1 << 4) | (e2 << 8) | (e3 << 12));
            luts.fine_lut[v] = fine_spread;
            luts.sq2_lut[v] = static_cast<uint16_t>(fine_spread << 2);
        }
        return luts;
    }();
    return kLuts;
}

static inline void interleave_sq2_fine_bytes(
    const uint8_t* __restrict__ sq2_src,
    const uint8_t* __restrict__ fine_src,
    uint8_t* __restrict__ dst_q4,
    size_t n_src_bytes,
    const uint16_t* __restrict__ sq2_lut,
    const uint16_t* __restrict__ fine_lut) {
    size_t i = 0u;
#if defined(__AVX2__)
    // AVX2 1-cycle vpshufb nibble-spread bit-interleave (Zen2/Intel native, 64 B/iter, 0-bit diff vs scalar LUT).
    // For any 4-bit nibble n=(e1<<2)|e0: fine_lut[n]=(e1<<4)|e0, sq2_lut[n]=fine_lut[n]<<2.
    const __m256i lut_fine = _mm256_setr_epi8(
        0x00, 0x01, 0x02, 0x03, 0x10, 0x11, 0x12, 0x13,
        0x20, 0x21, 0x22, 0x23, 0x30, 0x31, 0x32, 0x33,
        0x00, 0x01, 0x02, 0x03, 0x10, 0x11, 0x12, 0x13,
        0x20, 0x21, 0x22, 0x23, 0x30, 0x31, 0x32, 0x33);
    const __m256i lut_sq2 = _mm256_slli_epi16(lut_fine, 2);
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    for (; i + 32u <= n_src_bytes; i += 32u) {
        const __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sq2_src + i));
        const __m256i f = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fine_src + i));
        const __m256i s_lo = _mm256_and_si256(s, mask_lo);
        const __m256i s_hi = _mm256_and_si256(_mm256_srli_epi16(s, 4), mask_lo);
        const __m256i f_lo = _mm256_and_si256(f, mask_lo);
        const __m256i f_hi = _mm256_and_si256(_mm256_srli_epi16(f, 4), mask_lo);
        const __m256i out_lo = _mm256_or_si256(_mm256_shuffle_epi8(lut_sq2, s_lo),
                                               _mm256_shuffle_epi8(lut_fine, f_lo));
        const __m256i out_hi = _mm256_or_si256(_mm256_shuffle_epi8(lut_sq2, s_hi),
                                               _mm256_shuffle_epi8(lut_fine, f_hi));
        const __m256i lo_lane = _mm256_unpacklo_epi8(out_lo, out_hi);
        const __m256i hi_lane = _mm256_unpackhi_epi8(out_lo, out_hi);
        const __m256i res0 = _mm256_permute2x128_si256(lo_lane, hi_lane, 0x20);
        const __m256i res1 = _mm256_permute2x128_si256(lo_lane, hi_lane, 0x31);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q4 + i * 2u), res0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q4 + i * 2u + 32u), res1);
    }
#endif
    uint16_t* __restrict__ dst_u16 = reinterpret_cast<uint16_t*>(dst_q4);
    for (; i < n_src_bytes; ++i) {
        dst_u16[i] = static_cast<uint16_t>(sq2_lut[sq2_src[i]] | fine_lut[fine_src[i]]);
    }
}

// `layer_LL_h64sq2.bin` パスから同一ディレクトリの `layer_LL_h64sq4_fine.bin` パスを導出する。
// `fine_path_opt` が非空ならそのまま採用し、空/NULL 時は末尾置換 -> `moe_dir` 補完の順で解決する。
static std::string derive_fine_path_from_sq2(
    KimiV7MoeRuntime* rt,
    const char* sq2_path,
    const char* fine_path_opt,
    int32_t layer_idx) {
    if (fine_path_opt != nullptr && fine_path_opt[0] != '\0') {
        return std::string(fine_path_opt);
    }
    if (sq2_path == nullptr || sq2_path[0] == '\0') {
        return std::string();
    }
    const std::string sp(sq2_path);
    static constexpr char kSq2Suffix[] = "h64sq2.bin";
    static constexpr size_t kSq2SuffixLen = sizeof(kSq2Suffix) - 1u;
    if (sp.size() >= kSq2SuffixLen &&
        sp.compare(sp.size() - kSq2SuffixLen, kSq2SuffixLen, kSq2Suffix) == 0) {
        return sp.substr(0, sp.size() - kSq2SuffixLen) + "h64sq4_fine.bin";
    }
    if (rt != nullptr && layer_idx >= 1 && layer_idx < kNumLayersTotal) {
        std::string dir_copy;
        {
            std::lock_guard<std::mutex> lk(rt->fd_mutex);
            dir_copy = rt->moe_dir;
        }
        if (!dir_copy.empty()) {
            return format_layer_pack_path(dir_copy, layer_idx, "h64sq4_fine.bin");
        }
    }
    return std::string();
}

// 1 エキスパート分の SQ2 (`9,295,872 B`) と Fine (`8,257,536 B`) を 100% 無損失で
// Full-SQ4 連続パック (`17,547,264 B` = 16.734 MiB) へ変換する。
static void pack_sq2_and_fine_to_full_sq4(
    const uint8_t* sq2_exp,
    const uint8_t* fine_exp,
    uint8_t* dst_full_sq4) {
    const FullSq4InterleaveLuts& luts = get_full_sq4_interleave_luts();
    const uint16_t* const sq2_lut = luts.sq2_lut;
    const uint16_t* const fine_lut = luts.fine_lut;

    // 1) W1 & W3 (ニューロン優先: [u][W1 1,792B + 112B, W3 1,792B + 112B])
    const uint8_t* const sq2_w13_base = sq2_exp + kSq2W2ColNormExpertBytes;
    uint8_t* const dst_w13_base = dst_full_sq4 + kFullSq4W13Off;
    for (int32_t u = 0; u < kFfnNeurons; ++u) {
        const uint8_t* const s_rec = sq2_w13_base + static_cast<size_t>(u) * kSq2W13NeuronBytes;
        const uint8_t* const f_rec = fine_exp + static_cast<size_t>(u) * kFineNeuronRecordBytes;
        uint8_t* const d_rec = dst_w13_base + static_cast<size_t>(u) * kFullSq4W13NeuronBytes;

        interleave_sq2_fine_bytes(s_rec, f_rec, d_rec, kSq2VecCodeBytes, sq2_lut, fine_lut);
        std::memcpy(d_rec + kFullSq4VecCodeBytes, s_rec + kSq2VecCodeBytes, kFullSq4VecScaleBytes);

        const uint8_t* const s_w3 = s_rec + kSq2VecTotalBytes;
        const uint8_t* const f_w3 = f_rec + kSq2VecCodeBytes;
        uint8_t* const d_w3 = d_rec + kFullSq4VecTotalBytes;
        interleave_sq2_fine_bytes(s_w3, f_w3, d_w3, kSq2VecCodeBytes, sq2_lut, fine_lut);
        std::memcpy(d_w3 + kFullSq4VecCodeBytes, s_w3 + kSq2VecCodeBytes, kFullSq4VecScaleBytes);
    }

    // 2) W2 (ブロック優先: [blk=0..55][u=0..3071][32 B] + [3072 x fp16 scale])
    const uint8_t* const sq2_w2_base = sq2_exp + kSq2W2ColNormExpertBytes + kSq2W13ExpertBytes;
    uint8_t* const dst_w2_base = dst_full_sq4 + kFullSq4W2Off;
    const uint8_t* const fine_w2_base = fine_exp + 2u * kSq2VecCodeBytes;
    for (int32_t blk = 0; blk < kHadamardBlocksPerVec; ++blk) {
        const uint8_t* const s_blk = sq2_w2_base + static_cast<size_t>(blk) * kSq2W2BlockStrideBytes;
        uint8_t* const d_blk = dst_w2_base + static_cast<size_t>(blk) * kFullSq4W2BlockStrideBytes;
        const size_t fine_blk_off = static_cast<size_t>(blk) * kSq2BlockCodeBytes;
        for (int32_t u = 0; u < kFfnNeurons; ++u) {
            const uint8_t* const s_u = s_blk + static_cast<size_t>(u) * kSq2BlockCodeBytes;
            const uint8_t* const f_u = fine_w2_base + static_cast<size_t>(u) * kFineNeuronRecordBytes + fine_blk_off;
            uint8_t* const d_u = d_blk + static_cast<size_t>(u) * kFullSq4BlockCodeBytes;
            interleave_sq2_fine_bytes(s_u, f_u, d_u, kSq2BlockCodeBytes, sq2_lut, fine_lut);
        }
        std::memcpy(d_blk + kFullSq4W2BlockCodesBytes, s_blk + kSq2W2BlockCodesBytes, kFullSq4W2BlockScalesBytes);
    }
}

// Full-SQ4 専用のホストピン留めステージング (`4 x 16.734 MiB = ~66.9 MiB`) と
// 256-行デバイス出力分割領域 (`d_full_sq4_y_splits`, 3.5 MiB) を遅延確保する。
// 所有権: KimiV7MoeRuntime が所有し `kimi_v7_moe_destroy()` で解放する。
static int32_t ensure_full_sq4_staging_buffers(KimiV7MoeRuntime* rt) {
    if (!rt) return -1;
    cudaSetDevice(rt->gpu_idx);
    if (rt->h_full_sq4_pinned == nullptr) {
        const size_t stage_bytes =
            static_cast<size_t>(kFullSq4PipeChunkExperts) * kFullSq4ExpertStrideBytes;
        if (cudaMallocHost(&rt->h_full_sq4_pinned, stage_bytes) != cudaSuccess) {
            std::fprintf(stderr,
                         "[V7-FULLSQ4] GPU %d cudaMallocHost failed for h_full_sq4_pinned (%.2f MiB)\n",
                         rt->gpu_idx, stage_bytes / (1024.0 * 1024.0));
            return -4;
        }
    }
    if (rt->d_full_sq4_y_splits == nullptr) {
        if (cudaMalloc(&rt->d_full_sq4_y_splits, kFullSq4YSplitsBytes) != cudaSuccess) {
            std::fprintf(stderr,
                         "[V7-FULLSQ4] GPU %d cudaMalloc failed for d_full_sq4_y_splits (%.2f MiB)\n",
                         rt->gpu_idx, kFullSq4YSplitsBytes / (1024.0 * 1024.0));
            return -4;
        }
    }
    return 0;
}

// Full-SQ4 ミスエントリ群を Host DRAM Full-SQ4 キャッシュ -> (SQ2+Fine 並列 pread + 無損失パック) ->
// 結合 Async H2D の順で VRAM (`dst_vram_base`) へ転送する。
// 失敗条件: RDMA 接続中は未対応のため `-5` を返す。`sq2` open 失敗 `-3`, `fine` open 失敗 `-4`, pread 失敗 `-5`, CUDA 失敗 `-8`。
static int32_t fetch_full_sq4_entries_to_vram(
    KimiV7MoeRuntime* rt,
    const char* sq2_path,
    const char* fine_path_opt,
    int32_t layer_idx,
    const Sq2TransferItem* items,
    int32_t n_items,
    uint8_t* dst_vram_base,
    bool sync_at_end,
    bool insert_into_dram_on_miss,
    double* out_io_ms,
    double* out_h2d_ms,
    cudaStream_t h2d_stream_override = nullptr) {
    cudaStream_t const h2d_st = (h2d_stream_override != nullptr) ? h2d_stream_override : rt->stream;
    if (out_io_ms) *out_io_ms = 0.0;
    if (out_h2d_ms) *out_h2d_ms = 0.0;
    if (n_items <= 0) return 0;
    if (!rt || !sq2_path || !items || !dst_vram_base) return -1;

    const bool use_rdma = (rt->rdma_client != nullptr && rt->rdma_client->is_connected());
    if (use_rdma) {
        std::fprintf(stderr, "[V7-FULLSQ4] GPU %d RDMA transport is not supported in Full-SQ4 mode\n", rt->gpu_idx);
        return -5;
    }

    if (ensure_full_sq4_staging_buffers(rt) != 0) {
        return -8;
    }

    HostDramSq2Cache& full_dram = HostDramSq2Cache::full_sq4_instance();
    const bool use_dram = (full_dram.enabled() && layer_idx >= 1 && layer_idx < kNumLayersTotal);

    int fd_sq2 = -1;
    int fd_fine = -1;
    double io_ms = 0.0;
    double h2d_ms = 0.0;
    int32_t err_code = 0;

    for (int32_t c_beg = 0; c_beg < n_items; c_beg += kFullSq4PipeChunkExperts) {
        if (c_beg > 0) {
            // 直前チャンクの非同期 H2D DMA が `rt->h_full_sq4_pinned` を読み終えるまで待機してから上書きする
            const double t_s0 = now_ms();
            cudaStreamSynchronize(h2d_st);
            h2d_ms += (now_ms() - t_s0);
        }
        const int32_t c_end = std::min(n_items, c_beg + kFullSq4PipeChunkExperts);
        const int32_t c_len = c_end - c_beg;
        const double t_i0 = now_ms();

        uint8_t dram_hit[kFullSq4PipeChunkExperts] = {};
        if (use_dram) {
            const int32_t n_lut_thr = std::min<int32_t>(rt->io_threads, c_len);
            #pragma omp parallel for num_threads(n_lut_thr) schedule(static) if (n_lut_thr > 1)
            for (int32_t k = 0; k < c_len; ++k) {
                const int32_t idx = c_beg + k;
                uint8_t* dst_ptr = rt->h_full_sq4_pinned + static_cast<size_t>(k) * kFullSq4ExpertStrideBytes;
                const uint64_t dkey = make_sq2_cache_key(layer_idx, items[idx].exp_id);
                if (full_dram.lookup_copy(dkey, dst_ptr, kFullSq4ExpertStrideBytes)) {
                    dram_hit[k] = 1u;
                }
            }
        }

        int32_t disk_miss_k[kFullSq4PipeChunkExperts];
        int32_t n_disk_misses = 0;
        for (int32_t k = 0; k < c_len; ++k) {
            if (!dram_hit[k]) {
                disk_miss_k[n_disk_misses++] = k;
            }
        }

        if (n_disk_misses > 0) {
            if (fd_sq2 < 0) {
                fd_sq2 = get_or_open_readonly_fd(rt, std::string(sq2_path));
                if (fd_sq2 < 0) {
                    io_ms += (now_ms() - t_i0);
                    err_code = -3;
                    break;
                }
            }
            if (fd_fine < 0) {
                const std::string resolved_fine = derive_fine_path_from_sq2(rt, sq2_path, fine_path_opt, layer_idx);
                if (resolved_fine.empty()) {
                    io_ms += (now_ms() - t_i0);
                    err_code = -4;
                    break;
                }
                fd_fine = get_or_open_readonly_fd(rt, resolved_fine);
                if (fd_fine < 0) {
                    io_ms += (now_ms() - t_i0);
                    err_code = -4;
                    break;
                }
            }

            int io_err = 0;
            const int32_t n_io_thr = std::min<int32_t>(rt->io_threads, n_disk_misses);
            #pragma omp parallel num_threads(n_io_thr) if (n_io_thr > 1)
            {
                static thread_local std::vector<uint8_t> sq2_buf(kSq2ExpertStrideBytes);
                static thread_local std::vector<uint8_t> fine_buf(kFineExpertStrideBytes);
                #pragma omp for schedule(dynamic, 1)
                for (int32_t m = 0; m < n_disk_misses; ++m) {
                    const int32_t k = disk_miss_k[m];
                    const int32_t idx = c_beg + k;
                    const int32_t eid = items[idx].exp_id;
                    const off_t sq2_off = static_cast<off_t>(
                        kHeaderBytes + static_cast<size_t>(eid) * kSq2ExpertStrideBytes);
                    const off_t fine_off = static_cast<off_t>(
                        kHeaderBytes + static_cast<size_t>(eid) * kFineExpertStrideBytes);
                    if (!pread_exact(fd_sq2, sq2_buf.data(), kSq2ExpertStrideBytes, sq2_off) ||
                        !pread_exact(fd_fine, fine_buf.data(), kFineExpertStrideBytes, fine_off)) {
                        #pragma omp atomic write
                        io_err = 1;
                        continue;
                    }
                    if (use_dram) {
                        advise_dontneed_slice(fd_sq2, sq2_off, kSq2ExpertStrideBytes);
                        advise_dontneed_slice(fd_fine, fine_off, kFineExpertStrideBytes);
                    }
                    uint8_t* dst_ptr = rt->h_full_sq4_pinned + static_cast<size_t>(k) * kFullSq4ExpertStrideBytes;
                    pack_sq2_and_fine_to_full_sq4(sq2_buf.data(), fine_buf.data(), dst_ptr);
                    if (use_dram && insert_into_dram_on_miss) {
                        const uint64_t dkey = make_sq2_cache_key(layer_idx, eid);
                        (void)full_dram.insert_copy(dkey, dst_ptr, kFullSq4ExpertStrideBytes);
                    }
                }
            }
            if (io_err != 0) {
                io_ms += (now_ms() - t_i0);
                err_code = -5;
                break;
            }
        }
        io_ms += (now_ms() - t_i0);

        const double t_h0 = now_ms();
        for (int32_t i = c_beg; i < c_end; ) {
            int32_t j = i + 1;
            while (j < c_end && items[j].vram_slot == items[j - 1].vram_slot + 1) {
                ++j;
            }
            const size_t dst_off = static_cast<size_t>(items[i].vram_slot) * kFullSq4ExpertStrideBytes;
            const size_t src_off = static_cast<size_t>(i - c_beg) * kFullSq4ExpertStrideBytes;
            const size_t copy_bytes = static_cast<size_t>(j - i) * kFullSq4ExpertStrideBytes;
            cudaMemcpyAsync(dst_vram_base + dst_off,
                            rt->h_full_sq4_pinned + src_off,
                            copy_bytes,
                            cudaMemcpyHostToDevice,
                            h2d_st);
            i = j;
        }
        h2d_ms += (now_ms() - t_h0);
    }

    if (err_code != 0) {
        cudaStreamSynchronize(h2d_st);
        if (out_io_ms) *out_io_ms = io_ms;
        if (out_h2d_ms) *out_h2d_ms = h2d_ms;
        return err_code;
    }

    if (sync_at_end) {
        const double t_s0 = now_ms();
        cudaStreamSynchronize(h2d_st);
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
// 安全空き VRAM 下限 (`min_free_mib`, 0 時は既定 Air-VL 保護フロア) を個別に制御する。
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

    // GPU アーキテクチャ別の既定安全空き VRAM 下限 (sm_70 V100: >= 1.0 GiB, sm_86+: >= 2.0 GiB)
    // 専用 8x V100 等で `min_free_mib > 0` が明示された場合は指定下限を採用する。
    cudaDeviceProp dev_prop{};
    size_t default_min_free_bytes = kGpu4MinFreeAfterAllocBytes;
    if (cudaGetDeviceProperties(&dev_prop, gpu_idx) == cudaSuccess) {
        rt->sm_major = dev_prop.major;
        rt->sm_minor = dev_prop.minor;
        if (dev_prop.major == 7) {
            default_min_free_bytes = kV100MinFreeAfterAllocBytes;
        }
        // Linux sysfs から PCIe 現行リンク幅を 1 回だけ確認 (失敗時は通常幅扱い)
        constexpr int32_t kNarrowPcieLinkMaxLanes = 2;
        char bdf_path[128];
        std::snprintf(bdf_path, sizeof(bdf_path),
                      "/sys/bus/pci/devices/%04x:%02x:%02x.0/current_link_width",
                      dev_prop.pciDomainID, dev_prop.pciBusID, dev_prop.pciDeviceID);
        if (FILE* fp_lw = std::fopen(bdf_path, "r")) {
            int link_width = 0;
            if (std::fscanf(fp_lw, "%d", &link_width) == 1 && link_width > 0 &&
                link_width <= kNarrowPcieLinkMaxLanes) {
                rt->narrow_pcie_link = true;
            }
            std::fclose(fp_lw);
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

    rt->async_hit_miss_enabled = (v69_env_int("KIMI_V69_ASYNC_HIT_MISS", 0) != 0);
    if (cudaStreamCreateWithFlags(&rt->stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&rt->miss_h2d_stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&rt->miss_h2d_done_ev, cudaEventDisableTiming) != cudaSuccess ||
        cudaMallocHost(&rt->h_fast_h2d_miss, sizeof(Sq2FastH2DPack)) != cudaSuccess ||
        cudaMalloc(&rt->d_fast_h2d_miss, sizeof(Sq2FastH2DPack)) != cudaSuccess ||
        cudaMalloc(&rt->d_y_miss, static_cast<size_t>(kMaxRuntimeTokens) * kLatentDim * sizeof(float)) != cudaSuccess ||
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
        // 256 ペア (T<=16 * K<=16) まで grouped SQ2 および 2/4-split W2 を崖なしで維持 (+1.75 MiB/GPU)
        cudaMalloc(&rt->d_y_splits, static_cast<size_t>(kMaxGroupedActivePairs) * kLatentDim * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&rt->d_y, static_cast<size_t>(kMaxRuntimeTokens) * kLatentDim * sizeof(float)) != cudaSuccess) {
        std::fprintf(stderr, "[V7-RT] cudaMalloc / cudaMallocHost failed\n");
        kimi_v7_moe_destroy(static_cast<void*>(rt));
        return nullptr;
    }
    rt->evict_worker = std::thread(evict_worker_loop, rt);
    return static_cast<void*>(rt);
}

// 100% 後方互換ラッパ (既定 Fine 65,536 レコード・既定 Air-VL 安全空き VRAM フロアを使用)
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
    if (rt->stream) cudaStreamDestroy(rt->stream);
    if (rt->miss_h2d_stream) cudaStreamDestroy(rt->miss_h2d_stream);
    if (rt->miss_h2d_done_ev) cudaEventDestroy(rt->miss_h2d_done_ev);
    if (rt->h_fast_h2d_miss) cudaFreeHost(rt->h_fast_h2d_miss);
    if (rt->d_fast_h2d_miss) cudaFree(rt->d_fast_h2d_miss);
    if (rt->d_y_miss) cudaFree(rt->d_y_miss);
    if (rt->h_sq2_pinned) cudaFreeHost(rt->h_sq2_pinned);
    if (rt->h_fine_pinned) cudaFreeHost(rt->h_fine_pinned);
    if (rt->h_top_ids) cudaFreeHost(rt->h_top_ids);
    if (rt->h_fine_slot_idx) cudaFreeHost(rt->h_fine_slot_idx);
    if (rt->h_fast_h2d) cudaFreeHost(rt->h_fast_h2d);
    if (rt->h_y_pinned) cudaFreeHost(rt->h_y_pinned);
    if (rt->h_full_sq4_pinned) cudaFreeHost(rt->h_full_sq4_pinned);
    if (rt->d_sq2) cudaFree(rt->d_sq2);
    if (rt->d_full_sq4_fallback) cudaFree(rt->d_full_sq4_fallback);
    if (rt->d_ondemand_full_sq4_buf) cudaFree(rt->d_ondemand_full_sq4_buf);
    if (rt->d_full_sq4_y_splits) cudaFree(rt->d_full_sq4_y_splits);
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
    if (rt->d_sparse_u) cudaFree(rt->d_sparse_u);
    if (rt->d_act_sparse) cudaFree(rt->d_act_sparse);
    if (rt->d_anomaly_dev) cudaFree(rt->d_anomaly_dev);
    for (int32_t l = 0; l < kNumLayersTotal; ++l) {
        if (rt->v8mb_layer_fds[l] > 0) {
            close(rt->v8mb_layer_fds[l]);
            rt->v8mb_layer_fds[l] = -1;
        }
    }
    rt->v8mb_exp_to_slot.clear();
    rt->v8mb_overlay_loaded = 0;
    free_expert_lru_buffers(rt);
    free_nvfp4_buffers(rt);
    rt->nvfp4_meta_cache.clear();
    delete rt;
}

// 安全空き VRAM 下限 (`min_free_mib`) を後から更新する (0 以下で既定 Air-VL 保護フロアへ復帰)。
// Spine 常駐後に LRU キャッシュを自動確保する構成で専用 GPU ヘッドルームを反映するために用いる。
int32_t kimi_v7_moe_set_min_free_mib(void* handle, int32_t min_free_mib) {
    if (!handle) return -1;
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    if (min_free_mib > 0) {
        rt->min_free_after_alloc_bytes = static_cast<size_t>(min_free_mib) * kBytesPerMiB;
    } else {
        rt->min_free_after_alloc_bytes =
            (rt->sm_major == 7) ? kV100MinFreeAfterAllocBytes : kGpu4MinFreeAfterAllocBytes;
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
    if (rt->full_sq4_mode == 0 && fine_cache_neurons > 0 && fine_cache_neurons < rt->max_fine_records) {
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

    if (rt->full_sq4_mode != 0) {
        if (sq2_cache_experts == 0) {
            return 0;
        }
        size_t vfree = 0, vtot = 0;
        query_device_free_bytes_unified_aware(rt->gpu_idx, &vfree, &vtot);
        const size_t budget_bytes =
            (vfree > rt->min_free_after_alloc_bytes) ? (vfree - rt->min_free_after_alloc_bytes) : 0u;
        const size_t y_splits_reserve = (rt->d_full_sq4_y_splits == nullptr) ? kFullSq4YSplitsBytes : 0u;
        size_t usable_bytes =
            (budget_bytes > y_splits_reserve) ? (budget_bytes - y_splits_reserve) : 0u;
        const int32_t v69_cap_mib = v69_env_int("KIMI_V69_PER_GPU_MOE_MIB", 0);
        if (v69_cap_mib > 0) {
            usable_bytes = std::min<size_t>(usable_bytes, static_cast<size_t>(v69_cap_mib) * kBytesPerMiB);
        }

        int32_t target_sq2 = 0;
        if (sq2_cache_experts < 0) {
            const int64_t calc_full = static_cast<int64_t>(usable_bytes / kFullSq4ExpertStrideBytes);
            if (calc_full >= static_cast<int64_t>(rt->max_slots)) {
                target_sq2 = static_cast<int32_t>(std::min<int64_t>(calc_full, kMaxLruSq2Experts));
            }
        } else {
            target_sq2 = std::min(sq2_cache_experts, kMaxLruSq2Experts);
            const size_t need_bytes = static_cast<size_t>(target_sq2) * kFullSq4ExpertStrideBytes;
            if (need_bytes > usable_bytes) {
                std::fprintf(
                    stderr,
                    "[V7-LRU] GPU %d insufficient VRAM for Full-SQ4 %d experts (free=%.2f GiB, usable=%.2f GiB, need=%.2f GiB, safety=%.2f GiB)\n",
                    rt->gpu_idx, target_sq2,
                    vfree / (1024.0 * 1024.0 * 1024.0),
                    usable_bytes / (1024.0 * 1024.0 * 1024.0),
                    need_bytes / (1024.0 * 1024.0 * 1024.0),
                    rt->min_free_after_alloc_bytes / (1024.0 * 1024.0 * 1024.0));
                return -3;
            }
        }

        if (ensure_full_sq4_staging_buffers(rt) != 0) {
            free_expert_lru_buffers(rt);
            return -4;
        }
        if (target_sq2 > 0) {
            const size_t full_bytes = static_cast<size_t>(target_sq2) * kFullSq4ExpertStrideBytes;
            if (cudaMalloc(&rt->d_full_sq4_cache, full_bytes) != cudaSuccess) {
                std::fprintf(stderr,
                             "[V7-LRU] GPU %d cudaMalloc failed for d_full_sq4_cache (%d experts, %.2f GiB)\n",
                             rt->gpu_idx, target_sq2, full_bytes / (1024.0 * 1024.0 * 1024.0));
                free_expert_lru_buffers(rt);
                return -4;
            }
            rt->sq2_cache_cap = target_sq2;
            rt->sq2_cache.reset(target_sq2, rt->max_slots);
            rt->fine_cache_cap = 0;
        }
        return 0;
    }

    if (sq2_cache_experts == 0 && fine_cache_neurons == 0) {
        return 0;
    }

    size_t vfree = 0, vtot = 0;
    query_device_free_bytes_unified_aware(rt->gpu_idx, &vfree, &vtot);
    size_t budget_bytes =
        (vfree > rt->min_free_after_alloc_bytes) ? (vfree - rt->min_free_after_alloc_bytes) : 0u;
    const int32_t v69_cap_mib = v69_env_int("KIMI_V69_PER_GPU_MOE_MIB", 0);
    if (v69_cap_mib > 0) {
        budget_bytes = std::min<size_t>(budget_bytes, static_cast<size_t>(v69_cap_mib) * kBytesPerMiB);
    }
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
    if (rt->sq2_cache_cap > 0 && (rt->d_sq2_cache != nullptr || rt->d_full_sq4_cache != nullptr)) {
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

// NEON_KIMI_NEXT_DECISION.md Section 3A 厳密互換 ABI:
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
int32_t kimi_v7_moe_forward_layer(
    void* handle,
    const char* sq2_path,
    const char* fine_path,
    const float* x_lat,        // [n_tokens, 3584]
    const int32_t* exp_ids,    // [n_tokens, k_active]
    const float* route_w,      // [n_tokens, k_active]
    float* y_lat_out,          // [n_tokens, 3584]
    int32_t n_tokens,
    int32_t k_active,
    int32_t m_active,
    double* out_stats_ms) {
    if (!handle || !sq2_path || n_tokens <= 0 || n_tokens > kMaxRuntimeTokens ||
        k_active <= 0 || k_active > kMaxRuntimeK || m_active < 0 || m_active > kFfnNeurons ||
        static_cast<size_t>(n_tokens) * static_cast<size_t>(k_active) * static_cast<size_t>(m_active) > kMaxFineSlotIndices) {
        return -1;
    }
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    rt->last_h_y_is_f16 = false;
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
        std::memset(y_lat_out, 0, static_cast<size_t>(n_tokens) * kLatentDim * sizeof(float));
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

    // ========================================================================
    // Selectable Full 4-bit Nested H64-SQ4 (全 3,072 ニューロン) リファレンス実行経路
    //   - `rt->full_sq4_mode != 0` 時のみ起動 (既定 0 = 既存 SQ2+V8MB/Fine 経路を 100% 無改変維持)。
    //   - Arm 1 (`max_group_size <= 1` / 非 WMMA): RegFold4 FP32 厳密 Gate+Up + 0-バリア W2 + 融合 FWHT64
    //   - Arm 2 (`max_group_size >= 2` & `sm_70+` WMMA): 32-ニューロン Gate+Up + 64-ニューロン W2 Tensor Core
    // ========================================================================
    const bool is_ondemand_full =
        (rt->ondemand_full_sq4 != 0) &&
        (layer_idx >= rt->ondemand_full_sq4_start_layer) &&
        (layer_idx <= rt->ondemand_full_sq4_end_layer);
    const bool is_full_sq4 = (rt->full_sq4_mode != 0 || is_ondemand_full);
    if (is_full_sq4) {
        // 非破壊オンデマンド Full-SQ4 補正時、ユニーク数が kOnDemandFullSq4BufSlots (8) を超える
        // 稀な層のみ分割して決定論的 FP64 累算で合算し、d_sq2_cache の解放や V100 OOM を完全に防ぐ。
        if (is_ondemand_full && n_uexp_i32 > kOnDemandFullSq4BufSlots) {
            const size_t out_elems_sub = static_cast<size_t>(n_tokens) * kLatentDim;
            std::vector<double> acc_f64(out_elems_sub, 0.0);
            std::vector<float>  sub_y(out_elems_sub, 0.0f);
            int32_t sub_exp[kMaxGroupedActivePairs];
            float   sub_rw[kMaxGroupedActivePairs];
            double tot_st[3] = {0.0, 0.0, 0.0};
            for (int32_t beg = 0; beg < n_uexp_i32; beg += kOnDemandFullSq4BufSlots) {
                const int32_t end = std::min(n_uexp_i32, beg + kOnDemandFullSq4BufSlots);
                uint8_t in_chunk[kNumExpertsTotal] = {};
                for (int32_t u = beg; u < end; ++u) in_chunk[unique_exps[u]] = 1u;
                for (int32_t i = 0; i < total_pairs; ++i) {
                    const int32_t e = exp_ids[i];
                    if (e >= 0 && in_chunk[e]) {
                        sub_exp[i] = e;
                        sub_rw[i] = route_w[i];
                    } else {
                        sub_exp[i] = -1;
                        sub_rw[i] = 0.0f;
                    }
                }
                double st_c[3] = {0.0, 0.0, 0.0};
                const int32_t sub_rc = kimi_v7_moe_forward_layer(
                    handle, sq2_path, fine_path, x_lat, sub_exp, sub_rw,
                    sub_y.data(), n_tokens, k_active, m_active, st_c);
                if (sub_rc != 0) return sub_rc;
                for (size_t k = 0; k < out_elems_sub; ++k) acc_f64[k] += static_cast<double>(sub_y[k]);
                tot_st[0] += st_c[0]; tot_st[1] += st_c[1]; tot_st[2] += st_c[2];
            }
            for (size_t k = 0; k < out_elems_sub; ++k) y_lat_out[k] = static_cast<float>(acc_f64[k]);
            if (out_stats_ms) {
                out_stats_ms[0] = tot_st[0]; out_stats_ms[1] = tot_st[1]; out_stats_ms[2] = tot_st[2];
            }
            return 0;
        }
        const bool can_use_full_lru =
            (!is_ondemand_full && rt->sq2_cache_cap > 0 && rt->d_full_sq4_cache != nullptr &&
             layer_idx >= 0 &&
             n_uexp_i32 <= rt->sq2_cache_cap);
        if (!can_use_full_lru && !is_ondemand_full && n_uexp_i32 > rt->max_slots) {
            std::fprintf(stderr, "[V7-FULLSQ4] unique experts %d exceeds max_slots %d\n", n_uexp_i32, rt->max_slots);
            return -2;
        }
        if (ensure_full_sq4_staging_buffers(rt) != 0) {
            return -8;
        }

        Sq2TransferItem full_misses[kMaxGroupedActivePairs];
        int32_t n_full_misses = 0;
        int32_t exp_to_slot[kNumExpertsTotal];
        uint8_t* full_dev_ptr = nullptr;
        bool use_full_lru = false;
        bool insert_into_dram_on_miss = true;

        if (can_use_full_lru) {
            const bool vram_hot_was_full =
                (rt->sq2_cache.hot_used() >= rt->sq2_cache.hot_zone_slots());
            rt->sq2_cache.begin_batch();
            uint16_t batch_freqs[kMaxGroupedActivePairs];
            uint8_t hit_flags[kMaxGroupedActivePairs] = {};
            const bool scratch_only_mode = (rt->sq2_scratch_only_miss != 0);
            if (!scratch_only_mode) {
                for (int32_t s = 0; s < n_uexp_i32; ++s) {
                    batch_freqs[s] = rt->sq2_cache.record_access_freq(layer_idx, unique_exps[s]);
                }
            } else {
                for (int32_t s = 0; s < n_uexp_i32; ++s) {
                    batch_freqs[s] = 0u;
                }
            }

            int64_t batch_hits = 0;
            int64_t batch_misses = 0;
            bool alloc_ok = true;

            for (int32_t s = 0; s < n_uexp_i32; ++s) {
                const int32_t e = unique_exps[s];
                const uint64_t cache_key = make_sq2_cache_key(layer_idx, e);
                const int32_t vram_slot = scratch_only_mode
                                              ? rt->sq2_cache.lookup_hit_pinned_readonly(cache_key)
                                              : rt->sq2_cache.lookup_hit_pinned(cache_key, batch_freqs[s]);
                if (vram_slot >= 0) {
                    exp_to_slot[e] = vram_slot;
                    hit_flags[s] = 1u;
                    ++batch_hits;
                }
            }

            for (int32_t s = 0; s < n_uexp_i32; ++s) {
                if (hit_flags[s]) continue;
                const int32_t e = unique_exps[s];
                const uint64_t cache_key = make_sq2_cache_key(layer_idx, e);
                const int32_t vram_slot = scratch_only_mode
                                              ? rt->sq2_cache.allocate_miss_scratch_only(cache_key)
                                              : rt->sq2_cache.allocate_miss_pinned(cache_key, batch_freqs[s]);
                if (vram_slot < 0) {
                    alloc_ok = false;
                    break;
                }
                exp_to_slot[e] = vram_slot;
                ++batch_misses;
                full_misses[n_full_misses++] = {e, vram_slot};
            }

            if (alloc_ok) {
                use_full_lru = true;
                insert_into_dram_on_miss = (rt->full_sq4_mode != 0) ? true : ((!scratch_only_mode) && vram_hot_was_full);
                full_dev_ptr = rt->d_full_sq4_cache;
                rt->sq2_lru_hits += batch_hits;
                rt->sq2_lru_misses += batch_misses;
            } else {
                rt->sq2_cache.clear_slots();
                n_full_misses = 0;
                if (n_uexp_i32 > rt->max_slots) {
                    std::fprintf(stderr, "[V7-FULLSQ4] LRU fallback: unique experts %d exceeds max_slots %d\n",
                                 n_uexp_i32, rt->max_slots);
                    return -2;
                }
            }
        }
        if (!use_full_lru) {
            if (is_ondemand_full) {
                if (rt->d_ondemand_full_sq4_buf == nullptr) {
                    const size_t od_bytes =
                        static_cast<size_t>(kOnDemandFullSq4BufSlots) * kFullSq4ExpertStrideBytes;
                    if (cudaMalloc(&rt->d_ondemand_full_sq4_buf, od_bytes) != cudaSuccess) {
                        std::fprintf(stderr,
                                     "[V7-FULLSQ4] GPU %d cudaMalloc failed for d_ondemand_full_sq4_buf (%d slots, %.2f MiB)\n",
                                     rt->gpu_idx, kOnDemandFullSq4BufSlots, od_bytes / (1024.0 * 1024.0));
                        return -8;
                    }
                }
                full_dev_ptr = rt->d_ondemand_full_sq4_buf;
            } else {
                if (rt->d_full_sq4_fallback == nullptr) {
                    const size_t fb_bytes = static_cast<size_t>(rt->max_slots) * kFullSq4ExpertStrideBytes;
                    if (cudaMalloc(&rt->d_full_sq4_fallback, fb_bytes) != cudaSuccess) {
                        std::fprintf(stderr,
                                     "[V7-FULLSQ4] GPU %d cudaMalloc failed for d_full_sq4_fallback (%d slots, %.2f MiB)\n",
                                     rt->gpu_idx, rt->max_slots, fb_bytes / (1024.0 * 1024.0));
                        return -8;
                    }
                }
                full_dev_ptr = rt->d_full_sq4_fallback;
            }
            for (int32_t s = 0; s < n_uexp_i32; ++s) {
                exp_to_slot[unique_exps[s]] = s;
            }
        }

        if (!rt->prefetch_sq2_path.empty()) {
            rt->prefetch_sq2_path.clear();
        }
        rt->last_sq2_prefetch_hits = 0;

        const size_t x_bytes = static_cast<size_t>(n_tokens) * kLatentDim * sizeof(float);
        const int32_t n_full_hits = use_full_lru ? (n_uexp_i32 - n_full_misses) : 0;
        const bool do_v69_async_full =
            (rt->async_hit_miss_enabled && use_full_lru && n_full_hits > 0 && n_full_misses > 0 &&
             rt->miss_h2d_stream != nullptr && rt->miss_h2d_done_ev != nullptr &&
             rt->h_fast_h2d_miss != nullptr && rt->d_fast_h2d_miss != nullptr && rt->d_y_miss != nullptr);

        if (do_v69_async_full) {
            // v6.9 真の非同期 Hit||Miss オーバーラップ (Full-SQ4 100% 4-bit 経路):
            //   Phase 1: VRAM ヒット済エキスパートを即座に計算 stream (`rt->stream`) へ投入し GPU 演算を開始する。
            //   Phase 2: GPU がヒット分を計算している裏で CPU+`miss_h2d_stream` がミス分の NVMe/DRAM 読込＋H2D 転送を実行。
            //   Phase 3: `miss_h2d_done_ev` 待機後にミス分を計算して `d_y += d_y_miss` で厳密合算する。
            ++rt->stat_v69_async_overlap_layers;
            uint8_t is_miss_exp[kNumExpertsTotal] = {};
            for (int32_t m = 0; m < n_full_misses; ++m) {
                is_miss_exp[full_misses[m].exp_id] = 1u;
            }
            auto launch_full_subset = [&](bool want_hits, Sq2FastH2DPack* h_pack, Sq2FastH2DPack* d_pack,
                                          float* y_dst, bool do_fwht) {
                Sq2GroupedDispatchMeta* gm = &h_pack->meta;
                int32_t exp_counts[kMaxGroupedUniqueExps] = {};
                int32_t exp_write_pos[kMaxGroupedUniqueExps] = {};
                int32_t exp_to_uid[kNumExpertsTotal];
                int32_t pair_to_uid[kMaxGroupedActivePairs];
                int32_t sub_u = 0;
                for (int32_t s = 0; s < n_uexp_i32; ++s) {
                    const int32_t e = unique_exps[s];
                    const bool is_hit = (is_miss_exp[e] == 0u);
                    if (is_hit != want_hits) continue;
                    exp_to_uid[e] = sub_u;
                    gm->exp_vram_slot[sub_u] = exp_to_slot[e];
                    ++sub_u;
                }
                int32_t sub_pairs = 0;
                for (int32_t i = 0; i < total_pairs; ++i) {
                    const int32_t e = exp_ids[i];
                    if (e < 0 || ((is_miss_exp[e] == 0u) != want_hits)) {
                        pair_to_uid[i] = -1;
                        gm->pair_to_grouped_rank[i] = -1;
                    } else {
                        const int32_t uid = exp_to_uid[e];
                        pair_to_uid[i] = uid;
                        ++exp_counts[uid];
                        ++sub_pairs;
                    }
                }
                int32_t acc_off = 0;
                int32_t max_gs = 0;
                for (int32_t uid = 0; uid < sub_u; ++uid) {
                    gm->exp_pair_off[uid] = acc_off;
                    exp_write_pos[uid] = acc_off;
                    if (exp_counts[uid] > max_gs) max_gs = exp_counts[uid];
                    acc_off += exp_counts[uid];
                }
                gm->exp_pair_off[sub_u] = acc_off;
                for (int32_t i = 0; i < total_pairs; ++i) {
                    const int32_t uid = pair_to_uid[i];
                    if (uid < 0) continue;
                    const int32_t rank = exp_write_pos[uid]++;
                    gm->grouped_tok[rank] = i / k_active;
                    gm->grouped_rw[rank] = route_w[i];
                    gm->pair_to_grouped_rank[i] = rank;
                }
                const int32_t max_full_y_rows = kMaxGroupedActivePairs;
                int32_t w2_ns = 1;
                if (sub_u <= kSq2W2Split4UniqueThreshold && sub_pairs * kSq2W2QuadNeuronSplits <= max_full_y_rows) {
                    w2_ns = kSq2W2QuadNeuronSplits;
                } else if (sub_u < kSq2W2Split2UniqueThreshold && sub_pairs * kSq2W2DualNeuronSplits <= max_full_y_rows) {
                    w2_ns = kSq2W2DualNeuronSplits;
                }
                if (do_fwht) {
                    std::memcpy(h_pack->x_lat, x_lat, x_bytes);
                    cudaMemcpyAsync(d_pack, h_pack, offsetof(Sq2FastH2DPack, x_lat) + x_bytes,
                                    cudaMemcpyHostToDevice, rt->stream);
                    rt_fwht64_input_kernel<<<dim3(kHadamardBlocksPerVec, n_tokens), 32, 0, rt->stream>>>(
                        d_pack->x_lat, rt->d_x_rot);
                } else {
                    cudaMemcpyAsync(d_pack, h_pack, offsetof(Sq2FastH2DPack, x_lat),
                                    cudaMemcpyHostToDevice, rt->stream);
                }
                const bool use_wmma = (max_gs >= 2) && (KIMI_HAS_WMMA != 0) && (rt->sm_major >= kSq2WmmaMinSmMajor);
                const dim3 w2_g(kHadamardBlocksPerVec, sub_u, w2_ns);
                if (use_wmma) {
#if KIMI_HAS_WMMA
                    const dim3 gu_g(kFfnNeurons / kSq2GateUpWmmaNeuronsPerCta, sub_u);
                    rt_full_sq4_grouped_gate_up_wmma_kernel<<<gu_g, 128, 0, rt->stream>>>(
                        full_dev_ptr, rt->d_x_rot, &d_pack->meta, rt->d_act_sq2);
                    rt_full_sq4_grouped_w2_wmma_fused_fwht_kernel<<<w2_g, 128, 0, rt->stream>>>(
                        full_dev_ptr, rt->d_act_sq2, &d_pack->meta, rt->d_full_sq4_y_splits, w2_ns);
#endif
                } else {
                    const dim3 gu_g(kFfnNeurons / kFullSq4T1NeuronsPerCta, sub_u);
                    rt_full_sq4_grouped_gate_up_regfold4_t1_kernel<<<gu_g, 256, 0, rt->stream>>>(
                        full_dev_ptr, rt->d_x_rot, &d_pack->meta, rt->d_act_sq2);
                    rt_full_sq4_grouped_w2_regfold_t1_kernel<<<w2_g, 256, 0, rt->stream>>>(
                        full_dev_ptr, rt->d_act_sq2, &d_pack->meta, rt->d_full_sq4_y_splits, w2_ns);
                }
                rt_reduce_grouped_y_kernel<<<dim3((kLatentDim + 255) / 256, n_tokens), 256, 0, rt->stream>>>(
                    rt->d_full_sq4_y_splits, &d_pack->meta, y_dst, k_active, w2_ns);
            };

            const double t_ov0 = now_ms();
            launch_full_subset(true, rt->h_fast_h2d, rt->d_fast_h2d, rt->d_y, true);

            double io_only_ms = 0.0, h2d_submit_ms = 0.0;
            const int32_t fetch_rc = fetch_full_sq4_entries_to_vram(
                rt, sq2_path, fine_path, layer_idx,
                full_misses, n_full_misses,
                rt->d_full_sq4_cache,
                false, insert_into_dram_on_miss,
                &io_only_ms, &h2d_submit_ms, rt->miss_h2d_stream);
            if (fetch_rc != 0) {
                cudaStreamSynchronize(rt->stream);
                rt->sq2_cache.clear_slots();
                return fetch_rc;
            }
            cudaEventRecord(rt->miss_h2d_done_ev, rt->miss_h2d_stream);
            cudaStreamWaitEvent(rt->stream, rt->miss_h2d_done_ev, 0);

            launch_full_subset(false, rt->h_fast_h2d_miss, rt->d_fast_h2d_miss, rt->d_y_miss, false);
            const int32_t tot_elems = n_tokens * kLatentDim;
            kernel_v69_add_f32_inplace<<<(tot_elems + 255) / 256, 256, 0, rt->stream>>>(
                rt->d_y, rt->d_y_miss, tot_elems);

            rt->last_unique_experts = n_uexp_i32;
            rt->last_total_fine_slots = 0;
            rt->last_unique_fine_records = 0;
            float* d2h_dst = rt->h_y_pinned ? rt->h_y_pinned : y_lat_out;
            cudaMemcpyAsync(d2h_dst, rt->d_y, x_bytes, cudaMemcpyDeviceToHost, rt->stream);
            cudaStreamSynchronize(rt->stream);
            if (cudaGetLastError() != cudaSuccess) return -8;
            if (d2h_dst != y_lat_out) std::memcpy(y_lat_out, d2h_dst, x_bytes);
            const double wall_ms = now_ms() - t_ov0;
            if (out_stats_ms) {
                out_stats_ms[0] = io_only_ms + h2d_submit_ms;
                out_stats_ms[1] = 0.0;
                out_stats_ms[2] = std::max(0.0, wall_ms - (io_only_ms + h2d_submit_ms));
            }
            return 0;
        }

        double full_io_ms = 0.0;
        if (!use_full_lru || n_full_misses > 0) {
            double io_only_ms = 0.0;
            double h2d_submit_ms = 0.0;
            int32_t fetch_rc = 0;
            if (use_full_lru) {
                fetch_rc = fetch_full_sq4_entries_to_vram(
                    rt, sq2_path, fine_path, layer_idx,
                    full_misses, n_full_misses,
                    rt->d_full_sq4_cache,
                    false, insert_into_dram_on_miss,
                    &io_only_ms, &h2d_submit_ms);
            } else {
                Sq2TransferItem direct_items[kMaxGroupedActivePairs];
                for (int32_t i = 0; i < n_uexp_i32; ++i) {
                    direct_items[i] = {unique_exps[i], i};
                }
                fetch_rc = fetch_full_sq4_entries_to_vram(
                    rt, sq2_path, fine_path, layer_idx,
                    direct_items, n_uexp_i32,
                    full_dev_ptr,
                    false, true,
                    &io_only_ms, &h2d_submit_ms);
            }
            full_io_ms = io_only_ms + h2d_submit_ms;
            if (fetch_rc != 0) {
                if (use_full_lru) {
                    rt->sq2_cache.clear_slots();
                }
                return fetch_rc;
            }
        }

        const double t_g0 = now_ms();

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
        gm->tier0_drop = is_full_sq4 ? 0 : rt->tier0_drop_mode;
        gm->pm_cos = is_full_sq4 ? 1.0f : rt->pm_cos;
        gm->pm_sin = is_full_sq4 ? 0.0f : rt->pm_sin;
        gm->probe_sub_ff = is_full_sq4 ? 0 : rt->probe_sub_ff;

        for (int32_t i = 0; i < total_pairs; ++i) {
            const int32_t uid = pair_to_uid[i];
            if (uid < 0) continue;
            const int32_t rank = exp_write_pos[uid]++;
            gm->grouped_tok[rank] = i / k_active;
            gm->grouped_rw[rank] = route_w[i];
            gm->pair_to_grouped_rank[i] = rank;
        }

        const int32_t max_full_y_rows = kMaxGroupedActivePairs;  // 256 rows in d_full_sq4_y_splits (3.5 MiB)
        int32_t w2_nsplits = 1;
        if (n_uexp_i32 <= kSq2W2Split4UniqueThreshold &&
            n_active_pairs * kSq2W2QuadNeuronSplits <= max_full_y_rows) {
            w2_nsplits = kSq2W2QuadNeuronSplits;
        } else if (n_uexp_i32 < kSq2W2Split2UniqueThreshold &&
                   n_active_pairs * kSq2W2DualNeuronSplits <= max_full_y_rows) {
            w2_nsplits = kSq2W2DualNeuronSplits;
        }

        std::memcpy(rt->h_fast_h2d->x_lat, x_lat, x_bytes);
        const size_t h2d_bytes = offsetof(Sq2FastH2DPack, x_lat) + x_bytes;
        cudaMemcpyAsync(rt->d_fast_h2d, rt->h_fast_h2d, h2d_bytes, cudaMemcpyHostToDevice, rt->stream);

        rt_fwht64_input_kernel<<<dim3(kHadamardBlocksPerVec, n_tokens), 32, 0, rt->stream>>>(
            rt->d_fast_h2d->x_lat, rt->d_x_rot);

        const bool use_full_sq4_wmma =
            (max_group_size >= 2) && (KIMI_HAS_WMMA != 0) && (rt->sm_major >= kSq2WmmaMinSmMajor);
        const dim3 w2_grid(kHadamardBlocksPerVec, n_uexp_i32, w2_nsplits);
        if (use_full_sq4_wmma) {
#if KIMI_HAS_WMMA
            const dim3 gate_up_grid(kFfnNeurons / kSq2GateUpWmmaNeuronsPerCta, n_uexp_i32);
            rt_full_sq4_grouped_gate_up_wmma_kernel<<<gate_up_grid, 128, 0, rt->stream>>>(
                full_dev_ptr, rt->d_x_rot, &rt->d_fast_h2d->meta, rt->d_act_sq2);
            rt_full_sq4_grouped_w2_wmma_fused_fwht_kernel<<<w2_grid, 128, 0, rt->stream>>>(
                full_dev_ptr, rt->d_act_sq2, &rt->d_fast_h2d->meta, rt->d_full_sq4_y_splits, w2_nsplits);
#endif
        } else {
            const dim3 gate_up_grid(kFfnNeurons / kFullSq4T1NeuronsPerCta, n_uexp_i32);
            rt_full_sq4_grouped_gate_up_regfold4_t1_kernel<<<gate_up_grid, 256, 0, rt->stream>>>(
                full_dev_ptr, rt->d_x_rot, &rt->d_fast_h2d->meta, rt->d_act_sq2);
            rt_full_sq4_grouped_w2_regfold_t1_kernel<<<w2_grid, 256, 0, rt->stream>>>(
                full_dev_ptr, rt->d_act_sq2, &rt->d_fast_h2d->meta, rt->d_full_sq4_y_splits, w2_nsplits);
        }
        if (rt->anomaly_monitor_enabled != 0 && rt->d_anomaly_dev != nullptr) {
            rt_neuron_anomaly_scan_kernel<<<n_active_pairs, kSq2SparseSelectThreads, 0, rt->stream>>>(
                rt->d_act_sq2, n_active_pairs, rt->d_anomaly_dev, rt->anomaly_spike_thresh);
        }
        rt_reduce_grouped_y_kernel<<<dim3((kLatentDim + 255) / 256, n_tokens), 256, 0, rt->stream>>>(
            rt->d_full_sq4_y_splits, &rt->d_fast_h2d->meta, rt->d_y, k_active, w2_nsplits);

        rt->last_unique_experts = n_uexp_i32;
        rt->last_total_fine_slots = 0;
        rt->last_unique_fine_records = 0;

        float* d2h_dst = rt->h_y_pinned ? rt->h_y_pinned : y_lat_out;
        cudaMemcpyAsync(d2h_dst, rt->d_y, x_bytes, cudaMemcpyDeviceToHost, rt->stream);
        cudaStreamSynchronize(rt->stream);
        if (cudaGetLastError() != cudaSuccess) return -8;
        if (d2h_dst != y_lat_out) {
            std::memcpy(y_lat_out, d2h_dst, x_bytes);
        }
        const double gpu_ms = now_ms() - t_g0;
        if (out_stats_ms) {
            out_stats_ms[0] = full_io_ms;
            out_stats_ms[1] = 0.0;
            out_stats_ms[2] = gpu_ms;
        }
        return 0;
    }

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
    // RDMA 接続時はローカル POSIX FD を一切開かず Orchestra RDMA サーバへ委譲する。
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
        const bool scratch_only_mode = (rt->sq2_scratch_only_miss != 0);
        if (!scratch_only_mode) {
            for (int32_t s = 0; s < n_uexp_i32; ++s) {
                batch_freqs[s] = rt->sq2_cache.record_access_freq(layer_idx, unique_exps[s]);
            }
        } else {
            for (int32_t s = 0; s < n_uexp_i32; ++s) {
                batch_freqs[s] = 0u;
            }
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
            const int32_t vram_slot = scratch_only_mode
                                          ? rt->sq2_cache.lookup_hit_pinned_readonly(cache_key)
                                          : rt->sq2_cache.lookup_hit_pinned(cache_key, batch_freqs[s]);
            if (vram_slot >= 0) {
                exp_to_slot[e] = vram_slot;
                hit_flags[s] = 1u;
                ++batch_sq2_hits;
            }
        }

        // Pass 2 (Scan-Resistant Miss Allocation): 通常時は厳密頻度昇格、Tier-3 時は Scratch Tail 限定 (Hot Zone 非汚染)
        // `unique_exps` 昇順で走査するため `sq2_misses` も自動的にファイルオフセット昇順となる。
        for (int32_t s = 0; s < n_uexp_i32; ++s) {
            if (hit_flags[s]) continue;
            const int32_t e = unique_exps[s];
            const uint64_t cache_key =
                (static_cast<uint64_t>(static_cast<uint32_t>(layer_idx)) << 16) |
                static_cast<uint64_t>(static_cast<uint32_t>(e) & 0xFFFFu);
            const int32_t vram_slot = scratch_only_mode
                                          ? rt->sq2_cache.allocate_miss_scratch_only(cache_key)
                                          : rt->sq2_cache.allocate_miss_pinned(cache_key, batch_freqs[s]);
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
            insert_into_dram_on_miss = (!scratch_only_mode) && vram_hot_was_full;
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

    // v6.9 真の非同期 Hit||Miss オーバーラップ (Grouped SQ2 / V8MB 経路, m_active == 0):
    const int32_t n_sq2_hits = use_sq2_lru ? (n_uexp_i32 - n_sq2_misses) : 0;
    const int32_t max_grouped_y_rows_v69 = kMaxGroupedActivePairs;
    const bool do_v69_async_sq2 =
        (rt->async_hit_miss_enabled && use_sq2_lru && m_active == 0 &&
         n_sq2_hits > 0 && n_sq2_misses > 0 &&
         rt->h_fast_h2d != nullptr && rt->d_fast_h2d != nullptr &&
         rt->h_fast_h2d_miss != nullptr && rt->d_fast_h2d_miss != nullptr &&
         rt->miss_h2d_stream != nullptr && rt->miss_h2d_done_ev != nullptr && rt->d_y_miss != nullptr &&
         n_active_pairs > 0 && n_active_pairs <= max_grouped_y_rows_v69 &&
         n_uexp_i32 > 0 && n_uexp_i32 <= kMaxGroupedUniqueExps &&
         rt->sq2_active_neurons <= 0 &&
         (layer_idx < 0 || layer_idx >= kNumLayersTotal || rt->layer_sq2_active_neurons[layer_idx] <= 0));

    if (do_v69_async_sq2) {
        ++rt->stat_v69_async_overlap_layers;
        uint8_t is_miss_exp[kNumExpertsTotal] = {};
        for (int32_t m = 0; m < n_sq2_misses; ++m) {
            is_miss_exp[sq2_misses[m].exp_id] = 1u;
        }
        const size_t x_bytes_ov = static_cast<size_t>(n_tokens) * kLatentDim * sizeof(float);
        auto launch_sq2_subset = [&](bool want_hits, Sq2FastH2DPack* h_pack, Sq2FastH2DPack* d_pack,
                                     float* y_dst, bool do_fwht) {
            Sq2GroupedDispatchMeta* gm = &h_pack->meta;
            int32_t exp_counts[kMaxGroupedUniqueExps] = {};
            int32_t exp_write_pos[kMaxGroupedUniqueExps] = {};
            int32_t exp_to_uid[kNumExpertsTotal];
            int32_t pair_to_uid[kMaxGroupedActivePairs];
            int32_t sub_u = 0;
            for (int32_t s = 0; s < n_uexp_i32; ++s) {
                const int32_t e = unique_exps[s];
                if ((is_miss_exp[e] == 0u) != want_hits) continue;
                exp_to_uid[e] = sub_u;
                gm->exp_vram_slot[sub_u] = exp_to_slot[e];
                ++sub_u;
            }
            int32_t sub_pairs = 0;
            for (int32_t i = 0; i < total_pairs; ++i) {
                const int32_t e = exp_ids[i];
                if (e < 0 || ((is_miss_exp[e] == 0u) != want_hits)) {
                    pair_to_uid[i] = -1; gm->pair_to_grouped_rank[i] = -1;
                } else {
                    const int32_t uid = exp_to_uid[e];
                    pair_to_uid[i] = uid;
                    ++exp_counts[uid];
                    ++sub_pairs;
                }
            }
            int32_t acc_off = 0, max_gs = 0;
            for (int32_t uid = 0; uid < sub_u; ++uid) {
                gm->exp_pair_off[uid] = acc_off;
                exp_write_pos[uid] = acc_off;
                if (exp_counts[uid] > max_gs) max_gs = exp_counts[uid];
                acc_off += exp_counts[uid];
            }
            gm->exp_pair_off[sub_u] = acc_off;
            for (int32_t i = 0; i < total_pairs; ++i) {
                const int32_t uid = pair_to_uid[i];
                if (uid < 0) continue;
                const int32_t rank = exp_write_pos[uid]++;
                gm->grouped_tok[rank] = i / k_active;
                gm->grouped_rw[rank] = route_w[i];
                gm->pair_to_grouped_rank[i] = rank;
            }
            int32_t w2_ns = 1;
            if (sub_u <= kSq2W2Split4UniqueThreshold && sub_pairs * kSq2W2QuadNeuronSplits <= max_grouped_y_rows_v69) {
                w2_ns = kSq2W2QuadNeuronSplits;
            } else if (sub_u < kSq2W2Split2UniqueThreshold && sub_pairs * kSq2W2DualNeuronSplits <= max_grouped_y_rows_v69) {
                w2_ns = kSq2W2DualNeuronSplits;
            }
            const bool use_f16_ov = moe_dma_fp16_enabled();
            if (do_fwht) {
                if (use_f16_ov) {
                    host_pack_f32_to_f16(x_lat, reinterpret_cast<uint16_t*>(h_pack->x_lat),
                                         static_cast<size_t>(n_tokens) * kLatentDim);
                    cudaMemcpyAsync(d_pack, h_pack, offsetof(Sq2FastH2DPack, x_lat) + (x_bytes_ov / 2u),
                                    cudaMemcpyHostToDevice, rt->stream);
                } else {
                    std::memcpy(h_pack->x_lat, x_lat, x_bytes_ov);
                    cudaMemcpyAsync(d_pack, h_pack, offsetof(Sq2FastH2DPack, x_lat) + x_bytes_ov,
                                    cudaMemcpyHostToDevice, rt->stream);
                }
            } else {
                cudaMemcpyAsync(d_pack, h_pack, offsetof(Sq2FastH2DPack, x_lat),
                                cudaMemcpyHostToDevice, rt->stream);
            }
            // WMMA / V8MB 経路へ統一 (d_x_rot のレイアウト一貫性を保証するため FWHT は常に標準レイアウトで 1 回実行)
            const dim3 w2_g(kHadamardBlocksPerVec, sub_u, w2_ns);
            if (do_fwht) {
                if (use_f16_ov) {
                    rt_fwht64_input_f16_kernel<<<dim3(kHadamardBlocksPerVec, n_tokens), 32, 0, rt->stream>>>(
                        reinterpret_cast<const __half*>(d_pack->x_lat), rt->d_x_rot, rt->pm_cos, rt->pm_sin);
                } else {
                    rt_fwht64_input_kernel<<<dim3(kHadamardBlocksPerVec, n_tokens), 32, 0, rt->stream>>>(
                        d_pack->x_lat, rt->d_x_rot, rt->pm_cos, rt->pm_sin);
                }
            }
#if KIMI_HAS_WMMA
            if (rt->sm_major >= kSq2WmmaMinSmMajor) {
                const dim3 gu_g(kFfnNeurons / kSq2GateUpWmmaNeuronsPerCta, sub_u);
                rt_sq2_grouped_gate_up_wmma_kernel<<<gu_g, 128, 0, rt->stream>>>(
                    sq2_dev_ptr, rt->d_x_rot, &d_pack->meta, rt->d_act_sq2);
                rt_sq2_grouped_w2_wmma_fused_fwht_kernel<<<w2_g, 128, 0, rt->stream>>>(
                    sq2_dev_ptr, rt->d_act_sq2, &d_pack->meta, rt->d_y_splits, w2_ns);
            } else
#endif
            {
                const dim3 gu_g(kFfnNeurons / kSq2SimtGateUpNeuronsPerCta, sub_u);
                rt_sq2_grouped_gate_up_only_kernel<<<gu_g, 256, 0, rt->stream>>>(
                    sq2_dev_ptr, reinterpret_cast<const float4*>(rt->d_x_rot), &d_pack->meta, rt->d_act_sq2, n_tokens);
                rt_sq2_grouped_w2_fused_fwht_kernel<<<w2_g, 256, 0, rt->stream>>>(
                    sq2_dev_ptr, rt->d_act_sq2, &d_pack->meta, rt->d_y_splits, w2_ns);
            }
            rt_reduce_grouped_y_kernel<<<dim3((kLatentDim + 255) / 256, n_tokens), 256, 0, rt->stream>>>(
                rt->d_y_splits, &d_pack->meta, y_dst, k_active, w2_ns);
        };

        const double t_ov0 = now_ms();
        launch_sq2_subset(true, rt->h_fast_h2d, rt->d_fast_h2d, rt->d_y, true);

        double io_only_ms = 0.0, h2d_submit_ms = 0.0;
        const int32_t fetch_rc = fetch_sq2_entries_to_vram(
            rt, sq2_path, layer_idx, sq2_misses, n_sq2_misses,
            rt->d_sq2_cache, false, insert_into_dram_on_miss,
            &io_only_ms, &h2d_submit_ms, rt->miss_h2d_stream);
        if (fetch_rc != 0) {
            cudaStreamSynchronize(rt->stream);
            rt->sq2_cache.clear_slots();
            return fetch_rc;
        }
        cudaEventRecord(rt->miss_h2d_done_ev, rt->miss_h2d_stream);
        cudaStreamWaitEvent(rt->stream, rt->miss_h2d_done_ev, 0);

        launch_sq2_subset(false, rt->h_fast_h2d_miss, rt->d_fast_h2d_miss, rt->d_y_miss, false);
        const int32_t tot_elems = n_tokens * kLatentDim;
        const bool use_f16_ov_d2h = moe_dma_fp16_enabled();
        rt->last_unique_experts = n_uexp_i32;
        rt->last_total_fine_slots = 0;
        rt->last_unique_fine_records = 0;
        float* d2h_dst = rt->h_y_pinned ? rt->h_y_pinned : y_lat_out;
        if (use_f16_ov_d2h && rt->h_y_pinned != nullptr) {
            rt_add_f32_to_f16_kernel<<<(tot_elems + 255) / 256, 256, 0, rt->stream>>>(
                rt->d_y, rt->d_y_miss, reinterpret_cast<__half*>(rt->d_y_splits), tot_elems);
            cudaMemcpyAsync(rt->h_y_pinned, rt->d_y_splits, x_bytes_ov / 2u, cudaMemcpyDeviceToHost, rt->stream);
            cudaStreamSynchronize(rt->stream);
            if (cudaGetLastError() != cudaSuccess) return -8;
            if (y_lat_out == rt->h_y_pinned) {
                rt->last_h_y_is_f16 = true;
            } else {
                rt->last_h_y_is_f16 = false;
                host_unpack_f16_to_f32(reinterpret_cast<const uint16_t*>(rt->h_y_pinned),
                                       y_lat_out, static_cast<size_t>(tot_elems));
            }
        } else {
            rt->last_h_y_is_f16 = false;
            kernel_v69_add_f32_inplace<<<(tot_elems + 255) / 256, 256, 0, rt->stream>>>(
                rt->d_y, rt->d_y_miss, tot_elems);
            cudaMemcpyAsync(d2h_dst, rt->d_y, x_bytes_ov, cudaMemcpyDeviceToHost, rt->stream);
            cudaStreamSynchronize(rt->stream);
            if (cudaGetLastError() != cudaSuccess) return -8;
            if (d2h_dst != y_lat_out) std::memcpy(y_lat_out, d2h_dst, x_bytes_ov);
        }
        const double wall_ms = now_ms() - t_ov0;
        if (out_stats_ms) {
            out_stats_ms[0] = io_only_ms + h2d_submit_ms;
            out_stats_ms[1] = 0.0;
            out_stats_ms[2] = std::max(0.0, wall_ms - (io_only_ms + h2d_submit_ms));
        }
        return 0;
    }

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
    const int32_t max_grouped_y_rows = kMaxGroupedActivePairs;  // 256 rows in d_y_splits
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
        gm->tier0_drop = is_full_sq4 ? 0 : rt->tier0_drop_mode;
        gm->pm_cos = is_full_sq4 ? 1.0f : rt->pm_cos;
        gm->pm_sin = is_full_sq4 ? 0.0f : rt->pm_sin;
        gm->probe_sub_ff = is_full_sq4 ? 0 : rt->probe_sub_ff;

        for (int32_t i = 0; i < total_pairs; ++i) {
            const int32_t uid = pair_to_uid[i];
            if (uid < 0) continue;
            const int32_t rank = exp_write_pos[uid]++;
            gm->grouped_tok[rank] = i / k_active;
            gm->grouped_rw[rank] = route_w[i];
            gm->pair_to_grouped_rank[i] = rank;
        }

        // V100 80 SM を少数ユニーク時 (1〜4 個/GPU) でも完全飽和させる適応 4 / 2 / 1 ニューロン分割
        int32_t w2_nsplits = 1;
        if (n_uexp_i32 <= kSq2W2Split4UniqueThreshold &&
            n_active_pairs * kSq2W2QuadNeuronSplits <= max_grouped_y_rows) {
            w2_nsplits = kSq2W2QuadNeuronSplits;
        } else if (n_uexp_i32 < kSq2W2Split2UniqueThreshold &&
                   n_active_pairs * kSq2W2DualNeuronSplits <= max_grouped_y_rows) {
            w2_nsplits = kSq2W2DualNeuronSplits;
        }

        // 1 回のピン留め非同期 H2D DMA で `meta` + `x_lat` を一括転送 (KIMI_V7_MOE_DMA_FP16=1 時は FP16 で半減!)
        const bool use_sq2_f16_dma =
            moe_dma_fp16_enabled() && (KIMI_HAS_WMMA != 0) && (rt->sm_major >= kSq2WmmaMinSmMajor) &&
            (rt->v8mb_overlay_loaded != 0 || max_group_size >= 2);
        if (use_sq2_f16_dma) {
            host_pack_f32_to_f16(x_lat, reinterpret_cast<uint16_t*>(rt->h_fast_h2d->x_lat),
                                 static_cast<size_t>(n_tokens) * kLatentDim);
            const size_t h2d_bytes = offsetof(Sq2FastH2DPack, x_lat) + (x_bytes / 2u);
            cudaMemcpyAsync(rt->d_fast_h2d, rt->h_fast_h2d, h2d_bytes, cudaMemcpyHostToDevice, rt->stream);
        } else {
            std::memcpy(rt->h_fast_h2d->x_lat, x_lat, x_bytes);
            const size_t h2d_bytes = offsetof(Sq2FastH2DPack, x_lat) + x_bytes;
            cudaMemcpyAsync(rt->d_fast_h2d, rt->h_fast_h2d, h2d_bytes, cudaMemcpyHostToDevice, rt->stream);
        }

        // Wave V7.3 アーキテクチャ適応 4 経路ディスパッチ:
        //   - `kT1SmemV100` (`max_group_size <= 1 && sm_major == 7`): V100 実測最速 `t1` (0.285 ms / 260.8 GB/s 保持)
        //   - `kT1NoSmemSimt` (`max_group_size <= 1 && sm_major != 7`): GB10 `sm_121a` / 3090 `sm_86` 向け
        //     0-SMEM・0-バリア・スピルゼロ `t1_nosmem` (GB10 `4.364 ms -> <= 0.43 ms` 解消!)
        //   - `kWmmaFp16` (`max_group_size >= 2 && sm_major >= 7`): FP16 WMMA 16x16x16 Tensor Core (1 パス重み読込)
        //   - `kSimtMultiFallback`: Wave V4 高速 SIMT フォールバック
        int32_t eff_sq2_active = rt->sq2_active_neurons;
        if (layer_idx >= 0 && layer_idx < kNumLayersTotal) {
            const int32_t ls = rt->layer_sq2_active_neurons[layer_idx];
            if (ls < 0) {
                eff_sq2_active = 0;
            } else if (ls > 0) {
                eff_sq2_active = ls;
            }
        }
        KimiNeuronAnomalyDevice* anomaly_ptr =
            (rt->anomaly_monitor_enabled != 0) ? rt->d_anomaly_dev : nullptr;
        const dim3 w2_grid(kHadamardBlocksPerVec, n_uexp_i32, w2_nsplits);
        const bool use_subtractive_sparse_sq2 =
            (KIMI_HAS_WMMA != 0) &&
            (rt->sm_major >= kSq2WmmaMinSmMajor) &&
            (eff_sq2_active >= kSq2SparseMinActiveNeurons) &&
            (eff_sq2_active <= kFfnNeurons) &&
            (rt->d_sparse_u != nullptr) &&
            (rt->d_act_sparse != nullptr);
        if (use_subtractive_sparse_sq2) {
#if KIMI_HAS_WMMA
            const int32_t m_sub = eff_sq2_active;
            // m_sub / w2_nsplits が 64 の倍数になるように安全調整
            while (w2_nsplits > 1 && ((m_sub % (kSq2W2WmmaTileNeurons * w2_nsplits)) != 0)) {
                w2_nsplits /= 2;
            }
            const dim3 sparse_w2_grid(kHadamardBlocksPerVec, n_uexp_i32, w2_nsplits);
            if (use_sq2_f16_dma) {
                rt_fwht64_input_f16_kernel<<<dim3(kHadamardBlocksPerVec, n_tokens), 32, 0, rt->stream>>>(
                    reinterpret_cast<const __half*>(rt->d_fast_h2d->x_lat), rt->d_x_rot, rt->pm_cos, rt->pm_sin);
            } else {
                rt_fwht64_input_kernel<<<dim3(kHadamardBlocksPerVec, n_tokens), 32, 0, rt->stream>>>(
                    rt->d_fast_h2d->x_lat, rt->d_x_rot, rt->pm_cos, rt->pm_sin);
            }
            const dim3 w1_grid(kFfnNeurons / kSq2SparseNeuronsPerCta, n_uexp_i32);
            rt_sq2_grouped_w1_gate_only_wmma_kernel<<<w1_grid, 128, 0, rt->stream>>>(
                sq2_dev_ptr, rt->d_x_rot, &rt->d_fast_h2d->meta, rt->d_act_sq2, rt->d_score);
            rt_sq2_grouped_select_topm_neurons_kernel<<<n_uexp_i32, kSq2SparseSelectThreads, 0, rt->stream>>>(
                rt->d_score, rt->d_sparse_u, m_sub, anomaly_ptr, rt->anomaly_spike_thresh);
            const dim3 w3_grid(m_sub / kSq2SparseNeuronsPerCta, n_uexp_i32);
            rt_sq2_grouped_sparse_w3_wmma_kernel<<<w3_grid, 128, 0, rt->stream>>>(
                sq2_dev_ptr, rt->d_x_rot, &rt->d_fast_h2d->meta, rt->d_sparse_u, rt->d_act_sq2,
                rt->d_act_sparse, m_sub);
            rt_sq2_grouped_sparse_w2_wmma_fused_fwht_kernel<<<sparse_w2_grid, 128, 0, rt->stream>>>(
                sq2_dev_ptr, rt->d_act_sparse, rt->d_sparse_u, &rt->d_fast_h2d->meta, rt->d_y_splits,
                m_sub, w2_nsplits);
#endif
        } else {
        Sq2GroupedDispatchPath dispatch_path =
            select_sq2_grouped_dispatch_path(max_group_size, rt->sm_major, KIMI_HAS_WMMA != 0);
        // V8MB オーバーレイ有効時は単一トークン Dense でも V8MB 対応 WMMA 経路へ統一 (100% 整合)
        if (rt->v8mb_overlay_loaded != 0 && (KIMI_HAS_WMMA != 0) && rt->sm_major >= kSq2WmmaMinSmMajor) {
            dispatch_path = Sq2GroupedDispatchPath::kWmmaFp16;
        }
        if (dispatch_path == Sq2GroupedDispatchPath::kT1SmemV100) {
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
            if (use_sq2_f16_dma) {
                rt_fwht64_input_f16_kernel<<<dim3(kHadamardBlocksPerVec, n_tokens), 32, 0, rt->stream>>>(
                    reinterpret_cast<const __half*>(rt->d_fast_h2d->x_lat), rt->d_x_rot, rt->pm_cos, rt->pm_sin);
            } else {
                rt_fwht64_input_kernel<<<dim3(kHadamardBlocksPerVec, n_tokens), 32, 0, rt->stream>>>(
                    rt->d_fast_h2d->x_lat, rt->d_x_rot, rt->pm_cos, rt->pm_sin);
            }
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
        if (anomaly_ptr != nullptr) {
            rt_neuron_anomaly_scan_kernel<<<n_active_pairs, kSq2SparseSelectThreads, 0, rt->stream>>>(
                rt->d_act_sq2, n_active_pairs, anomaly_ptr, rt->anomaly_spike_thresh);
        }
        }
        if (use_sq2_f16_dma && rt->h_y_pinned != nullptr) {
            rt_reduce_grouped_y_f16_kernel<<<dim3((kLatentDim + 255) / 256, n_tokens), 256, 0, rt->stream>>>(
                rt->d_y_splits, &rt->d_fast_h2d->meta, reinterpret_cast<__half*>(rt->d_y), k_active, w2_nsplits);
            rt->last_unique_experts = n_uexp_i32;
            rt->last_total_fine_slots = 0;
            rt->last_unique_fine_records = 0;
            cudaMemcpyAsync(rt->h_y_pinned, rt->d_y, x_bytes / 2u, cudaMemcpyDeviceToHost, rt->stream);
            cudaStreamSynchronize(rt->stream);
            if (cudaGetLastError() != cudaSuccess) return -8;
            if (y_lat_out == rt->h_y_pinned) {
                rt->last_h_y_is_f16 = true;
            } else {
                rt->last_h_y_is_f16 = false;
                host_unpack_f16_to_f32(reinterpret_cast<const uint16_t*>(rt->h_y_pinned),
                                       y_lat_out, static_cast<size_t>(n_tokens) * kLatentDim);
            }
            const double gpu_ms = now_ms() - t_g0;
            if (out_stats_ms) {
                out_stats_ms[0] = sq2_io_ms;
                out_stats_ms[1] = 0.0;
                out_stats_ms[2] = gpu_ms;
            }
            return 0;
        }
        rt->last_h_y_is_f16 = false;
        rt_reduce_grouped_y_kernel<<<dim3((kLatentDim + 255) / 256, n_tokens), 256, 0, rt->stream>>>(
            rt->d_y_splits, &rt->d_fast_h2d->meta, rt->d_y, k_active, w2_nsplits);
    } else {
        rt->last_h_y_is_f16 = false;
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
                sq2_dev_ptr, rt->d_score, rt->d_slot_ids, rt->d_act_sq2, rt->d_top_ids, m_active, k_active);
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
            const uint16_t u16 = rt->h_top_ids[flat];
            if (u16 == kV8MbSkipFineSentinel) {
                rt->h_fine_slot_idx[flat] = -1;
                continue;
            }
            const uint64_t u = static_cast<uint64_t>(u16);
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
                    } else if (rt->rdma_fine_coalesce_max_gap > 0 && rt->h_fine_pinned != nullptr) {
                        // RDMA Fine ギャップ結合スパン転送:
                        //   - 昇順 `(e, u)` の近接ギャップを 1 本の連続 BatchItem へ結合し、Orchestra RAID-0 側の
                        //     ランダム 2.6 KB pread IOPS を ~8〜15 分の 1 へ圧縮する (数値は完全ビット一致)。
                        const size_t max_gap = static_cast<size_t>(rt->rdma_fine_coalesce_max_gap);
                        const size_t max_span = static_cast<size_t>(
                            std::max<int32_t>(1, rt->rdma_fine_coalesce_max_span));
                        const uint64_t staging_cap_bytes = rt->rdma_client->staging_bytes();
                        std::vector<FineReadSpan> spans;
                        spans.reserve(static_cast<size_t>(n_unique_fine_records) / 4u + 1u);
                        for (int32_t idx = 0; idx < n_unique_fine_records; ++idx) {
                            const uint64_t key = uniq_fine_keys[static_cast<size_t>(idx)];
                            const size_t e = static_cast<size_t>(key >> 16);
                            const size_t u = static_cast<size_t>(key & 0xFFFFu);
                            if (!spans.empty()) {
                                FineReadSpan& cur = spans.back();
                                if (e == cur.exp_id &&
                                    (u - cur.u_end) <= max_gap &&
                                    (u - cur.u_beg + 1u) <= max_span) {
                                    cur.u_end = u;
                                    cur.key_idx_end = static_cast<size_t>(idx) + 1u;
                                    continue;
                                }
                            }
                            spans.push_back({e, u, u, static_cast<size_t>(idx), static_cast<size_t>(idx) + 1u});
                        }

                        std::vector<kimi_v7::rdma::BatchItem> batch;
                        std::vector<uint64_t> span_dst_off(spans.size(), 0u);
                        size_t sp_beg = 0u;
                        while (sp_beg < spans.size() && !io_err) {
                            batch.clear();
                            uint64_t cur_dst = 0u;
                            size_t sp_end = sp_beg;
                            while (sp_end < spans.size() &&
                                   batch.size() < kimi_v7::rdma::kMaxBatchItemsPerRequest) {
                                const FineReadSpan& sp = spans[sp_end];
                                const uint64_t n_span = static_cast<uint64_t>(sp.u_end - sp.u_beg + 1u);
                                const uint64_t sp_bytes = n_span * static_cast<uint64_t>(kFineNeuronRecordBytes);
                                if (cur_dst + sp_bytes > staging_cap_bytes) {
                                    if (sp_end == sp_beg) {
                                        io_err = 1;
                                    }
                                    break;
                                }
                                const uint64_t f_off =
                                    static_cast<uint64_t>(kHeaderBytes) +
                                    static_cast<uint64_t>(sp.exp_id) * static_cast<uint64_t>(kFineExpertStrideBytes) +
                                    static_cast<uint64_t>(sp.u_beg) * static_cast<uint64_t>(kFineNeuronRecordBytes);
                                span_dst_off[sp_end] = cur_dst;
                                batch.push_back(kimi_v7::rdma::BatchItem{fine_fid, 0u, f_off, sp_bytes, cur_dst});
                                cur_dst += sp_bytes;
                                ++sp_end;
                            }
                            if (io_err || batch.empty()) {
                                io_err = 1;
                                break;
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

                            const uint8_t* stage_base = rt->rdma_client->staging_ptr();
                            const int64_t n_chunk_spans = static_cast<int64_t>(sp_end - sp_beg);
                            #pragma omp parallel for num_threads(fine_threads) schedule(static) if (n_chunk_spans >= 32)
                            for (int64_t si = 0; si < n_chunk_spans; ++si) {
                                const size_t sp_i = sp_beg + static_cast<size_t>(si);
                                const FineReadSpan& sp = spans[sp_i];
                                const uint8_t* sp_ptr = stage_base + span_dst_off[sp_i];
                                for (size_t k = sp.key_idx_beg; k < sp.key_idx_end; ++k) {
                                    const size_t u = static_cast<size_t>(uniq_fine_keys[k] & 0xFFFFu);
                                    std::memcpy(rt->h_fine_pinned + k * kFineNeuronRecordBytes,
                                                sp_ptr + (u - sp.u_beg) * kFineNeuronRecordBytes,
                                                kFineNeuronRecordBytes);
                                }
                            }
                            sp_beg = sp_end;
                        }
                        if (!io_err) {
                            cudaMemcpyAsync(rt->d_fine_gathered,
                                            rt->h_fine_pinned,
                                            static_cast<size_t>(n_unique_fine_records) * kFineNeuronRecordBytes,
                                            cudaMemcpyHostToDevice,
                                            rt->stream);
                        }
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

    // ピン留め D2H (`rt->h_y_pinned`) 経由で完全非同期転送 (マルチ GPU 時は直接 `h_y_pinned` を指定し memcpy 0 回)
    float* d2h_dst = rt->h_y_pinned ? rt->h_y_pinned : y_lat_out;
    cudaMemcpyAsync(d2h_dst, rt->d_y, x_bytes, cudaMemcpyDeviceToHost, rt->stream);
    cudaStreamSynchronize(rt->stream);
    if (cudaGetLastError() != cudaSuccess) return -8;
    if (d2h_dst != y_lat_out) {
        std::memcpy(y_lat_out, d2h_dst, x_bytes);
    }
    const double gpu_plus_fine_ms = now_ms() - t_g0;
    if (out_stats_ms) {
        out_stats_ms[0] = sq2_io_ms;
        out_stats_ms[1] = fine_io_ms;
        out_stats_ms[2] = gpu_plus_fine_ms - fine_io_ms;
    }
    return 0;
}

// 決定論的 GPU 昇順 double 還元 (AVX2 + F16C ベクトル化版):
//   - 各要素を GPU 昇順 `idx = 0..n_active-1` で IEEE-754 double 加算して float へ丸める。
//   - スカラ版 `tile_acc` ループと全レーン 100% ビット一致しつつ、中間タイル書戻しと
//     24 スレッド OpenMP フォーク (`n_elems <= 65536`) を排除する。
static void reduce_multi_gpu_y_avx2_exact(
    const float* const* y_ptrs,
    const bool* y_is_f16,
    int32_t n_active,
    int32_t n_elems,
    float* __restrict__ y_out) {
    int32_t k = 0;
#if defined(__AVX2__) && defined(__F16C__)
    for (; k + 8 <= n_elems; k += 8) {
        __m256 vf0;
        if (y_is_f16[0]) {
            const uint16_t* src0 = reinterpret_cast<const uint16_t*>(y_ptrs[0]) + k;
            vf0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src0)));
        } else {
            vf0 = _mm256_loadu_ps(y_ptrs[0] + k);
        }
        __m256d acc_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(vf0));
        __m256d acc_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(vf0, 1));
        for (int32_t idx = 1; idx < n_active; ++idx) {
            __m256 vf;
            if (y_is_f16[idx]) {
                const uint16_t* src = reinterpret_cast<const uint16_t*>(y_ptrs[idx]) + k;
                vf = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src)));
            } else {
                vf = _mm256_loadu_ps(y_ptrs[idx] + k);
            }
            acc_lo = _mm256_add_pd(acc_lo, _mm256_cvtps_pd(_mm256_castps256_ps128(vf)));
            acc_hi = _mm256_add_pd(acc_hi, _mm256_cvtps_pd(_mm256_extractf128_ps(vf, 1)));
        }
        const __m128 out_lo = _mm256_cvtpd_ps(acc_lo);
        const __m128 out_hi = _mm256_cvtpd_ps(acc_hi);
        _mm256_storeu_ps(y_out + k, _mm256_insertf128_ps(_mm256_castps128_ps256(out_lo), out_hi, 1));
    }
#endif
    for (; k < n_elems; ++k) {
        double acc = y_is_f16[0]
                         ? static_cast<double>(host_f16_to_f32_scalar(
                               reinterpret_cast<const uint16_t*>(y_ptrs[0])[k]))
                         : static_cast<double>(y_ptrs[0][k]);
        for (int32_t idx = 1; idx < n_active; ++idx) {
            acc += y_is_f16[idx]
                       ? static_cast<double>(host_f16_to_f32_scalar(
                             reinterpret_cast<const uint16_t*>(y_ptrs[idx])[k]))
                       : static_cast<double>(y_ptrs[idx][k]);
        }
        y_out[k] = static_cast<float>(acc);
    }
}

// ============================================================================
// C++ OpenMP 一括マルチ GPU MoE ファンアウト (`kimi_v7_moe_multi_gpu_forward`)
// ============================================================================
// 責務 (Responsibility):
//   - Python 側の 92 層 × 10 GPU (= 920 回/round) `ThreadPoolExecutor` + ctypes + NumPy 往復を
//     1 回の C++ 呼び出しへ統合する。
//   - `owner_lut[896]` を用いて O(T*K) で全 GPU 分の `(e_gpu, w_gpu)` をスタック上へ構築し、
//     担当エキスパート数が 0 の GPU をスキップした上で、
//       - オプトイン (`KIMI_V7_MOE_ASYNC_FANOUT=1`) かつ全アクティブ GPU が 100% VRAM ヒット
//         かつ `m_active == 0` 時は、単一 CPU スレッドから全 GPU へ非同期一括投入 -> 一括同期
//         (Zero-OpenMP 2-Phase Async Hit Fanout) を実行し `libcuda` ロック競合を解消する。
//       - それ以外 (ミスあり・`m_active > 0`・既定 OFF) は既存 `#pragma omp parallel for` 経路で実行する。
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
        m_active < 0 || m_active > kFfnNeurons ||
        static_cast<size_t>(n_tok) * static_cast<size_t>(top_k) * static_cast<size_t>(m_active) > kMaxFineSlotIndices) {
        return -1;
    }

    const bool prof_on = moe_fanout_prof_enabled();
    const double t_wall0 = prof_on ? now_ms() : 0.0;

    const int32_t total_pairs = n_tok * top_k;
    const size_t out_elems = static_cast<size_t>(n_tok) * static_cast<size_t>(kLatentDim);
    for (int32_t g = 0; g < n_gpus; ++g) {
        if (!handles[g]) return -1;
    }

    // 1) スタック上での O(T*K) 一括パーティション + 全 GPU の事前容量検査 (ヒープ確保ゼロ)
    int32_t e_gpu[kMaxMultiGpuFanoutDevices][kMaxRuntimeTokens * kMaxRuntimeK];
    float   w_gpu[kMaxMultiGpuFanoutDevices][kMaxRuntimeTokens * kMaxRuntimeK];
    int32_t gpu_uexp_list[kMaxMultiGpuFanoutDevices][kMaxGroupedUniqueExps];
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
            gpu_uexp_list[g][gpu_unique_exps[g]++] = e;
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
    const int32_t layer_idx_mg = parse_layer_idx_from_path(sq2_path);
    int32_t active_gpus[kMaxMultiGpuFanoutDevices];
    int32_t n_active = 0;
    for (int32_t g = 0; g < n_gpus; ++g) {
        if (gpu_active_pairs[g] == 0) continue;
        auto* rt_g = static_cast<KimiV7MoeRuntime*>(handles[g]);
        const int32_t eff_sq2_cap = std::max(rt_g->max_slots, rt_g->sq2_cache_cap);
        if (gpu_unique_exps[g] > eff_sq2_cap) {
            return -2;
        }
        const bool is_od_full_g =
            (rt_g->ondemand_full_sq4 != 0) &&
            (layer_idx_mg >= rt_g->ondemand_full_sq4_start_layer) &&
            (layer_idx_mg <= rt_g->ondemand_full_sq4_end_layer);
        if (m_active > 0 && rt_g->full_sq4_mode == 0 && !is_od_full_g) {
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

    const double t_after_prep = prof_on ? now_ms() : 0.0;
    const bool use_async_opt = moe_async_fanout_enabled();

    // 2A) オプトイン Zero-OpenMP 2-Phase Async Hit Fanout:
    //     全アクティブ GPU が 100% VRAM ヒット + Grouped SQ2 条件を満たすか非破壊判定する。
    bool ran_async_hit_path = false;
    double max_sq2 = 0.0;
    double max_fine = 0.0;
    double max_gpu = 0.0;
    double launch_elapsed_ms = 0.0;
    double sync_elapsed_ms = 0.0;
    double omp_elapsed_ms = 0.0;

    if (use_async_opt && m_active == 0) {
        const int32_t layer_idx = parse_layer_idx_from_path(sq2_path);
        const int32_t max_grouped_y_rows = kMaxGroupedActivePairs;  // 256
        bool all_async_hit_ok = (layer_idx >= 0);

        for (int32_t idx = 0; idx < n_active && all_async_hit_ok; ++idx) {
            const int32_t g = active_gpus[idx];
            auto* rt_g = static_cast<KimiV7MoeRuntime*>(handles[g]);
            const bool is_od_full_g =
                (rt_g->ondemand_full_sq4 != 0) &&
                (layer_idx >= rt_g->ondemand_full_sq4_start_layer) &&
                (layer_idx <= rt_g->ondemand_full_sq4_end_layer);
            if (rt_g->full_sq4_mode != 0 || is_od_full_g ||
                rt_g->sq2_cache_cap <= 0 || rt_g->d_sq2_cache == nullptr ||
                rt_g->h_fast_h2d == nullptr || rt_g->d_fast_h2d == nullptr ||
                rt_g->h_y_pinned == nullptr ||
                gpu_active_pairs[g] <= 0 || gpu_active_pairs[g] > max_grouped_y_rows ||
                gpu_unique_exps[g] <= 0 || gpu_unique_exps[g] > kMaxGroupedUniqueExps ||
                gpu_unique_exps[g] > rt_g->sq2_cache_cap ||
                rt_g->has_active_prefetch.load(std::memory_order_acquire) ||
                rt_g->has_pending_evict.load(std::memory_order_acquire) ||
                !rt_g->prefetch_sq2_path.empty() ||
                (rt_g->rdma_client != nullptr && rt_g->rdma_client->is_connected())) {
                all_async_hit_ok = false;
                break;
            }
            const int32_t n_u = gpu_unique_exps[g];
            for (int32_t s = 0; s < n_u; ++s) {
                const uint64_t key = make_sq2_cache_key(layer_idx, gpu_uexp_list[g][s]);
                if (rt_g->sq2_cache.peek_hit_slot(key) < 0) {
                    all_async_hit_ok = false;
                    break;
                }
            }
        }

        if (all_async_hit_ok) {
            ran_async_hit_path = true;
            const double t_phase_a0 = now_ms();
            const size_t x_bytes = out_elems * sizeof(float);
            const bool f16_dma_global = moe_dma_fp16_enabled() && (KIMI_HAS_WMMA != 0);

            // FP16 DMA 有効時は全 GPU 共通の `x_lat` を 1 回だけ AVX2+F16C パックし、
            // 10 GPU 分の冗長 FP32->FP16 変換を削減する (thread_local でスタック圧迫ゼロ)。
            static thread_local uint16_t x_lat_f16_once[kMaxRuntimeTokens * kLatentDim];
            if (f16_dma_global) {
                host_pack_f32_to_f16(x_lat, x_lat_f16_once, out_elems);
            }

            // Phase A 投入順最適化 (Straggler-First / Heaviest-First):
            //   - 細帯域 PCIe GPU (Gen3 x1 等) および担当ユニークエキスパート数が多い GPU を
            //     t = 0 で最初に投入し、他 GPU の起動時間 (~14 ms/step) の裏で最長 GPU を先行実行する。
            //   - Phase C の double 還元は従来通り GPU 昇順 (`active_gpus[]`) を厳守するため 100% ビット一致。
            constexpr int32_t kNarrowPcieLaunchPriorityBoost = 1000;
            int32_t launch_order[kMaxMultiGpuFanoutDevices];
            int32_t launch_prio[kMaxMultiGpuFanoutDevices];
            for (int32_t idx = 0; idx < n_active; ++idx) {
                const int32_t g = active_gpus[idx];
                const auto* rt_g = static_cast<const KimiV7MoeRuntime*>(handles[g]);
                launch_order[idx] = g;
                launch_prio[g] = gpu_unique_exps[g] + (rt_g->narrow_pcie_link ? kNarrowPcieLaunchPriorityBoost : 0);
            }
            for (int32_t i = 1; i < n_active; ++i) {
                const int32_t g_key = launch_order[i];
                const int32_t p_key = launch_prio[g_key];
                int32_t j = i - 1;
                while (j >= 0 && launch_prio[launch_order[j]] < p_key) {
                    launch_order[j + 1] = launch_order[j];
                    --j;
                }
                launch_order[j + 1] = g_key;
            }

            // Phase A: 単一 CPU スレッドから全アクティブ GPU へ非同期 H2D -> カーネル -> D2H を一括投入
            for (int32_t idx = 0; idx < n_active; ++idx) {
                const int32_t g = launch_order[idx];
                auto* rt_g = static_cast<KimiV7MoeRuntime*>(handles[g]);
                const int32_t n_uexp_i32 = gpu_unique_exps[g];
                const int32_t n_active_pairs_g = gpu_active_pairs[g];
                int32_t* uexps = gpu_uexp_list[g];
                std::sort(uexps, uexps + n_uexp_i32);

                if (!rt_g->moe_dir_learned.load(std::memory_order_acquire)) {
                    learn_moe_dir_from_path(rt_g, sq2_path);
                }

                // キャッシュ状態更新 (既存 `kimi_v7_moe_forward_layer` と完全同一の順序・頻度更新)
                rt_g->sq2_cache.begin_batch();
                const bool scratch_only_mode = (rt_g->sq2_scratch_only_miss != 0);
                uint16_t batch_freqs[kMaxGroupedUniqueExps];
                if (!scratch_only_mode) {
                    for (int32_t s = 0; s < n_uexp_i32; ++s) {
                        batch_freqs[s] = rt_g->sq2_cache.record_access_freq(layer_idx, uexps[s]);
                    }
                } else {
                    for (int32_t s = 0; s < n_uexp_i32; ++s) {
                        batch_freqs[s] = 0u;
                    }
                }

                Sq2GroupedDispatchMeta* gm = &rt_g->h_fast_h2d->meta;
                int32_t exp_to_uid[kNumExpertsTotal];
                int32_t exp_counts[kMaxGroupedUniqueExps] = {};
                int32_t exp_write_pos[kMaxGroupedUniqueExps] = {};
                int32_t pair_to_uid[kMaxGroupedActivePairs];

                for (int32_t uid = 0; uid < n_uexp_i32; ++uid) {
                    const int32_t e = uexps[uid];
                    const uint64_t cache_key = make_sq2_cache_key(layer_idx, e);
                    const int32_t vram_slot = scratch_only_mode
                                                  ? rt_g->sq2_cache.lookup_hit_pinned_readonly(cache_key)
                                                  : rt_g->sq2_cache.lookup_hit_pinned(cache_key, batch_freqs[uid]);
                    exp_to_uid[e] = uid;
                    gm->exp_vram_slot[uid] = vram_slot;
                }
                rt_g->sq2_lru_hits += n_uexp_i32;
                rt_g->last_sq2_prefetch_hits = 0;

                const int32_t* e_g = e_gpu[g];
                const float*   w_g = w_gpu[g];
                for (int32_t i = 0; i < total_pairs; ++i) {
                    const int32_t e = e_g[i];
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
                gm->tier0_drop = rt_g->tier0_drop_mode;
                gm->pm_cos = rt_g->pm_cos;
                gm->pm_sin = rt_g->pm_sin;
                gm->probe_sub_ff = rt_g->probe_sub_ff;

                for (int32_t i = 0; i < total_pairs; ++i) {
                    const int32_t uid = pair_to_uid[i];
                    if (uid < 0) continue;
                    const int32_t rank = exp_write_pos[uid]++;
                    gm->grouped_tok[rank] = i / top_k;
                    gm->grouped_rw[rank] = w_g[i];
                    gm->pair_to_grouped_rank[i] = rank;
                }

                int32_t w2_nsplits = 1;
                if (n_uexp_i32 <= kSq2W2Split4UniqueThreshold &&
                    n_active_pairs_g * kSq2W2QuadNeuronSplits <= max_grouped_y_rows) {
                    w2_nsplits = kSq2W2QuadNeuronSplits;
                } else if (n_uexp_i32 < kSq2W2Split2UniqueThreshold &&
                           n_active_pairs_g * kSq2W2DualNeuronSplits <= max_grouped_y_rows) {
                    w2_nsplits = kSq2W2DualNeuronSplits;
                }

                const bool use_sq2_f16_dma =
                    f16_dma_global && (rt_g->sm_major >= kSq2WmmaMinSmMajor) &&
                    (rt_g->v8mb_overlay_loaded != 0 || max_group_size >= 2);
                const uint8_t* sq2_dev_ptr = rt_g->d_sq2_cache;

                cudaSetDevice(rt_g->gpu_idx);
                if (use_sq2_f16_dma) {
                    std::memcpy(rt_g->h_fast_h2d->x_lat, x_lat_f16_once, x_bytes / 2u);
                    const size_t h2d_bytes = offsetof(Sq2FastH2DPack, x_lat) + (x_bytes / 2u);
                    cudaMemcpyAsync(rt_g->d_fast_h2d, rt_g->h_fast_h2d, h2d_bytes, cudaMemcpyHostToDevice, rt_g->stream);
                } else {
                    std::memcpy(rt_g->h_fast_h2d->x_lat, x_lat, x_bytes);
                    const size_t h2d_bytes = offsetof(Sq2FastH2DPack, x_lat) + x_bytes;
                    cudaMemcpyAsync(rt_g->d_fast_h2d, rt_g->h_fast_h2d, h2d_bytes, cudaMemcpyHostToDevice, rt_g->stream);
                }

                int32_t eff_sq2_active = rt_g->sq2_active_neurons;
                if (layer_idx >= 0 && layer_idx < kNumLayersTotal) {
                    const int32_t ls = rt_g->layer_sq2_active_neurons[layer_idx];
                    if (ls < 0) {
                        eff_sq2_active = 0;
                    } else if (ls > 0) {
                        eff_sq2_active = ls;
                    }
                }
                KimiNeuronAnomalyDevice* anomaly_ptr =
                    (rt_g->anomaly_monitor_enabled != 0) ? rt_g->d_anomaly_dev : nullptr;
                const dim3 w2_grid(kHadamardBlocksPerVec, n_uexp_i32, w2_nsplits);
                const bool use_subtractive_sparse_sq2 =
                    (KIMI_HAS_WMMA != 0) &&
                    (rt_g->sm_major >= kSq2WmmaMinSmMajor) &&
                    (eff_sq2_active >= kSq2SparseMinActiveNeurons) &&
                    (eff_sq2_active <= kFfnNeurons) &&
                    (rt_g->d_sparse_u != nullptr) &&
                    (rt_g->d_act_sparse != nullptr);

                if (use_subtractive_sparse_sq2) {
#if KIMI_HAS_WMMA
                    const int32_t m_sub = eff_sq2_active;
                    while (w2_nsplits > 1 && ((m_sub % (kSq2W2WmmaTileNeurons * w2_nsplits)) != 0)) {
                        w2_nsplits /= 2;
                    }
                    const dim3 sparse_w2_grid(kHadamardBlocksPerVec, n_uexp_i32, w2_nsplits);
                    if (use_sq2_f16_dma) {
                        rt_fwht64_input_f16_kernel<<<dim3(kHadamardBlocksPerVec, n_tok), 32, 0, rt_g->stream>>>(
                            reinterpret_cast<const __half*>(rt_g->d_fast_h2d->x_lat), rt_g->d_x_rot, rt_g->pm_cos, rt_g->pm_sin);
                    } else {
                        rt_fwht64_input_kernel<<<dim3(kHadamardBlocksPerVec, n_tok), 32, 0, rt_g->stream>>>(
                            rt_g->d_fast_h2d->x_lat, rt_g->d_x_rot, rt_g->pm_cos, rt_g->pm_sin);
                    }
                    const dim3 w1_grid(kFfnNeurons / kSq2SparseNeuronsPerCta, n_uexp_i32);
                    rt_sq2_grouped_w1_gate_only_wmma_kernel<<<w1_grid, 128, 0, rt_g->stream>>>(
                        sq2_dev_ptr, rt_g->d_x_rot, &rt_g->d_fast_h2d->meta, rt_g->d_act_sq2, rt_g->d_score);
                    rt_sq2_grouped_select_topm_neurons_kernel<<<n_uexp_i32, kSq2SparseSelectThreads, 0, rt_g->stream>>>(
                        rt_g->d_score, rt_g->d_sparse_u, m_sub, anomaly_ptr, rt_g->anomaly_spike_thresh);
                    const dim3 w3_grid(m_sub / kSq2SparseNeuronsPerCta, n_uexp_i32);
                    rt_sq2_grouped_sparse_w3_wmma_kernel<<<w3_grid, 128, 0, rt_g->stream>>>(
                        sq2_dev_ptr, rt_g->d_x_rot, &rt_g->d_fast_h2d->meta, rt_g->d_sparse_u, rt_g->d_act_sq2,
                        rt_g->d_act_sparse, m_sub);
                    rt_sq2_grouped_sparse_w2_wmma_fused_fwht_kernel<<<sparse_w2_grid, 128, 0, rt_g->stream>>>(
                        sq2_dev_ptr, rt_g->d_act_sparse, rt_g->d_sparse_u, &rt_g->d_fast_h2d->meta, rt_g->d_y_splits,
                        m_sub, w2_nsplits);
#endif
                } else {
                    Sq2GroupedDispatchPath dispatch_path =
                        select_sq2_grouped_dispatch_path(max_group_size, rt_g->sm_major, KIMI_HAS_WMMA != 0);
                    if (rt_g->v8mb_overlay_loaded != 0 && (KIMI_HAS_WMMA != 0) &&
                        rt_g->sm_major >= kSq2WmmaMinSmMajor) {
                        dispatch_path = Sq2GroupedDispatchPath::kWmmaFp16;
                    }
                    if (dispatch_path == Sq2GroupedDispatchPath::kT1SmemV100) {
                        rt_fwht64_input_grouped_kernel<<<dim3(kHadamardBlocksPerVec, n_tok), 32, 0, rt_g->stream>>>(
                            rt_g->d_fast_h2d->x_lat, reinterpret_cast<float4*>(rt_g->d_x_rot), n_tok);
                        const dim3 t1_gate_up_grid(kFfnNeurons / kSq2T1GateUpNeuronsPerCta, n_uexp_i32);
                        rt_sq2_grouped_gate_up_only_t1_kernel<<<t1_gate_up_grid, 256, 0, rt_g->stream>>>(
                            sq2_dev_ptr, reinterpret_cast<const float4*>(rt_g->d_x_rot), &rt_g->d_fast_h2d->meta,
                            rt_g->d_act_sq2, n_tok);
                        rt_sq2_grouped_w2_fused_fwht_t1_kernel<<<w2_grid, 256, 0, rt_g->stream>>>(
                            sq2_dev_ptr, rt_g->d_act_sq2, &rt_g->d_fast_h2d->meta, rt_g->d_y_splits, w2_nsplits);
                    } else if (dispatch_path == Sq2GroupedDispatchPath::kT1NoSmemSimt) {
                        rt_fwht64_input_grouped_kernel<<<dim3(kHadamardBlocksPerVec, n_tok), 32, 0, rt_g->stream>>>(
                            rt_g->d_fast_h2d->x_lat, reinterpret_cast<float4*>(rt_g->d_x_rot), n_tok);
                        const dim3 t1_nosmem_grid(kFfnNeurons / kSq2SimtGateUpNeuronsPerCta, n_uexp_i32);
                        rt_sq2_grouped_gate_up_simt_t1_nosmem_kernel<<<t1_nosmem_grid, 256, 0, rt_g->stream>>>(
                            sq2_dev_ptr, reinterpret_cast<const float4*>(rt_g->d_x_rot), &rt_g->d_fast_h2d->meta,
                            rt_g->d_act_sq2, n_tok);
                        rt_sq2_grouped_w2_fused_fwht_t1_kernel<<<w2_grid, 256, 0, rt_g->stream>>>(
                            sq2_dev_ptr, rt_g->d_act_sq2, &rt_g->d_fast_h2d->meta, rt_g->d_y_splits, w2_nsplits);
                    } else if (dispatch_path == Sq2GroupedDispatchPath::kWmmaFp16) {
#if KIMI_HAS_WMMA
                        if (use_sq2_f16_dma) {
                            rt_fwht64_input_f16_kernel<<<dim3(kHadamardBlocksPerVec, n_tok), 32, 0, rt_g->stream>>>(
                                reinterpret_cast<const __half*>(rt_g->d_fast_h2d->x_lat), rt_g->d_x_rot, rt_g->pm_cos, rt_g->pm_sin);
                        } else {
                            rt_fwht64_input_kernel<<<dim3(kHadamardBlocksPerVec, n_tok), 32, 0, rt_g->stream>>>(
                                rt_g->d_fast_h2d->x_lat, rt_g->d_x_rot, rt_g->pm_cos, rt_g->pm_sin);
                        }
                        const dim3 wmma_gate_up_grid(kFfnNeurons / kSq2GateUpWmmaNeuronsPerCta, n_uexp_i32);
                        rt_sq2_grouped_gate_up_wmma_kernel<<<wmma_gate_up_grid, 128, 0, rt_g->stream>>>(
                            sq2_dev_ptr, rt_g->d_x_rot, &rt_g->d_fast_h2d->meta, rt_g->d_act_sq2);
                        rt_sq2_grouped_w2_wmma_fused_fwht_kernel<<<w2_grid, 128, 0, rt_g->stream>>>(
                            sq2_dev_ptr, rt_g->d_act_sq2, &rt_g->d_fast_h2d->meta, rt_g->d_y_splits, w2_nsplits);
#endif
                    } else {
                        rt_fwht64_input_grouped_kernel<<<dim3(kHadamardBlocksPerVec, n_tok), 32, 0, rt_g->stream>>>(
                            rt_g->d_fast_h2d->x_lat, reinterpret_cast<float4*>(rt_g->d_x_rot), n_tok);
                        const dim3 simt_gate_up_grid(kFfnNeurons / kSq2SimtGateUpNeuronsPerCta, n_uexp_i32);
                        rt_sq2_grouped_gate_up_only_kernel<<<simt_gate_up_grid, 256, 0, rt_g->stream>>>(
                            sq2_dev_ptr, reinterpret_cast<const float4*>(rt_g->d_x_rot), &rt_g->d_fast_h2d->meta,
                            rt_g->d_act_sq2, n_tok);
                        rt_sq2_grouped_w2_fused_fwht_kernel<<<w2_grid, 256, 0, rt_g->stream>>>(
                            sq2_dev_ptr, rt_g->d_act_sq2, &rt_g->d_fast_h2d->meta, rt_g->d_y_splits, w2_nsplits);
                    }
                    if (anomaly_ptr != nullptr) {
                        rt_neuron_anomaly_scan_kernel<<<n_active_pairs_g, kSq2SparseSelectThreads, 0, rt_g->stream>>>(
                            rt_g->d_act_sq2, n_active_pairs_g, anomaly_ptr, rt_g->anomaly_spike_thresh);
                    }
                }

                rt_g->last_unique_experts = n_uexp_i32;
                rt_g->last_total_fine_slots = 0;
                rt_g->last_unique_fine_records = 0;
                if (use_sq2_f16_dma) {
                    rt_reduce_grouped_y_f16_kernel<<<dim3((kLatentDim + 255) / 256, n_tok), 256, 0, rt_g->stream>>>(
                        rt_g->d_y_splits, &rt_g->d_fast_h2d->meta, reinterpret_cast<__half*>(rt_g->d_y),
                        top_k, w2_nsplits);
                    cudaMemcpyAsync(rt_g->h_y_pinned, rt_g->d_y, x_bytes / 2u, cudaMemcpyDeviceToHost, rt_g->stream);
                    rt_g->last_h_y_is_f16 = true;
                } else {
                    rt_reduce_grouped_y_kernel<<<dim3((kLatentDim + 255) / 256, n_tok), 256, 0, rt_g->stream>>>(
                        rt_g->d_y_splits, &rt_g->d_fast_h2d->meta, rt_g->d_y, top_k, w2_nsplits);
                    cudaMemcpyAsync(rt_g->h_y_pinned, rt_g->d_y, x_bytes, cudaMemcpyDeviceToHost, rt_g->stream);
                    rt_g->last_h_y_is_f16 = false;
                }
            }
            const double t_phase_b0 = now_ms();
            launch_elapsed_ms = t_phase_b0 - t_phase_a0;

            // Phase B: 全アクティブ GPU の D2H 完了を単一スレッドで一括同期
            for (int32_t idx = 0; idx < n_active; ++idx) {
                const int32_t g = active_gpus[idx];
                auto* rt_g = static_cast<KimiV7MoeRuntime*>(handles[g]);
                cudaSetDevice(rt_g->gpu_idx);
                const cudaError_t sync_rc = cudaStreamSynchronize(rt_g->stream);
                const cudaError_t last_rc = cudaGetLastError();
                if (sync_rc != cudaSuccess || last_rc != cudaSuccess) {
                    return -8;
                }
            }
            const double t_phase_b1 = now_ms();
            sync_elapsed_ms = t_phase_b1 - t_phase_b0;
            max_gpu = t_phase_b1 - t_phase_a0;
        }
    }

    // 2B) 既存 OpenMP 並列ファンアウト (既定 OFF 時、ミスあり層、`m_active > 0`、Full-SQ4 等)
    if (!ran_async_hit_path) {
        const double t_omp0 = prof_on ? now_ms() : 0.0;
        int32_t gpu_rc[kMaxMultiGpuFanoutDevices] = {};
        double  gpu_sq2_ms[kMaxMultiGpuFanoutDevices] = {};
        double  gpu_fine_ms[kMaxMultiGpuFanoutDevices] = {};
        double  gpu_comp_ms[kMaxMultiGpuFanoutDevices] = {};

        #pragma omp parallel for num_threads(n_active) schedule(static)
        for (int32_t idx = 0; idx < n_active; ++idx) {
            const int32_t g = active_gpus[idx];
            auto* rt_g = static_cast<KimiV7MoeRuntime*>(handles[g]);
            double st[3] = {0.0, 0.0, 0.0};
            const int32_t rc = kimi_v7_moe_forward_layer(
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
            if (gpu_sq2_ms[g] > max_sq2) max_sq2 = gpu_sq2_ms[g];
            if (gpu_fine_ms[g] > max_fine) max_fine = gpu_fine_ms[g];
            if (gpu_comp_ms[g] > max_gpu) max_gpu = gpu_comp_ms[g];
        }
        if (prof_on) {
            omp_elapsed_ms = now_ms() - t_omp0;
        }
    }

    // 3) 決定論的固定順 (`active_gpus[0..n_active-1]`, GPU 昇順) の厳密 `double` 累算 -> `float` 書出し
    //    各 GPU のピン留め出力 `h_y_pinned` から直接読み出し、余分なホスト memcpy を完全ゼロ化する。
    const double t_red0 = prof_on ? now_ms() : 0.0;
    if (n_active == 1) {
        const auto* rt0 = static_cast<const KimiV7MoeRuntime*>(handles[active_gpus[0]]);
        if (rt0->last_h_y_is_f16) {
            host_unpack_f16_to_f32(reinterpret_cast<const uint16_t*>(rt0->h_y_pinned), y_out, out_elems);
        } else {
            std::memcpy(y_out, rt0->h_y_pinned, out_elems * sizeof(float));
        }
    } else {
        const float* y_ptrs[kMaxMultiGpuFanoutDevices];
        bool y_is_f16[kMaxMultiGpuFanoutDevices];
        for (int32_t idx = 0; idx < n_active; ++idx) {
            const auto* rt_i = static_cast<const KimiV7MoeRuntime*>(handles[active_gpus[idx]]);
            y_ptrs[idx] = rt_i->h_y_pinned;
            y_is_f16[idx] = rt_i->last_h_y_is_f16;
        }
        const int32_t n_elems_i32 = static_cast<int32_t>(out_elems);
        if (use_async_opt && n_elems_i32 <= kMultiGpuAccumAvx2SingleThreadMaxElems) {
            reduce_multi_gpu_y_avx2_exact(y_ptrs, y_is_f16, n_active, n_elems_i32, y_out);
        } else {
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
                if (y_is_f16[0]) {
                    const uint16_t* __restrict__ src0 = reinterpret_cast<const uint16_t*>(y_ptrs[0]) + i_beg;
                    for (int32_t k = 0; k < tile_len; ++k) {
                        tile_acc[k] = static_cast<double>(host_f16_to_f32_scalar(src0[k]));
                    }
                } else {
                    const float* __restrict__ src0 = y_ptrs[0] + i_beg;
                    for (int32_t k = 0; k < tile_len; ++k) {
                        tile_acc[k] = static_cast<double>(src0[k]);
                    }
                }
                for (int32_t idx = 1; idx < n_active; ++idx) {
                    if (y_is_f16[idx]) {
                        const uint16_t* __restrict__ src = reinterpret_cast<const uint16_t*>(y_ptrs[idx]) + i_beg;
                        for (int32_t k = 0; k < tile_len; ++k) {
                            tile_acc[k] += static_cast<double>(host_f16_to_f32_scalar(src[k]));
                        }
                    } else {
                        const float* __restrict__ src = y_ptrs[idx] + i_beg;
                        for (int32_t k = 0; k < tile_len; ++k) {
                            tile_acc[k] += static_cast<double>(src[k]);
                        }
                    }
                }
                float* __restrict__ dst = y_out + i_beg;
                for (int32_t k = 0; k < tile_len; ++k) {
                    dst[k] = static_cast<float>(tile_acc[k]);
                }
            }
        }
    }

    if (prof_on) {
        const double t_end = now_ms();
        MoeFanoutProfCollector& p = moe_fanout_prof();
        ++p.calls;
        if (ran_async_hit_path) {
            ++p.async_hit_calls;
        } else {
            ++p.omp_fallback_calls;
        }
        p.prep_ms += (t_after_prep - t_wall0);
        p.launch_ms += launch_elapsed_ms;
        p.sync_ms += sync_elapsed_ms;
        p.omp_ms += omp_elapsed_ms;
        p.reduce_ms += (t_end - t_red0);
        p.wall_ms += (t_end - t_wall0);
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
    const bool is_full_sq4 = (rt->full_sq4_mode != 0);
    const int32_t hot_cap = rt->sq2_cache.hot_zone_slots();
    uint8_t* cache_vram_ptr = is_full_sq4 ? rt->d_full_sq4_cache : rt->d_sq2_cache;
    if (rt->sq2_cache_cap <= 0 || cache_vram_ptr == nullptr || hot_cap <= 0) {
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
    if (is_full_sq4 && use_rdma) {
        return -5;
    }
    int32_t chunk_cap = std::min(rt->max_slots, hot_cap);
    if (!is_full_sq4 && use_rdma) {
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
            const int32_t fetch_rc = is_full_sq4
                ? fetch_full_sq4_entries_to_vram(
                      rt,
                      sq2_path,
                      nullptr,
                      eff_layer,
                      chunk_misses.data(),
                      static_cast<int32_t>(chunk_misses.size()),
                      rt->d_full_sq4_cache,
                      true,
                      vram_hot_was_full,
                      &chunk_io_ms,
                      &chunk_h2d_ms)
                : fetch_sq2_entries_to_vram(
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

    // v6.9 Full-SQ4 背景 DRAM 先読み自動委譲: `rt->full_sq4_mode != 0` 時は
    // `layer_LL_h64sq2.bin + layer_LL_h64sq4_fine.bin` を並列読込・パックして `full_sq4_instance()` へ格納する!
    if (handle != nullptr) {
        auto* rt_chk = static_cast<KimiV7MoeRuntime*>(handle);
        if (rt_chk->full_sq4_mode != 0) {
            HostDramSq2Cache& full_dram = HostDramSq2Cache::full_sq4_instance();
            if (!full_dram.enabled() || !sq2_path || sq2_path[0] == '\0' || n_exps <= 0 || !exp_ids) {
                return 0;
            }
            const int32_t eff_l = (layer_idx > 0) ? layer_idx : parse_layer_idx_from_path(sq2_path);
            if (eff_l < 1 || eff_l >= kNumLayersTotal) return -1;
            if (rt_chk->has_pending_evict.load(std::memory_order_acquire)) {
                wait_pending_evict_for_layer(rt_chk, eff_l);
            }
            std::vector<int32_t> uniq;
            uniq.reserve(static_cast<size_t>(n_exps));
            for (int32_t i = 0; i < n_exps; ++i) {
                if (exp_ids[i] >= 0 && exp_ids[i] < kNumExpertsTotal) uniq.push_back(exp_ids[i]);
            }
            std::sort(uniq.begin(), uniq.end());
            uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
            std::vector<int32_t> to_load;
            int32_t already = 0;
            for (int32_t eid : uniq) {
                if (full_dram.contains(make_sq2_cache_key(eff_l, eid))) ++already;
                else to_load.push_back(eid);
            }
            if (out_already_cached_count) *out_already_cached_count = already;
            if (to_load.empty()) return 0;
            const int fd_sq2 = get_or_open_readonly_fd(nullptr, std::string(sq2_path));
            const std::string fine_p = derive_fine_path_from_sq2(rt_chk, sq2_path, nullptr, eff_l);
            const int fd_fine = fine_p.empty() ? -1 : get_or_open_readonly_fd(nullptr, fine_p);
            if (fd_sq2 < 0 || fd_fine < 0) return -3;
            const int32_t n_miss = static_cast<int32_t>(to_load.size());
            const int32_t n_thr = std::min<int32_t>(kWarmDramMaxIoThreads, n_miss);
            std::atomic<int32_t> loaded_a{0}, io_err_a{0};
            #pragma omp parallel num_threads(n_thr) if (n_thr > 1)
            {
                std::vector<uint8_t> sq2_b(kSq2ExpertStrideBytes);
                std::vector<uint8_t> fine_b(kFineExpertStrideBytes);
                std::vector<uint8_t> full_b(kFullSq4ExpertStrideBytes);
                #pragma omp for schedule(dynamic, 1)
                for (int32_t i = 0; i < n_miss; ++i) {
                    if (io_err_a.load(std::memory_order_relaxed) != 0) continue;
                    const int32_t eid = to_load[static_cast<size_t>(i)];
                    const off_t off_s = static_cast<off_t>(kHeaderBytes + static_cast<size_t>(eid) * kSq2ExpertStrideBytes);
                    const off_t off_f = static_cast<off_t>(kHeaderBytes + static_cast<size_t>(eid) * kFineExpertStrideBytes);
                    if (!pread_exact(fd_sq2, sq2_b.data(), kSq2ExpertStrideBytes, off_s) ||
                        !pread_exact(fd_fine, fine_b.data(), kFineExpertStrideBytes, off_f)) {
                        io_err_a.store(1, std::memory_order_relaxed);
                        continue;
                    }
                    advise_dontneed_slice(fd_sq2, off_s, kSq2ExpertStrideBytes);
                    advise_dontneed_slice(fd_fine, off_f, kFineExpertStrideBytes);
                    pack_sq2_and_fine_to_full_sq4(sq2_b.data(), fine_b.data(), full_b.data());
                    if (full_dram.insert_copy(make_sq2_cache_key(eff_l, eid), full_b.data(), kFullSq4ExpertStrideBytes)) {
                        loaded_a.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
            if (out_loaded_count) *out_loaded_count = loaded_a.load(std::memory_order_relaxed);
            return (io_err_a.load(std::memory_order_relaxed) != 0) ? -5 : 0;
        }
    }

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

    int fd_v8 = -1;
    const int32_t* v8_map_l = nullptr;
    if (handle != nullptr) {
        auto* rt_v8 = static_cast<KimiV7MoeRuntime*>(handle);
        if (rt_v8->v8mb_overlay_loaded != 0 && rt_v8->v8mb_layer_fds[eff_layer] > 0) {
            fd_v8 = rt_v8->v8mb_layer_fds[eff_layer];
            v8_map_l = rt_v8->v8mb_exp_to_slot.data() + static_cast<size_t>(eff_layer) * kNumExpertsTotal;
        }
    }

    std::vector<int32_t> to_load;
    to_load.reserve(uniq.size());
    int32_t already_cached = 0;
    for (int32_t eid : uniq) {
        const bool is_v8 = (v8_map_l != nullptr && v8_map_l[eid] >= 0);
        const uint64_t dkey = make_sq2_cache_key(eff_layer, eid) | (is_v8 ? kDramCacheV8MbKeyFlag : 0ULL);
        if (dram_cache.contains(dkey)) {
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

    #pragma omp parallel num_threads(n_threads) if (n_threads > 1)
    {
        std::vector<uint8_t> local_buf(kSq2ExpertStrideBytes);
        #pragma omp for schedule(dynamic, 1)
        for (int32_t i = 0; i < n_miss; ++i) {
            if (io_err.load(std::memory_order_relaxed) != 0) continue;
            const int32_t eid = to_load[static_cast<size_t>(i)];
            const int32_t v_slot = (v8_map_l != nullptr) ? v8_map_l[eid] : -1;
            const bool is_v8 = (fd_v8 > 0 && v_slot >= 0);
            const int use_fd = is_v8 ? fd_v8 : fd_sq2;
            const off_t off = is_v8
                ? static_cast<off_t>(kV8MbFileHeaderBytes + static_cast<size_t>(v_slot) * kSq2ExpertStrideBytes)
                : static_cast<off_t>(kHeaderBytes + static_cast<size_t>(eid) * kSq2ExpertStrideBytes);
            if (!pread_exact(use_fd, local_buf.data(), kSq2ExpertStrideBytes, off)) {
                io_err.store(1, std::memory_order_relaxed);
                continue;
            }
            advise_dontneed_slice(use_fd, off, kSq2ExpertStrideBytes);
            const uint64_t dkey = make_sq2_cache_key(eff_layer, eid) | (is_v8 ? kDramCacheV8MbKeyFlag : 0ULL);
            if (dram_cache.insert_copy(dkey, local_buf.data(), kSq2ExpertStrideBytes)) {
                loaded_atomic.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }

    if (out_loaded_count) *out_loaded_count = loaded_atomic.load(std::memory_order_relaxed);
    return (io_err.load(std::memory_order_relaxed) != 0) ? -5 : 0;
}

// 状態駆動・引き算スパース SQ2 活性ニューロン数 (`sq2_active_neurons`) を設定する (オプトイン)。
//   - `active_neurons <= 0`: 従来の Dense SQ2 経路 (全 3,072 ニューロン一括 W1+W3+W2) へ復帰。
//   - `1..3072`: 64 の倍数へ切り上げて引き算スパース SQ2 経路を有効化し、初回のみ作業領域 (4.5 MiB) を確保。
//     (`3072` 明示指定時は全ニューロン選出のスパース経路を実行し、Gate-1 Dense 一致検証に用いる。)
int32_t kimi_v7_moe_set_sq2_active_neurons(void* handle, int32_t active_neurons) {
    if (!handle) return -1;
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    if (active_neurons <= 0) {
        rt->sq2_active_neurons = 0;
        return 0;
    }
    int32_t eff = ((active_neurons + kSq2SparseNeuronsPerCta - 1) / kSq2SparseNeuronsPerCta) *
                  kSq2SparseNeuronsPerCta;
    if (eff > kFfnNeurons) {
        eff = kFfnNeurons;
    }
    if (rt->d_sparse_u == nullptr || rt->d_act_sparse == nullptr) {
        cudaSetDevice(rt->gpu_idx);
        const size_t u_bytes =
            static_cast<size_t>(kMaxGroupedUniqueExps) * static_cast<size_t>(kFfnNeurons) * sizeof(uint16_t);
        const size_t a_bytes =
            static_cast<size_t>(kMaxGroupedActivePairs) * static_cast<size_t>(kFfnNeurons) * sizeof(float);
        if (rt->d_sparse_u == nullptr && cudaMalloc(&rt->d_sparse_u, u_bytes) != cudaSuccess) {
            return -2;
        }
        if (rt->d_act_sparse == nullptr && cudaMalloc(&rt->d_act_sparse, a_bytes) != cudaSuccess) {
            cudaFree(rt->d_sparse_u);
            rt->d_sparse_u = nullptr;
            return -3;
        }
    }
    rt->sq2_active_neurons = eff;
    return 0;
}

int32_t kimi_v7_moe_get_sq2_active_neurons(const void* handle) {
    if (!handle) return -1;
    return static_cast<const KimiV7MoeRuntime*>(handle)->sq2_active_neurons;
}

// 層別の引き算スパース SQ2 活性ニューロン数スケジュール (`active_neurons_93[93]`) を設定する (Item 2)。
// 各層値: 0=global `sq2_active_neurons` を継承, <0=Dense 3,072 を強制, >0=64 倍数丸め Sparse M_sub。
int32_t kimi_v7_moe_set_layer_sq2_schedule(void* handle, const int32_t* active_neurons_93) {
    if (!handle) return -1;
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    if (active_neurons_93 == nullptr) {
        std::memset(rt->layer_sq2_active_neurons, 0, sizeof(rt->layer_sq2_active_neurons));
        return 0;
    }
    bool need_sparse_bufs = false;
    int32_t parsed[kNumLayersTotal] = {};
    for (int32_t il = 0; il < kNumLayersTotal; ++il) {
        const int32_t v = active_neurons_93[il];
        if (v < 0) {
            parsed[il] = -1;
        } else if (v == 0) {
            parsed[il] = 0;
        } else {
            int32_t eff = ((v + kSq2SparseNeuronsPerCta - 1) / kSq2SparseNeuronsPerCta) * kSq2SparseNeuronsPerCta;
            if (eff > kFfnNeurons) eff = kFfnNeurons;
            parsed[il] = eff;
            need_sparse_bufs = true;
        }
    }
    if (need_sparse_bufs && (rt->d_sparse_u == nullptr || rt->d_act_sparse == nullptr)) {
        const int32_t prev = rt->sq2_active_neurons;
        const int32_t alloc_rc = kimi_v7_moe_set_sq2_active_neurons(handle, kSq2SparseNeuronsPerCta);
        rt->sq2_active_neurons = prev;
        if (alloc_rc != 0) return alloc_rc;
    }
    std::memcpy(rt->layer_sq2_active_neurons, parsed, sizeof(parsed));
    return 0;
}

// Tier-3 冷ミスを揮発 Scratch Tail のみへ逃がし 45 GiB Hot Zone を非汚染に保つフラグを設定する。
int32_t kimi_v7_moe_set_sq2_scratch_only_miss(void* handle, int32_t enable) {
    if (!handle) return -1;
    static_cast<KimiV7MoeRuntime*>(handle)->sq2_scratch_only_miss = (enable != 0) ? 1 : 0;
    return 0;
}

// RDMA Fine ギャップ結合パラメータ (`max_gap <= 0` で非結合、Gate-1 厳密比較用) を設定する。
int32_t kimi_v7_moe_set_rdma_fine_coalesce_params(void* handle, int32_t max_gap_neurons, int32_t max_span_neurons) {
    if (!handle) return -1;
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    rt->rdma_fine_coalesce_max_gap = max_gap_neurons;
    rt->rdma_fine_coalesce_max_span =
        (max_span_neurons > 0) ? std::min<int32_t>(max_span_neurons, kFfnNeurons) : kDefaultRdmaFineCoalesceMaxSpan;
    return 0;
}

// GPU ニューロン活性異常モニタ (Item 9) を有効化/無効化し、デバイス統計領域をリセットする。
int32_t kimi_v7_moe_set_anomaly_monitor(void* handle, int32_t enable, float spike_thresh) {
    if (!handle) return -1;
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    rt->anomaly_spike_thresh = (spike_thresh > 0.0f) ? spike_thresh : kDefaultNeuronSpikeThresh;
    if (enable == 0) {
        rt->anomaly_monitor_enabled = 0;
        return 0;
    }
    cudaSetDevice(rt->gpu_idx);
    if (rt->d_anomaly_dev == nullptr) {
        if (cudaMalloc(&rt->d_anomaly_dev, sizeof(KimiNeuronAnomalyDevice)) != cudaSuccess) {
            return -2;
        }
    }
    rt->anomaly_monitor_enabled = 1;
    KimiNeuronAnomalyDevice init_st{};
    init_st.max_top1_ratio_bits = 0u;
    init_st.max_l2_norm_bits = 0u;
    const float one_f = 1.0f;
    std::memcpy(&init_st.min_active_frac_bits, &one_f, sizeof(float));
    cudaStreamSynchronize(rt->stream);
    cudaMemcpy(rt->d_anomaly_dev, &init_st, sizeof(init_st), cudaMemcpyHostToDevice);
    return 0;
}

int32_t kimi_v7_moe_reset_anomaly_stats(void* handle) {
    if (!handle) return -1;
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    if (rt->d_anomaly_dev == nullptr) return 0;
    cudaSetDevice(rt->gpu_idx);
    KimiNeuronAnomalyDevice init_st{};
    init_st.max_top1_ratio_bits = 0u;
    init_st.max_l2_norm_bits = 0u;
    const float one_f = 1.0f;
    std::memcpy(&init_st.min_active_frac_bits, &one_f, sizeof(float));
    cudaStreamSynchronize(rt->stream);
    cudaMemcpy(rt->d_anomaly_dev, &init_st, sizeof(init_st), cudaMemcpyHostToDevice);
    return 0;
}

int32_t kimi_v7_moe_get_anomaly_stats(void* handle, KimiNeuronAnomalySummary* out_summary) {
    if (!handle || !out_summary) return -1;
    std::memset(out_summary, 0, sizeof(*out_summary));
    out_summary->min_active_frac = 1.0f;
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    if (rt->d_anomaly_dev == nullptr || rt->anomaly_monitor_enabled == 0) return 0;
    cudaSetDevice(rt->gpu_idx);
    KimiNeuronAnomalyDevice dev_st{};
    if (cudaMemcpyAsync(&dev_st, rt->d_anomaly_dev, sizeof(dev_st), cudaMemcpyDeviceToHost, rt->stream) != cudaSuccess ||
        cudaStreamSynchronize(rt->stream) != cudaSuccess) {
        return -2;
    }
    std::memcpy(&out_summary->max_top1_energy_ratio, &dev_st.max_top1_ratio_bits, sizeof(float));
    std::memcpy(&out_summary->max_l2_norm, &dev_st.max_l2_norm_bits, sizeof(float));
    std::memcpy(&out_summary->min_active_frac, &dev_st.min_active_frac_bits, sizeof(float));
    out_summary->observed_rows = static_cast<int32_t>(dev_st.observed_rows);
    out_summary->spike_rows = static_cast<int32_t>(dev_st.spike_rows);
    out_summary->collapse_rows = static_cast<int32_t>(dev_st.collapse_rows);
    return 0;
}

// Wave V8 (Items 7 & 8): 非破壊ローカル `KISNV8MB` Candidate-D ホットオーバーレイディレクトリを登録する。
//   - `overlay_dir == nullptr` または空文字: オーバーレイを解除 (全 FD を閉じて既存 V7 経路へ復帰)。
//   - 指定時: 各層 `layer_XX_v8mb.bin` の 4 KiB ヘッダと `exp_ids[]` を読込検証し、
//     以降の SQ2 ミス・プレウォームで該当ホットエキスパートを透過的にローカル NVMe から直接ロードする。
int32_t kimi_v7_moe_set_v8mb_overlay_dir(void* handle, const char* overlay_dir) {
    if (!handle) return -1;
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    for (int32_t l = 0; l < kNumLayersTotal; ++l) {
        if (rt->v8mb_layer_fds[l] > 0) {
            close(rt->v8mb_layer_fds[l]);
            rt->v8mb_layer_fds[l] = -1;
        }
    }
    rt->v8mb_overlay_loaded = 0;
    rt->v8mb_loaded_experts = 0;
    rt->v8mb_runtime_loads = 0;
    rt->v8mb_exp_to_slot.assign(static_cast<size_t>(kNumLayersTotal) * kNumExpertsTotal, -1);

    if (overlay_dir == nullptr || overlay_dir[0] == '\0') {
        return 0;
    }

    int32_t layers_found = 0;
    int64_t total_exps = 0;
    uint8_t hdr_page[kV8MbFileHeaderBytes];
    for (int32_t il = 1; il < kNumLayersTotal; ++il) {
        char path[512];
        std::snprintf(path, sizeof(path), "%s/layer_%02d_v8mb.bin", overlay_dir, il);
        const int fd = open(path, O_RDONLY);
        if (fd < 0) continue;
        if (!pread_exact(fd, hdr_page, kV8MbFileHeaderBytes, 0)) {
            close(fd);
            return -2;
        }
        uint32_t magic = 0, version = 0;
        int32_t f_layer = 0, n_exps = 0, slot_bytes = 0, n_q4 = 0, n_q2 = 0;
        std::memcpy(&magic, hdr_page + 0, 4);
        std::memcpy(&version, hdr_page + 4, 4);
        std::memcpy(&f_layer, hdr_page + 8, 4);
        std::memcpy(&n_exps, hdr_page + 12, 4);
        std::memcpy(&slot_bytes, hdr_page + 16, 4);
        std::memcpy(&n_q4, hdr_page + 20, 4);
        std::memcpy(&n_q2, hdr_page + 24, 4);
        if (magic != kV8MbFileMagic || version != kV8MbFormatVersion || f_layer != il ||
            n_exps <= 0 || n_exps > kNumExpertsTotal ||
            slot_bytes != static_cast<int32_t>(kSq2ExpertStrideBytes) ||
            n_q4 != kV8MbNeuronsQ4 || n_q2 != kV8MbNeuronsQ2) {
            close(fd);
            return -3;
        }
        const int32_t* exp_ids = reinterpret_cast<const int32_t*>(hdr_page + 64);
        int32_t* map_l = rt->v8mb_exp_to_slot.data() + static_cast<size_t>(il) * kNumExpertsTotal;
        for (int32_t j = 0; j < n_exps; ++j) {
            const int32_t eid = exp_ids[j];
            if (eid >= 0 && eid < kNumExpertsTotal) {
                map_l[eid] = j;
                ++total_exps;
            }
        }
        rt->v8mb_layer_fds[il] = fd;
        ++layers_found;
    }
    if (layers_found == 0) {
        return -4;
    }
    rt->v8mb_overlay_loaded = 1;
    rt->v8mb_loaded_experts = total_exps;
    return layers_found;
}

int64_t kimi_v7_moe_get_v8mb_runtime_loads(const void* handle) {
    if (!handle) return -1;
    return static_cast<const KimiV7MoeRuntime*>(handle)->v8mb_runtime_loads;
}

// ============================================================================
// Selectable Full 4-bit Nested H64-SQ4 (全 3,072 ニューロン) リファレンスモード C ABI
// ============================================================================

// オプトイン: Full 4-bit Nested H64-SQ4 モードを切り替える (`enabled != 0` で有効、既定 0 = OFF)。
// モードが変化した場合はストリーム同期後に既存 VRAM LRU バッファを安全解放し、
// 新モードのストライドでの `kimi_v7_moe_init_expert_lru_cache()` 再初期化を前提とする。
// Zero-Param 補正オートマトン v2 用: 末尾プローブ時の Tier-0 ニューロン遮断を O(1) 切替 (追加 RAM 0 B)。
// FWHT-64 相似位相変調 (PM6_Sim: R_{-theta} o MoE o R_{+theta}) を O(1) 切替 (追加 RAM 0 B、ノルム 100% 保存)。
int32_t kimi_v7_moe_set_phase_mod(void* handle, float theta_rad) {
    if (!handle) return -1;
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    if (theta_rad == 0.0f) {
        rt->pm_cos = 1.0f;
        rt->pm_sin = 0.0f;
    } else {
        rt->pm_cos = std::cos(theta_rad);
        rt->pm_sin = std::sin(theta_rad);
    }
    return 0;
}

int32_t kimi_v7_moe_set_tier0_drop(void* handle, int32_t enabled) {
    if (!handle) return -1;
    static_cast<KimiV7MoeRuntime*>(handle)->tier0_drop_mode = (enabled != 0) ? 1 : 0;
    return 0;
}

// Zero-Param 補正オートマトン v2 用: `d_sq2_cache` を一切解放・汚染せずに単一ステップの
// ビット厳密 Full 4-bit Nested H64-SQ4 ロスレス補正を有効化/解除する (オプトイン、既定 0)。
int32_t kimi_v7_moe_set_ondemand_full_sq4(void* handle, int32_t enabled) {
    if (!handle) return -1;
    static_cast<KimiV7MoeRuntime*>(handle)->ondemand_full_sq4 = (enabled != 0) ? 1 : 0;
    return 0;
}

// V9 縮小行列エラー検知用: プローブ時に上位 N ニューロン (64 単位) のみ計算 (0=全ニューロン, 追加 RAM 0 GiB)。
int32_t kimi_v7_moe_set_probe_sub_ff(void* handle, int32_t sub_ff) {
    if (!handle) return -1;
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    if (sub_ff <= 0) {
        rt->probe_sub_ff = 0;
        return 0;
    }
    int32_t aligned = (sub_ff / kProbeSubFfAlignNeurons) * kProbeSubFfAlignNeurons;
    if (aligned < kMinProbeSubFfNeurons) aligned = kMinProbeSubFfNeurons;
    if (aligned > kFfnNeurons) aligned = kFfnNeurons;
    rt->probe_sub_ff = aligned;
    return 0;
}

// V9 部分層 STATE-2 補正用: オンデマンド Full-SQ4 を適用する MoE 層範囲 [start_layer, end_layer] (1..92) を指定する。
int32_t kimi_v7_moe_set_ondemand_full_sq4_layers(void* handle, int32_t start_layer, int32_t end_layer) {
    if (!handle) return -1;
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    int32_t s = std::max(kFirstMoeLayerIdx, std::min(kLastMoeLayerIdx, start_layer));
    int32_t e = std::max(kFirstMoeLayerIdx, std::min(kLastMoeLayerIdx, end_layer));
    if (s > e) {
        rt->ondemand_full_sq4_start_layer = kLastMoeLayerIdx + 1;
        rt->ondemand_full_sq4_end_layer = kFirstMoeLayerIdx - 1;
    } else {
        rt->ondemand_full_sq4_start_layer = s;
        rt->ondemand_full_sq4_end_layer = e;
    }
    return 0;
}

int32_t kimi_v7_moe_set_full_sq4_mode(void* handle, int32_t enabled) {
    if (!handle) return -1;
    auto* rt = static_cast<KimiV7MoeRuntime*>(handle);
    const int32_t next_mode = (enabled != 0) ? 1 : 0;
    if (rt->full_sq4_mode != next_mode) {
        cudaSetDevice(rt->gpu_idx);
        if (rt->stream) {
            cudaStreamSynchronize(rt->stream);
        }
        free_expert_lru_buffers(rt);
        rt->sq2_lru_hits = 0;
        rt->sq2_lru_misses = 0;
        rt->fine_lru_hits = 0;
        rt->fine_lru_misses = 0;
        rt->full_sq4_mode = next_mode;
    }
    return 0;
}

int32_t kimi_v7_moe_get_full_sq4_mode(const void* handle) {
    if (!handle) return -1;
    return static_cast<const KimiV7MoeRuntime*>(handle)->full_sq4_mode;
}

// オプトイン: プロセス共有 Host DRAM Full-SQ4 ステージングキャッシュを初期化する (既定 0 = OFF・0 B)。
// `max_experts == 0` で解放、`> 0` で `max_experts * 17,547,264 B` (16.734 MiB/exp) を確保する。
int32_t kimi_v7_moe_init_dram_full_sq4_cache(int32_t max_experts) {
    return HostDramSq2Cache::full_sq4_instance().init(max_experts, kFullSq4ExpertStrideBytes);
}

int32_t kimi_v7_moe_get_dram_full_sq4_stats(
    int32_t* out_cap_experts,
    int32_t* out_used_experts,
    int64_t* out_hits,
    int64_t* out_misses) {
    HostDramSq2Cache::full_sq4_instance().get_stats(
        out_cap_experts, out_used_experts, out_hits, out_misses);
    return 0;
}

}  // extern "C"
