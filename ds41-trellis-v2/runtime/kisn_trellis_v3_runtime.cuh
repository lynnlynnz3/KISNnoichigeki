// SPDX-License-Identifier: MIT
// ============================================================================
// KISN Unified KTR2 / KTR3 Bitshift Trellis + 汎用 GPU オートマトン ランタイム統合ヘッダ
// (1x DGX Spark sm_121a / 4x V100 32GB sm_70 / 6x V100 + 2x RTX 3090 共通)
//
// このファイルの責務 (Responsibility):
//   1. 既存の `KTR2` (`trellis-LXX.bin`, エキスパート均一レート) と新設の `KTR3`
//      (256 ニューロンブロック単位の混合レート + `mode=0` 削除スキップ + `k=6 3.00b`) の
//      両バイナリフォーマットを自動判別し、1 つのランタイムで透過実行する。
//   2. 3 つのメモリ配置モード (マルチ GPU EP + Shared-Expert 重畳 / 100% Zero-SSD 常駐 /
//      ハイブリッド RAM ロック + CLOCK-LRU) を KTR2 / KTR3 の両方で提供する。
//   3. オプトイン環境変数 `LLAMA_TRELLIS_AUTOMATON=1` 設定時のみ、汎用 GPU オートマトン
//      (`kisn_auto::UniversalAutomaton`) の状態に従い、中間層かつ `PROSE_BODY` 時限定で
//      W1 ゲートエネルギーが極小の末尾ブロック (`W3 + W2`) を安全スキップする。
//      (既定は 0 = 全アクティブブロック 100% 実行)。
//
//   4. オプトイン環境変数 `LLAMA_TRELLIS_BUS_PRIO=1` 設定時のみ、オートマトン連動の
//      実ハードウェア帯域優先制御 (CUDA High/Low 優先度ストリーム分離・P0 実ミス即優先
//      / P1 空き帯域専用 NVMe 先読み調停・P0 ピンポン同期待ち除去) を有効化する。
//      (既定は 0 = 従来動作を 100% 維持)。
//
// ここでは扱わないこと (Out of Scope):
//   - 環境変数 `LLAMA_UNIT_GPU_TRELLIS_DIR` 未設定時の無劣化 MXFP4 パス変更。
//   - オフライン量子化エンコード (`encoder/ktr3_codec.py` の責務)。
// ============================================================================

#pragma once

#include "../cuda/kisn_trellis_v3_l10.cuh"
#include "../cuda/kisn_universal_automaton.cuh"
#include "kisn_ktr4_ecc.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace kisn_trellis_rt {

// ============================================================================
// バイナリフォーマット・既定値定数（すべて単位付き）
// ============================================================================
constexpr uint32_t kTrellisFileMagicV2 = 0x4B545232u;  // "KTR2"
constexpr uint32_t kTrellisFileVersionV2 = 2u;
constexpr size_t kTrellisHeaderBytesV2 = 4096u;        // [bytes]

constexpr uint32_t kTrellisFileMagicV3 = 0x4B545233u;  // "KTR3"
constexpr uint32_t kTrellisFileVersionV3 = 3u;
constexpr size_t kTrellisHeaderBytesV3 = 32768u;       // [bytes]
constexpr int kKtr3MaxExperts = 1024;                  // DS41=384, Kimi=896 まで収容

constexpr int kMaxLayers = 128;                        // DS41=40, Kimi=93 まで収容
constexpr int kMaxDevices = 16;
constexpr int kMaxChunkTokens = 32;                    // 32 tok x Top-6 = 192 pairs/chunk
constexpr int kMaxTopK = 16;
constexpr int kMaxChunkPairs = kMaxChunkTokens * kMaxTopK;
constexpr int kHybridLruSlotsPerLayer = 12;
constexpr int kEpTargetGridBlocks = 288;
constexpr size_t kEpMainReserveBytes = 2600ULL * 1024ULL * 1024ULL;    // [bytes]
constexpr size_t kEpWorkerReserveBytes = 1200ULL * 1024ULL * 1024ULL;  // [bytes]
constexpr size_t kLruStageMaxExpertBytes = 20ULL * 1024ULL * 1024ULL;  // 3.0b 最大 ~13 MiB + 余裕 [bytes]
constexpr size_t kLayerLoadStreamChunkBytes = 64ULL * 1024ULL * 1024ULL; // 層ロード時の UMA スパイク抑止チャンク [bytes]
constexpr int kDefaultExpectedLayers = 40;
constexpr double kDefaultCacheGb = 0.0;
constexpr float kDefaultAutoMinEnergyFrac = 0.01f;
constexpr int kDefaultAutoMaxSkipBlocks = 1;

// ハードウェア帯域優先制御 (LLAMA_TRELLIS_BUS_PRIO=1) 用定数
constexpr int kBusP0StageBufCount = 2;              // P0 実ミス用ピンポン転送バッファ面数 [buffers]
constexpr size_t kBusP1QueueMaxHints = 4u;          // P1 空き帯域先読みキュー最大保持数 [hints]
constexpr int kDefaultBusP1MinHits = 2;             // L->L+1 コールド遷移を P1 先読み対象とする最小観測回数 [hits]
constexpr int kDefaultBusP1MaxHintsPerLayer = 1;    // 1 層の隙間ウィンドウで発行する最大 P1 ヒント数 [hints/layer]
constexpr int kBusColdTransSlots = 4;               // 1 エキスパート当たりの L->L+1 コールド遷移候補保持枠 [slots]
constexpr uint64_t kBusStatsLogIntervalSteps = 256u; // 帯域統計ログ出力間隔 [decode steps]

// オプトイン自前ルーティング頻度記録 (LLAMA_TRELLIS_DUMP_ROUTING_COUNTS=/path/to/counts.txt) 用定数
//   - 無設定時は GPU メモリ確保・カーネル起動ともに完全ゼロ (既定 OFF)。
//   - 出力ファイルは .tmp 経由の rename で原子的更新する。
constexpr int kRoutingDumpBlockThreads = 128;              // 頻度加算カーネルのスレッド数/ブロック [threads]
constexpr int kRoutingDumpPrefillFlushMinTokens = 16;      // Prefill チャンク末尾で即時フラッシュする最小トークン数 [tokens]
constexpr uint64_t kRoutingDumpDecodeFlushStride = 256u;   // Decode 時の定期フラッシュ間隔 [tokens]

// オプトイン Grouped-Expert バッチ KTR3 (LLAMA_TRELLIS_GROUPED_BATCH=1) 用定数
//   - 既定 OFF (0): 従来のペア単位 GEMV パスを 100% 維持する。
//   - ON (1): n_tokens >= 2 (長文 Prefill / カメラ画像 250-500 tok / DSpark T=5 検証) で
//     同一エキスパートを引いたトークンを最大 8 トークン/タイルへ束ね、DRAM 重み読込を大幅削減する。
//   - n_tokens == 1 (純 AR デコード) は従来どおり CUDA Graph 対応パスをそのまま通る。
constexpr bool kDefaultGroupedBatchEnabled = false;        // 既定 OFF (オプトイン規約)
constexpr int  kGroupMaxChunkTokens = 512;                 // 単一 GPU グループチャンク上限 [tokens] (-ub 512 一括対応)
constexpr int  kGroupEpMaxChunkTokens = 256;               // マルチ GPU EP グループチャンク上限 [tokens]
constexpr int  kGroupMaxPairsCap = 4096;                   // 1 チャンク内ペア数上限 [pairs] (DS41 512x6=3072, Kimi 512x8=4096)
constexpr int  kGroupBuilderBlockThreads = 256;            // GPU 1 ブロックグルーパーのスレッド数 [threads]

struct TrellisLayerFileHeaderV2 {
    uint32_t magic;
    uint32_t version;
    int32_t layer_idx;
    int32_t n_experts;
    int32_t hidden_dim;
    int32_t ffn_dim;
    uint32_t reserved0;
    uint32_t reserved1;
    uint8_t expert_modes[384];
    uint8_t expert_pin_flag[384];
    uint64_t expert_offsets[385];
};
static_assert(sizeof(TrellisLayerFileHeaderV2) <= kTrellisHeaderBytesV2, "KTR2 header exceeds 4 KiB");

struct TrellisLayerFileHeaderV3 {
    uint32_t magic;
    uint32_t version;
    int32_t layer_idx;
    int32_t n_experts;
    int32_t hidden_dim;
    int32_t ffn_dim;
    int32_t block_neurons;
    int32_t n_blocks;
    int32_t fwht_in_size;
    int32_t fwht_mid_size;
    uint8_t expert_pin_flag[kKtr3MaxExperts];
    uint8_t block_modes[kKtr3MaxExperts][kisn_trellis::kMaxBlocksPerExpert];
    uint64_t expert_offsets[kKtr3MaxExperts + 1];
};
static_assert(sizeof(TrellisLayerFileHeaderV3) <= kTrellisHeaderBytesV3, "KTR3 header exceeds 32 KiB");

#define KTR_CUDA_CHECK(call)                                                                     \
    do {                                                                                         \
        cudaError_t err__ = (call);                                                              \
        if (err__ != cudaSuccess) {                                                              \
            std::fprintf(stderr, "[KISN_TRELLIS_V3] CUDA error %s at %s:%d\n",                   \
                         cudaGetErrorString(err__), __FILE__, __LINE__);                         \
            std::abort();                                                                        \
        }                                                                                        \
    } while (0)

inline void pread_exact(int fd, void* dst, size_t n_bytes, off_t offset) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < n_bytes) {
        const ssize_t r = ::pread(fd, p + done, n_bytes - done, offset + static_cast<off_t>(done));
        if (r <= 0) {
            std::fprintf(stderr, "[KISN_TRELLIS_V3] pread failed at off=%lld done=%zu/%zu\n",
                         static_cast<long long>(offset), done, n_bytes);
            std::abort();
        }
        done += static_cast<size_t>(r);
    }
}

inline void launch_fwht_dispatch(const float* d_in, float* d_out, int n_rows, int n_cols, int fwht_sz, cudaStream_t st) {
    const int grid = n_rows * (n_cols / fwht_sz);
    if (fwht_sz == 1024) {
        kisn_trellis::kernel_fwht_f32<1024><<<grid, 512, 0, st>>>(d_in, d_out, n_cols);
    } else if (fwht_sz == 512) {
        kisn_trellis::kernel_fwht_f32<512><<<grid, 256, 0, st>>>(d_in, d_out, n_cols);
    } else if (fwht_sz == 256) {
        kisn_trellis::kernel_fwht_f32<256><<<grid, 128, 0, st>>>(d_in, d_out, n_cols);
    } else {
        kisn_trellis::kernel_fwht_f32<64><<<grid, 32, 0, st>>>(d_in, d_out, n_cols);
    }
}

struct PerDeviceScratch {
    bool initialized = false;
    int device_id = -1;
    cudaStream_t ep_stream = nullptr;
    kisn_trellis::TrellisLutTable luts{};
    float* d_x_rot = nullptr;
    float* d_gu_out = nullptr;
    float* d_act = nullptr;
    float* d_act_rot = nullptr;
    float* d_ep_out = nullptr;
    // KTR2 バッチ記述子
    kisn_trellis::TrellisBatchItem* d_items_gu = nullptr;
    kisn_trellis::TrellisBatchItem* d_items_dn = nullptr;
    kisn_trellis::TrellisBatchItem* h_items_gu_pinned = nullptr;
    kisn_trellis::TrellisBatchItem* h_items_dn_pinned = nullptr;
    // KTR3 バッチ記述子: [0..n_pairs-1] = W1, [n_pairs..2*n_pairs-1] = W3 の連続配置により
    // 1 段融合 (2*n_pairs 一括) と 2 段ゲート (W1 -> gate_mask -> W3) を追加コピーゼロで共用する。
    kisn_trellis::Ktr3BatchItem* d_ktr3_gu = nullptr;   // [kMaxChunkPairs * 2]
    kisn_trellis::Ktr3BatchItem* d_ktr3_dn = nullptr;   // [kMaxChunkPairs]
    kisn_trellis::Ktr3BatchItem* h_ktr3_gu_pinned = nullptr;
    kisn_trellis::Ktr3BatchItem* h_ktr3_dn_pinned = nullptr;
    // 共通ステージング
    int32_t* h_ids_pinned = nullptr;
    float* h_x_rot_pinned = nullptr;
    float* h_ep_out_pinned = nullptr;
    uint8_t* h_stage_pinned = nullptr;
    // ハードウェア帯域優先制御 (BUS_PRIO=1) 用リソース:
    //   - p1_prefetch_stream は GPU ハードウェア最低優先度 (least_priority) で生成し、
    //     メイン推論ストリームと LPDDR5x/HBM 帯域が競合した際は常にメイン側を優先させる。
    //   - h_p0_stage_pinned[0..1] は P0 実ミス専用ピンポン領域 (h_p0_stage_pinned[0] は h_stage_pinned と共用)。
    //   - h_p1_stage_pinned は P1 先読みワーカー専用領域 (P0 とは一切共有しない)。
    int stream_prio_least = 0;
    int stream_prio_greatest = 0;
    cudaStream_t p1_prefetch_stream = nullptr;
    cudaEvent_t p1_stage_done_ev = nullptr;
    bool p1_stage_used = false;
    uint8_t* h_p1_stage_pinned = nullptr;
    uint8_t* h_p0_stage_pinned[kBusP0StageBufCount] = {};
    cudaEvent_t p0_stage_done_ev[kBusP0StageBufCount] = {};
    bool p0_stage_used[kBusP0StageBufCount] = {};
    int p0_stage_next_idx = 0;

    // Grouped-Expert バッチ KTR3 (LLAMA_TRELLIS_GROUPED_BATCH=1) 専用スクラッチ (遅延確保・未設定時 0 B)
    //   - 所有権: デバイス ds が所有し、n_tokens >= 2 の KTR3 実行時のみ呼び出し元ストリーム上で使用する。
    //   - d_grp_gu_out ([kGroupMaxPairsCap * 2, M]) は SwiGLU 完了後に d_act_rot 出力先として再利用する。
    bool grp_initialized = false;
    bool grp_ep_out_initialized = false;
    float* d_grp_x_rot = nullptr;                          // [kGroupMaxChunkTokens, D]
    float* d_grp_gu_out = nullptr;                         // [kGroupMaxPairsCap * 2, M] (FWHT 後は d_act_rot 兼用)
    float* d_grp_act = nullptr;                            // [kGroupMaxPairsCap, M]
    float* d_grp_ep_out = nullptr;                         // [kGroupMaxPairsCap, D] (EP 専用)
    float* h_grp_x_rot_pinned = nullptr;                   // [kGroupEpMaxChunkTokens, D] (EP 専用)
    float* h_grp_ep_out_pinned = nullptr;                  // [kGroupMaxPairsCap, D] (EP 専用)
    kisn_trellis::Ktr3GroupTile* d_grp_tiles_gu = nullptr; // [kGroupMaxPairsCap * 2]
    kisn_trellis::Ktr3GroupTile* d_grp_tiles_dn = nullptr; // [kGroupMaxPairsCap]
    kisn_trellis::Ktr3GroupTile* h_grp_tiles_gu_pinned = nullptr;
    kisn_trellis::Ktr3GroupTile* h_grp_tiles_dn_pinned = nullptr;
    int32_t* h_grp_ids_pinned = nullptr;                   // [kGroupMaxPairsCap]
    int* d_grp_n_tiles_gu = nullptr;                       // [1] GPU グルーパー確定 GU タイル数
    int* d_grp_n_tiles_dn = nullptr;                       // [1] GPU グルーパー確定 DOWN タイル数
};

// KTR2 用 GPU 記述子構築 (CPU 同期 0 回・CUDA Graph 対応)
__global__ void kernel_build_ktr2_items_gpu(
    const int32_t* __restrict__ d_ids,
    uint8_t* const* __restrict__ d_exp_ptrs,
    const uint8_t* __restrict__ d_exp_modes,
    const float* __restrict__ d_x_rot,
    float* __restrict__ d_gu_out,
    const float* __restrict__ d_act_rot,
    float* __restrict__ d_out,
    kisn_trellis::TrellisBatchItem* __restrict__ d_items_gu,
    kisn_trellis::TrellisBatchItem* __restrict__ d_items_dn,
    int n_pairs,
    int top_k,
    int D,
    int M) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_pairs) return;
    const int tok = p / top_k;
    const int e = d_ids[p];
    uint8_t* const base_ptr = d_exp_ptrs[e];
    const uint8_t md = d_exp_modes[e];
    const uint32_t k_bits = static_cast<uint32_t>(kisn_trellis::mode_to_k_bits(md));
    const uint32_t wps = (static_cast<uint32_t>(kisn_trellis::kStripRows) * k_bits) / 32u;

    const size_t rs_gu = static_cast<size_t>(M / kisn_trellis::kStripRows);
    const size_t cw_gu = static_cast<size_t>((D / kisn_trellis::kVDimUnified) / kisn_trellis::kWarpSize);
    const size_t sc_gu = rs_gu * cw_gu * static_cast<size_t>(kisn_trellis::kWarpSize) * 2u;
    const size_t woff_gu = (sc_gu + 127u) & ~static_cast<size_t>(127u);
    const size_t wb_gu = rs_gu * cw_gu * static_cast<size_t>(wps) * static_cast<size_t>(kisn_trellis::kWarpSize) * 4u;
    const size_t tot_gu = (woff_gu + wb_gu + 127u) & ~static_cast<size_t>(127u);

    const size_t rs_dn = static_cast<size_t>(D / kisn_trellis::kStripRows);
    const size_t cw_dn = static_cast<size_t>((M / kisn_trellis::kVDimUnified) / kisn_trellis::kWarpSize);
    const size_t sc_dn = rs_dn * cw_dn * static_cast<size_t>(kisn_trellis::kWarpSize) * 2u;
    const size_t woff_dn = (sc_dn + 127u) & ~static_cast<size_t>(127u);

    const float* x_ptr = d_x_rot + static_cast<size_t>(tok) * static_cast<size_t>(D);
    d_items_gu[p * 2 + 0] = {
        x_ptr, base_ptr, d_gu_out + static_cast<size_t>(p * 2 + 0) * static_cast<size_t>(M),
        static_cast<uint32_t>(woff_gu), md, static_cast<uint8_t>(wps)};
    d_items_gu[p * 2 + 1] = {
        x_ptr, base_ptr + tot_gu, d_gu_out + static_cast<size_t>(p * 2 + 1) * static_cast<size_t>(M),
        static_cast<uint32_t>(woff_gu), md, static_cast<uint8_t>(wps)};
    d_items_dn[p] = {
        d_act_rot + static_cast<size_t>(p) * static_cast<size_t>(M),
        base_ptr + 2u * tot_gu,
        d_out + static_cast<size_t>(p) * static_cast<size_t>(D),
        static_cast<uint32_t>(woff_dn), md, static_cast<uint8_t>(wps)};
}

// KTR3 用 GPU 記述子構築 (CPU 同期 0 回・CUDA Graph 完全対応)
// d_gu[0..n_pairs-1] = W1, d_gu[n_pairs..2*n_pairs-1] = W3 の連続配置。
__global__ void kernel_build_ktr3_items_gpu(
    const int32_t* __restrict__ d_ids,
    uint8_t* const* __restrict__ d_exp_ptrs,
    const uint8_t* __restrict__ d_pin_priority,
    const float* __restrict__ d_x_rot,
    float* __restrict__ d_gu_out,
    const float* __restrict__ d_act_rot,
    float* __restrict__ d_out,
    kisn_trellis::Ktr3BatchItem* __restrict__ d_gu,
    kisn_trellis::Ktr3BatchItem* __restrict__ d_dn,
    int n_pairs,
    int top_k,
    int D,
    int M) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_pairs) return;
    const int tok = p / top_k;
    const int e = d_ids[p];
    const uint8_t* exp_ptr = d_exp_ptrs[e];
    const uint8_t prio = (d_pin_priority != nullptr) ? d_pin_priority[e] : 0u;
    const uint16_t eid_u16 = static_cast<uint16_t>(e);
    const float* x_ptr = d_x_rot + static_cast<size_t>(tok) * static_cast<size_t>(D);
    float* w1_out = d_gu_out + static_cast<size_t>(p * 2 + 0) * static_cast<size_t>(M);
    float* w3_out = d_gu_out + static_cast<size_t>(p * 2 + 1) * static_cast<size_t>(M);

    d_gu[p] = {x_ptr, exp_ptr, w1_out, 0xFFFFu, 0u, prio, eid_u16};
    d_gu[n_pairs + p] = {x_ptr, exp_ptr, w3_out, 0xFFFFu, 1u, prio, eid_u16};
    d_dn[p] = {
        d_act_rot + static_cast<size_t>(p) * static_cast<size_t>(M),
        exp_ptr,
        d_out + static_cast<size_t>(p) * static_cast<size_t>(D),
        0xFFFFu, 0u, prio, eid_u16};
}

// Grouped-Expert KTR3 用 GPU 1 ブロックグルーパー (100% Zero-SSD 常駐パス専用・CPU 同期ゼロ)
//   - n_pairs (<= kGroupMaxPairsCap) 個の (tok, k_slot) ペアを expert_id ごとに共有メモリ連結リストへ分類し、
//     最大 kGroupTileMaxTokens (=8) メンバー単位の Ktr3GroupTile (W1 / W3 / W2) を直接生成する。
//   - d_act_rot には d_gu_out をそのまま渡して SwiGLU -> FWHT 後の出力を再利用可能 (同一ストリーム FIFO)。
__global__ void kernel_build_ktr3_group_tiles_gpu(
    const int32_t* __restrict__ d_ids,
    uint8_t* const* __restrict__ d_exp_ptrs,
    const float* d_x_rot,
    float* d_gu_out,
    const float* d_act_rot,
    float* d_out,
    kisn_trellis::Ktr3GroupTile* __restrict__ d_tiles_gu,
    kisn_trellis::Ktr3GroupTile* __restrict__ d_tiles_dn,
    int* __restrict__ d_n_tiles_gu,
    int* __restrict__ d_n_tiles_dn,
    int n_pairs,
    int n_experts,
    int top_k,
    int D,
    int M) {
    const int tid = threadIdx.x;
    if (n_pairs <= 0 || n_pairs > kGroupMaxPairsCap || n_experts <= 0 || n_experts > kKtr3MaxExperts) {
        if (tid == 0) {
            *d_n_tiles_dn = 0;
            *d_n_tiles_gu = 0;
        }
        return;
    }

    // 計 28 KiB 静的共有メモリ (< 48 KiB V100/3090/GB10 共通)
    __shared__ int s_head[kKtr3MaxExperts];
    __shared__ int s_cnt[kKtr3MaxExperts];
    __shared__ int s_tile_off[kKtr3MaxExperts];
    __shared__ int s_next[kGroupMaxPairsCap];
    __shared__ int s_total_dn_tiles;

    for (int e = tid; e < n_experts; e += blockDim.x) {
        s_head[e] = -1;
        s_cnt[e] = 0;
    }
    __syncthreads();

    for (int p = tid; p < n_pairs; p += blockDim.x) {
        const int e = d_ids[p];
        if (e >= 0 && e < n_experts) {
            s_next[p] = atomicExch(&s_head[e], p);
            atomicAdd(&s_cnt[e], 1);
        } else {
            s_next[p] = -1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        for (int e = 0; e < n_experts; ++e) {
            s_tile_off[e] = acc;
            const int c = s_cnt[e];
            if (c > 0) {
                acc += (c + kisn_trellis::kGroupTileMaxTokens - 1) / kisn_trellis::kGroupTileMaxTokens;
            }
        }
        s_total_dn_tiles = acc;
        *d_n_tiles_dn = acc;
        *d_n_tiles_gu = acc * 2;
    }
    __syncthreads();

    const int total_dn = s_total_dn_tiles;
    for (int e = tid; e < n_experts; e += blockDim.x) {
        const int c = s_cnt[e];
        if (c == 0) continue;
        const uint8_t* exp_ptr = d_exp_ptrs[e];
        const uint16_t eid_u16 = static_cast<uint16_t>(e);
        int tile_idx = s_tile_off[e];
        int p = s_head[e];
        while (p >= 0) {
            kisn_trellis::Ktr3GroupTile t_w1{};
            kisn_trellis::Ktr3GroupTile t_w3{};
            kisn_trellis::Ktr3GroupTile t_dn{};
            t_w1.exp_buf = exp_ptr; t_w1.runtime_blk_mask = 0xFFFFu; t_w1.is_w3 = 0u; t_w1.expert_id = eid_u16;
            t_w3.exp_buf = exp_ptr; t_w3.runtime_blk_mask = 0xFFFFu; t_w3.is_w3 = 1u; t_w3.expert_id = eid_u16;
            t_dn.exp_buf = exp_ptr; t_dn.runtime_blk_mask = 0xFFFFu; t_dn.is_w3 = 0u; t_dn.expert_id = eid_u16;
            int m = 0;
            while (p >= 0 && m < kisn_trellis::kGroupTileMaxTokens) {
                const int tok = p / top_k;
                const float* x_ptr = d_x_rot + static_cast<size_t>(tok) * static_cast<size_t>(D);
                t_w1.x_in[m]  = x_ptr;
                t_w1.y_out[m] = d_gu_out + static_cast<size_t>(p * 2 + 0) * static_cast<size_t>(M);
                t_w3.x_in[m]  = x_ptr;
                t_w3.y_out[m] = d_gu_out + static_cast<size_t>(p * 2 + 1) * static_cast<size_t>(M);
                t_dn.x_in[m]  = d_act_rot + static_cast<size_t>(p) * static_cast<size_t>(M);
                t_dn.y_out[m] = d_out + static_cast<size_t>(p) * static_cast<size_t>(D);
                ++m;
                p = s_next[p];
            }
            t_w1.n_members = static_cast<uint8_t>(m);
            t_w3.n_members = static_cast<uint8_t>(m);
            t_dn.n_members = static_cast<uint8_t>(m);
            d_tiles_gu[tile_idx]            = t_w1;
            d_tiles_gu[total_dn + tile_idx] = t_w3;
            d_tiles_dn[tile_idx]            = t_dn;
            ++tile_idx;
        }
    }
}

// L2 常駐オートマトン履歴マップ初期化カーネル (Prefill ごとに全ブロック有効・発火回数 0 へリセット)
__global__ void kernel_reset_auto_hist_map(
    uint32_t* __restrict__ d_hist_mask,
    uint32_t* __restrict__ d_hist_hits,
    int n_experts) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_experts) return;
    d_hist_mask[e] = 0xFFFFu;
    d_hist_hits[e] = 0u;
}

// オプトイン自前ルーティング頻度記録カーネル:
//   - d_ids[0 .. n_pairs-1] が指すエキスパート ID ごとに d_layer_counts[e] を原子加算する。
//   - 同一ストリーム st 上で実行するため、呼び出し側の d_ids 書き込みと自動的に順序保証される。
__global__ void kernel_accumulate_routing_counts(
    const int32_t* __restrict__ d_ids,
    int n_pairs,
    int n_experts,
    unsigned long long* __restrict__ d_layer_counts) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_pairs) return;
    const int32_t e = d_ids[idx];
    if (e >= 0 && e < n_experts) {
        atomicAdd(&d_layer_counts[e], 1ULL);
    }
}

// オートマトン層間コールド遷移予測エントリ (層 L のエキスパート -> 層 L+1 の未ピン留めコールド体 最大 4 候補)
// 同一層に複数コールド体が同時発火しても相互上書きしないよう kBusColdTransSlots 枠を保持する。
struct ColdTransEntry {
    int16_t cold_expert[kBusColdTransSlots] = {-1, -1, -1, -1};
    uint16_t count[kBusColdTransSlots] = {0u, 0u, 0u, 0u};
};

// P1 空き帯域先読みキューへ渡す 1 件のヒント記述子
struct BusPrefetchHint {
    int device_id = 0;
    int target_layer = -1;
    int expert_id = -1;
    uint64_t step_gen = 0u;
};

struct LayerRuntime {
    std::atomic<bool> loaded{false};
    int device_id = -1;
    int fd = -1;
    bool is_ktr3 = false;
    int n_experts = 0;
    int hidden_dim = 0;
    int ffn_dim = 0;
    int fwht_in_size = 1024;
    int fwht_mid_size = 256;
    bool full_resident = true;
    bool ep_sharded = false;

    std::vector<uint8_t> modes;          // KTR2 用
    std::vector<uint8_t> pin_priority;   // KTR2/KTR3 共通ピン優先度
    std::vector<uint64_t> file_offsets;
    std::vector<size_t> exp_sizes;
    std::vector<int> exp_dev;
    std::vector<uint8_t*> d_pinned_ptrs;

    uint8_t* d_resident_blob = nullptr;
    uint8_t* d_ep_blobs[kMaxDevices] = {};
    uint8_t** d_exp_ptrs_gpu = nullptr;
    uint8_t* d_exp_modes_gpu = nullptr;
    uint8_t* d_pin_priority_gpu = nullptr;

    // GPU L2 常駐オートマトン履歴マップ & 事前コンパイル済み O(1) PROSE マスク表 (DS41 で計 4.5 KiB/層)
    uint32_t* d_auto_hist_mask = nullptr;
    uint32_t* d_auto_hist_hits = nullptr;
    uint32_t* d_compiled_prose_mask = nullptr;
    uint64_t auto_hist_epoch = 0u;
    std::vector<uint32_t> h_session_hits;
    std::vector<uint32_t> h_compiled_prose_mask;

    // 層別 LRU スロット保護ロック (P0 メインスレッドと P1 先読みスレッド間の所有権境界)
    std::mutex slot_mu;
    uint8_t* d_lru_pool = nullptr;
    size_t lru_slot_stride = 0;
    int n_lru_slots = 0;
    int clock_hand = 0;
    std::vector<int32_t> slot_of_expert;
    std::vector<int32_t> expert_of_slot;
    std::vector<uint8_t> slot_refbit;
    // BUS_PRIO=1 用スロット状態:
    //   - slot_p0_locked[s]==1: 現チャンクの P0 が使用中 (P1 は追い出し禁止)
    //   - slot_p1_in_flight[s]==1: P1 が pread/DMA 準備中 (P0 は追い出し禁止)
    //   - slot_p1_ready_pending[s]==1: P1 の非同期 H2D が進行中の可能性あり。
    //     P0 が当該スロットを参照または上書きする前に必ず cudaStreamWaitEvent(st, slot_p1_ready_ev[s], 0) を発行する。
    //   - p0_layer_done_ev: この層の直前 MoE カーネル完了イベント。P1 は上書き前に p1_prefetch_stream で待機する。
    std::vector<uint8_t> slot_p0_locked;
    std::vector<uint8_t> slot_p1_in_flight;
    std::vector<uint8_t> slot_p1_ready_pending;
    std::vector<cudaEvent_t> slot_p1_ready_ev;
    cudaEvent_t p0_layer_done_ev = nullptr;
    bool p0_layer_event_recorded = false;
    std::vector<ColdTransEntry> cold_trans;
    // KTR4 ECC: 層ロード時に KTR3/KTR2 ヘッダから算出する静的量子化誤差テーブル
    // (DS41 40L×384E で ~60 KiB, LingSante 68L×512E で ~136 KiB 合計)
    std::vector<float> h_ktr4_avg_bits;
    std::vector<float> h_ktr4_sigma;
    float* d_ktr4_sigma = nullptr;
};

struct EpPendingState {
    bool active = false;
    int il = -1;
    int dev_id = -1;
    int hidden_dim = 0;
    int dev_cnt[kMaxDevices] = {};
    int dev_orig_p[kMaxDevices][kMaxChunkPairs] = {};
};

struct RuntimeState {
    std::once_flag env_once;
    bool enabled = false;
    bool ep_enabled = false;
    bool ep_plan_ready = false;
    int ep_n_devs = 0;
    int ep_main_dev = 0;
    size_t ep_dev_free_bytes[kMaxDevices] = {};
    EpPendingState ep_pending;
    std::string dir_path;
    double total_cache_gb = kDefaultCacheGb;
    int expected_layers = kDefaultExpectedLayers;
    // 開始/最終 MoE 層インデックス (DS41: 0..39, LingSante bailingmoe3: 4..71)
    // 未指定 (-1) 時は trellis-LXX.bin ディレクトリ走査および層ロード時に自動検出する。
    int first_moe_layer = -1;
    int last_moe_layer = -1;

    int effective_first_moe_layer() const {
        return (first_moe_layer >= 0) ? first_moe_layer : 0;
    }

    int effective_last_moe_layer() const {
        const int first = effective_first_moe_layer();
        const int span_last = first + std::max(1, expected_layers) - 1;
        return (last_moe_layer >= first) ? std::max(last_moe_layer, span_last) : span_last;
    }

    // オプトイン: 汎用 GPU オートマトン連携
    //   0 = OFF (100% 静的ブロック)
    //   1 = 一律 2 段枝切り (W3/W2) + GPU 語彙マップ
    //   2 = 頻度マップ連動 + L2 動的履歴マップ (W1/W3/W2 融合) + LRU 非汚染 + GPU 語彙マップ
    //   3 = 純 O(1) 事前コンパイル LUT マップ置換 (2 段プローブ 0 回・全ステップ 1 段融合 W1+W3+W2)
    int automaton_mode = 0;
    std::string auto_vocab_lut_path;
    bool auto_vocab_lut_attempted = false;
    float auto_min_energy_frac = kDefaultAutoMinEnergyFrac;
    int auto_max_skip_blocks = kDefaultAutoMaxSkipBlocks;
    int auto_decode_step = 0;
    uint64_t auto_hist_global_epoch = 1u;
    kisn_auto::UniversalAutomaton automaton;

    // オプトイン: ハードウェア帯域優先制御 (LLAMA_TRELLIS_BUS_PRIO=1)
    //   - P0 (実ミス要求・Prefill) と P1 (空き帯域専用先読み) を厳格分離し、
    //     P0 アクティブ中は P1 を即時譲歩させて NVMe/LPDDR5x 帯域を 100% 実推論へ渡す。
    bool bus_prio_enabled = false;
    int bus_p1_min_hits = kDefaultBusP1MinHits;
    int bus_p1_max_hints = kDefaultBusP1MaxHintsPerLayer;
    std::atomic<int> bus_p0_active_count{0};
    std::atomic<int> bus_current_exec_layer{-1};
    std::atomic<uint64_t> bus_active_step_gen{0u};
    int prev_layer_idx = -1;
    int prev_layer_count = 0;
    int32_t prev_layer_experts[kMaxTopK] = {};

    std::mutex p1_q_mu;
    std::condition_variable p1_q_cv;
    std::condition_variable p1_idle_cv;
    std::deque<BusPrefetchHint> p1_queue;
    bool p1_worker_started = false;
    bool p1_worker_stop = false;
    bool p1_worker_busy = false;
    std::thread p1_worker_thread;

    std::mutex mu;
    PerDeviceScratch devs[kMaxDevices];
    LayerRuntime layers[kMaxLayers];

    bool log_stats = false;
    // オプトイン: Grouped-Expert バッチ KTR3 (LLAMA_TRELLIS_GROUPED_BATCH=1、既定 OFF)
    bool grouped_batch_enabled = kDefaultGroupedBatchEnabled;
    // オプトイン: 自前マルチドメインルーティング頻度記録 (KTR2/KTR3 共通、既定 OFF)
    //   - 所有権: d_routing_counts は routing_counts_dev 上に 1 回だけ確保し、
    //     flush_routing_counts_to_file() からのみ D2H 読み出しを行う。
    std::string routing_dump_path;
    int routing_counts_dev = -1;
    int routing_counts_n_experts = 0;
    unsigned long long* d_routing_counts = nullptr;  // [kMaxLayers * kKtr3MaxExperts]
    uint64_t routing_dump_tokens = 0u;
    uint64_t routing_dump_last_flush_tokens = 0u;
    std::atomic<uint64_t> stat_total_evals{0};
    std::atomic<uint64_t> stat_ssd_misses{0};
    std::atomic<uint64_t> stat_ssd_bytes{0};
    std::atomic<uint64_t> stat_p1_enqueued{0};
    std::atomic<uint64_t> stat_p1_issued{0};
    std::atomic<uint64_t> stat_p1_hits{0};
    std::atomic<uint64_t> stat_p1_preempted{0};
    std::atomic<uint64_t> stat_p1_stale{0};
    std::atomic<uint64_t> stat_p1_skipped_full{0};
    std::atomic<uint64_t> stat_p1_bytes{0};

    ~RuntimeState() {
        {
            std::lock_guard<std::mutex> lk(p1_q_mu);
            p1_worker_stop = true;
            p1_queue.clear();
        }
        p1_q_cv.notify_all();
        if (p1_worker_thread.joinable()) {
            p1_worker_thread.join();
        }
    }
};

// P0 バス専有区間を示す RAII ガード。スコープ内は P1 ワーカーへ即時譲歩を通知する。
struct ScopedP0BusGuard {
    std::atomic<int>* counter = nullptr;
    explicit ScopedP0BusGuard(std::atomic<int>& c, bool active = true) {
        if (active) {
            counter = &c;
            counter->fetch_add(1, std::memory_order_acq_rel);
        }
    }
    ~ScopedP0BusGuard() {
        if (counter != nullptr) {
            counter->fetch_sub(1, std::memory_order_acq_rel);
        }
    }
    ScopedP0BusGuard(const ScopedP0BusGuard&) = delete;
    ScopedP0BusGuard& operator=(const ScopedP0BusGuard&) = delete;
};

inline RuntimeState& state() {
    static RuntimeState st;
    return st;
}

inline bool is_enabled() {
    auto& st = state();
    std::call_once(st.env_once, [&]() {
        const char* env_dir = std::getenv("LLAMA_UNIT_GPU_TRELLIS_DIR");
        if (env_dir != nullptr && env_dir[0] != '\0') {
            st.enabled = true;
            st.dir_path = env_dir;
            if (const char* env_gb = std::getenv("LLAMA_TRELLIS_CACHE_GB")) {
                st.total_cache_gb = std::atof(env_gb);
            }
            bool env_nl_set = false;
            if (const char* env_nl = std::getenv("LLAMA_TRELLIS_NUM_LAYERS")) {
                const int nl = std::atoi(env_nl);
                if (nl > 0 && nl <= kMaxLayers) {
                    st.expected_layers = nl;
                    env_nl_set = true;
                }
            }
            bool env_first_set = false;
            if (const char* env_fl = std::getenv("LLAMA_TRELLIS_FIRST_MOE_LAYER")) {
                const int fl = std::atoi(env_fl);
                if (fl >= 0 && fl < kMaxLayers) {
                    st.first_moe_layer = fl;
                    env_first_set = true;
                }
            }
            // ディレクトリ内の trellis-LXX.bin を軽量走査し、DS41 (L00..L39) と LingSante (L04..L71) の
            // MoE 層範囲・層数を自動検出する（明示環境変数があればそちらを優先する）。
            int scanned_first = -1;
            int scanned_last = -1;
            int scanned_count = 0;
            for (int ly = 0; ly < kMaxLayers; ++ly) {
                char probe_path[1024];
                std::snprintf(probe_path, sizeof(probe_path), "%s/trellis-L%02d.bin", st.dir_path.c_str(), ly);
                if (::access(probe_path, R_OK) == 0) {
                    if (scanned_first < 0) scanned_first = ly;
                    scanned_last = ly;
                    ++scanned_count;
                }
            }
            if (scanned_count > 0) {
                if (!env_nl_set) st.expected_layers = scanned_count;
                if (!env_first_set) st.first_moe_layer = scanned_first;
                st.last_moe_layer = scanned_last;
            }
            if (const char* env_log = std::getenv("LLAMA_TRELLIS_LOG_STATS")) {
                st.log_stats = (std::atoi(env_log) != 0);
            }
            if (const char* env_ep = std::getenv("LLAMA_TRELLIS_EP")) {
                st.ep_enabled = (std::atoi(env_ep) != 0);
            }
            if (const char* env_auto = std::getenv("LLAMA_TRELLIS_AUTOMATON")) {
                st.automaton_mode = std::max(0, std::atoi(env_auto));
            }
            if (const char* env_vlut = std::getenv("LLAMA_TRELLIS_AUTO_VOCAB_LUT")) {
                st.auto_vocab_lut_path = env_vlut;
            }
            if (const char* env_ef = std::getenv("LLAMA_TRELLIS_AUTO_ENERGY_FRAC")) {
                st.auto_min_energy_frac = static_cast<float>(std::atof(env_ef));
            }
            if (const char* env_ms = std::getenv("LLAMA_TRELLIS_AUTO_MAX_SKIP")) {
                st.auto_max_skip_blocks = std::atoi(env_ms);
            }
            if (const char* env_bp = std::getenv("LLAMA_TRELLIS_BUS_PRIO")) {
                st.bus_prio_enabled = (std::atoi(env_bp) != 0);
            }
            if (const char* env_mh = std::getenv("LLAMA_TRELLIS_BUS_P1_MIN_HITS")) {
                st.bus_p1_min_hits = std::max(1, std::atoi(env_mh));
            }
            if (const char* env_mx = std::getenv("LLAMA_TRELLIS_BUS_P1_MAX_HINTS")) {
                st.bus_p1_max_hints = std::max(0, std::atoi(env_mx));
            }
            if (const char* env_rc = std::getenv("LLAMA_TRELLIS_DUMP_ROUTING_COUNTS")) {
                if (env_rc[0] != '\0') {
                    st.routing_dump_path = env_rc;
                }
            }
            if (const char* env_gb = std::getenv("LLAMA_TRELLIS_GROUPED_BATCH")) {
                st.grouped_batch_enabled = (std::atoi(env_gb) != 0);
            }
            st.automaton.configure(
                kisn_auto::kDefaultPrefixAnchorTokens,
                kisn_auto::kDefaultLowMarginLogitGap,
                st.auto_min_energy_frac,
                st.auto_max_skip_blocks,
                kisn_auto::kDefaultKimiProseActiveNeurons);
            std::fprintf(stderr,
                         "[KISN_TRELLIS_V3] Enabled KTR2/KTR3 unified runtime | dir=%s | layers=%d (L%02d..L%02d) | cache_gb=%.2f | ep=%d | automaton=%d | bus_prio=%d (p1_min_hits=%d) | grouped_batch=%d%s%s\n",
                         st.dir_path.c_str(), st.expected_layers,
                         st.effective_first_moe_layer(), st.effective_last_moe_layer(),
                         st.total_cache_gb, st.ep_enabled ? 1 : 0, st.automaton_mode,
                         st.bus_prio_enabled ? 1 : 0, st.bus_p1_min_hits,
                         st.grouped_batch_enabled ? 1 : 0,
                         st.routing_dump_path.empty() ? "" : " | dump_routing=",
                         st.routing_dump_path.empty() ? "" : st.routing_dump_path.c_str());
        }
    });
    return st.enabled;
}

// BUS_PRIO=1 有効時にのみデバイス別の低優先度 CUDA ストリームと P0/P1 分離ピン留めバッファを初期化する。
inline void ensure_bus_prio_device_resources_locked(PerDeviceScratch& ds) {
    if (ds.p1_prefetch_stream != nullptr) return;
    KTR_CUDA_CHECK(cudaSetDevice(ds.device_id));
    KTR_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&ds.stream_prio_least, &ds.stream_prio_greatest));
    // ハードウェア最低優先度ストリーム: メイン推論ストリームと競合した場合は常にメイン側が勝つ。
    KTR_CUDA_CHECK(cudaStreamCreateWithPriority(
        &ds.p1_prefetch_stream, cudaStreamNonBlocking, ds.stream_prio_least));
    KTR_CUDA_CHECK(cudaEventCreateWithFlags(&ds.p1_stage_done_ev, cudaEventDisableTiming));
    ds.p1_stage_used = false;
    KTR_CUDA_CHECK(cudaMallocHost(&ds.h_p1_stage_pinned, kLruStageMaxExpertBytes));
    ds.h_p0_stage_pinned[0] = ds.h_stage_pinned;
    for (int b = 1; b < kBusP0StageBufCount; ++b) {
        KTR_CUDA_CHECK(cudaMallocHost(&ds.h_p0_stage_pinned[b], kLruStageMaxExpertBytes));
    }
    for (int b = 0; b < kBusP0StageBufCount; ++b) {
        KTR_CUDA_CHECK(cudaEventCreateWithFlags(&ds.p0_stage_done_ev[b], cudaEventDisableTiming));
        ds.p0_stage_used[b] = false;
    }
    ds.p0_stage_next_idx = 0;
}

// P1 空き帯域先読みワーカーループ:
//   - P0 実ミス発生中 (bus_p0_active_count > 0) または世代/層遅れを検知したら即座にヒントを破棄する。
//   - refbit==0 の揮発・未使用スロットのみを対象とし、ホット/ウォーム帯 (refbit==1) は絶対に追い出さない。
//   - P0 の直前カーネル完了イベント (p0_layer_done_ev) を GPU ストリーム上で待ってから上書きし、
//     データ競合 (WAR/WAW) を防ぐ。
inline void p1_prefetch_worker_loop() {
    auto& gst = state();
    while (true) {
        BusPrefetchHint hint{};
        {
            std::unique_lock<std::mutex> lk(gst.p1_q_mu);
            gst.p1_worker_busy = false;
            gst.p1_idle_cv.notify_all();
            gst.p1_q_cv.wait(lk, [&]() { return gst.p1_worker_stop || !gst.p1_queue.empty(); });
            if (gst.p1_worker_stop) break;
            hint = gst.p1_queue.front();
            gst.p1_queue.pop_front();
            gst.p1_worker_busy = true;
        }

        // 1. 事前プリエンプション & 世代遅れ検査 (NVMe 発行前に 0 バイトで即棄却)
        if (gst.bus_p0_active_count.load(std::memory_order_acquire) > 0) {
            gst.stat_p1_preempted.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        if (hint.step_gen != gst.bus_active_step_gen.load(std::memory_order_acquire) ||
            gst.bus_current_exec_layer.load(std::memory_order_acquire) >= hint.target_layer) {
            gst.stat_p1_stale.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        if (hint.target_layer < 0 || hint.target_layer >= kMaxLayers) continue;
        LayerRuntime& lr = gst.layers[hint.target_layer];
        if (!lr.loaded.load(std::memory_order_acquire) || lr.full_resident || lr.fd < 0) continue;
        if (hint.expert_id < 0 || hint.expert_id >= lr.n_experts) continue;
        if (lr.d_pinned_ptrs[hint.expert_id] != nullptr) continue;

        PerDeviceScratch& ds = gst.devs[hint.device_id];
        if (ds.p1_prefetch_stream == nullptr || ds.h_p1_stage_pinned == nullptr) continue;

        // 2. P1 非汚染ビクティム確保 (refbit==0 かつ非ロックかつ非 P1 進行中のみ許可)
        int victim_slot = -1;
        int32_t evicted_e = -1;
        bool need_wait_prev_p0 = false;
        {
            std::lock_guard<std::mutex> slk(lr.slot_mu);
            if (lr.slot_of_expert[hint.expert_id] >= 0) continue;
            for (int step = 0; step < lr.n_lru_slots; ++step) {
                const int cand = (lr.clock_hand + step) % lr.n_lru_slots;
                if (lr.slot_p0_locked[cand] != 0u || lr.slot_p1_in_flight[cand] != 0u) continue;
                if (lr.slot_refbit[cand] == 0u) {
                    victim_slot = cand;
                    break;
                }
            }
            if (victim_slot < 0) {
                gst.stat_p1_skipped_full.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            evicted_e = lr.expert_of_slot[victim_slot];
            if (evicted_e >= 0) {
                lr.slot_of_expert[evicted_e] = -1;
                lr.expert_of_slot[victim_slot] = -1;
            }
            lr.slot_p1_in_flight[victim_slot] = 1u;
            lr.slot_p1_ready_pending[victim_slot] = 0u;
            need_wait_prev_p0 = lr.p0_layer_event_recorded;
        }

        // 3. ロック外で P1 専用ピン留め領域へ NVMe 読込 (P0 ロックを一切阻害しない)
        const size_t sz = lr.exp_sizes[hint.expert_id];
        KTR_CUDA_CHECK(cudaSetDevice(hint.device_id));
        if (ds.p1_stage_used) {
            KTR_CUDA_CHECK(cudaEventSynchronize(ds.p1_stage_done_ev));
        }
        pread_exact(lr.fd, ds.h_p1_stage_pinned, sz, static_cast<off_t>(lr.file_offsets[hint.expert_id]));

        // 4. DMA 発行直前の再プリエンプション & 世代検査 (pread 中に P0 が起きたら LPDDR5x 帯域を譲る)
        const bool abort_before_dma =
            (gst.bus_p0_active_count.load(std::memory_order_acquire) > 0) ||
            (hint.step_gen != gst.bus_active_step_gen.load(std::memory_order_acquire)) ||
            (gst.bus_current_exec_layer.load(std::memory_order_acquire) >= hint.target_layer);
        if (abort_before_dma) {
            std::lock_guard<std::mutex> slk(lr.slot_mu);
            lr.slot_p1_in_flight[victim_slot] = 0u;
            if (gst.bus_p0_active_count.load(std::memory_order_acquire) > 0) {
                gst.stat_p1_preempted.fetch_add(1, std::memory_order_relaxed);
            } else {
                gst.stat_p1_stale.fetch_add(1, std::memory_order_relaxed);
            }
            continue;
        }

        // 5. P0 との重複ロード競合確認後に低優先度ストリームで非同期 H2D を発行
        bool duplicate_loaded = false;
        {
            std::lock_guard<std::mutex> slk(lr.slot_mu);
            if (lr.slot_of_expert[hint.expert_id] >= 0) {
                lr.slot_p1_in_flight[victim_slot] = 0u;
                duplicate_loaded = true;
            }
        }
        if (duplicate_loaded) continue;

        if (need_wait_prev_p0 && lr.p0_layer_done_ev != nullptr) {
            KTR_CUDA_CHECK(cudaStreamWaitEvent(ds.p1_prefetch_stream, lr.p0_layer_done_ev, 0));
        }
        uint8_t* dst = lr.d_lru_pool + static_cast<size_t>(victim_slot) * lr.lru_slot_stride;
        KTR_CUDA_CHECK(cudaMemcpyAsync(dst, ds.h_p1_stage_pinned, sz, cudaMemcpyHostToDevice, ds.p1_prefetch_stream));
        KTR_CUDA_CHECK(cudaEventRecord(lr.slot_p1_ready_ev[victim_slot], ds.p1_prefetch_stream));
        KTR_CUDA_CHECK(cudaEventRecord(ds.p1_stage_done_ev, ds.p1_prefetch_stream));
        ds.p1_stage_used = true;

        {
            std::lock_guard<std::mutex> slk(lr.slot_mu);
            // 重複ロード競合で未公開になった場合でも、このスロットへの未完了 H2D に対する
            // WAW 防止のため slot_p1_ready_pending=1 は必ず立てておく。
            lr.slot_p1_ready_pending[victim_slot] = 1u;
            if (lr.slot_of_expert[hint.expert_id] < 0) {
                lr.expert_of_slot[victim_slot] = hint.expert_id;
                lr.slot_of_expert[hint.expert_id] = victim_slot;
                // P1 先読み完了直後は refbit=0 のまま公開し、P0 が実際にヒットした時のみ refbit=1 へ昇格する。
                lr.slot_refbit[victim_slot] = 0u;
            }
            lr.slot_p1_in_flight[victim_slot] = 0u;
        }
        gst.stat_p1_issued.fetch_add(1, std::memory_order_relaxed);
        gst.stat_p1_bytes.fetch_add(sz, std::memory_order_relaxed);
    }
}

inline void ensure_p1_worker_started_locked() {
    auto& gst = state();
    std::lock_guard<std::mutex> lk(gst.p1_q_mu);
    if (!gst.p1_worker_started) {
        gst.p1_worker_stop = false;
        gst.p1_worker_thread = std::thread(p1_prefetch_worker_loop);
        gst.p1_worker_started = true;
    }
}

inline void enqueue_p1_prefetch_hint(int dev_id, int target_layer, int expert_id, uint64_t step_gen) {
    auto& gst = state();
    if (!gst.bus_prio_enabled) return;
    if (gst.bus_p0_active_count.load(std::memory_order_acquire) > 0) {
        gst.stat_p1_preempted.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(gst.p1_q_mu);
        if (!gst.p1_worker_started || gst.p1_worker_stop) return;
        for (const auto& q : gst.p1_queue) {
            if (q.target_layer == target_layer && q.expert_id == expert_id) return;
        }
        if (gst.p1_queue.size() >= kBusP1QueueMaxHints) {
            gst.p1_queue.pop_front();
            gst.stat_p1_stale.fetch_add(1, std::memory_order_relaxed);
        }
        gst.p1_queue.push_back({dev_id, target_layer, expert_id, step_gen});
    }
    gst.stat_p1_enqueued.fetch_add(1, std::memory_order_relaxed);
    gst.p1_q_cv.notify_one();
}

// テスト専用: P1 ワーカーのキュー消化完了を待つ。
inline void drain_p1_worker_for_test() {
    auto& gst = state();
    std::unique_lock<std::mutex> lk(gst.p1_q_mu);
    gst.p1_idle_cv.wait(lk, [&]() { return gst.p1_queue.empty() && !gst.p1_worker_busy; });
}

inline void ensure_device_scratch_locked(int dev_id, int hidden_dim, int ffn_dim) {
    auto& st = state();
    PerDeviceScratch& ds = st.devs[dev_id];
    if (ds.initialized) return;

    KTR_CUDA_CHECK(cudaSetDevice(dev_id));
    ds.device_id = dev_id;
    KTR_CUDA_CHECK(cudaStreamCreateWithFlags(&ds.ep_stream, cudaStreamNonBlocking));
    const uint8_t all_modes[kisn_trellis::kNumRateModes] = {
        kisn_trellis::kMode1p00Bit, kisn_trellis::kMode1p50Bit,
        kisn_trellis::kMode2p00Bit, kisn_trellis::kMode2p50Bit,
        kisn_trellis::kMode3p00Bit,
    };
    for (int m = 0; m < kisn_trellis::kNumRateModes; ++m) {
        auto h_lut = kisn_trellis::build_gaussian_codebook_f16(2, kisn_trellis::mode_to_rate_bits(all_modes[m]));
        KTR_CUDA_CHECK(cudaMalloc(&ds.luts.d_luts[m], h_lut.size() * sizeof(__half)));
        KTR_CUDA_CHECK(cudaMemcpy(ds.luts.d_luts[m], h_lut.data(), h_lut.size() * sizeof(__half), cudaMemcpyHostToDevice));
    }
    KTR_CUDA_CHECK(cudaMalloc(&ds.d_x_rot, static_cast<size_t>(kMaxChunkTokens) * hidden_dim * sizeof(float)));
    KTR_CUDA_CHECK(cudaMalloc(&ds.d_gu_out, static_cast<size_t>(kMaxChunkPairs) * 2 * ffn_dim * sizeof(float)));
    KTR_CUDA_CHECK(cudaMalloc(&ds.d_act, static_cast<size_t>(kMaxChunkPairs) * ffn_dim * sizeof(float)));
    KTR_CUDA_CHECK(cudaMalloc(&ds.d_act_rot, static_cast<size_t>(kMaxChunkPairs) * ffn_dim * sizeof(float)));
    KTR_CUDA_CHECK(cudaMalloc(&ds.d_ep_out, static_cast<size_t>(kMaxChunkPairs) * hidden_dim * sizeof(float)));

    KTR_CUDA_CHECK(cudaMalloc(&ds.d_items_gu, static_cast<size_t>(kMaxChunkPairs) * 2 * sizeof(kisn_trellis::TrellisBatchItem)));
    KTR_CUDA_CHECK(cudaMalloc(&ds.d_items_dn, static_cast<size_t>(kMaxChunkPairs) * sizeof(kisn_trellis::TrellisBatchItem)));
    KTR_CUDA_CHECK(cudaMallocHost(&ds.h_items_gu_pinned, static_cast<size_t>(kMaxChunkPairs) * 2 * sizeof(kisn_trellis::TrellisBatchItem)));
    KTR_CUDA_CHECK(cudaMallocHost(&ds.h_items_dn_pinned, static_cast<size_t>(kMaxChunkPairs) * sizeof(kisn_trellis::TrellisBatchItem)));

    KTR_CUDA_CHECK(cudaMalloc(&ds.d_ktr3_gu, static_cast<size_t>(kMaxChunkPairs) * 2 * sizeof(kisn_trellis::Ktr3BatchItem)));
    KTR_CUDA_CHECK(cudaMalloc(&ds.d_ktr3_dn, static_cast<size_t>(kMaxChunkPairs) * sizeof(kisn_trellis::Ktr3BatchItem)));
    KTR_CUDA_CHECK(cudaMallocHost(&ds.h_ktr3_gu_pinned, static_cast<size_t>(kMaxChunkPairs) * 2 * sizeof(kisn_trellis::Ktr3BatchItem)));
    KTR_CUDA_CHECK(cudaMallocHost(&ds.h_ktr3_dn_pinned, static_cast<size_t>(kMaxChunkPairs) * sizeof(kisn_trellis::Ktr3BatchItem)));

    KTR_CUDA_CHECK(cudaMallocHost(&ds.h_ids_pinned, static_cast<size_t>(kMaxChunkPairs) * sizeof(int32_t)));
    KTR_CUDA_CHECK(cudaMallocHost(&ds.h_x_rot_pinned, static_cast<size_t>(kMaxChunkTokens) * hidden_dim * sizeof(float)));
    KTR_CUDA_CHECK(cudaMallocHost(&ds.h_ep_out_pinned, static_cast<size_t>(kMaxChunkPairs) * hidden_dim * sizeof(float)));
    KTR_CUDA_CHECK(cudaMallocHost(&ds.h_stage_pinned, kLruStageMaxExpertBytes));
    if (st.bus_prio_enabled) {
        ensure_bus_prio_device_resources_locked(ds);
    }
    ds.initialized = true;
}

// Grouped-Expert バッチ KTR3 用スクラッチ領域を初回 T >= 2 呼び出し時にのみ遅延確保する。
// 未有効時 (LLAMA_TRELLIS_GROUPED_BATCH=0) は 1 バイトも確保しない。
inline void ensure_grouped_scratch_locked(PerDeviceScratch& ds, int hidden_dim, int ffn_dim, bool need_ep_bufs) {
    KTR_CUDA_CHECK(cudaSetDevice(ds.device_id));
    if (!ds.grp_initialized) {
        KTR_CUDA_CHECK(cudaMalloc(&ds.d_grp_x_rot, static_cast<size_t>(kGroupMaxChunkTokens) * hidden_dim * sizeof(float)));
        KTR_CUDA_CHECK(cudaMalloc(&ds.d_grp_gu_out, static_cast<size_t>(kGroupMaxPairsCap) * 2 * ffn_dim * sizeof(float)));
        KTR_CUDA_CHECK(cudaMalloc(&ds.d_grp_act, static_cast<size_t>(kGroupMaxPairsCap) * ffn_dim * sizeof(float)));
        KTR_CUDA_CHECK(cudaMalloc(&ds.d_grp_tiles_gu, static_cast<size_t>(kGroupMaxPairsCap) * 2 * sizeof(kisn_trellis::Ktr3GroupTile)));
        KTR_CUDA_CHECK(cudaMalloc(&ds.d_grp_tiles_dn, static_cast<size_t>(kGroupMaxPairsCap) * sizeof(kisn_trellis::Ktr3GroupTile)));
        KTR_CUDA_CHECK(cudaMallocHost(&ds.h_grp_tiles_gu_pinned, static_cast<size_t>(kGroupMaxPairsCap) * 2 * sizeof(kisn_trellis::Ktr3GroupTile)));
        KTR_CUDA_CHECK(cudaMallocHost(&ds.h_grp_tiles_dn_pinned, static_cast<size_t>(kGroupMaxPairsCap) * sizeof(kisn_trellis::Ktr3GroupTile)));
        KTR_CUDA_CHECK(cudaMallocHost(&ds.h_grp_ids_pinned, static_cast<size_t>(kGroupMaxPairsCap) * sizeof(int32_t)));
        KTR_CUDA_CHECK(cudaMalloc(&ds.d_grp_n_tiles_gu, sizeof(int)));
        KTR_CUDA_CHECK(cudaMalloc(&ds.d_grp_n_tiles_dn, sizeof(int)));
        ds.grp_initialized = true;
    }
    if (need_ep_bufs && !ds.grp_ep_out_initialized) {
        KTR_CUDA_CHECK(cudaMalloc(&ds.d_grp_ep_out, static_cast<size_t>(kGroupMaxPairsCap) * hidden_dim * sizeof(float)));
        KTR_CUDA_CHECK(cudaMallocHost(&ds.h_grp_x_rot_pinned, static_cast<size_t>(kGroupEpMaxChunkTokens) * hidden_dim * sizeof(float)));
        KTR_CUDA_CHECK(cudaMallocHost(&ds.h_grp_ep_out_pinned, static_cast<size_t>(kGroupMaxPairsCap) * hidden_dim * sizeof(float)));
        ds.grp_ep_out_initialized = true;
    }
}

inline void ensure_ep_plan_locked(int main_dev, int hidden_dim, int ffn_dim) {
    auto& st = state();
    if (st.ep_plan_ready) return;
    int n_devs = 0;
    KTR_CUDA_CHECK(cudaGetDeviceCount(&n_devs));
    n_devs = std::min(n_devs, kMaxDevices);
    if (n_devs <= 1) {
        st.ep_enabled = false;
        st.ep_plan_ready = true;
        return;
    }
    st.ep_n_devs = n_devs;
    st.ep_main_dev = main_dev;
    for (int d = 0; d < n_devs; ++d) {
        ensure_device_scratch_locked(d, hidden_dim, ffn_dim);
        KTR_CUDA_CHECK(cudaSetDevice(d));
        size_t free_b = 0, total_b = 0;
        KTR_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        const size_t res_b = (d == main_dev) ? kEpMainReserveBytes : kEpWorkerReserveBytes;
        st.ep_dev_free_bytes[d] = (free_b > res_b) ? (free_b - res_b) : 0u;
    }
    KTR_CUDA_CHECK(cudaSetDevice(main_dev));
    st.ep_plan_ready = true;
}

inline void ensure_layer_loaded_locked(int dev_id, int il) {
    auto& st = state();
    LayerRuntime& lr = st.layers[il];
    if (lr.loaded.load(std::memory_order_acquire)) return;

    char path_buf[1024];
    std::snprintf(path_buf, sizeof(path_buf), "%s/trellis-L%02d.bin", st.dir_path.c_str(), il);
    const int fd = ::open(path_buf, O_RDONLY);
    if (fd < 0) {
        std::fprintf(stderr, "[KISN_TRELLIS_V3] Failed to open %s\n", path_buf);
        std::abort();
    }

    uint32_t magic_ver[2] = {0u, 0u};
    pread_exact(fd, magic_ver, sizeof(magic_ver), 0);

    if (magic_ver[0] == kTrellisFileMagicV3 && magic_ver[1] == kTrellisFileVersionV3) {
        TrellisLayerFileHeaderV3 hdr3{};
        pread_exact(fd, &hdr3, sizeof(hdr3), 0);
        if (hdr3.layer_idx != il) {
            std::fprintf(stderr, "[KISN_TRELLIS_V3] Layer mismatch in %s (got %d, want %d)\n", path_buf, hdr3.layer_idx, il);
            std::abort();
        }
        lr.is_ktr3 = true;
        lr.n_experts = hdr3.n_experts;
        lr.hidden_dim = hdr3.hidden_dim;
        lr.ffn_dim = hdr3.ffn_dim;
        lr.fwht_in_size = hdr3.fwht_in_size;
        lr.fwht_mid_size = hdr3.fwht_mid_size;
        lr.pin_priority.assign(hdr3.expert_pin_flag, hdr3.expert_pin_flag + hdr3.n_experts);
        lr.modes.assign(hdr3.n_experts, kisn_trellis::kMode2p00Bit);
        lr.file_offsets.assign(hdr3.expert_offsets, hdr3.expert_offsets + hdr3.n_experts + 1);
        // AUTOMATON=3 用: 層ロード時に (頻度マップ優先度 + 静的ブロック構成) から O(1) PROSE マスク表を事前コンパイル
        lr.h_compiled_prose_mask.assign(static_cast<size_t>(hdr3.n_experts), 0xFFFFu);
        for (int e = 0; e < hdr3.n_experts; ++e) {
            uint32_t smask = 0u;
            int n_act = 0;
            for (int b = 0; b < hdr3.n_blocks; ++b) {
                if (hdr3.block_modes[e][b] != kisn_trellis::kModePruned0Bit) {
                    smask |= (1u << b);
                    ++n_act;
                }
            }
            const uint8_t prio = hdr3.expert_pin_flag[e];
            int drop_cnt = 0;
            if (prio < kisn_trellis::kAutoMapHotProtectPriority) {
                const int base_skip = std::max(1, st.auto_max_skip_blocks);
                drop_cnt = (prio < kisn_trellis::kAutoMapColdTailPriority) ? (base_skip + 1) : base_skip;
                const int max_safe_drop = std::max(0, n_act - kisn_trellis::kAutoMapMinKeepBlocks);
                drop_cnt = std::min(drop_cnt, max_safe_drop);
            }
            uint32_t cmask = smask;
            for (int b = hdr3.n_blocks - 1; b >= kisn_trellis::kAutoMapMinKeepBlocks && drop_cnt > 0; --b) {
                if (((cmask >> b) & 1u) != 0u) {
                    cmask &= ~(1u << b);
                    --drop_cnt;
                }
            }
            lr.h_compiled_prose_mask[static_cast<size_t>(e)] = cmask;
        }
        lr.h_ktr4_avg_bits.assign(static_cast<size_t>(hdr3.n_experts), 2.0f);
        lr.h_ktr4_sigma.assign(static_cast<size_t>(hdr3.n_experts), kisn_ktr4::kSigma2p00Bit);
        for (int e = 0; e < hdr3.n_experts; ++e) {
            float sum_b = 0.0f;
            for (int b = 0; b < hdr3.n_blocks; ++b) {
                const uint8_t bm = hdr3.block_modes[e][b];
                if (bm != kisn_trellis::kModePruned0Bit) {
                    sum_b += static_cast<float>(kisn_trellis::mode_to_rate_bits(bm));
                }
            }
            const float avg_b = (hdr3.n_blocks > 0)
                ? (sum_b / static_cast<float>(hdr3.n_blocks)) : 2.0f;
            lr.h_ktr4_avg_bits[static_cast<size_t>(e)] = avg_b;
            lr.h_ktr4_sigma[static_cast<size_t>(e)] = kisn_ktr4::avg_bits_to_static_sigma(avg_b);
        }
    } else if (magic_ver[0] == kTrellisFileMagicV2 && magic_ver[1] == kTrellisFileVersionV2) {
        TrellisLayerFileHeaderV2 hdr2{};
        pread_exact(fd, &hdr2, sizeof(hdr2), 0);
        if (hdr2.layer_idx != il) {
            std::fprintf(stderr, "[KISN_TRELLIS_V3] Layer mismatch in %s (got %d, want %d)\n", path_buf, hdr2.layer_idx, il);
            std::abort();
        }
        lr.is_ktr3 = false;
        lr.n_experts = hdr2.n_experts;
        lr.hidden_dim = hdr2.hidden_dim;
        lr.ffn_dim = hdr2.ffn_dim;
        lr.fwht_in_size = 1024;
        lr.fwht_mid_size = 256;
        lr.modes.assign(hdr2.expert_modes, hdr2.expert_modes + hdr2.n_experts);
        lr.pin_priority.assign(hdr2.expert_pin_flag, hdr2.expert_pin_flag + hdr2.n_experts);
        lr.file_offsets.assign(hdr2.expert_offsets, hdr2.expert_offsets + hdr2.n_experts + 1);
        lr.h_ktr4_avg_bits.assign(static_cast<size_t>(hdr2.n_experts), 2.0f);
        lr.h_ktr4_sigma.assign(static_cast<size_t>(hdr2.n_experts), kisn_ktr4::kSigma2p00Bit);
        for (int e = 0; e < hdr2.n_experts; ++e) {
            const float avg_b = static_cast<float>(kisn_trellis::mode_to_rate_bits(hdr2.expert_modes[e]));
            lr.h_ktr4_avg_bits[static_cast<size_t>(e)] = avg_b;
            lr.h_ktr4_sigma[static_cast<size_t>(e)] = kisn_ktr4::avg_bits_to_static_sigma(avg_b);
        }
    } else {
        std::fprintf(stderr, "[KISN_TRELLIS_V3] Unknown magic=0x%x ver=%u in %s\n", magic_ver[0], magic_ver[1], path_buf);
        std::abort();
    }

    ensure_device_scratch_locked(dev_id, lr.hidden_dim, lr.ffn_dim);
    KTR_CUDA_CHECK(cudaSetDevice(dev_id));
    lr.device_id = dev_id;
    if (st.first_moe_layer < 0 || il < st.first_moe_layer) {
        st.first_moe_layer = il;
    }
    if (il > st.last_moe_layer) {
        st.last_moe_layer = il;
    }
    if (lr.d_ktr4_sigma == nullptr && !lr.h_ktr4_sigma.empty()) {
        KTR_CUDA_CHECK(cudaMalloc(&lr.d_ktr4_sigma, lr.h_ktr4_sigma.size() * sizeof(float)));
        KTR_CUDA_CHECK(cudaMemcpy(lr.d_ktr4_sigma, lr.h_ktr4_sigma.data(),
                                  lr.h_ktr4_sigma.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    lr.fd = fd;
    lr.exp_sizes.resize(lr.n_experts);
    lr.d_pinned_ptrs.assign(lr.n_experts, nullptr);

    size_t max_exp_sz = 0;
    const size_t total_payload = static_cast<size_t>(lr.file_offsets[lr.n_experts] - lr.file_offsets[0]);
    for (int e = 0; e < lr.n_experts; ++e) {
        lr.exp_sizes[e] = static_cast<size_t>(lr.file_offsets[e + 1] - lr.file_offsets[e]);
        max_exp_sz = std::max(max_exp_sz, lr.exp_sizes[e]);
    }
    const size_t per_layer_budget = (st.total_cache_gb > 0.0)
                                        ? static_cast<size_t>((st.total_cache_gb * 1024.0 * 1024.0 * 1024.0) /
                                                              static_cast<double>(st.expected_layers))
                                        : total_payload;

    if (st.ep_enabled) {
        ensure_ep_plan_locked(dev_id, lr.hidden_dim, lr.ffn_dim);
    }

    if (st.ep_enabled && st.ep_n_devs > 1) {
        lr.full_resident = true;
        lr.ep_sharded = true;
        lr.exp_dev.assign(lr.n_experts, dev_id);
        std::vector<int> hot_order(lr.n_experts);
        for (int e = 0; e < lr.n_experts; ++e) hot_order[e] = e;
        std::stable_sort(hot_order.begin(), hot_order.end(), [&](int a, int b) {
            if (lr.pin_priority[a] != lr.pin_priority[b]) return lr.pin_priority[a] > lr.pin_priority[b];
            return lr.exp_sizes[a] > lr.exp_sizes[b];
        });
        double sum_free = 0.0;
        for (int d = 0; d < st.ep_n_devs; ++d) sum_free += static_cast<double>(st.ep_dev_free_bytes[d]);
        std::vector<size_t> dev_cap(st.ep_n_devs, 0u), dev_used(st.ep_n_devs, 0u);
        std::vector<std::vector<int>> dev_exps(st.ep_n_devs);
        for (int d = 0; d < st.ep_n_devs; ++d) {
            const double frac = (sum_free > 0.0) ? (static_cast<double>(st.ep_dev_free_bytes[d]) / sum_free)
                                                 : (1.0 / static_cast<double>(st.ep_n_devs));
            dev_cap[d] = static_cast<size_t>(frac * static_cast<double>(total_payload) * 1.03);
        }
        int rr = il % st.ep_n_devs;
        for (int e : hot_order) {
            int chosen = -1;
            for (int s = 0; s < st.ep_n_devs; ++s) {
                const int d = (rr + s) % st.ep_n_devs;
                if (dev_used[d] + lr.exp_sizes[e] <= dev_cap[d]) {
                    chosen = d;
                    rr = (d + 1) % st.ep_n_devs;
                    break;
                }
            }
            if (chosen < 0) {
                double best_rem = -1e30;
                for (int d = 0; d < st.ep_n_devs; ++d) {
                    const double rem = static_cast<double>(st.ep_dev_free_bytes[d]) / static_cast<double>(st.expected_layers) -
                                       static_cast<double>(dev_used[d]);
                    if (rem > best_rem) { best_rem = rem; chosen = d; }
                }
            }
            lr.exp_dev[e] = chosen;
            dev_exps[chosen].push_back(e);
            dev_used[chosen] += lr.exp_sizes[e];
        }
        std::vector<uint8_t> h_tmp(total_payload);
        pread_exact(fd, h_tmp.data(), total_payload, static_cast<off_t>(lr.file_offsets[0]));
        ::close(fd);
        lr.fd = -1;
        for (int d = 0; d < st.ep_n_devs; ++d) {
            if (dev_used[d] == 0) continue;
            KTR_CUDA_CHECK(cudaSetDevice(d));
            KTR_CUDA_CHECK(cudaMalloc(&lr.d_ep_blobs[d], dev_used[d]));
            std::vector<uint8_t> h_dev(dev_used[d]);
            size_t cur = 0;
            for (int e : dev_exps[d]) {
                const size_t src_off = static_cast<size_t>(lr.file_offsets[e] - lr.file_offsets[0]);
                std::memcpy(h_dev.data() + cur, h_tmp.data() + src_off, lr.exp_sizes[e]);
                lr.d_pinned_ptrs[e] = lr.d_ep_blobs[d] + cur;
                cur += lr.exp_sizes[e];
            }
            KTR_CUDA_CHECK(cudaMemcpy(lr.d_ep_blobs[d], h_dev.data(), dev_used[d], cudaMemcpyHostToDevice));
        }
        KTR_CUDA_CHECK(cudaSetDevice(dev_id));
    } else if (st.total_cache_gb <= 0.0 || per_layer_budget >= total_payload) {
        lr.full_resident = true;
        KTR_CUDA_CHECK(cudaMalloc(&lr.d_resident_blob, total_payload));
        // UMA (DGX Spark 128 GB) 上で 1 層 2.4 GiB の一時 CPU バッファ重複確保による OOM を防ぐため、
        // 64 MiB チャンクで逐次 pread -> H2D 転送し、読込済みページキャッシュを即座に解放する。
        const size_t chunk_cap_b = std::min(total_payload, kLayerLoadStreamChunkBytes);
        std::vector<uint8_t> h_chunk(chunk_cap_b);
        for (size_t off = 0; off < total_payload; off += chunk_cap_b) {
            const size_t n = std::min(chunk_cap_b, total_payload - off);
            pread_exact(fd, h_chunk.data(), n, static_cast<off_t>(lr.file_offsets[0] + off));
            KTR_CUDA_CHECK(cudaMemcpy(lr.d_resident_blob + off, h_chunk.data(), n, cudaMemcpyHostToDevice));
        }
#if defined(__linux__)
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
        for (int e = 0; e < lr.n_experts; ++e) {
            lr.d_pinned_ptrs[e] = lr.d_resident_blob + (lr.file_offsets[e] - lr.file_offsets[0]);
        }
        KTR_CUDA_CHECK(cudaMalloc(&lr.d_exp_ptrs_gpu, static_cast<size_t>(lr.n_experts) * sizeof(uint8_t*)));
        KTR_CUDA_CHECK(cudaMemcpy(lr.d_exp_ptrs_gpu, lr.d_pinned_ptrs.data(),
                                  static_cast<size_t>(lr.n_experts) * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        KTR_CUDA_CHECK(cudaMalloc(&lr.d_exp_modes_gpu, static_cast<size_t>(lr.n_experts) * sizeof(uint8_t)));
        KTR_CUDA_CHECK(cudaMemcpy(lr.d_exp_modes_gpu, lr.modes.data(),
                                  static_cast<size_t>(lr.n_experts) * sizeof(uint8_t), cudaMemcpyHostToDevice));
        KTR_CUDA_CHECK(cudaMalloc(&lr.d_pin_priority_gpu, static_cast<size_t>(lr.n_experts) * sizeof(uint8_t)));
        KTR_CUDA_CHECK(cudaMemcpy(lr.d_pin_priority_gpu, lr.pin_priority.data(),
                                  static_cast<size_t>(lr.n_experts) * sizeof(uint8_t), cudaMemcpyHostToDevice));
        ::close(fd);
        lr.fd = -1;
    } else {
        lr.full_resident = false;
        std::vector<int> priority_order(lr.n_experts);
        for (int e = 0; e < lr.n_experts; ++e) priority_order[e] = e;
        std::stable_sort(priority_order.begin(), priority_order.end(), [&](int a, int b) {
            if (lr.pin_priority[a] != lr.pin_priority[b]) return lr.pin_priority[a] > lr.pin_priority[b];
            return lr.exp_sizes[a] > lr.exp_sizes[b];
        });
        const int n_lru = kHybridLruSlotsPerLayer;
        size_t min_exp_sz = max_exp_sz;
        for (int e = 0; e < lr.n_experts; ++e) min_exp_sz = std::min(min_exp_sz, lr.exp_sizes[e]);
        std::vector<int> pinned_ids;
        std::vector<uint8_t> is_pinned(lr.n_experts, 0u);
        size_t pinned_bytes = 0;
        const size_t min_lru_bytes = static_cast<size_t>(n_lru) * ((min_exp_sz + 127u) & ~static_cast<size_t>(127u));
        const size_t initial_pin_cap = (per_layer_budget > min_lru_bytes) ? (per_layer_budget - min_lru_bytes) : 0u;
        for (int e : priority_order) {
            if (pinned_bytes + lr.exp_sizes[e] <= initial_pin_cap) {
                pinned_ids.push_back(e);
                is_pinned[e] = 1u;
                pinned_bytes += lr.exp_sizes[e];
            }
        }
        auto compute_cold_stride = [&]() -> size_t {
            size_t cold_max = 0;
            for (int e = 0; e < lr.n_experts; ++e) {
                if (!is_pinned[e]) cold_max = std::max(cold_max, lr.exp_sizes[e]);
            }
            return (cold_max + 127u) & ~static_cast<size_t>(127u);
        };
        size_t cold_stride = compute_cold_stride();
        while (!pinned_ids.empty() && pinned_bytes + static_cast<size_t>(n_lru) * cold_stride > per_layer_budget) {
            const int pop_e = pinned_ids.back();
            pinned_ids.pop_back();
            is_pinned[pop_e] = 0u;
            pinned_bytes -= lr.exp_sizes[pop_e];
            cold_stride = compute_cold_stride();
        }
        if (cold_stride == 0) cold_stride = (max_exp_sz + 127u) & ~static_cast<size_t>(127u);
        lr.lru_slot_stride = cold_stride;
        const size_t lru_bytes = static_cast<size_t>(n_lru) * lr.lru_slot_stride;
        if (pinned_bytes > 0) {
            KTR_CUDA_CHECK(cudaMalloc(&lr.d_resident_blob, pinned_bytes));
            std::vector<uint8_t> h_pin(pinned_bytes);
            size_t cur = 0;
            for (int e : pinned_ids) {
                pread_exact(fd, h_pin.data() + cur, lr.exp_sizes[e], static_cast<off_t>(lr.file_offsets[e]));
                lr.d_pinned_ptrs[e] = lr.d_resident_blob + cur;
                cur += lr.exp_sizes[e];
            }
            KTR_CUDA_CHECK(cudaMemcpy(lr.d_resident_blob, h_pin.data(), pinned_bytes, cudaMemcpyHostToDevice));
#if defined(__linux__)
            (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
        }
        KTR_CUDA_CHECK(cudaMalloc(&lr.d_lru_pool, lru_bytes));
        lr.n_lru_slots = n_lru;
        lr.slot_of_expert.assign(lr.n_experts, -1);
        lr.expert_of_slot.assign(n_lru, -1);
        lr.slot_refbit.assign(n_lru, 0u);
        lr.slot_p0_locked.assign(n_lru, 0u);
        lr.slot_p1_in_flight.assign(n_lru, 0u);
        lr.slot_p1_ready_pending.assign(n_lru, 0u);
        lr.slot_p1_ready_ev.resize(n_lru, nullptr);
        for (int s = 0; s < n_lru; ++s) {
            KTR_CUDA_CHECK(cudaEventCreateWithFlags(&lr.slot_p1_ready_ev[s], cudaEventDisableTiming));
        }
        KTR_CUDA_CHECK(cudaEventCreateWithFlags(&lr.p0_layer_done_ev, cudaEventDisableTiming));
        lr.p0_layer_event_recorded = false;
        lr.cold_trans.assign(static_cast<size_t>(lr.n_experts), ColdTransEntry{});
        if (st.bus_prio_enabled) {
            ensure_bus_prio_device_resources_locked(st.devs[dev_id]);
            ensure_p1_worker_started_locked();
        }
    }
    // L2 常駐オートマトン履歴マップ & 事前コンパイル O(1) マスク表を初期化 (DS41 で計 4.5 KiB/層)
    if (lr.is_ktr3) {
        KTR_CUDA_CHECK(cudaSetDevice(dev_id));
        KTR_CUDA_CHECK(cudaMalloc(&lr.d_auto_hist_mask, static_cast<size_t>(lr.n_experts) * sizeof(uint32_t)));
        KTR_CUDA_CHECK(cudaMalloc(&lr.d_auto_hist_hits, static_cast<size_t>(lr.n_experts) * sizeof(uint32_t)));
        KTR_CUDA_CHECK(cudaMalloc(&lr.d_compiled_prose_mask, static_cast<size_t>(lr.n_experts) * sizeof(uint32_t)));
        KTR_CUDA_CHECK(cudaMemcpy(lr.d_compiled_prose_mask, lr.h_compiled_prose_mask.data(),
                                  static_cast<size_t>(lr.n_experts) * sizeof(uint32_t), cudaMemcpyHostToDevice));
        kernel_reset_auto_hist_map<<<(lr.n_experts + 63) / 64, 64>>>(
            lr.d_auto_hist_mask, lr.d_auto_hist_hits, lr.n_experts);
        KTR_CUDA_CHECK(cudaGetLastError());
        lr.auto_hist_epoch = st.auto_hist_global_epoch;
        lr.h_session_hits.assign(static_cast<size_t>(lr.n_experts), 0u);
    }
    lr.loaded.store(true, std::memory_order_release);
}

// BUS_PRIO=0 従来の同期解決パス (比較用ベースラインとして 100% 維持)
inline uint8_t* resolve_expert_ptr_locked(
    LayerRuntime& lr,
    PerDeviceScratch& ds,
    int e_id,
    const std::vector<uint8_t>& chunk_locked_slots,
    cudaStream_t st) {
    auto& gst = state();
    gst.stat_total_evals.fetch_add(1, std::memory_order_relaxed);
    if (lr.d_pinned_ptrs[e_id] != nullptr) return lr.d_pinned_ptrs[e_id];
    int32_t sl = lr.slot_of_expert[e_id];
    if (sl >= 0) {
        lr.slot_refbit[sl] = 1u;
        return lr.d_lru_pool + static_cast<size_t>(sl) * lr.lru_slot_stride;
    }
    int guard = 0;
    while (true) {
        const int cand = lr.clock_hand;
        lr.clock_hand = (lr.clock_hand + 1) % lr.n_lru_slots;
        if (chunk_locked_slots[cand] != 0u) {
            if (++guard > lr.n_lru_slots * 4) {
                std::fprintf(stderr, "[KISN_TRELLIS_V3] LRU pool exhausted within single chunk\n");
                std::abort();
            }
            continue;
        }
        if (lr.slot_refbit[cand] == 0u) { sl = cand; break; }
        lr.slot_refbit[cand] = 0u;
    }
    const uint32_t prev_sess_hits =
        (static_cast<size_t>(e_id) < lr.h_session_hits.size()) ? lr.h_session_hits[static_cast<size_t>(e_id)]++ : 0u;
    const int32_t old_e = lr.expert_of_slot[sl];
    if (old_e >= 0) lr.slot_of_expert[old_e] = -1;
    lr.expert_of_slot[sl] = e_id;
    lr.slot_of_expert[e_id] = sl;
    // AUTOMATON=2: 頻度下位コールド体の単発ミス (セッション内発火 < 4 回) は揮発 refbit=0 として
    // ウォーム帯の追い出し (LRU 汚染) を防ぐ。会話内で繰り返し出る体は自動昇格 (refbit=1) する。
    const bool cold_volatile_bypass =
        (gst.automaton_mode >= 2 &&
         gst.auto_decode_step > kisn_auto::kDefaultPrefixAnchorTokens &&
         lr.pin_priority[e_id] < kisn_trellis::kAutoMapColdTailPriority &&
         prev_sess_hits < kisn_trellis::kAutoHistPromoteHits);
    lr.slot_refbit[sl] = cold_volatile_bypass ? 0u : 1u;

    const size_t sz = lr.exp_sizes[e_id];
    pread_exact(lr.fd, ds.h_stage_pinned, sz, static_cast<off_t>(lr.file_offsets[e_id]));
    uint8_t* dst = lr.d_lru_pool + static_cast<size_t>(sl) * lr.lru_slot_stride;
    KTR_CUDA_CHECK(cudaMemcpyAsync(dst, ds.h_stage_pinned, sz, cudaMemcpyHostToDevice, st));
    KTR_CUDA_CHECK(cudaStreamSynchronize(st));
    gst.stat_ssd_misses.fetch_add(1, std::memory_order_relaxed);
    gst.stat_ssd_bytes.fetch_add(sz, std::memory_order_relaxed);
    return dst;
}

// BUS_PRIO=1 ハードウェア帯域優先解決パス:
//   - ヒット時: P1 低優先度ストリームで先読み済みなら cudaStreamWaitEvent のみ発行 (CPU 同期 0 回!)。
//   - ミス時: ScopedP0BusGuard で P1 ワーカーを即時停止させた上で、ロック外で P0 ピンポン領域へ
//     pread -> cudaMemcpyAsync(st) -> cudaEventRecord を行い、cudaStreamSynchronize(st) を完全に撤廃する。
inline uint8_t* resolve_expert_ptr_bus_prio(
    LayerRuntime& lr,
    PerDeviceScratch& ds,
    int e_id,
    std::vector<int>& chunk_locked_list,
    cudaStream_t st) {
    auto& gst = state();
    gst.stat_total_evals.fetch_add(1, std::memory_order_relaxed);
    if (lr.d_pinned_ptrs[e_id] != nullptr) return lr.d_pinned_ptrs[e_id];

    int32_t sl = -1;
    bool is_hit = false;
    bool need_p1_wait = false;
    while (true) {
        std::unique_lock<std::mutex> slk(lr.slot_mu);
        const int32_t cur_sl = lr.slot_of_expert[e_id];
        if (cur_sl >= 0) {
            sl = cur_sl;
            is_hit = true;
            lr.slot_refbit[sl] = 1u;
            if (lr.slot_p0_locked[sl] == 0u) {
                lr.slot_p0_locked[sl] = 1u;
                chunk_locked_list.push_back(sl);
            }
            if (lr.slot_p1_ready_pending[sl] != 0u) {
                need_p1_wait = true;
                lr.slot_p1_ready_pending[sl] = 0u;
            }
            break;
        }
        int guard = 0;
        int chosen = -1;
        while (guard <= lr.n_lru_slots * 4) {
            const int cand = lr.clock_hand;
            lr.clock_hand = (lr.clock_hand + 1) % lr.n_lru_slots;
            if (lr.slot_p0_locked[cand] != 0u || lr.slot_p1_in_flight[cand] != 0u) {
                ++guard;
                continue;
            }
            if (lr.slot_refbit[cand] == 0u) {
                chosen = cand;
                break;
            }
            lr.slot_refbit[cand] = 0u;
            ++guard;
        }
        if (chosen < 0) {
            // P1 の 1 スロット解放待ちの極めて稀な競合時のみロックを手放して再試行
            slk.unlock();
            std::this_thread::yield();
            continue;
        }
        sl = chosen;
        const uint32_t prev_sess_hits =
            (static_cast<size_t>(e_id) < lr.h_session_hits.size()) ? lr.h_session_hits[static_cast<size_t>(e_id)]++ : 0u;
        const int32_t old_e = lr.expert_of_slot[sl];
        if (old_e >= 0) lr.slot_of_expert[old_e] = -1;
        lr.expert_of_slot[sl] = e_id;
        lr.slot_of_expert[e_id] = sl;
        lr.slot_p0_locked[sl] = 1u;
        chunk_locked_list.push_back(sl);
        const bool cold_volatile_bypass =
            (gst.automaton_mode >= 2 &&
             gst.auto_decode_step > kisn_auto::kDefaultPrefixAnchorTokens &&
             lr.pin_priority[e_id] < kisn_trellis::kAutoMapColdTailPriority &&
             prev_sess_hits < kisn_trellis::kAutoHistPromoteHits);
        lr.slot_refbit[sl] = cold_volatile_bypass ? 0u : 1u;
        if (lr.slot_p1_ready_pending[sl] != 0u) {
            // 追い出し先スロットに P1 の未完了 H2D が残っていれば上書き前に GPU 側で完了を待つ (WAW 防止)
            need_p1_wait = true;
            lr.slot_p1_ready_pending[sl] = 0u;
        }
        break;
    }

    uint8_t* dst = lr.d_lru_pool + static_cast<size_t>(sl) * lr.lru_slot_stride;
    if (is_hit) {
        if (need_p1_wait) {
            KTR_CUDA_CHECK(cudaStreamWaitEvent(st, lr.slot_p1_ready_ev[sl], 0));
            gst.stat_p1_hits.fetch_add(1, std::memory_order_relaxed);
        }
        return dst;
    }

    // P0 実ミス区間: P1 先読みワーカーへ即座に譲歩を通知し、NVMe/LPDDR5x 帯域を 100% 専有する。
    ScopedP0BusGuard p0_miss_guard(gst.bus_p0_active_count, true);
    if (need_p1_wait) {
        KTR_CUDA_CHECK(cudaStreamWaitEvent(st, lr.slot_p1_ready_ev[sl], 0));
    }
    const int buf_idx = ds.p0_stage_next_idx;
    ds.p0_stage_next_idx = (buf_idx + 1) % kBusP0StageBufCount;
    if (ds.p0_stage_used[buf_idx]) {
        // このピンポン面だけ前回の H2D 完了を待つ (別面の H2D や MoE カーネルは止めない)
        KTR_CUDA_CHECK(cudaEventSynchronize(ds.p0_stage_done_ev[buf_idx]));
    }
    const size_t sz = lr.exp_sizes[e_id];
    pread_exact(lr.fd, ds.h_p0_stage_pinned[buf_idx], sz, static_cast<off_t>(lr.file_offsets[e_id]));
    KTR_CUDA_CHECK(cudaMemcpyAsync(dst, ds.h_p0_stage_pinned[buf_idx], sz, cudaMemcpyHostToDevice, st));
    KTR_CUDA_CHECK(cudaEventRecord(ds.p0_stage_done_ev[buf_idx], st));
    ds.p0_stage_used[buf_idx] = true;
    gst.stat_ssd_misses.fetch_add(1, std::memory_order_relaxed);
    gst.stat_ssd_bytes.fetch_add(sz, std::memory_order_relaxed);
    return dst;
}

inline void finish_layer_end(
    int dev_id,
    int il,
    const void* begin_out,
    void* dst_out,
    size_t nbytes,
    cudaStream_t st) {
    auto& gst = state();
    if (gst.ep_pending.active && gst.ep_pending.il == il) {
        const int n_devs = gst.ep_n_devs;
        const int D = gst.ep_pending.hidden_dim;
        const size_t vec_bytes = static_cast<size_t>(D) * sizeof(float);
        float* dst_f = static_cast<float*>(dst_out);
        const float* beg_f = static_cast<const float*>(begin_out);
        KTR_CUDA_CHECK(cudaSetDevice(dev_id));
        if (beg_f != nullptr && dst_f != beg_f && gst.ep_pending.dev_cnt[dev_id] > 0) {
            for (int loc = 0; loc < gst.ep_pending.dev_cnt[dev_id]; ++loc) {
                const int p = gst.ep_pending.dev_orig_p[dev_id][loc];
                KTR_CUDA_CHECK(cudaMemcpyAsync(dst_f + static_cast<size_t>(p) * D, beg_f + static_cast<size_t>(p) * D,
                                               vec_bytes, cudaMemcpyDeviceToDevice, st));
            }
        }
        for (int d = 0; d < n_devs; ++d) {
            const int m = gst.ep_pending.dev_cnt[d];
            if (m == 0 || d == dev_id) continue;
            KTR_CUDA_CHECK(cudaSetDevice(d));
            KTR_CUDA_CHECK(cudaStreamSynchronize(gst.devs[d].ep_stream));
            KTR_CUDA_CHECK(cudaSetDevice(dev_id));
            for (int loc = 0; loc < m; ++loc) {
                const int p = gst.ep_pending.dev_orig_p[d][loc];
                KTR_CUDA_CHECK(cudaMemcpyAsync(dst_f + static_cast<size_t>(p) * D,
                                               gst.devs[d].h_ep_out_pinned + static_cast<size_t>(loc) * D,
                                               vec_bytes, cudaMemcpyHostToDevice, st));
            }
        }
        gst.ep_pending.active = false;
        return;
    }
    if (begin_out != nullptr && dst_out != begin_out) {
        KTR_CUDA_CHECK(cudaSetDevice(dev_id));
        KTR_CUDA_CHECK(cudaMemcpyAsync(dst_out, begin_out, nbytes, cudaMemcpyDeviceToDevice, st));
    }
}

inline bool is_automaton_enabled() {
    return is_enabled() && state().automaton_mode > 0;
}

inline void ensure_automaton_gpu_ready(int dev_id) {
    auto& gst = state();
    KTR_CUDA_CHECK(gst.automaton.init_gpu(dev_id));
    if (!gst.auto_vocab_lut_attempted) {
        gst.auto_vocab_lut_attempted = true;
        // DS41 専用フォールバックパスは DS41 (L00..L39) のみ許可し、他モデル (LingSante 等) の誤読込を防ぐ。
        const bool is_ds41_layout = (gst.effective_first_moe_layer() == 0 && gst.expected_layers == kDefaultExpectedLayers);
        const std::string candidates[3] = {
            gst.auto_vocab_lut_path,
            gst.dir_path + "/vocab_auto_lut.bin",
            is_ds41_layout ? std::string("/tmp/ktr3_universal/ds41_vocab_auto_lut.bin") : std::string(),
        };
        for (const std::string& p : candidates) {
            if (!p.empty() && gst.automaton.load_vocab_lut_file(p.c_str())) {
                std::fprintf(stderr, "[KISN_TRELLIS_V3] Loaded O(1) GPU Vocab Action LUT: %s (%d tokens)\n",
                             p.c_str(), gst.automaton.vocab_lut_len());
                break;
            }
        }
    }
}

// GPU 常駐の最終ロジット (`result_output`, [vocab_size, n_outputs]) から直接 Top-1/Top-2 マージンと
// O(1) 語彙アクションマップを評価し、次トークンの GPU 側 `d_ctrl->force_dense` を更新する (0 B D2H・同期 0 回)。
inline void observe_gpu_logits(int dev_id, const float* d_logits, int32_t vocab_size, int32_t n_outputs, cudaStream_t st) {
    auto& gst = state();
    if (gst.automaton_mode <= 0 || d_logits == nullptr || vocab_size <= 0 || n_outputs <= 0) return;
    ensure_automaton_gpu_ready(dev_id);
    if (n_outputs > 1) {
        // Prefill: 冒頭アンカー保護へリセット (force_dense = 1) & 層別履歴マップエポック更新
        gst.auto_decode_step = 0;
        ++gst.auto_hist_global_epoch;
        gst.automaton.reset();
        KTR_CUDA_CHECK(gst.automaton.sync_ctrl_to_gpu(st));
        return;
    }
    ++gst.auto_decode_step;
    if (gst.auto_decode_step <= kisn_auto::kDefaultPrefixAnchorTokens) {
        // 応答冒頭 N トークンは常に Dense 保護
        return;
    }
    // Prefill 直後の初回通過で基本状態を PROSE_BODY へ遷移させ、以降は GPU 語彙マップ + マージンで自動保護
    const uint8_t dummy_space = static_cast<uint8_t>(' ');
    gst.automaton.observe_token_bytes(&dummy_space, 1);
    KTR_CUDA_CHECK(gst.automaton.eval_logits_margin_gpu(d_logits, vocab_size, st));
}

// 1 チャンク分の KTR3 実行ヘルパ (常駐 / EP / LRU 共通)
inline void run_ktr3_chunk_on_device(
    PerDeviceScratch& ds,
    int n_pairs,
    int D,
    int M,
    int fwht_mid_size,
    float limit,
    bool use_auto_gate,
    bool auto_map_linked,
    bool is_hist_probe_step,
    const uint32_t* d_force_dense_flag,
    uint32_t* d_hist_mask,
    uint32_t* d_hist_hits,
    float auto_min_energy_frac,
    int auto_max_skip_blocks,
    float* out_buf,
    int target_blocks,
    cudaStream_t st) {
    if (use_auto_gate && auto_min_energy_frac > 0.0f && auto_max_skip_blocks > 0) {
        if (auto_map_linked && !is_hist_probe_step && d_hist_mask != nullptr) {
            // 履歴キャッシュ高速パス: GPU L2 履歴マップを W1/W3/W2 全行列へ 0 同期適用し、
            // W1 + W3 を 1 段融合カーネルで同時実行する (W1 の末尾ブロック読込も削減!)。
            kisn_trellis::kernel_ktr3_apply_hist_mask<<<(n_pairs + 63) / 64, 64, 0, st>>>(
                ds.d_ktr3_gu, ds.d_ktr3_dn, d_force_dense_flag, d_hist_mask, d_hist_hits, n_pairs);
            const int gu_sk = kisn_trellis::choose_trellis_split_k(
                M / kisn_trellis::kStripRows, (D / kisn_trellis::kVDimUnified) / kisn_trellis::kWarpSize, n_pairs * 2, target_blocks);
            if (gu_sk > 1) {
                KTR_CUDA_CHECK(cudaMemsetAsync(ds.d_gu_out, 0, static_cast<size_t>(n_pairs * 2) * M * sizeof(float), st));
            }
            kisn_trellis::launch_ktr3_batched_gu_v2(ds.d_ktr3_gu, n_pairs * 2, ds.luts, M, D, st, target_blocks);
        } else {
            // 2 段プローブゲートパス: W1 先行 -> GPU オートマトン + 頻度マップ優先度判定 + L2 履歴更新 -> W3/W2
            const int w1_sk = kisn_trellis::choose_trellis_split_k(
                M / kisn_trellis::kStripRows, (D / kisn_trellis::kVDimUnified) / kisn_trellis::kWarpSize, n_pairs, target_blocks);
            if (w1_sk > 1) {
                KTR_CUDA_CHECK(cudaMemsetAsync(ds.d_gu_out, 0, static_cast<size_t>(n_pairs * 2) * M * sizeof(float), st));
            }
            kisn_trellis::launch_ktr3_batched_gu_v2(ds.d_ktr3_gu, n_pairs, ds.luts, M, D, st, target_blocks);
            kisn_trellis::kernel_ktr3_gate_energy_mask<<<n_pairs, kisn_trellis::kBlockNeurons, 0, st>>>(
                ds.d_gu_out, ds.d_ktr3_gu + n_pairs, ds.d_ktr3_dn, d_force_dense_flag,
                n_pairs, M, limit, auto_min_energy_frac, auto_max_skip_blocks,
                auto_map_linked, d_hist_mask, d_hist_hits);
            kisn_trellis::launch_ktr3_batched_gu_v2(ds.d_ktr3_gu + n_pairs, n_pairs, ds.luts, M, D, st, target_blocks);
        }
    } else {
        // 標準 1 段融合パス (W1 + W3 一括起動)
        const int gu_sk = kisn_trellis::choose_trellis_split_k(
            M / kisn_trellis::kStripRows, (D / kisn_trellis::kVDimUnified) / kisn_trellis::kWarpSize, n_pairs * 2, target_blocks);
        if (gu_sk > 1) {
            KTR_CUDA_CHECK(cudaMemsetAsync(ds.d_gu_out, 0, static_cast<size_t>(n_pairs * 2) * M * sizeof(float), st));
        }
        kisn_trellis::launch_ktr3_batched_gu_v2(ds.d_ktr3_gu, n_pairs * 2, ds.luts, M, D, st, target_blocks);
    }

    const int swiglu_elems = n_pairs * M;
    kisn_trellis::kernel_swiglu_clamp_f32<<<(swiglu_elems + 255) / 256, 256, 0, st>>>(
        ds.d_gu_out, ds.d_act, n_pairs, M, limit);
    launch_fwht_dispatch(ds.d_act, ds.d_act_rot, n_pairs, M, fwht_mid_size, st);

    const int dn_sk = kisn_trellis::choose_trellis_split_k(
        D / kisn_trellis::kStripRows, (M / kisn_trellis::kVDimUnified) / kisn_trellis::kWarpSize, n_pairs, target_blocks);
    if (dn_sk > 1) {
        KTR_CUDA_CHECK(cudaMemsetAsync(out_buf, 0, static_cast<size_t>(n_pairs) * D * sizeof(float), st));
    }
    kisn_trellis::launch_ktr3_batched_down_v2(ds.d_ktr3_dn, n_pairs, ds.luts, D, M, st, target_blocks);
}

// ============================================================================
// Grouped-Expert バッチ KTR3 実行ヘルパ 3 種 (常駐 / マルチ GPU EP / ハイブリッド LRU)
//   - LLAMA_TRELLIS_GROUPED_BATCH=1 かつ n_tokens >= 2 の KTR3 層でのみ呼ばれる。
//   - 出力配列 d_out[0 .. n_tokens * top_k - 1, D] は従来パスと同一レイアウト・同一数値を保証する。
// ============================================================================

// (1) 100% Zero-SSD 常駐パス用: GPU 1 ブロックグルーパーにより CPU 同期ゼロで実行する。
inline void run_ktr3_grouped_full_resident(
    LayerRuntime& lr,
    PerDeviceScratch& ds,
    const float* d_x,
    const int32_t* d_ids,
    float* d_out,
    int n_tokens,
    int top_k,
    float limit,
    cudaStream_t st) {
    auto& gst = state();
    const int D = lr.hidden_dim;
    const int M = lr.ffn_dim;
    if (!ds.grp_initialized) {
        std::lock_guard<std::mutex> lk(gst.mu);
        ensure_grouped_scratch_locked(ds, D, M, false);
    }
    const int max_tc = std::max(1, std::min(kGroupMaxChunkTokens, kGroupMaxPairsCap / std::max(1, top_k)));
    for (int t0 = 0; t0 < n_tokens; t0 += max_tc) {
        const int tc = std::min(max_tc, n_tokens - t0);
        const int n_pairs = tc * top_k;
        const float* x_chunk = d_x + static_cast<size_t>(t0) * D;
        const int32_t* ids_chunk = d_ids + static_cast<size_t>(t0) * top_k;
        float* out_chunk = d_out + static_cast<size_t>(t0) * top_k * D;

        launch_fwht_dispatch(x_chunk, ds.d_grp_x_rot, tc, D, lr.fwht_in_size, st);
        // d_grp_gu_out は SwiGLU 完了後に d_act_rot 出力先として再利用する (同一ストリーム FIFO)
        kernel_build_ktr3_group_tiles_gpu<<<1, kGroupBuilderBlockThreads, 0, st>>>(
            ids_chunk, lr.d_exp_ptrs_gpu, ds.d_grp_x_rot, ds.d_grp_gu_out, ds.d_grp_gu_out, out_chunk,
            ds.d_grp_tiles_gu, ds.d_grp_tiles_dn, ds.d_grp_n_tiles_gu, ds.d_grp_n_tiles_dn,
            n_pairs, lr.n_experts, top_k, D, M);

        // 鳩の巣原理によるタイル数厳密上界: min(n_pairs, n_experts + (n_pairs - 1) / 8)
        const int max_dn_tiles = std::min(n_pairs, lr.n_experts + (n_pairs - 1) / kisn_trellis::kGroupTileMaxTokens);
        const int est_min_tiles = std::max(1, (n_pairs + kisn_trellis::kGroupTileMaxTokens - 1) / kisn_trellis::kGroupTileMaxTokens);
        const int gu_sk = kisn_trellis::choose_trellis_split_k(
            M / kisn_trellis::kStripRows, (D / kisn_trellis::kVDimUnified) / kisn_trellis::kWarpSize,
            est_min_tiles * 2, kisn_trellis::kTargetGridBlocks);
        if (gu_sk > 1) {
            KTR_CUDA_CHECK(cudaMemsetAsync(ds.d_grp_gu_out, 0, static_cast<size_t>(n_pairs * 2) * M * sizeof(float), st));
        }
        kisn_trellis::launch_ktr3_grouped_gu_v2(
            ds.d_grp_tiles_gu, ds.d_grp_n_tiles_gu, max_dn_tiles * 2, gu_sk, ds.luts, M, D, st);

        const int swiglu_elems = n_pairs * M;
        kisn_trellis::kernel_swiglu_clamp_f32<<<(swiglu_elems + 255) / 256, 256, 0, st>>>(
            ds.d_grp_gu_out, ds.d_grp_act, n_pairs, M, limit);
        launch_fwht_dispatch(ds.d_grp_act, ds.d_grp_gu_out, n_pairs, M, lr.fwht_mid_size, st);

        const int dn_sk = kisn_trellis::choose_trellis_split_k(
            D / kisn_trellis::kStripRows, (M / kisn_trellis::kVDimUnified) / kisn_trellis::kWarpSize,
            est_min_tiles, kisn_trellis::kTargetGridBlocks);
        if (dn_sk > 1) {
            KTR_CUDA_CHECK(cudaMemsetAsync(out_chunk, 0, static_cast<size_t>(n_pairs) * D * sizeof(float), st));
        }
        kisn_trellis::launch_ktr3_grouped_down_v2(
            ds.d_grp_tiles_dn, ds.d_grp_n_tiles_dn, max_dn_tiles, dn_sk, ds.luts, D, M, st);
    }
}

// (2) マルチ GPU Expert-Parallel (EP) パス用 (Orchestra V100+3090 等):
//     各 GPU 担当ペアを expert_id ごとに束ね、全 GPU で並列に Grouped-Expert GEMM を実行する。
inline void run_ktr3_grouped_ep(
    int dev_id,
    int il,
    LayerRuntime& lr,
    PerDeviceScratch& ds,
    const float* d_x,
    const int32_t* d_ids,
    float* d_out,
    int n_tokens,
    int top_k,
    float limit,
    cudaStream_t st,
    int phase) {
    auto& gst = state();
    const int n_devs = gst.ep_n_devs;
    const int D = lr.hidden_dim;
    const int M = lr.ffn_dim;
    {
        std::lock_guard<std::mutex> lk(gst.mu);
        for (int d = 0; d < n_devs; ++d) {
            if (!gst.devs[d].grp_initialized || !gst.devs[d].grp_ep_out_initialized) {
                ensure_grouped_scratch_locked(gst.devs[d], D, M, true);
            }
        }
        KTR_CUDA_CHECK(cudaSetDevice(dev_id));
    }

    // phase == 1 (OVERLAP_SHEXP=1 かつ T <= 32, 例: DSpark T=5) は既存の d_ep_out / h_ep_out_pinned へ
    // 書き出して ep_pending へ引き継ぐ。長文 Prefill は最大 256 トークン一括で処理する。
    const bool use_pending_overlap = (phase == 1 && n_tokens <= kMaxChunkTokens);
    const int max_tc = use_pending_overlap
        ? kMaxChunkTokens
        : std::max(1, std::min(kGroupEpMaxChunkTokens, kGroupMaxPairsCap / std::max(1, top_k)));

    std::vector<int> exp_head(static_cast<size_t>(lr.n_experts), -1);
    std::vector<int> active_exps;
    active_exps.reserve(static_cast<size_t>(lr.n_experts));
    std::vector<int> pair_next(static_cast<size_t>(kGroupMaxPairsCap), -1);

    for (int t0 = 0; t0 < n_tokens; t0 += max_tc) {
        const int tc = std::min(max_tc, n_tokens - t0);
        const int n_pairs = tc * top_k;
        const float* x_chunk = d_x + static_cast<size_t>(t0) * D;
        const int32_t* ids_chunk = d_ids + static_cast<size_t>(t0) * top_k;
        float* out_chunk = d_out + static_cast<size_t>(t0) * top_k * D;

        launch_fwht_dispatch(x_chunk, ds.d_grp_x_rot, tc, D, lr.fwht_in_size, st);
        KTR_CUDA_CHECK(cudaMemcpyAsync(ds.h_grp_x_rot_pinned, ds.d_grp_x_rot, static_cast<size_t>(tc) * D * sizeof(float), cudaMemcpyDeviceToHost, st));
        KTR_CUDA_CHECK(cudaMemcpyAsync(ds.h_grp_ids_pinned, ids_chunk, static_cast<size_t>(n_pairs) * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        KTR_CUDA_CHECK(cudaStreamSynchronize(st));

        // ペアをデバイス別かつ expert_id 別にバケット分類
        int dev_cnt[kMaxDevices] = {};
        std::vector<int> dev_orig_p[kMaxDevices];
        for (int p = 0; p < n_pairs; ++p) {
            const int d = lr.exp_dev[ds.h_grp_ids_pinned[p]];
            dev_orig_p[d].push_back(p);
            ++dev_cnt[d];
        }

        const size_t x_bytes = static_cast<size_t>(tc) * D * sizeof(float);
        for (int d = 0; d < n_devs; ++d) {
            const int m = dev_cnt[d];
            if (m == 0) continue;
            PerDeviceScratch& dsd = gst.devs[d];
            cudaStream_t dst_st = (d == dev_id) ? st : dsd.ep_stream;
            KTR_CUDA_CHECK(cudaSetDevice(d));
            if (d != dev_id) {
                KTR_CUDA_CHECK(cudaMemcpyAsync(dsd.d_grp_x_rot, ds.h_grp_x_rot_pinned, x_bytes, cudaMemcpyHostToDevice, dst_st));
            }
            float* dev_out_buf = use_pending_overlap ? dsd.d_ep_out : dsd.d_grp_ep_out;
            float* host_out_buf = use_pending_overlap ? dsd.h_ep_out_pinned : dsd.h_grp_ep_out_pinned;

            // デバイス d 担当の m ペアを expert_id で連結リスト分類
            active_exps.clear();
            for (int loc = 0; loc < m; ++loc) {
                const int orig_p = dev_orig_p[d][loc];
                const int e = ds.h_grp_ids_pinned[orig_p];
                if (exp_head[e] < 0) active_exps.push_back(e);
                pair_next[loc] = exp_head[e];
                exp_head[e] = loc;
            }

            // まず総タイル数を数え、W1=[0..n_dn-1], W3=[n_dn..2*n_dn-1] の連続配置を作る
            int total_dn_tiles = 0;
            for (int e : active_exps) {
                int c = 0;
                for (int loc = exp_head[e]; loc >= 0; loc = pair_next[loc]) ++c;
                total_dn_tiles += (c + kisn_trellis::kGroupTileMaxTokens - 1) / kisn_trellis::kGroupTileMaxTokens;
            }

            int tile_idx = 0;
            for (int e : active_exps) {
                const uint8_t* e_ptr = lr.d_pinned_ptrs[e];
                const uint16_t eid_u16 = static_cast<uint16_t>(e);
                int loc = exp_head[e];
                exp_head[e] = -1;  // 次デバイス用に即時クリーンアップ
                while (loc >= 0) {
                    kisn_trellis::Ktr3GroupTile t_w1{}, t_w3{}, t_dn{};
                    t_w1.exp_buf = e_ptr; t_w1.runtime_blk_mask = 0xFFFFu; t_w1.is_w3 = 0u; t_w1.expert_id = eid_u16;
                    t_w3.exp_buf = e_ptr; t_w3.runtime_blk_mask = 0xFFFFu; t_w3.is_w3 = 1u; t_w3.expert_id = eid_u16;
                    t_dn.exp_buf = e_ptr; t_dn.runtime_blk_mask = 0xFFFFu; t_dn.is_w3 = 0u; t_dn.expert_id = eid_u16;
                    int k = 0;
                    while (loc >= 0 && k < kisn_trellis::kGroupTileMaxTokens) {
                        const int orig_p = dev_orig_p[d][loc];
                        const int tok = orig_p / top_k;
                        const float* x_ptr = dsd.d_grp_x_rot + static_cast<size_t>(tok) * D;
                        t_w1.x_in[k]  = x_ptr;
                        t_w1.y_out[k] = dsd.d_grp_gu_out + static_cast<size_t>(loc * 2 + 0) * M;
                        t_w3.x_in[k]  = x_ptr;
                        t_w3.y_out[k] = dsd.d_grp_gu_out + static_cast<size_t>(loc * 2 + 1) * M;
                        t_dn.x_in[k]  = dsd.d_grp_gu_out + static_cast<size_t>(loc) * M;
                        t_dn.y_out[k] = dev_out_buf + static_cast<size_t>(loc) * D;
                        ++k;
                        loc = pair_next[loc];
                    }
                    t_w1.n_members = static_cast<uint8_t>(k);
                    t_w3.n_members = static_cast<uint8_t>(k);
                    t_dn.n_members = static_cast<uint8_t>(k);
                    dsd.h_grp_tiles_gu_pinned[tile_idx]                  = t_w1;
                    dsd.h_grp_tiles_gu_pinned[total_dn_tiles + tile_idx] = t_w3;
                    dsd.h_grp_tiles_dn_pinned[tile_idx]                  = t_dn;
                    ++tile_idx;
                }
            }

            KTR_CUDA_CHECK(cudaMemcpyAsync(
                dsd.d_grp_tiles_gu, dsd.h_grp_tiles_gu_pinned,
                static_cast<size_t>(total_dn_tiles * 2) * sizeof(kisn_trellis::Ktr3GroupTile), cudaMemcpyHostToDevice, dst_st));
            KTR_CUDA_CHECK(cudaMemcpyAsync(
                dsd.d_grp_tiles_dn, dsd.h_grp_tiles_dn_pinned,
                static_cast<size_t>(total_dn_tiles) * sizeof(kisn_trellis::Ktr3GroupTile), cudaMemcpyHostToDevice, dst_st));

            const int gu_sk = kisn_trellis::choose_trellis_split_k(
                M / kisn_trellis::kStripRows, (D / kisn_trellis::kVDimUnified) / kisn_trellis::kWarpSize,
                total_dn_tiles * 2, kEpTargetGridBlocks);
            if (gu_sk > 1) {
                KTR_CUDA_CHECK(cudaMemsetAsync(dsd.d_grp_gu_out, 0, static_cast<size_t>(m * 2) * M * sizeof(float), dst_st));
            }
            kisn_trellis::launch_ktr3_grouped_gu_v2(
                dsd.d_grp_tiles_gu, nullptr, total_dn_tiles * 2, gu_sk, dsd.luts, M, D, dst_st);

            kisn_trellis::kernel_swiglu_clamp_f32<<<(m * M + 255) / 256, 256, 0, dst_st>>>(
                dsd.d_grp_gu_out, dsd.d_grp_act, m, M, limit);
            launch_fwht_dispatch(dsd.d_grp_act, dsd.d_grp_gu_out, m, M, lr.fwht_mid_size, dst_st);

            const int dn_sk = kisn_trellis::choose_trellis_split_k(
                D / kisn_trellis::kStripRows, (M / kisn_trellis::kVDimUnified) / kisn_trellis::kWarpSize,
                total_dn_tiles, kEpTargetGridBlocks);
            if (dn_sk > 1) {
                KTR_CUDA_CHECK(cudaMemsetAsync(dev_out_buf, 0, static_cast<size_t>(m) * D * sizeof(float), dst_st));
            }
            kisn_trellis::launch_ktr3_grouped_down_v2(
                dsd.d_grp_tiles_dn, nullptr, total_dn_tiles, dn_sk, dsd.luts, D, M, dst_st);

            if (d != dev_id) {
                KTR_CUDA_CHECK(cudaMemcpyAsync(host_out_buf, dev_out_buf, static_cast<size_t>(m) * D * sizeof(float), cudaMemcpyDeviceToHost, dst_st));
            }
        }

        const size_t vec_bytes = static_cast<size_t>(D) * sizeof(float);
        KTR_CUDA_CHECK(cudaSetDevice(dev_id));
        float* main_out_buf = use_pending_overlap ? ds.d_ep_out : ds.d_grp_ep_out;
        for (int loc = 0; loc < dev_cnt[dev_id]; ++loc) {
            const int orig_p = dev_orig_p[dev_id][loc];
            KTR_CUDA_CHECK(cudaMemcpyAsync(out_chunk + static_cast<size_t>(orig_p) * D, main_out_buf + static_cast<size_t>(loc) * D, vec_bytes, cudaMemcpyDeviceToDevice, st));
        }
        if (use_pending_overlap) {
            gst.ep_pending.active = true;
            gst.ep_pending.il = il;
            gst.ep_pending.dev_id = dev_id;
            gst.ep_pending.hidden_dim = D;
            for (int d = 0; d < n_devs; ++d) {
                gst.ep_pending.dev_cnt[d] = dev_cnt[d];
                for (int loc = 0; loc < dev_cnt[d]; ++loc) gst.ep_pending.dev_orig_p[d][loc] = dev_orig_p[d][loc];
            }
            return;
        }
        for (int d = 0; d < n_devs; ++d) {
            const int m = dev_cnt[d];
            if (m == 0 || d == dev_id) continue;
            KTR_CUDA_CHECK(cudaSetDevice(d));
            KTR_CUDA_CHECK(cudaStreamSynchronize(gst.devs[d].ep_stream));
            KTR_CUDA_CHECK(cudaSetDevice(dev_id));
            for (int loc = 0; loc < m; ++loc) {
                const int orig_p = dev_orig_p[d][loc];
                KTR_CUDA_CHECK(cudaMemcpyAsync(
                    out_chunk + static_cast<size_t>(orig_p) * D,
                    gst.devs[d].h_grp_ep_out_pinned + static_cast<size_t>(loc) * D,
                    vec_bytes, cudaMemcpyHostToDevice, st));
            }
        }
    }
}

// (3) ハイブリッド RAM ロック + CLOCK-LRU パス用 (例: DGX Spark CACHE_GB=88.5 / 90.0):
//     従来の chunk_cap=2 (256 回同期/層) を撤廃し、最大 512 トークンを一括で expert_id ごとに束ねる。
//     - 常駐ホット体 (全ペアの約 95%+) は Wave 0 で一括実行。
//     - 未常駐コールド体は 1 ウェーブ最大 lr.n_lru_slots (=12) ユニーク体ずつ処理し、
//       同一コールド体を複数トークンが引いても SSD 読込を 1 回に集約し LRU 溢れを構造的に防ぐ。
inline void run_ktr3_grouped_hybrid_lru(
    LayerRuntime& lr,
    PerDeviceScratch& ds,
    const float* d_x,
    const int32_t* d_ids,
    float* d_out,
    int n_tokens,
    int top_k,
    float limit,
    bool bus_prio,
    cudaStream_t st) {
    auto& gst = state();
    const int D = lr.hidden_dim;
    const int M = lr.ffn_dim;
    if (!ds.grp_initialized) {
        std::lock_guard<std::mutex> lk(gst.mu);
        ensure_grouped_scratch_locked(ds, D, M, false);
    }

    const int max_tc = std::max(1, std::min(kGroupMaxChunkTokens, kGroupMaxPairsCap / std::max(1, top_k)));
    const int max_cold_per_wave = std::max(1, lr.n_lru_slots);

    std::vector<int> exp_head(static_cast<size_t>(lr.n_experts), -1);
    std::vector<int> pair_next(static_cast<size_t>(kGroupMaxPairsCap), -1);
    std::vector<int> pinned_exps;
    std::vector<int> cold_cached_exps;
    std::vector<int> cold_miss_exps;
    pinned_exps.reserve(static_cast<size_t>(lr.n_experts));
    cold_cached_exps.reserve(static_cast<size_t>(lr.n_experts));
    cold_miss_exps.reserve(static_cast<size_t>(lr.n_experts));

    for (int t0 = 0; t0 < n_tokens; t0 += max_tc) {
        const int tc = std::min(max_tc, n_tokens - t0);
        const int n_pairs = tc * top_k;
        const float* x_chunk = d_x + static_cast<size_t>(t0) * D;
        const int32_t* ids_chunk = d_ids + static_cast<size_t>(t0) * top_k;
        float* out_chunk = d_out + static_cast<size_t>(t0) * top_k * D;

        launch_fwht_dispatch(x_chunk, ds.d_grp_x_rot, tc, D, lr.fwht_in_size, st);
        KTR_CUDA_CHECK(cudaMemcpyAsync(ds.h_grp_ids_pinned, ids_chunk, static_cast<size_t>(n_pairs) * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        KTR_CUDA_CHECK(cudaStreamSynchronize(st));

        pinned_exps.clear();
        cold_cached_exps.clear();
        cold_miss_exps.clear();
        for (int p = 0; p < n_pairs; ++p) {
            const int e = ds.h_grp_ids_pinned[p];
            if (exp_head[e] < 0) {
                if (lr.d_pinned_ptrs[e] != nullptr) {
                    pinned_exps.push_back(e);
                } else {
                    // 既に LRU ヒット中のコールド体を Wave 0 に優先配置し、不要な追い出しを防ぐ
                    bool in_lru = false;
                    if (bus_prio) {
                        std::lock_guard<std::mutex> slk(lr.slot_mu);
                        in_lru = (lr.slot_of_expert[e] >= 0);
                    } else {
                        in_lru = (lr.slot_of_expert[e] >= 0);
                    }
                    if (in_lru) {
                        cold_cached_exps.push_back(e);
                    } else {
                        cold_miss_exps.push_back(e);
                    }
                }
            }
            pair_next[p] = exp_head[e];
            exp_head[e] = p;
        }

        std::vector<int> all_cold;
        all_cold.reserve(cold_cached_exps.size() + cold_miss_exps.size());
        all_cold.insert(all_cold.end(), cold_cached_exps.begin(), cold_cached_exps.end());
        all_cold.insert(all_cold.end(), cold_miss_exps.begin(), cold_miss_exps.end());

        const int n_cold = static_cast<int>(all_cold.size());
        const int n_waves = std::max(1, (n_cold + max_cold_per_wave - 1) / max_cold_per_wave);

        for (int w = 0; w < n_waves; ++w) {
            if (w > 0) {
                // 前ウェーブのカーネルが LRU スロットおよび h_grp_tiles_*_pinned を読み終えるのを待つ
                KTR_CUDA_CHECK(cudaStreamSynchronize(st));
            }
            const int c_beg = w * max_cold_per_wave;
            const int c_end = std::min(n_cold, c_beg + max_cold_per_wave);

            std::vector<int> wave_exps;
            if (w == 0) {
                wave_exps.reserve(pinned_exps.size() + static_cast<size_t>(c_end - c_beg));
                wave_exps.insert(wave_exps.end(), pinned_exps.begin(), pinned_exps.end());
            } else {
                wave_exps.reserve(static_cast<size_t>(c_end - c_beg));
            }
            for (int ci = c_beg; ci < c_end; ++ci) {
                wave_exps.push_back(all_cold[static_cast<size_t>(ci)]);
            }
            if (wave_exps.empty()) continue;

            // このウェーブのエキスパートポインタを解決 (コールド体は <= lr.n_lru_slots 個なので溢れない)
            std::vector<uint8_t*> wave_ptrs(wave_exps.size(), nullptr);
            std::vector<int> bus_locked_slots;
            if (bus_prio) {
                bus_locked_slots.reserve(static_cast<size_t>(max_cold_per_wave));
                {
                    std::lock_guard<std::mutex> slk(lr.slot_mu);
                    for (int ci = c_beg; ci < c_end; ++ci) {
                        const int e = all_cold[static_cast<size_t>(ci)];
                        if (lr.slot_of_expert[e] >= 0) {
                            const int sl = lr.slot_of_expert[e];
                            if (lr.slot_p0_locked[sl] == 0u) {
                                lr.slot_p0_locked[sl] = 1u;
                                bus_locked_slots.push_back(sl);
                            }
                        }
                    }
                }
                for (size_t idx = 0; idx < wave_exps.size(); ++idx) {
                    const int e = wave_exps[idx];
                    if (lr.d_pinned_ptrs[e] != nullptr) {
                        gst.stat_total_evals.fetch_add(1, std::memory_order_relaxed);
                        wave_ptrs[idx] = lr.d_pinned_ptrs[e];
                    } else {
                        wave_ptrs[idx] = resolve_expert_ptr_bus_prio(lr, ds, e, bus_locked_slots, st);
                    }
                }
            } else {
                std::lock_guard<std::mutex> lk(gst.mu);
                std::vector<uint8_t> locked_slots(static_cast<size_t>(std::max(1, lr.n_lru_slots)), 0u);
                for (int ci = c_beg; ci < c_end; ++ci) {
                    const int e = all_cold[static_cast<size_t>(ci)];
                    if (lr.slot_of_expert[e] >= 0) locked_slots[lr.slot_of_expert[e]] = 1u;
                }
                for (size_t idx = 0; idx < wave_exps.size(); ++idx) {
                    const int e = wave_exps[idx];
                    if (lr.d_pinned_ptrs[e] != nullptr) {
                        gst.stat_total_evals.fetch_add(1, std::memory_order_relaxed);
                        wave_ptrs[idx] = lr.d_pinned_ptrs[e];
                    } else {
                        wave_ptrs[idx] = resolve_expert_ptr_locked(lr, ds, e, locked_slots, st);
                        if (lr.slot_of_expert[e] >= 0) locked_slots[lr.slot_of_expert[e]] = 1u;
                    }
                }
            }

            // このウェーブの総タイル数と総ペア数を数え、W1=[0..n_dn-1], W3=[n_dn..2*n_dn-1] を構築
            int total_dn_tiles = 0;
            for (int e : wave_exps) {
                int c = 0;
                for (int p = exp_head[e]; p >= 0; p = pair_next[p]) ++c;
                total_dn_tiles += (c + kisn_trellis::kGroupTileMaxTokens - 1) / kisn_trellis::kGroupTileMaxTokens;
            }

            int tile_idx = 0;
            int wave_pairs = 0;
            for (size_t idx = 0; idx < wave_exps.size(); ++idx) {
                const int e = wave_exps[idx];
                const uint8_t* e_ptr = wave_ptrs[idx];
                const uint16_t eid_u16 = static_cast<uint16_t>(e);
                int p = exp_head[e];
                exp_head[e] = -1;
                while (p >= 0) {
                    kisn_trellis::Ktr3GroupTile t_w1{}, t_w3{}, t_dn{};
                    t_w1.exp_buf = e_ptr; t_w1.runtime_blk_mask = 0xFFFFu; t_w1.is_w3 = 0u; t_w1.expert_id = eid_u16;
                    t_w3.exp_buf = e_ptr; t_w3.runtime_blk_mask = 0xFFFFu; t_w3.is_w3 = 1u; t_w3.expert_id = eid_u16;
                    t_dn.exp_buf = e_ptr; t_dn.runtime_blk_mask = 0xFFFFu; t_dn.is_w3 = 0u; t_dn.expert_id = eid_u16;
                    int m = 0;
                    while (p >= 0 && m < kisn_trellis::kGroupTileMaxTokens) {
                        const int tok = p / top_k;
                        const int loc = wave_pairs++;
                        const float* x_ptr = ds.d_grp_x_rot + static_cast<size_t>(tok) * D;
                        t_w1.x_in[m]  = x_ptr;
                        t_w1.y_out[m] = ds.d_grp_gu_out + static_cast<size_t>(loc * 2 + 0) * M;
                        t_w3.x_in[m]  = x_ptr;
                        t_w3.y_out[m] = ds.d_grp_gu_out + static_cast<size_t>(loc * 2 + 1) * M;
                        t_dn.x_in[m]  = ds.d_grp_gu_out + static_cast<size_t>(loc) * M;
                        t_dn.y_out[m] = out_chunk + static_cast<size_t>(p) * D;
                        ++m;
                        p = pair_next[p];
                    }
                    t_w1.n_members = static_cast<uint8_t>(m);
                    t_w3.n_members = static_cast<uint8_t>(m);
                    t_dn.n_members = static_cast<uint8_t>(m);
                    ds.h_grp_tiles_gu_pinned[tile_idx]                  = t_w1;
                    ds.h_grp_tiles_gu_pinned[total_dn_tiles + tile_idx] = t_w3;
                    ds.h_grp_tiles_dn_pinned[tile_idx]                  = t_dn;
                    ++tile_idx;
                }
            }

            KTR_CUDA_CHECK(cudaMemcpyAsync(
                ds.d_grp_tiles_gu, ds.h_grp_tiles_gu_pinned,
                static_cast<size_t>(total_dn_tiles * 2) * sizeof(kisn_trellis::Ktr3GroupTile), cudaMemcpyHostToDevice, st));
            KTR_CUDA_CHECK(cudaMemcpyAsync(
                ds.d_grp_tiles_dn, ds.h_grp_tiles_dn_pinned,
                static_cast<size_t>(total_dn_tiles) * sizeof(kisn_trellis::Ktr3GroupTile), cudaMemcpyHostToDevice, st));

            const int gu_sk = kisn_trellis::choose_trellis_split_k(
                M / kisn_trellis::kStripRows, (D / kisn_trellis::kVDimUnified) / kisn_trellis::kWarpSize,
                total_dn_tiles * 2, kisn_trellis::kTargetGridBlocks);
            if (gu_sk > 1) {
                KTR_CUDA_CHECK(cudaMemsetAsync(ds.d_grp_gu_out, 0, static_cast<size_t>(wave_pairs * 2) * M * sizeof(float), st));
            }
            kisn_trellis::launch_ktr3_grouped_gu_v2(
                ds.d_grp_tiles_gu, nullptr, total_dn_tiles * 2, gu_sk, ds.luts, M, D, st);

            kisn_trellis::kernel_swiglu_clamp_f32<<<(wave_pairs * M + 255) / 256, 256, 0, st>>>(
                ds.d_grp_gu_out, ds.d_grp_act, wave_pairs, M, limit);
            launch_fwht_dispatch(ds.d_grp_act, ds.d_grp_gu_out, wave_pairs, M, lr.fwht_mid_size, st);

            // 複数ウェーブ時は他ウェーブの出力を保護するため split_k=1 とする (memset 不要・上書き競合ゼロ)
            const int dn_sk = (n_waves == 1)
                ? kisn_trellis::choose_trellis_split_k(
                      D / kisn_trellis::kStripRows, (M / kisn_trellis::kVDimUnified) / kisn_trellis::kWarpSize,
                      total_dn_tiles, kisn_trellis::kTargetGridBlocks)
                : 1;
            if (dn_sk > 1) {
                KTR_CUDA_CHECK(cudaMemsetAsync(out_chunk, 0, static_cast<size_t>(n_pairs) * D * sizeof(float), st));
            }
            kisn_trellis::launch_ktr3_grouped_down_v2(
                ds.d_grp_tiles_dn, nullptr, total_dn_tiles, dn_sk, ds.luts, D, M, st);

            if (bus_prio) {
                KTR_CUDA_CHECK(cudaEventRecord(lr.p0_layer_done_ev, st));
                {
                    std::lock_guard<std::mutex> slk(lr.slot_mu);
                    lr.p0_layer_event_recorded = true;
                    for (int sl : bus_locked_slots) lr.slot_p0_locked[sl] = 0u;
                }
            }
        }
    }
}

inline void launch_layer(
    int dev_id,
    int il,
    const float* d_x,
    const int32_t* d_ids,
    float* d_out,
    int n_tokens,
    int top_k,
    float limit,
    cudaStream_t st,
    int phase = 0) {
    auto& gst = state();
    LayerRuntime& lr = gst.layers[il];
    if (!lr.loaded.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(gst.mu);
        ensure_layer_loaded_locked(dev_id, il);
    }
    KTR_CUDA_CHECK(cudaSetDevice(dev_id));
    PerDeviceScratch& ds = gst.devs[dev_id];

    // オプトイン: 自前ルーティング頻度記録 (LLAMA_TRELLIS_DUMP_ROUTING_COUNTS 設定時のみ動作)
    //   - 全経路 (Zero-SSD / EP / LRU) および KTR2/KTR3 共通で正確な発火回数を収集する。
    //   - 最終層 (il == expected_layers) 到達時かつ Prefill または規定ステップ間隔で原子的書き出しする。
    if (!gst.routing_dump_path.empty() && il >= 0 && il < kMaxLayers && lr.n_experts > 0 && lr.n_experts <= kKtr3MaxExperts) {
        if (gst.d_routing_counts == nullptr) {
            const size_t total_elems = static_cast<size_t>(kMaxLayers) * static_cast<size_t>(kKtr3MaxExperts);
            KTR_CUDA_CHECK(cudaMalloc(&gst.d_routing_counts, total_elems * sizeof(unsigned long long)));
            KTR_CUDA_CHECK(cudaMemset(gst.d_routing_counts, 0, total_elems * sizeof(unsigned long long)));
            gst.routing_counts_dev = dev_id;
            gst.routing_counts_n_experts = lr.n_experts;
        }
        if (dev_id == gst.routing_counts_dev) {
            const int n_pairs_rc = n_tokens * top_k;
            unsigned long long* layer_ptr = gst.d_routing_counts + static_cast<size_t>(il) * static_cast<size_t>(kKtr3MaxExperts);
            kernel_accumulate_routing_counts<<<(n_pairs_rc + kRoutingDumpBlockThreads - 1) / kRoutingDumpBlockThreads, kRoutingDumpBlockThreads, 0, st>>>(
                d_ids, n_pairs_rc, lr.n_experts, layer_ptr);
            if (il == gst.effective_last_moe_layer()) {
                gst.routing_dump_tokens += static_cast<uint64_t>(n_tokens);
                const bool should_flush =
                    (n_tokens >= kRoutingDumpPrefillFlushMinTokens) ||
                    (gst.routing_dump_tokens - gst.routing_dump_last_flush_tokens >= kRoutingDumpDecodeFlushStride);
                if (should_flush) {
                    const size_t total_elems = static_cast<size_t>(kMaxLayers) * static_cast<size_t>(kKtr3MaxExperts);
                    std::vector<unsigned long long> h_counts(total_elems, 0ULL);
                    KTR_CUDA_CHECK(cudaMemcpyAsync(
                        h_counts.data(), gst.d_routing_counts,
                        total_elems * sizeof(unsigned long long), cudaMemcpyDeviceToHost, st));
                    KTR_CUDA_CHECK(cudaStreamSynchronize(st));
                    const std::string tmp_path = gst.routing_dump_path + ".tmp";
                    if (FILE* fp = std::fopen(tmp_path.c_str(), "w")) {
                        std::fprintf(fp, "# self_routing_counts tokens=%llu n_layers=%d n_experts=%d top_k=%d\n",
                                     static_cast<unsigned long long>(gst.routing_dump_tokens),
                                     gst.expected_layers, gst.routing_counts_n_experts, top_k);
                        for (int ly = 0; ly < kMaxLayers; ++ly) {
                            if (!gst.layers[ly].loaded.load(std::memory_order_acquire)) continue;
                            const unsigned long long* row = h_counts.data() + static_cast<size_t>(ly) * static_cast<size_t>(kKtr3MaxExperts);
                            std::fprintf(fp, "L%02d", ly);
                            for (int e = 0; e < gst.layers[ly].n_experts; ++e) {
                                std::fprintf(fp, " %llu", row[e]);
                            }
                            std::fprintf(fp, "\n");
                        }
                        std::fclose(fp);
                        std::rename(tmp_path.c_str(), gst.routing_dump_path.c_str());
                        gst.routing_dump_last_flush_tokens = gst.routing_dump_tokens;
                    }
                }
            }
        }
    }

    const int D = lr.hidden_dim;
    const int M = lr.ffn_dim;
    // Prefill エポック更新を検知したら層の L2 履歴マップ & セッション発火回数をゼロリークリセット
    if (lr.is_ktr3 && lr.d_auto_hist_mask != nullptr && lr.auto_hist_epoch != gst.auto_hist_global_epoch) {
        kernel_reset_auto_hist_map<<<(lr.n_experts + 63) / 64, 64, 0, st>>>(
            lr.d_auto_hist_mask, lr.d_auto_hist_hits, lr.n_experts);
        lr.auto_hist_epoch = gst.auto_hist_global_epoch;
        std::fill(lr.h_session_hits.begin(), lr.h_session_hits.end(), 0u);
    }
    const bool use_auto_gate =
        lr.is_ktr3 && (gst.automaton_mode > 0) && (n_tokens == 1) &&
        kisn_auto::UniversalAutomaton::is_layer_sparse_eligible(
            il, gst.effective_first_moe_layer(), gst.expected_layers);
    const bool auto_map_linked = (gst.automaton_mode >= 2);
    const bool auto_pure_compiled_lut = (gst.automaton_mode >= 3);
    // AUTOMATON=3: 2 段プローブを完全廃止し事前コンパイル O(1) LUT マップのみで全ステップ 1 段融合実行。
    // AUTOMATON=2: 冒頭直後 2 ステップ＋以降 8 ステップごとに実プローブして L2 履歴マップを更新。
    const int post_prefix = gst.auto_decode_step - kisn_auto::kDefaultPrefixAnchorTokens;
    const bool is_hist_probe_step =
        auto_pure_compiled_lut
            ? false
            : (!auto_map_linked || (post_prefix <= 2) || ((post_prefix % kisn_trellis::kAutoHistRefreshPeriod) == 0));
    uint32_t* active_mask_map = auto_pure_compiled_lut ? lr.d_compiled_prose_mask : lr.d_auto_hist_mask;
    const uint32_t* d_force_dense_flag = nullptr;
    if (use_auto_gate) {
        ensure_automaton_gpu_ready(dev_id);
        d_force_dense_flag = &gst.automaton.device_ctrl()->force_dense;
    }
    const int chunk_cap = lr.full_resident ? kMaxChunkTokens : std::max(1, std::min(kMaxChunkTokens, kHybridLruSlotsPerLayer / std::max(1, top_k)));

    // 100% Zero-SSD 常駐パス (単一 GPU / PP: CUDA Graph 完全対応)
    if (lr.full_resident && !lr.ep_sharded) {
        if (gst.grouped_batch_enabled && lr.is_ktr3 && n_tokens >= 2) {
            run_ktr3_grouped_full_resident(lr, ds, d_x, d_ids, d_out, n_tokens, top_k, limit, st);
            return;
        }
        for (int t0 = 0; t0 < n_tokens; t0 += chunk_cap) {
            const int tc = std::min(chunk_cap, n_tokens - t0);
            const int n_pairs = tc * top_k;
            const float* x_chunk = d_x + static_cast<size_t>(t0) * D;
            const int32_t* ids_chunk = d_ids + static_cast<size_t>(t0) * top_k;
            float* out_chunk = d_out + static_cast<size_t>(t0) * top_k * D;

            launch_fwht_dispatch(x_chunk, ds.d_x_rot, tc, D, lr.fwht_in_size, st);

            if (lr.is_ktr3) {
                kernel_build_ktr3_items_gpu<<<(n_pairs + 63) / 64, 64, 0, st>>>(
                    ids_chunk, lr.d_exp_ptrs_gpu, lr.d_pin_priority_gpu, ds.d_x_rot, ds.d_gu_out, ds.d_act_rot, out_chunk,
                    ds.d_ktr3_gu, ds.d_ktr3_dn, n_pairs, top_k, D, M);
                run_ktr3_chunk_on_device(
                    ds, n_pairs, D, M, lr.fwht_mid_size, limit,
                    use_auto_gate, auto_map_linked, is_hist_probe_step,
                    d_force_dense_flag, active_mask_map, lr.d_auto_hist_hits,
                    gst.auto_min_energy_frac, gst.auto_max_skip_blocks,
                    out_chunk, kisn_trellis::kTargetGridBlocks, st);
            } else {
                kernel_build_ktr2_items_gpu<<<(n_pairs + 63) / 64, 64, 0, st>>>(
                    ids_chunk, lr.d_exp_ptrs_gpu, lr.d_exp_modes_gpu,
                    ds.d_x_rot, ds.d_gu_out, ds.d_act_rot, out_chunk,
                    ds.d_items_gu, ds.d_items_dn, n_pairs, top_k, D, M);
                const int gu_sk = kisn_trellis::choose_trellis_split_k(
                    M / kisn_trellis::kStripRows, (D / kisn_trellis::kVDimUnified) / kisn_trellis::kWarpSize, n_pairs * 2);
                if (gu_sk > 1) {
                    KTR_CUDA_CHECK(cudaMemsetAsync(ds.d_gu_out, 0, static_cast<size_t>(n_pairs * 2) * M * sizeof(float), st));
                }
                kisn_trellis::launch_trellis_batched_mixed_v2(ds.d_items_gu, n_pairs * 2, ds.luts, M, D, st);
                const int swiglu_elems = n_pairs * M;
                kisn_trellis::kernel_swiglu_clamp_f32<<<(swiglu_elems + 255) / 256, 256, 0, st>>>(
                    ds.d_gu_out, ds.d_act, n_pairs, M, limit);
                launch_fwht_dispatch(ds.d_act, ds.d_act_rot, n_pairs, M, lr.fwht_mid_size, st);
                const int dn_sk = kisn_trellis::choose_trellis_split_k(
                    D / kisn_trellis::kStripRows, (M / kisn_trellis::kVDimUnified) / kisn_trellis::kWarpSize, n_pairs);
                if (dn_sk > 1) {
                    KTR_CUDA_CHECK(cudaMemsetAsync(out_chunk, 0, static_cast<size_t>(n_pairs) * D * sizeof(float), st));
                }
                kisn_trellis::launch_trellis_batched_mixed_v2(ds.d_items_dn, n_pairs, ds.luts, D, M, st);
            }
        }
        return;
    }

    // マルチ GPU Expert-Parallel (EP) パス (KTR2 / KTR3 共通)
    if (lr.ep_sharded) {
        if (gst.grouped_batch_enabled && lr.is_ktr3 && n_tokens >= 2) {
            run_ktr3_grouped_ep(dev_id, il, lr, ds, d_x, d_ids, d_out, n_tokens, top_k, limit, st, phase);
            return;
        }
        const int n_devs = gst.ep_n_devs;
        for (int t0 = 0; t0 < n_tokens; t0 += kMaxChunkTokens) {
            const int tc = std::min(kMaxChunkTokens, n_tokens - t0);
            const int n_pairs = tc * top_k;
            const float* x_chunk = d_x + static_cast<size_t>(t0) * D;
            const int32_t* ids_chunk = d_ids + static_cast<size_t>(t0) * top_k;
            float* out_chunk = d_out + static_cast<size_t>(t0) * top_k * D;

            launch_fwht_dispatch(x_chunk, ds.d_x_rot, tc, D, lr.fwht_in_size, st);
            KTR_CUDA_CHECK(cudaMemcpyAsync(ds.h_x_rot_pinned, ds.d_x_rot, static_cast<size_t>(tc) * D * sizeof(float), cudaMemcpyDeviceToHost, st));
            KTR_CUDA_CHECK(cudaMemcpyAsync(ds.h_ids_pinned, ids_chunk, static_cast<size_t>(n_pairs) * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
            KTR_CUDA_CHECK(cudaStreamSynchronize(st));

            int dev_cnt[kMaxDevices] = {};
            int dev_orig_p[kMaxDevices][kMaxChunkPairs];
            for (int p = 0; p < n_pairs; ++p) {
                const int d = lr.exp_dev[ds.h_ids_pinned[p]];
                dev_orig_p[d][dev_cnt[d]++] = p;
            }
            const size_t x_bytes = static_cast<size_t>(tc) * D * sizeof(float);
            for (int d = 0; d < n_devs; ++d) {
                const int m = dev_cnt[d];
                if (m == 0) continue;
                PerDeviceScratch& dsd = gst.devs[d];
                cudaStream_t dst_st = (d == dev_id) ? st : dsd.ep_stream;
                KTR_CUDA_CHECK(cudaSetDevice(d));
                if (d != dev_id) {
                    KTR_CUDA_CHECK(cudaMemcpyAsync(dsd.d_x_rot, ds.h_x_rot_pinned, x_bytes, cudaMemcpyHostToDevice, dst_st));
                }
                if (lr.is_ktr3) {
                    for (int loc = 0; loc < m; ++loc) {
                        const int p = dev_orig_p[d][loc];
                        const int tok = p / top_k;
                        const int e = ds.h_ids_pinned[p];
                        const uint8_t prio = lr.pin_priority[e];
                        const uint16_t eid_u16 = static_cast<uint16_t>(e);
                        const float* x_ptr = dsd.d_x_rot + static_cast<size_t>(tok) * D;
                        const uint8_t* e_ptr = lr.d_pinned_ptrs[e];
                        dsd.h_ktr3_gu_pinned[loc] = {x_ptr, e_ptr, dsd.d_gu_out + static_cast<size_t>(loc * 2 + 0) * M, 0xFFFFu, 0u, prio, eid_u16};
                        dsd.h_ktr3_gu_pinned[m + loc] = {x_ptr, e_ptr, dsd.d_gu_out + static_cast<size_t>(loc * 2 + 1) * M, 0xFFFFu, 1u, prio, eid_u16};
                        dsd.h_ktr3_dn_pinned[loc] = {dsd.d_act_rot + static_cast<size_t>(loc) * M, e_ptr, dsd.d_ep_out + static_cast<size_t>(loc) * D, 0xFFFFu, 0u, prio, eid_u16};
                    }
                    KTR_CUDA_CHECK(cudaMemcpyAsync(dsd.d_ktr3_gu, dsd.h_ktr3_gu_pinned, static_cast<size_t>(m * 2) * sizeof(kisn_trellis::Ktr3BatchItem), cudaMemcpyHostToDevice, dst_st));
                    KTR_CUDA_CHECK(cudaMemcpyAsync(dsd.d_ktr3_dn, dsd.h_ktr3_dn_pinned, static_cast<size_t>(m) * sizeof(kisn_trellis::Ktr3BatchItem), cudaMemcpyHostToDevice, dst_st));
                    run_ktr3_chunk_on_device(
                        dsd, m, D, M, lr.fwht_mid_size, limit,
                        (d == dev_id) && use_auto_gate, auto_map_linked, is_hist_probe_step,
                        (d == dev_id) ? d_force_dense_flag : nullptr,
                        (d == dev_id) ? active_mask_map : nullptr,
                        (d == dev_id) ? lr.d_auto_hist_hits : nullptr,
                        gst.auto_min_energy_frac, gst.auto_max_skip_blocks,
                        dsd.d_ep_out, kEpTargetGridBlocks, dst_st);
                } else {
                    for (int loc = 0; loc < m; ++loc) {
                        const int p = dev_orig_p[d][loc];
                        const int tok = p / top_k;
                        const int e = ds.h_ids_pinned[p];
                        const uint8_t md = lr.modes[e];
                        const auto lay_gu = kisn_trellis::make_matrix_layout(M, D, md);
                        const auto lay_dn = kisn_trellis::make_matrix_layout(D, M, md);
                        const float* x_ptr = dsd.d_x_rot + static_cast<size_t>(tok) * D;
                        uint8_t* e_ptr = lr.d_pinned_ptrs[e];
                        dsd.h_items_gu_pinned[loc * 2 + 0] = {x_ptr, e_ptr, dsd.d_gu_out + static_cast<size_t>(loc * 2 + 0) * M, static_cast<uint32_t>(lay_gu.words_offset), md, static_cast<uint8_t>(lay_gu.words_per_strip)};
                        dsd.h_items_gu_pinned[loc * 2 + 1] = {x_ptr, e_ptr + lay_gu.total_bytes, dsd.d_gu_out + static_cast<size_t>(loc * 2 + 1) * M, static_cast<uint32_t>(lay_gu.words_offset), md, static_cast<uint8_t>(lay_gu.words_per_strip)};
                        dsd.h_items_dn_pinned[loc] = {dsd.d_act_rot + static_cast<size_t>(loc) * M, e_ptr + 2u * lay_gu.total_bytes, dsd.d_ep_out + static_cast<size_t>(loc) * D, static_cast<uint32_t>(lay_dn.words_offset), md, static_cast<uint8_t>(lay_dn.words_per_strip)};
                    }
                    KTR_CUDA_CHECK(cudaMemcpyAsync(dsd.d_items_gu, dsd.h_items_gu_pinned, static_cast<size_t>(m * 2) * sizeof(kisn_trellis::TrellisBatchItem), cudaMemcpyHostToDevice, dst_st));
                    const int gu_sk = kisn_trellis::choose_trellis_split_k(M / kisn_trellis::kStripRows, (D / kisn_trellis::kVDimUnified) / kisn_trellis::kWarpSize, m * 2, kEpTargetGridBlocks);
                    if (gu_sk > 1) KTR_CUDA_CHECK(cudaMemsetAsync(dsd.d_gu_out, 0, static_cast<size_t>(m * 2) * M * sizeof(float), dst_st));
                    kisn_trellis::launch_trellis_batched_mixed_v2(dsd.d_items_gu, m * 2, dsd.luts, M, D, dst_st, kEpTargetGridBlocks);
                    kisn_trellis::kernel_swiglu_clamp_f32<<<(m * M + 255) / 256, 256, 0, dst_st>>>(dsd.d_gu_out, dsd.d_act, m, M, limit);
                    launch_fwht_dispatch(dsd.d_act, dsd.d_act_rot, m, M, lr.fwht_mid_size, dst_st);
                    KTR_CUDA_CHECK(cudaMemcpyAsync(dsd.d_items_dn, dsd.h_items_dn_pinned, static_cast<size_t>(m) * sizeof(kisn_trellis::TrellisBatchItem), cudaMemcpyHostToDevice, dst_st));
                    const int dn_sk = kisn_trellis::choose_trellis_split_k(D / kisn_trellis::kStripRows, (M / kisn_trellis::kVDimUnified) / kisn_trellis::kWarpSize, m, kEpTargetGridBlocks);
                    if (dn_sk > 1) KTR_CUDA_CHECK(cudaMemsetAsync(dsd.d_ep_out, 0, static_cast<size_t>(m) * D * sizeof(float), dst_st));
                    kisn_trellis::launch_trellis_batched_mixed_v2(dsd.d_items_dn, m, dsd.luts, D, M, dst_st, kEpTargetGridBlocks);
                }
                if (d != dev_id) {
                    KTR_CUDA_CHECK(cudaMemcpyAsync(dsd.h_ep_out_pinned, dsd.d_ep_out, static_cast<size_t>(m) * D * sizeof(float), cudaMemcpyDeviceToHost, dst_st));
                }
            }
            const size_t vec_bytes = static_cast<size_t>(D) * sizeof(float);
            KTR_CUDA_CHECK(cudaSetDevice(dev_id));
            for (int loc = 0; loc < dev_cnt[dev_id]; ++loc) {
                const int p = dev_orig_p[dev_id][loc];
                KTR_CUDA_CHECK(cudaMemcpyAsync(out_chunk + static_cast<size_t>(p) * D, ds.d_ep_out + static_cast<size_t>(loc) * D, vec_bytes, cudaMemcpyDeviceToDevice, st));
            }
            if (phase == 1 && n_tokens <= kMaxChunkTokens) {
                gst.ep_pending.active = true;
                gst.ep_pending.il = il;
                gst.ep_pending.dev_id = dev_id;
                gst.ep_pending.hidden_dim = D;
                for (int d = 0; d < n_devs; ++d) {
                    gst.ep_pending.dev_cnt[d] = dev_cnt[d];
                    for (int loc = 0; loc < dev_cnt[d]; ++loc) gst.ep_pending.dev_orig_p[d][loc] = dev_orig_p[d][loc];
                }
                return;
            }
            for (int d = 0; d < n_devs; ++d) {
                const int m = dev_cnt[d];
                if (m == 0 || d == dev_id) continue;
                KTR_CUDA_CHECK(cudaSetDevice(d));
                KTR_CUDA_CHECK(cudaStreamSynchronize(gst.devs[d].ep_stream));
                KTR_CUDA_CHECK(cudaSetDevice(dev_id));
                for (int loc = 0; loc < m; ++loc) {
                    const int p = dev_orig_p[d][loc];
                    KTR_CUDA_CHECK(cudaMemcpyAsync(out_chunk + static_cast<size_t>(p) * D, gst.devs[d].h_ep_out_pinned + static_cast<size_t>(loc) * D, vec_bytes, cudaMemcpyHostToDevice, st));
                }
            }
        }
        return;
    }

    // ハイブリッド RAM ロック + CLOCK-LRU パス (KTR2 / KTR3 共通)
    const bool bus_prio = gst.bus_prio_enabled;
    uint64_t cur_step_gen = gst.bus_active_step_gen.load(std::memory_order_acquire);
    if (bus_prio) {
        if (il == gst.effective_first_moe_layer() && n_tokens == 1) {
            cur_step_gen = gst.bus_active_step_gen.fetch_add(1, std::memory_order_acq_rel) + 1u;
        }
        gst.bus_current_exec_layer.store(il, std::memory_order_release);
        if (ds.p1_prefetch_stream == nullptr) {
            std::lock_guard<std::mutex> lk(gst.mu);
            ensure_bus_prio_device_resources_locked(ds);
            ensure_p1_worker_started_locked();
        }
    }
    // Prefill (n_tokens > 1) 中は P0 バス専有ガードを張り、P1 先読みへ帯域を一切渡さない。
    ScopedP0BusGuard prefill_p0_guard(gst.bus_p0_active_count, bus_prio && (n_tokens > 1));

    if (gst.grouped_batch_enabled && lr.is_ktr3 && n_tokens >= 2) {
        run_ktr3_grouped_hybrid_lru(lr, ds, d_x, d_ids, d_out, n_tokens, top_k, limit, bus_prio, st);
        return;
    }

    for (int t0 = 0; t0 < n_tokens; t0 += chunk_cap) {
        const int tc = std::min(chunk_cap, n_tokens - t0);
        const int n_pairs = tc * top_k;
        const float* x_chunk = d_x + static_cast<size_t>(t0) * D;
        const int32_t* ids_chunk = d_ids + static_cast<size_t>(t0) * top_k;
        float* out_chunk = d_out + static_cast<size_t>(t0) * top_k * D;

        launch_fwht_dispatch(x_chunk, ds.d_x_rot, tc, D, lr.fwht_in_size, st);
        KTR_CUDA_CHECK(cudaMemcpyAsync(ds.h_ids_pinned, ids_chunk, static_cast<size_t>(n_pairs) * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        KTR_CUDA_CHECK(cudaStreamSynchronize(st));

        std::vector<uint8_t*> exp_ptrs(n_pairs);
        std::vector<int> bus_locked_slots;
        if (bus_prio) {
            bus_locked_slots.reserve(static_cast<size_t>(n_pairs));
            // 既にキャッシュ上にある今チャンクのエキスパートを先にロックし、同チャンク内のミスで追い出されないようにする。
            {
                std::lock_guard<std::mutex> slk(lr.slot_mu);
                for (int p = 0; p < n_pairs; ++p) {
                    const int e = ds.h_ids_pinned[p];
                    if (lr.d_pinned_ptrs[e] == nullptr && lr.slot_of_expert[e] >= 0) {
                        const int sl = lr.slot_of_expert[e];
                        if (lr.slot_p0_locked[sl] == 0u) {
                            lr.slot_p0_locked[sl] = 1u;
                            bus_locked_slots.push_back(sl);
                        }
                    }
                }
            }
            for (int p = 0; p < n_pairs; ++p) {
                const int e = ds.h_ids_pinned[p];
                exp_ptrs[p] = resolve_expert_ptr_bus_prio(lr, ds, e, bus_locked_slots, st);
            }
        } else {
            std::lock_guard<std::mutex> lk(gst.mu);
            std::vector<uint8_t> locked_slots(static_cast<size_t>(std::max(1, lr.n_lru_slots)), 0u);
            for (int p = 0; p < n_pairs; ++p) {
                const int e = ds.h_ids_pinned[p];
                if (lr.d_pinned_ptrs[e] == nullptr && lr.slot_of_expert[e] >= 0) locked_slots[lr.slot_of_expert[e]] = 1u;
            }
            for (int p = 0; p < n_pairs; ++p) {
                const int e = ds.h_ids_pinned[p];
                exp_ptrs[p] = resolve_expert_ptr_locked(lr, ds, e, locked_slots, st);
                if (lr.d_pinned_ptrs[e] == nullptr && lr.slot_of_expert[e] >= 0) locked_slots[lr.slot_of_expert[e]] = 1u;
            }
        }
        if (lr.is_ktr3) {
            for (int p = 0; p < n_pairs; ++p) {
                const int tok = p / top_k;
                const int e = ds.h_ids_pinned[p];
                const uint8_t prio = lr.pin_priority[e];
                const uint16_t eid_u16 = static_cast<uint16_t>(e);
                const float* x_ptr = ds.d_x_rot + static_cast<size_t>(tok) * D;
                ds.h_ktr3_gu_pinned[p] = {x_ptr, exp_ptrs[p], ds.d_gu_out + static_cast<size_t>(p * 2 + 0) * M, 0xFFFFu, 0u, prio, eid_u16};
                ds.h_ktr3_gu_pinned[n_pairs + p] = {x_ptr, exp_ptrs[p], ds.d_gu_out + static_cast<size_t>(p * 2 + 1) * M, 0xFFFFu, 1u, prio, eid_u16};
                ds.h_ktr3_dn_pinned[p] = {ds.d_act_rot + static_cast<size_t>(p) * M, exp_ptrs[p], out_chunk + static_cast<size_t>(p) * D, 0xFFFFu, 0u, prio, eid_u16};
            }
            KTR_CUDA_CHECK(cudaMemcpyAsync(ds.d_ktr3_gu, ds.h_ktr3_gu_pinned, static_cast<size_t>(n_pairs * 2) * sizeof(kisn_trellis::Ktr3BatchItem), cudaMemcpyHostToDevice, st));
            KTR_CUDA_CHECK(cudaMemcpyAsync(ds.d_ktr3_dn, ds.h_ktr3_dn_pinned, static_cast<size_t>(n_pairs) * sizeof(kisn_trellis::Ktr3BatchItem), cudaMemcpyHostToDevice, st));
            run_ktr3_chunk_on_device(
                ds, n_pairs, D, M, lr.fwht_mid_size, limit,
                use_auto_gate, auto_map_linked, is_hist_probe_step,
                d_force_dense_flag, active_mask_map, lr.d_auto_hist_hits,
                gst.auto_min_energy_frac, gst.auto_max_skip_blocks,
                out_chunk, kisn_trellis::kTargetGridBlocks, st);
        } else {
            for (int p = 0; p < n_pairs; ++p) {
                const int tok = p / top_k;
                const int e = ds.h_ids_pinned[p];
                const uint8_t md = lr.modes[e];
                const auto lay_gu = kisn_trellis::make_matrix_layout(M, D, md);
                const auto lay_dn = kisn_trellis::make_matrix_layout(D, M, md);
                const float* x_ptr = ds.d_x_rot + static_cast<size_t>(tok) * D;
                ds.h_items_gu_pinned[p * 2 + 0] = {x_ptr, exp_ptrs[p], ds.d_gu_out + static_cast<size_t>(p * 2 + 0) * M, static_cast<uint32_t>(lay_gu.words_offset), md, static_cast<uint8_t>(lay_gu.words_per_strip)};
                ds.h_items_gu_pinned[p * 2 + 1] = {x_ptr, exp_ptrs[p] + lay_gu.total_bytes, ds.d_gu_out + static_cast<size_t>(p * 2 + 1) * M, static_cast<uint32_t>(lay_gu.words_offset), md, static_cast<uint8_t>(lay_gu.words_per_strip)};
                ds.h_items_dn_pinned[p] = {ds.d_act_rot + static_cast<size_t>(p) * M, exp_ptrs[p] + 2u * lay_gu.total_bytes, out_chunk + static_cast<size_t>(p) * D, static_cast<uint32_t>(lay_dn.words_offset), md, static_cast<uint8_t>(lay_dn.words_per_strip)};
            }
            KTR_CUDA_CHECK(cudaMemcpyAsync(ds.d_items_gu, ds.h_items_gu_pinned, static_cast<size_t>(n_pairs * 2) * sizeof(kisn_trellis::TrellisBatchItem), cudaMemcpyHostToDevice, st));
            const int gu_sk = kisn_trellis::choose_trellis_split_k(M / kisn_trellis::kStripRows, (D / kisn_trellis::kVDimUnified) / kisn_trellis::kWarpSize, n_pairs * 2);
            if (gu_sk > 1) KTR_CUDA_CHECK(cudaMemsetAsync(ds.d_gu_out, 0, static_cast<size_t>(n_pairs * 2) * M * sizeof(float), st));
            kisn_trellis::launch_trellis_batched_mixed_v2(ds.d_items_gu, n_pairs * 2, ds.luts, M, D, st);
            kisn_trellis::kernel_swiglu_clamp_f32<<<(n_pairs * M + 255) / 256, 256, 0, st>>>(ds.d_gu_out, ds.d_act, n_pairs, M, limit);
            launch_fwht_dispatch(ds.d_act, ds.d_act_rot, n_pairs, M, lr.fwht_mid_size, st);
            KTR_CUDA_CHECK(cudaMemcpyAsync(ds.d_items_dn, ds.h_items_dn_pinned, static_cast<size_t>(n_pairs) * sizeof(kisn_trellis::TrellisBatchItem), cudaMemcpyHostToDevice, st));
            const int dn_sk = kisn_trellis::choose_trellis_split_k(D / kisn_trellis::kStripRows, (M / kisn_trellis::kVDimUnified) / kisn_trellis::kWarpSize, n_pairs);
            if (dn_sk > 1) KTR_CUDA_CHECK(cudaMemsetAsync(out_chunk, 0, static_cast<size_t>(n_pairs) * D * sizeof(float), st));
            kisn_trellis::launch_trellis_batched_mixed_v2(ds.d_items_dn, n_pairs, ds.luts, D, M, st);
        }
        if (bus_prio) {
            // この層の MoE カーネル完了イベントを記録し、以降の P1 上書きがカーネル読取完了後になることを GPU で保証する。
            KTR_CUDA_CHECK(cudaEventRecord(lr.p0_layer_done_ev, st));
            {
                std::lock_guard<std::mutex> slk(lr.slot_mu);
                lr.p0_layer_event_recorded = true;
                for (int sl : bus_locked_slots) lr.slot_p0_locked[sl] = 0u;
            }
        }
    }

    // デコード時の空き帯域ウィンドウ (層 il の MoE 演算 + 層 il+1 の Attention 中) に、
    // オンライン層間コールド遷移マップ (L-1 -> L) を更新し、高確度な次層 L+1 コールド体のみを P1 へ投げる。
    if (bus_prio && n_tokens == 1) {
        const int k_obs = std::min(top_k, kMaxTopK);
        if (gst.prev_layer_idx == il - 1 && il > 0) {
            LayerRuntime& lr_prev = gst.layers[il - 1];
            if (!lr_prev.cold_trans.empty()) {
                for (int p = 0; p < k_obs; ++p) {
                    const int e_cur = ds.h_ids_pinned[p];
                    if (lr.d_pinned_ptrs[e_cur] != nullptr) continue;  // 常駐ホット体は先読み不要
                    for (int q = 0; q < gst.prev_layer_count; ++q) {
                        const int pe = gst.prev_layer_experts[q];
                        if (pe < 0 || static_cast<size_t>(pe) >= lr_prev.cold_trans.size()) continue;
                        ColdTransEntry& ent = lr_prev.cold_trans[static_cast<size_t>(pe)];
                        int hit_s = -1;
                        int empty_s = -1;
                        int min_s = 0;
                        for (int s = 0; s < kBusColdTransSlots; ++s) {
                            if (ent.cold_expert[s] == static_cast<int16_t>(e_cur)) { hit_s = s; break; }
                            if (ent.cold_expert[s] < 0 && empty_s < 0) empty_s = s;
                            if (ent.count[s] < ent.count[min_s]) min_s = s;
                        }
                        if (hit_s >= 0) {
                            if (ent.count[hit_s] < 65535u) ++ent.count[hit_s];
                        } else if (empty_s >= 0) {
                            ent.cold_expert[empty_s] = static_cast<int16_t>(e_cur);
                            ent.count[empty_s] = 1u;
                        } else if (ent.count[min_s] <= 1u) {
                            ent.cold_expert[min_s] = static_cast<int16_t>(e_cur);
                            ent.count[min_s] = 1u;
                        } else {
                            --ent.count[min_s];
                        }
                    }
                }
            }
        }
        gst.prev_layer_idx = il;
        gst.prev_layer_count = k_obs;
        for (int p = 0; p < k_obs; ++p) gst.prev_layer_experts[p] = ds.h_ids_pinned[p];

        if (gst.bus_p1_max_hints > 0 && (il + 1) <= gst.effective_last_moe_layer() &&
            (il + 1) < kMaxLayers && !lr.cold_trans.empty()) {
            LayerRuntime& lr_next = gst.layers[il + 1];
            if (lr_next.loaded.load(std::memory_order_acquire) && !lr_next.full_resident) {
                int best_e[kMaxTopK] = {};
                uint16_t best_cnt[kMaxTopK] = {};
                int n_cands = 0;
                for (int p = 0; p < k_obs; ++p) {
                    const int e = ds.h_ids_pinned[p];
                    if (e < 0 || static_cast<size_t>(e) >= lr.cold_trans.size()) continue;
                    const ColdTransEntry& ent = lr.cold_trans[static_cast<size_t>(e)];
                    for (int s = 0; s < kBusColdTransSlots; ++s) {
                        if (ent.cold_expert[s] < 0 || static_cast<int>(ent.count[s]) < gst.bus_p1_min_hits) continue;
                        const int cand_e = static_cast<int>(ent.cold_expert[s]);
                        if (cand_e >= lr_next.n_experts || lr_next.d_pinned_ptrs[cand_e] != nullptr) continue;
                        bool dup = false;
                        for (int i = 0; i < n_cands; ++i) {
                            if (best_e[i] == cand_e) {
                                best_cnt[i] = std::max(best_cnt[i], ent.count[s]);
                                dup = true;
                                break;
                            }
                        }
                        if (!dup && n_cands < kMaxTopK) {
                            best_e[n_cands] = cand_e;
                            best_cnt[n_cands] = ent.count[s];
                            ++n_cands;
                        }
                    }
                }
                int sent = 0;
                while (sent < gst.bus_p1_max_hints && n_cands > 0) {
                    int bi = 0;
                    for (int i = 1; i < n_cands; ++i) {
                        if (best_cnt[i] > best_cnt[bi]) bi = i;
                    }
                    const int target_e = best_e[bi];
                    best_e[bi] = best_e[n_cands - 1];
                    best_cnt[bi] = best_cnt[n_cands - 1];
                    --n_cands;
                    bool already_in_lru = false;
                    {
                        std::lock_guard<std::mutex> nlk(lr_next.slot_mu);
                        already_in_lru = (lr_next.slot_of_expert[target_e] >= 0);
                    }
                    if (!already_in_lru) {
                        enqueue_p1_prefetch_hint(dev_id, il + 1, target_e, cur_step_gen);
                        ++sent;
                    }
                }
            }
        }

        if (gst.log_stats && il == gst.effective_last_moe_layer() && cur_step_gen > 0u &&
            (cur_step_gen % kBusStatsLogIntervalSteps) == 0u) {
            std::fprintf(
                stderr,
                "[KISN_TRELLIS_V3][BUS_PRIO] step=%llu | p0_miss=%llu (%.1f MiB) | p1_enq=%llu p1_iss=%llu p1_hit=%llu p1_preempt=%llu p1_stale=%llu p1_full=%llu (%.1f MiB)\n",
                static_cast<unsigned long long>(cur_step_gen),
                static_cast<unsigned long long>(gst.stat_ssd_misses.load(std::memory_order_relaxed)),
                static_cast<double>(gst.stat_ssd_bytes.load(std::memory_order_relaxed)) / (1024.0 * 1024.0),
                static_cast<unsigned long long>(gst.stat_p1_enqueued.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(gst.stat_p1_issued.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(gst.stat_p1_hits.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(gst.stat_p1_preempted.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(gst.stat_p1_stale.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(gst.stat_p1_skipped_full.load(std::memory_order_relaxed)),
                static_cast<double>(gst.stat_p1_bytes.load(std::memory_order_relaxed)) / (1024.0 * 1024.0));
        }
    }
}

// KTR4 ECC およびマルチモデル汎用アクセサ (層ロード完了後に読み取り専用参照を返す)
inline const float* get_layer_ktr4_avg_bits_host(int il) {
    if (il < 0 || il >= kMaxLayers) return nullptr;
    const LayerRuntime& lr = state().layers[il];
    return lr.h_ktr4_avg_bits.empty() ? nullptr : lr.h_ktr4_avg_bits.data();
}
inline const float* get_layer_ktr4_sigma_dev(int il) {
    if (il < 0 || il >= kMaxLayers) return nullptr;
    return state().layers[il].d_ktr4_sigma;
}
inline int get_layer_n_experts(int il) {
    if (il < 0 || il >= kMaxLayers) return 0;
    return state().layers[il].n_experts;
}
inline bool is_layer_loaded(int il) {
    if (il < 0 || il >= kMaxLayers) return false;
    return state().layers[il].loaded.load(std::memory_order_acquire);
}
inline void get_moe_layer_range(int& out_first, int& out_last, int& out_expected) {
    const auto& gst = state();
    out_first = gst.effective_first_moe_layer();
    out_last = gst.effective_last_moe_layer();
    out_expected = gst.expected_layers;
}
inline bool get_any_loaded_layer_dims(int& out_n_experts, int& out_hidden_dim, int& out_ffn_dim) {
    const auto& gst = state();
    for (int il = 0; il < kMaxLayers; ++il) {
        if (gst.layers[il].loaded.load(std::memory_order_acquire) &&
            gst.layers[il].n_experts > 0 && gst.layers[il].hidden_dim > 0 && gst.layers[il].ffn_dim > 0) {
            out_n_experts = gst.layers[il].n_experts;
            out_hidden_dim = gst.layers[il].hidden_dim;
            out_ffn_dim = gst.layers[il].ffn_dim;
            return true;
        }
    }
    return false;
}
// 未ロード時（例: 初回 EXACT_PREFILL=2）でも trellis-LXX.bin 先頭 24B からモデル次元を軽量取得する
inline bool probe_any_layer_dims(int& out_n_experts, int& out_hidden_dim, int& out_ffn_dim) {
    if (get_any_loaded_layer_dims(out_n_experts, out_hidden_dim, out_ffn_dim)) {
        return true;
    }
    const auto& gst = state();
    if (gst.dir_path.empty()) return false;
    const int first_il = gst.effective_first_moe_layer();
    const int last_il = std::min(kMaxLayers - 1, gst.effective_last_moe_layer());
    for (int il = first_il; il <= last_il; ++il) {
        char path_buf[1024];
        std::snprintf(path_buf, sizeof(path_buf), "%s/trellis-L%02d.bin", gst.dir_path.c_str(), il);
        const int fd = ::open(path_buf, O_RDONLY);
        if (fd < 0) continue;
        struct PrefixHdr {
            uint32_t magic;
            uint32_t version;
            int32_t layer_idx;
            int32_t n_experts;
            int32_t hidden_dim;
            int32_t ffn_dim;
        } hdr{};
        const ssize_t r = ::pread(fd, &hdr, sizeof(hdr), 0);
        ::close(fd);
        if (r == static_cast<ssize_t>(sizeof(hdr)) &&
            ((hdr.magic == kTrellisFileMagicV3 && hdr.version == kTrellisFileVersionV3) ||
             (hdr.magic == kTrellisFileMagicV2 && hdr.version == kTrellisFileVersionV2)) &&
            hdr.n_experts > 0 && hdr.hidden_dim > 0 && hdr.ffn_dim > 0) {
            out_n_experts = hdr.n_experts;
            out_hidden_dim = hdr.hidden_dim;
            out_ffn_dim = hdr.ffn_dim;
            return true;
        }
    }
    return false;
}

}  // namespace kisn_trellis_rt

#ifdef KISN_TRELLIS_DEFINE_C_HOOKS
// 翻訳単位を跨いで単一の RuntimeState へ GPU ロジットマージンを通知する C リンケージ入口
extern "C" void kisn_trellis_observe_gpu_logits_c(
    int dev_id,
    const float* d_logits,
    int32_t vocab_size,
    int32_t n_outputs,
    cudaStream_t st) {
    kisn_trellis_rt::observe_gpu_logits(dev_id, d_logits, vocab_size, n_outputs, st);
}
#endif
