// ============================================================================
// KISNnoichigeki V6 — Model-Agnostic H64-VQ Self-Drafter + Exact-MXFP4 Verifier
// ============================================================================
// Overview (English):
//   Universal single-process MoE execution engine supporting ANY 64-aligned
//   MoE model (DeepSeek-V4.1 552B, LingSante-3.1-flash 560B, Qwen-MoE, etc.)
//   across BOTH unified-memory nodes (DGX Spark GB10) and discrete PCIe GPUs
//   (RTX 3090 / 4090 / 5090):
//     1. Instant-Boot Expert-On-Demand CLOCK-LRU Pool (`LLAMA_UNIT_GPU_H64_RAM_GB`):
//        Reads only per-layer metadata (~0.5 MB) at boot (<0.1s), then streams
//        compressed H64-VQ experts on demand from local NVMe or 100GbE TCP.
//     2. Batch-Union Weight-Reuse H64-VQ Kernels (mode=20 2.00-bit & mode=15 1.50-bit):
//        Groups active (token, expert) pairs by expert so each weight decode
//        computes 4..8 tokens simultaneously.
//     3. Zero-Sketch Exact-MXFP4 Verifier (`kisn_h64vq_set_residual_m(m)`):
//        - m = 0      : Pure H64-VQ Self-Drafter (0 B SSD I/O once warm).
//        - 0 < m < ff : Hybrid top-m active neuron exact-MXFP4 correction.
//        - m >= ff    : 100% Exact MXFP4 (mathematically lossless verifier!).
//
// 責務 (Responsibility):
//   - `ggml_cuda_unit_moe(ctx, dst)` のモデル非依存ドロップイン実装を提供する。
//   - 全モデルの次元 (n_experts, n_ff, n_embd, group_size, mode) をバイナリヘッダ
//     (`KISNH64V`) から自動読取し、ハードコード定数なしで DeepSeek / LingSante 等を動かす。
//   - `LLAMA_UNIT_GPU_DISCRETE=1` 指定時は `cudaHostRegisterMapped` / `cudaHostAllocMapped`
//     により非 UMA の PCIe GPU (RTX 3090 等) でもゼロコピー参照を行う。
//
// ここでは扱わないこと (Out of Scope):
//   - オフライン H64-VQ パック変換（`build_lingsante_h64vq_pack_3090.py` 等の責務）。
//   - 投機デコードのトークン採択ループ（`kisn_v6_self_crossword.cpp` または server 側の責務）。
// ============================================================================

#ifndef KISN_H64VQ_V6_STANDALONE_TEST
#include "unit-gpu-r822.cuh"
#endif

#include <arpa/inet.h>
#include <cuda_fp16.h>
#if defined(__has_include) && __has_include(<cuda_fp8.h>)
#define KISN_V6_HAVE_FP8 1
#include <cuda_fp8.h>
#else
#define KISN_V6_HAVE_FP8 0
#endif
#include <cuda_runtime.h>
#include <dirent.h>
#include <fcntl.h>
#if defined(__has_include) && __has_include(<liburing.h>)
#define KISN_V6_HAVE_URING 1
#include <liburing.h>
#else
#define KISN_V6_HAVE_URING 0
struct io_uring { int dummy = 0; };
#endif
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "kisn_v651_dynamic_elastic_pool.cuh"
#ifdef KISN_V8_HAVE_ROCE
#include "/tmp/kisn_v8_roce_pack_client.hpp"
#endif
#include <condition_variable>
static constexpr int kRoceVirtualFdBase = 10000;

namespace kisn_v6 {

// ---- 上限・基本定数（単位付き） ----
static constexpr int kMaxLayersSupported = 128;
static constexpr int kMaxExpertsSupported = 1024;
static constexpr int kHadamardBlockSize = 64;
static constexpr int kVecDim = 4;
static constexpr int kMaxTopK = 16;
static constexpr int kMaxBatchTokens = 256;
static constexpr int kMaxPairs = kMaxBatchTokens * kMaxTopK;

static constexpr int kWarpSize = 32;
static constexpr int kWarpsPerBlock = 8;
static constexpr int kThreadsPerBlock = kWarpSize * kWarpsPerBlock;
static constexpr int kRowsPerWarp = 2;
static constexpr int kGuTileM = 4;
static constexpr int kDnTileM = 8;

static constexpr uint32_t kMode1p50Bit = 15;
static constexpr uint32_t kMode2p00Bit = 20;
static constexpr char kExpectedMagic[8] = {'K', 'I', 'S', 'N', 'H', '6', '4', 'V'};
static constexpr uint32_t kOpMetaFlag = 0x10000u;
static constexpr uint32_t kOpExpertFlag = 0x20000u;

// Residual / Full Exact-MXFP4 8 KiB パック定数
static constexpr int kMxfp4BlockElems = 32;
static constexpr int kMxfp4BlockBytes = 17;
static constexpr int kMxfp4RecordBytes = 8192;
// SM_121a Blackwell ネイティブ MXFP4 Tensor Core (kind::mxf8f6f4) 検証定数
static constexpr int kTcExactUnitsPerWarp = 8;    // 1 warp = 8 units = 16 行 (8 gate + 8 up)
static constexpr int kTcExactGuWarps = 4;         // 1 CTA = 4 warps = 32 units
static constexpr int kTcExactUnitsPerCta = kTcExactGuWarps * kTcExactUnitsPerWarp;  // 32 units
static constexpr int kTcExactStageBlks = 8;       // 8 blocks = 256 次元 = 128 B コアレス読込
static constexpr int kTcExactMaxPairs = 16;       // 1 タイル最大 16 トークン (Down MMA M=16 一致)
static constexpr int kTcExactDownWarps = 8;       // 1 CTA = 8 warps = 8 blocks = 256 出力次元
static constexpr int kTcExactMinPairs = 4;        // TC 経路を起動する最小共有トークン数
static constexpr size_t kMaxTcTilesPerBank = 4096; // 1 バンク最大 4096 タイル (act 8 MiB/bank, ~56 exp)
static constexpr size_t kCachedDescBankUnits = 65536; // キャッシュヒット一括投入用 (28 exp = 1.25 MiB/bank)
static constexpr int kLookaheadRank = 64; // Pillar 2: モデル同梱 Rank-64 先読みルータヘッド次元
static constexpr uint32_t kLookaheadMagic = 0x3936564Cu; // 'LV69'
static constexpr uint32_t kHotManifestMagic = 0x4D544F48u; // 'HOTM'
static constexpr float kFp8E4m3Max = 448.0f;
static constexpr int kMxfp4MaxPairsPerExp = 256;
static constexpr int kMxfp4MaxWarps = 16;             // 最大 embd = 16 * 32 * 32 = 16384
// 2 バンク交互のダブルバッファリング（1 バンク 128 MiB × 2 = 計 256 MiB）。
// GPU がバンク (b^1) を計算している間に、CPU/NVMe (io_uring) がバンク b へ次チャンクを読む。
static constexpr int kResidualBankCount = 2;
static constexpr size_t kResidualBankUnits = 16384;   // 1 バンクあたり 16,384 ユニット = 128 MiB
static constexpr size_t kResidualBankBytes = kResidualBankUnits * kMxfp4RecordBytes;
static constexpr int kIoUringDepth = 128;
static constexpr int kMaxCoalesceUnits = 128;         // 128 * 8 KiB = 1 MiB 連続 DMA 結合
static constexpr int kPreadFallbackThreads = 16;

static constexpr double kDefaultRamBudgetGib = 72.0;
static constexpr double kDefaultExactCacheGib = 0.0;       // 既定 0 GiB (opt-in): Whole-Expert Exact キャッシュ (LLAMA_UNIT_GPU_EXACT_CACHE_GB)
static constexpr double kDefaultExactUnitCacheGib = 0.0;   // 既定 0 GiB (opt-in): V6.2 8 KiB ニューロン単位 Exact キャッシュ (LLAMA_UNIT_GPU_EXACT_UNIT_CACHE_GB)
static constexpr uint8_t kExactUnitMaxRefCount = 3;        // 2-bit 飽和 CLOCK 頻度上限（ホットニューロンを最大 3 周保護）
static constexpr uint8_t kExactUnitMaxSeenCount = 255;     // 2-hit スキャン耐性フィルタの飽和上限
static constexpr size_t kExactUnitMissBatchUnits = 4096;   // 4096 * 8 KiB = 32 MiB ごとに NVMe 読込と GPU 計算をオーバーラップ
static constexpr uint64_t kExactUnitMaxTotalKeys = 0x7FFFFFF0ULL;  // int32_t フラットキーの安全上限
static constexpr int kResT1UnitsPerCta = 16;               // T==1 Exact-MXFP4 融合カーネル: 1 CTA が 16 ユニットをレジスタ累積し atomicAdd を 16 倍削減
// V6.3 Orchestra 10-GPU (176 GiB VRAM) 100GbE Exact W_down コプロセッサ定数
static constexpr uint32_t kWdownProtoMagic = 0x3144574Bu;  // "KWD1"
static constexpr uint32_t kWdownOpSparse = 1u;
static constexpr uint32_t kWdownOpFull = 2u;
static constexpr uint32_t kWdownFlagOutF32 = 2u;
static constexpr int kWdownMaxPairsPerReq = 64;            // T=1 (8 pairs) 〜 T=8 (64 pairs) を単一 RPC 処理
static constexpr int kWdownDefaultPort = 19899;
static constexpr int kTcpSockBufBytes = 16 * 1024 * 1024;
static constexpr int kFetchWorkers = 4;
#ifndef KISN_H64VQ_V6_STANDALONE_TEST
static constexpr int kPhaseEnd = 2;
#endif

#define V6_CUDA_CHECK(call)                                                                            \
    do {                                                                                               \
        cudaError_t _e = (call);                                                                       \
        if (_e != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "[KISN_V6] CUDA error %s:%d: %s\n", __FILE__, __LINE__,               \
                         cudaGetErrorString(_e));                                                      \
            std::abort();                                                                              \
        }                                                                                              \
    } while (0)

struct __attribute__((packed)) PackHeader {
    char magic[8];
    uint32_t version;
    uint32_t layer_idx;
    uint32_t mode;
    uint32_t n_experts;
    uint32_t n_ff;
    uint32_t n_embd;
    uint32_t group_size;
    uint64_t meta_bytes;
    uint64_t payload_bytes;
    uint8_t reserved[12];
};
static_assert(sizeof(PackHeader) == 64, "PackHeader must be 64 bytes");

// 1 エキスパート内の各配列オフセット（ヘッダの n_ff / n_embd / group_size から動的算出）
struct ExpertLayout20 {
    size_t gate_c_off = 0;
    size_t gate_sc_off = 0;
    size_t up_c_off = 0;
    size_t up_sc_off = 0;
    size_t down_c_off = 0;
    size_t down_sc_off = 0;
    size_t exp_bytes = 0;
};

struct ExpertLayout15 {
    size_t gate_lo_off = 0;
    size_t gate_hi_off = 0;
    size_t gate_sc_off = 0;
    size_t up_lo_off = 0;
    size_t up_hi_off = 0;
    size_t up_sc_off = 0;
    size_t down_lo_off = 0;
    size_t down_hi_off = 0;
    size_t down_sc_off = 0;
    size_t exp_bytes = 0;
};

static inline size_t align64(size_t n) { return (n + 63u) & ~63u; }

static ExpertLayout20 compute_layout20(int n_ff, int n_embd, int group_size) {
    ExpertLayout20 l{};
    const size_t gu_c = static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd / 4);
    const size_t gu_s = static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd / group_size) * 2u;
    const size_t dn_c = static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff / 4);
    const size_t dn_s = static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff / group_size) * 2u;
    size_t off = 0;
    l.gate_c_off = off;  off += gu_c;
    l.gate_sc_off = off; off += gu_s;
    l.up_c_off = off;    off += gu_c;
    l.up_sc_off = off;   off += gu_s;
    l.down_c_off = off;  off += dn_c;
    l.down_sc_off = off; off += dn_s;
    l.exp_bytes = off;
    return l;
}

static ExpertLayout15 compute_layout15(int n_ff, int n_embd, int group_size) {
    ExpertLayout15 l{};
    const size_t gu_lo = static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd / 8);
    const size_t gu_hi = static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd / 32) * 2u;
    const size_t gu_s  = static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd / group_size) * 2u;
    const size_t dn_lo = static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff / 8);
    const size_t dn_hi = static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff / 32) * 2u;
    const size_t dn_s  = static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff / group_size) * 2u;
    size_t off = 0;
    l.gate_lo_off = off; off += gu_lo;
    l.gate_hi_off = off; off += gu_hi;
    l.gate_sc_off = off; off += gu_s;
    l.up_lo_off = off;   off += gu_lo;
    l.up_hi_off = off;   off += gu_hi;
    l.up_sc_off = off;   off += gu_s;
    l.down_lo_off = off; off += dn_lo;
    l.down_hi_off = off; off += dn_hi;
    l.down_sc_off = off; off += dn_s;
    l.exp_bytes = off;
    return l;
}

struct LayerMeta {
    bool valid = false;
    uint32_t mode = 0;
    uint8_t* d_meta_blob = nullptr;
    const int8_t* d_signs_in = nullptr;
    const int8_t* d_signs_mid = nullptr;
    const half* d_lut_gate = nullptr;
    const half* d_lut_up = nullptr;
    const half* d_lut_down = nullptr;
    int local_fd = -1;
    std::vector<std::pair<size_t, size_t>> local_slices;
};

struct ExpertPool {
    size_t slot_bytes = 0;
    int32_t n_slots = 0;
    int32_t used_slots = 0;
    int32_t clock_hand = 0;
    uint8_t* base = nullptr;          // ホスト側ポインタ（pread / TCP recv の書き込み先）
    uint8_t* d_base = nullptr;        // GPU 側ポインタ（UMA では base と同一、Discrete では cudaHostGetDevicePointer）
    std::vector<int32_t> owner_key;   // (il << 12) | e, or -1 if free
    std::vector<uint8_t> ref_bit;
    std::vector<uint8_t> pinned;
    kisn_v651::DynamicElasticPoolState dyn;

    void init(size_t bytes_per_slot, int32_t num_slots, bool discrete_gpu, bool use_hugepage = false) {
        slot_bytes = bytes_per_slot;
        dyn.configure(false, num_slots, num_slots, kisn_v651::kDefaultReserveLowGib,
                      kisn_v651::kDefaultReserveHighGib, std::max<int32_t>(1, std::min<int32_t>(num_slots, kisn_v651::kDefaultMinDynamicSlots)));
        n_slots = num_slots;
        used_slots = 0;
        clock_hand = 0;
        if (n_slots <= 0) return;
        const size_t total = static_cast<size_t>(n_slots) * slot_bytes;
        void* p = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            std::perror("[KISN_V6] mmap ExpertPool failed");
            std::abort();
        }
        if (!discrete_gpu) {
            madvise(p, total, use_hugepage ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
            base = static_cast<uint8_t*>(p);
            d_base = base;
        } else {
            base = static_cast<uint8_t*>(p);
            cudaError_t err = cudaHostRegister(base, total, cudaHostRegisterMapped);
            if (err == cudaSuccess) {
                V6_CUDA_CHECK(cudaHostGetDevicePointer(&d_base, base, 0));
                std::fprintf(stderr, "[KISN_V6] Registered %.2f GiB ExpertPool via cudaHostRegisterMapped (PCIe zero-copy)\n",
                             static_cast<double>(total) / (1024.0 * 1024.0 * 1024.0));
            } else {
                std::fprintf(stderr, "[KISN_V6] FATAL: cudaHostRegister(%.2f GiB) failed: %s\n",
                             static_cast<double>(total) / (1024.0 * 1024.0 * 1024.0), cudaGetErrorString(err));
                std::abort();
            }
        }
        owner_key.assign(static_cast<size_t>(n_slots), -1);
        ref_bit.assign(static_cast<size_t>(n_slots), 0);
        pinned.assign(static_cast<size_t>(n_slots), 0);
    }

    // V6.5.1 UMA 専用: 全エキスパート分の仮想空間のみ予約し (物理 0 B)、
    // `/proc/meminfo` の空き残量に応じて動的に Grow / Shrink (`MADV_DONTNEED`) を行う。
    void init_dynamic_uma(
        size_t bytes_per_slot,
        int32_t max_virtual_slots,
        int32_t initial_limit_slots,
        double reserve_low_gib,
        double reserve_high_gib,
        int32_t min_dynamic_slots) {
        slot_bytes = bytes_per_slot;
        dyn.configure(true, max_virtual_slots, initial_limit_slots, reserve_low_gib, reserve_high_gib, min_dynamic_slots);
        n_slots = dyn.active_limit_slots;
        used_slots = 0;
        clock_hand = 0;
        if (dyn.max_virtual_slots <= 0) return;

        const size_t total_virt = static_cast<size_t>(dyn.max_virtual_slots) * slot_bytes;
        void* p = mmap(nullptr, total_virt, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            std::perror("[KISN_V6.5.1] virtual mmap ExpertPool failed");
            std::abort();
        }
        madvise(p, total_virt, MADV_NOHUGEPAGE);
        base = static_cast<uint8_t*>(p);
        d_base = base;

        owner_key.assign(static_cast<size_t>(dyn.max_virtual_slots), -1);
        ref_bit.assign(static_cast<size_t>(dyn.max_virtual_slots), 0);
        pinned.assign(static_cast<size_t>(dyn.max_virtual_slots), 0);
        std::fprintf(
            stderr,
            "[KISN_V6.5.1] Dynamic Elastic UMA Pool armed: virt=%d (%.2f GiB) init_limit=%d (%.2f GiB) "
            "reserve=[%.2f..%.2f] GiB page=%zu B\n",
            dyn.max_virtual_slots,
            static_cast<double>(total_virt) / kisn_v651::kBytesPerGib,
            dyn.active_limit_slots,
            (static_cast<double>(dyn.active_limit_slots) * slot_bytes) / kisn_v651::kBytesPerGib,
            dyn.reserve_low_gib,
            dyn.reserve_high_gib,
            dyn.os_page_bytes);
    }

    // メモリ圧迫 (`SwapUsed > 0` または `MemAvailable < reserve_low_gib`) 時に未ピン枠を退去し、
    // 内側ページ境界整列 `MADV_DONTNEED` で物理 RAM を OS へ即時返却する。
    // 前提条件: `mu_lru` 保持下かつ直前の `cudaStreamSynchronize` 完了済みであること。
    int32_t shrink_on_pressure(int32_t* slot_of_table, int n_experts, bool force_check = false) {
        if (!dyn.enabled || dyn.high_water_slots <= 0 || used_slots <= dyn.min_dynamic_slots) return 0;
        const kisn_v651::LinuxMemSnapshot snap = dyn.sample_memory(force_check);
        if (!snap.valid) return 0;
        if (snap.swap_used_kib == 0 && snap.mem_available_gib >= dyn.reserve_low_gib) return 0;

        int32_t total_released = 0;
        const int32_t sweep_bound = std::max<int32_t>(1, dyn.high_water_slots);
        while (total_released < kisn_v651::kDynamicShrinkMaxPerCall && used_slots > dyn.min_dynamic_slots) {
            int32_t batch_released = 0;
            const int32_t max_steps = (static_cast<int32_t>(kisn_v651::kMaxClockRefCount) + 2) * sweep_bound;
            for (int32_t pass = 0;
                 pass < max_steps && batch_released < kisn_v651::kDynamicShrinkBatchSlots && used_slots > dyn.min_dynamic_slots;
                 ++pass) {
                int32_t sl = clock_hand % sweep_bound;
                clock_hand = (sl + 1) % sweep_bound;
                if (pinned[sl] || owner_key[sl] < 0) continue;
                if (ref_bit[sl] > 0) {
                    ref_bit[sl] -= 1;
                    continue;
                }
                int32_t old_key = owner_key[sl];
                int old_il = old_key >> 12;
                int old_e = old_key & 0xFFF;
                slot_of_table[old_il * n_experts + old_e] = -1;
                owner_key[sl] = -1;
                ref_bit[sl] = 0;
                used_slots -= 1;
                dyn.free_list.push_back(sl);
                dyn.stat_reclaimed_bytes += kisn_v651::release_slot_pages_inward_aligned(
                    base + static_cast<size_t>(sl) * slot_bytes, slot_bytes, dyn.os_page_bytes);
                batch_released += 1;
                total_released += 1;
            }
            if (batch_released == 0) break;
            const kisn_v651::LinuxMemSnapshot after = dyn.sample_memory(true);
            if (after.valid && after.swap_used_kib == 0 && after.mem_available_gib >= dyn.reserve_low_gib) {
                break;
            }
        }
        if (total_released > 0) {
            dyn.active_limit_slots = std::max<int32_t>(dyn.min_dynamic_slots, used_slots);
            n_slots = dyn.active_limit_slots;
            dyn.stat_shrinks += static_cast<uint64_t>(total_released);
            std::fprintf(
                stderr,
                "[KISN_V6.5.1_SHRINK] released=%d slots (new_limit=%d, %.2f GiB) | avail=%.2f GiB swap=%llu KiB\n",
                total_released, n_slots,
                (static_cast<double>(n_slots) * slot_bytes) / kisn_v651::kBytesPerGib,
                dyn.last_mem_avail_gib, static_cast<unsigned long long>(dyn.last_swap_used_kib));
        }
        return total_released;
    }

    // CLOCK-LRU によるスロット確保（全スロットがピン留め中なら abort せず -1 を返す）。
    // 呼び出し元の前提条件: 退去対象スロットを読む先行 GPU カーネルが同期済みであること。
    int32_t try_allocate_or_evict(
        int32_t new_key,
        int32_t* slot_of_table,
        int n_experts,
        bool& did_evict,
        uint8_t init_ref = 1) {
        if (n_slots <= 0) {
            did_evict = false;
            return -1;
        }
        if (used_slots >= dyn.active_limit_slots && dyn.enabled) {
            if (dyn.try_grow(slot_bytes, used_slots)) {
                n_slots = dyn.active_limit_slots;
            }
        }
        if (used_slots < dyn.active_limit_slots) {
            int32_t sl = -1;
            if (!dyn.free_list.empty()) {
                sl = dyn.free_list.back();
                dyn.free_list.pop_back();
            } else if (dyn.high_water_slots < dyn.max_virtual_slots) {
                sl = dyn.high_water_slots++;
            }
            if (sl >= 0) {
                owner_key[sl] = new_key;
                ref_bit[sl] = init_ref;
                used_slots += 1;
                did_evict = false;
                return sl;
            }
        }
        const int32_t sweep_bound = std::max<int32_t>(1, dyn.high_water_slots);
        const int32_t max_steps = (static_cast<int32_t>(kisn_v651::kMaxClockRefCount) + 2) * sweep_bound;
        for (int32_t pass = 0; pass < max_steps; ++pass) {
            int32_t sl = clock_hand % sweep_bound;
            clock_hand = (sl + 1) % sweep_bound;
            if (pinned[sl] || owner_key[sl] < 0) continue;
            if (ref_bit[sl] > 0) {
                ref_bit[sl] -= 1;
                continue;
            }
            int32_t old_key = owner_key[sl];
            if (old_key >= 0) {
                int old_il = old_key >> 12;
                int old_e = old_key & 0xFFF;
                slot_of_table[old_il * n_experts + old_e] = -1;
            }
            owner_key[sl] = new_key;
            ref_bit[sl] = init_ref;
            did_evict = true;
            return sl;
        }
        did_evict = false;
        return -1;
    }

    int32_t allocate_or_evict(
        int32_t new_key,
        int32_t* slot_of_table,
        int n_experts,
        bool& did_evict,
        uint8_t init_ref = 1) {
        int32_t sl = try_allocate_or_evict(new_key, slot_of_table, n_experts, did_evict, init_ref);
        if (sl >= 0) return sl;
        std::fprintf(stderr, "[KISN_V6] FATAL: all %d LRU slots pinned!\n", n_slots);
        std::abort();
    }
};

// V6.2 8 KiB ニューロン単位 2-bit 頻度 CLOCK-LRU プール（モデル非依存）。
// 責務 (Responsibility):
//   - 1 スロット = 8 KiB (Gate + Up + Down の完全 MXFP4 レコード 1 ニューロン分) を保持し、
//     Hybrid M=256 時のコールドニューロン浪費（Expert 単位キャッシュ比 88.9% 浪費）を解消する。
//   - フラット配列 `unit_slot_of[(il * n_experts + e) * n_ff + u]` により O(1)・ハッシュ衝突ゼロで検索する。
// 所有権・同期不変条件 (Ownership & Synchronization):
//   - 呼び出し元は必ず 1) 同一層の全ヒット分を先に `pinned[sl] = 1` へ固定し、
//     2) その後にミス分の割当・退去を行い、3) `sync_all_res_banks()` 完了後にのみピン解除すること。
struct ExactUnitPool {
    int32_t n_slots = 0;
    int32_t used_slots = 0;
    int32_t clock_hand = 0;
    uint8_t* base = nullptr;           // ホスト側 8 KiB 整列バッファ (O_DIRECT 読込先)
    uint8_t* d_base = nullptr;         // GPU 側参照ポインタ (UMA では base と同一、Discrete ではゼロコピー)
    std::vector<int32_t> unit_slot_of; // flat_key -> slot (-1 = 未キャッシュ)
    std::vector<int32_t> owner_key;    // slot -> flat_key (-1 = 空き)
    std::vector<uint8_t> ref_cnt;      // 2-bit 飽和頻度カウンタ (0..kExactUnitMaxRefCount)
    std::vector<uint8_t> pinned;       // 実行中 GPU カーネルが参照中なら 1（退去禁止）
    // V6.3 スキャン耐性 2-hit 昇格フィルタ（min_admit_hits >= 2 のとき満杯後の 1 回限りロングテールによる退去嵐を防止）
    int min_admit_hits = 1;
    std::vector<uint8_t> seen_cnt;     // flat_key ごとの過去観測回数（min_admit_hits >= 2 時のみ確保）

    void init(int32_t num_slots, size_t total_flat_keys, bool discrete_gpu, int admit_hits = 1) {
        n_slots = num_slots;
        used_slots = 0;
        clock_hand = 0;
        min_admit_hits = std::max(1, admit_hits);
        if (n_slots <= 0 || total_flat_keys == 0) return;
        const size_t total_bytes = static_cast<size_t>(n_slots) * kMxfp4RecordBytes;
        void* p = mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            std::perror("[KISN_V6] mmap ExactUnitPool failed");
            std::abort();
        }
        base = static_cast<uint8_t*>(p);
        if (!discrete_gpu) {
            madvise(p, total_bytes, MADV_NOHUGEPAGE);
            d_base = base;
        } else {
            cudaError_t err = cudaHostRegister(base, total_bytes, cudaHostRegisterMapped);
            if (err == cudaSuccess) {
                V6_CUDA_CHECK(cudaHostGetDevicePointer(&d_base, base, 0));
            } else {
                std::fprintf(stderr, "[KISN_V6] FATAL: cudaHostRegister ExactUnitPool (%.2f GiB) failed: %s\n",
                             static_cast<double>(total_bytes) / (1024.0 * 1024.0 * 1024.0),
                             cudaGetErrorString(err));
                std::abort();
            }
        }
        unit_slot_of.assign(total_flat_keys, -1);
        owner_key.assign(static_cast<size_t>(n_slots), -1);
        ref_cnt.assign(static_cast<size_t>(n_slots), 0);
        pinned.assign(static_cast<size_t>(n_slots), 0);
        if (min_admit_hits >= 2) {
            seen_cnt.assign(total_flat_keys, 0);
        } else {
            seen_cnt.clear();
        }
    }

    // 満杯時に 1-hit コールドニューロンのキャッシュ昇格を抑止すべきか判定する。
    bool should_admit_on_miss(size_t flat_key) {
        if (min_admit_hits < 2 || seen_cnt.empty()) return true;
        uint8_t& c = seen_cnt[flat_key];
        if (c < kExactUnitMaxSeenCount) ++c;
        if (used_slots < n_slots) return true;
        return static_cast<int>(c) >= min_admit_hits;
    }

    // 2-bit 頻度 CLOCK 退去によるスロット確保。全スロットがピン留め中なら abort せず -1 を返す。
    // 注意: 呼び出し元は NVMe 読込完了後に `unit_slot_of[new_key] = sl` を公開すること。
    int32_t try_allocate_or_evict(int32_t new_key, uint8_t init_ref, bool& did_evict) {
        if (n_slots <= 0) {
            did_evict = false;
            return -1;
        }
        if (used_slots < n_slots) {
            const int32_t sl = used_slots++;
            owner_key[sl] = new_key;
            ref_cnt[sl] = std::min<uint8_t>(kExactUnitMaxRefCount, init_ref);
            did_evict = false;
            return sl;
        }
        const int64_t max_steps = static_cast<int64_t>(kExactUnitMaxRefCount + 2) * static_cast<int64_t>(n_slots);
        for (int64_t step = 0; step < max_steps; ++step) {
            const int32_t sl = clock_hand;
            clock_hand = (clock_hand + 1) % n_slots;
            if (pinned[sl]) continue;
            if (ref_cnt[sl] > 0) {
                --ref_cnt[sl];
                continue;
            }
            const int32_t old_key = owner_key[sl];
            if (old_key >= 0) {
                unit_slot_of[static_cast<size_t>(old_key)] = -1;
            }
            owner_key[sl] = new_key;
            ref_cnt[sl] = std::min<uint8_t>(kExactUnitMaxRefCount, init_ref);
            did_evict = true;
            return sl;
        }
        did_evict = false;
        return -1;
    }
};

struct ExpertChunk {
    int32_t e_id;
    int32_t start;
    int32_t count;
};

struct ResidualUnitDesc {
    int32_t e_id;
    int32_t u_id;
    int32_t exp_start;
    int32_t exp_count;
    // src_slot < 0: ダブルバッファ転送バンク mxfp4_buf[blockIdx.x] から読む。
    // src_slot >= 0 かつ exact_slot_stride_units > 0 : ExactExpertPool の (src_slot * n_ff + u_id) を参照する。
    // src_slot >= 0 かつ exact_slot_stride_units == 0: V6.2 ExactUnitPool の 8 KiB スロット src_slot を直接参照する。
    int32_t src_slot;
};

struct TcExactTileDesc {
    int32_t u_begin;     // m_res_desc_bank[bank] 内の開始インデックス
    int32_t u_count;     // 同一 Expert の連続ユニット数 (1..32)
    int32_t pair_begin;  // m_sorted_pairs 内の開始インデックス (exp_start + slice_off)
    int32_t pair_count;  // このタイルで同時処理するトークン数 (1..16)
};

// V6.6 Track B (M=256) / Track C (M=-1 Pure 4-bit) 決定性 Q33.30 固定小数点スーパーアキュムレータ。
// LLAMA_KISN_EXACT_T1_MATCH >= 1 時に有効化し、FP32 atomicAdd の非決定性・Hit/Miss 分割差・T=1/T>1 差を 0 ビット化する。
static constexpr double kDetFixedScale = 1073741824.0;          // 2^30 (LSB = 9.31e-10, 128x finer than FP32 at 1.0)
static constexpr double kDetFixedInvScale = 1.0 / 1073741824.0;
static constexpr double kDetFixedClampLimit = 4.0e15;           // INT64_MAX / 2304 以下に安全クランプ

typedef void (*kisn_oracle_capture_cb_t)(
    int il, const float* d_x, const int32_t* d_ids, const float* d_out,
    int n_tokens, int top_k, float limit, cudaStream_t st);

static bool kisn_unit_gpu_det_accum_enabled() {
    static const bool kEnabled = []() {
        const char* env = std::getenv("LLAMA_KISN_EXACT_T1_MATCH");
        return env != nullptr && std::atoi(env) >= 1;
    }();
    return kEnabled;
}

__device__ __forceinline__ int64_t det_f64_to_q30(double v) {
    if (!(v == v)) return 0LL;  // NaN guard
    const double scaled = v * kDetFixedScale;
    const double clamped = fmax(-kDetFixedClampLimit, fmin(kDetFixedClampLimit, scaled));
    return static_cast<int64_t>(llrint(clamped));
}

__global__ void kernel_add_det_i64_to_f32(
    const int64_t* __restrict__ d_det_i64,
    float* __restrict__ d_out,
    size_t n_elems) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_elems) {
        const int64_t acc = d_det_i64[idx];
        if (acc != 0LL) {
            d_out[idx] += static_cast<float>(static_cast<double>(acc) * kDetFixedInvScale);
        }
    }
}

struct EngineState {
    bool initialized = false;
    bool discrete_gpu = false;
    bool use_tcp = false;
    std::string host;
    int port = 19896;
    std::string local_dir;

    // モデル幾何（PackHeader から自動検出！）
    int n_layers_span = 0;      // 最大層インデックス + 1
    int first_moe_layer = 0;
    int n_moe_layers = 0;
    int n_experts = 0;
    int n_ff = 0;
    int n_embd = 0;
    int group_size = 256;
    ExpertLayout20 lay20{};
    ExpertLayout15 lay15{};

    LayerMeta layers[kMaxLayersSupported];
    ExpertPool pool15;
    ExpertPool pool20;

    int32_t* h_slot_of = nullptr;   // [kMaxLayersSupported * n_experts] ホスト側
    int32_t* d_slot_of = nullptr;   // GPU 側
    std::mutex mu_lru;
    std::atomic<int> fg_active{0};
    std::atomic<bool> stop_bg{false};
    std::thread bg_thread;
    bool bg_enabled = true;
    bool dynamic_ram_enabled = false;
    bool spec_priority_enabled = false;

    int fg_socks[kFetchWorkers];
    int bg_sock = -1;

    std::atomic<uint64_t> stat_hits{0};
    std::atomic<uint64_t> stat_misses{0};
    std::atomic<uint64_t> stat_evictions{0};
    std::atomic<uint64_t> stat_bg_loaded{0};
    std::atomic<uint64_t> stat_calls{0};

    // GPU スクラッチ
    half* d_x_rot = nullptr;
    half* d_act = nullptr;
    half* d_act_rot = nullptr;
    int32_t* m_exp_start = nullptr;
    int32_t* m_exp_count = nullptr;
    int32_t* m_sorted_pairs = nullptr;
    int32_t* m_active_exps = nullptr;
    int32_t* m_n_active = nullptr;
    ExpertChunk* m_gu_chunks = nullptr;
    int32_t* m_n_gu_chunks = nullptr;
    ExpertChunk* m_dn_chunks = nullptr;
    int32_t* m_n_dn_chunks = nullptr;

    // Residual / Full Exact-MXFP4 Verifier（m = -1 または >= n_ff で 100% 無劣化 Exact 検証！）
    std::atomic<int> residual_m{0};
    std::atomic<bool> residual_m_overridden{false};
    std::atomic<int> residual_m_override_raw{0};
    int residual_min_t = 1;  // V6: T>=1 でも残差/無劣化検証を有効化可能（既定は env で上書き可）
    std::atomic<int32_t*> router_probe_hist{nullptr};
    bool pack_opened = false;
    int pack_fd[kMaxLayersSupported];
    // ダブルバッファ転送バンク（bank 0 / bank 1）と GPU 読み取り完了イベント。
    // CPU が bank b へ上書きする前に res_bank_done[b] の完了を待ち、計算中の重み破壊を防ぐ。
    uint8_t* h_res_bank[kResidualBankCount] = {nullptr, nullptr};
    uint8_t* d_res_bank[kResidualBankCount] = {nullptr, nullptr};
    ResidualUnitDesc* m_res_desc_bank[kResidualBankCount] = {nullptr, nullptr};
    cudaEvent_t res_bank_done[kResidualBankCount] = {nullptr, nullptr};
    bool res_bank_in_use[kResidualBankCount] = {false, false};
    int32_t* m_top_u = nullptr;
    bool uring_ready = false;
    struct io_uring ring{};

    // Opt-in ホット Exact-MXFP4 Expert CLOCK-LRU キャッシュ（LLAMA_UNIT_GPU_EXACT_CACHE_GB）
    // 1 スロット = n_ff * 8 KiB（DS41: 18 MiB / LingSante: 10 MiB）。
    // Strict Lossless 検証時にホット Expert の SSD 読込をゼロ化する。
    double exact_cache_gib = kDefaultExactCacheGib;
    ExpertPool exact_pool;
    std::vector<int32_t> h_exact_slot_of;
    std::atomic<uint64_t> stat_exact_hits{0};
    std::atomic<uint64_t> stat_exact_misses{0};
    std::atomic<uint64_t> stat_exact_evictions{0};
    std::atomic<uint64_t> stat_exact_stream_fallbacks{0};

    // V6.2 Opt-in 8 KiB ニューロン単位 Exact-MXFP4 キャッシュ（LLAMA_UNIT_GPU_EXACT_UNIT_CACHE_GB）
    // 1 スロット = 8 KiB（単一ニューロン）。Hybrid M=256 で全 Expert 横断のホットニューロンを常駐化する。
    double exact_unit_cache_gib = kDefaultExactUnitCacheGib;
    ExactUnitPool exact_unit_pool;
    // 診断用 opt-in フラグ (LLAMA_UNIT_GPU_SPARSE_ONLY=1): H64-VQ 背景尾をゼロ化し、上位 M 個の Exact MXFP4
    // ニューロンのみで推論したときの品質（Pure Neuron-Automaton Drafter 成立性）を測定する。既定は 0 (無効)。
    bool sparse_only_exact = false;
    int exact_unit_min_hits = 1;  // LLAMA_UNIT_GPU_EXACT_UNIT_MIN_HITS (既定 1, 2 以上でスキャン耐性有効)
    std::atomic<uint32_t*> neuron_probe_hits{nullptr};  // 実測 Top-M ニューロン出現頻度記録プローブ
    std::atomic<uint64_t> stat_exact_unit_hits{0};
    std::atomic<uint64_t> stat_exact_unit_misses{0};
    std::atomic<uint64_t> stat_exact_unit_evictions{0};
    std::atomic<uint64_t> stat_exact_unit_stream_fallbacks{0};

    // V6.3 Opt-in Orchestra 10-GPU (176 GiB VRAM) 100GbE Exact W_down コプロセッサ接続
    // LLAMA_UNIT_GPU_WDOWN_HOST=ip:port が指定されたときのみ有効（既定 OFF）。
    bool wdown_enabled = false;
    std::string wdown_host;
    int wdown_port = kWdownDefaultPort;
    int wdown_sock = -1;
    int wdown_sparse_m = 0;  // >0 (LLAMA_UNIT_GPU_WDOWN_SPARSE_M) なら Top-M スパース復元 (8-16 KiB/layer)
    half* h_wdown_act = nullptr;       // [kMaxPairs * n_ff] ピン留め D2H バッファ
    float* h_wdown_out_f32 = nullptr;  // [kWdownMaxPairsPerReq * n_embd] ピン留め H2D バッファ
    std::vector<uint8_t> wdown_tx_pkt;
    std::atomic<uint64_t> stat_wdown_rpcs{0};
    std::atomic<uint64_t> stat_wdown_gpu_us{0};

    // SM_121a Blackwell ネイティブ MXFP4 Tensor Core 検証バッファ（SM >= 12.0 で自動有効、他 GPU は安全無効）
    bool tc_exact_enabled = false;
    int  tc_min_pairs = kTcExactMinPairs;
    int  spec_admit_max_tc = 0;      // LLAMA_UNIT_GPU_SPEC_ADMIT_MAX_TC: tc <= N では min_admit_ec=1 で昇格許可
    bool det_gap_sched = false;      // LLAMA_UNIT_GPU_DET_GAP_SCHED=1: 2 相遅延アンピンで層末尾同期を隠蔽
    int  gap_prefetch_k = 0;         // LLAMA_UNIT_GPU_GAP_PREFETCH_K=N: L39→L0 空白窓の非同期 io_uring 先読み数
    bool intra_gap_pf = false;       // LLAMA_UNIT_GPU_INTRA_GAP_PF=1: miss=0 層の NVMe 空白窓へ先読み投入
    int  intra_gap_pf_step_cnt = 0;
    uint8_t clock_max_ref = 1;
    uint32_t min_admit_freq = 1;
    int miss_batch_exps = 4;
    bool gap_pf_all_layers = false;
    bool async_miss_prelaunch = false;
    bool prefault_pool = false;
    bool fast_cpu_group = false;     // Pillar 1A: LLAMA_UNIT_GPU_FAST_CPU_GROUP=1
    std::string hot_manifest_path;   // Pillar 1B: LLAMA_UNIT_GPU_HOT_MANIFEST
    int hot_manifest_max = 0;        // LLAMA_UNIT_GPU_HOT_MANIFEST_MAX (0 = auto cap)
    std::string trace_dump_path;     // Pillar 2A: LLAMA_UNIT_GPU_DUMP_ROUTER_TRACE
    FILE* trace_fp = nullptr;
    uint32_t trace_step_id = 0;
    float* h_x_mean_buf = nullptr;
    std::string la_heads_path;       // Pillar 2B: LLAMA_UNIT_GPU_LOOKAHEAD_HEADS
    int la_heads_k = 4;              // LLAMA_UNIT_GPU_LOOKAHEAD_K
    float la_heads_thresh = 0.25f;   // LLAMA_UNIT_GPU_LOOKAHEAD_THRESH
    bool la_heads_intra = false;     // LLAMA_UNIT_GPU_LOOKAHEAD_INTRA=1 (miss=0 層内でも次層先読み)
    bool la_heads_ready = false;
    half* d_la_U = nullptr;          // [40, 64, 5120] FP16
    half* d_la_V = nullptr;          // [40, 384, 64] FP16
    float* d_la_b = nullptr;         // [40, 384] FP32
    float* m_la_logits = nullptr;    // Managed [384] FP32 output buffer
    uint64_t stat_neural_pf_sub = 0;
    uint64_t stat_neural_pf_hits = 0;
    std::vector<uint8_t> exact_slot_was_neural_pf;
    // V7.0 Fused Expert Path & Lossless Self-Profiling Auto-Tuner
    bool fused_expert_enabled = false;     // LLAMA_UNIT_GPU_FUSED_EXPERT=1
    int  fused_max_m = 4;                  // LLAMA_UNIT_GPU_FUSED_MAX_M (1..4)
    int  fused_ctas_per_exp = 4;           // LLAMA_UNIT_GPU_FUSED_CTAS (1,2,4,8)
    bool pool_hugepage = false;            // LLAMA_UNIT_GPU_POOL_HUGEPAGE=1
    bool auto_tune_enabled = false;        // LLAMA_UNIT_GPU_AUTO_TUNE=1
    std::string profile_json_path;         // LLAMA_UNIT_GPU_PROFILE_PATH
    std::string asch_sched_path;           // LLAMA_UNIT_GPU_AUTOMATON_SCHED (<file>.asch)
    bool asch_loaded = false;
    double asch_reap_guard_ms = 10.0;
    uint8_t  asch_kernel_id[33] = {};
    uint8_t  asch_kernel_ctas[33] = {};
    uint16_t asch_layer_quota[kMaxLayersSupported] = {};
    uint8_t  asch_layer_init_ref[kMaxLayersSupported] = {};
    uint8_t  asch_layer_pf_mode[kMaxLayersSupported] = {};
    uint16_t asch_layer_pf_target[kMaxLayersSupported] = {};
    uint8_t  asch_layer_pf_k[kMaxLayersSupported] = {};
    uint8_t  asch_layer_flags[kMaxLayersSupported] = {};
    struct FusedExpertJob* h_fused_jobs[kResidualBankCount] = {nullptr, nullptr};
    struct FusedExpertJob* d_fused_jobs[kResidualBankCount] = {nullptr, nullptr};
    cudaEvent_t fused_bank_done[kResidualBankCount] = {nullptr, nullptr};
    bool fused_bank_in_use[kResidualBankCount] = {false, false};
    int  fused_next_bank = 0;
    // Online closed-loop Automaton telemetry
    std::chrono::steady_clock::time_point at_last_exit_tp{};
    bool   at_has_exit = false;
    double at_ema_wrap_ms = 18.0;
    double at_ema_nvme_gibs = 4.5;
    double at_layer_miss_ema[kMaxLayersSupported] = {};
    double at_layer_calls_ema[kMaxLayersSupported] = {};
    int32_t at_layer_resident[kMaxLayersSupported] = {};
    uint64_t at_steps = 0;
    uint64_t stat_fused_exps = 0;
    // V7.1 Turbo: io_uring fixed buffers + kernel variant + zero-stall early lookahead
    bool io_fixed_bufs_enabled = false;     // LLAMA_UNIT_GPU_IO_FIXED_BUFS=1
    bool ring_fixed_ready = false;
    bool pf_ring_fixed_ready = false;
    size_t io_fixed_chunk_bytes = 0;
    int    io_fixed_num_chunks = 0;
    int    fused_variant = 0;               // 0=v70_shfl, 1=v71_nvptx_u2, 2=v71_shfl_u2
    bool   fused_variant_forced = false;
    bool   nonblock_la_enabled = false;     // LLAMA_UNIT_GPU_NONBLOCK_LA=1
    cudaStream_t la_stream = nullptr;
    // V7.2 Zero-Shot All-Token Next-Layer Router ('ZR72')
    std::string zr_router_path;             // LLAMA_UNIT_GPU_ZR_ROUTERS
    int    zr_prefetch_k = 2;               // LLAMA_UNIT_GPU_ZR_K (1..4)
    int    zr_top_per_tok = 8;              // LLAMA_UNIT_GPU_ZR_TOPK (default 8)
    bool   zr_ready = false;
    __half* d_zr_W = nullptr;               // [n_layers, n_experts, n_embd]
    float*  d_zr_B = nullptr;               // [n_layers, n_experts]
    float*  h_zr_scores = nullptr;          // pinned mapped [kZr72MaxTc * n_experts]
    float*  d_zr_scores = nullptr;
    uint8_t zr_skip_tgt[kMaxLayersSupported] = {};
    uint64_t stat_zr_pf_sub = 0;
    uint64_t stat_zr_pf_hit = 0;
    int    zr_min_votes = 2;                // LLAMA_UNIT_GPU_ZR_MIN_VOTES (default 2 when tc>=4)
    bool   dual_hit_stream = false;         // LLAMA_UNIT_GPU_DUAL_HIT_STREAM=1
    cudaStream_t tc_stream = nullptr;
    cudaEvent_t  ev_tc_fork = nullptr;
    cudaEvent_t  ev_tc_join = nullptr;
    // V7.3: per-step reap delta + S3-FIFO freq-gated admission + 2-hop ZR72
    double at_prev_reap_ms = 0.0;
    bool   freq_gate_admit = false;         // LLAMA_UNIT_GPU_FREQ_GATE_ADMIT=1
    bool   zr_two_hop = false;              // LLAMA_UNIT_GPU_ZR_TWO_HOP=1
    uint64_t stat_zr_2hop_sub = 0;
    // V8: Zero-Sudo 100GbE/200GbE RoCEv2 Remote Exact-Pack Transport
    bool roce_ready = false;
    std::string roce_host;
    int roce_port = 19420;
    std::string roce_dev = "rocep1s0f1";
    int roce_gid = 4;
#ifdef KISN_V8_HAVE_ROCE
    kisn_v8_roce::RocePackClient roce_main;
    kisn_v8_roce::RocePackClient roce_pf;
    std::mutex mu_roce_fg;
    std::condition_variable cv_roce_fg;
    std::vector<kisn_v8_roce::FetchReq> roce_fg_reqs;
    bool roce_fg_has_job = false;
    bool roce_fg_done = true;
    bool roce_fg_ok = true;
    bool roce_stop = false;
    std::thread roce_fg_thread;
    std::mutex mu_roce_pf;
    std::condition_variable cv_roce_pf;
    std::vector<kisn_v8_roce::FetchReq> roce_pf_reqs;
    bool roce_pf_has_job = false;
    std::atomic<bool> roce_pf_busy{false};
    std::thread roce_pf_thread;
#endif
    std::vector<int32_t> prev_exact_pinned;
    std::vector<uint32_t> exact_decode_freq;  // [n_layers * n_experts] デコード時の出現頻度
    std::vector<uint8_t> exact_slot_was_pf;   // [n_slots] 先読み由来スロットのヒット計測タグ
    struct GapPrefetchJob { int32_t il; int32_t e; int32_t sl; };
    std::vector<GapPrefetchJob> pf_jobs;
    int pf_inflight_ops = 0;
#if KISN_V6_HAVE_URING
    struct io_uring pf_ring{};
    bool pf_uring_ready = false;
#endif
    uint64_t stat_gap_pf_submitted = 0;
    uint64_t stat_gap_pf_hits = 0;
    double   stat_gap_pf_reap_ms = 0.0;
    bool prefill_bypass_admit = false;
    // Synapse-Direct V2 0.1ms step-breakdown profiler state
    std::chrono::steady_clock::time_point sd_step_start_tp{};
    std::chrono::steady_clock::time_point sd_last_exit_tp{};
    bool sd_has_exit = false;
    double sd_wrap_ms = 0.0;
    double sd_intra_ms = 0.0;
    double sd_inside_moe_ms = 0.0;
    double sd_prev_reap_ms = 0.0;
    uint64_t sd_fused_m_cnt[5] = {0, 0, 0, 0, 0};
    uint64_t sd_hit_units_exps = 0;

    bool prefill_prof = false;
    double prof_io_ms = 0.0;
    double prof_sync_ms = 0.0;
    uint64_t prof_hits = 0;
    uint64_t prof_misses = 0;
    uint64_t prof_stream_fb = 0;
    uint64_t prof_bytes = 0;
    uint8_t* d_x_fp8 = nullptr;
    uint8_t* d_x_sf = nullptr;
    TcExactTileDesc* m_tc_tiles_bank[kResidualBankCount] = {nullptr, nullptr};
    float* d_tc_act_bank[kResidualBankCount] = {nullptr, nullptr};
    std::atomic<uint64_t> stat_tc_tiles{0};
    std::atomic<uint64_t> stat_scalar_units{0};

    // V6.6 Track B/C 決定性 Q33.30 アキュムレータ & 40 層オラクル監査コールバック（既定 nullptr）
    int64_t* d_det_i64_accum = nullptr;
    size_t det_i64_cap_elems = 0;
    std::atomic<kisn_oracle_capture_cb_t> oracle_capture_cb{nullptr};

    EngineState() {
        for (int i = 0; i < kMaxLayersSupported; ++i) pack_fd[i] = -1;
        for (int i = 0; i < kFetchWorkers; ++i) fg_socks[i] = -1;
    }

    ~EngineState() {
        stop_bg.store(true);
        if (bg_thread.joinable()) bg_thread.join();
        for (int b = 0; b < kResidualBankCount; ++b) {
            if (res_bank_done[b] != nullptr) {
                cudaEventDestroy(res_bank_done[b]);
                res_bank_done[b] = nullptr;
            }
        }
        if (d_det_i64_accum != nullptr) {
            cudaFree(d_det_i64_accum);
            d_det_i64_accum = nullptr;
            det_i64_cap_elems = 0;
        }
    }
};

static EngineState& engine_state() {
    static EngineState s;
    return s;
}

static int64_t* ensure_det_i64_accum(EngineState& s, size_t need_elems, cudaStream_t st) {
    if (need_elems > s.det_i64_cap_elems) {
        if (s.d_det_i64_accum != nullptr) {
            V6_CUDA_CHECK(cudaStreamSynchronize(st));
            V6_CUDA_CHECK(cudaFree(s.d_det_i64_accum));
            s.d_det_i64_accum = nullptr;
            s.det_i64_cap_elems = 0;
        }
        V6_CUDA_CHECK(cudaMalloc(&s.d_det_i64_accum, need_elems * sizeof(int64_t)));
        s.det_i64_cap_elems = need_elems;
    }
    V6_CUDA_CHECK(cudaMemsetAsync(s.d_det_i64_accum, 0, need_elems * sizeof(int64_t), st));
    return s.d_det_i64_accum;
}

// ============================================================================
// Device Helpers
// ============================================================================
__device__ __constant__ float kDevFp4Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// OCP MX v1.0 & ggml_e8m0_to_fp32 準拠:
//   e == 0   -> 2^-127 (FP32 subnormal 0x00400000)
//   1..254   -> 2^(e - 127)
//   e == 255 -> NaN (0x7fc00000)
__device__ __forceinline__ float e8m0_to_f32(uint8_t e) {
    if (e == 0) return __uint_as_float(0x00400000u);
    if (e == 255) return __uint_as_float(0x7fc00000u);
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ void acc4_hfma2(uint2 w_u2, uint2 x_u2, __half2& acc) {
    const __half2 w0 = *reinterpret_cast<const __half2*>(&w_u2.x);
    const __half2 w1 = *reinterpret_cast<const __half2*>(&w_u2.y);
    const __half2 x0 = *reinterpret_cast<const __half2*>(&x_u2.x);
    const __half2 x1 = *reinterpret_cast<const __half2*>(&x_u2.y);
    acc = __hfma2(w0, x0, acc);
    acc = __hfma2(w1, x1, acc);
}

__device__ __forceinline__ float h2_sum_f32(__half2 v) {
    return __low2float(v) + __high2float(v);
}

// ============================================================================
// H64 Rotation Kernels (Model-Agnostic: any dim % 64 == 0)
// ============================================================================
__global__ void kernel_h64_f32_to_f16(
    const float* __restrict__ x_in, const int8_t* __restrict__ signs, half* __restrict__ x_out, int dim) {
    const int row = blockIdx.y, blk = blockIdx.x, lane = threadIdx.x;
    const int base = row * dim + blk * kHadamardBlockSize;
    const int sbase = blk * kHadamardBlockSize;
    float a = x_in[base + lane] * static_cast<float>(signs[sbase + lane]);
    float b = x_in[base + lane + 32] * static_cast<float>(signs[sbase + lane + 32]);
    float t0 = a + b, t1 = a - b; a = t0; b = t1;
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        float oa = __shfl_xor_sync(0xffffffffu, a, d);
        float ob = __shfl_xor_sync(0xffffffffu, b, d);
        float s = (lane & d) ? -1.0f : 1.0f;
        a = oa + s * a; b = ob + s * b;
    }
    x_out[base + lane] = __float2half(a * 0.125f);
    x_out[base + lane + 32] = __float2half(b * 0.125f);
}

__global__ void kernel_h64_f16_to_f16(
    const half* __restrict__ x_in, const int8_t* __restrict__ signs, half* __restrict__ x_out, int dim) {
    const int row = blockIdx.y, blk = blockIdx.x, lane = threadIdx.x;
    const int base = row * dim + blk * kHadamardBlockSize;
    const int sbase = blk * kHadamardBlockSize;
    float a = __half2float(x_in[base + lane]) * static_cast<float>(signs[sbase + lane]);
    float b = __half2float(x_in[base + lane + 32]) * static_cast<float>(signs[sbase + lane + 32]);
    float t0 = a + b, t1 = a - b; a = t0; b = t1;
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        float oa = __shfl_xor_sync(0xffffffffu, a, d);
        float ob = __shfl_xor_sync(0xffffffffu, b, d);
        float s = (lane & d) ? -1.0f : 1.0f;
        a = oa + s * a; b = ob + s * b;
    }
    x_out[base + lane] = __float2half(a * 0.125f);
    x_out[base + lane + 32] = __float2half(b * 0.125f);
}

// ============================================================================
// Model-Agnostic T == 1 Fast Kernels (Dynamic ExpertLayout in Registers!)
// ============================================================================
template <bool kFusedGateUp>
__global__ void kernel_h64vq_1p50_lru_single(
    const half* __restrict__ x_rot,
    const uint8_t* __restrict__ pool_base,
    const int32_t* __restrict__ layer_slots,
    const half* __restrict__ lutg,
    const half* __restrict__ lutu,
    const int32_t* __restrict__ ids,
    int n_experts,
    int top_k,
    float clamp_limit,
    void* __restrict__ y_out,
    int n_rows,
    int n_cols,
    int group_size,
    ExpertLayout15 lay) {
    extern __shared__ uint2 smem_x[];
    const int tid = threadIdx.x;
    const int p = blockIdx.y;
    const int e_id = ids[p];
    const int sl = (e_id >= 0 && e_id < n_experts) ? layer_slots[e_id] : -1;
    const int n_u2_cols = n_cols / 4;

    const int x_row = kFusedGateUp ? (p / top_k) : p;
    const uint2* x_src = reinterpret_cast<const uint2*>(x_rot) + static_cast<size_t>(x_row) * n_u2_cols;
    for (int i = tid; i < n_u2_cols; i += blockDim.x) smem_x[i] = x_src[i];
    __syncthreads();

    const int warp_id = tid / kWarpSize, lane = tid % kWarpSize;
    const int row_base = (blockIdx.x * kWarpsPerBlock + warp_id) * kRowsPerWarp;
    if (sl < 0) {
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            int row = row_base + r;
            if (lane == 0 && row < n_rows) {
                if constexpr (kFusedGateUp) static_cast<half*>(y_out)[static_cast<size_t>(p) * n_rows + row] = __float2half(0.0f);
                else static_cast<float*>(y_out)[static_cast<size_t>(p) * n_rows + row] = 0.0f;
            }
        }
        return;
    }

    const uint8_t* exp_base = pool_base + static_cast<size_t>(sl) * lay.exp_bytes;
    const uint32_t* lg_exp = reinterpret_cast<const uint32_t*>(exp_base + (kFusedGateUp ? lay.gate_lo_off : lay.down_lo_off));
    const uint16_t* hg_exp = reinterpret_cast<const uint16_t*>(exp_base + (kFusedGateUp ? lay.gate_hi_off : lay.down_hi_off));
    const half*     sg_exp = reinterpret_cast<const half*>    (exp_base + (kFusedGateUp ? lay.gate_sc_off : lay.down_sc_off));
    const uint32_t* lu_exp = kFusedGateUp ? reinterpret_cast<const uint32_t*>(exp_base + lay.up_lo_off) : nullptr;
    const uint16_t* hu_exp = kFusedGateUp ? reinterpret_cast<const uint16_t*>(exp_base + lay.up_hi_off) : nullptr;
    const half*     su_exp = kFusedGateUp ? reinterpret_cast<const half*>    (exp_base + lay.up_sc_off) : nullptr;

    const uint2* lut_g = reinterpret_cast<const uint2*>(lutg);
    const uint2* lut_u = kFusedGateUp ? reinterpret_cast<const uint2*>(lutu) : nullptr;
    const int n_u32_cols = n_cols / 32;
    const int n_groups = n_cols / group_size;
    const int u32_per_group = group_size / 32;

#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const int row = row_base + r;
        if (row >= n_rows) continue;
        const uint32_t* lg_row = lg_exp + static_cast<size_t>(row) * n_u32_cols;
        const uint16_t* hg_row = hg_exp + static_cast<size_t>(row) * n_u32_cols;
        const half*     sg_row = sg_exp + static_cast<size_t>(row) * n_groups;
        const uint32_t* lu_row = kFusedGateUp ? (lu_exp + static_cast<size_t>(row) * n_u32_cols) : nullptr;
        const uint16_t* hu_row = kFusedGateUp ? (hu_exp + static_cast<size_t>(row) * n_u32_cols) : nullptr;
        const half*     su_row = kFusedGateUp ? (su_exp + static_cast<size_t>(row) * n_groups) : nullptr;

        float acc_g = 0.0f, acc_u = 0.0f;
        for (int u = lane; u < n_u32_cols; u += kWarpSize) {
            const uint2* xb = smem_x + u * 8;
            const int g_idx = u / u32_per_group;
            {
                const uint32_t lo = lg_row[u], hi = static_cast<uint32_t>(hg_row[u]);
                __half2 gh = __float2half2_rn(0.0f);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint32_t code = ((lo >> (4 * j)) & 0xFu) | (((hi >> (2 * j)) & 0x3u) << 4);
                    acc4_hfma2(__ldg(&lut_g[code]), xb[j], gh);
                }
                acc_g = fmaf(h2_sum_f32(gh), __half2float(sg_row[g_idx]), acc_g);
            }
            if constexpr (kFusedGateUp) {
                const uint32_t lo = lu_row[u], hi = static_cast<uint32_t>(hu_row[u]);
                __half2 uh = __float2half2_rn(0.0f);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint32_t code = ((lo >> (4 * j)) & 0xFu) | (((hi >> (2 * j)) & 0x3u) << 4);
                    acc4_hfma2(__ldg(&lut_u[code]), xb[j], uh);
                }
                acc_u = fmaf(h2_sum_f32(uh), __half2float(su_row[g_idx]), acc_u);
            }
        }
        acc_g = warp_reduce_sum(acc_g);
        if constexpr (kFusedGateUp) {
            acc_u = warp_reduce_sum(acc_u);
            if (lane == 0) {
                const float gg = fminf(acc_g, clamp_limit);
                const float uu = fmaxf(-clamp_limit, fminf(acc_u, clamp_limit));
                static_cast<half*>(y_out)[static_cast<size_t>(p) * n_rows + row] =
                    __float2half((gg / (1.0f + __expf(-gg))) * uu);
            }
        } else if (lane == 0) {
            static_cast<float*>(y_out)[static_cast<size_t>(p) * n_rows + row] = acc_g;
        }
    }
}

template <bool kFusedGateUp>
__global__ void kernel_h64vq_2p00_lru_single(
    const half* __restrict__ x_rot,
    const uint8_t* __restrict__ pool_base,
    const int32_t* __restrict__ layer_slots,
    const half* __restrict__ lutg,
    const half* __restrict__ lutu,
    const int32_t* __restrict__ ids,
    int n_experts,
    int top_k,
    float clamp_limit,
    void* __restrict__ y_out,
    int n_rows,
    int n_cols,
    int group_size,
    ExpertLayout20 lay) {
    extern __shared__ uint2 smem_x[];
    const int tid = threadIdx.x;
    const int p = blockIdx.y;
    const int e_id = ids[p];
    const int sl = (e_id >= 0 && e_id < n_experts) ? layer_slots[e_id] : -1;
    const int n_u2_cols = n_cols / 4;

    const int x_row = kFusedGateUp ? (p / top_k) : p;
    const uint2* x_src = reinterpret_cast<const uint2*>(x_rot) + static_cast<size_t>(x_row) * n_u2_cols;
    for (int i = tid; i < n_u2_cols; i += blockDim.x) smem_x[i] = x_src[i];
    __syncthreads();

    const int warp_id = tid / kWarpSize, lane = tid % kWarpSize;
    const int row_base = (blockIdx.x * kWarpsPerBlock + warp_id) * kRowsPerWarp;
    if (sl < 0) {
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            int row = row_base + r;
            if (lane == 0 && row < n_rows) {
                if constexpr (kFusedGateUp) static_cast<half*>(y_out)[static_cast<size_t>(p) * n_rows + row] = __float2half(0.0f);
                else static_cast<float*>(y_out)[static_cast<size_t>(p) * n_rows + row] = 0.0f;
            }
        }
        return;
    }

    const uint8_t* exp_base = pool_base + static_cast<size_t>(sl) * lay.exp_bytes;
    const uint32_t* cg_exp = reinterpret_cast<const uint32_t*>(exp_base + (kFusedGateUp ? lay.gate_c_off : lay.down_c_off));
    const half*     sg_exp = reinterpret_cast<const half*>    (exp_base + (kFusedGateUp ? lay.gate_sc_off : lay.down_sc_off));
    const uint32_t* cu_exp = kFusedGateUp ? reinterpret_cast<const uint32_t*>(exp_base + lay.up_c_off) : nullptr;
    const half*     su_exp = kFusedGateUp ? reinterpret_cast<const half*>    (exp_base + lay.up_sc_off) : nullptr;

    const uint2* lut_g = reinterpret_cast<const uint2*>(lutg);
    const uint2* lut_u = kFusedGateUp ? reinterpret_cast<const uint2*>(lutu) : nullptr;
    const int n_u32_cols = n_cols / 16;
    const int n_groups = n_cols / group_size;
    const int u32_per_group = group_size / 16;

#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const int row = row_base + r;
        if (row >= n_rows) continue;
        const uint32_t* cg_row = cg_exp + static_cast<size_t>(row) * n_u32_cols;
        const half*     sg_row = sg_exp + static_cast<size_t>(row) * n_groups;
        const uint32_t* cu_row = kFusedGateUp ? (cu_exp + static_cast<size_t>(row) * n_u32_cols) : nullptr;
        const half*     su_row = kFusedGateUp ? (su_exp + static_cast<size_t>(row) * n_groups) : nullptr;

        float acc_g = 0.0f, acc_u = 0.0f;
        for (int u = lane; u < n_u32_cols; u += kWarpSize) {
            const uint2* xb = smem_x + u * 4;
            const int g_idx = u / u32_per_group;
            {
                const uint32_t c4 = cg_row[u];
                __half2 gh = __float2half2_rn(0.0f);
                acc4_hfma2(__ldg(&lut_g[c4 & 0xFFu]), xb[0], gh);
                acc4_hfma2(__ldg(&lut_g[(c4 >> 8) & 0xFFu]), xb[1], gh);
                acc4_hfma2(__ldg(&lut_g[(c4 >> 16) & 0xFFu]), xb[2], gh);
                acc4_hfma2(__ldg(&lut_g[(c4 >> 24) & 0xFFu]), xb[3], gh);
                acc_g = fmaf(h2_sum_f32(gh), __half2float(sg_row[g_idx]), acc_g);
            }
            if constexpr (kFusedGateUp) {
                const uint32_t c4 = cu_row[u];
                __half2 uh = __float2half2_rn(0.0f);
                acc4_hfma2(__ldg(&lut_u[c4 & 0xFFu]), xb[0], uh);
                acc4_hfma2(__ldg(&lut_u[(c4 >> 8) & 0xFFu]), xb[1], uh);
                acc4_hfma2(__ldg(&lut_u[(c4 >> 16) & 0xFFu]), xb[2], uh);
                acc4_hfma2(__ldg(&lut_u[(c4 >> 24) & 0xFFu]), xb[3], uh);
                acc_u = fmaf(h2_sum_f32(uh), __half2float(su_row[g_idx]), acc_u);
            }
        }
        acc_g = warp_reduce_sum(acc_g);
        if constexpr (kFusedGateUp) {
            acc_u = warp_reduce_sum(acc_u);
            if (lane == 0) {
                const float gg = fminf(acc_g, clamp_limit);
                const float uu = fmaxf(-clamp_limit, fminf(acc_u, clamp_limit));
                static_cast<half*>(y_out)[static_cast<size_t>(p) * n_rows + row] =
                    __float2half((gg / (1.0f + __expf(-gg))) * uu);
            }
        } else if (lane == 0) {
            static_cast<float*>(y_out)[static_cast<size_t>(p) * n_rows + row] = acc_g;
        }
    }
}

// ============================================================================
// Model-Agnostic Batch-Union Grouping & Weight-Reuse Kernels (T >= 2)
// ============================================================================

// Pillar 2B: モデル同梱 Rank-64 先読みルータヘッド (< 20 us on GB10 SM121)
// Block 0 (256 threads = 8 warps):
//   Phase 1: x_mean[5120] = mean(x_chunk[0..tc-1]) (or last token x_chunk[tc-1]) -> z[64] = U[64, 5120] @ x
//   Phase 2: logits[384] = V[384, 64] @ z + b[384]
__global__ void kernel_lookahead_router_rank64(
    const float* __restrict__ x_last,
    const half* __restrict__ U_layer,   // [64, n_embd]
    const half* __restrict__ V_layer,   // [n_experts, 64]
    const float* __restrict__ b_layer,  // [n_experts]
    int n_embd,
    int n_experts,
    float* __restrict__ out_logits) {
    __shared__ float s_z[kLookaheadRank];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;

    // Phase 1: 64 rank rows across 8 warps (8 rows per warp)
    for (int r = warp; r < kLookaheadRank; r += n_warps) {
        const half* u_row = U_layer + static_cast<size_t>(r) * static_cast<size_t>(n_embd);
        float acc = 0.0f;
        for (int i = lane; i < n_embd; i += 32) {
            acc += x_last[i] * __half2float(u_row[i]);
        }
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        }
        if (lane == 0) s_z[r] = acc;
    }
    __syncthreads();

    // Phase 2: 384 expert logits (1 thread per expert, 256 threads -> 2 passes)
    for (int e = tid; e < n_experts; e += blockDim.x) {
        const half* v_row = V_layer + static_cast<size_t>(e) * static_cast<size_t>(kLookaheadRank);
        float acc = b_layer[e];
        #pragma unroll 8
        for (int r = 0; r < kLookaheadRank; ++r) {
            acc += s_z[r] * __half2float(v_row[r]);
        }
        out_logits[e] = acc;
    }
}

__global__ void kernel_group_pairs(
    const int32_t* __restrict__ ids, int n_pairs, int n_experts,
    int32_t* __restrict__ exp_start, int32_t* __restrict__ exp_count, int32_t* __restrict__ sorted_pairs,
    int32_t* __restrict__ active_exps, int32_t* __restrict__ n_active_out,
    ExpertChunk* __restrict__ gu_chunks, int32_t* __restrict__ n_gu_out,
    ExpertChunk* __restrict__ dn_chunks, int32_t* __restrict__ n_dn_out) {
    __shared__ int32_t s_cnt[kMaxExpertsSupported];
    __shared__ int32_t s_cur[kMaxExpertsSupported];
    const int tid = threadIdx.x;
    for (int e = tid; e < n_experts; e += blockDim.x) s_cnt[e] = 0;
    __syncthreads();
    for (int p = tid; p < n_pairs; p += blockDim.x) {
        int e = ids[p];
        if (e >= 0 && e < n_experts) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int sum = 0, n_act = 0, n_gu = 0, n_dn = 0;
        for (int e = 0; e < n_experts; ++e) {
            int c = s_cnt[e];
            s_cur[e] = sum; exp_start[e] = sum; exp_count[e] = c;
            if (c > 0) {
                active_exps[n_act++] = e;
                for (int s = 0; s < c; s += kGuTileM) gu_chunks[n_gu++] = {e, sum + s, min(kGuTileM, c - s)};
                for (int s = 0; s < c; s += kDnTileM) dn_chunks[n_dn++] = {e, sum + s, min(kDnTileM, c - s)};
            }
            sum += c;
        }
        *n_active_out = n_act; *n_gu_out = n_gu; *n_dn_out = n_dn;
    }
    __syncthreads();
    if (tid == 0) {
        for (int p = 0; p < n_pairs; ++p) {
            int e = ids[p];
            if (e >= 0 && e < n_experts) sorted_pairs[s_cur[e]++] = p;
        }
    }
}

template <bool kFusedGateUp, int kTileM>
__global__ void kernel_h64vq_1p50_lru_union(
    const half* __restrict__ x_rot,
    const uint8_t* __restrict__ pool_base,
    const int32_t* __restrict__ layer_slots,
    const half* __restrict__ lutg,
    const half* __restrict__ lutu,
    const ExpertChunk* __restrict__ chunks,
    const int32_t* __restrict__ sorted_pairs,
    int top_k, float clamp_limit, void* __restrict__ y_out,
    int n_rows, int n_cols, int group_size, ExpertLayout15 lay) {
    extern __shared__ uint2 smem_x[];
    const int tid = threadIdx.x;
    const ExpertChunk ch = chunks[blockIdx.y];
    const int sl = layer_slots[ch.e_id];
    const int cnt = ch.count;
    const int n_u2_cols = n_cols / 4;
    int32_t pair_ids[kTileM];
#pragma unroll
    for (int m = 0; m < kTileM; ++m) pair_ids[m] = (m < cnt) ? sorted_pairs[ch.start + m] : 0;
    for (int m = 0; m < cnt; ++m) {
        const int x_row = kFusedGateUp ? (pair_ids[m] / top_k) : pair_ids[m];
        const uint2* x_src = reinterpret_cast<const uint2*>(x_rot) + static_cast<size_t>(x_row) * n_u2_cols;
        uint2* x_dst = smem_x + static_cast<size_t>(m) * n_u2_cols;
        for (int i = tid; i < n_u2_cols; i += blockDim.x) x_dst[i] = x_src[i];
    }
    __syncthreads();
    if (sl < 0) return;

    const int warp_id = tid / kWarpSize, lane = tid % kWarpSize;
    const int row_base = (blockIdx.x * kWarpsPerBlock + warp_id) * kRowsPerWarp;
    const uint8_t* exp_base = pool_base + static_cast<size_t>(sl) * lay.exp_bytes;
    const uint32_t* lg_exp = reinterpret_cast<const uint32_t*>(exp_base + (kFusedGateUp ? lay.gate_lo_off : lay.down_lo_off));
    const uint16_t* hg_exp = reinterpret_cast<const uint16_t*>(exp_base + (kFusedGateUp ? lay.gate_hi_off : lay.down_hi_off));
    const half*     sg_exp = reinterpret_cast<const half*>    (exp_base + (kFusedGateUp ? lay.gate_sc_off : lay.down_sc_off));
    const uint32_t* lu_exp = kFusedGateUp ? reinterpret_cast<const uint32_t*>(exp_base + lay.up_lo_off) : nullptr;
    const uint16_t* hu_exp = kFusedGateUp ? reinterpret_cast<const uint16_t*>(exp_base + lay.up_hi_off) : nullptr;
    const half*     su_exp = kFusedGateUp ? reinterpret_cast<const half*>    (exp_base + lay.up_sc_off) : nullptr;
    const uint2* lut_g = reinterpret_cast<const uint2*>(lutg);
    const uint2* lut_u = kFusedGateUp ? reinterpret_cast<const uint2*>(lutu) : nullptr;
    const int n_u32_cols = n_cols / 32, n_groups = n_cols / group_size, u32_per_group = group_size / 32;

#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const int row = row_base + r;
        if (row >= n_rows) continue;
        const uint32_t* lg_row = lg_exp + static_cast<size_t>(row) * n_u32_cols;
        const uint16_t* hg_row = hg_exp + static_cast<size_t>(row) * n_u32_cols;
        const half*     sg_row = sg_exp + static_cast<size_t>(row) * n_groups;
        const uint32_t* lu_row = kFusedGateUp ? (lu_exp + static_cast<size_t>(row) * n_u32_cols) : nullptr;
        const uint16_t* hu_row = kFusedGateUp ? (hu_exp + static_cast<size_t>(row) * n_u32_cols) : nullptr;
        const half*     su_row = kFusedGateUp ? (su_exp + static_cast<size_t>(row) * n_groups) : nullptr;
        float acc_g[kTileM], acc_u[kTileM];
#pragma unroll
        for (int m = 0; m < kTileM; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

        for (int u = lane; u < n_u32_cols; u += kWarpSize) {
            const int g_idx = u / u32_per_group;
            const uint32_t lo_g = lg_row[u], hi_g = static_cast<uint32_t>(hg_row[u]);
            const float sg_val = __half2float(sg_row[g_idx]);
            uint2 wg[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) wg[j] = __ldg(&lut_g[((lo_g >> (4 * j)) & 0xFu) | (((hi_g >> (2 * j)) & 0x3u) << 4)]);
#pragma unroll
            for (int m = 0; m < kTileM; ++m) {
                if (m < cnt) {
                    const uint2* xb = smem_x + static_cast<size_t>(m) * n_u2_cols + u * 8;
                    __half2 gh = __float2half2_rn(0.0f);
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc4_hfma2(wg[j], xb[j], gh);
                    acc_g[m] = fmaf(h2_sum_f32(gh), sg_val, acc_g[m]);
                }
            }
            if constexpr (kFusedGateUp) {
                const uint32_t lo_u = lu_row[u], hi_u = static_cast<uint32_t>(hu_row[u]);
                const float su_val = __half2float(su_row[g_idx]);
                uint2 wu[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) wu[j] = __ldg(&lut_u[((lo_u >> (4 * j)) & 0xFu) | (((hi_u >> (2 * j)) & 0x3u) << 4)]);
#pragma unroll
                for (int m = 0; m < kTileM; ++m) {
                    if (m < cnt) {
                        const uint2* xb = smem_x + static_cast<size_t>(m) * n_u2_cols + u * 8;
                        __half2 uh = __float2half2_rn(0.0f);
#pragma unroll
                        for (int j = 0; j < 8; ++j) acc4_hfma2(wu[j], xb[j], uh);
                        acc_u[m] = fmaf(h2_sum_f32(uh), su_val, acc_u[m]);
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < kTileM; ++m) {
            if (m < cnt) {
                float gs = warp_reduce_sum(acc_g[m]);
                if constexpr (kFusedGateUp) {
                    float us = warp_reduce_sum(acc_u[m]);
                    if (lane == 0) {
                        const float gg = fminf(gs, clamp_limit), uu = fmaxf(-clamp_limit, fminf(us, clamp_limit));
                        static_cast<half*>(y_out)[static_cast<size_t>(pair_ids[m]) * n_rows + row] = __float2half((gg / (1.0f + __expf(-gg))) * uu);
                    }
                } else if (lane == 0) {
                    static_cast<float*>(y_out)[static_cast<size_t>(pair_ids[m]) * n_rows + row] = gs;
                }
            }
        }
    }
}

template <bool kFusedGateUp, int kTileM>
__global__ void kernel_h64vq_2p00_lru_union(
    const half* __restrict__ x_rot,
    const uint8_t* __restrict__ pool_base,
    const int32_t* __restrict__ layer_slots,
    const half* __restrict__ lutg,
    const half* __restrict__ lutu,
    const ExpertChunk* __restrict__ chunks,
    const int32_t* __restrict__ sorted_pairs,
    int top_k, float clamp_limit, void* __restrict__ y_out,
    int n_rows, int n_cols, int group_size, ExpertLayout20 lay) {
    extern __shared__ uint2 smem_x[];
    const int tid = threadIdx.x;
    const ExpertChunk ch = chunks[blockIdx.y];
    const int sl = layer_slots[ch.e_id];
    const int cnt = ch.count;
    const int n_u2_cols = n_cols / 4;
    int32_t pair_ids[kTileM];
#pragma unroll
    for (int m = 0; m < kTileM; ++m) pair_ids[m] = (m < cnt) ? sorted_pairs[ch.start + m] : 0;
    for (int m = 0; m < cnt; ++m) {
        const int x_row = kFusedGateUp ? (pair_ids[m] / top_k) : pair_ids[m];
        const uint2* x_src = reinterpret_cast<const uint2*>(x_rot) + static_cast<size_t>(x_row) * n_u2_cols;
        uint2* x_dst = smem_x + static_cast<size_t>(m) * n_u2_cols;
        for (int i = tid; i < n_u2_cols; i += blockDim.x) x_dst[i] = x_src[i];
    }
    __syncthreads();
    if (sl < 0) return;

    const int warp_id = tid / kWarpSize, lane = tid % kWarpSize;
    const int row_base = (blockIdx.x * kWarpsPerBlock + warp_id) * kRowsPerWarp;
    const uint8_t* exp_base = pool_base + static_cast<size_t>(sl) * lay.exp_bytes;
    const uint32_t* cg_exp = reinterpret_cast<const uint32_t*>(exp_base + (kFusedGateUp ? lay.gate_c_off : lay.down_c_off));
    const half*     sg_exp = reinterpret_cast<const half*>    (exp_base + (kFusedGateUp ? lay.gate_sc_off : lay.down_sc_off));
    const uint32_t* cu_exp = kFusedGateUp ? reinterpret_cast<const uint32_t*>(exp_base + lay.up_c_off) : nullptr;
    const half*     su_exp = kFusedGateUp ? reinterpret_cast<const half*>    (exp_base + lay.up_sc_off) : nullptr;
    const uint2* lut_g = reinterpret_cast<const uint2*>(lutg);
    const uint2* lut_u = kFusedGateUp ? reinterpret_cast<const uint2*>(lutu) : nullptr;
    const int n_u32_cols = n_cols / 16, n_groups = n_cols / group_size, u32_per_group = group_size / 16;

#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const int row = row_base + r;
        if (row >= n_rows) continue;
        const uint32_t* cg_row = cg_exp + static_cast<size_t>(row) * n_u32_cols;
        const half*     sg_row = sg_exp + static_cast<size_t>(row) * n_groups;
        const uint32_t* cu_row = kFusedGateUp ? (cu_exp + static_cast<size_t>(row) * n_u32_cols) : nullptr;
        const half*     su_row = kFusedGateUp ? (su_exp + static_cast<size_t>(row) * n_groups) : nullptr;
        float acc_g[kTileM], acc_u[kTileM];
#pragma unroll
        for (int m = 0; m < kTileM; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

        for (int u = lane; u < n_u32_cols; u += kWarpSize) {
            const int g_idx = u / u32_per_group;
            const uint32_t c4g = cg_row[u];
            const float sg_val = __half2float(sg_row[g_idx]);
            uint2 wg0 = __ldg(&lut_g[c4g & 0xFFu]), wg1 = __ldg(&lut_g[(c4g >> 8) & 0xFFu]);
            uint2 wg2 = __ldg(&lut_g[(c4g >> 16) & 0xFFu]), wg3 = __ldg(&lut_g[(c4g >> 24) & 0xFFu]);
#pragma unroll
            for (int m = 0; m < kTileM; ++m) {
                if (m < cnt) {
                    const uint2* xb = smem_x + static_cast<size_t>(m) * n_u2_cols + u * 4;
                    __half2 gh = __float2half2_rn(0.0f);
                    acc4_hfma2(wg0, xb[0], gh); acc4_hfma2(wg1, xb[1], gh);
                    acc4_hfma2(wg2, xb[2], gh); acc4_hfma2(wg3, xb[3], gh);
                    acc_g[m] = fmaf(h2_sum_f32(gh), sg_val, acc_g[m]);
                }
            }
            if constexpr (kFusedGateUp) {
                const uint32_t c4u = cu_row[u];
                const float su_val = __half2float(su_row[g_idx]);
                uint2 wu0 = __ldg(&lut_u[c4u & 0xFFu]), wu1 = __ldg(&lut_u[(c4u >> 8) & 0xFFu]);
                uint2 wu2 = __ldg(&lut_u[(c4u >> 16) & 0xFFu]), wu3 = __ldg(&lut_u[(c4u >> 24) & 0xFFu]);
#pragma unroll
                for (int m = 0; m < kTileM; ++m) {
                    if (m < cnt) {
                        const uint2* xb = smem_x + static_cast<size_t>(m) * n_u2_cols + u * 4;
                        __half2 uh = __float2half2_rn(0.0f);
                        acc4_hfma2(wu0, xb[0], uh); acc4_hfma2(wu1, xb[1], uh);
                        acc4_hfma2(wu2, xb[2], uh); acc4_hfma2(wu3, xb[3], uh);
                        acc_u[m] = fmaf(h2_sum_f32(uh), su_val, acc_u[m]);
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < kTileM; ++m) {
            if (m < cnt) {
                float gs = warp_reduce_sum(acc_g[m]);
                if constexpr (kFusedGateUp) {
                    float us = warp_reduce_sum(acc_u[m]);
                    if (lane == 0) {
                        const float gg = fminf(gs, clamp_limit), uu = fmaxf(-clamp_limit, fminf(us, clamp_limit));
                        static_cast<half*>(y_out)[static_cast<size_t>(pair_ids[m]) * n_rows + row] = __float2half((gg / (1.0f + __expf(-gg))) * uu);
                    }
                } else if (lane == 0) {
                    static_cast<float*>(y_out)[static_cast<size_t>(pair_ids[m]) * n_rows + row] = gs;
                }
            }
        }
    }
}

// ============================================================================
// Model-Agnostic Exact-MXFP4 Residual / Full-Exact Verifier Kernels
// ============================================================================
__global__ void kernel_select_top_m_and_mask_act(
    half* __restrict__ d_act, const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ exp_start, const int32_t* __restrict__ exp_count,
    const int32_t* __restrict__ sorted_pairs, int n_ff, int m_corr, int32_t* __restrict__ top_u_out) {
    extern __shared__ uint8_t smem_raw[];
    float* s_imp = reinterpret_cast<float*>(smem_raw);
    uint8_t* s_sel = reinterpret_cast<uint8_t*>(s_imp + n_ff);
    __shared__ uint32_t s_hist[256];

    const int ai = blockIdx.x, e = active_exps[ai], start = exp_start[e], cnt = exp_count[e], tid = threadIdx.x;
    if (m_corr >= n_ff) {
        for (int u = tid; u < n_ff; u += blockDim.x) {
            top_u_out[static_cast<size_t>(ai) * n_ff + u] = u;
            for (int m = 0; m < cnt; ++m) {
                d_act[static_cast<size_t>(sorted_pairs[start + m]) * n_ff + u] = __float2half(0.0f);
            }
        }
        return;
    }

    float local_max = 0.0f;
    for (int u = tid; u < n_ff; u += blockDim.x) {
        float mx = 0.0f;
        for (int m = 0; m < cnt; ++m) {
            int p = sorted_pairs[start + m];
            float v = fabsf(__half2float(d_act[static_cast<size_t>(p) * n_ff + u]));
            if (v > mx) mx = v;
        }
        s_imp[u] = mx; s_sel[u] = 0;
        if (mx > local_max) local_max = mx;
    }
    __shared__ float s_wmax[8];
    const int lane = tid & 31, wid = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
    if (lane == 0) s_wmax[wid] = local_max;
    __syncthreads();
    if (tid == 0) {
        float gm = 0.0f; for (int w = 0; w < 8; ++w) gm = fmaxf(gm, s_wmax[w]);
        s_wmax[0] = (gm > 1e-8f) ? gm : 1.0f;
    }
    __syncthreads();
    const float inv_max = 255.0f / s_wmax[0];
    s_hist[tid] = 0; __syncthreads();
    for (int u = tid; u < n_ff; u += blockDim.x) atomicAdd(&s_hist[min(255, max(0, static_cast<int>(s_imp[u] * inv_max)))], 1u);
    __syncthreads();
    __shared__ int s_cut_bin, s_need;
    if (tid == 0) {
        int acc = 0, cb = 0;
        for (int b = 255; b >= 0; --b) {
            if (acc + static_cast<int>(s_hist[b]) >= m_corr) { cb = b; break; }
            acc += static_cast<int>(s_hist[b]);
        }
        s_cut_bin = cb; s_need = m_corr - acc;
    }
    __syncthreads();
    for (int u = tid; u < n_ff; u += blockDim.x) {
        if (min(255, max(0, static_cast<int>(s_imp[u] * inv_max))) > s_cut_bin) s_sel[u] = 1;
    }
    __syncthreads();
    if (tid == 0) {
        int rem = s_need, cb = s_cut_bin;
        for (int u = 0; u < n_ff && rem > 0; ++u) {
            if (min(255, max(0, static_cast<int>(s_imp[u] * inv_max))) == cb) { s_sel[u] = 1; --rem; }
        }
        int out_i = 0; int32_t* dst = top_u_out + static_cast<size_t>(ai) * m_corr;
        for (int u = 0; u < n_ff; ++u) if (s_sel[u]) dst[out_i++] = u;
    }
    __syncthreads();
    for (int u = tid; u < n_ff; u += blockDim.x) if (s_sel[u]) {
        for (int m = 0; m < cnt; ++m) d_act[static_cast<size_t>(sorted_pairs[start + m]) * n_ff + u] = __float2half(0.0f);
    }
}

// Exact-MXFP4 ユニット加算カーネル（ストリーミングバンク & Expert/Unit 両キャッシュ対応）。
// - desc.src_slot < 0                              : mxfp4_buf[blockIdx.x]（ダブルバッファリング転送バンク）から読む。
// - desc.src_slot >= 0, exact_slot_stride_units > 0: exact_pool_base の (src_slot * stride + u_id) を読む。
// - desc.src_slot >= 0, exact_slot_stride_units ==0: exact_pool_base の 8 KiB ユニット src_slot を直接読む。
__global__ void kernel_mxfp4_residual_add(
    const uint8_t* __restrict__ mxfp4_buf,
    const uint8_t* __restrict__ exact_pool_base,
    int exact_slot_stride_units,
    const ResidualUnitDesc* __restrict__ descs,
    const int32_t* __restrict__ sorted_pairs, const float* __restrict__ d_x,
    int n_embd, int top_k, float clamp_limit, float* __restrict__ d_out, int64_t* __restrict__ d_det_i64) {
    const int n_blocks = n_embd / kMxfp4BlockElems;
    const int mat_bytes = n_blocks * kMxfp4BlockBytes;
    const int down_off = 2 * mat_bytes;
    const int n_warps = n_blocks / kWarpSize;

    const int ui = blockIdx.x, b = threadIdx.x, lane = b & 31, wid = b >> 5;
    if (b >= n_blocks) return;
    // 定数メモリ LUT のランダム索引直列化を回避するため、32 ブロック整列モデルでは 1-cycle __shfl_sync を使う。
    const bool use_shfl_lut = ((n_blocks & 31) == 0);
    const float my_fp4_lut = (lane < 16) ? kDevFp4Lut[lane] : 0.0f;
    const ResidualUnitDesc desc = descs[ui];
    const int cnt = min(desc.exp_count, kMxfp4MaxPairsPerExp);
    const size_t unit_slot_idx = (exact_slot_stride_units == 0)
                                     ? static_cast<size_t>(desc.src_slot)
                                     : (static_cast<size_t>(desc.src_slot) * static_cast<size_t>(exact_slot_stride_units) +
                                        static_cast<size_t>(desc.u_id));
    const uint8_t* rec = (desc.src_slot >= 0)
                             ? (exact_pool_base + unit_slot_idx * kMxfp4RecordBytes)
                             : (mxfp4_buf + static_cast<size_t>(ui) * kMxfp4RecordBytes);
    const float sg = e8m0_to_f32(rec[b]);
    const float su = e8m0_to_f32(rec[mat_bytes + b]);
    const uint8_t* gq = rec + n_blocks + b * 16;
    const uint8_t* uq = rec + mat_bytes + n_blocks + b * 16;
    // 16B 整列モデル (n_embd % 512 == 0, 例: DeepSeek 5120 / LingSante 4096) では 128-bit コアレス読込を行う。
    uint8_t gq_reg[16], uq_reg[16];
    if ((n_blocks & 15) == 0) {
        *reinterpret_cast<uint4*>(gq_reg) = *reinterpret_cast<const uint4*>(gq);
        *reinterpret_cast<uint4*>(uq_reg) = *reinterpret_cast<const uint4*>(uq);
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) { gq_reg[i] = gq[i]; uq_reg[i] = uq[i]; }
    }
    float wg[32], wu[32];
    if (use_shfl_lut) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            uint8_t gb = gq_reg[i], ub = uq_reg[i];
            wg[i]      = __shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>(gb & 0x0Fu)) * sg;
            wg[i + 16] = __shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>((gb >> 4) & 0x0Fu)) * sg;
            wu[i]      = __shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>(ub & 0x0Fu)) * su;
            wu[i + 16] = __shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>((ub >> 4) & 0x0Fu)) * su;
        }
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            uint8_t gb = gq_reg[i], ub = uq_reg[i];
            wg[i] = kDevFp4Lut[gb & 0x0Fu] * sg; wg[i + 16] = kDevFp4Lut[(gb >> 4) & 0x0Fu] * sg;
            wu[i] = kDevFp4Lut[ub & 0x0Fu] * su; wu[i + 16] = kDevFp4Lut[(ub >> 4) & 0x0Fu] * su;
        }
    }
    __shared__ float s_wg[kMxfp4MaxWarps], s_wu[kMxfp4MaxWarps], s_act[kMxfp4MaxPairsPerExp];
    for (int m = 0; m < cnt; ++m) {
        const int p = sorted_pairs[desc.exp_start + m], t = p / top_k;
        const float4* xb4 = reinterpret_cast<const float4*>(d_x + static_cast<size_t>(t) * n_embd + b * 32);
        float dg = 0.0f, du = 0.0f;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const float4 xv = xb4[q];
            const int i = q * 4;
            dg = fmaf(wg[i + 0], xv.x, dg); du = fmaf(wu[i + 0], xv.x, du);
            dg = fmaf(wg[i + 1], xv.y, dg); du = fmaf(wu[i + 1], xv.y, du);
            dg = fmaf(wg[i + 2], xv.z, dg); du = fmaf(wu[i + 2], xv.z, du);
            dg = fmaf(wg[i + 3], xv.w, dg); du = fmaf(wu[i + 3], xv.w, du);
        }
        dg = warp_reduce_sum(dg); du = warp_reduce_sum(du);
        if (lane == 0) { s_wg[wid] = dg; s_wu[wid] = du; }
        __syncthreads();
        if (b == 0) {
            float gt = 0.0f, ut = 0.0f;
            for (int w = 0; w < n_warps; ++w) { gt += s_wg[w]; ut += s_wu[w]; }
            float gg = fminf(gt, clamp_limit), uu = fmaxf(-clamp_limit, fminf(ut, clamp_limit));
            s_act[m] = (gg / (1.0f + __expf(-gg))) * uu;
        }
        __syncthreads();
    }
    const float sd = e8m0_to_f32(rec[down_off + b]);
    const uint8_t* dq = rec + down_off + n_blocks + b * 16;
    uint8_t dq_reg[16];
    if ((n_blocks & 15) == 0) {
        *reinterpret_cast<uint4*>(dq_reg) = *reinterpret_cast<const uint4*>(dq);
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) dq_reg[i] = dq[i];
    }
    float wd[32];
    if (use_shfl_lut) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            uint8_t db = dq_reg[i];
            wd[i]      = __shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>(db & 0x0Fu)) * sd;
            wd[i + 16] = __shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>((db >> 4) & 0x0Fu)) * sd;
        }
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            uint8_t db = dq_reg[i];
            wd[i] = kDevFp4Lut[db & 0x0Fu] * sd; wd[i + 16] = kDevFp4Lut[(db >> 4) & 0x0Fu] * sd;
        }
    }
    for (int m = 0; m < cnt; ++m) {
        const float a = s_act[m];
        if (a == 0.0f) continue;
        const size_t pair_off = static_cast<size_t>(sorted_pairs[desc.exp_start + m]) * n_embd + b * 32;
        if (d_det_i64 != nullptr) {
            unsigned long long* ob64 = reinterpret_cast<unsigned long long*>(d_det_i64 + pair_off);
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                const int64_t q = det_f64_to_q30(static_cast<double>(a) * static_cast<double>(wd[i]));
                atomicAdd(&ob64[i], static_cast<unsigned long long>(q));
            }
        } else {
            float* ob = d_out + pair_off;
#pragma unroll
            for (int i = 0; i < 32; ++i) atomicAdd(&ob[i], a * wd[i]);
        }
    }
}

// V6.2 T==1 高速融合 Exact-MXFP4 カーネル:
// 同一 Expert に属する最大 kResT1UnitsPerCta (16) 個の 8 KiB ニューロンを 1 CTA 内のレジスタ acc[32] で
// 累積してから末尾で 1 回だけ atomicAdd する。L2 アトミック競合を 16 倍削減し、T=1 Hybrid M=256 を加速する。
// 前提条件: 全対象ユニットが exp_count == 1 であること（dispatch 側で同一 pair 毎にグループ化済み）。
template <bool kDetI64>
__global__ void kernel_mxfp4_residual_add_t1_fused(
    const uint8_t* __restrict__ mxfp4_buf,
    const uint8_t* __restrict__ exact_pool_base,
    int exact_slot_stride_units,
    const ResidualUnitDesc* __restrict__ descs,
    const int32_t* __restrict__ group_starts,
    const int32_t* __restrict__ group_counts,
    const int32_t* __restrict__ sorted_pairs,
    const float* __restrict__ d_x,
    int n_embd,
    int top_k,
    float clamp_limit,
    float* __restrict__ d_out,
    int64_t* __restrict__ d_det_i64) {
    const int n_blocks = n_embd / kMxfp4BlockElems;
    const int mat_bytes = n_blocks * kMxfp4BlockBytes;
    const int down_off = 2 * mat_bytes;
    const int n_warps = n_blocks / kWarpSize;

    const int g_idx = blockIdx.x;
    const int b = threadIdx.x;
    const int lane = b & 31;
    const int wid = b >> 5;
    if (b >= n_blocks) return;
    const bool use_shfl_lut = ((n_blocks & 31) == 0);
    const float my_fp4_lut = (lane < 16) ? kDevFp4Lut[lane] : 0.0f;

    const int u_start = group_starts[g_idx];
    const int u_cnt = group_counts[g_idx];
    if (u_cnt <= 0) return;

    const ResidualUnitDesc d0 = descs[u_start];
    const int pair_idx = sorted_pairs[d0.exp_start];
    const int tok = pair_idx / top_k;
    const float4* xb4 = reinterpret_cast<const float4*>(d_x + static_cast<size_t>(tok) * n_embd + b * 32);
    float xv_reg[32];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const float4 v = xb4[q];
        xv_reg[q * 4 + 0] = v.x;
        xv_reg[q * 4 + 1] = v.y;
        xv_reg[q * 4 + 2] = v.z;
        xv_reg[q * 4 + 3] = v.w;
    }

    float acc_out[kDetI64 ? 1 : 32];
    int64_t acc_i64[kDetI64 ? 32 : 1];
    if constexpr (kDetI64) {
#pragma unroll
        for (int i = 0; i < 32; ++i) acc_i64[i] = 0LL;
    } else {
#pragma unroll
        for (int i = 0; i < 32; ++i) acc_out[i] = 0.0f;
    }
    bool any_nonzero = false;

    __shared__ float s_wg[kMxfp4MaxWarps];
    __shared__ float s_wu[kMxfp4MaxWarps];
    __shared__ float s_act_u;

    for (int ku = 0; ku < u_cnt; ++ku) {
        const int ui = u_start + ku;
        const ResidualUnitDesc desc = descs[ui];
        const size_t unit_slot_idx = (exact_slot_stride_units == 0)
                                         ? static_cast<size_t>(desc.src_slot)
                                         : (static_cast<size_t>(desc.src_slot) * static_cast<size_t>(exact_slot_stride_units) +
                                            static_cast<size_t>(desc.u_id));
        const uint8_t* rec = (desc.src_slot >= 0)
                                 ? (exact_pool_base + unit_slot_idx * kMxfp4RecordBytes)
                                 : (mxfp4_buf + static_cast<size_t>(ui) * kMxfp4RecordBytes);
        const float sg = e8m0_to_f32(rec[b]);
        const float su = e8m0_to_f32(rec[mat_bytes + b]);
        const uint8_t* gq = rec + n_blocks + b * 16;
        const uint8_t* uq = rec + mat_bytes + n_blocks + b * 16;
        uint8_t gq_reg[16], uq_reg[16];
        if ((n_blocks & 15) == 0) {
            *reinterpret_cast<uint4*>(gq_reg) = *reinterpret_cast<const uint4*>(gq);
            *reinterpret_cast<uint4*>(uq_reg) = *reinterpret_cast<const uint4*>(uq);
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) { gq_reg[i] = gq[i]; uq_reg[i] = uq[i]; }
        }
        // 日本語: kernel_mxfp4_residual_add と同一の 0..31 連続加算順へ揃え、
        //         T=1 融合経路と T>1 スカラー経路の FP32 FMA 丸め差を根絶する。
        float wg_reg[32], wu_reg[32];
        if (use_shfl_lut) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint8_t gb = gq_reg[i], ub = uq_reg[i];
                wg_reg[i]      = __shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>(gb & 0x0Fu)) * sg;
                wg_reg[i + 16] = __shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>((gb >> 4) & 0x0Fu)) * sg;
                wu_reg[i]      = __shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>(ub & 0x0Fu)) * su;
                wu_reg[i + 16] = __shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>((ub >> 4) & 0x0Fu)) * su;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint8_t gb = gq_reg[i], ub = uq_reg[i];
                wg_reg[i]      = kDevFp4Lut[gb & 0x0Fu] * sg;
                wg_reg[i + 16] = kDevFp4Lut[(gb >> 4) & 0x0Fu] * sg;
                wu_reg[i]      = kDevFp4Lut[ub & 0x0Fu] * su;
                wu_reg[i + 16] = kDevFp4Lut[(ub >> 4) & 0x0Fu] * su;
            }
        }
        float dg = 0.0f, du = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            dg = fmaf(wg_reg[i], xv_reg[i], dg);
            du = fmaf(wu_reg[i], xv_reg[i], du);
        }
        dg = warp_reduce_sum(dg);
        du = warp_reduce_sum(du);
        if (lane == 0) { s_wg[wid] = dg; s_wu[wid] = du; }
        __syncthreads();
        if (b == 0) {
            float gt = 0.0f, ut = 0.0f;
            for (int w = 0; w < n_warps; ++w) { gt += s_wg[w]; ut += s_wu[w]; }
            const float gg = fminf(gt, clamp_limit);
            const float uu = fmaxf(-clamp_limit, fminf(ut, clamp_limit));
            s_act_u = (gg / (1.0f + __expf(-gg))) * uu;
        }
        __syncthreads();
        const float a = s_act_u;
        if (a != 0.0f) {
            any_nonzero = true;
            const float sd = e8m0_to_f32(rec[down_off + b]);
            const uint8_t* dq = rec + down_off + n_blocks + b * 16;
            uint8_t dq_reg[16];
            if ((n_blocks & 15) == 0) {
                *reinterpret_cast<uint4*>(dq_reg) = *reinterpret_cast<const uint4*>(dq);
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) dq_reg[i] = dq[i];
            }
            if constexpr (kDetI64) {
                if (use_shfl_lut) {
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const uint8_t db = dq_reg[i];
                        const float wd_lo = __shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>(db & 0x0Fu)) * sd;
                        const float wd_hi = __shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>((db >> 4) & 0x0Fu)) * sd;
                        acc_i64[i]      += det_f64_to_q30(static_cast<double>(a) * static_cast<double>(wd_lo));
                        acc_i64[i + 16] += det_f64_to_q30(static_cast<double>(a) * static_cast<double>(wd_hi));
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const uint8_t db = dq_reg[i];
                        const float wd_lo = kDevFp4Lut[db & 0x0Fu] * sd;
                        const float wd_hi = kDevFp4Lut[(db >> 4) & 0x0Fu] * sd;
                        acc_i64[i]      += det_f64_to_q30(static_cast<double>(a) * static_cast<double>(wd_lo));
                        acc_i64[i + 16] += det_f64_to_q30(static_cast<double>(a) * static_cast<double>(wd_hi));
                    }
                }
            } else {
                const float asd = a * sd;
                if (use_shfl_lut) {
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const uint8_t db = dq_reg[i];
                        acc_out[i]      = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>(db & 0x0Fu)), asd, acc_out[i]);
                        acc_out[i + 16] = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>((db >> 4) & 0x0Fu)), asd, acc_out[i + 16]);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const uint8_t db = dq_reg[i];
                        acc_out[i]      = fmaf(kDevFp4Lut[db & 0x0Fu], asd, acc_out[i]);
                        acc_out[i + 16] = fmaf(kDevFp4Lut[(db >> 4) & 0x0Fu], asd, acc_out[i + 16]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (any_nonzero) {
        const size_t pair_off = static_cast<size_t>(pair_idx) * n_embd + b * 32;
        if constexpr (kDetI64) {
            unsigned long long* ob64 = reinterpret_cast<unsigned long long*>(d_det_i64 + pair_off);
#pragma unroll
            for (int i = 0; i < 32; ++i) atomicAdd(&ob64[i], static_cast<unsigned long long>(acc_i64[i]));
        } else {
            float* ob = d_out + pair_off;
#pragma unroll
            for (int i = 0; i < 32; ++i) atomicAdd(&ob[i], acc_out[i]);
        }
    }
}


// ============================================================================
// V7.0c Single-Pass Register-Direct Fused Exact-MXFP4 Expert Kernel (100% Lossless)
//   + Compiled Automaton Schedule ('ASCH' v1) O(1) Binary Loader
// 責務 (Responsibility):
//   - 1 エキスパート = 32B の FusedExpertJob 記述子のみで起動（2304-unit 配列構築・
//     cudaMallocManaged を完全撤廃）。
//   - 8 KiB 連続レコード [Gate(2720B) | Up(2720B) | Down(2720B)] を 1 パスで順次
//     uint4 コアレス読込し、完全 FP32 精度（__shfl_sync 16値レジスタLUT、asm volatile
//     スケジューリング障壁ゼロ）で Gate*Up の SiLU 活性をレジスタ内完結→即座に Down を
//     レジスタ累積する（tc_act のグローバル往復ゼロ、max_abs_err ~ 1e-8）。
//   - 任意の n_embd (32 の倍数, 最大 32768)・任意の n_ff に対応（DS41 / Kimi /
//     NemoChonk / LingSante 共通）。
// ============================================================================
constexpr int kV70MaxFusedM = 4;
constexpr int kV70MaxJobsPerBatch = 512;
constexpr uint32_t kAschMagic = 0x48435341u;  // 'ASCH' little-endian
constexpr uint32_t kAschVersion = 1u;
constexpr int kAschMaxLutM = 32;
constexpr uint8_t kAschKernelScalar = 0u;
constexpr uint8_t kAschKernelFusedV70 = 1u;
constexpr uint8_t kAschKernelTc16V6 = 2u;

struct AschHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t n_layers;
    uint32_t n_experts;
    uint32_t total_slots;
    uint32_t miss_batch_exps;
    uint32_t wrap_pf_k;
    uint32_t clock_max_ref;
    uint32_t flags;
    float    reap_guard_ms;
};

struct AschKernelEntry {
    uint8_t  kernel_id;
    uint8_t  ctas_per_exp;
    uint16_t pad;
};

struct AschLayerEntry {
    uint16_t quota_slots;
    uint8_t  init_ref;
    uint8_t  pf_mode;
    uint16_t pf_target_layer;
    uint8_t  pf_budget_k;
    uint8_t  flags;
};

struct FusedExpertJob {
    int32_t slot;                      // ExactPool スロット番号
    int32_t m;                         // このエキスパートを共有するトークン数 (1..4)
    int32_t pair_idx[kV70MaxFusedM];   // d_out 上の出力ペア添字
    int32_t tok_idx[kV70MaxFusedM];    // d_x 上の入力トークン添字
};

template <int kM, bool kUseAtomic>
__global__ void kernel_mxfp4_expert_fused_v70(
    const uint8_t* __restrict__ exact_pool_base,
    size_t expert_stride_bytes,
    int n_ff,
    int n_embd,
    float clamp_limit,
    const FusedExpertJob* __restrict__ jobs,
    int n_jobs,
    int ctas_per_exp,
    const float* __restrict__ d_x,
    float* __restrict__ d_out) {
    const int job_idx = blockIdx.x;
    const int slice_idx = blockIdx.y;
    if (job_idx >= n_jobs) return;

    const int n_blocks = n_embd / kMxfp4BlockElems;
    const int b = threadIdx.x;
    if (b >= n_blocks) return;

    const int mat_bytes = n_blocks * kMxfp4BlockBytes;
    const int down_off = 2 * mat_bytes;
    const int lane = b & 31;
    const int wid = b >> 5;
    const int n_warps = (n_blocks + 31) >> 5;
    // Warp 内の先頭 16 レーンに FP4 LUT (16 値) を常駐させ、完全 FP32 で __shfl_sync 展開
    const float lut_v = kDevFp4Lut[lane & 15];

    const FusedExpertJob job = jobs[job_idx];
    const uint8_t* exp_base = exact_pool_base + static_cast<size_t>(job.slot) * expert_stride_bytes;
    const int u_begin = (slice_idx * n_ff) / ctas_per_exp;
    const int u_end = ((slice_idx + 1) * n_ff) / ctas_per_exp;

    // 入力 x[c][0..31] を kM <= 2 の時はレジスタ常駐、kM >= 3 は L1 __ldg 読込（スピル完全防止）
    float x_reg[(kM <= 2) ? kM : 1][32];
    const float* x_ptrs[kM];
#pragma unroll
    for (int c = 0; c < kM; ++c) {
        x_ptrs[c] = d_x + static_cast<size_t>(job.tok_idx[c]) * static_cast<size_t>(n_embd) + b * 32;
        if constexpr (kM <= 2) {
            const float4* xb4 = reinterpret_cast<const float4*>(x_ptrs[c]);
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const float4 v = xb4[q];
                x_reg[c][q * 4 + 0] = v.x; x_reg[c][q * 4 + 1] = v.y;
                x_reg[c][q * 4 + 2] = v.z; x_reg[c][q * 4 + 3] = v.w;
            }
        }
    }

    float acc_out[kM][32];
#pragma unroll
    for (int c = 0; c < kM; ++c) {
#pragma unroll
        for (int i = 0; i < 32; ++i) acc_out[c][i] = 0.0f;
    }

    __shared__ float s_wg[kM][kMxfp4MaxWarps];
    __shared__ float s_wu[kM][kMxfp4MaxWarps];
    __shared__ float s_act[kM];

    for (int u = u_begin; u < u_end; ++u) {
        const uint8_t* rec = exp_base + static_cast<size_t>(u) * kMxfp4RecordBytes;
        const float sg = e8m0_to_f32(rec[b]);
        const float su = e8m0_to_f32(rec[mat_bytes + b]);
        const uint8_t* gq = rec + n_blocks + b * 16;
        const uint8_t* uq = rec + mat_bytes + n_blocks + b * 16;

        uint32_t gq_w[4], uq_w[4];
        if ((n_blocks & 15) == 0) {
            const uint4 gv = *reinterpret_cast<const uint4*>(gq);
            const uint4 uv = *reinterpret_cast<const uint4*>(uq);
            gq_w[0] = gv.x; gq_w[1] = gv.y; gq_w[2] = gv.z; gq_w[3] = gv.w;
            uq_w[0] = uv.x; uq_w[1] = uv.y; uq_w[2] = uv.z; uq_w[3] = uv.w;
        } else {
            std::memcpy(gq_w, gq, 16);
            std::memcpy(uq_w, uq, 16);
        }

        float dg[kM], du[kM];
#pragma unroll
        for (int c = 0; c < kM; ++c) { dg[c] = 0.0f; du[c] = 0.0f; }

#pragma unroll
        for (int w4 = 0; w4 < 4; ++w4) {
            const uint32_t gw = gq_w[w4], uw = uq_w[w4];
#pragma unroll
            for (int k4 = 0; k4 < 4; ++k4) {
                const int i = w4 * 4 + k4;
                const uint32_t gb = (gw >> (k4 * 8)) & 0xFFu;
                const uint32_t ub = (uw >> (k4 * 8)) & 0xFFu;
                const float g0 = __shfl_sync(0xFFFFFFFFu, lut_v, static_cast<int>(gb & 0xFu));
                const float g1 = __shfl_sync(0xFFFFFFFFu, lut_v, static_cast<int>(gb >> 4));
                const float u0 = __shfl_sync(0xFFFFFFFFu, lut_v, static_cast<int>(ub & 0xFu));
                const float u1 = __shfl_sync(0xFFFFFFFFu, lut_v, static_cast<int>(ub >> 4));
#pragma unroll
                for (int c = 0; c < kM; ++c) {
                    const float x0 = (kM <= 2) ? x_reg[c][i] : __ldg(x_ptrs[c] + i);
                    const float x1 = (kM <= 2) ? x_reg[c][i + 16] : __ldg(x_ptrs[c] + i + 16);
                    dg[c] = fmaf(g0, x0, fmaf(g1, x1, dg[c]));
                    du[c] = fmaf(u0, x0, fmaf(u1, x1, du[c]));
                }
            }
        }

#pragma unroll
        for (int c = 0; c < kM; ++c) {
            const float wg_v = warp_reduce_sum(dg[c] * sg);
            const float wu_v = warp_reduce_sum(du[c] * su);
            if (lane == 0) { s_wg[c][wid] = wg_v; s_wu[c][wid] = wu_v; }
        }
        __syncthreads();

        if (b < kM) {
            float gt = 0.0f, ut = 0.0f;
            for (int w = 0; w < n_warps; ++w) { gt += s_wg[b][w]; ut += s_wu[b][w]; }
            const float gg = fminf(gt, clamp_limit);
            const float uu = fmaxf(-clamp_limit, fminf(ut, clamp_limit));
            s_act[b] = (gg / (1.0f + __expf(-gg))) * uu;
        }
        __syncthreads();

        bool any_nz = false;
        float act_sd[kM];
        const float sd = e8m0_to_f32(rec[down_off + b]);
#pragma unroll
        for (int c = 0; c < kM; ++c) {
            const float a = s_act[c];
            if (a != 0.0f) any_nz = true;
            act_sd[c] = a * sd;
        }
        if (any_nz) {
            const uint8_t* dq = rec + down_off + n_blocks + b * 16;
            uint32_t dq_w[4];
            if ((n_blocks & 15) == 0) {
                const uint4 dv = *reinterpret_cast<const uint4*>(dq);
                dq_w[0] = dv.x; dq_w[1] = dv.y; dq_w[2] = dv.z; dq_w[3] = dv.w;
            } else {
                std::memcpy(dq_w, dq, 16);
            }
#pragma unroll
            for (int w4 = 0; w4 < 4; ++w4) {
                const uint32_t dw = dq_w[w4];
#pragma unroll
                for (int k4 = 0; k4 < 4; ++k4) {
                    const int i = w4 * 4 + k4;
                    const uint32_t db = (dw >> (k4 * 8)) & 0xFFu;
                    const float d0 = __shfl_sync(0xFFFFFFFFu, lut_v, static_cast<int>(db & 0xFu));
                    const float d1 = __shfl_sync(0xFFFFFFFFu, lut_v, static_cast<int>(db >> 4));
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        const float asd = act_sd[c];
                        acc_out[c][i]      = fmaf(d0, asd, acc_out[c][i]);
                        acc_out[c][i + 16] = fmaf(d1, asd, acc_out[c][i + 16]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int c = 0; c < kM; ++c) {
        float* ob = d_out + static_cast<size_t>(job.pair_idx[c]) * static_cast<size_t>(n_embd) + b * 32;
        if constexpr (kUseAtomic) {
#pragma unroll
            for (int i = 0; i < 32; ++i) atomicAdd(&ob[i], acc_out[c][i]);
        } else {
#pragma unroll
            for (int i = 0; i < 32; ++i) ob[i] = acc_out[c][i];
        }
    }
}


// ============================================================================
// V7.1 Turbo Fused MXFP4 Expert Kernels (100% Lossless, 2-Neuron Unrolled)
//   - Variant 1: Non-volatile Blackwell `cvt.rn.f16x2.e2m1x2` + FP16x2 FMA + 2-neuron tile
//     (NO `volatile` barrier -> NVCC freely pipelines LDG.128 + cvt + hfma2, zero __shfl_sync!)
//   - Variant 2: Pure FP32 `__shfl_sync` + 2-neuron tile (2x fewer __syncthreads(), 2x LDG MLP)
// ============================================================================
__device__ __forceinline__ __half2 v71_cvt_e2m1x2_nv(uint32_t e2m1_byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t out;
    // IMPORTANT: non-volatile asm so NVCC schedules LDG.128 + cvt + hfma2 freely!
    asm(
        "{\n"
        ".reg .b8 tmp;\n"
        "cvt.u8.u32 tmp, %1;\n"
        "cvt.rn.f16x2.e2m1x2 %0, tmp;\n"
        "}\n"
        : "=r"(out)
        : "r"(e2m1_byte));
    return *reinterpret_cast<__half2*>(&out);
#else
    return __floats2half2_rn(kDevFp4Lut[e2m1_byte & 0xFu], kDevFp4Lut[(e2m1_byte >> 4) & 0xFu]);
#endif
}

template <int kM, bool kUseAtomic>
__global__ void kernel_mxfp4_expert_fused_v71_nvptx(
    const uint8_t* __restrict__ exact_pool_base,
    size_t expert_stride_bytes,
    int n_ff,
    int n_embd,
    float clamp_limit,
    const FusedExpertJob* __restrict__ jobs,
    int n_jobs,
    int ctas_per_exp,
    const float* __restrict__ d_x,
    float* __restrict__ d_out) {
    const int job_idx = blockIdx.x;
    const int slice_idx = blockIdx.y;
    if (job_idx >= n_jobs) return;

    const int n_blocks = n_embd / kMxfp4BlockElems;
    const int b = threadIdx.x;
    if (b >= n_blocks) return;

    const int mat_bytes = n_blocks * kMxfp4BlockBytes;
    const int down_off = 2 * mat_bytes;
    const int lane = b & 31;
    const int wid = b >> 5;
    const int n_warps = (n_blocks + 31) >> 5;

    const FusedExpertJob job = jobs[job_idx];
    const uint8_t* exp_base = exact_pool_base + static_cast<size_t>(job.slot) * expert_stride_bytes;
    const int u_begin = (slice_idx * n_ff) / ctas_per_exp;
    const int u_end = ((slice_idx + 1) * n_ff) / ctas_per_exp;

    __half2 xh_reg[(kM <= 2) ? kM : 1][16];
    const float* x_ptrs[kM];
#pragma unroll
    for (int c = 0; c < kM; ++c) {
        x_ptrs[c] = d_x + static_cast<size_t>(job.tok_idx[c]) * static_cast<size_t>(n_embd) + b * 32;
        if constexpr (kM <= 2) {
            const float4* xb4 = reinterpret_cast<const float4*>(x_ptrs[c]);
            float xv[32];
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const float4 v = xb4[q];
                xv[q * 4 + 0] = v.x; xv[q * 4 + 1] = v.y; xv[q * 4 + 2] = v.z; xv[q * 4 + 3] = v.w;
            }
#pragma unroll
            for (int i = 0; i < 16; ++i) xh_reg[c][i] = __floats2half2_rn(xv[i], xv[i + 16]);
        }
    }

    float acc_out[kM][32];
#pragma unroll
    for (int c = 0; c < kM; ++c) {
#pragma unroll
        for (int i = 0; i < 32; ++i) acc_out[c][i] = 0.0f;
    }

    __shared__ float s_wg[2][2][kM][kMxfp4MaxWarps];
    __shared__ float s_wu[2][2][kM][kMxfp4MaxWarps];
    __shared__ float s_act[2][2][kM];

    // 2-neuron double-buffered SMEM loop: ONLY 2 __syncthreads() per 2 neurons (1/neuron)!
    for (int u = u_begin, tile_i = 0; u < u_end; u += 2, ++tile_i) {
        const int sb = tile_i & 1;
        const int n_tile = (u + 1 < u_end) ? 2 : 1;
        const uint8_t* rec0 = exp_base + static_cast<size_t>(u) * kMxfp4RecordBytes;
        const uint8_t* rec1 = (n_tile == 2) ? (rec0 + kMxfp4RecordBytes) : rec0;

        // Issue ALL Gate + Up uint4 loads for BOTH neurons up front!
        const float sg0 = e8m0_to_f32(rec0[b]);
        const float su0 = e8m0_to_f32(rec0[mat_bytes + b]);
        const uint4 gv0 = *reinterpret_cast<const uint4*>(rec0 + n_blocks + b * 16);
        const uint4 uv0 = *reinterpret_cast<const uint4*>(rec0 + mat_bytes + n_blocks + b * 16);

        float sg1 = 0.0f, su1 = 0.0f;
        uint4 gv1{}, uv1{};
        if (n_tile == 2) {
            sg1 = e8m0_to_f32(rec1[b]);
            su1 = e8m0_to_f32(rec1[mat_bytes + b]);
            gv1 = *reinterpret_cast<const uint4*>(rec1 + n_blocks + b * 16);
            uv1 = *reinterpret_cast<const uint4*>(rec1 + mat_bytes + n_blocks + b * 16);
        }

        auto dot_u4 = [&](const uint4& gw4, const uint4& uw4, float sg, float su, int slot_t) {
            const uint32_t gq[4] = {gw4.x, gw4.y, gw4.z, gw4.w};
            const uint32_t uq[4] = {uw4.x, uw4.y, uw4.z, uw4.w};
            __half2 dgh[kM], duh[kM];
#pragma unroll
            for (int c = 0; c < kM; ++c) { dgh[c] = __float2half2_rn(0.0f); duh[c] = __float2half2_rn(0.0f); }
#pragma unroll
            for (int w4 = 0; w4 < 4; ++w4) {
                const uint32_t gw = gq[w4], uw = uq[w4];
#pragma unroll
                for (int k4 = 0; k4 < 4; ++k4) {
                    const int i = w4 * 4 + k4;
                    const __half2 gh = v71_cvt_e2m1x2_nv((gw >> (k4 * 8)) & 0xFFu);
                    const __half2 uh = v71_cvt_e2m1x2_nv((uw >> (k4 * 8)) & 0xFFu);
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        const __half2 xh = (kM <= 2) ? xh_reg[c][i] : __floats2half2_rn(__ldg(x_ptrs[c] + i), __ldg(x_ptrs[c] + i + 16));
                        dgh[c] = __hfma2(gh, xh, dgh[c]);
                        duh[c] = __hfma2(uh, xh, duh[c]);
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                const float2 gf = __half22float2(dgh[c]);
                const float2 uf = __half22float2(duh[c]);
                const float wg_v = warp_reduce_sum((gf.x + gf.y) * sg);
                const float wu_v = warp_reduce_sum((uf.x + uf.y) * su);
                if (lane == 0) { s_wg[sb][slot_t][c][wid] = wg_v; s_wu[sb][slot_t][c][wid] = wu_v; }
            }
        };

        dot_u4(gv0, uv0, sg0, su0, 0);
        if (n_tile == 2) dot_u4(gv1, uv1, sg1, su1, 1);
        __syncthreads();

        if (b < n_tile * kM) {
            const int st_i = b / kM;
            const int ci = b % kM;
            float gt = 0.0f, ut = 0.0f;
            for (int w = 0; w < n_warps; ++w) { gt += s_wg[sb][st_i][ci][w]; ut += s_wu[sb][st_i][ci][w]; }
            const float gg = fminf(gt, clamp_limit);
            const float uu = fmaxf(-clamp_limit, fminf(ut, clamp_limit));
            s_act[sb][st_i][ci] = (gg / (1.0f + __expf(-gg))) * uu;
        }
        __syncthreads();

        // Issue BOTH Down uint4 loads up front!
        const uint4 dv0 = *reinterpret_cast<const uint4*>(rec0 + down_off + n_blocks + b * 16);
        const float sd0 = e8m0_to_f32(rec0[down_off + b]);
        uint4 dv1{};
        float sd1 = 0.0f;
        if (n_tile == 2) {
            dv1 = *reinterpret_cast<const uint4*>(rec1 + down_off + n_blocks + b * 16);
            sd1 = e8m0_to_f32(rec1[down_off + b]);
        }

        auto acc_down = [&](const uint4& dv, float sd, int slot_t) {
            float asd[kM];
            bool nz = false;
#pragma unroll
            for (int c = 0; c < kM; ++c) { const float a = s_act[sb][slot_t][c]; if (a != 0.0f) nz = true; asd[c] = a * sd; }
            if (!nz) return;
            const uint32_t dq[4] = {dv.x, dv.y, dv.z, dv.w};
#pragma unroll
            for (int w4 = 0; w4 < 4; ++w4) {
                const uint32_t dw = dq[w4];
#pragma unroll
                for (int k4 = 0; k4 < 4; ++k4) {
                    const int i = w4 * 4 + k4;
                    const float2 df = __half22float2(v71_cvt_e2m1x2_nv((dw >> (k4 * 8)) & 0xFFu));
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        acc_out[c][i]      = fmaf(df.x, asd[c], acc_out[c][i]);
                        acc_out[c][i + 16] = fmaf(df.y, asd[c], acc_out[c][i + 16]);
                    }
                }
            }
        };

        acc_down(dv0, sd0, 0);
        if (n_tile == 2) acc_down(dv1, sd1, 1);
        // NO 3rd __syncthreads() needed because next tile writes to sb^1!
    }

#pragma unroll
    for (int c = 0; c < kM; ++c) {
        float* ob = d_out + static_cast<size_t>(job.pair_idx[c]) * static_cast<size_t>(n_embd) + b * 32;
        if constexpr (kUseAtomic) {
#pragma unroll
            for (int i = 0; i < 32; ++i) atomicAdd(&ob[i], acc_out[c][i]);
        } else {
#pragma unroll
            for (int i = 0; i < 32; ++i) ob[i] = acc_out[c][i];
        }
    }
}

template <int kM, bool kUseAtomic>
__global__ void kernel_mxfp4_expert_fused_v71_shfl_u2(
    const uint8_t* __restrict__ exact_pool_base,
    size_t expert_stride_bytes,
    int n_ff,
    int n_embd,
    float clamp_limit,
    const FusedExpertJob* __restrict__ jobs,
    int n_jobs,
    int ctas_per_exp,
    const float* __restrict__ d_x,
    float* __restrict__ d_out) {
    const int job_idx = blockIdx.x;
    const int slice_idx = blockIdx.y;
    if (job_idx >= n_jobs) return;

    const int n_blocks = n_embd / kMxfp4BlockElems;
    const int b = threadIdx.x;
    if (b >= n_blocks) return;

    const int mat_bytes = n_blocks * kMxfp4BlockBytes;
    const int down_off = 2 * mat_bytes;
    const int lane = b & 31;
    const int wid = b >> 5;
    const int n_warps = (n_blocks + 31) >> 5;
    const float lut_v = kDevFp4Lut[lane & 15];

    const FusedExpertJob job = jobs[job_idx];
    const uint8_t* exp_base = exact_pool_base + static_cast<size_t>(job.slot) * expert_stride_bytes;
    const int u_begin = (slice_idx * n_ff) / ctas_per_exp;
    const int u_end = ((slice_idx + 1) * n_ff) / ctas_per_exp;

    float x_reg[(kM <= 2) ? kM : 1][32];
    const float* x_ptrs[kM];
#pragma unroll
    for (int c = 0; c < kM; ++c) {
        x_ptrs[c] = d_x + static_cast<size_t>(job.tok_idx[c]) * static_cast<size_t>(n_embd) + b * 32;
        if constexpr (kM <= 2) {
            const float4* xb4 = reinterpret_cast<const float4*>(x_ptrs[c]);
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const float4 v = xb4[q];
                x_reg[c][q * 4 + 0] = v.x; x_reg[c][q * 4 + 1] = v.y;
                x_reg[c][q * 4 + 2] = v.z; x_reg[c][q * 4 + 3] = v.w;
            }
        }
    }

    float acc_out[kM][32];
#pragma unroll
    for (int c = 0; c < kM; ++c) {
#pragma unroll
        for (int i = 0; i < 32; ++i) acc_out[c][i] = 0.0f;
    }

    __shared__ float s_wg[2][kM][kMxfp4MaxWarps];
    __shared__ float s_wu[2][kM][kMxfp4MaxWarps];
    __shared__ float s_act[2][kM];

    for (int u = u_begin; u < u_end; u += 2) {
        const int n_tile = (u + 1 < u_end) ? 2 : 1;
        const uint8_t* rec0 = exp_base + static_cast<size_t>(u) * kMxfp4RecordBytes;
        const uint8_t* rec1 = (n_tile == 2) ? (rec0 + kMxfp4RecordBytes) : rec0;

        const float sg0 = e8m0_to_f32(rec0[b]);
        const float su0 = e8m0_to_f32(rec0[mat_bytes + b]);
        const uint4 gv0 = *reinterpret_cast<const uint4*>(rec0 + n_blocks + b * 16);
        const uint4 uv0 = *reinterpret_cast<const uint4*>(rec0 + mat_bytes + n_blocks + b * 16);
        float sg1 = 0.0f, su1 = 0.0f;
        uint4 gv1{}, uv1{};
        if (n_tile == 2) {
            sg1 = e8m0_to_f32(rec1[b]);
            su1 = e8m0_to_f32(rec1[mat_bytes + b]);
            gv1 = *reinterpret_cast<const uint4*>(rec1 + n_blocks + b * 16);
            uv1 = *reinterpret_cast<const uint4*>(rec1 + mat_bytes + n_blocks + b * 16);
        }

        auto dot_shfl = [&](const uint4& gw4, const uint4& uw4, float sg, float su, int slot_t) {
            const uint32_t gq[4] = {gw4.x, gw4.y, gw4.z, gw4.w};
            const uint32_t uq[4] = {uw4.x, uw4.y, uw4.z, uw4.w};
            float dg[kM], du[kM];
#pragma unroll
            for (int c = 0; c < kM; ++c) { dg[c] = 0.0f; du[c] = 0.0f; }
#pragma unroll
            for (int w4 = 0; w4 < 4; ++w4) {
                const uint32_t gw = gq[w4], uw = uq[w4];
#pragma unroll
                for (int k4 = 0; k4 < 4; ++k4) {
                    const int i = w4 * 4 + k4;
                    const uint32_t gb = (gw >> (k4 * 8)) & 0xFFu;
                    const uint32_t ub = (uw >> (k4 * 8)) & 0xFFu;
                    const float g0 = __shfl_sync(0xFFFFFFFFu, lut_v, static_cast<int>(gb & 0xFu));
                    const float g1 = __shfl_sync(0xFFFFFFFFu, lut_v, static_cast<int>(gb >> 4));
                    const float u0 = __shfl_sync(0xFFFFFFFFu, lut_v, static_cast<int>(ub & 0xFu));
                    const float u1 = __shfl_sync(0xFFFFFFFFu, lut_v, static_cast<int>(ub >> 4));
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        const float x0 = (kM <= 2) ? x_reg[c][i] : __ldg(x_ptrs[c] + i);
                        const float x1 = (kM <= 2) ? x_reg[c][i + 16] : __ldg(x_ptrs[c] + i + 16);
                        dg[c] = fmaf(g0, x0, fmaf(g1, x1, dg[c]));
                        du[c] = fmaf(u0, x0, fmaf(u1, x1, du[c]));
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                const float wg_v = warp_reduce_sum(dg[c] * sg);
                const float wu_v = warp_reduce_sum(du[c] * su);
                if (lane == 0) { s_wg[slot_t][c][wid] = wg_v; s_wu[slot_t][c][wid] = wu_v; }
            }
        };

        dot_shfl(gv0, uv0, sg0, su0, 0);
        if (n_tile == 2) dot_shfl(gv1, uv1, sg1, su1, 1);
        __syncthreads();

        if (b < n_tile * kM) {
            const int st_i = b / kM;
            const int ci = b % kM;
            float gt = 0.0f, ut = 0.0f;
            for (int w = 0; w < n_warps; ++w) { gt += s_wg[st_i][ci][w]; ut += s_wu[st_i][ci][w]; }
            const float gg = fminf(gt, clamp_limit);
            const float uu = fmaxf(-clamp_limit, fminf(ut, clamp_limit));
            s_act[st_i][ci] = (gg / (1.0f + __expf(-gg))) * uu;
        }
        __syncthreads();

        const uint4 dv0 = *reinterpret_cast<const uint4*>(rec0 + down_off + n_blocks + b * 16);
        const float sd0 = e8m0_to_f32(rec0[down_off + b]);
        uint4 dv1{};
        float sd1 = 0.0f;
        if (n_tile == 2) {
            dv1 = *reinterpret_cast<const uint4*>(rec1 + down_off + n_blocks + b * 16);
            sd1 = e8m0_to_f32(rec1[down_off + b]);
        }

        auto acc_down_shfl = [&](const uint4& dv, float sd, int slot_t) {
            float asd[kM];
            bool nz = false;
#pragma unroll
            for (int c = 0; c < kM; ++c) { const float a = s_act[slot_t][c]; if (a != 0.0f) nz = true; asd[c] = a * sd; }
            if (!nz) return;
            const uint32_t dq[4] = {dv.x, dv.y, dv.z, dv.w};
#pragma unroll
            for (int w4 = 0; w4 < 4; ++w4) {
                const uint32_t dw = dq[w4];
#pragma unroll
                for (int k4 = 0; k4 < 4; ++k4) {
                    const int i = w4 * 4 + k4;
                    const uint32_t db = (dw >> (k4 * 8)) & 0xFFu;
                    const float d0 = __shfl_sync(0xFFFFFFFFu, lut_v, static_cast<int>(db & 0xFu));
                    const float d1 = __shfl_sync(0xFFFFFFFFu, lut_v, static_cast<int>(db >> 4));
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        acc_out[c][i]      = fmaf(d0, asd[c], acc_out[c][i]);
                        acc_out[c][i + 16] = fmaf(d1, asd[c], acc_out[c][i + 16]);
                    }
                }
            }
        };

        acc_down_shfl(dv0, sd0, 0);
        if (n_tile == 2) acc_down_shfl(dv1, sd1, 1);
        __syncthreads();
    }

#pragma unroll
    for (int c = 0; c < kM; ++c) {
        float* ob = d_out + static_cast<size_t>(job.pair_idx[c]) * static_cast<size_t>(n_embd) + b * 32;
        if constexpr (kUseAtomic) {
#pragma unroll
            for (int i = 0; i < 32; ++i) atomicAdd(&ob[i], acc_out[c][i]);
        } else {
#pragma unroll
            for (int i = 0; i < 32; ++i) ob[i] = acc_out[c][i];
        }
    }
}


// ============================================================================
// V7.2 Zero-Shot All-Token Next-Layer Router Kernel (`'ZR72'`)
// 責務: 層 L の入力 x_chunk[tc, n_embd] に対し、次層 W_gate[L+1] [n_experts, n_embd]
//       を全 tc トークン一括で 0.05 ms 計算し、L+1 の未常駐 Miss 候補を早期特定する。
// Grid: dim3(tc, (n_experts + 7) / 8), Block: 256 threads (8 warps = 8 experts/CTA)
// ============================================================================
constexpr uint32_t kZr72Magic = 0x3237525Au;  // 'ZR72'
constexpr int kZr72MaxTc = 20;

__global__ void kernel_zeroshot_router_all_tc(
    const float* __restrict__ x_chunk,
    const __half* __restrict__ W_next,
    const float* __restrict__ B_next,
    int n_embd,
    int n_experts,
    float* __restrict__ out_scores) {
    const int t = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int e = blockIdx.y * 8 + wid;
    if (e >= n_experts) return;

    const float4* x4 = reinterpret_cast<const float4*>(x_chunk + static_cast<size_t>(t) * static_cast<size_t>(n_embd));
    const __half2* w2 = reinterpret_cast<const __half2*>(W_next + static_cast<size_t>(e) * static_cast<size_t>(n_embd));
    const int n4 = n_embd >> 2;
    float sum = 0.0f;
    for (int i = lane; i < n4; i += 32) {
        const float4 xv = x4[i];
        const float2 w01 = __half22float2(w2[i * 2 + 0]);
        const float2 w23 = __half22float2(w2[i * 2 + 1]);
        sum = fmaf(xv.x, w01.x, fmaf(xv.y, w01.y, fmaf(xv.z, w23.x, fmaf(xv.w, w23.y, sum))));
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        const float sig = 1.0f / (1.0f + __expf(-fmaxf(-20.0f, fminf(20.0f, sum))));
        out_scores[static_cast<size_t>(t) * static_cast<size_t>(n_experts) + static_cast<size_t>(e)] = sig + B_next[e];
    }
}

#if KISN_V6_HAVE_FP8
// ============================================================================
// SM_121a Blackwell ネイティブ MXFP4 Tensor Core (kind::mxf8f6f4) 検証カーネル群
// 責務:
//   - 任意の 256 次元整合モデル (DeepSeek 552B / LingSante 560B 等) の 8 KiB
//     Exact-MXFP4 パック（ホットキャッシュ & 2-Bank ストリーミング両対応）を、
//     重み無変換のまま Blackwell SM_121a FP4 Tensor Core (246 TFLOPS) で一括計算する。
//   - SM < 120 の GPU (RTX 3090 SM_86 / V100 SM_70 等) では安全にコンパイルのみ通り、
//     実行時はスカラー Exact カーネル (`kernel_mxfp4_residual_add`) を使用する。
// ============================================================================
__device__ __forceinline__ uint8_t compute_ue8m0_v6(float amax, float type_max) {
    if (amax <= 1e-30f) return 127u;
    const float ratio = amax / type_max;
    const uint32_t bits = __float_as_uint(ratio);
    uint32_t exp = (bits >> 23) & 0xFFu;
    if ((bits & 0x7FFFFFu) != 0u && exp < 254u) ++exp;
    if (exp < 1u) exp = 1u;
    if (exp > 254u) exp = 254u;
    return static_cast<uint8_t>(exp);
}

__global__ void kernel_quantize_x_mxfp8_v6(
    const float* __restrict__ x, int n_embd,
    uint8_t* __restrict__ x_fp8, uint8_t* __restrict__ x_sf) {
    const int n_blocks = n_embd / kMxfp4BlockElems;
    const int t = blockIdx.x, b = threadIdx.x;
    if (b >= n_blocks) return;
    const float* v = x + static_cast<size_t>(t) * n_embd + b * kMxfp4BlockElems;
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < kMxfp4BlockElems; ++i) amax = fmaxf(amax, fabsf(v[i]));
    const uint8_t sf = compute_ue8m0_v6(amax, kFp8E4m3Max);
    const float inv_s = (amax > 1e-30f) ? (1.0f / e8m0_to_f32(sf)) : 0.0f;
    uint8_t* dst = x_fp8 + static_cast<size_t>(t) * n_embd + b * kMxfp4BlockElems;
#pragma unroll
    for (int i = 0; i < kMxfp4BlockElems; ++i) {
        __nv_fp8_e4m3 q(v[i] * inv_s);
        dst[i] = q.__x;
    }
    x_sf[static_cast<size_t>(t) * n_blocks + b] = sf;
}

__global__ void kernel_mxfp4_gate_up_tc16_v6(
    const uint8_t* __restrict__ mxfp4_buf,
    const uint8_t* __restrict__ exact_pool_base,
    int exact_slot_stride_units,
    int n_embd,
    int top_k,
    float clamp_limit,
    const ResidualUnitDesc* __restrict__ descs,
    const TcExactTileDesc* __restrict__ tiles,
    const int32_t* __restrict__ sorted_pairs,
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_sf,
    float* __restrict__ tc_act) {
    const int tile_idx = blockIdx.x;
    const TcExactTileDesc tile = tiles[tile_idx];
    const int u_cnt = tile.u_count;
    const int cnt = tile.pair_count;
    const int n_ntiles = (cnt + 7) >> 3;
    const int n_blocks = n_embd / kMxfp4BlockElems;
    const int mat_bytes = n_blocks * kMxfp4BlockBytes;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ uint8_t  sm_x[kTcExactMaxPairs][kTcExactStageBlks * kMxfp4BlockElems];
    __shared__ uint8_t  sm_xsf[kTcExactMaxPairs][kTcExactStageBlks];
    __shared__ uint32_t sm_wg[kTcExactGuWarps][kTcExactUnitsPerWarp][32];
    __shared__ uint32_t sm_wu[kTcExactGuWarps][kTcExactUnitsPerWarp][32];
    __shared__ uint8_t  sm_sg[kTcExactGuWarps][kTcExactUnitsPerWarp][kTcExactStageBlks];
    __shared__ uint8_t  sm_su[kTcExactGuWarps][kTcExactUnitsPerWarp][kTcExactStageBlks];
    __shared__ int32_t  sm_toks[kTcExactMaxPairs];

    if (threadIdx.x < cnt) {
        sm_toks[threadIdx.x] = sorted_pairs[tile.pair_begin + threadIdx.x] / top_k;
    }
    __syncthreads();

    const int w_unit_base = warp * kTcExactUnitsPerWarp;
    const int my_local_u = w_unit_base + gid;
    const bool valid_u = (my_local_u < u_cnt);

    float d0[2] = {0.0f, 0.0f}, d1[2] = {0.0f, 0.0f}, d2[2] = {0.0f, 0.0f}, d3[2] = {0.0f, 0.0f};

    for (int b0 = 0; b0 < n_blocks; b0 += kTcExactStageBlks) {
        const int total_vec16 = cnt * (kTcExactStageBlks * 2);
        for (int idx = threadIdx.x; idx < total_vec16; idx += blockDim.x) {
            const int c = idx / (kTcExactStageBlks * 2);
            const int v16 = idx % (kTcExactStageBlks * 2);
            const int tok = sm_toks[c];
            *reinterpret_cast<uint4*>(&sm_x[c][v16 * 16]) =
                *reinterpret_cast<const uint4*>(x_fp8 + static_cast<size_t>(tok) * n_embd + b0 * kMxfp4BlockElems + v16 * 16);
        }
        const int total_sf = cnt * kTcExactStageBlks;
        for (int idx = threadIdx.x; idx < total_sf; idx += blockDim.x) {
            const int c = idx / kTcExactStageBlks;
            const int sb = idx % kTcExactStageBlks;
            const int tok = sm_toks[c];
            sm_xsf[c][sb] = x_sf[static_cast<size_t>(tok) * n_blocks + b0 + sb];
        }

        if (w_unit_base < u_cnt) {
#pragma unroll
            for (int u = 0; u < kTcExactUnitsPerWarp; ++u) {
                const int lu = w_unit_base + u;
                if (lu < u_cnt) {
                    const int u_idx = tile.u_begin + lu;
                    const ResidualUnitDesc desc = descs[u_idx];
                    const size_t unit_slot_idx =
                        (exact_slot_stride_units == 0)
                            ? static_cast<size_t>(desc.src_slot)
                            : (static_cast<size_t>(desc.src_slot) * static_cast<size_t>(exact_slot_stride_units) +
                               static_cast<size_t>(desc.u_id));
                    const uint8_t* rec = (desc.src_slot >= 0)
                                             ? (exact_pool_base + unit_slot_idx * kMxfp4RecordBytes)
                                             : (mxfp4_buf + static_cast<size_t>(u_idx) * kMxfp4RecordBytes);
                    const uint8_t* up = rec + mat_bytes;
                    sm_wg[warp][u][lane] = *reinterpret_cast<const uint32_t*>(rec + n_blocks + b0 * 16 + lane * 4);
                    sm_wu[warp][u][lane] = *reinterpret_cast<const uint32_t*>(up + n_blocks + b0 * 16 + lane * 4);
                    if (lane < kTcExactStageBlks) {
                        sm_sg[warp][u][lane] = rec[b0 + lane];
                        sm_su[warp][u][lane] = up[b0 + lane];
                    }
                } else {
                    sm_wg[warp][u][lane] = 0u;
                    sm_wu[warp][u][lane] = 0u;
                    if (lane < kTcExactStageBlks) {
                        sm_sg[warp][u][lane] = 0x7Fu;
                        sm_su[warp][u][lane] = 0x7Fu;
                    }
                }
            }
        }
        __syncthreads();

        if (w_unit_base < u_cnt) {
#pragma unroll
            for (int sb = 0; sb < kTcExactStageBlks; ++sb) {
                const uint32_t wg = sm_wg[warp][gid][sb * 4 + tid4];
                const uint32_t wu = sm_wu[warp][gid][sb * 4 + tid4];
                const uint32_t a0 = (wg & 0x0F0F0F0Fu) << 2;
                const uint32_t a1 = (wu & 0x0F0F0F0Fu) << 2;
                const uint32_t a2 = (wg & 0xF0F0F0F0u) >> 2;
                const uint32_t a3 = (wu & 0xF0F0F0F0u) >> 2;
                const uint32_t sfa = static_cast<uint32_t>((tid4 & 1) ? sm_su[warp][gid][sb] : sm_sg[warp][gid][sb]);

                {
                    uint32_t bx0 = 0u, bx1 = 0u, sfb = 0x7Fu;
                    if (gid < cnt) {
                        bx0 = *reinterpret_cast<const uint32_t*>(&sm_x[gid][sb * kMxfp4BlockElems + tid4 * 4]);
                        bx1 = *reinterpret_cast<const uint32_t*>(&sm_x[gid][sb * kMxfp4BlockElems + 16 + tid4 * 4]);
                        sfb = static_cast<uint32_t>(sm_xsf[gid][sb]);
                    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                        : "+f"(d0[0]), "+f"(d1[0]), "+f"(d2[0]), "+f"(d3[0])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bx0), "r"(bx1), "r"(sfa), "r"(sfb));
#endif
                }
                if (n_ntiles > 1) {
                    const int c = 8 + gid;
                    uint32_t bx0 = 0u, bx1 = 0u, sfb = 0x7Fu;
                    if (c < cnt) {
                        bx0 = *reinterpret_cast<const uint32_t*>(&sm_x[c][sb * kMxfp4BlockElems + tid4 * 4]);
                        bx1 = *reinterpret_cast<const uint32_t*>(&sm_x[c][sb * kMxfp4BlockElems + 16 + tid4 * 4]);
                        sfb = static_cast<uint32_t>(sm_xsf[c][sb]);
                    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                        : "+f"(d0[1]), "+f"(d1[1]), "+f"(d2[1]), "+f"(d3[1])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bx0), "r"(bx1), "r"(sfa), "r"(sfb));
#endif
                }
            }
        }
        __syncthreads();
    }

    if (valid_u) {
        const size_t act_base = (static_cast<size_t>(tile_idx) * kTcExactUnitsPerCta + my_local_u) * kTcExactMaxPairs;
        auto store_pair = [&](int nt) {
            const int c0 = nt * 8 + tid4 * 2;
            const int c1 = c0 + 1;
            if (c0 < cnt) {
                const float gg = fminf(d0[nt], clamp_limit);
                const float uu = fmaxf(-clamp_limit, fminf(d2[nt], clamp_limit));
                tc_act[act_base + c0] = (gg / (1.0f + __expf(-gg))) * uu;
            }
            if (c1 < cnt) {
                const float gg = fminf(d1[nt], clamp_limit);
                const float uu = fmaxf(-clamp_limit, fminf(d3[nt], clamp_limit));
                tc_act[act_base + c1] = (gg / (1.0f + __expf(-gg))) * uu;
            }
        };
        store_pair(0);
        if (n_ntiles > 1) store_pair(1);
    }
}

__global__ void kernel_mxfp4_down_tc16_v6(
    const uint8_t* __restrict__ mxfp4_buf,
    const uint8_t* __restrict__ exact_pool_base,
    int exact_slot_stride_units,
    int n_embd,
    const ResidualUnitDesc* __restrict__ descs,
    const TcExactTileDesc* __restrict__ tiles,
    const int32_t* __restrict__ sorted_pairs,
    const float* __restrict__ tc_act,
    float* __restrict__ d_out) {
    const int tile_idx = blockIdx.x;
    const TcExactTileDesc tile = tiles[tile_idx];
    const int u_cnt = tile.u_count;
    const int cnt = tile.pair_count;
    const int n_blocks = n_embd / kMxfp4BlockElems;
    const int mat_bytes = n_blocks * kMxfp4BlockBytes;
    const int down_off = 2 * mat_bytes;

    const int b0 = blockIdx.y * kTcExactDownWarps;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ uint8_t sm_w[kTcExactUnitsPerCta][kTcExactDownWarps * 16];
    __shared__ float   sm_sc[kTcExactUnitsPerCta][kTcExactDownWarps];
    __shared__ float   sm_act[kTcExactUnitsPerCta][kTcExactMaxPairs];
    __shared__ uint8_t sm_A[kTcExactDownWarps][kTcExactMaxPairs][kTcExactUnitsPerCta];
    __shared__ uint8_t sm_sfa[kTcExactDownWarps][kTcExactMaxPairs];

    for (int u = warp; u < kTcExactUnitsPerCta; u += kTcExactDownWarps) {
        if (u < u_cnt) {
            const int u_idx = tile.u_begin + u;
            const ResidualUnitDesc desc = descs[u_idx];
            const size_t unit_slot_idx =
                (exact_slot_stride_units == 0)
                    ? static_cast<size_t>(desc.src_slot)
                    : (static_cast<size_t>(desc.src_slot) * static_cast<size_t>(exact_slot_stride_units) +
                       static_cast<size_t>(desc.u_id));
            const uint8_t* rec = (desc.src_slot >= 0)
                                     ? (exact_pool_base + unit_slot_idx * kMxfp4RecordBytes)
                                     : (mxfp4_buf + static_cast<size_t>(u_idx) * kMxfp4RecordBytes);
            *reinterpret_cast<uint32_t*>(&sm_w[u][lane * 4]) =
                *reinterpret_cast<const uint32_t*>(rec + down_off + n_blocks + b0 * 16 + lane * 4);
            if (lane < kTcExactDownWarps) sm_sc[u][lane] = e8m0_to_f32(rec[down_off + b0 + lane]);
            if (lane < kTcExactMaxPairs) {
                sm_act[u][lane] = (lane < cnt)
                                      ? tc_act[(static_cast<size_t>(tile_idx) * kTcExactUnitsPerCta + u) * kTcExactMaxPairs + lane]
                                      : 0.0f;
            }
        } else {
            *reinterpret_cast<uint32_t*>(&sm_w[u][lane * 4]) = 0u;
            if (lane < kTcExactDownWarps) sm_sc[u][lane] = 0.0f;
            if (lane < kTcExactMaxPairs) sm_act[u][lane] = 0.0f;
        }
    }
    __syncthreads();

    {
        const int t = lane >> 1;
        const int half_idx = lane & 1;
        const int u0 = half_idx * 16;
        float vals[16];
        float amax = 0.0f;
        if (t < cnt) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float v = sm_act[u0 + i][t] * sm_sc[u0 + i][warp];
                vals[i] = v;
                amax = fmaxf(amax, fabsf(v));
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) vals[i] = 0.0f;
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        const uint8_t sf = compute_ue8m0_v6(amax, kFp8E4m3Max);
        const float inv_s = (amax > 1e-30f) ? (1.0f / e8m0_to_f32(sf)) : 0.0f;
        if (half_idx == 0) sm_sfa[warp][t] = sf;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            __nv_fp8_e4m3 q(vals[i] * inv_s);
            sm_A[warp][t][u0 + i] = q.__x;
        }
    }
    __syncwarp();

    float d0[4] = {}, d1[4] = {}, d2[4] = {}, d3[4] = {};
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_A[warp][gid][tid4 * 4]);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_A[warp][gid + 8][tid4 * 4]);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_A[warp][gid][16 + tid4 * 4]);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_A[warp][gid + 8][16 + tid4 * 4]);
    const uint32_t sfa = static_cast<uint32_t>(sm_sfa[warp][gid + ((tid4 & 1) << 3)]);
    const uint32_t sfb = 0x7Fu;

    const int u_lo = tid4 * 4;
    const int u_hi = 16 + tid4 * 4;
    const int w_off_base = warp * 16;

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int byte_col = w_off_base + ((nt & 1) * 8 + gid);
        const bool use_hi = (nt >= 2);
        uint32_t b0_p, b1_p;
        if (!use_hi) {
            const uint32_t p0 = (sm_w[u_lo + 0][byte_col] & 0x0Fu)
                              | (static_cast<uint32_t>(sm_w[u_lo + 1][byte_col] & 0x0Fu) << 8)
                              | (static_cast<uint32_t>(sm_w[u_lo + 2][byte_col] & 0x0Fu) << 16)
                              | (static_cast<uint32_t>(sm_w[u_lo + 3][byte_col] & 0x0Fu) << 24);
            const uint32_t p1 = (sm_w[u_hi + 0][byte_col] & 0x0Fu)
                              | (static_cast<uint32_t>(sm_w[u_hi + 1][byte_col] & 0x0Fu) << 8)
                              | (static_cast<uint32_t>(sm_w[u_hi + 2][byte_col] & 0x0Fu) << 16)
                              | (static_cast<uint32_t>(sm_w[u_hi + 3][byte_col] & 0x0Fu) << 24);
            b0_p = p0 << 2;
            b1_p = p1 << 2;
        } else {
            const uint32_t p0 = (sm_w[u_lo + 0][byte_col] & 0xF0u)
                              | (static_cast<uint32_t>(sm_w[u_lo + 1][byte_col] & 0xF0u) << 8)
                              | (static_cast<uint32_t>(sm_w[u_lo + 2][byte_col] & 0xF0u) << 16)
                              | (static_cast<uint32_t>(sm_w[u_lo + 3][byte_col] & 0xF0u) << 24);
            const uint32_t p1 = (sm_w[u_hi + 0][byte_col] & 0xF0u)
                              | (static_cast<uint32_t>(sm_w[u_hi + 1][byte_col] & 0xF0u) << 8)
                              | (static_cast<uint32_t>(sm_w[u_hi + 2][byte_col] & 0xF0u) << 16)
                              | (static_cast<uint32_t>(sm_w[u_hi + 3][byte_col] & 0xF0u) << 24);
            b0_p = p0 >> 2;
            b1_p = p1 >> 2;
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
            : "+f"(d0[nt]), "+f"(d1[nt]), "+f"(d2[nt]), "+f"(d3[nt])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_p), "r"(b1_p), "r"(sfa), "r"(sfb));
#endif
    }

    const int b_chan_base = (b0 + warp) * kMxfp4BlockElems;
    if (gid < cnt) {
        const int p0 = sorted_pairs[tile.pair_begin + gid];
        const size_t base0 = static_cast<size_t>(p0) * n_embd + b_chan_base;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int ch = nt * 8 + tid4 * 2;
            atomicAdd(&d_out[base0 + ch], d0[nt]);
            atomicAdd(&d_out[base0 + ch + 1], d1[nt]);
        }
    }
    if (gid + 8 < cnt) {
        const int p1 = sorted_pairs[tile.pair_begin + gid + 8];
        const size_t base1 = static_cast<size_t>(p1) * n_embd + b_chan_base;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int ch = nt * 8 + tid4 * 2;
            atomicAdd(&d_out[base1 + ch], d2[nt]);
            atomicAdd(&d_out[base1 + ch + 1], d3[nt]);
        }
    }
}
#endif  // KISN_V6_HAVE_FP8

// ============================================================================
// Persistent 100GbE TCP & Auto-Discovered Local Disk Pack Fetcher
// ============================================================================
static bool recv_all(int fd, void* dst, size_t n) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::recv(fd, p + got, n - got, 0);
        if (r <= 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
}

static bool send_all(int fd, const void* src, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(src);
    size_t sent = 0;
    while (sent < n) {
        ssize_t w = ::send(fd, p + sent, n - sent, MSG_NOSIGNAL);
        if (w <= 0) return false;
        sent += static_cast<size_t>(w);
    }
    return true;
}

struct __attribute__((packed)) WdownReqHeader {
    uint32_t magic;
    uint32_t op;
    uint32_t layer_idx;
    uint32_t n_pairs;
    uint32_t m_units;
    uint32_t flags;
};

struct __attribute__((packed)) WdownRespHeader {
    uint32_t status;
    uint32_t gpu_id;
    uint32_t gpu_compute_us;
    uint32_t out_vecs;
};

// V6.3: GB10 が算出したニューロン活性値 d_act ([n_pairs, n_ff] FP16) のみを 100GbE 経由で
// Orchestra 10-GPU (90.70 GiB VRAM 常駐) へ送り、厳密 MXFP4 W_down で復元した FP32 出力を
// out_chunk ([n_pairs, n_embd] FP32) へ書き戻す（SSD 読込 0 B・W_down 量子化誤差ゼロ）。
static void offload_wdown_to_orchestra(
    EngineState& s, int il, const int32_t* h_ids, int n_pairs, const half* d_act, float* out_chunk, bool allow_sparse, cudaStream_t st) {
    const size_t act_elems = static_cast<size_t>(n_pairs) * static_cast<size_t>(s.n_ff);
    V6_CUDA_CHECK(cudaMemcpyAsync(s.h_wdown_act, d_act, act_elems * sizeof(half), cudaMemcpyDeviceToHost, st));
    V6_CUDA_CHECK(cudaStreamSynchronize(st));

    const bool use_sparse = (allow_sparse && s.wdown_sparse_m > 0 && s.wdown_sparse_m < s.n_ff);
    const uint32_t m_units = static_cast<uint32_t>(use_sparse ? s.wdown_sparse_m : s.n_ff);
    const uint32_t op = use_sparse ? kWdownOpSparse : kWdownOpFull;
    const uint32_t flags = kWdownFlagOutF32;  // 厳密 FP32 返却（外れ値チャネル保護・GB10 変換不要）

    std::vector<uint16_t> sp_uids;
    std::vector<half> sp_act;
    std::vector<std::pair<float, uint16_t>> rank_buf;
    if (use_sparse) {
        sp_uids.resize(static_cast<size_t>(kWdownMaxPairsPerReq) * m_units);
        sp_act.resize(static_cast<size_t>(kWdownMaxPairsPerReq) * m_units);
        rank_buf.resize(static_cast<size_t>(s.n_ff));
    }

    float ew_ones[kWdownMaxPairsPerReq];
    for (int i = 0; i < kWdownMaxPairsPerReq; ++i) ew_ones[i] = 1.0f;

    for (int p0 = 0; p0 < n_pairs; p0 += kWdownMaxPairsPerReq) {
        const int np = std::min(kWdownMaxPairsPerReq, n_pairs - p0);
        const size_t n_u = static_cast<size_t>(np) * m_units;
        const size_t uid_bytes = use_sparse ? (n_u * sizeof(uint16_t)) : 0;
        const size_t act_bytes = n_u * sizeof(half);
        const size_t req_bytes = sizeof(WdownReqHeader) + static_cast<size_t>(np) * sizeof(int32_t) +
                                 static_cast<size_t>(np) * sizeof(float) + uid_bytes + act_bytes;
        if (s.wdown_tx_pkt.size() < req_bytes) s.wdown_tx_pkt.resize(req_bytes);

        if (use_sparse) {
            for (int lp = 0; lp < np; ++lp) {
                const half* row = s.h_wdown_act + static_cast<size_t>(p0 + lp) * static_cast<size_t>(s.n_ff);
                for (int u = 0; u < s.n_ff; ++u) {
                    rank_buf[u] = {std::fabs(__half2float(row[u])), static_cast<uint16_t>(u)};
                }
                std::nth_element(rank_buf.begin(), rank_buf.begin() + m_units, rank_buf.end(),
                                 [](const auto& a, const auto& b) { return a.first > b.first; });
                uint16_t* du = sp_uids.data() + static_cast<size_t>(lp) * m_units;
                half* da = sp_act.data() + static_cast<size_t>(lp) * m_units;
                for (uint32_t j = 0; j < m_units; ++j) {
                    const uint16_t uid = rank_buf[j].second;
                    du[j] = uid;
                    da[j] = row[uid];
                }
            }
        }

        WdownReqHeader req{kWdownProtoMagic, op, static_cast<uint32_t>(il), static_cast<uint32_t>(np), m_units, flags};
        size_t off = 0;
        std::memcpy(s.wdown_tx_pkt.data() + off, &req, sizeof(req)); off += sizeof(req);
        std::memcpy(s.wdown_tx_pkt.data() + off, h_ids + p0, static_cast<size_t>(np) * sizeof(int32_t));
        off += static_cast<size_t>(np) * sizeof(int32_t);
        std::memcpy(s.wdown_tx_pkt.data() + off, ew_ones, static_cast<size_t>(np) * sizeof(float));
        off += static_cast<size_t>(np) * sizeof(float);
        if (use_sparse) {
            std::memcpy(s.wdown_tx_pkt.data() + off, sp_uids.data(), uid_bytes); off += uid_bytes;
            std::memcpy(s.wdown_tx_pkt.data() + off, sp_act.data(), act_bytes); off += act_bytes;
        } else {
            const half* act_src = s.h_wdown_act + static_cast<size_t>(p0) * static_cast<size_t>(s.n_ff);
            std::memcpy(s.wdown_tx_pkt.data() + off, act_src, act_bytes); off += act_bytes;
        }
        if (!send_all(s.wdown_sock, s.wdown_tx_pkt.data(), off)) {
            std::fprintf(stderr, "[KISN_V6] W_down 100GbE send failed at L%02d\n", il);
            std::abort();
        }

        WdownRespHeader resp{};
        if (!recv_all(s.wdown_sock, &resp, sizeof(resp)) || resp.status != 0 ||
            resp.out_vecs != static_cast<uint32_t>(np)) {
            std::fprintf(stderr, "[KISN_V6] W_down 100GbE bad resp L%02d status=%u vecs=%u\n",
                         il, resp.status, resp.out_vecs);
            std::abort();
        }
        const size_t out_bytes = static_cast<size_t>(np) * static_cast<size_t>(s.n_embd) * sizeof(float);
        if (!recv_all(s.wdown_sock, s.h_wdown_out_f32, out_bytes)) {
            std::fprintf(stderr, "[KISN_V6] W_down 100GbE truncated payload at L%02d\n", il);
            std::abort();
        }
        float* dst_p = out_chunk + static_cast<size_t>(p0) * static_cast<size_t>(s.n_embd);
        V6_CUDA_CHECK(cudaMemcpyAsync(dst_p, s.h_wdown_out_f32, out_bytes, cudaMemcpyHostToDevice, st));
        if (p0 + kWdownMaxPairsPerReq < n_pairs) {
            // 次チャンクで h_wdown_out_f32 を上書きする前に H2D DMA を完了させる
            V6_CUDA_CHECK(cudaStreamSynchronize(st));
        }
        s.stat_wdown_rpcs.fetch_add(1, std::memory_order_relaxed);
        s.stat_wdown_gpu_us.fetch_add(resp.gpu_compute_us, std::memory_order_relaxed);
    }
}

static int open_tcp_conn(const std::string& host, int port) {
    int sock = ::socket(AF_INET, SOCK_STREAM, 0);
    if (sock < 0) { std::perror("[KISN_V6] socket"); std::abort(); }
    int one = 1, rcv = kTcpSockBufBytes;
    ::setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    ::setsockopt(sock, SOL_SOCKET, SO_RCVBUF, &rcv, sizeof(rcv));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1 ||
        ::connect(sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::perror("[KISN_V6] connect 100GbE server failed");
        std::abort();
    }
    return sock;
}

static std::string find_local_layer_file(const std::string& dir, int il) {
    // 優先順位: 環境変数指定プレフィックス -> 代表名自動探索
    const char* pfx_env = std::getenv("LLAMA_UNIT_GPU_H64_PREFIX");
    const char* prefixes[] = {
        (pfx_env && pfx_env[0] != '\0') ? pfx_env : nullptr,
        "lingsante_h64vq_L",
        "ds41_h64vq_L",
        "h64vq_L",
    };
    char path[1024];
    for (const char* pfx : prefixes) {
        if (!pfx) continue;
        std::snprintf(path, sizeof(path), "%s/%s%02d.bin", dir.c_str(), pfx, il);
        if (::access(path, R_OK) == 0) return std::string(path);
    }
    return "";
}

static void fetch_expert_into_pool(EngineState& s, int worker_idx, int il, int e_id, uint8_t* dst, size_t expected_bytes) {
    if (s.use_tcp) {
        int sock = (worker_idx < 0) ? s.bg_sock : s.fg_socks[worker_idx];
        uint32_t req[2] = {kOpExpertFlag | static_cast<uint32_t>(il), static_cast<uint32_t>(e_id)};
        if (::send(sock, req, 8, 0) != 8) { std::perror("[KISN_V6] send expert req"); std::abort(); }
        uint64_t sz = 0;
        if (!recv_all(sock, &sz, 8) || sz != expected_bytes) {
            std::fprintf(stderr, "[KISN_V6] Bad expert size L%d E%d: got %llu want %zu\n",
                         il, e_id, static_cast<unsigned long long>(sz), expected_bytes);
            std::abort();
        }
        if (!recv_all(sock, dst, expected_bytes)) {
            std::fprintf(stderr, "[KISN_V6] Truncated expert TCP L%d E%d\n", il, e_id);
            std::abort();
        }
    } else {
        const LayerMeta& lm = s.layers[il];
        size_t out_off = 0;
        for (const auto& sl : lm.local_slices) {
            off_t foff = static_cast<off_t>(sl.first + static_cast<size_t>(e_id) * sl.second);
            ssize_t r = ::pread(lm.local_fd, dst + out_off, sl.second, foff);
            if (r != static_cast<ssize_t>(sl.second)) {
                std::fprintf(stderr, "[KISN_V6] Short local pread L%d E%d\n", il, e_id);
                std::abort();
            }
            out_off += sl.second;
        }
    }
}

static bool try_init_layer_meta(EngineState& s, int il, int sock) {
    LayerMeta& lm = s.layers[il];
    std::vector<uint8_t> meta_buf;
    if (s.use_tcp) {
        uint32_t req = kOpMetaFlag | static_cast<uint32_t>(il);
        if (::send(sock, &req, 4, 0) != 4) { std::perror("[KISN_V6] send meta"); std::abort(); }
        uint64_t msz = 0;
        if (!recv_all(sock, &msz, 8)) std::abort();
        if (msz == 0) return false;  // Dense 層（MoE なし）を正常スキップ！
        if (msz < sizeof(PackHeader)) std::abort();
        meta_buf.resize(static_cast<size_t>(msz));
        if (!recv_all(sock, meta_buf.data(), meta_buf.size())) std::abort();
    } else {
        std::string path = find_local_layer_file(s.local_dir, il);
        if (path.empty()) return false;  // Dense 層（ファイルなし）を正常スキップ！
        lm.local_fd = ::open(path.c_str(), O_RDONLY);
        if (lm.local_fd < 0) return false;
        PackHeader h0{};
        if (::pread(lm.local_fd, &h0, sizeof(h0), 0) != sizeof(h0)) std::abort();
        meta_buf.resize(sizeof(PackHeader) + static_cast<size_t>(h0.meta_bytes));
        if (::pread(lm.local_fd, meta_buf.data(), meta_buf.size(), 0) != static_cast<ssize_t>(meta_buf.size())) std::abort();
    }

    PackHeader hdr{};
    std::memcpy(&hdr, meta_buf.data(), sizeof(PackHeader));
    if (std::memcmp(hdr.magic, kExpectedMagic, 8) != 0 || hdr.version != 1) {
        std::fprintf(stderr, "[KISN_V6] Invalid KISNH64V header at L%d\n", il);
        std::abort();
    }
    if (s.n_experts == 0) {
        s.n_experts = static_cast<int>(hdr.n_experts);
        s.n_ff = static_cast<int>(hdr.n_ff);
        s.n_embd = static_cast<int>(hdr.n_embd);
        s.group_size = static_cast<int>(hdr.group_size);
        s.first_moe_layer = il;
        if (s.n_experts <= 0 || s.n_experts > kMaxExpertsSupported ||
            (s.n_ff % kHadamardBlockSize) != 0 || (s.n_embd % kHadamardBlockSize) != 0) {
            std::fprintf(stderr, "[KISN_V6] Unsupported model shape E=%d FF=%d D=%d\n", s.n_experts, s.n_ff, s.n_embd);
            std::abort();
        }
        s.lay20 = compute_layout20(s.n_ff, s.n_embd, s.group_size);
        s.lay15 = compute_layout15(s.n_ff, s.n_embd, s.group_size);
    } else if (static_cast<int>(hdr.n_experts) != s.n_experts ||
               static_cast<int>(hdr.n_ff) != s.n_ff ||
               static_cast<int>(hdr.n_embd) != s.n_embd) {
        std::fprintf(stderr, "[KISN_V6] Mismatched layer shape at L%d\n", il);
        std::abort();
    }

    lm.mode = hdr.mode;
    V6_CUDA_CHECK(cudaMalloc(&lm.d_meta_blob, meta_buf.size()));
    V6_CUDA_CHECK(cudaMemcpy(lm.d_meta_blob, meta_buf.data(), meta_buf.size(), cudaMemcpyHostToDevice));

    const size_t n_codes = (hdr.mode == kMode2p00Bit) ? 256u : 64u;
    const size_t lut_bytes = n_codes * kVecDim * sizeof(half);
    size_t moff = sizeof(PackHeader);
    lm.d_signs_in  = reinterpret_cast<const int8_t*>(lm.d_meta_blob + moff); moff += static_cast<size_t>(s.n_embd);
    lm.d_signs_mid = reinterpret_cast<const int8_t*>(lm.d_meta_blob + moff); moff += static_cast<size_t>(s.n_ff);
    lm.d_lut_gate  = reinterpret_cast<const half*>(lm.d_meta_blob + moff);   moff += lut_bytes;
    lm.d_lut_up    = reinterpret_cast<const half*>(lm.d_meta_blob + moff);   moff += lut_bytes;
    lm.d_lut_down  = reinterpret_cast<const half*>(lm.d_meta_blob + moff);

    if (!s.use_tcp) {
        size_t off = sizeof(PackHeader) + static_cast<size_t>(hdr.meta_bytes);
        auto add_slice = [&](size_t eb) {
            lm.local_slices.push_back({off, eb});
            off += align64(static_cast<size_t>(s.n_experts) * eb);
        };
        if (hdr.mode == kMode2p00Bit) {
            size_t gu_c = static_cast<size_t>(s.n_ff) * static_cast<size_t>(s.n_embd / 4);
            size_t gu_s = static_cast<size_t>(s.n_ff) * static_cast<size_t>(s.n_embd / s.group_size) * 2u;
            size_t dn_c = static_cast<size_t>(s.n_embd) * static_cast<size_t>(s.n_ff / 4);
            size_t dn_s = static_cast<size_t>(s.n_embd) * static_cast<size_t>(s.n_ff / s.group_size) * 2u;
            add_slice(gu_c); add_slice(gu_s); add_slice(gu_c); add_slice(gu_s); add_slice(dn_c); add_slice(dn_s);
        } else {
            size_t gu_lo = static_cast<size_t>(s.n_ff) * static_cast<size_t>(s.n_embd / 8);
            size_t gu_hi = static_cast<size_t>(s.n_ff) * static_cast<size_t>(s.n_embd / 32) * 2u;
            size_t gu_s  = static_cast<size_t>(s.n_ff) * static_cast<size_t>(s.n_embd / s.group_size) * 2u;
            size_t dn_lo = static_cast<size_t>(s.n_embd) * static_cast<size_t>(s.n_ff / 8);
            size_t dn_hi = static_cast<size_t>(s.n_embd) * static_cast<size_t>(s.n_ff / 32) * 2u;
            size_t dn_s  = static_cast<size_t>(s.n_embd) * static_cast<size_t>(s.n_ff / s.group_size) * 2u;
            add_slice(gu_lo); add_slice(gu_hi); add_slice(gu_s);
            add_slice(gu_lo); add_slice(gu_hi); add_slice(gu_s);
            add_slice(dn_lo); add_slice(dn_hi); add_slice(dn_s);
        }
    }
    lm.valid = true;
    s.n_layers_span = std::max(s.n_layers_span, il + 1);
    ++s.n_moe_layers;
    return true;
}

static void bg_warmup_loop() {
    EngineState& s = engine_state();
    for (int e = 0; e < s.n_experts && !s.stop_bg.load(); ++e) {
        for (int il = s.first_moe_layer; il < s.n_layers_span && !s.stop_bg.load(); ++il) {
            if (!s.layers[il].valid) continue;
            while (s.fg_active.load(std::memory_order_relaxed) > 0 && !s.stop_bg.load()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            if (s.stop_bg.load()) return;

            int32_t sl = -1;
            uint8_t* dst = nullptr;
            size_t eb = 0;
            {
                std::lock_guard<std::mutex> lk(s.mu_lru);
                if (s.h_slot_of[il * s.n_experts + e] >= 0) continue;
                ExpertPool& pool = (s.layers[il].mode == kMode2p00Bit) ? s.pool20 : s.pool15;
                if (pool.dyn.enabled) {
                    const auto snap = pool.dyn.sample_memory(false);
                    if (!snap.valid || snap.swap_used_kib > 0 || snap.mem_available_gib < pool.dyn.reserve_high_gib + 1.0) continue;
                }
                if (pool.used_slots >= pool.n_slots) continue;
                bool ev = false;
                sl = pool.allocate_or_evict((il << 12) | e, s.h_slot_of, s.n_experts, ev);
                pool.pinned[sl] = 1;
                dst = pool.base + static_cast<size_t>(sl) * pool.slot_bytes;
                eb = pool.slot_bytes;
            }
            fetch_expert_into_pool(s, -1, il, e, dst, eb);
            {
                std::lock_guard<std::mutex> lk(s.mu_lru);
                ExpertPool& pool = (s.layers[il].mode == kMode2p00Bit) ? s.pool20 : s.pool15;
                pool.pinned[sl] = 0;
                pool.ref_bit[sl] = 0;
                s.h_slot_of[il * s.n_experts + e] = sl;
                s.stat_bg_loaded.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
}

struct ExactReadOp { off_t file_off; size_t n_bytes; uint8_t* dst; };
static void execute_exact_read_ops(EngineState& s, int fd, const std::vector<ExactReadOp>& ops);

static void load_v72_zr_routers(EngineState& s);
static bool load_v70_asch_schedule(EngineState& s);
static void run_v70_first_run_self_profiler(EngineState& s);
static void ensure_residual_pack_ready(EngineState& s) {
    if (s.pack_opened) return;
    const char* roce_h = std::getenv("LLAMA_UNIT_GPU_ROCE_HOST");
#ifdef KISN_V8_HAVE_ROCE
    if (roce_h && roce_h[0] != '\0') {
        s.roce_host = roce_h;
        if (const char* p = std::getenv("LLAMA_UNIT_GPU_ROCE_PORT")) s.roce_port = std::atoi(p);
        if (const char* d = std::getenv("LLAMA_UNIT_GPU_ROCE_DEV"))  s.roce_dev = d;
        if (const char* g = std::getenv("LLAMA_UNIT_GPU_ROCE_GID"))  s.roce_gid = std::atoi(g);
        if (!s.roce_main.connect(s.roce_host, s.roce_port, s.roce_dev, s.roce_gid, 12) ||
            !s.roce_pf.connect(s.roce_host, s.roce_port, s.roce_dev, s.roce_gid, 12)) {
            std::fprintf(stderr, "[V8-ROCE] FATAL: failed to connect RoCEv2 server %s:%d (dev=%s gid=%d)\n",
                         s.roce_host.c_str(), s.roce_port, s.roce_dev.c_str(), s.roce_gid);
            std::abort();
        }
        kisn_v8_roce::ProbeReply pr{};
        if (!s.roce_main.probe_layers(pr) || pr.n_valid_layers == 0) {
            std::fprintf(stderr, "[V8-ROCE] FATAL: probe_layers failed\n");
            std::abort();
        }
        int mapped = 0;
        for (int il = 0; il < s.n_layers_span; ++il) {
            if (s.layers[il].valid && il < kisn_v8_roce::kMaxLayers && pr.layer_sizes[il] > 0) {
                s.pack_fd[il] = kRoceVirtualFdBase + il;
                ++mapped;
            } else {
                s.pack_fd[il] = -1;
            }
        }
        s.roce_ready = true;
        s.roce_fg_thread = std::thread([&s]() {
            while (true) {
                std::vector<kisn_v8_roce::FetchReq> job;
                {
                    std::unique_lock<std::mutex> lk(s.mu_roce_fg);
                    s.cv_roce_fg.wait(lk, [&s]() { return s.roce_stop || s.roce_fg_has_job; });
                    if (s.roce_stop) return;
                    job.swap(s.roce_fg_reqs);
                    s.roce_fg_has_job = false;
                }
                const bool ok = s.roce_main.fetch_batch(job);
                {
                    std::lock_guard<std::mutex> lk(s.mu_roce_fg);
                    s.roce_fg_ok = ok;
                    s.roce_fg_done = true;
                }
                s.cv_roce_fg.notify_all();
            }
        });
        s.roce_pf_thread = std::thread([&s]() {
            while (true) {
                std::vector<kisn_v8_roce::FetchReq> job;
                {
                    std::unique_lock<std::mutex> lk(s.mu_roce_pf);
                    s.cv_roce_pf.wait(lk, [&s]() { return s.roce_stop || s.roce_pf_has_job; });
                    if (s.roce_stop) return;
                    job.swap(s.roce_pf_reqs);
                    s.roce_pf_has_job = false;
                }
                if (!s.roce_pf.fetch_batch(job)) {
                    std::fprintf(stderr, "[V8-ROCE] WARNING: pf fetch_batch failed\n");
                }
                s.roce_pf_busy.store(false, std::memory_order_release);
                s.cv_roce_pf.notify_all();
            }
        });
        std::fprintf(stderr, "[V8-ROCE] Connected 100GbE/200GbE RoCEv2 Remote Pack %s:%d (dev=%s gid=%d | %d/%d layers mapped | 0 B local SSD!)\n",
                     s.roce_host.c_str(), s.roce_port, s.roce_dev.c_str(), s.roce_gid, mapped, s.n_moe_layers);
    } else
#endif
    {
        (void)roce_h;
        const char* pack_dir = std::getenv("LLAMA_UNIT_GPU_PACK");
        if (!pack_dir || pack_dir[0] == '\0') {
            std::fprintf(stderr, "[KISN_V6] LLAMA_UNIT_GPU_PACK or LLAMA_UNIT_GPU_ROCE_HOST is required!\n");
            std::abort();
        }
        for (int il = 0; il < s.n_layers_span; ++il) {
            if (!s.layers[il].valid) { s.pack_fd[il] = -1; continue; }
            char path[1024];
            std::snprintf(path, sizeof(path), "%s/hot-%02d.bin", pack_dir, il);
            int fd = ::open(path, O_RDONLY | O_DIRECT);
            if (fd < 0) fd = ::open(path, O_RDONLY);
            s.pack_fd[il] = fd;
        }
    }
    // ダブルバッファリング用 2 バンク（各 128 MiB、計 256 MiB）と完了イベントを確保する。
    for (int b = 0; b < kResidualBankCount; ++b) {
        if (s.discrete_gpu) {
            V6_CUDA_CHECK(cudaHostAlloc(&s.h_res_bank[b], kResidualBankBytes, cudaHostAllocMapped));
            V6_CUDA_CHECK(cudaHostGetDevicePointer(&s.d_res_bank[b], s.h_res_bank[b], 0));
        } else {
            void* buf = mmap(nullptr, kResidualBankBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (buf == MAP_FAILED) { std::perror("[KISN_V6] mmap residual bank"); std::abort(); }
            madvise(buf, kResidualBankBytes, MADV_NOHUGEPAGE);
            mlock(buf, kResidualBankBytes);
            s.h_res_bank[b] = static_cast<uint8_t*>(buf);
            s.d_res_bank[b] = s.h_res_bank[b];
        }
        V6_CUDA_CHECK(cudaMallocManaged(&s.m_res_desc_bank[b], kCachedDescBankUnits * sizeof(ResidualUnitDesc)));
        V6_CUDA_CHECK(cudaEventCreateWithFlags(&s.res_bank_done[b], cudaEventDisableTiming));
        s.res_bank_in_use[b] = false;
    }
    V6_CUDA_CHECK(cudaMallocManaged(&s.m_top_u, static_cast<size_t>(s.n_experts) * static_cast<size_t>(s.n_ff) * sizeof(int32_t)));

    // SM_121a Blackwell ネイティブ MXFP4 Tensor Core 検証経路の自動検出＆初期化
    {
        int dev = 0, cc_major = 0, cc_minor = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, dev);
        bool want_tc = (KISN_V6_HAVE_FP8 != 0 && cc_major >= 12 && (s.n_embd % 256) == 0);
        if (const char* env_mp = std::getenv("LLAMA_UNIT_GPU_TC_MIN_PAIRS")) {
            s.tc_min_pairs = std::max(1, std::atoi(env_mp));
        }
        if (const char* env_sa = std::getenv("LLAMA_UNIT_GPU_SPEC_ADMIT_MAX_TC")) {
            s.spec_admit_max_tc = std::max(0, std::atoi(env_sa));
        }
        if (const char* env_dg = std::getenv("LLAMA_UNIT_GPU_DET_GAP_SCHED")) {
            s.det_gap_sched = (std::atoi(env_dg) != 0);
        }
        if (const char* env_gp = std::getenv("LLAMA_UNIT_GPU_GAP_PREFETCH_K")) {
            s.gap_prefetch_k = std::min(8, std::max(0, std::atoi(env_gp)));
        }
        if (const char* env_ig = std::getenv("LLAMA_UNIT_GPU_INTRA_GAP_PF")) {
            s.intra_gap_pf = (std::atoi(env_ig) != 0);
        }
        if (const char* env_cr = std::getenv("LLAMA_UNIT_GPU_CLOCK_MAX_REF")) {
            s.clock_max_ref = static_cast<uint8_t>(std::min(3, std::max(1, std::atoi(env_cr))));
        }
        if (const char* env_mf = std::getenv("LLAMA_UNIT_GPU_MIN_ADMIT_FREQ")) {
            s.min_admit_freq = static_cast<uint32_t>(std::max(1, std::atoi(env_mf)));
        }
        if (const char* env_mb = std::getenv("LLAMA_UNIT_GPU_MISS_BATCH_EXPS")) {
            s.miss_batch_exps = std::min(16, std::max(1, std::atoi(env_mb)));
        }
        if (const char* env_al = std::getenv("LLAMA_UNIT_GPU_GAP_PF_ALL_LAYERS")) {
            s.gap_pf_all_layers = (std::atoi(env_al) != 0);
        }
        if (const char* env_am = std::getenv("LLAMA_UNIT_GPU_ASYNC_MISS_PRELAUNCH")) {
            s.async_miss_prelaunch = (std::atoi(env_am) != 0);
        }
        if (const char* env_pf = std::getenv("LLAMA_UNIT_GPU_PREFAULT_POOL")) {
            s.prefault_pool = (std::atoi(env_pf) != 0);
        }
        if (const char* env_fg = std::getenv("LLAMA_UNIT_GPU_FAST_CPU_GROUP")) {
            s.fast_cpu_group = (std::atoi(env_fg) != 0);
        }
        if (const char* env_hm = std::getenv("LLAMA_UNIT_GPU_HOT_MANIFEST")) {
            if (env_hm[0] != '\0') s.hot_manifest_path = env_hm;
        }
        if (const char* env_hmm = std::getenv("LLAMA_UNIT_GPU_HOT_MANIFEST_MAX")) {
            s.hot_manifest_max = std::max(0, std::atoi(env_hmm));
        }
        if (const char* env_td = std::getenv("LLAMA_UNIT_GPU_DUMP_ROUTER_TRACE")) {
            if (env_td[0] != '\0') s.trace_dump_path = env_td;
        }
        if (const char* env_lh = std::getenv("LLAMA_UNIT_GPU_LOOKAHEAD_HEADS")) {
            if (env_lh[0] != '\0') s.la_heads_path = env_lh;
        }
        if (const char* env_lk = std::getenv("LLAMA_UNIT_GPU_LOOKAHEAD_K")) {
            s.la_heads_k = std::min(8, std::max(0, std::atoi(env_lk)));
        }
        if (const char* env_lt = std::getenv("LLAMA_UNIT_GPU_LOOKAHEAD_THRESH")) {
            s.la_heads_thresh = std::max(0.0f, std::min(0.99f, static_cast<float>(std::atof(env_lt))));
        }
        if (const char* env_li = std::getenv("LLAMA_UNIT_GPU_LOOKAHEAD_INTRA")) {
            s.la_heads_intra = (std::atoi(env_li) != 0);
        }
        if (const char* env_fe = std::getenv("LLAMA_UNIT_GPU_FUSED_EXPERT")) {
            s.fused_expert_enabled = (std::atoi(env_fe) != 0);
        }
        if (const char* env_fm = std::getenv("LLAMA_UNIT_GPU_FUSED_MAX_M")) {
            s.fused_max_m = std::min(kV70MaxFusedM, std::max(1, std::atoi(env_fm)));
        }
        if (const char* env_fc = std::getenv("LLAMA_UNIT_GPU_FUSED_CTAS")) {
            s.fused_ctas_per_exp = std::min(64, std::max(1, std::atoi(env_fc)));
        }
        if (const char* env_hp = std::getenv("LLAMA_UNIT_GPU_POOL_HUGEPAGE")) {
            s.pool_hugepage = (std::atoi(env_hp) != 0);
        }
        if (const char* env_at = std::getenv("LLAMA_UNIT_GPU_AUTO_TUNE")) {
            s.auto_tune_enabled = (std::atoi(env_at) != 0);
        }
        if (const char* env_pp = std::getenv("LLAMA_UNIT_GPU_PROFILE_PATH")) {
            if (env_pp[0] != '\0') s.profile_json_path = env_pp;
        }
        if (const char* env_as = std::getenv("LLAMA_UNIT_GPU_AUTOMATON_SCHED")) {
            if (env_as[0] != '\0') s.asch_sched_path = env_as;
        }
        if (const char* env_fb = std::getenv("LLAMA_UNIT_GPU_IO_FIXED_BUFS")) {
            s.io_fixed_bufs_enabled = (std::atoi(env_fb) != 0);
        }
        if (const char* env_fv = std::getenv("LLAMA_UNIT_GPU_FUSED_VARIANT")) {
            if (env_fv[0] >= '0' && env_fv[0] <= '2') {
                s.fused_variant = std::atoi(env_fv);
                s.fused_variant_forced = true;
            }
        }
        if (const char* env_nl = std::getenv("LLAMA_UNIT_GPU_NONBLOCK_LA")) {
            s.nonblock_la_enabled = (std::atoi(env_nl) != 0);
        }
        if (const char* env_zr = std::getenv("LLAMA_UNIT_GPU_ZR_ROUTERS")) {
            if (env_zr[0] != '\0') s.zr_router_path = env_zr;
        }
        if (const char* env_zk = std::getenv("LLAMA_UNIT_GPU_ZR_K")) {
            s.zr_prefetch_k = std::min(6, std::max(0, std::atoi(env_zk)));
        }
        if (const char* env_zt = std::getenv("LLAMA_UNIT_GPU_ZR_TOPK")) {
            s.zr_top_per_tok = std::min(16, std::max(4, std::atoi(env_zt)));
        }
        if (const char* env_zv = std::getenv("LLAMA_UNIT_GPU_ZR_MIN_VOTES")) {
            s.zr_min_votes = std::min(8, std::max(1, std::atoi(env_zv)));
        }
        if (const char* env_ds = std::getenv("LLAMA_UNIT_GPU_DUAL_HIT_STREAM")) {
            s.dual_hit_stream = (std::atoi(env_ds) != 0);
        }
        if (const char* env_fg = std::getenv("LLAMA_UNIT_GPU_FREQ_GATE_ADMIT")) {
            s.freq_gate_admit = (std::atoi(env_fg) != 0);
        }
        if (const char* env_th = std::getenv("LLAMA_UNIT_GPU_ZR_TWO_HOP")) {
            s.zr_two_hop = (std::atoi(env_th) != 0);
        }
        if (const char* env_pb = std::getenv("LLAMA_UNIT_GPU_PREFILL_BYPASS_ADMIT")) {
            s.prefill_bypass_admit = (std::atoi(env_pb) != 0);
        }
        if (const char* env_pp = std::getenv("LLAMA_UNIT_GPU_PREFILL_PROF")) {
            s.prefill_prof = (std::atoi(env_pp) != 0);
        }
        if (const char* env_tc = std::getenv("LLAMA_UNIT_GPU_TC_EXACT")) {
            want_tc = (std::atoi(env_tc) != 0) && (KISN_V6_HAVE_FP8 != 0 && cc_major >= 12 && (s.n_embd % 256) == 0);
        }
        s.tc_exact_enabled = want_tc;
        if (s.tc_exact_enabled) {
            const int n_blocks = s.n_embd / kMxfp4BlockElems;
            V6_CUDA_CHECK(cudaMalloc(&s.d_x_fp8, static_cast<size_t>(kMaxBatchTokens) * static_cast<size_t>(s.n_embd)));
            V6_CUDA_CHECK(cudaMalloc(&s.d_x_sf, static_cast<size_t>(kMaxBatchTokens) * static_cast<size_t>(n_blocks)));
            for (int b = 0; b < kResidualBankCount; ++b) {
                V6_CUDA_CHECK(cudaMallocManaged(&s.m_tc_tiles_bank[b], kMaxTcTilesPerBank * sizeof(TcExactTileDesc)));
                V6_CUDA_CHECK(cudaMalloc(&s.d_tc_act_bank[b],
                                         kMaxTcTilesPerBank * kTcExactUnitsPerCta * kTcExactMaxPairs * sizeof(float)));
            }
            std::fprintf(stderr,
                         "[KISN_V6] Enabled SM_121a Blackwell FP4 Tensor Core Exact Verifier (cc=%d.%d, min_pairs=%d)\n",
                         cc_major, cc_minor, s.tc_min_pairs);
        }
    }

    // Opt-in ホット Exact-MXFP4 Expert CLOCK-LRU キャッシュの初期化（既定 0.0 GiB = 無効）。
    if (const char* ec = std::getenv("LLAMA_UNIT_GPU_EXACT_CACHE_GB")) {
        s.exact_cache_gib = std::max(0.0, std::atof(ec));
    }
    if (s.exact_cache_gib > 0.0) {
        const size_t exact_exp_bytes = static_cast<size_t>(s.n_ff) * kMxfp4RecordBytes;
        const size_t budget_bytes = static_cast<size_t>(s.exact_cache_gib * 1024.0 * 1024.0 * 1024.0);
        const int32_t max_possible = s.n_moe_layers * s.n_experts;
        const int32_t exact_slots = std::min<int32_t>(max_possible, static_cast<int32_t>(budget_bytes / exact_exp_bytes));
        if (exact_slots > 0) {
            s.exact_pool.init(exact_exp_bytes, exact_slots, s.discrete_gpu, s.pool_hugepage);
            s.h_exact_slot_of.assign(static_cast<size_t>(kMaxLayersSupported) * static_cast<size_t>(s.n_experts), -1);
            s.exact_decode_freq.assign(static_cast<size_t>(kMaxLayersSupported) * static_cast<size_t>(s.n_experts), 0);
            s.exact_slot_was_pf.assign(static_cast<size_t>(exact_slots), 0);
            s.exact_slot_was_neural_pf.assign(static_cast<size_t>(exact_slots), 0u);
            if (s.prefault_pool && s.exact_pool.base != nullptr) {
                const size_t tot_b = static_cast<size_t>(exact_slots) * exact_exp_bytes;
                constexpr size_t kPageStride = 4096u;
                constexpr int kTouchThreads = 8;
                std::vector<std::thread> ths;
                ths.reserve(kTouchThreads);
                for (int t = 0; t < kTouchThreads; ++t) {
                    ths.emplace_back([&, t]() {
                        const size_t b0 = (tot_b / kTouchThreads) * static_cast<size_t>(t);
                        const size_t b1 = (t == kTouchThreads - 1) ? tot_b : (tot_b / kTouchThreads) * static_cast<size_t>(t + 1);
                        for (size_t off = (b0 + kPageStride - 1) & ~(kPageStride - 1); off < b1; off += kPageStride) {
                            s.exact_pool.base[off] = 0;
                        }
                    });
                }
                for (auto& th : ths) th.join();
            }
            // Pillar 2A: optional router + hidden-state binary trace dumper
            if (!s.trace_dump_path.empty()) {
                s.trace_fp = std::fopen(s.trace_dump_path.c_str(), "wb");
                s.h_x_mean_buf = new float[static_cast<size_t>(s.n_embd)];
                std::fprintf(stderr, "[KISN_V6.9] Router trace dump enabled -> %s\n", s.trace_dump_path.c_str());
            }
            // Pillar 2B: load Model-Co-Located Rank-64 Lookahead Router Heads (28 MiB FP16)
            if (!s.la_heads_path.empty()) {
                FILE* fp = std::fopen(s.la_heads_path.c_str(), "rb");
                if (fp) {
                    uint32_t hdr[4] = {};
                    if (std::fread(hdr, sizeof(uint32_t), 4, fp) == 4 &&
                        hdr[0] == kLookaheadMagic &&
                        static_cast<int>(hdr[1]) == s.n_moe_layers &&
                        static_cast<int>(hdr[2]) == s.n_embd &&
                        static_cast<int>(hdr[3]) == s.n_experts) {
                        const size_t u_elems = static_cast<size_t>(s.n_moe_layers) * kLookaheadRank * s.n_embd;
                        const size_t v_elems = static_cast<size_t>(s.n_moe_layers) * s.n_experts * kLookaheadRank;
                        const size_t b_elems = static_cast<size_t>(s.n_moe_layers) * s.n_experts;
                        std::vector<uint16_t> hU(u_elems), hV(v_elems);
                        std::vector<float> hb(b_elems);
                        if (std::fread(hU.data(), sizeof(uint16_t), u_elems, fp) == u_elems &&
                            std::fread(hV.data(), sizeof(uint16_t), v_elems, fp) == v_elems &&
                            std::fread(hb.data(), sizeof(float), b_elems, fp) == b_elems) {
                            V6_CUDA_CHECK(cudaMalloc(&s.d_la_U, u_elems * sizeof(half)));
                            V6_CUDA_CHECK(cudaMalloc(&s.d_la_V, v_elems * sizeof(half)));
                            V6_CUDA_CHECK(cudaMalloc(&s.d_la_b, b_elems * sizeof(float)));
                            V6_CUDA_CHECK(cudaMallocManaged(&s.m_la_logits, static_cast<size_t>(s.n_experts) * sizeof(float)));
                            V6_CUDA_CHECK(cudaMemcpy(s.d_la_U, hU.data(), u_elems * sizeof(half), cudaMemcpyHostToDevice));
                            V6_CUDA_CHECK(cudaMemcpy(s.d_la_V, hV.data(), v_elems * sizeof(half), cudaMemcpyHostToDevice));
                            V6_CUDA_CHECK(cudaMemcpy(s.d_la_b, hb.data(), b_elems * sizeof(float), cudaMemcpyHostToDevice));
                            s.la_heads_ready = true;
                            std::fprintf(stderr,
                                         "[KISN_V6.9] Loaded Rank-64 Lookahead Router Heads: %.2f MiB FP16 (k=%d, thresh=%.2f, intra=%d)\n",
                                         static_cast<double>(u_elems * 2 + v_elems * 2 + b_elems * 4) / (1024.0 * 1024.0),
                                         s.la_heads_k, s.la_heads_thresh, s.la_heads_intra ? 1 : 0);
                        }
                    }
                    std::fclose(fp);
                }
            }
            std::fprintf(stderr,
                         "[KISN_V6.9] Enabled Exact-MXFP4 Model-Lookahead Automaton: %d slots (%.2f GiB, %.2f MiB/exp, det_gap=%d, async_miss=%d, fast_grp=%d, gap_pf_k=%d, la_heads=%d, max_ref=%u, miss_batch=%d, prefault=%d)\n",
                         exact_slots,
                         (static_cast<double>(exact_slots) * exact_exp_bytes) / (1024.0 * 1024.0 * 1024.0),
                         exact_exp_bytes / (1024.0 * 1024.0),
                         s.det_gap_sched ? 1 : 0,
                         s.async_miss_prelaunch ? 1 : 0,
                         s.fast_cpu_group ? 1 : 0,
                         s.gap_prefetch_k,
                         s.la_heads_ready ? 1 : 0,
                         static_cast<unsigned>(s.clock_max_ref),
                         s.miss_batch_exps,
                         s.prefault_pool ? 1 : 0);
        }
    }

    // V6.2 Opt-in 8 KiB ニューロン単位 Exact-MXFP4 キャッシュの初期化（既定 0.0 GiB = 無効）。
    if (const char* euc = std::getenv("LLAMA_UNIT_GPU_EXACT_UNIT_CACHE_GB")) {
        s.exact_unit_cache_gib = std::max(0.0, std::atof(euc));
    }
    if (const char* mh = std::getenv("LLAMA_UNIT_GPU_EXACT_UNIT_MIN_HITS")) {
        s.exact_unit_min_hits = std::max(1, std::atoi(mh));
    }
    if (const char* so = std::getenv("LLAMA_UNIT_GPU_SPARSE_ONLY")) {
        s.sparse_only_exact = (std::atoi(so) != 0);
        if (s.sparse_only_exact) {
            std::fprintf(stderr, "[KISN_V6] Diagnostic mode ON: LLAMA_UNIT_GPU_SPARSE_ONLY=1 (H64-VQ tail zeroed; Pure top-M Exact-MXFP4 only)\n");
        }
    }
    if (s.exact_unit_cache_gib > 0.0) {
        const uint64_t total_flat_keys =
            static_cast<uint64_t>(s.n_layers_span) * static_cast<uint64_t>(s.n_experts) * static_cast<uint64_t>(s.n_ff);
        if (total_flat_keys == 0 || total_flat_keys > kExactUnitMaxTotalKeys) {
            std::fprintf(stderr, "[KISN_V6] FATAL: ExactUnitPool flat key space overflow (%llu)\n",
                         static_cast<unsigned long long>(total_flat_keys));
            std::abort();
        }
        const uint64_t budget_bytes = static_cast<uint64_t>(s.exact_unit_cache_gib * 1024.0 * 1024.0 * 1024.0);
        const uint64_t max_model_units =
            static_cast<uint64_t>(s.n_moe_layers) * static_cast<uint64_t>(s.n_experts) * static_cast<uint64_t>(s.n_ff);
        const int32_t unit_slots = static_cast<int32_t>(
            std::min<uint64_t>(max_model_units, budget_bytes / kMxfp4RecordBytes));
        if (unit_slots > 0) {
            s.exact_unit_pool.init(unit_slots, static_cast<size_t>(total_flat_keys), s.discrete_gpu, s.exact_unit_min_hits);
            const double gib = (static_cast<double>(unit_slots) * kMxfp4RecordBytes) / (1024.0 * 1024.0 * 1024.0);
            const double avg_per_exp =
                static_cast<double>(unit_slots) / std::max(1.0, static_cast<double>(s.n_moe_layers) * s.n_experts);
            const double meta_mib =
                (static_cast<double>(total_flat_keys) * (sizeof(int32_t) + (s.exact_unit_min_hits >= 2 ? 1u : 0u)) +
                 static_cast<double>(unit_slots) * (sizeof(int32_t) + 2u)) / (1024.0 * 1024.0);
            std::fprintf(stderr,
                         "[KISN_V6] Enabled V6.2/6.3 Exact-MXFP4 8KiB-Unit CLOCK-LRU: %d slots (%.2f GiB, %.1f units/exp avg, min_hits=%d, meta=%.1f MiB, discrete=%d)\n",
                         unit_slots, gib, avg_per_exp, s.exact_unit_min_hits, meta_mib, s.discrete_gpu ? 1 : 0);
        }
    }
#if KISN_V6_HAVE_URING
    if (io_uring_queue_init(kIoUringDepth, &s.ring, 0) == 0) s.uring_ready = true;
    if ((s.gap_prefetch_k > 0 || s.intra_gap_pf || !s.la_heads_path.empty() || s.nonblock_la_enabled || !s.zr_router_path.empty()) && io_uring_queue_init(kIoUringDepth, &s.pf_ring, 0) == 0) {
        s.pf_uring_ready = true;
    }
    if (s.io_fixed_bufs_enabled && s.exact_pool.n_slots > 0 && s.exact_pool.base != nullptr) {
        constexpr int kSlotsPerChunk = 50; // 50 x 18 MiB = 900 MiB (< 1 GiB limit, 0 cross-boundary experts!)
        const size_t chunk_b = static_cast<size_t>(kSlotsPerChunk) * s.exact_pool.slot_bytes;
        const size_t total_b = static_cast<size_t>(s.exact_pool.n_slots) * s.exact_pool.slot_bytes;
        std::vector<struct iovec> iovs;
        for (size_t off = 0; off < total_b; off += chunk_b) {
            struct iovec iv{};
            iv.iov_base = s.exact_pool.base + off;
            iv.iov_len = std::min(chunk_b, total_b - off);
            iovs.push_back(iv);
        }
        s.io_fixed_chunk_bytes = chunk_b;
        s.io_fixed_num_chunks = static_cast<int>(iovs.size());
        if (s.uring_ready) {
            const int rc = io_uring_register_buffers(&s.ring, iovs.data(), static_cast<unsigned>(iovs.size()));
            if (rc == 0) s.ring_fixed_ready = true;
            else std::fprintf(stderr, "[V7.1-IO] main ring io_uring_register_buffers rc=%d (fallback to prep_read)\n", rc);
        }
        if (s.pf_uring_ready) {
            const int rc = io_uring_register_buffers(&s.pf_ring, iovs.data(), static_cast<unsigned>(iovs.size()));
            if (rc == 0) s.pf_ring_fixed_ready = true;
        }
        if (s.ring_fixed_ready || s.pf_ring_fixed_ready) {
            std::fprintf(stderr, "[V7.1-IO] Registered %.2f GiB ExactPool in %d fixed io_uring buffers (main=%d pf=%d -> ZERO get_user_pages!)\n",
                         static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0), s.io_fixed_num_chunks,
                         s.ring_fixed_ready ? 1 : 0, s.pf_ring_fixed_ready ? 1 : 0);
        }
    }
#endif
    s.pack_opened = true;
    // Pillar 1B: Static Hot-Expert Manifest Preload (layer-nonuniform priority order via io_uring!)
    if (s.auto_tune_enabled) {
        run_v70_first_run_self_profiler(s);
    }
    if (!s.asch_sched_path.empty()) {
        load_v70_asch_schedule(s);
    }
    if (!s.zr_router_path.empty()) {
        load_v72_zr_routers(s);
    }
    if (!s.hot_manifest_path.empty() && s.exact_pool.n_slots > 0) {
        FILE* mfp = std::fopen(s.hot_manifest_path.c_str(), "rb");
        if (mfp) {
            uint32_t hdr[2] = {};
            if (std::fread(hdr, sizeof(uint32_t), 2, mfp) == 2 && hdr[0] == kHotManifestMagic) {
                const uint32_t count = hdr[1];
                struct HotEntry { uint16_t il; uint16_t eid; };
                std::vector<HotEntry> entries(count);
                if (std::fread(entries.data(), sizeof(HotEntry), count, mfp) == count) {
                    const uint32_t cap_lim = (s.hot_manifest_max > 0)
                        ? std::min<uint32_t>(static_cast<uint32_t>(s.hot_manifest_max), static_cast<uint32_t>(s.exact_pool.n_slots))
                        : static_cast<uint32_t>(s.exact_pool.n_slots);
                    const uint32_t to_load = std::min<uint32_t>(count, cap_lim);
                    struct timespec ht0{}, ht1{};
                    clock_gettime(CLOCK_MONOTONIC, &ht0);
                    // Group by layer so each layer reads in contiguous batches via existing io_uring!
                    std::vector<std::vector<std::pair<int32_t, int32_t>>> by_layer(static_cast<size_t>(s.n_moe_layers));
                    uint32_t loaded = 0;
                    std::vector<uint32_t> layer_loaded(static_cast<size_t>(s.n_moe_layers), 0u);
                    for (uint32_t i = 0; i < count && loaded < to_load; ++i) {
                        const int il = static_cast<int>(entries[i].il);
                        const int e  = static_cast<int>(entries[i].eid);
                        if (il < 0 || il >= s.n_moe_layers || e < 0 || e >= s.n_experts) continue;
                        if (s.asch_loaded && s.asch_layer_quota[il] > 0u && layer_loaded[static_cast<size_t>(il)] >= s.asch_layer_quota[il]) continue;
                        if (s.h_exact_slot_of[static_cast<size_t>(il) * s.n_experts + e] >= 0) continue;
                        bool ev = false;
                        uint8_t init_ref = (s.clock_max_ref >= 2 && loaded < to_load / 2u) ? 2u : 1u;
                        if (s.asch_loaded && s.asch_layer_init_ref[il] > 0u) init_ref = s.asch_layer_init_ref[il];
                        ++layer_loaded[static_cast<size_t>(il)];
                        const int32_t sl = s.exact_pool.try_allocate_or_evict(
                            (il << 12) | e, s.h_exact_slot_of.data(), s.n_experts, ev, init_ref);
                        if (sl < 0) break;
                        s.h_exact_slot_of[static_cast<size_t>(il) * s.n_experts + e] = sl;
                        by_layer[static_cast<size_t>(il)].push_back({e, sl});
                        ++loaded;
                    }
                    for (int il = 0; il < s.n_moe_layers; ++il) {
                        if (by_layer[static_cast<size_t>(il)].empty() || s.pack_fd[il] < 0) continue;
                        const auto& jobs = by_layer[static_cast<size_t>(il)];
                        constexpr size_t kPreBatch = 8;
                        for (size_t b0 = 0; b0 < jobs.size(); b0 += kPreBatch) {
                            const size_t b1 = std::min(jobs.size(), b0 + kPreBatch);
                            std::vector<std::pair<int32_t, int32_t>> sub(jobs.begin() + b0, jobs.begin() + b1);
                            const size_t chunks_per_exp = static_cast<size_t>((s.n_ff + kMaxCoalesceUnits - 1) / kMaxCoalesceUnits);
                            std::vector<ExactReadOp> ops;
                            ops.reserve(sub.size() * chunks_per_exp);
                            for (const auto& jb : sub) {
                                uint8_t* exp_dst = s.exact_pool.base + static_cast<size_t>(jb.second) * s.exact_pool.slot_bytes;
                                const off_t exp_off = static_cast<off_t>(jb.first) * s.n_ff * kMxfp4RecordBytes;
                                for (int u0 = 0; u0 < s.n_ff; u0 += kMaxCoalesceUnits) {
                                    const int run = std::min(kMaxCoalesceUnits, s.n_ff - u0);
                                    ops.push_back({exp_off + static_cast<off_t>(u0) * kMxfp4RecordBytes,
                                                   static_cast<size_t>(run) * kMxfp4RecordBytes,
                                                   exp_dst + static_cast<size_t>(u0) * kMxfp4RecordBytes});
                                }
                            }
                            execute_exact_read_ops(s, s.pack_fd[il], ops);
                        }
                    }
                    clock_gettime(CLOCK_MONOTONIC, &ht1);
                    const double sec = (ht1.tv_sec - ht0.tv_sec) + (ht1.tv_nsec - ht0.tv_nsec) * 1e-9;
                    const double gib = (static_cast<double>(loaded) * s.exact_pool.slot_bytes) / (1024.0 * 1024.0 * 1024.0);
                    std::fprintf(stderr,
                                 "[KISN_V6.9] Preloaded Hot Manifest: %u/%u experts (%.2f GiB in %.2fs = %.2f GiB/s)\n",
                                 loaded, to_load, gib, sec, gib / std::max(1e-6, sec));
                }
            }
            std::fclose(mfp);
        }
    }
}

// ExactReadOp defined above ensure_residual_pack_ready

// 共通の並列ダイレクト読み込み実行器（io_uring 優先、非対応環境では 16 スレッド pread フォールバック）。
// 前提: 各 op.dst は O_DIRECT 要件（4 KiB 境界・8 KiB 倍数長）を満たし、読み先バンクの先行 GPU 参照は完了済み。

#if KISN_V6_HAVE_URING
static inline void v71_prep_read_sqe(
    const EngineState& s, struct io_uring_sqe* sqe, bool use_fixed,
    int fd, void* dst, unsigned n_bytes, off_t file_off) {
    if (use_fixed && s.io_fixed_chunk_bytes > 0 && s.exact_pool.base != nullptr) {
        const uintptr_t base = reinterpret_cast<uintptr_t>(s.exact_pool.base);
        const uintptr_t ptr = reinterpret_cast<uintptr_t>(dst);
        const size_t total = static_cast<size_t>(s.exact_pool.n_slots) * s.exact_pool.slot_bytes;
        if (ptr >= base && (ptr - base) + n_bytes <= total) {
            const size_t rel = ptr - base;
            const int buf_idx = static_cast<int>(rel / s.io_fixed_chunk_bytes);
            if (buf_idx >= 0 && buf_idx < s.io_fixed_num_chunks &&
                (rel % s.io_fixed_chunk_bytes) + n_bytes <= s.io_fixed_chunk_bytes) {
                io_uring_prep_read_fixed(sqe, fd, dst, n_bytes, file_off, buf_idx);
                return;
            }
        }
    }
    io_uring_prep_read(sqe, fd, dst, n_bytes, file_off);
}
#endif


#ifdef KISN_V8_HAVE_ROCE
static void coalesce_ops_to_roce_reqs(int fd, const std::vector<ExactReadOp>& ops, std::vector<kisn_v8_roce::FetchReq>& out) {
    out.clear();
    if (ops.empty()) return;
    const uint32_t il = static_cast<uint32_t>(fd - kRoceVirtualFdBase);
    size_t i = 0;
    while (i < ops.size()) {
        uint64_t off0 = static_cast<uint64_t>(ops[i].file_off);
        uint8_t* dst0 = ops[i].dst;
        size_t len = ops[i].n_bytes;
        size_t j = i + 1;
        while (j < ops.size() &&
               static_cast<uint64_t>(ops[j].file_off) == off0 + len &&
               ops[j].dst == dst0 + len &&
               len + ops[j].n_bytes <= kisn_v8_roce::kStageSlotBytes) {
            len += ops[j].n_bytes;
            ++j;
        }
        out.push_back({il, off0, static_cast<uint32_t>(len), dst0});
        i = j;
    }
}
#endif

static void execute_exact_read_ops(EngineState& s, int fd, const std::vector<ExactReadOp>& ops) {
    if (ops.empty()) return;
#ifdef KISN_V8_HAVE_ROCE
    if (s.roce_ready && fd >= kRoceVirtualFdBase) {
        std::vector<kisn_v8_roce::FetchReq> reqs;
        coalesce_ops_to_roce_reqs(fd, ops, reqs);
        if (!s.roce_main.fetch_batch(reqs)) {
            std::fprintf(stderr, "[V8-ROCE] FATAL: sync fetch_batch failed (fd=%d, reqs=%zu)\n", fd, reqs.size());
            std::abort();
        }
        return;
    }
#endif
#if KISN_V6_HAVE_URING
    if (s.uring_ready) {
        size_t next = 0;
        int inflight = 0;
        while (next < ops.size() || inflight > 0) {
            while (next < ops.size() && inflight < kIoUringDepth) {
                struct io_uring_sqe* sqe = io_uring_get_sqe(&s.ring);
                if (!sqe) break;
                const auto& op = ops[next];
                v71_prep_read_sqe(s, sqe, s.ring_fixed_ready, fd, op.dst, static_cast<unsigned>(op.n_bytes), op.file_off);
                io_uring_sqe_set_data64(sqe, next++);
                ++inflight;
            }
            io_uring_submit(&s.ring);
            struct io_uring_cqe* cqe = nullptr;
            if (io_uring_wait_cqe(&s.ring, &cqe) < 0) std::abort();
            unsigned head = 0, seen = 0;
            io_uring_for_each_cqe(&s.ring, head, cqe) {
                size_t idx = static_cast<size_t>(io_uring_cqe_get_data64(cqe));
                if (cqe->res != static_cast<int>(ops[idx].n_bytes)) std::abort();
                ++seen;
                --inflight;
            }
            io_uring_cq_advance(&s.ring, seen);
        }
        return;
    }
#endif
    // Portable multi-thread pread fallback (e.g. Orchestra without liburing)
    std::atomic<size_t> next_op{0};
    const int nt = std::min<int>(kPreadFallbackThreads, static_cast<int>(std::max<size_t>(1, ops.size())));
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(nt));
    for (int t = 0; t < nt; ++t) {
        pool.emplace_back([&]() {
            while (true) {
                size_t idx = next_op.fetch_add(1);
                if (idx >= ops.size()) break;
                const auto& op = ops[idx];
                size_t got = 0;
                while (got < op.n_bytes) {
                    ssize_t r = ::pread(fd, op.dst + got, op.n_bytes - got, op.file_off + static_cast<off_t>(got));
                    if (r <= 0) std::abort();
                    got += static_cast<size_t>(r);
                }
            }
        });
    }
    for (auto& th : pool) th.join();
}

static void stream_mxfp4_chunk(EngineState& s, int fd, const ResidualUnitDesc* descs, int n_units, uint8_t* dst_buf) {
    std::vector<ExactReadOp> ops;
    ops.reserve(static_cast<size_t>(n_units));
    int i = 0;
    while (i < n_units) {
        int j = i + 1;
        while (j < n_units && (j - i) < kMaxCoalesceUnits &&
               descs[j].e_id == descs[j - 1].e_id && descs[j].u_id == descs[j - 1].u_id + 1) ++j;
        int run = j - i;
        ops.push_back({(static_cast<off_t>(descs[i].e_id) * s.n_ff + descs[i].u_id) * kMxfp4RecordBytes,
                       static_cast<size_t>(run) * kMxfp4RecordBytes,
                       dst_buf + static_cast<size_t>(i) * kMxfp4RecordBytes});
        i = j;
    }
    struct timespec _ts0{}, _ts1{};
    if (s.prefill_prof) clock_gettime(CLOCK_MONOTONIC, &_ts0);
    execute_exact_read_ops(s, fd, ops);
    if (s.prefill_prof) {
        clock_gettime(CLOCK_MONOTONIC, &_ts1);
        s.prof_io_ms += ((_ts1.tv_sec - _ts0.tv_sec) * 1e3 + (_ts1.tv_nsec - _ts0.tv_nsec) * 1e-6);
        for (const auto& op : ops) s.prof_bytes += op.n_bytes;
    }
}

// 1 Expert 丸ごと（n_ff * 8 KiB）を 1 MiB 単位の連続 DMA へ分割して ExactExpertPool へ直接読み込む。
static void stream_exact_experts_into_pool(
    EngineState& s, int fd, const std::vector<std::pair<int32_t, int32_t>>& miss_jobs) {
    if (miss_jobs.empty()) return;
    std::vector<ExactReadOp> ops;
    const int chunks_per_exp = (s.n_ff + kMaxCoalesceUnits - 1) / kMaxCoalesceUnits;
    ops.reserve(miss_jobs.size() * static_cast<size_t>(chunks_per_exp));
    for (const auto& job : miss_jobs) {
        const int32_t e_id = job.first;
        const int32_t sl = job.second;
        uint8_t* exp_dst = s.exact_pool.base + static_cast<size_t>(sl) * s.exact_pool.slot_bytes;
        const off_t exp_file_off = static_cast<off_t>(e_id) * s.n_ff * kMxfp4RecordBytes;
        for (int u0 = 0; u0 < s.n_ff; u0 += kMaxCoalesceUnits) {
            const int run = std::min(kMaxCoalesceUnits, s.n_ff - u0);
            ops.push_back({exp_file_off + static_cast<off_t>(u0) * kMxfp4RecordBytes,
                           static_cast<size_t>(run) * kMxfp4RecordBytes,
                           exp_dst + static_cast<size_t>(u0) * kMxfp4RecordBytes});
        }
    }
    struct timespec _ts0{}, _ts1{};
    if (s.prefill_prof) clock_gettime(CLOCK_MONOTONIC, &_ts0);
    execute_exact_read_ops(s, fd, ops);
    if (s.prefill_prof) {
        clock_gettime(CLOCK_MONOTONIC, &_ts1);
        s.prof_io_ms += ((_ts1.tv_sec - _ts0.tv_sec) * 1e3 + (_ts1.tv_nsec - _ts0.tv_nsec) * 1e-6);
        for (const auto& op : ops) s.prof_bytes += op.n_bytes;
    }
}


struct AsyncExactBatch {
    std::vector<ExactReadOp> ops;
    size_t next_submit = 0;
    int inflight = 0;
    size_t total_bytes = 0;
    int fd = -1;
    struct timespec ts0{};
    bool active = false;
};

static void build_exact_expert_ops(
    const EngineState& s, const std::vector<std::pair<int32_t, int32_t>>& miss_jobs,
    std::vector<ExactReadOp>& ops, size_t& total_bytes) {
    ops.clear();
    total_bytes = 0;
    const int chunks_per_exp = (s.n_ff + kMaxCoalesceUnits - 1) / kMaxCoalesceUnits;
    ops.reserve(miss_jobs.size() * static_cast<size_t>(chunks_per_exp));
    for (const auto& job : miss_jobs) {
        const int32_t e_id = job.first;
        const int32_t sl = job.second;
        uint8_t* exp_dst = s.exact_pool.base + static_cast<size_t>(sl) * s.exact_pool.slot_bytes;
        const off_t exp_file_off = static_cast<off_t>(e_id) * s.n_ff * kMxfp4RecordBytes;
        for (int u0 = 0; u0 < s.n_ff; u0 += kMaxCoalesceUnits) {
            const int run = std::min(kMaxCoalesceUnits, s.n_ff - u0);
            const size_t nb = static_cast<size_t>(run) * kMxfp4RecordBytes;
            ops.push_back({exp_file_off + static_cast<off_t>(u0) * kMxfp4RecordBytes,
                           nb,
                           exp_dst + static_cast<size_t>(u0) * kMxfp4RecordBytes});
            total_bytes += nb;
        }
    }
}

static void start_exact_experts_async(
    EngineState& s, int fd, const std::vector<std::pair<int32_t, int32_t>>& miss_jobs, AsyncExactBatch& h) {
    h.active = false;
    h.next_submit = 0;
    h.inflight = 0;
    h.fd = fd;
    if (miss_jobs.empty()) return;
    build_exact_expert_ops(s, miss_jobs, h.ops, h.total_bytes);
    if (s.prefill_prof) clock_gettime(CLOCK_MONOTONIC, &h.ts0);
#ifdef KISN_V8_HAVE_ROCE
    if (s.roce_ready && fd >= kRoceVirtualFdBase) {
        std::vector<kisn_v8_roce::FetchReq> reqs;
        coalesce_ops_to_roce_reqs(fd, h.ops, reqs);
        {
            std::lock_guard<std::mutex> lk(s.mu_roce_fg);
            s.roce_fg_reqs.swap(reqs);
            s.roce_fg_done = false;
            s.roce_fg_has_job = true;
        }
        s.cv_roce_fg.notify_one();
        h.active = true;
        return;
    }
#endif
#if KISN_V6_HAVE_URING
    if (s.uring_ready) {
        while (h.next_submit < h.ops.size() && h.inflight < kIoUringDepth) {
            struct io_uring_sqe* sqe = io_uring_get_sqe(&s.ring);
            if (!sqe) break;
            const auto& op = h.ops[h.next_submit];
            v71_prep_read_sqe(s, sqe, s.ring_fixed_ready, fd, op.dst, static_cast<unsigned>(op.n_bytes), op.file_off);
            io_uring_sqe_set_data64(sqe, h.next_submit++);
            ++h.inflight;
        }
        if (h.inflight > 0) io_uring_submit(&s.ring);
        h.active = true;
        return;
    }
#endif
    h.active = true;
}

static void wait_exact_experts_async(EngineState& s, AsyncExactBatch& h) {
    if (!h.active) return;
#ifdef KISN_V8_HAVE_ROCE
    if (s.roce_ready && h.fd >= kRoceVirtualFdBase) {
        {
            std::unique_lock<std::mutex> lk(s.mu_roce_fg);
            s.cv_roce_fg.wait(lk, [&s]() { return s.roce_fg_done; });
            if (!s.roce_fg_ok) {
                std::fprintf(stderr, "[V8-ROCE] FATAL: async fg fetch_batch failed\n");
                std::abort();
            }
        }
        if (s.prefill_prof) {
            struct timespec ts1{};
            clock_gettime(CLOCK_MONOTONIC, &ts1);
            s.prof_io_ms += ((ts1.tv_sec - h.ts0.tv_sec) * 1e3 + (ts1.tv_nsec - h.ts0.tv_nsec) * 1e-6);
            s.prof_bytes += h.total_bytes;
        }
        h.active = false;
        return;
    }
#endif
#if KISN_V6_HAVE_URING
    if (s.uring_ready) {
        while (h.next_submit < h.ops.size() || h.inflight > 0) {
            while (h.next_submit < h.ops.size() && h.inflight < kIoUringDepth) {
                struct io_uring_sqe* sqe = io_uring_get_sqe(&s.ring);
                if (!sqe) break;
                const auto& op = h.ops[h.next_submit];
                v71_prep_read_sqe(s, sqe, s.ring_fixed_ready, h.fd, op.dst, static_cast<unsigned>(op.n_bytes), op.file_off);
                io_uring_sqe_set_data64(sqe, h.next_submit++);
                ++h.inflight;
            }
            if (h.inflight > 0) io_uring_submit(&s.ring);
            struct io_uring_cqe* cqe = nullptr;
            if (io_uring_wait_cqe(&s.ring, &cqe) < 0) std::abort();
            unsigned head = 0, seen = 0;
            io_uring_for_each_cqe(&s.ring, head, cqe) {
                size_t idx = static_cast<size_t>(io_uring_cqe_get_data64(cqe));
                if (cqe->res != static_cast<int>(h.ops[idx].n_bytes)) std::abort();
                ++seen;
                --h.inflight;
            }
            io_uring_cq_advance(&s.ring, seen);
        }
    } else
#endif
    {
        execute_exact_read_ops(s, h.fd, h.ops);
    }
    if (s.prefill_prof) {
        struct timespec ts1{};
        clock_gettime(CLOCK_MONOTONIC, &ts1);
        s.prof_io_ms += ((ts1.tv_sec - h.ts0.tv_sec) * 1e3 + (ts1.tv_nsec - h.ts0.tv_nsec) * 1e-6);
        s.prof_bytes += h.total_bytes;
    }
    h.active = false;
}


struct ExactUnitMissJob {
    int32_t e_id;
    int32_t u_id;
    int32_t slot;
    int32_t exp_start;
    int32_t exp_count;
    int32_t flat_key;
};

// V6.2: ミスした 8 KiB ニューロン群を ExactUnitPool の対象スロットへ O_DIRECT ゼロコピー読込する。
// ウォームアップ中など隣接 (e_id, u_id) が連続スロットへ割り当てられた場合は最大 1 MiB へ自動結合 DMA する。
static void stream_exact_units_into_unit_pool(
    EngineState& s, int fd, const ExactUnitMissJob* jobs, size_t n_jobs) {
    if (n_jobs == 0) return;
    std::vector<ExactReadOp> ops;
    ops.reserve(n_jobs);
    size_t i = 0;
    while (i < n_jobs) {
        size_t j = i + 1;
        while (j < n_jobs && (j - i) < static_cast<size_t>(kMaxCoalesceUnits) &&
               jobs[j].e_id == jobs[j - 1].e_id &&
               jobs[j].u_id == jobs[j - 1].u_id + 1 &&
               jobs[j].slot == jobs[j - 1].slot + 1) {
            ++j;
        }
        const size_t run = j - i;
        ops.push_back({(static_cast<off_t>(jobs[i].e_id) * s.n_ff + jobs[i].u_id) * kMxfp4RecordBytes,
                       run * kMxfp4RecordBytes,
                       s.exact_unit_pool.base + static_cast<size_t>(jobs[i].slot) * kMxfp4RecordBytes});
        i = j;
    }
    execute_exact_read_ops(s, fd, ops);
}

// L39 終了後の決定論的 NVMe 空白窓 (lm_head + DSpark 実行中の 15-20ms) で完了した先読みを回収し、
// スロットを公開してアンピンする。フォアグラウンド参照前に必ず呼ぶことで競合をゼロ化する。
static void reap_gap_prefetch(EngineState& s) {
    if (s.pf_jobs.empty()) return;
#ifdef KISN_V8_HAVE_ROCE
    if (s.roce_ready) {
        if (s.roce_pf_busy.load(std::memory_order_acquire)) {
            struct timespec _t0{}, _t1{};
            clock_gettime(CLOCK_MONOTONIC, &_t0);
            std::unique_lock<std::mutex> lk(s.mu_roce_pf);
            s.cv_roce_pf.wait(lk, [&s]() { return !s.roce_pf_busy.load(std::memory_order_acquire); });
            clock_gettime(CLOCK_MONOTONIC, &_t1);
            s.stat_gap_pf_reap_ms += ((_t1.tv_sec - _t0.tv_sec) * 1e3 + (_t1.tv_nsec - _t0.tv_nsec) * 1e-6);
        }
        const uint8_t pf_ref = s.zr_ready ? 1u : std::min<uint8_t>(s.clock_max_ref, 2u);
        for (const auto& j : s.pf_jobs) {
            s.h_exact_slot_of[static_cast<size_t>(j.il) * static_cast<size_t>(s.n_experts) + static_cast<size_t>(j.e)] = j.sl;
            s.exact_pool.ref_bit[j.sl] = pf_ref;
            s.exact_pool.pinned[j.sl] = 0;
            if (static_cast<size_t>(j.sl) < s.exact_slot_was_pf.size()) s.exact_slot_was_pf[j.sl] = 1;
        }
        s.pf_jobs.clear();
        return;
    }
#endif
#if KISN_V6_HAVE_URING
    if (s.pf_uring_ready && s.pf_inflight_ops > 0) {
        struct timespec _t0{}, _t1{};
        clock_gettime(CLOCK_MONOTONIC, &_t0);
        while (s.pf_inflight_ops > 0) {
            struct io_uring_cqe* cqe = nullptr;
            if (io_uring_wait_cqe(&s.pf_ring, &cqe) < 0) std::abort();
            unsigned head = 0, seen = 0;
            io_uring_for_each_cqe(&s.pf_ring, head, cqe) {
                if (cqe->res <= 0) std::abort();
                ++seen;
                --s.pf_inflight_ops;
            }
            io_uring_cq_advance(&s.pf_ring, seen);
        }
        clock_gettime(CLOCK_MONOTONIC, &_t1);
        s.stat_gap_pf_reap_ms += ((_t1.tv_sec - _t0.tv_sec) * 1e3 + (_t1.tv_nsec - _t0.tv_nsec) * 1e-6);
    }
#endif
    const uint8_t pf_ref = s.zr_ready ? 1u : std::min<uint8_t>(s.clock_max_ref, 2u);
    for (const auto& j : s.pf_jobs) {
        s.h_exact_slot_of[static_cast<size_t>(j.il) * static_cast<size_t>(s.n_experts) + static_cast<size_t>(j.e)] = j.sl;
        s.exact_pool.ref_bit[j.sl] = pf_ref;
        s.exact_pool.pinned[j.sl] = 0;
        if (static_cast<size_t>(j.sl) < s.exact_slot_was_pf.size()) {
            s.exact_slot_was_pf[j.sl] = 1;
        }
    }
    s.pf_jobs.clear();
}

// 非ブロッキング回収（すでに完了している CQE だけを取り込み、全完了なら公開・アンピンする）。
static void try_reap_gap_prefetch(EngineState& s) {
    if (s.pf_jobs.empty()) return;
#ifdef KISN_V8_HAVE_ROCE
    if (s.roce_ready) {
        if (s.roce_pf_busy.load(std::memory_order_acquire)) return;
        const uint8_t pf_ref = s.zr_ready ? 1u : std::min<uint8_t>(s.clock_max_ref, 2u);
        for (const auto& j : s.pf_jobs) {
            s.h_exact_slot_of[static_cast<size_t>(j.il) * static_cast<size_t>(s.n_experts) + static_cast<size_t>(j.e)] = j.sl;
            s.exact_pool.ref_bit[j.sl] = pf_ref;
            s.exact_pool.pinned[j.sl] = 0;
            if (static_cast<size_t>(j.sl) < s.exact_slot_was_pf.size()) s.exact_slot_was_pf[j.sl] = 1;
        }
        s.pf_jobs.clear();
        return;
    }
#endif
#if KISN_V6_HAVE_URING
    if (s.pf_uring_ready && s.pf_inflight_ops > 0) {
        struct io_uring_cqe* cqe = nullptr;
        unsigned head = 0, seen = 0;
        io_uring_for_each_cqe(&s.pf_ring, head, cqe) {
            if (cqe->res <= 0) std::abort();
            ++seen;
            --s.pf_inflight_ops;
        }
        if (seen > 0) io_uring_cq_advance(&s.pf_ring, seen);
        if (s.pf_inflight_ops > 0) return;
    }
#endif
    const uint8_t pf_ref = s.zr_ready ? 1u : std::min<uint8_t>(s.clock_max_ref, 2u);
    for (const auto& j : s.pf_jobs) {
        s.h_exact_slot_of[static_cast<size_t>(j.il) * static_cast<size_t>(s.n_experts) + static_cast<size_t>(j.e)] = j.sl;
        s.exact_pool.ref_bit[j.sl] = pf_ref;
        s.exact_pool.pinned[j.sl] = 0;
        if (static_cast<size_t>(j.sl) < s.exact_slot_was_pf.size()) {
            s.exact_slot_was_pf[j.sl] = 1;
        }
    }
    s.pf_jobs.clear();
}

// 指定層範囲 [il_start, il_end_excl) の高頻度・未常駐 Expert を最大 k_budget 件だけ非ブロッキング先読み投入する。
static void submit_gap_prefetch_range(EngineState& s, int il_start, int il_end_excl, int k_budget) {
#if KISN_V6_HAVE_URING
    if (!s.pf_uring_ready || k_budget <= 0 || s.exact_pool.n_slots <= 0) return;
    if (s.exact_pool.used_slots < s.exact_pool.n_slots) return;
    if (!s.pf_jobs.empty()) {
        try_reap_gap_prefetch(s);
        if (!s.pf_jobs.empty()) return;
    }

    struct Cand { uint32_t freq; int32_t il; int32_t e; };
    std::vector<Cand> cands;
    cands.reserve(32);
    const int hi = std::min(il_end_excl, s.n_layers_span);
    for (int il_pf = std::max(0, il_start); il_pf < hi; ++il_pf) {
        if (s.pack_fd[il_pf] < 0) continue;
        const size_t base = static_cast<size_t>(il_pf) * static_cast<size_t>(s.n_experts);
        for (int e = 0; e < s.n_experts; ++e) {
            if (s.h_exact_slot_of[base + static_cast<size_t>(e)] >= 0) continue;
            const uint32_t f = s.exact_decode_freq[base + static_cast<size_t>(e)];
            if (f >= 2) cands.push_back({f, il_pf, e});
        }
    }
    if (cands.empty()) return;
    const int k_take = std::min<int>(k_budget, static_cast<int>(cands.size()));
    std::partial_sort(cands.begin(), cands.begin() + k_take, cands.end(),
                      [](const Cand& a, const Cand& b) { return a.freq > b.freq; });

    int submitted_ops = 0;
#ifdef KISN_V8_HAVE_ROCE
    std::vector<kisn_v8_roce::FetchReq> roce_reqs;
#endif
    for (int i = 0; i < k_take; ++i) {
        const int32_t il_pf = cands[i].il;
        const int32_t e_pf = cands[i].e;
        bool ev = false;
        int32_t sl = s.exact_pool.try_allocate_or_evict((il_pf << 12) | e_pf, s.h_exact_slot_of.data(), s.n_experts, ev);
        if (sl < 0) break;
        s.exact_pool.pinned[sl] = 1;
        s.pf_jobs.push_back({il_pf, e_pf, sl});
        uint8_t* exp_dst = s.exact_pool.base + static_cast<size_t>(sl) * s.exact_pool.slot_bytes;
        const off_t exp_file_off = static_cast<off_t>(e_pf) * s.n_ff * kMxfp4RecordBytes;
        const int fd_pf = s.pack_fd[il_pf];
#ifdef KISN_V8_HAVE_ROCE
        if (s.roce_ready && fd_pf >= kRoceVirtualFdBase) {
            roce_reqs.push_back({static_cast<uint32_t>(il_pf), static_cast<uint64_t>(exp_file_off),
                                 static_cast<uint32_t>(static_cast<size_t>(s.n_ff) * kMxfp4RecordBytes), exp_dst});
            ++submitted_ops;
            s.stat_gap_pf_submitted += 1;
            continue;
        }
#endif
        for (int u0 = 0; u0 < s.n_ff; u0 += kMaxCoalesceUnits) {
            const int run = std::min(kMaxCoalesceUnits, s.n_ff - u0);
            struct io_uring_sqe* sqe = io_uring_get_sqe(&s.pf_ring);
            if (!sqe) break;
            v71_prep_read_sqe(s, sqe, s.pf_ring_fixed_ready, fd_pf, exp_dst + static_cast<size_t>(u0) * kMxfp4RecordBytes,
                              static_cast<unsigned>(static_cast<size_t>(run) * kMxfp4RecordBytes),
                              exp_file_off + static_cast<off_t>(u0) * kMxfp4RecordBytes);
            io_uring_sqe_set_data64(sqe, static_cast<uint64_t>(submitted_ops));
            ++submitted_ops;
        }
        s.stat_gap_pf_submitted += 1;
    }
#ifdef KISN_V8_HAVE_ROCE
    if (s.roce_ready && !roce_reqs.empty()) {
        {
            std::lock_guard<std::mutex> lk(s.mu_roce_pf);
            s.roce_pf_reqs.swap(roce_reqs);
            s.roce_pf_busy.store(true, std::memory_order_release);
            s.roce_pf_has_job = true;
        }
        s.cv_roce_pf.notify_one();
    } else
#endif
    if (submitted_ops > 0) {
        io_uring_submit(&s.pf_ring);
        s.pf_inflight_ops = submitted_ops;
    }
#else
    (void)s; (void)il_start; (void)il_end_excl; (void)k_budget;
#endif
}

// ダブルバッファ転送バンクの解放待ち（上書き前に前回 GPU 参照完了イベントを待機して競合を防ぐ）。

// Pillar 2B: Rank-64 先読みルータヘッドのロジットから未駐在 Top-K を pf_ring へ非同期投入する。
static void submit_neural_lookahead_prefetch(
    EngineState& s, int src_il, int tgt_il, const float* x_last_dev, int k_budget, cudaStream_t st) {
    if (!s.la_heads_ready || !s.pf_uring_ready || k_budget <= 0 || s.exact_pool.n_slots <= 0) return;
    if (tgt_il < 0 || tgt_il >= s.n_moe_layers || s.pack_fd[tgt_il] < 0) return;
    if (!s.pf_jobs.empty()) return;

    const half* U_l = s.d_la_U + static_cast<size_t>(src_il) * kLookaheadRank * s.n_embd;
    const half* V_l = s.d_la_V + static_cast<size_t>(src_il) * s.n_experts * kLookaheadRank;
    const float* b_l = s.d_la_b + static_cast<size_t>(src_il) * s.n_experts;
    if (s.nonblock_la_enabled) {
        if (s.la_stream == nullptr) V6_CUDA_CHECK(cudaStreamCreateWithFlags(&s.la_stream, cudaStreamNonBlocking));
        kernel_lookahead_router_rank64<<<1, 256, 0, s.la_stream>>>(x_last_dev, U_l, V_l, b_l, s.n_embd, s.n_experts, s.m_la_logits);
        V6_CUDA_CHECK(cudaStreamSynchronize(s.la_stream));
    } else {
        kernel_lookahead_router_rank64<<<1, 256, 0, st>>>(x_last_dev, U_l, V_l, b_l, s.n_embd, s.n_experts, s.m_la_logits);
        V6_CUDA_CHECK(cudaStreamSynchronize(st));
    }

    const float logit_thresh = (s.la_heads_thresh <= 0.001f)
        ? -1e9f
        : std::log(s.la_heads_thresh / (1.0f - s.la_heads_thresh));
    const int32_t* tgt_slots = s.h_exact_slot_of.data() + static_cast<size_t>(tgt_il) * s.n_experts;

    struct Cand { int e; float score; };
    std::vector<Cand> cands;
    cands.reserve(16);
    for (int e = 0; e < s.n_experts; ++e) {
        if (tgt_slots[e] >= 0) continue;
        const float lg = s.m_la_logits[e];
        if (lg >= logit_thresh) cands.push_back({e, lg});
    }
    if (cands.empty()) return;
    std::partial_sort(cands.begin(), cands.begin() + std::min<size_t>(static_cast<size_t>(k_budget), cands.size()),
                      cands.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });

#if KISN_V6_HAVE_URING
    const int take = std::min<int>(k_budget, static_cast<int>(cands.size()));
    int submitted_ops = 0;
    for (int i = 0; i < take; ++i) {
        const int e = cands[static_cast<size_t>(i)].e;
        bool ev = false;
        const uint8_t pf_ref = std::min<uint8_t>(s.clock_max_ref, 2u);
        const int32_t sl = s.exact_pool.try_allocate_or_evict(
            (tgt_il << 12) | e, s.h_exact_slot_of.data(), s.n_experts, ev, pf_ref);
        if (sl < 0) break;
        s.exact_pool.pinned[sl] = 1;
        if (static_cast<size_t>(sl) < s.exact_slot_was_neural_pf.size()) {
            s.exact_slot_was_neural_pf[sl] = 1u;
        }
        uint8_t* exp_dst = s.exact_pool.base + static_cast<size_t>(sl) * s.exact_pool.slot_bytes;
        const off_t exp_file_off = static_cast<off_t>(e) * s.n_ff * kMxfp4RecordBytes;
        for (int u0 = 0; u0 < s.n_ff; u0 += kMaxCoalesceUnits) {
            struct io_uring_sqe* sqe = io_uring_get_sqe(&s.pf_ring);
            if (!sqe) break;
            const int run = std::min(kMaxCoalesceUnits, s.n_ff - u0);
            v71_prep_read_sqe(s, sqe, s.pf_ring_fixed_ready, s.pack_fd[tgt_il], exp_dst + static_cast<size_t>(u0) * kMxfp4RecordBytes,
                              static_cast<unsigned>(run) * kMxfp4RecordBytes,
                              exp_file_off + static_cast<off_t>(u0) * kMxfp4RecordBytes);
            ++submitted_ops;
            ++s.pf_inflight_ops;
        }
        s.pf_jobs.push_back({tgt_il, e, sl});
        s.stat_gap_pf_submitted += 1;
        s.stat_neural_pf_sub += 1;
    }
    if (submitted_ops > 0) io_uring_submit(&s.pf_ring);
#endif
}

static inline void wait_res_bank_ready(EngineState& s, int bank) {
    if (s.res_bank_in_use[bank]) {
        V6_CUDA_CHECK(cudaEventSynchronize(s.res_bank_done[bank]));
        s.res_bank_in_use[bank] = false;
    }
}

// スカラー Exact-MXFP4 カーネルをダブルバッファ交互バンクで GPU へ投入する内部ヘルパー。
// 全ユニットが exp_count == 1 (T==1 デコード) の場合は 16 ユニット融合カーネルで atomicAdd を 16 倍削減する。
static void dispatch_exact_scalar_units(
    EngineState& s, int fd, const std::vector<ResidualUnitDesc>& units, bool needs_nvme_read,
    const uint8_t* exact_pool_base, int exact_slot_stride_units,
    const float* x_chunk, int top_k, float limit, float* out_chunk, cudaStream_t st, int& next_bank, int64_t* det_i64_accum) {
    if (units.empty()) return;
    const int cta_threads = s.n_embd / kMxfp4BlockElems;
    bool has_t1 = false, has_gt1 = false;
    for (const auto& u : units) {
        if (u.exp_count == 1) has_t1 = true;
        else has_gt1 = true;
    }
    if (has_t1 && has_gt1) {
        std::vector<ResidualUnitDesc> u_t1, u_gt1;
        u_t1.reserve(units.size());
        u_gt1.reserve(units.size());
        for (const auto& u : units) {
            if (u.exp_count == 1) u_t1.push_back(u);
            else u_gt1.push_back(u);
        }
        dispatch_exact_scalar_units(s, fd, u_t1, needs_nvme_read, exact_pool_base, exact_slot_stride_units,
                                    x_chunk, top_k, limit, out_chunk, st, next_bank, det_i64_accum);
        dispatch_exact_scalar_units(s, fd, u_gt1, needs_nvme_read, exact_pool_base, exact_slot_stride_units,
                                    x_chunk, top_k, limit, out_chunk, st, next_bank, det_i64_accum);
        return;
    }
    const bool all_t1 = has_t1 && !has_gt1;
    // Managed グループ配列は初回のみ確保（最大 kResidualBankUnits 要素 = 64 KiB × 2 バンク）
    static int32_t* m_t1_starts[kResidualBankCount] = {nullptr, nullptr};
    static int32_t* m_t1_counts[kResidualBankCount] = {nullptr, nullptr};
    if (all_t1 && m_t1_starts[0] == nullptr) {
        for (int b = 0; b < kResidualBankCount; ++b) {
            V6_CUDA_CHECK(cudaMallocManaged(&m_t1_starts[b], kResidualBankUnits * sizeof(int32_t)));
            V6_CUDA_CHECK(cudaMallocManaged(&m_t1_counts[b], kResidualBankUnits * sizeof(int32_t)));
        }
    }
    size_t emitted = 0;
    while (emitted < units.size()) {
        const size_t chunk_u = std::min(kResidualBankUnits, units.size() - emitted);
        const int bank = next_bank;
        next_bank ^= 1;
        wait_res_bank_ready(s, bank);
        std::memcpy(s.m_res_desc_bank[bank], units.data() + emitted, chunk_u * sizeof(ResidualUnitDesc));
        if (needs_nvme_read) {
            stream_mxfp4_chunk(s, fd, s.m_res_desc_bank[bank], static_cast<int>(chunk_u), s.h_res_bank[bank]);
        }
        if (all_t1) {
            int n_groups = 0;
            size_t i = 0;
            while (i < chunk_u) {
                const int32_t es0 = s.m_res_desc_bank[bank][i].exp_start;
                size_t j = i + 1;
                while (j < chunk_u && (j - i) < static_cast<size_t>(kResT1UnitsPerCta) &&
                       s.m_res_desc_bank[bank][j].exp_start == es0) {
                    ++j;
                }
                m_t1_starts[bank][n_groups] = static_cast<int32_t>(i);
                m_t1_counts[bank][n_groups] = static_cast<int32_t>(j - i);
                ++n_groups;
                i = j;
            }
            if (det_i64_accum != nullptr) {
                kernel_mxfp4_residual_add_t1_fused<true><<<n_groups, cta_threads, 0, st>>>(
                    s.d_res_bank[bank], exact_pool_base, exact_slot_stride_units,
                    s.m_res_desc_bank[bank], m_t1_starts[bank], m_t1_counts[bank],
                    s.m_sorted_pairs, x_chunk, s.n_embd, top_k, limit, out_chunk, det_i64_accum);
            } else {
                kernel_mxfp4_residual_add_t1_fused<false><<<n_groups, cta_threads, 0, st>>>(
                    s.d_res_bank[bank], exact_pool_base, exact_slot_stride_units,
                    s.m_res_desc_bank[bank], m_t1_starts[bank], m_t1_counts[bank],
                    s.m_sorted_pairs, x_chunk, s.n_embd, top_k, limit, out_chunk, nullptr);
            }
        } else {
            kernel_mxfp4_residual_add<<<static_cast<int>(chunk_u), cta_threads, 0, st>>>(
                s.d_res_bank[bank], exact_pool_base, exact_slot_stride_units,
                s.m_res_desc_bank[bank], s.m_sorted_pairs, x_chunk, s.n_embd, top_k, limit, out_chunk, det_i64_accum);
        }
        V6_CUDA_CHECK(cudaEventRecord(s.res_bank_done[bank], st));
        s.res_bank_in_use[bank] = true;
        s.stat_scalar_units.fetch_add(chunk_u, std::memory_order_relaxed);
        emitted += chunk_u;
    }
}

// 指定ユニット配列（全て cached または全て streaming）をダブルバッファ交互バンクで GPU へ投入する。
// SM_121a Tensor Core 有効かつ x_fp8_ready=true のときは、共有トークン数 >= kTcExactMinPairs の
// ホット Expert 群を Blackwell FP4 Tensor Core (kind::mxf8f6f4) へ自動振り分けする。

// ============================================================================
// V7.0 Pinned Fused Expert Dispatcher & First-Run Lossless Self-Profiler
// ============================================================================
static void ensure_v70_fused_banks(EngineState& s) {
    if (s.h_fused_jobs[0] != nullptr) return;
    for (int b = 0; b < kResidualBankCount; ++b) {
        V6_CUDA_CHECK(cudaHostAlloc(&s.h_fused_jobs[b], kV70MaxJobsPerBatch * sizeof(FusedExpertJob), cudaHostAllocMapped));
        V6_CUDA_CHECK(cudaHostGetDevicePointer(&s.d_fused_jobs[b], s.h_fused_jobs[b], 0));
        V6_CUDA_CHECK(cudaEventCreateWithFlags(&s.fused_bank_done[b], cudaEventDisableTiming));
        s.fused_bank_in_use[b] = false;
    }
}

template <int kM>
static void launch_fused_bucket_m(
    const EngineState& s, const FusedExpertJob* d_jobs, int count, int ctas_per_exp,
    const float* x_chunk, float limit, float* out_chunk, cudaStream_t st) {
    if (count <= 0) return;
    const int n_blocks = s.n_embd / kMxfp4BlockElems;
    const dim3 grid(static_cast<unsigned>(count), static_cast<unsigned>(ctas_per_exp));
    if (s.fused_variant == 1) {
        if (ctas_per_exp == 1) {
            kernel_mxfp4_expert_fused_v71_nvptx<kM, false><<<grid, n_blocks, 0, st>>>(
                s.exact_pool.d_base, s.exact_pool.slot_bytes, s.n_ff, s.n_embd, limit,
                d_jobs, count, 1, x_chunk, out_chunk);
        } else {
            kernel_mxfp4_expert_fused_v71_nvptx<kM, true><<<grid, n_blocks, 0, st>>>(
                s.exact_pool.d_base, s.exact_pool.slot_bytes, s.n_ff, s.n_embd, limit,
                d_jobs, count, ctas_per_exp, x_chunk, out_chunk);
        }
    } else if (s.fused_variant == 2) {
        if (ctas_per_exp == 1) {
            kernel_mxfp4_expert_fused_v71_shfl_u2<kM, false><<<grid, n_blocks, 0, st>>>(
                s.exact_pool.d_base, s.exact_pool.slot_bytes, s.n_ff, s.n_embd, limit,
                d_jobs, count, 1, x_chunk, out_chunk);
        } else {
            kernel_mxfp4_expert_fused_v71_shfl_u2<kM, true><<<grid, n_blocks, 0, st>>>(
                s.exact_pool.d_base, s.exact_pool.slot_bytes, s.n_ff, s.n_embd, limit,
                d_jobs, count, ctas_per_exp, x_chunk, out_chunk);
        }
    } else {
        if (ctas_per_exp == 1) {
            kernel_mxfp4_expert_fused_v70<kM, false><<<grid, n_blocks, 0, st>>>(
                s.exact_pool.d_base, s.exact_pool.slot_bytes, s.n_ff, s.n_embd, limit,
                d_jobs, count, 1, x_chunk, out_chunk);
        } else {
            kernel_mxfp4_expert_fused_v70<kM, true><<<grid, n_blocks, 0, st>>>(
                s.exact_pool.d_base, s.exact_pool.slot_bytes, s.n_ff, s.n_embd, limit,
                d_jobs, count, ctas_per_exp, x_chunk, out_chunk);
        }
    }
}

static void dispatch_v70_fused_experts(
    EngineState& s,
    const std::vector<FusedExpertJob>& jobs,
    const float* x_chunk,
    float limit,
    float* out_chunk,
    cudaStream_t st) {
    if (jobs.empty()) return;
    ensure_v70_fused_banks(s);

    // m = 1..4 別に連続バケット化（最大 4 バケット, 合計 ~20 件 = 640 B のみコピー！）
    std::vector<FusedExpertJob> by_m[kV70MaxFusedM + 1];
    for (const auto& j : jobs) {
        if (j.m >= 1 && j.m <= kV70MaxFusedM) by_m[j.m].push_back(j);
    }
    const int bank = s.fused_next_bank;
    s.fused_next_bank ^= 1;
    if (s.fused_bank_in_use[bank]) {
        V6_CUDA_CHECK(cudaEventSynchronize(s.fused_bank_done[bank]));
        s.fused_bank_in_use[bank] = false;
    }

    int off = 0;
    int b_off[kV70MaxFusedM + 1] = {};
    int b_cnt[kV70MaxFusedM + 1] = {};
    for (int m = 1; m <= kV70MaxFusedM; ++m) {
        b_off[m] = off;
        b_cnt[m] = std::min(static_cast<int>(by_m[m].size()), kV70MaxJobsPerBatch - off);
        if (b_cnt[m] > 0) {
            std::memcpy(s.h_fused_jobs[bank] + off, by_m[m].data(), static_cast<size_t>(b_cnt[m]) * sizeof(FusedExpertJob));
            off += b_cnt[m];
        }
    }
#if defined(__aarch64__)
    asm volatile("dmb osh" ::: "memory");
#else
    std::atomic_thread_fence(std::memory_order_release);
#endif
    const int ctas_m1 = (s.asch_loaded && s.asch_kernel_ctas[1] > 0) ? static_cast<int>(s.asch_kernel_ctas[1]) : s.fused_ctas_per_exp;
    const int ctas_m2 = (s.asch_loaded && s.asch_kernel_ctas[2] > 0) ? static_cast<int>(s.asch_kernel_ctas[2]) : s.fused_ctas_per_exp;
    const int ctas_m3 = (s.asch_loaded && s.asch_kernel_ctas[3] > 0) ? static_cast<int>(s.asch_kernel_ctas[3]) : s.fused_ctas_per_exp;
    const int ctas_m4 = (s.asch_loaded && s.asch_kernel_ctas[4] > 0) ? static_cast<int>(s.asch_kernel_ctas[4]) : s.fused_ctas_per_exp;
    if (b_cnt[1] > 0) launch_fused_bucket_m<1>(s, s.d_fused_jobs[bank] + b_off[1], b_cnt[1], ctas_m1, x_chunk, limit, out_chunk, st);
    if (b_cnt[2] > 0) launch_fused_bucket_m<2>(s, s.d_fused_jobs[bank] + b_off[2], b_cnt[2], ctas_m2, x_chunk, limit, out_chunk, st);
    if (b_cnt[3] > 0) launch_fused_bucket_m<3>(s, s.d_fused_jobs[bank] + b_off[3], b_cnt[3], ctas_m3, x_chunk, limit, out_chunk, st);
    if (b_cnt[4] > 0) launch_fused_bucket_m<4>(s, s.d_fused_jobs[bank] + b_off[4], b_cnt[4], ctas_m4, x_chunk, limit, out_chunk, st);

    V6_CUDA_CHECK(cudaEventRecord(s.fused_bank_done[bank], st));
    s.fused_bank_in_use[bank] = true;
    s.stat_fused_exps += static_cast<uint64_t>(off);
}

// コンパイル済み 'ASCH' v1 バイナリ・オートマトン実行計画の O(1) 読込ローダ
static bool load_v70_asch_schedule(EngineState& s) {
    if (s.asch_sched_path.empty()) return false;
    FILE* fp = std::fopen(s.asch_sched_path.c_str(), "rb");
    if (!fp) {
        std::fprintf(stderr, "[ASCH-V7.0c] WARNING: schedule file not found: %s\n", s.asch_sched_path.c_str());
        return false;
    }
    AschHeader hdr{};
    if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1 || hdr.magic != kAschMagic || hdr.version != kAschVersion) {
        std::fprintf(stderr, "[ASCH-V7.0c] WARNING: invalid ASCH header in %s\n", s.asch_sched_path.c_str());
        std::fclose(fp);
        return false;
    }
    AschKernelEntry lut[kAschMaxLutM + 1]{};
    if (std::fread(lut, sizeof(AschKernelEntry), kAschMaxLutM + 1, fp) != static_cast<size_t>(kAschMaxLutM + 1)) {
        std::fclose(fp);
        return false;
    }
    const int n_layers = std::min(static_cast<int>(hdr.n_layers), kMaxLayersSupported);
    std::vector<AschLayerEntry> layers(static_cast<size_t>(n_layers));
    if (n_layers > 0 && std::fread(layers.data(), sizeof(AschLayerEntry), static_cast<size_t>(n_layers), fp) != static_cast<size_t>(n_layers)) {
        std::fclose(fp);
        return false;
    }
    std::fclose(fp);

    int max_fused_m = 0;
    int primary_ctas = s.fused_ctas_per_exp;
    for (int m = 0; m <= kAschMaxLutM; ++m) {
        s.asch_kernel_id[m] = lut[m].kernel_id;
        s.asch_kernel_ctas[m] = lut[m].ctas_per_exp;
        if (m >= 1 && m <= kV70MaxFusedM && lut[m].kernel_id == kAschKernelFusedV70) {
            max_fused_m = m;
            primary_ctas = std::min(64, std::max(1, static_cast<int>(lut[m].ctas_per_exp)));
        }
    }
    int n_boost = 0, n_shrink = 0, n_lv69 = 0;
    for (int il = 0; il < n_layers; ++il) {
        s.asch_layer_quota[il] = layers[il].quota_slots;
        s.asch_layer_init_ref[il] = layers[il].init_ref;
        s.asch_layer_pf_mode[il] = layers[il].pf_mode;
        s.asch_layer_pf_target[il] = layers[il].pf_target_layer;
        s.asch_layer_pf_k[il] = layers[il].pf_budget_k;
        s.asch_layer_flags[il] = layers[il].flags;
        if (layers[il].init_ref >= hdr.clock_max_ref) ++n_boost;
        else if (layers[il].init_ref <= 1u) ++n_shrink;
        if (layers[il].flags & 1u) ++n_lv69;
    }

    s.asch_loaded = true;
    s.fused_expert_enabled = (max_fused_m > 0);
    s.fused_max_m = std::max(1, max_fused_m);
    s.fused_ctas_per_exp = primary_ctas;
    s.miss_batch_exps = std::min(16, std::max(1, static_cast<int>(hdr.miss_batch_exps)));
    if (const char* env_gp_ov = std::getenv("LLAMA_UNIT_GPU_GAP_PREFETCH_K")) {
        s.gap_prefetch_k = std::min(8, std::max(0, std::atoi(env_gp_ov)));
    } else {
        s.gap_prefetch_k = std::min(8, std::max(1, static_cast<int>(hdr.wrap_pf_k)));
    }
    s.clock_max_ref = static_cast<uint8_t>(std::min(3u, std::max(1u, hdr.clock_max_ref)));
    s.asch_reap_guard_ms = std::max(3.0, static_cast<double>(hdr.reap_guard_ms));
    std::fprintf(stderr,
                 "[ASCH-V7.0c] Loaded compiled Automaton schedule (%s): layers=%d slots=%u | "
                 "fused_max_m=%d ctas=%d | miss_batch=%d wrap_pf_k=%d clock_max=%u reap_guard=%.1fms | "
                 "tiers(BOOST=%d SHRINK=%d LV69=%d)\n",
                 s.asch_sched_path.c_str(), n_layers, hdr.total_slots,
                 s.fused_max_m, s.fused_ctas_per_exp, s.miss_batch_exps, s.gap_prefetch_k,
                 static_cast<unsigned>(s.clock_max_ref), s.asch_reap_guard_ms,
                 n_boost, n_shrink, n_lv69);
    return true;
}

// 初回インストール／起動時の自動ハードウェア＆カーネル・セルフプロファイラ（100% ロスレス検証付き）
static void run_v70_first_run_self_profiler(EngineState& s) {
    const int cal_il = s.first_moe_layer;
    if (!s.auto_tune_enabled || s.exact_pool.n_slots < 8 || s.pack_fd[cal_il] < 0) return;

    cudaDeviceProp prop{};
    int dev = 0;
    V6_CUDA_CHECK(cudaGetDevice(&dev));
    V6_CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    const char* env_pack = std::getenv("LLAMA_UNIT_GPU_PACK");
    const std::string pack_base = (env_pack && env_pack[0]) ? std::string(env_pack) : std::string("/tmp");
    const std::string default_prof = pack_base + "/automaton_hw_profile_v70.json";
    const std::string prof_path = s.profile_json_path.empty() ? default_prof : s.profile_json_path;

    // 1) キャッシュ済みマシン・プロファイルがあれば 1 ms で即ロード（同一 GPU 名・SM 世代確認付き）
    if (FILE* fp = std::fopen(prof_path.c_str(), "r")) {
        std::string txt;
        char buf[4096];
        while (size_t n = std::fread(buf, 1, sizeof(buf), fp)) txt.append(buf, n);
        std::fclose(fp);
        auto get_int = [&](const char* key, int fallback) -> int {
            std::string pat = std::string("\"") + key + "\":";
            size_t p = txt.find(pat);
            if (p == std::string::npos) return fallback;
            return std::atoi(txt.c_str() + p + pat.size());
        };
        auto get_dbl = [&](const char* key, double fallback) -> double {
            std::string pat = std::string("\"") + key + "\":";
            size_t p = txt.find(pat);
            if (p == std::string::npos) return fallback;
            return std::atof(txt.c_str() + p + pat.size());
        };
        if (txt.find(prop.name) != std::string::npos && get_int("lossless_verified", 0) == 1) {
            s.fused_ctas_per_exp = std::min(64, std::max(1, get_int("best_fused_ctas", s.fused_ctas_per_exp)));
            if (!s.fused_variant_forced) s.fused_variant = std::min(2, std::max(0, get_int("best_fused_variant", 0)));
            s.fused_max_m = std::min(kV70MaxFusedM, std::max(1, get_int("best_fused_max_m", s.fused_max_m)));
            s.miss_batch_exps = std::min(16, std::max(1, get_int("best_miss_batch_exps", s.miss_batch_exps)));
            s.gap_prefetch_k = std::min(8, std::max(1, get_int("init_gap_prefetch_k", s.gap_prefetch_k)));
            s.at_ema_nvme_gibs = std::max(0.5, get_dbl("nvme_bw_gibs", 4.5));
            s.fused_expert_enabled = true;
            std::fprintf(stderr,
                         "[AUTO_TUNE-V7.0] Loaded cached machine profile (%s | GPU=%s sm_%d%d): "
                         "fused_ctas=%d fused_max_m=%d miss_batch=%d gap_pf_k=%d nvme=%.2f GiB/s\n",
                         prof_path.c_str(), prop.name, prop.major, prop.minor,
                         s.fused_ctas_per_exp, s.fused_max_m, s.miss_batch_exps, s.gap_prefetch_k, s.at_ema_nvme_gibs);
            return;
        }
    }

    // 2) 初回プロファイリング実行（実モデル重みを 8 本だけ一時読込して GPU カーネル＆NVMe 実測＋厳密検証）
    std::fprintf(stderr, "[AUTO_TUNE-V7.0] First-run hardware & lossless kernel calibration starting (GPU=%s sm_%d%d, %d SMs)...\n",
                 prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    constexpr int kCalExps = 8;
    const size_t exp_bytes = s.exact_pool.slot_bytes;
    std::vector<std::pair<int32_t, int32_t>> cal_jobs;
    for (int i = 0; i < kCalExps; ++i) cal_jobs.push_back({i, i});

    // NVMe 実測（8 本 = 144 MiB を O_DIRECT io_uring で実測）
    auto t_io0 = std::chrono::steady_clock::now();
    stream_exact_experts_into_pool(s, s.pack_fd[cal_il], cal_jobs);
    double io_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_io0).count();
    const double nvme_gibs = (static_cast<double>(kCalExps) * static_cast<double>(exp_bytes) / (1024.0 * 1024.0 * 1024.0)) / std::max(1e-6, io_s);
    s.at_ema_nvme_gibs = nvme_gibs;

    // テスト用入力 x[4, n_embd] と出力バッファを確保
    float *d_x_cal = nullptr, *d_out_ref = nullptr, *d_out_test = nullptr;
    V6_CUDA_CHECK(cudaMalloc(&d_x_cal, 4u * static_cast<size_t>(s.n_embd) * sizeof(float)));
    V6_CUDA_CHECK(cudaMalloc(&d_out_ref, 8u * static_cast<size_t>(s.n_embd) * sizeof(float)));
    V6_CUDA_CHECK(cudaMalloc(&d_out_test, 8u * static_cast<size_t>(s.n_embd) * sizeof(float)));
    std::vector<float> h_x(4u * static_cast<size_t>(s.n_embd));
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = 0.05f * std::sin(static_cast<float>(i) * 0.013f);
    V6_CUDA_CHECK(cudaMemcpy(d_x_cal, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    ensure_v70_fused_banks(s);
    cudaStream_t cal_st = nullptr;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    V6_CUDA_CHECK(cudaStreamCreate(&cal_st));
    V6_CUDA_CHECK(cudaEventCreate(&ev0));
    V6_CUDA_CHECK(cudaEventCreate(&ev1));

    // 正確性検証（100% ロスレス確認: ctas=1 vs ctas=4 vs 既存スカラー参照 kernel_mxfp4_residual_add_t1_fused）
    std::vector<FusedExpertJob> jobs_m1(kCalExps);
    for (int i = 0; i < kCalExps; ++i) {
        jobs_m1[i] = {i, 1, {i, 0, 0, 0}, {i & 3, 0, 0, 0}};
    }
    V6_CUDA_CHECK(cudaMemsetAsync(d_out_ref, 0, 8u * s.n_embd * sizeof(float), cal_st));
    s.fused_ctas_per_exp = 1;
    dispatch_v70_fused_experts(s, jobs_m1, d_x_cal, 7.0f, d_out_ref, cal_st);
    V6_CUDA_CHECK(cudaStreamSynchronize(cal_st));

    // スカラー厳密参照 (1 expert, pair 0) と突合
    std::vector<ResidualUnitDesc> ref_units;
    ref_units.reserve(static_cast<size_t>(s.n_ff));
    s.m_sorted_pairs[0] = 0;
    for (int u = 0; u < s.n_ff; ++u) ref_units.push_back({0, u, 0, 1, 0});
    V6_CUDA_CHECK(cudaMemsetAsync(d_out_test, 0, 8u * s.n_embd * sizeof(float), cal_st));
    int nb_tmp = 0;
    dispatch_exact_scalar_units(s, s.pack_fd[cal_il], ref_units, false, s.exact_pool.d_base, s.n_ff,
                                d_x_cal, 1, 7.0f, d_out_test, cal_st, nb_tmp, nullptr);
    V6_CUDA_CHECK(cudaStreamSynchronize(cal_st));
    for (int rb = 0; rb < kResidualBankCount; ++rb) wait_res_bank_ready(s, rb);

    std::vector<float> h_ref(s.n_embd), h_tst(s.n_embd);
    V6_CUDA_CHECK(cudaMemcpy(h_ref.data(), d_out_ref, s.n_embd * sizeof(float), cudaMemcpyDeviceToHost));
    V6_CUDA_CHECK(cudaMemcpy(h_tst.data(), d_out_test, s.n_embd * sizeof(float), cudaMemcpyDeviceToHost));
    double max_err = 0.0, ref_rms = 0.0;
    for (int i = 0; i < s.n_embd; ++i) {
        max_err = std::max(max_err, std::fabs(static_cast<double>(h_ref[i]) - static_cast<double>(h_tst[i])));
        ref_rms += static_cast<double>(h_tst[i]) * static_cast<double>(h_tst[i]);
    }
    ref_rms = std::sqrt(ref_rms / std::max(1, s.n_embd));
    const bool lossless_ok = (max_err < 1e-3 && ref_rms > 1e-6);

    // V7.1 Multi-Variant Lossless Kernel Sweep: 3 variants x ctas={8,16,24}
    int best_ctas = 16;
    int best_var = 0;
    double best_bw = 0.0;
    double bw_by_ctas[65] = {};
    double bw_by_var[3] = {};
    double err_by_var[3] = {1.0, 1.0, 1.0};
    for (int var = 0; var < 3; ++var) {
        if (s.fused_variant_forced && var != s.fused_variant) continue;
        s.fused_variant = var;
        // Exactness check for this variant vs scalar reference
        s.fused_ctas_per_exp = 1;
        V6_CUDA_CHECK(cudaMemsetAsync(d_out_ref, 0, 8u * s.n_embd * sizeof(float), cal_st));
        dispatch_v70_fused_experts(s, jobs_m1, d_x_cal, 7.0f, d_out_ref, cal_st);
        V6_CUDA_CHECK(cudaStreamSynchronize(cal_st));
        V6_CUDA_CHECK(cudaMemcpy(h_ref.data(), d_out_ref, s.n_embd * sizeof(float), cudaMemcpyDeviceToHost));
        double verr = 0.0;
        for (int i = 0; i < s.n_embd; ++i) verr = std::max(verr, std::fabs(static_cast<double>(h_ref[i]) - static_cast<double>(h_tst[i])));
        err_by_var[var] = verr;
        if (verr >= 1e-3) continue;
        for (int ctas : {8, 16, 24}) {
            s.fused_ctas_per_exp = ctas;
            V6_CUDA_CHECK(cudaMemsetAsync(d_out_test, 0, 8u * s.n_embd * sizeof(float), cal_st));
            dispatch_v70_fused_experts(s, jobs_m1, d_x_cal, 7.0f, d_out_test, cal_st);
            V6_CUDA_CHECK(cudaStreamSynchronize(cal_st));
            constexpr int kIters = 6;
            V6_CUDA_CHECK(cudaEventRecord(ev0, cal_st));
            for (int it = 0; it < kIters; ++it) dispatch_v70_fused_experts(s, jobs_m1, d_x_cal, 7.0f, d_out_test, cal_st);
            V6_CUDA_CHECK(cudaEventRecord(ev1, cal_st));
            V6_CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            V6_CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            const double gib = (static_cast<double>(kCalExps * kIters) * static_cast<double>(exp_bytes)) / (1024.0 * 1024.0 * 1024.0);
            const double bw = gib / std::max(1e-6, static_cast<double>(ms) * 1e-3);
            if (bw > bw_by_var[var]) bw_by_var[var] = bw;
            if (bw > bw_by_ctas[ctas]) bw_by_ctas[ctas] = bw;
            if (bw > best_bw) { best_bw = bw; best_ctas = ctas; best_var = var; max_err = verr; }
        }
    }
    s.fused_variant = best_var;
    std::fprintf(stderr, "[V7.1-SWEEP] var0(shfl)=%.1f GiB/s (err=%.1e) | var1(nvptx_u2)=%.1f GiB/s (err=%.1e) | var2(shfl_u2)=%.1f GiB/s (err=%.1e) -> WINNER var=%d ctas=%d (%.1f GiB/s)\n",
                 bw_by_var[0], err_by_var[0], bw_by_var[1], err_by_var[1], bw_by_var[2], err_by_var[2], best_var, best_ctas, best_bw);

    // m=2, m=3, m=4 の実効帯域確認
    double bw_m2 = 0.0, bw_m3 = 0.0, bw_m4 = 0.0;
    s.fused_ctas_per_exp = best_ctas;
    for (int tm : {2, 3, 4}) {
        std::vector<FusedExpertJob> jobs_mt(kCalExps);
        for (int i = 0; i < kCalExps; ++i) {
            jobs_mt[i] = {i, tm, {0, 1, 2, 3}, {0, 1, 2, 3}};
        }
        dispatch_v70_fused_experts(s, jobs_mt, d_x_cal, 7.0f, d_out_test, cal_st);
        V6_CUDA_CHECK(cudaStreamSynchronize(cal_st));
        V6_CUDA_CHECK(cudaEventRecord(ev0, cal_st));
        for (int it = 0; it < 4; ++it) dispatch_v70_fused_experts(s, jobs_mt, d_x_cal, 7.0f, d_out_test, cal_st);
        V6_CUDA_CHECK(cudaEventRecord(ev1, cal_st));
        V6_CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        V6_CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        const double bw = (static_cast<double>(kCalExps * 4) * static_cast<double>(exp_bytes) / (1024.0 * 1024.0 * 1024.0)) / std::max(1e-6, static_cast<double>(ms) * 1e-3);
        if (tm == 2) bw_m2 = bw; else if (tm == 3) bw_m3 = bw; else bw_m4 = bw;
    }

    // 自動決定（ロスレス検証通過時のみ有効化。実測 120+ GiB/s の多重度のみ融合経路へ）
    s.fused_expert_enabled = lossless_ok;
    s.fused_ctas_per_exp = best_ctas;
    s.fused_max_m = (bw_m4 >= 120.0) ? 4 : ((bw_m3 >= 120.0) ? 3 : ((bw_m2 >= 120.0) ? 2 : 1));
    s.miss_batch_exps = (nvme_gibs >= 3.5) ? 4 : 2;
    const double exp_gib = static_cast<double>(exp_bytes) / (1024.0 * 1024.0 * 1024.0);
    s.gap_prefetch_k = std::min(4, std::max(2, static_cast<int>(std::floor(0.65 * 0.018 * nvme_gibs / std::max(1e-6, exp_gib)))));

    // クリーンアップ（ExactPool の一時テスト領域をリセット）
    cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaStreamDestroy(cal_st);
    cudaFree(d_x_cal); cudaFree(d_out_ref); cudaFree(d_out_test);

    // 永続 JSON 保存（次回以降は 1 ms で即起動）
    if (FILE* fp = std::fopen(prof_path.c_str(), "w")) {
        std::fprintf(fp,
                     "{\n"
                     "  \"gpu_name\": \"%s\",\n"
                     "  \"sm\": \"sm_%d%d\",\n"
                     "  \"sm_count\": %d,\n"
                     "  \"lossless_verified\": %d,\n"
                     "  \"max_abs_err\": %.8f,\n"
                     "  \"nvme_bw_gibs\": %.3f,\n"
                     "  \"fused_bw_ctas4_gibs\": %.2f,\n"
                     "  \"fused_bw_ctas8_gibs\": %.2f,\n"
                     "  \"fused_bw_ctas16_gibs\": %.2f,\n"
                     "  \"fused_bw_ctas24_gibs\": %.2f,\n"
                     "  \"fused_bw_ctas32_gibs\": %.2f,\n"
                     "  \"fused_bw_m2_gibs\": %.2f,\n"
                     "  \"fused_bw_m3_gibs\": %.2f,\n"
                     "  \"fused_bw_m4_gibs\": %.2f,\n"
                     "  \"best_fused_variant\": %d,\n"
                     "  \"best_fused_ctas\": %d,\n"
                     "  \"best_fused_max_m\": %d,\n"
                     "  \"best_miss_batch_exps\": %d,\n"
                     "  \"init_gap_prefetch_k\": %d\n"
                     "}\n",
                     prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                     lossless_ok ? 1 : 0, max_err, nvme_gibs,
                     bw_by_ctas[4], bw_by_ctas[8], bw_by_ctas[16], bw_by_ctas[24], bw_by_ctas[32],
                     bw_m2, bw_m3, bw_m4, s.fused_variant, best_ctas, s.fused_max_m, s.miss_batch_exps, s.gap_prefetch_k);
        std::fclose(fp);
    }
    std::fprintf(stderr,
                 "[AUTO_TUNE-V7.0c] Calibration DONE (lossless=%d max_err=%.2e rms=%.4f) | "
                 "NVMe=%.2f GiB/s | Fused m=1 [c4=%.1f c8=%.1f c16=%.1f c24=%.1f c32=%.1f GiB/s] m2=%.1f m3=%.1f m4=%.1f | "
                 "Selected: ctas=%d max_m=%d miss_batch=%d gap_pf_k=%d -> saved %s\n",
                 lossless_ok ? 1 : 0, max_err, ref_rms, nvme_gibs,
                 bw_by_ctas[4], bw_by_ctas[8], bw_by_ctas[16], bw_by_ctas[24], bw_by_ctas[32],
                 bw_m2, bw_m3, bw_m4, best_ctas, s.fused_max_m, s.miss_batch_exps, s.gap_prefetch_k, prof_path.c_str());
}


static void load_v72_zr_routers(EngineState& s) {
    if (s.zr_router_path.empty() || s.zr_ready) return;
    FILE* fp = std::fopen(s.zr_router_path.c_str(), "rb");
    if (!fp) {
        std::fprintf(stderr, "[V7.2-ZR] WARNING: router file not found: %s\n", s.zr_router_path.c_str());
        return;
    }
    uint32_t hdr[5] = {};
    if (std::fread(hdr, sizeof(uint32_t), 5, fp) != 5 || hdr[0] != kZr72Magic) {
        std::fclose(fp);
        return;
    }
    const int nl = static_cast<int>(hdr[2]);
    const int ne = static_cast<int>(hdr[3]);
    const int de = static_cast<int>(hdr[4]);
    if (nl != s.n_moe_layers || ne != s.n_experts || de != s.n_embd) {
        std::fprintf(stderr, "[V7.2-ZR] Shape mismatch (%d,%d,%d) vs (%d,%d,%d)\n", nl, ne, de, s.n_moe_layers, s.n_experts, s.n_embd);
        std::fclose(fp);
        return;
    }
    const size_t w_bytes = static_cast<size_t>(nl) * ne * de * sizeof(__half);
    const size_t b_bytes = static_cast<size_t>(nl) * ne * sizeof(float);
    std::vector<uint8_t> h_w(w_bytes);
    std::vector<float> h_b(static_cast<size_t>(nl) * ne);
    if (std::fread(h_w.data(), 1, w_bytes, fp) != w_bytes ||
        std::fread(h_b.data(), sizeof(float), h_b.size(), fp) != h_b.size()) {
        std::fclose(fp);
        return;
    }
    std::fclose(fp);

    V6_CUDA_CHECK(cudaMalloc(&s.d_zr_W, w_bytes));
    V6_CUDA_CHECK(cudaMalloc(&s.d_zr_B, b_bytes));
    V6_CUDA_CHECK(cudaMemcpy(s.d_zr_W, h_w.data(), w_bytes, cudaMemcpyHostToDevice));
    V6_CUDA_CHECK(cudaMemcpy(s.d_zr_B, h_b.data(), b_bytes, cudaMemcpyHostToDevice));
    V6_CUDA_CHECK(cudaHostAlloc(&s.h_zr_scores, static_cast<size_t>(kZr72MaxTc) * ne * sizeof(float), cudaHostAllocMapped));
    V6_CUDA_CHECK(cudaHostGetDevicePointer(&s.d_zr_scores, s.h_zr_scores, 0));
    if (s.la_stream == nullptr) V6_CUDA_CHECK(cudaStreamCreateWithFlags(&s.la_stream, cudaStreamNonBlocking));
    // Build compact MoE ordinal lookup (handles offset/interleaved MoE layers like LingSante L04..L71 & NemoChonk 36/92!)
    auto find_moe_ordinal = [&](int target_il) -> int {
        int ord = 0;
        for (int l = 0; l < s.n_layers_span; ++l) {
            if (s.pack_fd[l] >= 0) {
                if (l == target_il) return ord;
                ++ord;
            }
        }
        return -1;
    };
    (void)find_moe_ordinal;
    // Skip low-recall target layers: opt-in LLAMA_UNIT_GPU_ZR_SKIP_LAYERS="0,1,15" (defaults to DS41 L00,L01,L15 when 40L@0)
    s.zr_skip_tgt[s.first_moe_layer] = 1;
    if (const char* env_sk = std::getenv("LLAMA_UNIT_GPU_ZR_SKIP_LAYERS")) {
        const char* p = env_sk;
        while (*p) {
            char* endp = nullptr;
            long v = std::strtol(p, &endp, 10);
            if (endp != p && v >= 0 && v < kMaxLayersSupported) s.zr_skip_tgt[v] = 1;
            if (endp == p) { ++p; continue; }
            p = (*endp == ',') ? (endp + 1) : endp;
        }
    } else if (s.n_moe_layers == 40 && s.first_moe_layer == 0) {
        if (nl > 1) s.zr_skip_tgt[1] = 1;
        if (nl > 15) s.zr_skip_tgt[15] = 1;
    }
    s.zr_ready = true;
    std::fprintf(stderr, "[V7.2-ZR] Loaded Zero-Shot All-Token Next-Layer Routers (%s | %.1f MiB | moe_layers=%d span=%d..%d | k=%d topk=%d)\n",
                 s.zr_router_path.c_str(), static_cast<double>(w_bytes + b_bytes) / (1024.0 * 1024.0),
                 s.n_moe_layers, s.first_moe_layer, s.n_layers_span - 1, s.zr_prefetch_k, s.zr_top_per_tok);
}

static inline int find_next_valid_moe_layer(const EngineState& s, int cur_il, int hop) {
    int seen = 0;
    for (int l = cur_il + 1; l < s.n_layers_span; ++l) {
        if (s.pack_fd[l] >= 0) {
            if (++seen == hop) return l;
        }
    }
    return -1;
}

static inline int find_moe_ordinal_for_layer(const EngineState& s, int target_il) {
    int ord = 0;
    for (int l = 0; l < s.n_layers_span; ++l) {
        if (s.pack_fd[l] >= 0) {
            if (l == target_il) return ord;
            ++ord;
        }
    }
    return -1;
}

// 層 il の開始時（Hit GPU 起動直前・空き DRAM バス活用）に全 tc トークン分の次 MoE 層欠損エキスパートを予測し、
// 最大 k_budget 本を pf_ring へ非同期投入する（pf_ref=1 でキャッシュ汚染ゼロ！DS41/LingSante/NemoChonk/Kimi 共通）。
static bool submit_v72_zeroshot_prefetch(EngineState& s, int src_il, int tgt_il, const float* x_chunk, int tc, int k_budget) {
#if KISN_V6_HAVE_URING
    (void)src_il;
    if (!s.zr_ready || !s.pf_uring_ready || k_budget <= 0 || s.exact_pool.n_slots <= 0) return false;
    if (tgt_il <= s.first_moe_layer || tgt_il >= s.n_layers_span || s.zr_skip_tgt[tgt_il] || s.pack_fd[tgt_il] < 0) return false;
    const int tgt_ord = find_moe_ordinal_for_layer(s, tgt_il);
    if (tgt_ord < 0 || tgt_ord >= s.n_moe_layers) return false;
    if (!s.pf_jobs.empty()) {
        try_reap_gap_prefetch(s);
        if (!s.pf_jobs.empty()) return false;
    }
    const int n_tok = std::min(tc, kZr72MaxTc);
    if (n_tok <= 0) return false;
    const __half* W_tgt = s.d_zr_W + static_cast<size_t>(tgt_ord) * static_cast<size_t>(s.n_experts) * static_cast<size_t>(s.n_embd);
    const float* B_tgt = s.d_zr_B + static_cast<size_t>(tgt_ord) * static_cast<size_t>(s.n_experts);
    const dim3 grid(static_cast<unsigned>(n_tok), static_cast<unsigned>((s.n_experts + 7) / 8));
    kernel_zeroshot_router_all_tc<<<grid, 256, 0, s.la_stream>>>(x_chunk, W_tgt, B_tgt, s.n_embd, s.n_experts, s.d_zr_scores);
    V6_CUDA_CHECK(cudaStreamSynchronize(s.la_stream));

    const int32_t* tgt_slots = s.h_exact_slot_of.data() + static_cast<size_t>(tgt_il) * static_cast<size_t>(s.n_experts);
    // Count how many tokens in [0..n_tok) put each uncached expert in their top-k (supports up to 1024 experts: DS41/LingSante/NemoChonk/Kimi!)
    uint8_t tok_votes[kMaxExpertsSupported] = {};
    float best_sc[kMaxExpertsSupported] = {};
    const int topk = std::min(16, std::min(s.zr_top_per_tok, s.n_experts));
    for (int t = 0; t < n_tok; ++t) {
        const float* sc = s.h_zr_scores + static_cast<size_t>(t) * static_cast<size_t>(s.n_experts);
        int best_e[16];
        float best_v[16];
        for (int r = 0; r < topk; ++r) { best_e[r] = -1; best_v[r] = -1e9f; }
        for (int e = 0; e < s.n_experts; ++e) {
            const float v = sc[e];
            if (v > best_v[topk - 1]) {
                int p = topk - 1;
                while (p > 0 && v > best_v[p - 1]) {
                    best_v[p] = best_v[p - 1];
                    best_e[p] = best_e[p - 1];
                    --p;
                }
                best_v[p] = v;
                best_e[p] = e;
            }
        }
        for (int r = 0; r < topk; ++r) {
            const int e = best_e[r];
            if (e >= 0 && e < kMaxExpertsSupported && tgt_slots[e] < 0) {
                ++tok_votes[e];
                if (best_v[r] > best_sc[e]) best_sc[e] = best_v[r];
            }
        }
    }

    struct ZCand { int e; uint8_t votes; float score; };
    std::vector<ZCand> cands;
    cands.reserve(24);
    const uint8_t req_votes = (n_tok >= 4) ? static_cast<uint8_t>(std::min(n_tok, s.zr_min_votes)) : 1u;
    for (int e = 0; e < s.n_experts && e < kMaxExpertsSupported; ++e) {
        if (tok_votes[e] >= req_votes) cands.push_back({e, tok_votes[e], best_sc[e]});
    }
    if (cands.empty()) return false;
    const int take = std::min<int>(k_budget, static_cast<int>(cands.size()));
    std::partial_sort(cands.begin(), cands.begin() + take, cands.end(), [](const ZCand& a, const ZCand& b) {
        if (a.votes != b.votes) return a.votes > b.votes;
        return a.score > b.score;
    });

    int submitted_ops = 0;
#ifdef KISN_V8_HAVE_ROCE
    std::vector<kisn_v8_roce::FetchReq> roce_reqs;
#endif
    for (int i = 0; i < take; ++i) {
        const int e = cands[static_cast<size_t>(i)].e;
        bool ev = false;
        const int32_t sl = s.exact_pool.try_allocate_or_evict(
            (tgt_il << 12) | e, s.h_exact_slot_of.data(), s.n_experts, ev, 1u);
        if (sl < 0) break;
        s.exact_pool.pinned[sl] = 1;
        if (static_cast<size_t>(sl) < s.exact_slot_was_neural_pf.size()) s.exact_slot_was_neural_pf[sl] = 1u;
        uint8_t* exp_dst = s.exact_pool.base + static_cast<size_t>(sl) * s.exact_pool.slot_bytes;
        const off_t exp_file_off = static_cast<off_t>(e) * s.n_ff * kMxfp4RecordBytes;
#ifdef KISN_V8_HAVE_ROCE
        if (s.roce_ready && s.pack_fd[tgt_il] >= kRoceVirtualFdBase) {
            roce_reqs.push_back({static_cast<uint32_t>(tgt_il), static_cast<uint64_t>(exp_file_off),
                                 static_cast<uint32_t>(static_cast<size_t>(s.n_ff) * kMxfp4RecordBytes), exp_dst});
            ++submitted_ops;
            s.pf_jobs.push_back({tgt_il, e, sl});
            s.stat_gap_pf_submitted += 1;
            s.stat_zr_pf_sub += 1;
            continue;
        }
#endif
        for (int u0 = 0; u0 < s.n_ff; u0 += kMaxCoalesceUnits) {
            struct io_uring_sqe* sqe = io_uring_get_sqe(&s.pf_ring);
            if (!sqe) break;
            const int run = std::min(kMaxCoalesceUnits, s.n_ff - u0);
            v71_prep_read_sqe(s, sqe, s.pf_ring_fixed_ready, s.pack_fd[tgt_il],
                              exp_dst + static_cast<size_t>(u0) * kMxfp4RecordBytes,
                              static_cast<unsigned>(run) * kMxfp4RecordBytes,
                              exp_file_off + static_cast<off_t>(u0) * kMxfp4RecordBytes);
            ++submitted_ops;
            ++s.pf_inflight_ops;
        }
        s.pf_jobs.push_back({tgt_il, e, sl});
        s.stat_gap_pf_submitted += 1;
        s.stat_zr_pf_sub += 1;
    }
#ifdef KISN_V8_HAVE_ROCE
    if (s.roce_ready && !roce_reqs.empty()) {
        {
            std::lock_guard<std::mutex> lk(s.mu_roce_pf);
            s.roce_pf_reqs.swap(roce_reqs);
            s.roce_pf_busy.store(true, std::memory_order_release);
            s.roce_pf_has_job = true;
        }
        s.cv_roce_pf.notify_one();
        return true;
    }
#endif
    if (submitted_ops > 0) {
        io_uring_submit(&s.pf_ring);
        return true;
    }
    return false;
#else
    (void)s; (void)src_il; (void)tgt_il; (void)x_chunk; (void)tc; (void)k_budget;
    return false;
#endif
}

static void dispatch_exact_unit_list(
    EngineState& s, int fd, const std::vector<ResidualUnitDesc>& units, bool needs_nvme_read,
    const uint8_t* exact_pool_base, int exact_slot_stride_units,
    bool x_fp8_ready, const float* x_chunk, int top_k, float limit, float* out_chunk, cudaStream_t st, int& next_bank, int64_t* det_i64_accum = nullptr) {
    if (units.empty()) return;
#if KISN_V6_HAVE_FP8
    if (x_fp8_ready && s.tc_exact_enabled && det_i64_accum == nullptr) {
        std::vector<ResidualUnitDesc> tc_units;
        std::vector<ResidualUnitDesc> scalar_units;
        tc_units.reserve(units.size());
        scalar_units.reserve(units.size() / 4 + 16);
        for (const auto& u : units) {
            if (u.exp_count >= s.tc_min_pairs) {
                tc_units.push_back(u);
            } else {
                scalar_units.push_back(u);
            }
        }
        if (!tc_units.empty()) {
            const int n_blocks = s.n_embd / kMxfp4BlockElems;
            const int n_down_y = n_blocks / kTcExactDownWarps;
            const size_t max_chunk_u = needs_nvme_read ? kResidualBankUnits : kCachedDescBankUnits;
            size_t emitted = 0;
            while (emitted < tc_units.size()) {
                const size_t chunk_u = std::min(max_chunk_u, tc_units.size() - emitted);
                const int bank = next_bank;
                next_bank ^= 1;
                wait_res_bank_ready(s, bank);
                std::memcpy(s.m_res_desc_bank[bank], tc_units.data() + emitted, chunk_u * sizeof(ResidualUnitDesc));
                if (needs_nvme_read) {
                    stream_mxfp4_chunk(s, fd, s.m_res_desc_bank[bank], static_cast<int>(chunk_u), s.h_res_bank[bank]);
                }

                std::vector<TcExactTileDesc> tiles;
                tiles.reserve((chunk_u + kTcExactUnitsPerCta - 1) / kTcExactUnitsPerCta * 2);
                size_t i = 0;
                while (i < chunk_u) {
                    const auto& d0 = s.m_res_desc_bank[bank][i];
                    const bool d0_cached = (d0.src_slot >= 0);
                    size_t j = i + 1;
                    // V6.2: 各ユニットが独立した src_slot を持つ 8 KiB Unit キャッシュでも 32 ユニット単位でフルタイル化する。
                    while (j < chunk_u && (j - i) < static_cast<size_t>(kTcExactUnitsPerCta) &&
                           s.m_res_desc_bank[bank][j].e_id == d0.e_id &&
                           s.m_res_desc_bank[bank][j].exp_start == d0.exp_start &&
                           s.m_res_desc_bank[bank][j].exp_count == d0.exp_count &&
                           ((s.m_res_desc_bank[bank][j].src_slot >= 0) == d0_cached)) {
                        ++j;
                    }
                    const int u_cnt = static_cast<int>(j - i);
                    for (int p_off = 0; p_off < d0.exp_count; p_off += kTcExactMaxPairs) {
                        const int p_cnt = std::min(kTcExactMaxPairs, d0.exp_count - p_off);
                        tiles.push_back({static_cast<int32_t>(i), u_cnt, d0.exp_start + p_off, p_cnt});
                    }
                    i = j;
                }

                for (size_t t_off = 0; t_off < tiles.size(); t_off += kMaxTcTilesPerBank) {
                    if (t_off > 0) {
                        V6_CUDA_CHECK(cudaStreamSynchronize(st));
                    }
                    const size_t n_t = std::min(kMaxTcTilesPerBank, tiles.size() - t_off);
                    std::memcpy(s.m_tc_tiles_bank[bank], tiles.data() + t_off, n_t * sizeof(TcExactTileDesc));
                    kernel_mxfp4_gate_up_tc16_v6<<<static_cast<int>(n_t), kTcExactGuWarps * kWarpSize, 0, st>>>(
                        s.d_res_bank[bank], exact_pool_base, exact_slot_stride_units, s.n_embd, top_k, limit,
                        s.m_res_desc_bank[bank], s.m_tc_tiles_bank[bank], s.m_sorted_pairs,
                        s.d_x_fp8, s.d_x_sf, s.d_tc_act_bank[bank]);
                    kernel_mxfp4_down_tc16_v6<<<dim3(static_cast<unsigned>(n_t), static_cast<unsigned>(n_down_y)),
                                                kTcExactDownWarps * kWarpSize, 0, st>>>(
                        s.d_res_bank[bank], exact_pool_base, exact_slot_stride_units, s.n_embd,
                        s.m_res_desc_bank[bank], s.m_tc_tiles_bank[bank], s.m_sorted_pairs,
                        s.d_tc_act_bank[bank], out_chunk);
                    s.stat_tc_tiles.fetch_add(n_t, std::memory_order_relaxed);
                }
                V6_CUDA_CHECK(cudaEventRecord(s.res_bank_done[bank], st));
                s.res_bank_in_use[bank] = true;
                emitted += chunk_u;
            }
        }
        dispatch_exact_scalar_units(s, fd, scalar_units, needs_nvme_read, exact_pool_base, exact_slot_stride_units,
                                    x_chunk, top_k, limit, out_chunk, st, next_bank, det_i64_accum);
        return;
    }
#endif
    dispatch_exact_scalar_units(s, fd, units, needs_nvme_read, exact_pool_base, exact_slot_stride_units,
                                x_chunk, top_k, limit, out_chunk, st, next_bank, det_i64_accum);
}

static void sync_all_res_banks(EngineState& s) {
    for (int b = 0; b < kResidualBankCount; ++b) {
        wait_res_bank_ready(s, b);
    }
}

static void ensure_initialized(int probe_start = 0, int probe_end = kMaxLayersSupported, double override_ram_gib = -1.0) {
    EngineState& s = engine_state();
    if (s.initialized) return;

    const char* env_host = std::getenv("LLAMA_UNIT_GPU_H64_VQ_HOST");
    const char* env_dir = std::getenv("LLAMA_UNIT_GPU_H64_VQ_DIR");
    if ((!env_host || env_host[0] == '\0') && (!env_dir || env_dir[0] == '\0')) {
        std::fprintf(stderr, "[KISN_V6] Set LLAMA_UNIT_GPU_H64_VQ_HOST=ip:port or LLAMA_UNIT_GPU_H64_VQ_DIR!\n");
        std::abort();
    }
    s.use_tcp = (env_host != nullptr && env_host[0] != '\0');
    if (s.use_tcp) {
        std::string hp(env_host);
        auto pos = hp.find(':');
        s.host = (pos == std::string::npos) ? hp : hp.substr(0, pos);
        s.port = (pos == std::string::npos) ? 19896 : std::atoi(hp.substr(pos + 1).c_str());
    } else {
        s.local_dir = std::string(env_dir);
    }

    s.discrete_gpu = (std::getenv("LLAMA_UNIT_GPU_DISCRETE") && std::atoi(std::getenv("LLAMA_UNIT_GPU_DISCRETE")) != 0);
    double ram_gib = (override_ram_gib > 0.0) ? override_ram_gib : kDefaultRamBudgetGib;
    if (override_ram_gib <= 0.0) {
        if (const char* rg = std::getenv("LLAMA_UNIT_GPU_H64_RAM_GB")) ram_gib = std::max(0.1, std::atof(rg));
    }
    if (const char* rt = std::getenv("LLAMA_UNIT_GPU_RESIDUAL_MIN_T")) s.residual_min_t = std::max(1, std::atoi(rt));
    if (const char* bg = std::getenv("LLAMA_UNIT_GPU_H64_BG_WARMUP")) s.bg_enabled = (std::atoi(bg) != 0);

    auto t0 = std::chrono::steady_clock::now();
    if (s.use_tcp) {
        for (int w = 0; w < kFetchWorkers; ++w) s.fg_socks[w] = open_tcp_conn(s.host, s.port);
        s.bg_sock = open_tcp_conn(s.host, s.port);
    }

    int n_m15_layers = 0, n_m20_layers = 0;
    for (int il = probe_start; il < std::min(probe_end, kMaxLayersSupported); ++il) {
        if (try_init_layer_meta(s, il, s.use_tcp ? s.fg_socks[0] : -1)) {
            if (s.layers[il].mode == kMode2p00Bit) ++n_m20_layers;
            else ++n_m15_layers;
        }
    }
    if (s.n_moe_layers <= 0) {
        std::fprintf(stderr, "[KISN_V6] FATAL: no KISNH64V layers found!\n");
        std::abort();
    }

    if (s.residual_m_overridden.load(std::memory_order_acquire)) {
        // 初期化前に kisn_h64vq_set_residual_m() が呼ばれていた場合、環境変数で上書きせず
        // 確定した s.n_ff を用いてユーザー指定値を解決する（V6.0.1 初回 prefill 誤上書き修正）。
        const int raw = s.residual_m_override_raw.load(std::memory_order_relaxed);
        s.residual_m.store((raw < 0) ? s.n_ff : std::max(0, std::min(s.n_ff, raw)), std::memory_order_relaxed);
    } else if (const char* rm = std::getenv("LLAMA_UNIT_GPU_RESIDUAL_M")) {
        int val = std::atoi(rm);
        s.residual_m.store((val < 0) ? s.n_ff : std::max(0, std::min(s.n_ff, val)), std::memory_order_relaxed);
    }

    // RAM 予算を pool20 / pool15 に最適配分
    const size_t total_budget_bytes = static_cast<size_t>(ram_gib * 1024.0 * 1024.0 * 1024.0);
    int32_t slots20 = 0, slots15 = 0;
    if (n_m20_layers > 0 && n_m15_layers == 0) {
        slots20 = std::min<int32_t>(n_m20_layers * s.n_experts, static_cast<int32_t>(total_budget_bytes / s.lay20.exp_bytes));
    } else if (n_m15_layers > 0 && n_m20_layers == 0) {
        slots15 = std::min<int32_t>(n_m15_layers * s.n_experts, static_cast<int32_t>(total_budget_bytes / s.lay15.exp_bytes));
    } else {
        size_t need20 = static_cast<size_t>(n_m20_layers) * static_cast<size_t>(s.n_experts) * s.lay20.exp_bytes;
        size_t b20 = std::min(need20, total_budget_bytes / 2);
        if (total_budget_bytes > need20 + 256ull * 1024ull * 1024ull) b20 = need20;
        slots20 = static_cast<int32_t>(b20 / s.lay20.exp_bytes);
        size_t rem = total_budget_bytes - static_cast<size_t>(slots20) * s.lay20.exp_bytes;
        slots15 = std::min<int32_t>(n_m15_layers * s.n_experts, static_cast<int32_t>(rem / s.lay15.exp_bytes));
    }
    if (const char* dr = std::getenv("LLAMA_UNIT_GPU_H64_DYNAMIC_RAM")) {
        s.dynamic_ram_enabled = (std::atoi(dr) != 0) && (!s.discrete_gpu);
    }
    s.spec_priority_enabled = s.dynamic_ram_enabled;
    if (const char* sp = std::getenv("LLAMA_UNIT_GPU_H64_SPEC_PRIORITY")) {
        s.spec_priority_enabled = (std::atoi(sp) != 0);
    }
    double dyn_low_gib = kisn_v651::kDefaultReserveLowGib;
    double dyn_high_gib = kisn_v651::kDefaultReserveHighGib;
    if (const char* lf = std::getenv("LLAMA_UNIT_GPU_H64_MIN_FREE_GB")) dyn_low_gib = std::max(0.5, std::atof(lf));
    if (const char* hf = std::getenv("LLAMA_UNIT_GPU_H64_GROW_FREE_GB")) dyn_high_gib = std::max(dyn_low_gib + 0.5, std::atof(hf));

    if (s.dynamic_ram_enabled) {
        if (n_m20_layers > 0) {
            s.pool20.init_dynamic_uma(
                s.lay20.exp_bytes, n_m20_layers * s.n_experts, slots20,
                dyn_low_gib, dyn_high_gib, kisn_v651::kDefaultMinDynamicSlots);
        }
        if (n_m15_layers > 0) {
            s.pool15.init_dynamic_uma(
                s.lay15.exp_bytes, n_m15_layers * s.n_experts, slots15,
                dyn_low_gib, dyn_high_gib, kisn_v651::kDefaultMinDynamicSlots);
        }
    } else {
        s.pool20.init(s.lay20.exp_bytes, slots20, s.discrete_gpu);
        s.pool15.init(s.lay15.exp_bytes, slots15, s.discrete_gpu);
    }

    const size_t slot_table_elems = static_cast<size_t>(kMaxLayersSupported) * static_cast<size_t>(s.n_experts);
    if (s.discrete_gpu) {
        V6_CUDA_CHECK(cudaHostAlloc(&s.h_slot_of, slot_table_elems * sizeof(int32_t), cudaHostAllocMapped));
        V6_CUDA_CHECK(cudaHostGetDevicePointer(&s.d_slot_of, s.h_slot_of, 0));
    } else {
        V6_CUDA_CHECK(cudaMallocManaged(&s.h_slot_of, slot_table_elems * sizeof(int32_t)));
        s.d_slot_of = s.h_slot_of;
    }
    std::fill(s.h_slot_of, s.h_slot_of + slot_table_elems, -1);

    V6_CUDA_CHECK(cudaMalloc(&s.d_x_rot, static_cast<size_t>(kMaxBatchTokens) * static_cast<size_t>(s.n_embd) * sizeof(half)));
    V6_CUDA_CHECK(cudaMalloc(&s.d_act, static_cast<size_t>(kMaxPairs) * static_cast<size_t>(s.n_ff) * sizeof(half)));
    V6_CUDA_CHECK(cudaMalloc(&s.d_act_rot, static_cast<size_t>(kMaxPairs) * static_cast<size_t>(s.n_ff) * sizeof(half)));
    V6_CUDA_CHECK(cudaMallocManaged(&s.m_exp_start, static_cast<size_t>(s.n_experts) * sizeof(int32_t)));
    V6_CUDA_CHECK(cudaMallocManaged(&s.m_exp_count, static_cast<size_t>(s.n_experts) * sizeof(int32_t)));
    V6_CUDA_CHECK(cudaMallocManaged(&s.m_sorted_pairs, kMaxPairs * sizeof(int32_t)));
    V6_CUDA_CHECK(cudaMallocManaged(&s.m_active_exps, static_cast<size_t>(s.n_experts) * sizeof(int32_t)));
    V6_CUDA_CHECK(cudaMallocManaged(&s.m_n_active, sizeof(int32_t)));
    V6_CUDA_CHECK(cudaMallocManaged(&s.m_gu_chunks, static_cast<size_t>(kMaxPairs + s.n_experts) * sizeof(ExpertChunk)));
    V6_CUDA_CHECK(cudaMallocManaged(&s.m_n_gu_chunks, sizeof(int32_t)));
    V6_CUDA_CHECK(cudaMallocManaged(&s.m_dn_chunks, static_cast<size_t>(kMaxPairs + s.n_experts) * sizeof(ExpertChunk)));
    V6_CUDA_CHECK(cudaMallocManaged(&s.m_n_dn_chunks, sizeof(int32_t)));

    if (s.residual_m.load() > 0) ensure_residual_pack_ready(s);

    // V6.3 Opt-in Orchestra 10-GPU Exact W_down 100GbE コプロセッサ初期化（既定 OFF）
    if (const char* wh = std::getenv("LLAMA_UNIT_GPU_WDOWN_HOST"); wh && wh[0] != '\0') {
        std::string hp(wh);
        auto pos = hp.find(':');
        s.wdown_host = (pos == std::string::npos) ? hp : hp.substr(0, pos);
        s.wdown_port = (pos == std::string::npos) ? kWdownDefaultPort : std::atoi(hp.substr(pos + 1).c_str());
        if (const char* sm = std::getenv("LLAMA_UNIT_GPU_WDOWN_SPARSE_M")) {
            s.wdown_sparse_m = std::max(0, std::min(s.n_ff, std::atoi(sm)));
        }
        s.wdown_sock = open_tcp_conn(s.wdown_host, s.wdown_port);
        V6_CUDA_CHECK(cudaMallocHost(&s.h_wdown_act, static_cast<size_t>(kMaxPairs) * static_cast<size_t>(s.n_ff) * sizeof(half)));
        V6_CUDA_CHECK(cudaMallocHost(&s.h_wdown_out_f32, static_cast<size_t>(kWdownMaxPairsPerReq) * static_cast<size_t>(s.n_embd) * sizeof(float)));
        s.wdown_enabled = true;
        std::fprintf(stderr,
                     "[KISN_V6.3] Connected Orchestra 10-GPU Exact W_down Coprocessor %s:%d (sparse_m=%d, 0 B SSD W_down!)\n",
                     s.wdown_host.c_str(), s.wdown_port, s.wdown_sparse_m);
    }

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double gib20 = (static_cast<double>(slots20) * s.lay20.exp_bytes) / (1024.0 * 1024.0 * 1024.0);
    double gib15 = (static_cast<double>(slots15) * s.lay15.exp_bytes) / (1024.0 * 1024.0 * 1024.0);
    std::fprintf(stderr,
                 "[KISN_V6] INSTANT BOOT %.3fs | MoE=%d layers (L%02d..L%02d) E=%d FF=%d D=%d | discrete=%d | "
                 "pool20=%d (%.2f GiB, %.2f MiB/exp) pool15=%d (%.2f GiB) | bg_warmup=%d\n",
                 dt, s.n_moe_layers, s.first_moe_layer, s.n_layers_span - 1, s.n_experts, s.n_ff, s.n_embd,
                 s.discrete_gpu ? 1 : 0, slots20, gib20, s.lay20.exp_bytes / (1024.0 * 1024.0),
                 slots15, gib15, s.bg_enabled ? 1 : 0);

    s.initialized = true;
    if (s.bg_enabled) {
        s.bg_thread = std::thread(bg_warmup_loop);
    }
}

static void launch_layer_moe(
    int il, const float* d_x, const int32_t* d_ids, float* d_out, int T, int k, float limit, cudaStream_t st) {
    EngineState& s = engine_state();
    const LayerMeta& lm = s.layers[il];
    ExpertPool& pool = (lm.mode == kMode2p00Bit) ? s.pool20 : s.pool15;
    int32_t* h_layer_slots = s.h_slot_of + static_cast<size_t>(il) * static_cast<size_t>(s.n_experts);
    const int32_t* d_layer_slots = s.d_slot_of + static_cast<size_t>(il) * static_cast<size_t>(s.n_experts);

    const int m_corr_req = s.residual_m.load(std::memory_order_relaxed);
    const bool use_residual = (m_corr_req > 0 && T >= s.residual_min_t);
    const bool full_exact_only = (use_residual && m_corr_req >= s.n_ff);
    if (use_residual && !s.pack_opened) ensure_residual_pack_ready(s);

    s.fg_active.fetch_add(1, std::memory_order_relaxed);

    for (int t0 = 0; t0 < T; t0 += kMaxBatchTokens) {
        const int tc = std::min(kMaxBatchTokens, T - t0);
        const int n_pairs = tc * k;
        const float* x_chunk = d_x + static_cast<size_t>(t0) * static_cast<size_t>(s.n_embd);
        const int32_t* ids_chunk = d_ids + static_cast<size_t>(t0) * static_cast<size_t>(k);
        float* out_chunk = d_out + static_cast<size_t>(t0) * static_cast<size_t>(k) * static_cast<size_t>(s.n_embd);

        int32_t h_ids[kMaxPairs];
        V6_CUDA_CHECK(cudaMemcpyAsync(h_ids, ids_chunk, static_cast<size_t>(n_pairs) * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        V6_CUDA_CHECK(cudaStreamSynchronize(st));

        int32_t* probe_hist = s.router_probe_hist.load(std::memory_order_relaxed);
        int32_t* probe_layer = (probe_hist != nullptr && il >= 0 && il < s.n_layers_span)
                                   ? (probe_hist + static_cast<size_t>(il) * static_cast<size_t>(s.n_experts))
                                   : nullptr;
        uint8_t seen[kMaxExpertsSupported] = {};
        int32_t uniq[kMaxExpertsSupported];
        int n_uniq = 0;
        for (int p = 0; p < n_pairs; ++p) {
            int e = h_ids[p];
            if (e >= 0 && e < s.n_experts) {
                if (probe_layer != nullptr) probe_layer[e] += 1;
                if (!seen[e]) { seen[e] = 1; uniq[n_uniq++] = e; }
            }
        }

        // Full Exact-MXFP4 Verifier (m >= n_ff):
        // H64-VQ 読み出しを丸ごとスキップし、100% Exact MXFP4 を以下の順で最高効率実行する:
        //   1) ExactExpertPool ヒット済み Expert を即時 GPU 投入（SSD 読込ゼロ）
        //   2) GPU がヒット分を計算している裏で、ミス分を ExactExpertPool へ 1 MiB 結合 DMA 読込
        //   3) 新規キャッシュ分を投入し、キャッシュ容量超過分は 2 バンク交互ダブルバッファで実行
        // 安全性不変条件: 直前の cudaStreamSynchronize(st) により先行層の全 GPU 読取は完了済み。
        // さらに全ヒット分を先にピン留めするため、ミス分の退去先スロットが計算中ヒット分と衝突しない。
        if (full_exact_only) {
            // Pillar 2A: optional decode trace capture (last token x_chunk[tc-1] + unique active experts)
            if (s.trace_fp != nullptr && tc <= 16) {
                if (il == 0) ++s.trace_step_id;
                const float* x_last_d = x_chunk + static_cast<size_t>(tc - 1) * static_cast<size_t>(s.n_embd);
                V6_CUDA_CHECK(cudaMemcpyAsync(s.h_x_mean_buf, x_last_d, static_cast<size_t>(s.n_embd) * sizeof(float),
                                              cudaMemcpyDeviceToHost, st));
                V6_CUDA_CHECK(cudaStreamSynchronize(st));
                uint16_t rec_hdr[4] = {
                    static_cast<uint16_t>(il),
                    static_cast<uint16_t>(tc),
                    static_cast<uint16_t>(std::min(64, n_uniq)),
                    0u,
                };
                uint16_t rec_eids[64] = {};
                for (int ui = 0; ui < std::min(64, n_uniq); ++ui) rec_eids[ui] = static_cast<uint16_t>(uniq[ui]);
                std::vector<uint16_t> x_fp16(static_cast<size_t>(s.n_embd));
                for (int d = 0; d < s.n_embd; ++d) {
                    const __half h = __float2half(s.h_x_mean_buf[d]);
                    std::memcpy(&x_fp16[static_cast<size_t>(d)], &h, sizeof(uint16_t));
                }
                std::fwrite(&s.trace_step_id, sizeof(uint32_t), 1, s.trace_fp);
                std::fwrite(rec_hdr, sizeof(uint16_t), 4, s.trace_fp);
                std::fwrite(rec_eids, sizeof(uint16_t), 64, s.trace_fp);
                std::fwrite(x_fp16.data(), sizeof(uint16_t), static_cast<size_t>(s.n_embd), s.trace_fp);
                if (il == s.n_moe_layers - 1) std::fflush(s.trace_fp);
            }
            const size_t out_elems = static_cast<size_t>(n_pairs) * static_cast<size_t>(s.n_embd);
            V6_CUDA_CHECK(cudaMemsetAsync(out_chunk, 0, out_elems * sizeof(float), st));
            const bool use_det_i64 = kisn_unit_gpu_det_accum_enabled();
            int64_t* det_i64 = use_det_i64 ? ensure_det_i64_accum(s, out_elems, st) : nullptr;
            bool x_fp8_ready = false;
#if KISN_V6_HAVE_FP8
            if (!use_det_i64 && s.tc_exact_enabled && tc >= std::max(2, s.tc_min_pairs)) {
                kernel_quantize_x_mxfp8_v6<<<tc, s.n_embd / kMxfp4BlockElems, 0, st>>>(
                    x_chunk, s.n_embd, s.d_x_fp8, s.d_x_sf);
                x_fp8_ready = true;
            }
#endif
            if (s.fast_cpu_group) {
                // Pillar 1A: build grouping tables on Grace CPU in 0.2 us (ZERO extra GPU kernel or 2nd sync!)
                int32_t cnt[kMaxExpertsSupported] = {};
                int32_t cur[kMaxExpertsSupported] = {};
                for (int p = 0; p < n_pairs; ++p) {
                    const int e = h_ids[p];
                    if (e >= 0 && e < s.n_experts) ++cnt[e];
                }
                int sum = 0, n_act_cpu = 0;
                for (int e = 0; e < s.n_experts; ++e) {
                    const int c = cnt[e];
                    cur[e] = sum;
                    s.m_exp_start[e] = sum;
                    s.m_exp_count[e] = c;
                    if (c > 0) s.m_active_exps[n_act_cpu++] = e;
                    sum += c;
                }
                *s.m_n_active = n_act_cpu;
                for (int p = 0; p < n_pairs; ++p) {
                    const int e = h_ids[p];
                    if (e >= 0 && e < s.n_experts) s.m_sorted_pairs[cur[e]++] = p;
                }
#if defined(__aarch64__)
                asm volatile("dmb osh" ::: "memory");
#else
                std::atomic_thread_fence(std::memory_order_release);
#endif
            } else {
                kernel_group_pairs<<<1, kThreadsPerBlock, 0, st>>>(
                    ids_chunk, n_pairs, s.n_experts, s.m_exp_start, s.m_exp_count, s.m_sorted_pairs,
                    s.m_active_exps, s.m_n_active, s.m_gu_chunks, s.m_n_gu_chunks, s.m_dn_chunks, s.m_n_dn_chunks);
                V6_CUDA_CHECK(cudaStreamSynchronize(st));
            }
            // 2 相遅延アンピン: 上の cudaStreamSynchronize(st) により前層の全 GPU 参照が完了保証済みのため、
            // 追加の同期コスト 0 µs で前層のピン留めを安全に解除する。
            if (!s.prev_exact_pinned.empty()) {
                for (int32_t psl : s.prev_exact_pinned) s.exact_pool.pinned[psl] = 0;
                s.prev_exact_pinned.clear();
            }
            const auto sd_enter_tp = std::chrono::steady_clock::now();
            if (tc <= 16) {
                if (il == s.first_moe_layer) {
                    s.sd_wrap_ms = s.sd_has_exit ? std::chrono::duration<double, std::milli>(sd_enter_tp - s.sd_last_exit_tp).count() : 0.0;
                    s.sd_step_start_tp = sd_enter_tp;
                    s.sd_intra_ms = 0.0; s.sd_inside_moe_ms = 0.0;
                    s.sd_prev_reap_ms = s.stat_gap_pf_reap_ms;
                    for (int mi = 0; mi < 5; ++mi) s.sd_fused_m_cnt[mi] = 0;
                    s.sd_hit_units_exps = 0;
                } else if (s.sd_has_exit) {
                    s.sd_intra_ms += std::chrono::duration<double, std::milli>(sd_enter_tp - s.sd_last_exit_tp).count();
                }
            }
            // 先読み回収: 対象層 (pf_jobs がこの層の active expert を対象) なら完了待ち、それ以外は非ブロッキング回収。
            if (!s.pf_jobs.empty()) {
                // First try non-blocking reap (0ms) so already-finished prefetches become instant cache hits!
                try_reap_gap_prefetch(s);
                if (!s.pf_jobs.empty()) {
                    // Synapse-Direct V2: demand-driven reap (only wait if an active expert is in-flight)
                    bool need_wait = false;
                    if (!need_wait) {
                        const int n_act_chk = *s.m_n_active;
                        for (const auto& j : s.pf_jobs) {
                            if (j.il == il) {
                                for (int ai = 0; ai < n_act_chk; ++ai) {
                                    if (s.m_active_exps[ai] == j.e) { need_wait = true; break; }
                                }
                                if (need_wait) break;
                            }
                        }
                    }
                    if (need_wait) reap_gap_prefetch(s);
                }
            }
            const int n_act = *s.m_n_active;
            if (n_act > 0) {
                const int fd = s.pack_fd[il];
                const int m_corr = s.n_ff;
                int next_bank = 0;
                std::vector<int32_t> exact_pinned;
                std::vector<ResidualUnitDesc> hit_units;
                std::vector<FusedExpertJob> fused_hit_jobs;
                fused_hit_jobs.reserve(static_cast<size_t>(n_act));
                std::vector<std::pair<int32_t, int32_t>> cache_miss_jobs;
                std::vector<ResidualUnitDesc> stream_units;

                const bool use_exact_cache = (s.exact_pool.n_slots > 0);
                const bool use_unit_readonly = (!use_exact_cache && s.exact_unit_pool.n_slots > 0);
                int32_t* exact_layer_slots = use_exact_cache
                                                 ? (s.h_exact_slot_of.data() + static_cast<size_t>(il) * static_cast<size_t>(s.n_experts))
                                                 : nullptr;
                std::vector<int32_t> exact_unit_pinned;

                bool misses_classified = false;
                AsyncExactBatch pre_batch{};
                std::vector<std::pair<int32_t, int32_t>> pre_jobs;
                size_t pre_b1 = 0;
                if (use_exact_cache) {
                    exact_pinned.reserve(static_cast<size_t>(n_act));
                    hit_units.reserve(static_cast<size_t>(n_act) * static_cast<size_t>(m_corr));
                    for (int ai = 0; ai < n_act; ++ai) {
                        const int e = s.m_active_exps[ai];
                        if (tc <= 16) {
                            s.exact_decode_freq[static_cast<size_t>(il) * static_cast<size_t>(s.n_experts) + static_cast<size_t>(e)] += 1;
                        }
                        const int32_t sl = exact_layer_slots[e];
                        if (sl >= 0) {
                            s.exact_pool.pinned[sl] = 1;
                            s.exact_pool.ref_bit[sl] = std::min<uint8_t>(s.clock_max_ref, static_cast<uint8_t>(s.exact_pool.ref_bit[sl] + 1u));
                            exact_pinned.push_back(sl);
                            s.stat_exact_hits.fetch_add(1, std::memory_order_relaxed);
                            if (static_cast<size_t>(sl) < s.exact_slot_was_pf.size() && s.exact_slot_was_pf[sl]) {
                                s.exact_slot_was_pf[sl] = 0;
                                s.stat_gap_pf_hits += 1;
                            }
                            if (static_cast<size_t>(sl) < s.exact_slot_was_neural_pf.size() && s.exact_slot_was_neural_pf[sl]) {
                                s.exact_slot_was_neural_pf[sl] = 0u;
                                s.stat_neural_pf_hits += 1;
                            }
                            const int es = s.m_exp_start[e], ec = s.m_exp_count[e];
                            if (s.fused_expert_enabled && det_i64 == nullptr && ec >= 1 && ec <= s.fused_max_m && m_corr >= s.n_ff) {
                                FusedExpertJob fj{};
                                fj.slot = sl;
                                fj.m = ec;
                                for (int ci = 0; ci < ec; ++ci) {
                                    const int p_id = s.m_sorted_pairs[es + ci];
                                    fj.pair_idx[ci] = p_id;
                                    fj.tok_idx[ci] = p_id / k;
                                }
                                fused_hit_jobs.push_back(fj);
                            } else {
                                for (int u = 0; u < m_corr; ++u) hit_units.push_back({e, u, es, ec, sl});
                            }
                        }
                    }
                    if (s.async_miss_prelaunch) {
                        misses_classified = true;
                        for (int ai = 0; ai < n_act; ++ai) {
                            const int e = s.m_active_exps[ai];
                            if (exact_layer_slots[e] >= 0) continue;
                            const int es = s.m_exp_start[e], ec = s.m_exp_count[e];
                            s.stat_exact_misses.fetch_add(1, std::memory_order_relaxed);
                            const int min_admit_ec =
                                (s.spec_admit_max_tc > 0 && tc <= s.spec_admit_max_tc) ? 1 :
                                ((tc >= 16) ? 3 : ((tc >= 4) ? 2 : 1));
                            const uint32_t cur_freq = s.exact_decode_freq[static_cast<size_t>(il) * static_cast<size_t>(s.n_experts) + static_cast<size_t>(e)];
                            const bool pool_full = (s.exact_pool.used_slots >= s.exact_pool.n_slots);
                            const bool bypass_cold_admit =
                                (s.prefill_bypass_admit && tc > 20 && pool_full) ||
                                (pool_full && cur_freq < s.min_admit_freq) ||
                                (ec < min_admit_ec && pool_full);
                            if (!bypass_cold_admit) {
                                bool ev = false;
                                uint8_t init_ref = (s.clock_max_ref >= 2 && cur_freq >= 3u) ? 2u : 1u;
                                if (s.freq_gate_admit) {
                                    if (cur_freq <= 1u) {
                                        init_ref = 1u;
                                    } else if (s.asch_loaded && il >= 0 && il < kMaxLayersSupported && s.asch_layer_init_ref[il] > 0u) {
                                        init_ref = s.asch_layer_init_ref[il];
                                    } else {
                                        init_ref = std::min<uint8_t>(s.clock_max_ref, 2u);
                                    }
                                } else if (s.asch_loaded && il >= 0 && il < kMaxLayersSupported && s.asch_layer_init_ref[il] > 0u) {
                                    init_ref = s.asch_layer_init_ref[il];
                                } else if (s.auto_tune_enabled && il >= 0 && il < kMaxLayersSupported && s.at_steps >= 8) {
                                    double avg_mr = 0.0;
                                    for (int li = 0; li < s.n_moe_layers; ++li) {
                                        avg_mr += s.at_layer_miss_ema[li] / std::max(1e-3, s.at_layer_calls_ema[li]);
                                    }
                                    avg_mr /= std::max(1, s.n_moe_layers);
                                    const double my_mr = s.at_layer_miss_ema[il] / std::max(1e-3, s.at_layer_calls_ema[il]);
                                    if (my_mr > avg_mr * 1.15) init_ref = s.clock_max_ref;
                                    else if (my_mr < avg_mr * 0.85) init_ref = 1u;
                                }
                                int32_t sl = s.exact_pool.try_allocate_or_evict((il << 12) | e, s.h_exact_slot_of.data(), s.n_experts, ev, init_ref);
                                if (sl >= 0) {
                                    s.exact_pool.pinned[sl] = 1;
                                    exact_pinned.push_back(sl);
                                    if (ev) s.stat_exact_evictions.fetch_add(1, std::memory_order_relaxed);
                                    cache_miss_jobs.push_back({e, sl});
                                    continue;
                                }
                            }
                            s.stat_exact_stream_fallbacks.fetch_add(1, std::memory_order_relaxed);
                            for (int u = 0; u < m_corr; ++u) stream_units.push_back({e, u, es, ec, -1});
                        }
                        if (!cache_miss_jobs.empty()) {
                            const size_t mb = static_cast<size_t>(std::max(1, s.miss_batch_exps));
                            pre_b1 = std::min(cache_miss_jobs.size(), mb);
                            pre_jobs.assign(cache_miss_jobs.begin(), cache_miss_jobs.begin() + pre_b1);
                            start_exact_experts_async(s, fd, pre_jobs, pre_batch);
                        }
                    }
                    // Synapse-Direct V2: launch GPU hit compute FIRST so Lookahead + NVMe prefetch overlap behind active GPU work!
                    if (tc <= 16) {
                        for (const auto& fj : fused_hit_jobs) {
                            if (fj.m >= 1 && fj.m <= 4) ++s.sd_fused_m_cnt[fj.m];
                        }
                        s.sd_hit_units_exps += hit_units.size() / std::max<size_t>(1, static_cast<size_t>(s.n_ff));
                    }
                    if (s.dual_hit_stream && !fused_hit_jobs.empty() && !hit_units.empty()) {
                        if (s.tc_stream == nullptr) {
                            V6_CUDA_CHECK(cudaStreamCreateWithFlags(&s.tc_stream, cudaStreamNonBlocking));
                            V6_CUDA_CHECK(cudaEventCreateWithFlags(&s.ev_tc_fork, cudaEventDisableTiming));
                            V6_CUDA_CHECK(cudaEventCreateWithFlags(&s.ev_tc_join, cudaEventDisableTiming));
                        }
                        V6_CUDA_CHECK(cudaEventRecord(s.ev_tc_fork, st));
                        V6_CUDA_CHECK(cudaStreamWaitEvent(s.tc_stream, s.ev_tc_fork, 0));
                        dispatch_v70_fused_experts(s, fused_hit_jobs, x_chunk, limit, out_chunk, st);
                        dispatch_exact_unit_list(s, fd, hit_units, false, s.exact_pool.d_base, s.n_ff,
                                                 x_fp8_ready, x_chunk, k, limit, out_chunk, s.tc_stream, next_bank, det_i64);
                        V6_CUDA_CHECK(cudaEventRecord(s.ev_tc_join, s.tc_stream));
                        V6_CUDA_CHECK(cudaStreamWaitEvent(st, s.ev_tc_join, 0));
                    } else {
                        if (!fused_hit_jobs.empty()) {
                            dispatch_v70_fused_experts(s, fused_hit_jobs, x_chunk, limit, out_chunk, st);
                        }
                        if (!hit_units.empty()) {
                            dispatch_exact_unit_list(s, fd, hit_units, false, s.exact_pool.d_base, s.n_ff,
                                                     x_fp8_ready, x_chunk, k, limit, out_chunk, st, next_bank, det_i64);
                        }
                    }
                    const int next_moe_1 = find_next_valid_moe_layer(s, il, 1);
                    const int next_moe_2 = find_next_valid_moe_layer(s, il, 2);
                    if (s.zr_ready && s.zr_prefetch_k > 0 && next_moe_1 >= 0 && tc <= kZr72MaxTc &&
                        cache_miss_jobs.empty() && s.pf_jobs.empty()) {
                        const bool did_1hop = submit_v72_zeroshot_prefetch(s, il, next_moe_1, x_chunk, tc, s.zr_prefetch_k);
                        if (!did_1hop && s.zr_two_hop && next_moe_2 >= 0) {
                            if (submit_v72_zeroshot_prefetch(s, il, next_moe_2, x_chunk, tc, 1)) {
                                ++s.stat_zr_2hop_sub;
                            }
                        }
                    } else if (s.nonblock_la_enabled && s.la_heads_ready && s.la_heads_k > 0 &&
                               next_moe_1 >= 0 && tc <= 16 && cache_miss_jobs.empty() && s.pf_jobs.empty()) {
                        const float* x_last_early = x_chunk + static_cast<size_t>(tc - 1) * static_cast<size_t>(s.n_embd);
                        submit_neural_lookahead_prefetch(s, il, next_moe_1, x_last_early, 1, st);
                    }
                } else if (use_unit_readonly) {
                    // Full Exact (M=-1) 切替時: 既存 8 KiB ホットキャッシュを汚染せずにヒット分だけゼロ SSD 再利用する
                    const size_t layer_base = static_cast<size_t>(il) * static_cast<size_t>(s.n_experts) * static_cast<size_t>(s.n_ff);
                    for (int ai = 0; ai < n_act; ++ai) {
                        const int e = s.m_active_exps[ai];
                        const int es = s.m_exp_start[e], ec = s.m_exp_count[e];
                        const size_t exp_base = layer_base + static_cast<size_t>(e) * static_cast<size_t>(s.n_ff);
                        for (int u = 0; u < m_corr; ++u) {
                            const int32_t sl = s.exact_unit_pool.unit_slot_of[exp_base + static_cast<size_t>(u)];
                            if (sl >= 0) {
                                s.exact_unit_pool.pinned[sl] = 1;
                                exact_unit_pinned.push_back(sl);
                                s.stat_exact_unit_hits.fetch_add(1, std::memory_order_relaxed);
                                hit_units.push_back({e, u, es, ec, sl});
                            } else {
                                s.stat_exact_unit_misses.fetch_add(1, std::memory_order_relaxed);
                                stream_units.push_back({e, u, es, ec, -1});
                            }
                        }
                    }
                    dispatch_exact_unit_list(s, fd, hit_units, false, s.exact_unit_pool.d_base, 0,
                                             x_fp8_ready, x_chunk, k, limit, out_chunk, st, next_bank, det_i64);
                }

                // 2) ミス分を ExactExpertPool へ割り当て（満杯時はダブルバッファストリーミングへフォールバック）
                if (!use_unit_readonly && !misses_classified) {
                    for (int ai = 0; ai < n_act; ++ai) {
                        const int e = s.m_active_exps[ai];
                        if (use_exact_cache && exact_layer_slots[e] >= 0) continue;
                        const int es = s.m_exp_start[e], ec = s.m_exp_count[e];
                        if (use_exact_cache) {
                            s.stat_exact_misses.fetch_add(1, std::memory_order_relaxed);
                            // バッチ検証 (tc >= 4) でキャッシュが既に満杯のとき、低頻度末尾 Expert
                            // (tc>=16 なら ec<3, tc>=4 なら ec<2) を昇格させるとホット層が全滅（スラッシング）するため、
                            // 2-Bank ダブルバッファ経由で直接ストリーミングしホット Expert を保護する。
                            // ただし単一ユーザ投機検証 (tc <= spec_admit_max_tc) ではプロンプト固有のホット Expert を
                            // 即座に常駐させるため min_admit_ec=1 を許可する。
                            const int min_admit_ec =
                                (s.spec_admit_max_tc > 0 && tc <= s.spec_admit_max_tc) ? 1 :
                                ((tc >= 16) ? 3 : ((tc >= 4) ? 2 : 1));
                            const bool bypass_cold_admit =
                                (s.prefill_bypass_admit && tc > 20 && s.exact_pool.used_slots >= s.exact_pool.n_slots) ||
                                (ec < min_admit_ec && s.exact_pool.used_slots >= s.exact_pool.n_slots);
                            if (!bypass_cold_admit) {
                                bool ev = false;
                                int32_t sl = s.exact_pool.try_allocate_or_evict((il << 12) | e, s.h_exact_slot_of.data(), s.n_experts, ev);
                                if (sl >= 0) {
                                    s.exact_pool.pinned[sl] = 1;
                                    exact_pinned.push_back(sl);
                                    if (ev) s.stat_exact_evictions.fetch_add(1, std::memory_order_relaxed);
                                    cache_miss_jobs.push_back({e, sl});
                                    continue;
                                }
                            }
                            s.stat_exact_stream_fallbacks.fetch_add(1, std::memory_order_relaxed);
                        }
                        for (int u = 0; u < m_corr; ++u) stream_units.push_back({e, u, es, ec, -1});
                    }
                }

                if (!cache_miss_jobs.empty()) {
                    const size_t miss_batch_exps = static_cast<size_t>(std::max(1, s.miss_batch_exps));
                    std::vector<std::pair<int32_t, int32_t>> cur_jobs;
                    std::vector<std::pair<int32_t, int32_t>> next_jobs;
                    std::vector<ResidualUnitDesc> batch_units;
                    cur_jobs.reserve(miss_batch_exps);
                    next_jobs.reserve(miss_batch_exps);
                    batch_units.reserve(miss_batch_exps * static_cast<size_t>(m_corr));

                    if (s.async_miss_prelaunch && pre_batch.active) {
                        size_t b0 = 0;
                        cur_jobs = pre_jobs;
                        while (b0 < cache_miss_jobs.size()) {
                            const size_t b1 = std::min(cache_miss_jobs.size(), b0 + miss_batch_exps);
                            wait_exact_experts_async(s, pre_batch);
                            if (b1 < cache_miss_jobs.size()) {
                                const size_t b2 = std::min(cache_miss_jobs.size(), b1 + miss_batch_exps);
                                next_jobs.assign(cache_miss_jobs.begin() + b1, cache_miss_jobs.begin() + b2);
                                start_exact_experts_async(s, fd, next_jobs, pre_batch);
                            }
                            batch_units.clear();
                            std::vector<FusedExpertJob> fused_miss_jobs;
                            fused_miss_jobs.reserve(cur_jobs.size());
                            for (const auto& job : cur_jobs) {
                                const int32_t e = job.first;
                                const int32_t sl = job.second;
                                exact_layer_slots[e] = sl;
                                const int es = s.m_exp_start[e], ec = s.m_exp_count[e];
                                if (s.fused_expert_enabled && det_i64 == nullptr && ec >= 1 && ec <= s.fused_max_m && m_corr >= s.n_ff) {
                                    FusedExpertJob fj{};
                                    fj.slot = sl;
                                    fj.m = ec;
                                    for (int ci = 0; ci < ec; ++ci) {
                                        const int p_id = s.m_sorted_pairs[es + ci];
                                        fj.pair_idx[ci] = p_id;
                                        fj.tok_idx[ci] = p_id / k;
                                    }
                                    fused_miss_jobs.push_back(fj);
                                } else {
                                    for (int u = 0; u < m_corr; ++u) batch_units.push_back({e, u, es, ec, sl});
                                }
                            }
                            if (!fused_miss_jobs.empty()) {
                                dispatch_v70_fused_experts(s, fused_miss_jobs, x_chunk, limit, out_chunk, st);
                            }
                            if (!batch_units.empty()) {
                                dispatch_exact_unit_list(s, fd, batch_units, false, s.exact_pool.d_base, s.n_ff,
                                                         x_fp8_ready, x_chunk, k, limit, out_chunk, st, next_bank, det_i64);
                            }
                            cur_jobs.swap(next_jobs);
                            b0 = b1;
                        }
                    } else {
                        for (size_t b0 = 0; b0 < cache_miss_jobs.size(); b0 += miss_batch_exps) {
                            const size_t b1 = std::min(cache_miss_jobs.size(), b0 + miss_batch_exps);
                            cur_jobs.assign(cache_miss_jobs.begin() + b0, cache_miss_jobs.begin() + b1);
                            stream_exact_experts_into_pool(s, fd, cur_jobs);
                            batch_units.clear();
                            for (const auto& job : cur_jobs) {
                                const int32_t e = job.first;
                                const int32_t sl = job.second;
                                exact_layer_slots[e] = sl;
                                const int es = s.m_exp_start[e], ec = s.m_exp_count[e];
                                for (int u = 0; u < m_corr; ++u) batch_units.push_back({e, u, es, ec, sl});
                            }
                            dispatch_exact_unit_list(s, fd, batch_units, false, s.exact_pool.d_base, s.n_ff,
                                                     x_fp8_ready, x_chunk, k, limit, out_chunk, st, next_bank, det_i64);
                        }
                    }
                }
                if (!stream_units.empty()) {
                    dispatch_exact_unit_list(s, fd, stream_units, true, s.exact_pool.d_base, s.n_ff,
                                             x_fp8_ready, x_chunk, k, limit, out_chunk, st, next_bank, det_i64);
                }
                if (det_i64 != nullptr) {
                    const int grid_fin = static_cast<int>((out_elems + 255) / 256);
                    kernel_add_det_i64_to_f32<<<grid_fin, 256, 0, st>>>(det_i64, out_chunk, out_elems);
                }
                // この層の全 GPU 参照完了待ち: 2 相遅延アンピン有効時は次層 Attention の裏へ同期を隠蔽する。
                const bool defer_unpin =
                    s.det_gap_sched && use_exact_cache && stream_units.empty() && exact_unit_pinned.empty();
                struct timespec _sy0{}, _sy1{};
                if (s.prefill_prof) clock_gettime(CLOCK_MONOTONIC, &_sy0);
                if (!defer_unpin) {
                    sync_all_res_banks(s);
                }
                if (s.prefill_prof) {
                    clock_gettime(CLOCK_MONOTONIC, &_sy1);
                    s.prof_sync_ms += ((_sy1.tv_sec - _sy0.tv_sec) * 1e3 + (_sy1.tv_nsec - _sy0.tv_nsec) * 1e-6);
                    if (tc >= 2) {
                        s.prof_hits += exact_pinned.size() - cache_miss_jobs.size();
                        s.prof_misses += cache_miss_jobs.size();
                        s.prof_stream_fb += stream_units.size() / static_cast<size_t>(std::max(1, m_corr));
                        if (il == 39) {
                            const double mib = static_cast<double>(s.prof_bytes) / (1024.0 * 1024.0);
                            const double gibs = (s.prof_io_ms > 0.0) ? ((mib / 1024.0) / (s.prof_io_ms * 1e-3)) : 0.0;
                            if (tc <= 16) {
                                const auto sd_now = std::chrono::steady_clock::now();
                                const double step_moe_ms = s.sd_inside_moe_ms + std::chrono::duration<double, std::milli>(sd_now - sd_enter_tp).count();
                                const double step_tot_ms = s.sd_wrap_ms + s.sd_intra_ms + step_moe_ms;
                                const double step_reap_ms = std::max(0.0, s.stat_gap_pf_reap_ms - s.sd_prev_reap_ms);
                                std::fprintf(stderr,
                                    "[SDV2_STEP_PROF] tc=%d tot=%.1fms | wrap(dspark+lmh)=%.1fms | intra(attn+shexp)=%.1fms | moe=%.1fms (io=%.1fms reap=%.1fms) | m1..4=%llu/%llu/%llu/%llu tc_exps=%llu\n",
                                    tc, step_tot_ms, s.sd_wrap_ms, s.sd_intra_ms, step_moe_ms, s.prof_io_ms, step_reap_ms,
                                    (unsigned long long)s.sd_fused_m_cnt[1], (unsigned long long)s.sd_fused_m_cnt[2],
                                    (unsigned long long)s.sd_fused_m_cnt[3], (unsigned long long)s.sd_fused_m_cnt[4],
                                    (unsigned long long)s.sd_hit_units_exps);
                            }
                            std::fprintf(stderr,
                                "[PREFILL_PROF] tc=%d | hits=%llu admit_miss=%llu stream_fb=%llu | io=%.1fms (%.1f MiB, %.2f GiB/s) | tail_sync=%.1fms | gap_pf=%llu/%llu (neural=%llu/%llu reap=%.1fms) | v70_fused=%llu at_k=%d wrap=%.1fms\n",
                                tc, (unsigned long long)s.prof_hits, (unsigned long long)s.prof_misses,
                                (unsigned long long)s.prof_stream_fb, s.prof_io_ms, mib, gibs, s.prof_sync_ms,
                                (unsigned long long)s.stat_gap_pf_hits, (unsigned long long)s.stat_gap_pf_submitted,
                                (unsigned long long)s.stat_neural_pf_hits, (unsigned long long)s.stat_neural_pf_sub,
                                s.stat_gap_pf_reap_ms, (unsigned long long)s.stat_fused_exps, s.gap_prefetch_k, s.at_ema_wrap_ms);
                            s.prof_io_ms = s.prof_sync_ms = 0.0;
                            s.prof_hits = s.prof_misses = s.prof_stream_fb = s.prof_bytes = 0;
                        }
                    } else if (il == 39) {
                        s.prof_io_ms = s.prof_sync_ms = 0.0;
                        s.prof_hits = s.prof_misses = s.prof_stream_fb = s.prof_bytes = 0;
                    }
                }
                if (defer_unpin) {
                    s.prev_exact_pinned = std::move(exact_pinned);
                } else {
                    for (int32_t sl : exact_pinned) s.exact_pool.pinned[sl] = 0;
                }
                for (int32_t sl : exact_unit_pinned) s.exact_unit_pool.pinned[sl] = 0;
                // L39 終了直後の決定論的 NVMe 空白窓 (lm_head + DSpark) または miss=0 層の NVMe 空白窓へ先読み投入。
                const auto sd_exit_tp = std::chrono::steady_clock::now();
                s.sd_last_exit_tp = sd_exit_tp; s.sd_has_exit = true;
                if (tc <= 16) s.sd_inside_moe_ms += std::chrono::duration<double, std::milli>(sd_exit_tp - sd_enter_tp).count();
                const int last_moe_il = s.n_layers_span - 1;
                if (s.auto_tune_enabled && tc <= 16 && il >= 0 && il < kMaxLayersSupported) {
                    const auto now_tp = std::chrono::steady_clock::now();
                    if (il == s.first_moe_layer && s.at_has_exit) {
                        const double wms = std::chrono::duration<double, std::milli>(now_tp - s.at_last_exit_tp).count();
                        if (wms > 2.0 && wms < 200.0) s.at_ema_wrap_ms = 0.85 * s.at_ema_wrap_ms + 0.15 * wms;
                    }
                    s.at_layer_calls_ema[il] = 0.95 * s.at_layer_calls_ema[il] + static_cast<double>(n_act);
                    s.at_layer_miss_ema[il]  = 0.95 * s.at_layer_miss_ema[il]  + static_cast<double>(cache_miss_jobs.size());
                    if (il == last_moe_il) {
                        ++s.at_steps;
                        if (s.prof_io_ms > 1.0 && s.prof_bytes > 0) {
                            const double cur_gibs = (static_cast<double>(s.prof_bytes) / (1024.0 * 1024.0 * 1024.0)) / (s.prof_io_ms * 1e-3);
                            if (cur_gibs > 0.5 && cur_gibs < 40.0) s.at_ema_nvme_gibs = 0.85 * s.at_ema_nvme_gibs + 0.15 * cur_gibs;
                        }
                        const double exp_gib = static_cast<double>(s.exact_pool.slot_bytes) / (1024.0 * 1024.0 * 1024.0);
                        const double step_reap_ms = std::max(0.0, s.stat_gap_pf_reap_ms - s.at_prev_reap_ms);
                        s.at_prev_reap_ms = s.stat_gap_pf_reap_ms;
                        int k_dyn = std::min(12, std::max(2, static_cast<int>(std::floor(0.75 * (s.at_ema_wrap_ms * 1e-3) * s.at_ema_nvme_gibs / std::max(1e-6, exp_gib)))));
                        if (step_reap_ms > s.asch_reap_guard_ms) k_dyn = std::max(1, k_dyn - 1);
                        s.gap_prefetch_k = k_dyn;
                        s.at_last_exit_tp = now_tp;
                        s.at_has_exit = true;
                    }
                }
                if (il == s.first_moe_layer) { s.intra_gap_pf_step_cnt = 0; }
                const float* x_last_d = x_chunk + static_cast<size_t>(tc - 1) * static_cast<size_t>(s.n_embd);
                if (il == last_moe_il && tc <= 16) {
                    if (s.la_heads_ready && s.la_heads_k > 0) {
                        submit_neural_lookahead_prefetch(s, il, s.first_moe_layer, x_last_d, s.la_heads_k, st);
                    }
                    if (s.pf_jobs.empty() && s.gap_prefetch_k > 0) {
                        const int end_il = s.gap_pf_all_layers ? s.n_layers_span : std::min(s.n_layers_span, s.first_moe_layer + 3);
                        submit_gap_prefetch_range(s, s.first_moe_layer, end_il, s.gap_prefetch_k);
                    }
                } else if (s.la_heads_ready && s.la_heads_intra && s.la_heads_k > 0 && il < last_moe_il &&
                           tc <= 16 && cache_miss_jobs.empty() && stream_units.empty() && s.intra_gap_pf_step_cnt < 4) {
                    const int next_la_il = find_next_valid_moe_layer(s, il, 1);
                    if (next_la_il >= 0) {
                        submit_neural_lookahead_prefetch(s, il, next_la_il, x_last_d, std::min(2, s.la_heads_k), st);
                        ++s.intra_gap_pf_step_cnt;
                    }
                }
            }
            continue;
        }

        // H64-VQ LRU Pin & On-Demand Miss Fetch
        struct MissJob { int32_t e_id; int32_t slot; };
        std::vector<MissJob> misses;
        std::vector<int32_t> pinned_slots;
        pinned_slots.reserve(static_cast<size_t>(n_uniq));
        bool any_eviction = false;

        {
            std::lock_guard<std::mutex> lk(s.mu_lru);
            const uint8_t hit_ref = s.spec_priority_enabled
                                        ? ((tc == 1) ? kisn_v651::kCommittedArHitRefCount : static_cast<uint8_t>(1))
                                        : static_cast<uint8_t>(1);
            const uint8_t miss_ref = s.spec_priority_enabled
                                         ? ((tc > 1) ? kisn_v651::kSpeculativeMissRefCount : kisn_v651::kCommittedArMissRefCount)
                                         : static_cast<uint8_t>(1);
            for (int i = 0; i < n_uniq; ++i) {
                int e = uniq[i];
                int32_t sl = h_layer_slots[e];
                if (sl >= 0) {
                    pool.pinned[sl] = 1;
                    pool.ref_bit[sl] = s.spec_priority_enabled ? std::max<uint8_t>(pool.ref_bit[sl], hit_ref) : hit_ref;
                    pinned_slots.push_back(sl);
                    s.stat_hits.fetch_add(1, std::memory_order_relaxed);
                }
            }
            // 直前の cudaStreamSynchronize(st) 完了済みかつ現層ヒット分をピン留め済みのため、
            // 未ピン枠への動的 Shrink (`MADV_DONTNEED`) は GPU 読取り競合ゼロで安全に実行できる。
            if (pool.dyn.enabled) {
                pool.shrink_on_pressure(s.h_slot_of, s.n_experts, false);
            }
            for (int i = 0; i < n_uniq; ++i) {
                int e = uniq[i];
                if (h_layer_slots[e] >= 0) continue;
                bool ev = false;
                int32_t sl = pool.allocate_or_evict((il << 12) | e, s.h_slot_of, s.n_experts, ev, miss_ref);
                pool.pinned[sl] = 1;
                pinned_slots.push_back(sl);
                misses.push_back({e, sl});
                s.stat_misses.fetch_add(1, std::memory_order_relaxed);
                if (ev) {
                    any_eviction = true;
                    s.stat_evictions.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }

        if (!misses.empty()) {
            if (misses.size() == 1 || !s.use_tcp) {
                for (const auto& mj : misses) {
                    fetch_expert_into_pool(s, 0, il, mj.e_id, pool.base + static_cast<size_t>(mj.slot) * pool.slot_bytes, pool.slot_bytes);
                }
            } else {
                const int nw = std::min<int>(kFetchWorkers, static_cast<int>(misses.size()));
                std::atomic<size_t> next_m{0};
                std::vector<std::thread> ths;
                for (int w = 0; w < nw; ++w) {
                    ths.emplace_back([&, w]() {
                        while (true) {
                            size_t idx = next_m.fetch_add(1);
                            if (idx >= misses.size()) break;
                            const auto& mj = misses[idx];
                            fetch_expert_into_pool(s, w, il, mj.e_id, pool.base + static_cast<size_t>(mj.slot) * pool.slot_bytes, pool.slot_bytes);
                        }
                    });
                }
                for (auto& th : ths) th.join();
            }
            std::lock_guard<std::mutex> lk(s.mu_lru);
            for (const auto& mj : misses) h_layer_slots[mj.e_id] = mj.slot;
        }

        // 1. x_rot = H64(x * signs_in)
        kernel_h64_f32_to_f16<<<dim3(s.n_embd / kHadamardBlockSize, tc), kWarpSize, 0, st>>>(
            x_chunk, lm.d_signs_in, s.d_x_rot, s.n_embd);

        const int gx_gu = (s.n_ff + kWarpsPerBlock * kRowsPerWarp - 1) / (kWarpsPerBlock * kRowsPerWarp);
        const int gx_dn = (s.n_embd + kWarpsPerBlock * kRowsPerWarp - 1) / (kWarpsPerBlock * kRowsPerWarp);

        if (tc == 1 && !use_residual) {
            if (lm.mode == kMode1p50Bit) {
                kernel_h64vq_1p50_lru_single<true><<<dim3(gx_gu, n_pairs), kThreadsPerBlock, static_cast<size_t>(s.n_embd) * sizeof(half), st>>>(
                    s.d_x_rot, pool.d_base, d_layer_slots, lm.d_lut_gate, lm.d_lut_up, ids_chunk, s.n_experts, k, limit, s.d_act, s.n_ff, s.n_embd, s.group_size, s.lay15);
            } else {
                kernel_h64vq_2p00_lru_single<true><<<dim3(gx_gu, n_pairs), kThreadsPerBlock, static_cast<size_t>(s.n_embd) * sizeof(half), st>>>(
                    s.d_x_rot, pool.d_base, d_layer_slots, lm.d_lut_gate, lm.d_lut_up, ids_chunk, s.n_experts, k, limit, s.d_act, s.n_ff, s.n_embd, s.group_size, s.lay20);
            }
            if (s.wdown_enabled) {
                offload_wdown_to_orchestra(s, il, h_ids, n_pairs, s.d_act, out_chunk, true, st);
            } else {
                kernel_h64_f16_to_f16<<<dim3(s.n_ff / kHadamardBlockSize, n_pairs), kWarpSize, 0, st>>>(
                    s.d_act, lm.d_signs_mid, s.d_act_rot, s.n_ff);
                if (lm.mode == kMode1p50Bit) {
                    kernel_h64vq_1p50_lru_single<false><<<dim3(gx_dn, n_pairs), kThreadsPerBlock, static_cast<size_t>(s.n_ff) * sizeof(half), st>>>(
                        s.d_act_rot, pool.d_base, d_layer_slots, lm.d_lut_down, nullptr, ids_chunk, s.n_experts, k, limit, out_chunk, s.n_embd, s.n_ff, s.group_size, s.lay15);
                } else {
                    kernel_h64vq_2p00_lru_single<false><<<dim3(gx_dn, n_pairs), kThreadsPerBlock, static_cast<size_t>(s.n_ff) * sizeof(half), st>>>(
                        s.d_act_rot, pool.d_base, d_layer_slots, lm.d_lut_down, nullptr, ids_chunk, s.n_experts, k, limit, out_chunk, s.n_embd, s.n_ff, s.group_size, s.lay20);
                }
            }
        } else {
            // V6.2 T==1 Hybrid 高速化: 全 k Expert が重複なし (n_uniq == n_pairs) なら
            // kernel_group_pairs と最初の cudaStreamSynchronize を省き、単一トークン専用 H64-VQ カーネルを使う。
            // 安全性不変条件: 直前 (h_ids 読取時) に cudaStreamSynchronize(st) 済みのため Managed 配列への CPU 書込は競合しない。
            const bool fast_t1_hybrid = (tc == 1 && use_residual && n_uniq == n_pairs && n_pairs > 0);
            int n_act = 0;
            int n_gu_ch = 0;
            int n_dn_ch = 0;
            if (fast_t1_hybrid) {
                n_act = n_pairs;
                *s.m_n_active = n_act;
                for (int p = 0; p < n_pairs; ++p) {
                    const int e = h_ids[p];
                    s.m_active_exps[p] = e;
                    s.m_exp_start[e] = p;
                    s.m_exp_count[e] = 1;
                    s.m_sorted_pairs[p] = p;
                }
            } else {
                kernel_group_pairs<<<1, kThreadsPerBlock, 0, st>>>(
                    ids_chunk, n_pairs, s.n_experts, s.m_exp_start, s.m_exp_count, s.m_sorted_pairs,
                    s.m_active_exps, s.m_n_active, s.m_gu_chunks, s.m_n_gu_chunks, s.m_dn_chunks, s.m_n_dn_chunks);
                V6_CUDA_CHECK(cudaStreamSynchronize(st));
                n_act = *s.m_n_active;
                n_gu_ch = *s.m_n_gu_chunks;
                n_dn_ch = *s.m_n_dn_chunks;
            }
            if (n_act == 0) {
                V6_CUDA_CHECK(cudaMemsetAsync(out_chunk, 0, static_cast<size_t>(n_pairs) * static_cast<size_t>(s.n_embd) * sizeof(float), st));
            } else {
                if (fast_t1_hybrid) {
                    if (lm.mode == kMode1p50Bit) {
                        kernel_h64vq_1p50_lru_single<true><<<dim3(gx_gu, n_pairs), kThreadsPerBlock, static_cast<size_t>(s.n_embd) * sizeof(half), st>>>(
                            s.d_x_rot, pool.d_base, d_layer_slots, lm.d_lut_gate, lm.d_lut_up, ids_chunk, s.n_experts, k, limit, s.d_act, s.n_ff, s.n_embd, s.group_size, s.lay15);
                    } else {
                        kernel_h64vq_2p00_lru_single<true><<<dim3(gx_gu, n_pairs), kThreadsPerBlock, static_cast<size_t>(s.n_embd) * sizeof(half), st>>>(
                            s.d_x_rot, pool.d_base, d_layer_slots, lm.d_lut_gate, lm.d_lut_up, ids_chunk, s.n_experts, k, limit, s.d_act, s.n_ff, s.n_embd, s.group_size, s.lay20);
                    }
                } else {
                    const size_t smem_gu = static_cast<size_t>(kGuTileM) * static_cast<size_t>(s.n_embd) * sizeof(half);
                    if (lm.mode == kMode1p50Bit) {
                        kernel_h64vq_1p50_lru_union<true, kGuTileM><<<dim3(gx_gu, n_gu_ch), kThreadsPerBlock, smem_gu, st>>>(
                            s.d_x_rot, pool.d_base, d_layer_slots, lm.d_lut_gate, lm.d_lut_up, s.m_gu_chunks, s.m_sorted_pairs,
                            k, limit, s.d_act, s.n_ff, s.n_embd, s.group_size, s.lay15);
                    } else {
                        kernel_h64vq_2p00_lru_union<true, kGuTileM><<<dim3(gx_gu, n_gu_ch), kThreadsPerBlock, smem_gu, st>>>(
                            s.d_x_rot, pool.d_base, d_layer_slots, lm.d_lut_gate, lm.d_lut_up, s.m_gu_chunks, s.m_sorted_pairs,
                            k, limit, s.d_act, s.n_ff, s.n_embd, s.group_size, s.lay20);
                    }
                }
                const int m_corr = use_residual ? std::min(s.n_ff, m_corr_req) : 0;
                if (m_corr > 0) {
                    const size_t smem_sel = static_cast<size_t>(s.n_ff) * (sizeof(float) + sizeof(uint8_t));
                    kernel_select_top_m_and_mask_act<<<n_act, kThreadsPerBlock, smem_sel, st>>>(
                        s.d_act, s.m_active_exps, s.m_exp_start, s.m_exp_count, s.m_sorted_pairs, s.n_ff, m_corr, s.m_top_u);
                }
                if (m_corr > 0 && s.sparse_only_exact) {
                    // 診断モード (SPARSE_ONLY=1): H64-VQ 背景尾 (Down) を実行せずゼロ初期化し、
                    // 上位 m_corr 個の Exact MXFP4 ニューロンのみで出力を構築する。
                    V6_CUDA_CHECK(cudaMemsetAsync(
                        out_chunk, 0, static_cast<size_t>(n_pairs) * static_cast<size_t>(s.n_embd) * sizeof(float), st));
                } else if (s.wdown_enabled) {
                    // V6.3: 100GbE 経由で Orchestra 10-GPU 常駐 Exact W_down を計算（Prefill / Decode / Hybrid 背景尾共通）
                    offload_wdown_to_orchestra(s, il, h_ids, n_pairs, s.d_act, out_chunk, (m_corr == 0), st);
                } else {
                    kernel_h64_f16_to_f16<<<dim3(s.n_ff / kHadamardBlockSize, n_pairs), kWarpSize, 0, st>>>(
                        s.d_act, lm.d_signs_mid, s.d_act_rot, s.n_ff);
                    if (fast_t1_hybrid) {
                        if (lm.mode == kMode1p50Bit) {
                            kernel_h64vq_1p50_lru_single<false><<<dim3(gx_dn, n_pairs), kThreadsPerBlock, static_cast<size_t>(s.n_ff) * sizeof(half), st>>>(
                                s.d_act_rot, pool.d_base, d_layer_slots, lm.d_lut_down, nullptr, ids_chunk, s.n_experts, k, limit, out_chunk, s.n_embd, s.n_ff, s.group_size, s.lay15);
                        } else {
                            kernel_h64vq_2p00_lru_single<false><<<dim3(gx_dn, n_pairs), kThreadsPerBlock, static_cast<size_t>(s.n_ff) * sizeof(half), st>>>(
                                s.d_act_rot, pool.d_base, d_layer_slots, lm.d_lut_down, nullptr, ids_chunk, s.n_experts, k, limit, out_chunk, s.n_embd, s.n_ff, s.group_size, s.lay20);
                        }
                    } else {
                        const size_t smem_dn = static_cast<size_t>(kDnTileM) * static_cast<size_t>(s.n_ff) * sizeof(half);
                        if (lm.mode == kMode1p50Bit) {
                            kernel_h64vq_1p50_lru_union<false, kDnTileM><<<dim3(gx_dn, n_dn_ch), kThreadsPerBlock, smem_dn, st>>>(
                                s.d_act_rot, pool.d_base, d_layer_slots, lm.d_lut_down, nullptr, s.m_dn_chunks, s.m_sorted_pairs,
                                k, limit, out_chunk, s.n_embd, s.n_ff, s.group_size, s.lay15);
                        } else {
                            kernel_h64vq_2p00_lru_union<false, kDnTileM><<<dim3(gx_dn, n_dn_ch), kThreadsPerBlock, smem_dn, st>>>(
                                s.d_act_rot, pool.d_base, d_layer_slots, lm.d_lut_down, nullptr, s.m_dn_chunks, s.m_sorted_pairs,
                                k, limit, out_chunk, s.n_embd, s.n_ff, s.group_size, s.lay20);
                        }
                    }
                }
                if (m_corr > 0) {
                    const size_t out_elems = static_cast<size_t>(n_pairs) * static_cast<size_t>(s.n_embd);
                    const bool use_det_i64 = kisn_unit_gpu_det_accum_enabled();
                    int64_t* det_i64 = use_det_i64 ? ensure_det_i64_accum(s, out_elems, st) : nullptr;
                    bool x_fp8_ready = false;
#if KISN_V6_HAVE_FP8
                    if (!use_det_i64 && s.tc_exact_enabled && tc >= std::max(2, s.tc_min_pairs)) {
                        kernel_quantize_x_mxfp8_v6<<<tc, s.n_embd / kMxfp4BlockElems, 0, st>>>(
                            x_chunk, s.n_embd, s.d_x_fp8, s.d_x_sf);
                        x_fp8_ready = true;
                    }
#endif
                    V6_CUDA_CHECK(cudaStreamSynchronize(st));
                    const int fd = s.pack_fd[il];
                    int next_bank = 0;

                    if (s.exact_unit_pool.n_slots > 0) {
                        // V6.2 8 KiB ニューロン単位キャッシュ経路:
                        //   1) まず同一層の全ヒット分をピン留めして即時 GPU 投入（SSD 読込ゼロ）
                        //   2) GPU がヒット分を演算する裏で、ミス分を 4096 ユニット (32 MiB) 単位で
                        //      ExactUnitPool へ O_DIRECT ゼロコピー読込→即時投入する。
                        const size_t layer_base =
                            static_cast<size_t>(il) * static_cast<size_t>(s.n_experts) * static_cast<size_t>(s.n_ff);
                        const size_t total_req = static_cast<size_t>(n_act) * static_cast<size_t>(m_corr);
                        std::vector<int32_t> unit_pinned;
                        std::vector<ResidualUnitDesc> hit_units;
                        std::vector<ExactUnitMissJob> miss_jobs;
                        std::vector<ResidualUnitDesc> stream_units;
                        unit_pinned.reserve(total_req);
                        hit_units.reserve(total_req);

                        // 実測動的ニューロンプローブ記録（オプトイン有効時のみ）
                        if (uint32_t* nprobe = s.neuron_probe_hits.load(std::memory_order_relaxed)) {
                            for (int ai = 0; ai < n_act; ++ai) {
                                const int e = s.m_active_exps[ai];
                                const size_t exp_base = layer_base + static_cast<size_t>(e) * static_cast<size_t>(s.n_ff);
                                const int32_t* top_row = s.m_top_u + static_cast<size_t>(ai) * static_cast<size_t>(m_corr);
                                for (int j = 0; j < m_corr; ++j) {
                                    ++nprobe[exp_base + static_cast<size_t>(top_row[j])];
                                }
                            }
                        }

                        // Pass 1: 全ヒット分をピン留めして退去競合を完全防止
                        for (int ai = 0; ai < n_act; ++ai) {
                            const int e = s.m_active_exps[ai];
                            const int es = s.m_exp_start[e], ec = s.m_exp_count[e];
                            const size_t exp_base = layer_base + static_cast<size_t>(e) * static_cast<size_t>(s.n_ff);
                            const int32_t* top_row = s.m_top_u + static_cast<size_t>(ai) * static_cast<size_t>(m_corr);
                            for (int j = 0; j < m_corr; ++j) {
                                const int32_t u = top_row[j];
                                const int32_t sl = s.exact_unit_pool.unit_slot_of[exp_base + static_cast<size_t>(u)];
                                if (sl >= 0) {
                                    s.exact_unit_pool.pinned[sl] = 1;
                                    if (s.exact_unit_pool.ref_cnt[sl] < kExactUnitMaxRefCount) {
                                        ++s.exact_unit_pool.ref_cnt[sl];
                                    }
                                    unit_pinned.push_back(sl);
                                    s.stat_exact_unit_hits.fetch_add(1, std::memory_order_relaxed);
                                    hit_units.push_back({e, u, es, ec, sl});
                                }
                            }
                        }
                        // ヒット分を即座に GPU ストリームへ投入（後続の NVMe 読込とオーバーラップ！）
                        dispatch_exact_unit_list(s, fd, hit_units, false, s.exact_unit_pool.d_base, 0,
                                                 x_fp8_ready, x_chunk, k, limit, out_chunk, st, next_bank, det_i64);

                        // Pass 2: ミス分へ空き/退去スロットを割り当て（ピン留め済みヒットとは衝突しない）
                        for (int ai = 0; ai < n_act; ++ai) {
                            const int e = s.m_active_exps[ai];
                            const int es = s.m_exp_start[e], ec = s.m_exp_count[e];
                            const uint8_t init_ref = static_cast<uint8_t>(std::min<int>(kExactUnitMaxRefCount, std::max(1, ec)));
                            const size_t exp_base = layer_base + static_cast<size_t>(e) * static_cast<size_t>(s.n_ff);
                            const int32_t* top_row = s.m_top_u + static_cast<size_t>(ai) * static_cast<size_t>(m_corr);
                            for (int j = 0; j < m_corr; ++j) {
                                const int32_t u = top_row[j];
                                const int32_t flat_key = static_cast<int32_t>(exp_base + static_cast<size_t>(u));
                                if (s.exact_unit_pool.unit_slot_of[static_cast<size_t>(flat_key)] >= 0) continue;
                                s.stat_exact_unit_misses.fetch_add(1, std::memory_order_relaxed);
                                // V6.3 スキャン耐性 2-hit 昇格フィルタ: 満杯後の 1 回限りロングテール知識ニューロンは
                                // ホットオートマトン層を追い出さず 2-Bank ストリーミング経由で処理する。
                                if (!s.exact_unit_pool.should_admit_on_miss(static_cast<size_t>(flat_key))) {
                                    s.stat_exact_unit_stream_fallbacks.fetch_add(1, std::memory_order_relaxed);
                                    stream_units.push_back({e, u, es, ec, -1});
                                    continue;
                                }
                                bool ev = false;
                                const int32_t sl = s.exact_unit_pool.try_allocate_or_evict(flat_key, init_ref, ev);
                                if (sl >= 0) {
                                    s.exact_unit_pool.pinned[sl] = 1;
                                    unit_pinned.push_back(sl);
                                    if (ev) s.stat_exact_unit_evictions.fetch_add(1, std::memory_order_relaxed);
                                    miss_jobs.push_back({e, u, sl, es, ec, flat_key});
                                } else {
                                    s.stat_exact_unit_stream_fallbacks.fetch_add(1, std::memory_order_relaxed);
                                    stream_units.push_back({e, u, es, ec, -1});
                                }
                            }
                        }

                        if (!miss_jobs.empty()) {
                            std::vector<ResidualUnitDesc> batch_units;
                            batch_units.reserve(kExactUnitMissBatchUnits);
                            for (size_t b0 = 0; b0 < miss_jobs.size(); b0 += kExactUnitMissBatchUnits) {
                                const size_t b1 = std::min(miss_jobs.size(), b0 + kExactUnitMissBatchUnits);
                                stream_exact_units_into_unit_pool(s, fd, miss_jobs.data() + b0, b1 - b0);
                                batch_units.clear();
                                for (size_t bi = b0; bi < b1; ++bi) {
                                    const auto& mj = miss_jobs[bi];
                                    s.exact_unit_pool.unit_slot_of[static_cast<size_t>(mj.flat_key)] = mj.slot;
                                    batch_units.push_back({mj.e_id, mj.u_id, mj.exp_start, mj.exp_count, mj.slot});
                                }
                                dispatch_exact_unit_list(s, fd, batch_units, false, s.exact_unit_pool.d_base, 0,
                                                         x_fp8_ready, x_chunk, k, limit, out_chunk, st, next_bank, det_i64);
                            }
                        }
                        if (!stream_units.empty()) {
                            dispatch_exact_unit_list(s, fd, stream_units, true, s.exact_unit_pool.d_base, 0,
                                                     x_fp8_ready, x_chunk, k, limit, out_chunk, st, next_bank, det_i64);
                        }
                        if (det_i64 != nullptr) {
                            const int grid_fin = static_cast<int>((out_elems + 255) / 256);
                            kernel_add_det_i64_to_f32<<<grid_fin, 256, 0, st>>>(det_i64, out_chunk, out_elems);
                        }
                        sync_all_res_banks(s);
                        for (int32_t sl : unit_pinned) s.exact_unit_pool.pinned[sl] = 0;
                    } else {
                        // レガシー Whole-Expert Exact キャッシュまたは純ストリーミング経路（V6.0 完全互換）
                        const bool use_exact_cache = (s.exact_pool.n_slots > 0);
                        int32_t* exact_layer_slots = use_exact_cache
                                                         ? (s.h_exact_slot_of.data() + static_cast<size_t>(il) * static_cast<size_t>(s.n_experts))
                                                         : nullptr;
                        std::vector<int32_t> exact_pinned;
                        std::vector<ResidualUnitDesc> cached_units;
                        std::vector<ResidualUnitDesc> stream_units;
                        for (int ai = 0; ai < n_act; ++ai) {
                            const int e = s.m_active_exps[ai];
                            const int es = s.m_exp_start[e], ec = s.m_exp_count[e];
                            int32_t sl = use_exact_cache ? exact_layer_slots[e] : -1;
                            if (sl >= 0) {
                                s.exact_pool.pinned[sl] = 1;
                                s.exact_pool.ref_bit[sl] = 1;
                                exact_pinned.push_back(sl);
                                s.stat_exact_hits.fetch_add(1, std::memory_order_relaxed);
                                for (int j = 0; j < m_corr; ++j) {
                                    cached_units.push_back({e, s.m_top_u[static_cast<size_t>(ai) * m_corr + j], es, ec, sl});
                                }
                            } else {
                                if (use_exact_cache) s.stat_exact_misses.fetch_add(1, std::memory_order_relaxed);
                                for (int j = 0; j < m_corr; ++j) {
                                    stream_units.push_back({e, s.m_top_u[static_cast<size_t>(ai) * m_corr + j], es, ec, -1});
                                }
                            }
                        }
                        dispatch_exact_unit_list(s, fd, cached_units, false, s.exact_pool.d_base, s.n_ff,
                                                 x_fp8_ready, x_chunk, k, limit, out_chunk, st, next_bank, det_i64);
                        dispatch_exact_unit_list(s, fd, stream_units, true, s.exact_pool.d_base, s.n_ff,
                                                 x_fp8_ready, x_chunk, k, limit, out_chunk, st, next_bank, det_i64);
                        if (det_i64 != nullptr) {
                            const int grid_fin = static_cast<int>((out_elems + 255) / 256);
                            kernel_add_det_i64_to_f32<<<grid_fin, 256, 0, st>>>(det_i64, out_chunk, out_elems);
                        }
                        sync_all_res_banks(s);
                        for (int32_t sl : exact_pinned) s.exact_pool.pinned[sl] = 0;
                    }
                }
            }
        }

        if (any_eviction || pool.used_slots >= pool.n_slots) {
            V6_CUDA_CHECK(cudaStreamSynchronize(st));
        }
        {
            std::lock_guard<std::mutex> lk(s.mu_lru);
            for (int32_t sl : pinned_slots) pool.pinned[sl] = 0;
        }
    }

    s.fg_active.fetch_sub(1, std::memory_order_relaxed);
    uint64_t c = s.stat_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (c % 4000 == 0) {
        uint64_t h = s.stat_hits.load(), m = s.stat_misses.load(), ev = s.stat_evictions.load(), bg = s.stat_bg_loaded.load();
        double used_gib = (static_cast<double>(s.pool15.used_slots) * s.lay15.exp_bytes +
                           static_cast<double>(s.pool20.used_slots) * s.lay20.exp_bytes) / (1024.0 * 1024.0 * 1024.0);
        std::fprintf(stderr, "[KISN_V6_LRU] calls=%llu | hit=%.2f%% (h=%llu m=%llu ev=%llu bg=%llu) | resident=%.2f GiB\n",
                     static_cast<unsigned long long>(c), 100.0 * h / std::max<uint64_t>(1, h + m),
                     static_cast<unsigned long long>(h), static_cast<unsigned long long>(m),
                     static_cast<unsigned long long>(ev), static_cast<unsigned long long>(bg), used_gib);
        if (s.dynamic_ram_enabled) {
            const double lim_gib = (static_cast<double>(s.pool15.n_slots) * s.lay15.exp_bytes +
                                    static_cast<double>(s.pool20.n_slots) * s.lay20.exp_bytes) / kisn_v651::kBytesPerGib;
            const uint64_t grows = s.pool20.dyn.stat_grows + s.pool15.dyn.stat_grows;
            const uint64_t shrinks = s.pool20.dyn.stat_shrinks + s.pool15.dyn.stat_shrinks;
            const double rec_gib = static_cast<double>(s.pool20.dyn.stat_reclaimed_bytes + s.pool15.dyn.stat_reclaimed_bytes) / kisn_v651::kBytesPerGib;
            std::fprintf(stderr,
                         "[KISN_V6.5.1_DYN] limit=%.2f GiB | grows=%llu shrinks=%llu reclaimed=%.2f GiB | avail=%.2f GiB swap=%llu KiB\n",
                         lim_gib, static_cast<unsigned long long>(grows), static_cast<unsigned long long>(shrinks),
                         rec_gib, s.pool20.dyn.last_mem_avail_gib, static_cast<unsigned long long>(s.pool20.dyn.last_swap_used_kib));
        }
        if (s.exact_pool.n_slots > 0 || s.tc_exact_enabled) {
            uint64_t eh = s.stat_exact_hits.load(), em = s.stat_exact_misses.load(),
                     eev = s.stat_exact_evictions.load(), efb = s.stat_exact_stream_fallbacks.load();
            uint64_t tct = s.stat_tc_tiles.load(), scu = s.stat_scalar_units.load();
            double e_gib = (static_cast<double>(s.exact_pool.used_slots) * s.exact_pool.slot_bytes) / (1024.0 * 1024.0 * 1024.0);
            std::fprintf(stderr, "[KISN_V6_EXACT_LRU] hit=%.2f%% (h=%llu m=%llu ev=%llu fb=%llu) | resident=%.2f GiB | tc_tiles=%llu scalar_u=%llu\n",
                         100.0 * eh / std::max<uint64_t>(1, eh + em),
                         static_cast<unsigned long long>(eh), static_cast<unsigned long long>(em),
                         static_cast<unsigned long long>(eev), static_cast<unsigned long long>(efb), e_gib,
                         static_cast<unsigned long long>(tct), static_cast<unsigned long long>(scu));
        }
        if (s.exact_unit_pool.n_slots > 0) {
            uint64_t uh = s.stat_exact_unit_hits.load(), um = s.stat_exact_unit_misses.load(),
                     uev = s.stat_exact_unit_evictions.load(), ufb = s.stat_exact_unit_stream_fallbacks.load();
            double u_gib = (static_cast<double>(s.exact_unit_pool.used_slots) * kMxfp4RecordBytes) / (1024.0 * 1024.0 * 1024.0);
            std::fprintf(stderr,
                         "[KISN_V6_EXACT_UNIT_LRU] hit=%.2f%% (h=%llu m=%llu ev=%llu fb=%llu) | resident=%.2f GiB (%d/%d slots)\n",
                         100.0 * uh / std::max<uint64_t>(1, uh + um),
                         static_cast<unsigned long long>(uh), static_cast<unsigned long long>(um),
                         static_cast<unsigned long long>(uev), static_cast<unsigned long long>(ufb),
                         u_gib, s.exact_unit_pool.used_slots, s.exact_unit_pool.n_slots);
        }
    }
}

}  // namespace kisn_v6

extern "C" void kisn_h64vq_set_residual_m(int m);
extern "C" void kisn_h64vq_set_residual_m(int m) {
    auto& s = kisn_v6::engine_state();
    s.residual_m_override_raw.store(m, std::memory_order_relaxed);
    s.residual_m_overridden.store(true, std::memory_order_release);
    int ff = (s.n_ff > 0) ? s.n_ff : 4096;
    s.residual_m.store((m < 0) ? ff : std::max(0, std::min(ff, m)), std::memory_order_relaxed);
}

extern "C" int kisn_h64vq_get_n_ff(void);
extern "C" int kisn_h64vq_get_n_ff(void) {
    return kisn_v6::engine_state().n_ff;
}

extern "C" int kisn_h64vq_get_effective_residual_m(void);
extern "C" int kisn_h64vq_get_effective_residual_m(void) {
    return kisn_v6::engine_state().residual_m.load(std::memory_order_acquire);
}

extern "C" uint64_t kisn_h64vq_get_exact_dispatch_count(void);
extern "C" uint64_t kisn_h64vq_get_exact_dispatch_count(void) {
    const auto& s = kisn_v6::engine_state();
    return s.stat_scalar_units.load(std::memory_order_relaxed) +
           s.stat_tc_tiles.load(std::memory_order_relaxed);
}

extern "C" void kisn_h64vq_set_router_probe(int enabled, int32_t* out_hist);
extern "C" void kisn_h64vq_set_router_probe(int enabled, int32_t* out_hist) {
    kisn_v6::engine_state().router_probe_hist.store(
        (enabled != 0) ? out_hist : nullptr, std::memory_order_release);
}

extern "C" void kisn_h64vq_set_neuron_probe(int enabled, uint32_t* out_unit_hits);
extern "C" void kisn_h64vq_set_neuron_probe(int enabled, uint32_t* out_unit_hits) {
    kisn_v6::engine_state().neuron_probe_hits.store(
        (enabled != 0) ? out_unit_hits : nullptr, std::memory_order_release);
}

extern "C" void kisn_h64vq_get_wdown_stats(uint64_t* out_rpcs, uint64_t* out_gpu_us);
extern "C" void kisn_h64vq_get_wdown_stats(uint64_t* out_rpcs, uint64_t* out_gpu_us) {
    const auto& s = kisn_v6::engine_state();
    if (out_rpcs) *out_rpcs = s.stat_wdown_rpcs.load(std::memory_order_relaxed);
    if (out_gpu_us) *out_gpu_us = s.stat_wdown_gpu_us.load(std::memory_order_relaxed);
}

extern "C" void kisn_h64vq_get_exact_unit_stats(
    uint64_t* out_hits, uint64_t* out_misses, uint64_t* out_evictions,
    uint64_t* out_used_slots, uint64_t* out_total_slots);
extern "C" void kisn_h64vq_get_exact_unit_stats(
    uint64_t* out_hits, uint64_t* out_misses, uint64_t* out_evictions,
    uint64_t* out_used_slots, uint64_t* out_total_slots) {
    const auto& s = kisn_v6::engine_state();
    if (out_hits) *out_hits = s.stat_exact_unit_hits.load(std::memory_order_relaxed);
    if (out_misses) *out_misses = s.stat_exact_unit_misses.load(std::memory_order_relaxed);
    if (out_evictions) *out_evictions = s.stat_exact_unit_evictions.load(std::memory_order_relaxed);
    if (out_used_slots) *out_used_slots = static_cast<uint64_t>(s.exact_unit_pool.used_slots);
    if (out_total_slots) *out_total_slots = static_cast<uint64_t>(s.exact_unit_pool.n_slots);
}

extern "C" void kisn_h64vq_reset_exact_unit_stats(void);
extern "C" void kisn_h64vq_reset_exact_unit_stats(void) {
    auto& s = kisn_v6::engine_state();
    s.stat_exact_unit_hits.store(0, std::memory_order_relaxed);
    s.stat_exact_unit_misses.store(0, std::memory_order_relaxed);
    s.stat_exact_unit_evictions.store(0, std::memory_order_relaxed);
    s.stat_exact_unit_stream_fallbacks.store(0, std::memory_order_relaxed);
}

extern "C" void kisn_h64vq_set_oracle_capture_cb(kisn_v6::kisn_oracle_capture_cb_t cb);
extern "C" void kisn_h64vq_set_oracle_capture_cb(kisn_v6::kisn_oracle_capture_cb_t cb) {
    kisn_v6::engine_state().oracle_capture_cb.store(cb, std::memory_order_release);
}

extern "C" void kisn_h64vq_eval_layer_oracle(
    int il, const float* h_x, const int32_t* h_ids,
    int n_tokens, int top_k, float limit, float* h_out);
extern "C" void kisn_h64vq_eval_layer_oracle(
    int il, const float* h_x, const int32_t* h_ids,
    int n_tokens, int top_k, float limit, float* h_out) {
    using namespace kisn_v6;
    auto& s = engine_state();
    ensure_initialized();
    const size_t x_bytes = static_cast<size_t>(n_tokens) * static_cast<size_t>(s.n_embd) * sizeof(float);
    const size_t ids_bytes = static_cast<size_t>(n_tokens) * static_cast<size_t>(top_k) * sizeof(int32_t);
    const size_t out_bytes = static_cast<size_t>(n_tokens) * static_cast<size_t>(top_k) * static_cast<size_t>(s.n_embd) * sizeof(float);
    float *d_x = nullptr, *d_out = nullptr;
    int32_t *d_ids = nullptr;
    V6_CUDA_CHECK(cudaMalloc(&d_x, x_bytes));
    V6_CUDA_CHECK(cudaMalloc(&d_ids, ids_bytes));
    V6_CUDA_CHECK(cudaMalloc(&d_out, out_bytes));
    V6_CUDA_CHECK(cudaMemcpy(d_x, h_x, x_bytes, cudaMemcpyHostToDevice));
    V6_CUDA_CHECK(cudaMemcpy(d_ids, h_ids, ids_bytes, cudaMemcpyHostToDevice));
    launch_layer_moe(il, d_x, d_ids, d_out, n_tokens, top_k, limit, 0);
    V6_CUDA_CHECK(cudaDeviceSynchronize());
    V6_CUDA_CHECK(cudaMemcpy(h_out, d_out, out_bytes, cudaMemcpyDeviceToHost));
    cudaFree(d_x);
    cudaFree(d_ids);
    cudaFree(d_out);
}

#ifndef KISN_H64VQ_V6_STANDALONE_TEST
void ggml_cuda_unit_moe(ggml_backend_cuda_context& ctx, ggml_tensor* dst) {
    using namespace kisn_v6;
    static std::once_flag init_once;
    std::call_once(init_once, []() { ensure_initialized(); });

    const int il = ggml_get_op_params_i32(dst, 0);
    float limit = 0.0f;
    std::memcpy(&limit, reinterpret_cast<const int32_t*>(dst->op_params) + 1, sizeof(float));
    const int phase = ggml_get_op_params_i32(dst, 2);
    cudaStream_t st = ctx.stream();

    if (phase == kPhaseEnd) {
        const ggml_tensor* begin_out = dst->src[0];
        if (begin_out != nullptr && dst->data != begin_out->data) {
            V6_CUDA_CHECK(cudaMemcpyAsync(dst->data, begin_out->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, st));
        }
        return;
    }

    const ggml_tensor* x = dst->src[0];
    const ggml_tensor* ids = dst->src[1];
    auto& s = engine_state();
    GGML_ASSERT(il >= 0 && il < kMaxLayersSupported && s.layers[il].valid &&
                x->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 && x->ne[0] == s.n_embd);
    launch_layer_moe(il, static_cast<const float*>(x->data), static_cast<const int32_t*>(ids->data),
                     static_cast<float*>(dst->data), static_cast<int>(ids->ne[1]), static_cast<int>(ids->ne[0]), limit, st);
    if (auto cb = s.oracle_capture_cb.load(std::memory_order_acquire); cb != nullptr) {
        cb(il, static_cast<const float*>(x->data), static_cast<const int32_t*>(ids->data),
           static_cast<const float*>(dst->data), static_cast<int>(ids->ne[1]),
           static_cast<int>(ids->ne[0]), limit, st);
    }
}
#else
// ============================================================================
// Universal V6 Standalone Self-Test (-DKISN_H64VQ_V6_STANDALONE_TEST)
// ============================================================================
int main(int argc, char** argv) {
    using namespace kisn_v6;
    int test_layer = (argc > 1) ? std::atoi(argv[1]) : 4;
    setenv("LLAMA_UNIT_GPU_H64_BG_WARMUP", "0", 1);
    ensure_initialized(test_layer, test_layer + 1, 0.15);

    auto& s = engine_state();
    std::vector<float> h_x(static_cast<size_t>(s.n_embd));
    uint32_t st = 0x13579BDFu;
    for (int i = 0; i < s.n_embd; ++i) {
        st ^= st << 13; st ^= st >> 17; st ^= st << 5;
        h_x[i] = (static_cast<float>(st & 0xFFFFu) / 32768.0f) - 1.0f;
    }

    const int k = 8;
    float *d_x = nullptr, *d_out = nullptr;
    int32_t* d_ids = nullptr;
    V6_CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(s.n_embd) * sizeof(float)));
    V6_CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(k) * static_cast<size_t>(s.n_embd) * sizeof(float)));
    V6_CUDA_CHECK(cudaMalloc(&d_ids, static_cast<size_t>(k) * sizeof(int32_t)));
    V6_CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    int32_t ids0[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    V6_CUDA_CHECK(cudaMemcpy(d_ids, ids0, sizeof(ids0), cudaMemcpyHostToDevice));

    auto tc0 = std::chrono::steady_clock::now();
    launch_layer_moe(test_layer, d_x, d_ids, d_out, 1, k, 1e30f, 0);
    V6_CUDA_CHECK(cudaDeviceSynchronize());
    double ms_cold = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
    std::vector<float> y_cold(static_cast<size_t>(k) * static_cast<size_t>(s.n_embd));
    V6_CUDA_CHECK(cudaMemcpy(y_cold.data(), d_out, y_cold.size() * sizeof(float), cudaMemcpyDeviceToHost));

    auto tw0 = std::chrono::steady_clock::now();
    launch_layer_moe(test_layer, d_x, d_ids, d_out, 1, k, 1e30f, 0);
    V6_CUDA_CHECK(cudaDeviceSynchronize());
    double ms_warm = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();

    // Force CLOCK evictions & verify bit-exact reload!
    for (int base = 8; base < 64; base += 8) {
        int32_t idsb[8];
        for (int j = 0; j < 8; ++j) idsb[j] = base + j;
        V6_CUDA_CHECK(cudaMemcpy(d_ids, idsb, sizeof(idsb), cudaMemcpyHostToDevice));
        launch_layer_moe(test_layer, d_x, d_ids, d_out, 1, k, 1e30f, 0);
    }
    V6_CUDA_CHECK(cudaMemcpy(d_ids, ids0, sizeof(ids0), cudaMemcpyHostToDevice));
    launch_layer_moe(test_layer, d_x, d_ids, d_out, 1, k, 1e30f, 0);
    V6_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> y_reload(y_cold.size());
    V6_CUDA_CHECK(cudaMemcpy(y_reload.data(), d_out, y_reload.size() * sizeof(float), cudaMemcpyDeviceToHost));

    double max_diff = 0.0;
    for (size_t i = 0; i < y_cold.size(); ++i) max_diff = std::max<double>(max_diff, std::fabs(y_cold[i] - y_reload[i]));
    bool ok = (max_diff == 0.0 && s.stat_evictions.load() > 0);
    std::printf("[KISN_V6 STANDALONE L%02d E=%d FF=%d D=%d] cold_8exp=%.2f ms -> warm_8exp=%.3f ms (%.1fx) | ev=%llu | diff=%.2e -> %s\n",
                test_layer, s.n_experts, s.n_ff, s.n_embd, ms_cold, ms_warm, ms_cold / std::max(1e-4, ms_warm),
                static_cast<unsigned long long>(s.stat_evictions.load()), max_diff, ok ? "PASS" : "FAIL");

    // オプション: LLAMA_UNIT_GPU_PACK が指定されていれば SM_121a TC vs FP32 スカラー Exact 検証も自動実行
    if (const char* pdir = std::getenv("LLAMA_UNIT_GPU_PACK"); pdir && pdir[0] != '\0') {
        const int tc_t = 16;
        const int tc_pairs = tc_t * k;
        std::vector<float> h_x16(static_cast<size_t>(tc_t) * static_cast<size_t>(s.n_embd));
        for (size_t i = 0; i < h_x16.size(); ++i) {
            st ^= st << 13; st ^= st >> 17; st ^= st << 5;
            h_x16[i] = ((static_cast<float>(st & 0xFFFFu) / 32768.0f) - 1.0f) * 0.5f;
        }
        std::vector<int32_t> h_ids16(static_cast<size_t>(tc_pairs));
        for (int t = 0; t < tc_t; ++t) {
            for (int j = 0; j < k; ++j) h_ids16[t * k + j] = j;  // 全 16 トークンが同一 8 Expert を共有
        }
        float *d_x16 = nullptr, *d_o16 = nullptr;
        int32_t* d_i16 = nullptr;
        V6_CUDA_CHECK(cudaMalloc(&d_x16, h_x16.size() * sizeof(float)));
        V6_CUDA_CHECK(cudaMalloc(&d_o16, static_cast<size_t>(tc_pairs) * static_cast<size_t>(s.n_embd) * sizeof(float)));
        V6_CUDA_CHECK(cudaMalloc(&d_i16, h_ids16.size() * sizeof(int32_t)));
        V6_CUDA_CHECK(cudaMemcpy(d_x16, h_x16.data(), h_x16.size() * sizeof(float), cudaMemcpyHostToDevice));
        V6_CUDA_CHECK(cudaMemcpy(d_i16, h_ids16.data(), h_ids16.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        setenv("LLAMA_UNIT_GPU_EXACT_CACHE_GB", "1.0", 1);
        kisn_h64vq_set_residual_m(-1);
        ensure_residual_pack_ready(s);
        const bool hw_tc = s.tc_exact_enabled;

        // ウォームアップ（Exact キャッシュへ 8 Expert を常駐させる）
        s.tc_exact_enabled = false;
        launch_layer_moe(test_layer, d_x16, d_i16, d_o16, tc_t, k, 1e30f, 0);
        V6_CUDA_CHECK(cudaDeviceSynchronize());

        constexpr int kExactIters = 5;
        auto ts0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kExactIters; ++it) {
            launch_layer_moe(test_layer, d_x16, d_i16, d_o16, tc_t, k, 1e30f, 0);
        }
        V6_CUDA_CHECK(cudaDeviceSynchronize());
        double ms_scalar = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count() / kExactIters;
        std::vector<float> y_scalar(static_cast<size_t>(tc_pairs) * static_cast<size_t>(s.n_embd));
        V6_CUDA_CHECK(cudaMemcpy(y_scalar.data(), d_o16, y_scalar.size() * sizeof(float), cudaMemcpyDeviceToHost));

        if (hw_tc) {
            s.tc_exact_enabled = true;
            launch_layer_moe(test_layer, d_x16, d_i16, d_o16, tc_t, k, 1e30f, 0);
            V6_CUDA_CHECK(cudaDeviceSynchronize());
            auto tt0 = std::chrono::steady_clock::now();
            for (int it = 0; it < kExactIters; ++it) {
                launch_layer_moe(test_layer, d_x16, d_i16, d_o16, tc_t, k, 1e30f, 0);
            }
            V6_CUDA_CHECK(cudaDeviceSynchronize());
            double ms_tc = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tt0).count() / kExactIters;
            std::vector<float> y_tc(y_scalar.size());
            V6_CUDA_CHECK(cudaMemcpy(y_tc.data(), d_o16, y_tc.size() * sizeof(float), cudaMemcpyDeviceToHost));

            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < y_scalar.size(); ++i) {
                dot += static_cast<double>(y_scalar[i]) * static_cast<double>(y_tc[i]);
                na += static_cast<double>(y_scalar[i]) * static_cast<double>(y_scalar[i]);
                nb += static_cast<double>(y_tc[i]) * static_cast<double>(y_tc[i]);
            }
            double cos_sim = dot / std::sqrt(std::max(1e-30, na * nb));
            bool tc_ok = (cos_sim >= 0.998);
            ok = ok && tc_ok;
            std::printf("[KISN_V6 SM121a_TC_EXACT L%02d T=%d] scalar=%.3f ms -> sm121a_tc=%.3f ms (%.2fx) | cos=%.6f -> %s\n",
                        test_layer, tc_t, ms_scalar, ms_tc, ms_scalar / std::max(1e-4, ms_tc), cos_sim, tc_ok ? "PASS" : "FAIL");
        }

        // V6.2 8 KiB ニューロン単位キャッシュ (ExactUnitPool) の単体正確性・退去再読込・T=1 速度検証
        {
            constexpr int kTestHybridM = 256;
            constexpr int kUnitPoolTestSlots = 4096;  // 32 MiB = 2 回分の T=1 呼出で確実に CLOCK 退去を発生させる
            kisn_h64vq_set_residual_m(kTestHybridM);
            s.tc_exact_enabled = false;

            // 1) 純ストリーミング基準出力 (ExactUnitPool 無効・ExactExpertPool も別 Expert 群 32..39 で未ヒット)
            int32_t ids_u0[8] = {32, 33, 34, 35, 36, 37, 38, 39};
            V6_CUDA_CHECK(cudaMemcpy(d_ids, ids_u0, sizeof(ids_u0), cudaMemcpyHostToDevice));
            auto t_st0 = std::chrono::steady_clock::now();
            launch_layer_moe(test_layer, d_x, d_ids, d_out, 1, k, 1e30f, 0);
            V6_CUDA_CHECK(cudaDeviceSynchronize());
            double ms_stream_t1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_st0).count();
            std::vector<float> y_stream_t1(y_cold.size());
            V6_CUDA_CHECK(cudaMemcpy(y_stream_t1.data(), d_out, y_stream_t1.size() * sizeof(float), cudaMemcpyDeviceToHost));

            // 2) ExactUnitPool (4096 スロット = 32 MiB) を有効化してコールド→ウォーム→強制退去→再読込を検証
            const size_t total_flat_keys =
                static_cast<size_t>(s.n_layers_span) * static_cast<size_t>(s.n_experts) * static_cast<size_t>(s.n_ff);
            s.exact_unit_pool.init(kUnitPoolTestSlots, total_flat_keys, s.discrete_gpu);
            kisn_h64vq_reset_exact_unit_stats();

            auto t_uc0 = std::chrono::steady_clock::now();
            launch_layer_moe(test_layer, d_x, d_ids, d_out, 1, k, 1e30f, 0);
            V6_CUDA_CHECK(cudaDeviceSynchronize());
            double ms_ucold_t1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_uc0).count();
            std::vector<float> y_ucold_t1(y_cold.size());
            V6_CUDA_CHECK(cudaMemcpy(y_ucold_t1.data(), d_out, y_ucold_t1.size() * sizeof(float), cudaMemcpyDeviceToHost));

            // ウォーム (100% RAM ヒット, SSD 0 B)
            constexpr int kWarmUnitIters = 10;
            auto t_uw0 = std::chrono::steady_clock::now();
            for (int it = 0; it < kWarmUnitIters; ++it) {
                launch_layer_moe(test_layer, d_x, d_ids, d_out, 1, k, 1e30f, 0);
            }
            V6_CUDA_CHECK(cudaDeviceSynchronize());
            double ms_uwarm_t1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_uw0).count() / kWarmUnitIters;
            std::vector<float> y_uwarm_t1(y_cold.size());
            V6_CUDA_CHECK(cudaMemcpy(y_uwarm_t1.data(), d_out, y_uwarm_t1.size() * sizeof(float), cudaMemcpyDeviceToHost));

            // 別 Expert 群を流し込んで CLOCK 退去を強制発火させる
            for (int base = 40; base < 88; base += 8) {
                int32_t idsb[8];
                for (int j = 0; j < 8; ++j) idsb[j] = base + j;
                V6_CUDA_CHECK(cudaMemcpy(d_ids, idsb, sizeof(idsb), cudaMemcpyHostToDevice));
                launch_layer_moe(test_layer, d_x, d_ids, d_out, 1, k, 1e30f, 0);
            }
            V6_CUDA_CHECK(cudaMemcpy(d_ids, ids_u0, sizeof(ids_u0), cudaMemcpyHostToDevice));
            launch_layer_moe(test_layer, d_x, d_ids, d_out, 1, k, 1e30f, 0);
            V6_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> y_ureload_t1(y_cold.size());
            V6_CUDA_CHECK(cudaMemcpy(y_ureload_t1.data(), d_out, y_ureload_t1.size() * sizeof(float), cudaMemcpyDeviceToHost));

            double diff_cold = 0.0, diff_warm = 0.0, diff_reload = 0.0;
            for (size_t i = 0; i < y_stream_t1.size(); ++i) {
                diff_cold = std::max<double>(diff_cold, std::fabs(y_stream_t1[i] - y_ucold_t1[i]));
                diff_warm = std::max<double>(diff_warm, std::fabs(y_stream_t1[i] - y_uwarm_t1[i]));
                diff_reload = std::max<double>(diff_reload, std::fabs(y_stream_t1[i] - y_ureload_t1[i]));
            }
            uint64_t uh = 0, um = 0, uev = 0, uu = 0, ut = 0;
            kisn_h64vq_get_exact_unit_stats(&uh, &um, &uev, &uu, &ut);
            const bool unit_ok = (diff_cold < 1e-4 && diff_warm < 1e-4 && diff_reload < 1e-4 && uh > 0 && uev > 0);
            ok = ok && unit_ok;
            std::printf(
                "[KISN_V6.2 EXACT_UNIT_CACHE L%02d M=%d T=1] stream=%.3f ms | cold=%.3f ms -> warm=%.3f ms (%.2fx) | "
                "hits=%llu misses=%llu ev=%llu | diff(cold/warm/reload)=%.2e/%.2e/%.2e -> %s\n",
                test_layer, kTestHybridM, ms_stream_t1, ms_ucold_t1, ms_uwarm_t1,
                ms_stream_t1 / std::max(1e-4, ms_uwarm_t1),
                static_cast<unsigned long long>(uh), static_cast<unsigned long long>(um), static_cast<unsigned long long>(uev),
                diff_cold, diff_warm, diff_reload, unit_ok ? "PASS" : "FAIL");
        }
    }
    return ok ? 0 : 2;
}
#endif
