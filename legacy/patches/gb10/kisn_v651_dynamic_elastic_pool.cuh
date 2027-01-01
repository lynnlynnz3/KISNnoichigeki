// ============================================================================
// KISNnoichigeki V6.5.1 — Zero-Swap Dynamic Elastic UMA Expert Pool
// ============================================================================
// 責務 (Responsibility):
//   - Swap = 0 B 環境（NVIDIA DGX Spark / GB10 128 GB Unified Memory 等）において、
//     固定 `H64_RAM_GB` 指定による「OOM 墜落（過大指定）」と「空き RAM 放置＋LRU スラッシング
//     （過小指定）」の両方を解消する動的伸縮キャッシュ（Grow / Shrink）を提供する。
//   - 起動時は全エキスパート分の仮想アドレス空間のみ `mmap(MAP_PRIVATE | MAP_ANONYMOUS)` で予約し
//     （物理 RAM 消費 0 B）、推論中の `/proc/meminfo`（`MemAvailable` と `SwapUsed`）を監視して:
//       1) 空き余裕あり (`SwapUsed == 0 && MemAvailable >= reserve_high_gib`):
//          追い出しを行わず `active_limit_slots` を段階拡張（Grow）。
//       2) メモリ圧迫 (`SwapUsed > 0 || MemAvailable < reserve_low_gib`):
//          未ピン留めの低優先スロットを退去し、隣接スロットを絶対に侵さない
//          「内側ページ境界整列 `madvise(MADV_DONTNEED)`」で物理 RAM を Linux OS へ即時返却（Shrink）。
//   - 投機検証 (`tc > 1`) の棄却ドラフト由来のエキスパートによるキャッシュ汚染を防ぐ
//     2-bit Speculative-Aware CLOCK 優先度（確定 AR `ref=2` / 投機ミス `ref=0`）を内蔵する。
//
// 所有権と同期不変条件 (Ownership & Synchronization Invariants):
//   - 呼び出し元はすべての公開メソッドを `mu_lru` 排他ロック下で呼ぶこと。
//   - `shrink_on_pressure()` および退去を伴う `try_allocate_or_evict()` を呼ぶ前に、
//     先行する GPU ストリームの読み取り完了（`cudaStreamSynchronize`）が保証されていること。
//   - `pinned[sl] == 1` のスロットは、いかなるメモリ圧迫下でも退去・`MADV_DONTNEED` されない。
//   - `MADV_DONTNEED` はスロット領域の「内側 OS ページ境界」`[ceil_page, floor_page)` のみに適用し、
//     隣接スロットとページを共有する端バイトを一切ゼロ化しない。
//
// ここでは扱わないこと (Out of Scope):
//   - Discrete PCIe GPU (`discrete_gpu == true`) での `cudaHostRegisterMapped` 動的伸縮
//     （PCIe ピン固定メモリは `MADV_DONTNEED` 不可のため、静的上限モードへ自動フォールバックする）。
// ============================================================================

#pragma once

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

namespace kisn_v651 {

// ---- 単位付き名前定数（チューニング可能値・システム保護値） ----
static constexpr double kBytesPerGib = 1024.0 * 1024.0 * 1024.0;
static constexpr double kKibPerGib = 1024.0 * 1024.0;
static constexpr size_t kProcMeminfoLineBufBytes = 256;
static constexpr size_t kFallbackOsPageBytes = 4096;
static constexpr double kMinReserveLowGib = 0.5;
static constexpr double kMinHysteresisGapGib = 0.5;
static constexpr double kBgWarmupExtraHeadroomGib = 1.0;
static constexpr double kDefaultReserveLowGib = 2.5;    // これ未満または Swap>0 で即時 Shrink
static constexpr double kDefaultReserveHighGib = 3.5;   // これ以上かつ Swap==0 で安全 Grow（ヒステリシス 1.0 GiB）
static constexpr int64_t kDefaultMemCheckIntervalMs = 200;
static constexpr int32_t kDefaultMinDynamicSlots = 256; // 1 層全ピン留めを保証する下限スロット数
static constexpr int32_t kDynamicGrowStepSlots = 32;    // 1 回の拡張上限（急激なオーバーシュート防止）
static constexpr int32_t kDynamicShrinkBatchSlots = 32; // 1 回の圧迫返却バッチ（~210 MiB）
static constexpr int32_t kDynamicShrinkMaxPerCall = 128;// 1 層呼出あたり最大返却数（~850 MiB）
static constexpr uint8_t kCommittedArHitRefCount = 2;   // 確定 AR (tc==1) ヒットの 2-bit 保護値
static constexpr uint8_t kCommittedArMissRefCount = 1;  // 確定 AR (tc==1) 新規取得の初期値
static constexpr uint8_t kSpeculativeMissRefCount = 0;  // 投機検証 (tc>1) 新規取得の試用値（汚染防止）
static constexpr uint8_t kMaxClockRefCount = 2;

struct LinuxMemSnapshot {
    bool valid = false;
    double mem_available_gib = 0.0;
    uint64_t swap_used_kib = 0;
};

// `/proc/meminfo` から `MemAvailable` と `SwapUsed` を読み取る（Linux 専用、約 15 µs）。
inline LinuxMemSnapshot read_linux_mem_snapshot() {
    LinuxMemSnapshot snap{};
    std::FILE* fp = std::fopen("/proc/meminfo", "r");
    if (!fp) return snap;

    uint64_t mem_avail_kib = 0;
    uint64_t swap_total_kib = 0;
    uint64_t swap_free_kib = 0;
    bool got_avail = false;
    bool got_swap_total = false;
    bool got_swap_free = false;

    char line[kProcMeminfoLineBufBytes];
    while (std::fgets(line, sizeof(line), fp)) {
        unsigned long long val_kib = 0;
        if (!got_avail && std::sscanf(line, "MemAvailable: %llu kB", &val_kib) == 1) {
            mem_avail_kib = static_cast<uint64_t>(val_kib);
            got_avail = true;
        } else if (!got_swap_total && std::sscanf(line, "SwapTotal: %llu kB", &val_kib) == 1) {
            swap_total_kib = static_cast<uint64_t>(val_kib);
            got_swap_total = true;
        } else if (!got_swap_free && std::sscanf(line, "SwapFree: %llu kB", &val_kib) == 1) {
            swap_free_kib = static_cast<uint64_t>(val_kib);
            got_swap_free = true;
        }
        if (got_avail && got_swap_total && got_swap_free) break;
    }
    std::fclose(fp);

    if (got_avail) {
        snap.valid = true;
        snap.mem_available_gib = static_cast<double>(mem_avail_kib) / kKibPerGib;
        snap.swap_used_kib = (got_swap_total && got_swap_free && swap_total_kib > swap_free_kib)
                                 ? (swap_total_kib - swap_free_kib)
                                 : 0;
    }
    return snap;
}

inline int64_t steady_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// スロット領域の内側 OS ページ境界 `[ceil_page, floor_page)` のみへ `madvise(MADV_DONTNEED)` を発行し、
// 物理 RAM を Linux カーネルへ返却する。隣接スロットと共有する端ページには絶対に触れない。
inline size_t release_slot_pages_inward_aligned(uint8_t* slot_ptr, size_t slot_bytes, size_t os_page_bytes) {
    // 安全性不変条件: OS ページサイズは 2 の冪であること（ビットマスク整列の前提）。
    if (!slot_ptr || slot_bytes == 0 || os_page_bytes == 0 || (os_page_bytes & (os_page_bytes - 1)) != 0) {
        return 0;
    }
    const uintptr_t raw_start = reinterpret_cast<uintptr_t>(slot_ptr);
    const uintptr_t raw_end = raw_start + static_cast<uintptr_t>(slot_bytes);
    const uintptr_t mask = static_cast<uintptr_t>(os_page_bytes - 1);
    const uintptr_t aligned_start = (raw_start + mask) & ~mask;
    const uintptr_t aligned_end = raw_end & ~mask;
    if (aligned_end <= aligned_start) return 0;

    const size_t reclaim_bytes = static_cast<size_t>(aligned_end - aligned_start);
    const int rc = madvise(reinterpret_cast<void*>(aligned_start), reclaim_bytes, MADV_DONTNEED);
    return (rc == 0) ? reclaim_bytes : 0;
}

// テスト時に `/proc/meminfo` の代わりに決定論的メモリ状況を注入するためのコールバック型。
using MemProbeFn = std::function<LinuxMemSnapshot()>;

struct DynamicElasticPoolState {
    bool enabled = false;
    int32_t max_virtual_slots = 0;
    int32_t active_limit_slots = 0;
    int32_t high_water_slots = 0;
    int32_t min_dynamic_slots = kDefaultMinDynamicSlots;
    size_t os_page_bytes = kFallbackOsPageBytes;
    double reserve_low_gib = kDefaultReserveLowGib;
    double reserve_high_gib = kDefaultReserveHighGib;
    int64_t check_interval_ms = kDefaultMemCheckIntervalMs;
    int64_t last_check_ms = 0;
    std::vector<int32_t> free_list;

    // 観測メトリクス（ログ出力・単体検証用）
    uint64_t stat_grows = 0;
    uint64_t stat_shrinks = 0;
    uint64_t stat_reclaimed_bytes = 0;
    bool last_mem_valid = false;
    double last_mem_avail_gib = 0.0;
    uint64_t last_swap_used_kib = 0;

    MemProbeFn mem_probe = read_linux_mem_snapshot;

    void configure(
        bool enable_dynamic,
        int32_t virtual_slots,
        int32_t initial_limit_slots,
        double low_gib,
        double high_gib,
        int32_t min_slots) {
        enabled = enable_dynamic;
        max_virtual_slots = std::max<int32_t>(0, virtual_slots);
        if (max_virtual_slots == 0) {
            min_dynamic_slots = 0;
            active_limit_slots = 0;
        } else {
            min_dynamic_slots = std::max<int32_t>(1, std::min<int32_t>(min_slots, max_virtual_slots));
            active_limit_slots = std::max<int32_t>(min_dynamic_slots, std::min<int32_t>(initial_limit_slots, max_virtual_slots));
        }
        high_water_slots = 0;
        reserve_low_gib = std::max(kMinReserveLowGib, low_gib);
        reserve_high_gib = std::max(reserve_low_gib + kMinHysteresisGapGib, high_gib);
        long ps = sysconf(_SC_PAGESIZE);
        os_page_bytes = (ps > 0 && (static_cast<size_t>(ps) & (static_cast<size_t>(ps) - 1)) == 0)
                            ? static_cast<size_t>(ps)
                            : kFallbackOsPageBytes;
        free_list.clear();
        last_check_ms = 0;
        last_mem_valid = false;
        stat_grows = 0;
        stat_shrinks = 0;
        stat_reclaimed_bytes = 0;
    }

    LinuxMemSnapshot sample_memory(bool force_now) {
        const int64_t now = steady_now_ms();
        if (!force_now && last_check_ms != 0 && (now - last_check_ms) < check_interval_ms) {
            LinuxMemSnapshot cached{};
            cached.valid = last_mem_valid;
            cached.mem_available_gib = last_mem_avail_gib;
            cached.swap_used_kib = last_swap_used_kib;
            return cached;
        }
        LinuxMemSnapshot snap = mem_probe ? mem_probe() : read_linux_mem_snapshot();
        if (snap.valid) {
            last_check_ms = now;
            last_mem_valid = true;
            last_mem_avail_gib = snap.mem_available_gib;
            last_swap_used_kib = snap.swap_used_kib;
        }
        return snap;
    }

    // 空き RAM に十分余裕があるとき、キャッシュ退去の代わりに `active_limit_slots` を段階拡張する。
    bool try_grow(size_t slot_bytes, int32_t current_resident_slots) {
        if (!enabled || slot_bytes == 0 || active_limit_slots >= max_virtual_slots) return false;
        const LinuxMemSnapshot snap = sample_memory(true);
        if (!snap.valid || snap.swap_used_kib > 0 || snap.mem_available_gib < reserve_high_gib) {
            return false;
        }
        const double headroom_bytes = (snap.mem_available_gib - reserve_high_gib) * kBytesPerGib;
        const double raw_fit_slots = headroom_bytes / static_cast<double>(slot_bytes);
        if (raw_fit_slots < 1.0) return false;

        const int32_t step = static_cast<int32_t>(
            std::min<double>(static_cast<double>(kDynamicGrowStepSlots), raw_fit_slots));
        if (step <= 0) return false;
        const int32_t target = std::min<int32_t>(
            max_virtual_slots,
            std::max<int32_t>(active_limit_slots, current_resident_slots) + step);
        if (target <= active_limit_slots) return false;

        active_limit_slots = target;
        stat_grows += 1;
        return true;
    }
};

}  // namespace kisn_v651
