// ============================================================================
// KISNnoichigeki V6.5.1 — Standalone Unit Test for Dynamic Elastic UMA Pool
// ============================================================================
// 責務 (Responsibility):
//   - `kisn_v651_dynamic_elastic_pool.cuh` の 6 つの安全性・動作不変条件を
//     GPU / 552B モデル不要（RAM ~160 MiB、実行時間 < 1 秒、`-DNDEBUG` 下でも無効化されない
//     `KISN_REQUIRE` 検査）で厳密検証する:
//       1) Virtual-only 予約: 仮想空間予約直後は実物理 RSS (`VmRSS`) がほぼ増えないこと。
//       2) Dynamic Grow: 空き RAM 余裕時に退去 0 回で上限が自動拡張されること。
//       3) Dynamic Shrink + Real `VmRSS` Drop + Adjacent Full-Byte Integrity:
//          メモリ圧迫 (`MemAvailable < reserve_low` または `SwapUsed > 0`) 時に
//          未ピン留めスロットが `MADV_DONTNEED` で解放され、OS の `VmRSS` が実際に
//          返却バイト数の 90% 以上減少すること、かつ隣接する生存スロットの**全バイト**
//          （`memcmp` 全数照合）が 1 ビットも壊れないこと（非ページ倍数スロットサイズで検証）。
//       4) Pinned Immunity: ピン留めスロットは極限圧迫下でも絶対に退去・解放されないこと。
//       5) Speculative-Aware 2-Bit CLOCK: 確定 AR (`ref=2`) が投機ミス (`ref=0`) 群より
//          確実に生存すること。
//       6) Edge-Case Safety: `virtual_slots == 0` 初期化で `active_limit_slots == 0` となること、
//          および `MemAvailable == 0.0 GiB && SwapUsed == 0` 時のキャッシュ値 `valid == true` 保持。
//
// ここでは扱わないこと (Out of Scope):
//   - 552B 推論スループット測定（GB10 本番ベンチマーク側の責務）。
// ============================================================================

#include "kisn_v651_dynamic_elastic_pool.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define KISN_REQUIRE(cond)                                                                      \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "[FAIL] Requirement failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

namespace {

// テスト専用定数（非 64 KiB 倍数・非 4 KiB 倍数を含む意図的な端数スロットサイズ！）
// 実 DeepSeek-V4.1 H64-VQ スロット (~6.7 MiB) の縮小モデルとして ~2.001 MiB を使用。
static constexpr double kBytesPerMib = 1024.0 * 1024.0;
static constexpr uint64_t kBytesPerKib = 1024ull;
static constexpr uint64_t kMaxVirtualBootRssDeltaBytes = 8ull * 1024ull * 1024ull;
static constexpr size_t kTestSlotBytes = 2 * 1024 * 1024 + 1234;  // 端数 1234 B で境界ページ共有を強制！
static constexpr int32_t kTestMaxVirtualSlots = 128;              // 仮想 ~256 MiB
static constexpr int32_t kTestInitialLimitSlots = 16;             // 初期 ~32 MiB
static constexpr int32_t kTestMinDynamicSlots = 8;
static constexpr int32_t kTestExpertsPerLayer = 256;
static constexpr double kTestReserveLowGib = 2.5;
static constexpr double kTestReserveHighGib = 3.5;
static constexpr double kMinExpectedRssDropFraction = 0.90;

// Linux `/proc/self/status` から現プロセスの実物理メモリ `VmRSS` (bytes) を取得。
uint64_t read_self_vm_rss_bytes() {
    std::FILE* fp = std::fopen("/proc/self/status", "r");
    if (!fp) return 0;
    char line[kisn_v651::kProcMeminfoLineBufBytes];
    uint64_t rss_kib = 0;
    while (std::fgets(line, sizeof(line), fp)) {
        unsigned long long v = 0;
        if (std::sscanf(line, "VmRSS: %llu kB", &v) == 1) {
            rss_kib = static_cast<uint64_t>(v);
            break;
        }
    }
    std::fclose(fp);
    return rss_kib * kBytesPerKib;
}

// テスト用ハーネス: `ExpertPool` と同一の CLOCK-LRU + Dynamic Elastic ロジックを再現して検証。
struct TestableElasticPool {
    size_t slot_bytes = 0;
    int32_t n_slots = 0;
    int32_t used_slots = 0;
    int32_t clock_hand = 0;
    uint8_t* base = nullptr;
    std::vector<int32_t> owner_key;
    std::vector<uint8_t> ref_bit;
    std::vector<uint8_t> pinned;
    kisn_v651::DynamicElasticPoolState dyn;

    void init_dynamic(size_t bytes_per_slot, int32_t max_virt, int32_t init_lim, int32_t min_sl) {
        slot_bytes = bytes_per_slot;
        dyn.configure(true, max_virt, init_lim, kTestReserveLowGib, kTestReserveHighGib, min_sl);
        n_slots = dyn.active_limit_slots;
        used_slots = 0;
        clock_hand = 0;

        const size_t total_virt = static_cast<size_t>(max_virt) * slot_bytes;
        void* p = mmap(nullptr, total_virt, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        KISN_REQUIRE(p != MAP_FAILED);
        madvise(p, total_virt, MADV_HUGEPAGE);
        base = static_cast<uint8_t*>(p);

        owner_key.assign(static_cast<size_t>(max_virt), -1);
        ref_bit.assign(static_cast<size_t>(max_virt), 0);
        pinned.assign(static_cast<size_t>(max_virt), 0);
    }

    ~TestableElasticPool() {
        if (base && dyn.max_virtual_slots > 0) {
            munmap(base, static_cast<size_t>(dyn.max_virtual_slots) * slot_bytes);
        }
    }

    int32_t allocate_or_evict(
        int32_t new_key,
        int32_t* slot_of_table,
        int n_experts,
        uint8_t init_ref,
        bool& did_evict) {
        if (used_slots >= dyn.active_limit_slots) {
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
            slot_of_table[(old_key >> 12) * n_experts + (old_key & 0xFFF)] = -1;
            owner_key[sl] = new_key;
            ref_bit[sl] = init_ref;
            did_evict = true;
            return sl;
        }
        did_evict = false;
        return -1;
    }

    int32_t shrink_on_pressure(int32_t* slot_of_table, int n_experts, int32_t max_release_slots) {
        const auto snap = dyn.sample_memory(true);
        if (!snap.valid) return 0;
        if (snap.swap_used_kib == 0 && snap.mem_available_gib >= dyn.reserve_low_gib) return 0;

        int32_t released = 0;
        const int32_t sweep_bound = std::max<int32_t>(1, dyn.high_water_slots);
        const int32_t max_steps = (static_cast<int32_t>(kisn_v651::kMaxClockRefCount) + 2) * sweep_bound;
        for (int32_t pass = 0; pass < max_steps && released < max_release_slots && used_slots > dyn.min_dynamic_slots; ++pass) {
            int32_t sl = clock_hand % sweep_bound;
            clock_hand = (sl + 1) % sweep_bound;
            if (pinned[sl] || owner_key[sl] < 0) continue;
            if (ref_bit[sl] > 0) {
                ref_bit[sl] -= 1;
                continue;
            }
            int32_t old_key = owner_key[sl];
            slot_of_table[(old_key >> 12) * n_experts + (old_key & 0xFFF)] = -1;
            owner_key[sl] = -1;
            ref_bit[sl] = 0;
            used_slots -= 1;
            dyn.free_list.push_back(sl);
            dyn.stat_reclaimed_bytes += kisn_v651::release_slot_pages_inward_aligned(
                base + static_cast<size_t>(sl) * slot_bytes, slot_bytes, dyn.os_page_bytes);
            released += 1;
        }
        if (released > 0) {
            dyn.active_limit_slots = std::max<int32_t>(dyn.min_dynamic_slots, used_slots);
            n_slots = dyn.active_limit_slots;
            dyn.stat_shrinks += static_cast<uint64_t>(released);
        }
        return released;
    }

    void fill_slot_pattern(int32_t sl, uint8_t tag) {
        uint8_t* ptr = base + static_cast<size_t>(sl) * slot_bytes;
        std::memset(ptr, tag, slot_bytes);
        ptr[0] = static_cast<uint8_t>(tag ^ 0x5Au);
        ptr[slot_bytes - 1] = static_cast<uint8_t>(tag ^ 0xA5u);
    }

    bool verify_slot_all_bytes(int32_t sl, uint8_t tag, std::vector<uint8_t>& ref_buf) const {
        std::memset(ref_buf.data(), tag, slot_bytes);
        ref_buf[0] = static_cast<uint8_t>(tag ^ 0x5Au);
        ref_buf[slot_bytes - 1] = static_cast<uint8_t>(tag ^ 0xA5u);
        const uint8_t* ptr = base + static_cast<size_t>(sl) * slot_bytes;
        return std::memcmp(ptr, ref_buf.data(), slot_bytes) == 0;
    }
};

}  // namespace

int main() {
    const uint64_t rss_before_mmap = read_self_vm_rss_bytes();
    TestableElasticPool pool;
    pool.init_dynamic(kTestSlotBytes, kTestMaxVirtualSlots, kTestInitialLimitSlots, kTestMinDynamicSlots);
    const uint64_t rss_after_mmap = read_self_vm_rss_bytes();

    // Test 1: Virtual-only mmap commits < 8 MiB physical RAM despite 256 MiB virtual reservation
    if (rss_before_mmap > 0 && rss_after_mmap > 0) {
        const uint64_t mmap_delta = (rss_after_mmap > rss_before_mmap) ? (rss_after_mmap - rss_before_mmap) : 0;
        KISN_REQUIRE(mmap_delta < kMaxVirtualBootRssDeltaBytes);
    }

    std::vector<int32_t> slot_of(4 * kTestExpertsPerLayer, -1);

    // 決定論的メモリプローブを注入（初期は空き 12 GiB、Swap 0 KiB）
    double sim_avail_gib = 12.0;
    uint64_t sim_swap_kib = 0;
    pool.dyn.mem_probe = [&]() -> kisn_v651::LinuxMemSnapshot {
        return {true, sim_avail_gib, sim_swap_kib};
    };

    // Test 2: Dynamic Grow — 初期上限 16 を超えて 64 スロット確保しても退去 0 回で自動拡張
    for (int i = 0; i < 64; ++i) {
        bool ev = false;
        const int32_t sl = pool.allocate_or_evict((0 << 12) | i, slot_of.data(), kTestExpertsPerLayer,
                                                  kisn_v651::kCommittedArHitRefCount, ev);
        KISN_REQUIRE(sl >= 0 && !ev);
        slot_of[i] = sl;
        pool.fill_slot_pattern(sl, static_cast<uint8_t>((i & 0x7F) + 1));
    }
    KISN_REQUIRE(pool.used_slots == 64);
    KISN_REQUIRE(pool.dyn.stat_grows >= 2);

    // 偶数スロットをピン留め（Test 3 & 4: 隣接スロット全バイト無傷 + ピン保護）
    for (int i = 0; i < 64; i += 2) {
        pool.pinned[slot_of[i]] = 1;
    }

    const uint64_t rss_before_shrink = read_self_vm_rss_bytes();

    // Test 3 & 4: 圧迫発生 (MemAvailable=1.8 GiB < 2.5 GiB) -> 奇数 32 スロット解放・物理 RSS 実際に減少
    sim_avail_gib = 1.8;
    const int32_t shrunk = pool.shrink_on_pressure(slot_of.data(), kTestExpertsPerLayer, 64);
    KISN_REQUIRE(shrunk == 32);
    KISN_REQUIRE(pool.used_slots == 32);
    KISN_REQUIRE(pool.dyn.free_list.size() == 32);

    // 全ピン留め（偶数）スロットの全バイト（100% memcmp）が 1 ビットも壊れていないことを検証
    std::vector<uint8_t> ref_buf(kTestSlotBytes, 0);
    for (int i = 0; i < 64; i += 2) {
        const int32_t sl = slot_of[i];
        KISN_REQUIRE(sl >= 0);
        KISN_REQUIRE(pool.pinned[sl] == 1);
        KISN_REQUIRE(pool.verify_slot_all_bytes(sl, static_cast<uint8_t>((i & 0x7F) + 1), ref_buf));
    }

    const uint64_t rss_after_shrink = read_self_vm_rss_bytes();
    const uint64_t expected_reclaim = static_cast<uint64_t>(shrunk) * kTestSlotBytes;
    if (rss_before_shrink > 0 && rss_after_shrink > 0) {
        const uint64_t actual_drop = (rss_before_shrink > rss_after_shrink) ? (rss_before_shrink - rss_after_shrink) : 0;
        const double drop_ratio = static_cast<double>(actual_drop) / static_cast<double>(expected_reclaim);
        std::printf(
            "[TEST_DYNAMIC_ELASTIC] Shrink RSS drop: %.2f MiB / %.2f MiB (%.1f%%) | os_page=%zu B\n",
            static_cast<double>(actual_drop) / kBytesPerMib,
            static_cast<double>(expected_reclaim) / kBytesPerMib,
            drop_ratio * 100.0,
            pool.dyn.os_page_bytes);
        KISN_REQUIRE(drop_ratio >= kMinExpectedRssDropFraction);
    }

    // Test 5: Speculative-Aware 2-Bit CLOCK — 確定 AR (`ref=2`) が投機ミス (`ref=0`) に追い出されない
    for (int i = 0; i < 64; i += 2) pool.pinned[slot_of[i]] = 0;
    sim_avail_gib = 3.0;  // [2.5, 3.5] ヒステリシス帯: Grow しない・Shrink もしない
    for (int i = 0; i < 32; i += 2) pool.ref_bit[slot_of[i]] = kisn_v651::kCommittedArHitRefCount;
    for (int i = 32; i < 64; i += 2) pool.ref_bit[slot_of[i]] = kisn_v651::kSpeculativeMissRefCount;

    for (int k = 0; k < 16; ++k) {
        bool ev = false;
        const int32_t sl = pool.allocate_or_evict((1 << 12) | k, slot_of.data(), kTestExpertsPerLayer,
                                                  kisn_v651::kSpeculativeMissRefCount, ev);
        KISN_REQUIRE(sl >= 0 && ev);
        slot_of[kTestExpertsPerLayer + k] = sl;
    }
    int ar_survived = 0;
    for (int i = 0; i < 32; i += 2) {
        if (slot_of[i] >= 0) ar_survived += 1;
    }
    KISN_REQUIRE(ar_survived == 16);

    // Test 6: Edge cases — empty virtual_slots==0 guard AND mem_avail==0.0 cached valid==true
    kisn_v651::DynamicElasticPoolState empty_state;
    empty_state.configure(true, 0, 16, kTestReserveLowGib, kTestReserveHighGib, kTestMinDynamicSlots);
    KISN_REQUIRE(empty_state.max_virtual_slots == 0);
    KISN_REQUIRE(empty_state.min_dynamic_slots == 0);
    KISN_REQUIRE(empty_state.active_limit_slots == 0);

    empty_state.mem_probe = []() -> kisn_v651::LinuxMemSnapshot { return {true, 0.0, 0}; };
    const auto oom_first = empty_state.sample_memory(true);
    const auto oom_cached = empty_state.sample_memory(false);
    KISN_REQUIRE(oom_first.valid && oom_first.mem_available_gib == 0.0);
    KISN_REQUIRE(oom_cached.valid && oom_cached.mem_available_gib == 0.0);

    std::printf(
        "[PASS] All 6 KISN V6.5.1 Dynamic Elastic UMA Pool invariants passed "
        "(virtual_boot, dynamic_grow=%llu, madvise_shrink=%llu, adjacent_full_byte_intact, "
        "speculative_2bit_clock_survived=%d/16, empty_and_oom_edge_safe)!\n",
        static_cast<unsigned long long>(pool.dyn.stat_grows),
        static_cast<unsigned long long>(pool.dyn.stat_shrinks),
        ar_survived);
    return 0;
}
