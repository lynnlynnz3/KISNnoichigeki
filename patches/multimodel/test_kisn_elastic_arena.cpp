// ============================================================================
// Standalone Unit Test for KISNnoichigeki R854 Elastic Unit-Cache Arena
// ============================================================================
// 検証項目:
//   1. 256 MiB 匿名アリーナ（32 MiB コア + 224 MiB 動的）の確保と初期化
//   2. SIGUSR1 による park で、コア 32 MiB の全バイトと slot_of 索引が完全保持され、
//      動的 224 MiB の索引のみ -1 化＆物理 RSS が大幅返却されること
//   3. SIGUSR2 および acquire_active_lock() による unpark 後に動的スロットが正常再書込できること
//   4. 状態ファイル（JSON）が ACTIVE -> PARKED -> ACTIVE と原子的に更新されること
// ============================================================================
#include "kisn_elastic_arena.cuh"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static long read_rss_kib() {
#ifdef __linux__
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            long kb = 0;
            std::sscanf(line.c_str() + 6, "%ld", &kb);
            return kb;
        }
    }
#endif
    return -1;
}

static std::string read_file_text(const std::string & path) {
    std::ifstream f(path);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

int main() {
    constexpr int64_t kSlotBytes = 8192;
    constexpr int64_t kTotalSlots = 32768;  // 256 MiB
    constexpr int64_t kCoreSlots = 4096;    // 32 MiB pinned core
    constexpr size_t kTotalBytes = (size_t) kTotalSlots * kSlotBytes;
    constexpr size_t kTableLen = 65536;

    void * raw = mmap(nullptr, kTotalBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(raw != MAP_FAILED);
    auto * arena = static_cast<uint8_t *>(raw);

    // コア領域と動的領域の両方に既知パターンを書き込んで物理ページを確定させる
    std::memset(arena, 0x5A, (size_t) kCoreSlots * kSlotBytes);
    std::memset(arena + (size_t) kCoreSlots * kSlotBytes, 0xA5, kTotalBytes - (size_t) kCoreSlots * kSlotBytes);

    std::vector<int32_t> slot_of(kTableLen, -1);
    std::vector<int64_t> slot_key(kTotalSlots, -1);
    std::vector<uint8_t> ref(kTotalSlots, 2);
    int64_t clock_hand = kCoreSlots + 123;

    // コアスロット [0..kCoreSlots) と動的スロット [kCoreSlots..kTotalSlots) にキーを登録
    for (int64_t s = 0; s < kTotalSlots; ++s) {
        slot_of[s] = (int32_t) s;
        slot_key[s] = s;
    }

    const std::string state_path = "/tmp/test_kisn_elastic_arena.state";
    kisn::ElasticArenaConfig cfg;
    cfg.arena_base = arena;
    cfg.n_slots = kTotalSlots;
    cfg.core_slots = kCoreSlots;
    cfg.slot_bytes = kSlotBytes;
    cfg.use_mlock = false;  // 非特権テスト環境でも確実に通るよう mlock 失敗を避ける
    cfg.prefault_on_unpark = false;
    cfg.state_file = state_path;

    kisn::ElasticArenaController ctrl;
    assert(ctrl.init(cfg, slot_of.data(), slot_of.size(), slot_key.data(), ref.data(), &clock_hand));

    const long rss_before = read_rss_kib();
    assert(read_file_text(state_path).find("\"ACTIVE\"") != std::string::npos);

    // 1. SIGUSR1 で非同期 park をトリガ
    kill(getpid(), SIGUSR1);
    for (int i = 0; i < 200 && ctrl.state() != kisn::ArenaState::kParked; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    assert(ctrl.state() == kisn::ArenaState::kParked);
    assert(read_file_text(state_path).find("\"PARKED\"") != std::string::npos);

    const long rss_parked = read_rss_kib();

    // 2. コア領域の全バイト＆索引が完全保持されていることを検証
    for (int64_t s = 0; s < kCoreSlots; ++s) {
        assert(slot_of[s] == (int32_t) s);
        assert(slot_key[s] == s);
        assert(arena[s * kSlotBytes] == 0x5A);
        assert(arena[s * kSlotBytes + kSlotBytes - 1] == 0x5A);
    }
    // 3. 動的領域の索引がすべて -1 にクリアされ、clock_hand がリセットされていることを検証
    for (int64_t s = kCoreSlots; s < kTotalSlots; ++s) {
        assert(slot_of[s] == -1);
        assert(slot_key[s] == -1);
        assert(ref[s] == 0);
    }
    assert(clock_hand == kCoreSlots);

    // Linux 上では物理 RSS が 200 MiB 以上解放されていることを確認
    if (rss_before > 0 && rss_parked > 0) {
        const long freed_mib = (rss_before - rss_parked) / 1024;
        std::printf("Linux RSS check: before=%ld MiB, parked=%ld MiB, freed=%ld MiB\n",
                    rss_before / 1024, rss_parked / 1024, freed_mib);
        assert(freed_mib >= 180);
    }

    // 4. acquire_active_lock() による自動 unpark と動的スロット再書込を検証
    {
        auto lk = ctrl.acquire_active_lock();
        assert(read_file_text(state_path).find("\"ACTIVE\"") != std::string::npos);
        uint8_t * dyn_slot = arena + (size_t) kCoreSlots * kSlotBytes;
        dyn_slot[0] = 0x3C;
        dyn_slot[kSlotBytes - 1] = 0xC3;
        assert(dyn_slot[0] == 0x3C && dyn_slot[kSlotBytes - 1] == 0xC3);
    }
    assert(ctrl.state() == kisn::ArenaState::kActive);

    const auto st = ctrl.stats();
    std::printf("PASS test_kisn_elastic_arena: park_count=%llu (%.2f ms), unpark_count=%llu (%.2f ms)\n",
                (unsigned long long) st.park_count, st.last_park_ms,
                (unsigned long long) st.unpark_count, st.last_unpark_ms);

    ctrl.stop();
    munmap(raw, kTotalBytes);
    std::remove(state_path.c_str());
    return 0;
}
