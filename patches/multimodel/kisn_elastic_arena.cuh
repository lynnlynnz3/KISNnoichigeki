// ============================================================================
// KISNnoichigeki (R854) — Elastic Unit-Cache Arena Controller (Multi-Model)
// ============================================================================
// 責務（Responsibilities）:
//   - 複数の 500 GB 級 SSD ストリーミングモデルを同一マシン上にホット待機させるため、
//     モデルの背骨（GGUF）・SVD スケッチ・ピン留めコアユニット（core.bin）をメモリに
//     残したまま、動的 GCLOCK ユニットキャッシュ領域（50〜65 GiB）だけを SIGUSR1 で
//     数ミリ秒で OS へ返却（park）し、SIGUSR2 または次回推論時に即時再確保（unpark）する。
//   - 状態遷移を原子的な状態ファイル（LLAMA_UNIT_GPU_STATE_FILE）へ出力し、
//     マルチモデルルーター（kisn_multimodel_router.py）が Swap=0 B の安全不変条件を
//     検証した上でモデル切替を行えるようにする。
//
// ここでは扱わないこと（Out of Scope）:
//   - HTTP ルーティングやプロセス起動停止（kisn_multimodel_router.py の責務）。
//   - CUDA カーネル本体の演算（unit_gpu_r845.cu / unit_gpu_r851.cu の責務）。
//
// 同期不変条件（Synchronization Invariants）:
//   - SIGUSR1 / SIGUSR2 ハンドラ内では std::atomic<int> の書込のみ行う（async-signal-safe）。
//   - 実際の munlock / madvise(MADV_DONTNEED) / slot_of 無効化は arena_mu を保持した
//     安全なタイミング（アイドル監視スレッドまたは推論境界）でのみ実行する。
//   - ピン留めコア領域 [0, core_slots) のバイト列およびマッピングは park 中も一切破壊しない。
// ============================================================================
#pragma once

#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <chrono>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <sys/mman.h>
#include <unistd.h>

namespace kisn {

constexpr size_t kPageAlignBytes = 4096;
constexpr int kParkIdlePollMs = 5;

enum class ArenaState : int {
    kActive = 0,
    kParked = 1,
};

struct ElasticArenaConfig {
    uint8_t * arena_base = nullptr;      // mmap 先頭（4 KB 整列）
    int64_t   n_slots = 0;               // 総スロット数
    int64_t   core_slots = 0;            // 固定コア領域 [0, core_slots) は解放しない
    int64_t   slot_bytes = 0;            // 1 スロットのバイト数（8192 or 12288）
    bool      use_mlock = true;          // UMA 環境で mlock / munlock を行うか
    bool      prefault_on_unpark = false;// Discrete GPU で COW 防止ゼロ埋めを行うか
    std::string state_file;              // 状態通知ファイル（空なら無効）
};

struct ElasticArenaStats {
    uint64_t park_count = 0;
    uint64_t unpark_count = 0;
    double   last_park_ms = 0.0;
    double   last_unpark_ms = 0.0;
    size_t   dynamic_bytes = 0;
};

// async-signal-safe なシグナル要求フラグ（1 = park 要求, 2 = unpark 要求）
inline std::atomic<int> g_elastic_signal_req{0};

inline void elastic_signal_handler(int sig) {
    if (sig == SIGUSR1) {
        g_elastic_signal_req.store(1, std::memory_order_release);
    } else if (sig == SIGUSR2) {
        g_elastic_signal_req.store(2, std::memory_order_release);
    }
}

inline size_t align_up_page(size_t offset) {
    return (offset + kPageAlignBytes - 1) & ~(kPageAlignBytes - 1);
}

class ElasticArenaController {
public:
    ElasticArenaController() = default;
    ~ElasticArenaController() { stop(); }

    ElasticArenaController(const ElasticArenaController &) = delete;
    ElasticArenaController & operator=(const ElasticArenaController &) = delete;

    // 初期化し、SIGUSR1 / SIGUSR2 を登録して軽量な状態監視スレッドを起動する。
    // slot_of / slot_key / ref は呼び出し元キャッシュ構造体の配列を直接参照する。
    bool init(const ElasticArenaConfig & cfg,
              int32_t * slot_of,
              size_t    slot_of_len,
              int64_t * slot_key,
              uint8_t * ref,
              int64_t * clock_hand) {
        if (!cfg.arena_base || cfg.n_slots <= 0 || cfg.slot_bytes <= 0) {
            return false;
        }
        cfg_ = cfg;
        slot_of_ = slot_of;
        slot_of_len_ = slot_of_len;
        slot_key_ = slot_key;
        ref_ = ref;
        clock_hand_ = clock_hand;

        const size_t total_bytes = (size_t) cfg_.n_slots * (size_t) cfg_.slot_bytes;
        const size_t core_end = align_up_page((size_t) cfg_.core_slots * (size_t) cfg_.slot_bytes);
        if (core_end < total_bytes) {
            dyn_offset_bytes_ = core_end;
            dyn_bytes_ = (total_bytes - core_end) & ~(kPageAlignBytes - 1);
            // 動的領域の最初に乗る完全スロット番号を算出する（コア境界を跨ぐスロットは保護）
            dyn_first_slot_ = (int64_t) ((dyn_offset_bytes_ + (size_t) cfg_.slot_bytes - 1) / (size_t) cfg_.slot_bytes);
        } else {
            dyn_offset_bytes_ = total_bytes;
            dyn_bytes_ = 0;
            dyn_first_slot_ = cfg_.n_slots;
        }
        stats_.dynamic_bytes = dyn_bytes_;

        install_signals();
        write_state_file("ACTIVE", 0.0);

        stop_flag_.store(false, std::memory_order_release);
        watcher_ = std::thread([this] { watch_loop(); });
        initialized_ = true;
        return true;
    }

    void stop() {
        stop_flag_.store(true, std::memory_order_release);
        if (watcher_.joinable()) {
            watcher_.join();
        }
        initialized_ = false;
    }

    // 推論エントリ時に呼び出し、park 済みなら自動で unpark した上で mutex を保持する RAII ガード。
    std::unique_lock<std::mutex> acquire_active_lock() {
        std::unique_lock<std::mutex> lk(mu_);
        if (state_ == ArenaState::kParked) {
            unpark_locked();
        }
        return lk;
    }

    // 明示的に動的キャッシュ領域を OS へ返却する（単体テスト・直接制御用）。
    bool park_now() {
        std::lock_guard<std::mutex> lk(mu_);
        return park_locked();
    }

    // 明示的に動的キャッシュ領域を再有効化する（単体テスト・直接制御用）。
    bool unpark_now() {
        std::lock_guard<std::mutex> lk(mu_);
        return unpark_locked();
    }

    ArenaState state() const {
        std::lock_guard<std::mutex> lk(mu_);
        return state_;
    }

    ElasticArenaStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_;
    }

private:
    static void install_signals() {
        struct sigaction sa {};
        sa.sa_handler = elastic_signal_handler;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = SA_RESTART;
        sigaction(SIGUSR1, &sa, nullptr);
        sigaction(SIGUSR2, &sa, nullptr);
    }

    void watch_loop() {
        while (!stop_flag_.load(std::memory_order_acquire)) {
            const int req = g_elastic_signal_req.exchange(0, std::memory_order_acq_rel);
            if (req == 1) {
                std::lock_guard<std::mutex> lk(mu_);
                park_locked();
            } else if (req == 2) {
                std::lock_guard<std::mutex> lk(mu_);
                unpark_locked();
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(kParkIdlePollMs));
        }
    }

    bool park_locked() {
        if (state_ == ArenaState::kParked || dyn_bytes_ == 0) {
            write_state_file("PARKED", 0.0);
            return true;
        }
        const auto t0 = std::chrono::steady_clock::now();

        // 1. 動的スロット [dyn_first_slot_, n_slots) のキャッシュ索引のみ無効化する
        //    （[0, dyn_first_slot_) のピン留めコアは一切触れない）
        for (int64_t slot = dyn_first_slot_; slot < cfg_.n_slots; ++slot) {
            const int64_t key = slot_key_[slot];
            if (key >= 0 && (size_t) key < slot_of_len_) {
                if (slot_of_[key] == (int32_t) slot) {
                    slot_of_[key] = -1;
                }
            }
            slot_key_[slot] = -1;
            if (ref_) {
                ref_[slot] = 0;
            }
        }
        if (clock_hand_) {
            *clock_hand_ = dyn_first_slot_;
        }

        // 2. 動的領域の物理ページを OS へ即時返却する（Swap=0 B 環境での RAM 回収）
        uint8_t * dyn_ptr = cfg_.arena_base + dyn_offset_bytes_;
        if (cfg_.use_mlock) {
            (void) munlock(dyn_ptr, dyn_bytes_);
        }
        (void) madvise(dyn_ptr, dyn_bytes_, MADV_DONTNEED);

        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        state_ = ArenaState::kParked;
        stats_.park_count++;
        stats_.last_park_ms = ms;
        write_state_file("PARKED", ms);
        fprintf(stderr, "R854 elastic: PARKED %.1f MiB dynamic arena in %.2f ms (core %lld slots preserved)\n",
                (double) dyn_bytes_ / (1024.0 * 1024.0), ms, (long long) dyn_first_slot_);
        return true;
    }

    bool unpark_locked() {
        if (state_ == ArenaState::kActive) {
            write_state_file("ACTIVE", 0.0);
            return true;
        }
        const auto t0 = std::chrono::steady_clock::now();

        uint8_t * dyn_ptr = cfg_.arena_base + dyn_offset_bytes_;
#ifdef MADV_HUGEPAGE
        (void) madvise(dyn_ptr, dyn_bytes_, MADV_HUGEPAGE);
#endif
        if (cfg_.prefault_on_unpark && dyn_bytes_ > 0) {
            std::memset(dyn_ptr, 0, dyn_bytes_);
        }
        if (cfg_.use_mlock && dyn_bytes_ > 0) {
            (void) mlock(dyn_ptr, dyn_bytes_);
        }
        if (clock_hand_) {
            *clock_hand_ = dyn_first_slot_;
        }

        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        state_ = ArenaState::kActive;
        stats_.unpark_count++;
        stats_.last_unpark_ms = ms;
        write_state_file("ACTIVE", ms);
        fprintf(stderr, "R854 elastic: UNPARKED %.1f MiB dynamic arena in %.2f ms\n",
                (double) dyn_bytes_ / (1024.0 * 1024.0), ms);
        return true;
    }

    void write_state_file(const char * state_str, double op_ms) const {
        if (cfg_.state_file.empty()) {
            return;
        }
        const std::string tmp = cfg_.state_file + ".tmp";
        FILE * fp = std::fopen(tmp.c_str(), "w");
        if (!fp) {
            return;
        }
        std::fprintf(
            fp,
            "{\"state\":\"%s\",\"pid\":%d,\"dynamic_mib\":%.2f,\"core_slots\":%lld,\"last_op_ms\":%.3f}\n",
            state_str,
            (int) getpid(),
            (double) dyn_bytes_ / (1024.0 * 1024.0),
            (long long) dyn_first_slot_,
            op_ms);
        std::fclose(fp);
        (void) std::rename(tmp.c_str(), cfg_.state_file.c_str());
    }

    ElasticArenaConfig cfg_{};
    int32_t * slot_of_ = nullptr;
    size_t    slot_of_len_ = 0;
    int64_t * slot_key_ = nullptr;
    uint8_t * ref_ = nullptr;
    int64_t * clock_hand_ = nullptr;

    size_t dyn_offset_bytes_ = 0;
    size_t dyn_bytes_ = 0;
    int64_t dyn_first_slot_ = 0;

    mutable std::mutex mu_;
    ArenaState state_ = ArenaState::kActive;
    ElasticArenaStats stats_{};
    std::atomic<bool> stop_flag_{false};
    std::thread watcher_;
    bool initialized_ = false;
};

} // namespace kisn
