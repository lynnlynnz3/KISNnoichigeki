#pragma once
// ============================================================================
// KISNnoichigeki V7 — Process-Singleton Shared Read-Only FD Cache
// ============================================================================
// 責務 (Responsibility):
//   - マルチ GPU MoE 実行時 (例: 4 GPU x 92 層 x 2 ファイル = 736 FDs) に
//     インスタンスごとの FD 重複オープンによる `ulimit -n 1024` (`EMFILE`) 到達を
//     根本解消するため、read-only FD をプロセス内で 1 箇所に共有管理する
//     (736 FDs -> 184 FDs へ 1/4 削減)。
//   - `pread(2)` および `posix_fadvise(2)` はファイルオフセット状態を持たない
//     (stateless) ため、同一 read-only FD を複数 GPU・複数 OpenMP スレッドから
//     ロック外で安全に並行利用できる。
//
// 所有権・同期・失敗条件 (Ownership / Sync / Failure Invariants):
//   - 所有権: プロセス共有シングルトン `KimiV7SharedReadOnlyFdCache` が全 FD を所有。
//   - ライフサイクル: `KimiV7MoeRuntime` 生成時に `acquire_runtime()`、破棄時
//     (必ず全非同期ワーカーのスレッド join 完了後) に `release_runtime()` を呼ぶ。
//     `active_runtimes_` が 0 に到達した時点でのみ保持中 FD を全 `::close()` し、
//     他 GPU ランタイムが参照中の FD を誤って閉じない不変条件を守る。
//   - 同期: `mu_` が `fd_by_path_` と `active_runtimes_` を保護する。
//   - 失敗時: `::open()` 失敗時は `errno` (`EMFILE` 等) と現在のオープン FD 数を
//     `stderr` へ明示出力し `-1` を返す (マップへ不正 FD は登録しない)。
//
// ここでは扱わないこと (Out of Scope):
//   - 書込 FD 管理やファイルロック、CUDA メモリ管理。
// ============================================================================

#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

namespace kimi_v7 {

class SharedReadOnlyFdCache {
public:
    static SharedReadOnlyFdCache& instance() {
        static SharedReadOnlyFdCache g_cache;
        return g_cache;
    }

    // ランタイム生成時に参照カウントを +1 する。
    void acquire_runtime() {
        std::lock_guard<std::mutex> lk(mu_);
        ++active_runtimes_;
    }

    // ランタイム破棄時 (全非同期ワーカー join 完了後) に参照カウントを -1 する。
    // 最後のランタイムが終了した時点で保持中の全 read-only FD を安全にクローズする。
    void release_runtime() {
        std::lock_guard<std::mutex> lk(mu_);
        if (active_runtimes_ > 0) {
            --active_runtimes_;
        }
        if (active_runtimes_ == 0) {
            close_all_locked();
        }
    }

    // 指定パスの共有 read-only FD を返す (未オープンなら 1 回だけ O_RDONLY で開く)。
    // 失敗時は stderr へ errno と現在オープン数を記録し -1 を返す。
    int get_or_open(const std::string& path) {
        if (path.empty()) {
            return -1;
        }
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = fd_by_path_.find(path);
        if (it != fd_by_path_.end()) {
            return it->second;
        }
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            const int err = errno;
            std::fprintf(
                stderr,
                "[V7-FD] open(O_RDONLY) failed for '%s': errno=%d (%s), shared_fd_count=%zu, active_runtimes=%d\n",
                path.c_str(),
                err,
                std::strerror(err),
                fd_by_path_.size(),
                active_runtimes_);
            return -1;
        }
        fd_by_path_.emplace(path, fd);
        return fd;
    }

    int32_t open_fd_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return static_cast<int32_t>(fd_by_path_.size());
    }

    int32_t active_runtime_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return active_runtimes_;
    }

private:
    SharedReadOnlyFdCache() = default;
    ~SharedReadOnlyFdCache() {
        std::lock_guard<std::mutex> lk(mu_);
        close_all_locked();
    }

    SharedReadOnlyFdCache(const SharedReadOnlyFdCache&) = delete;
    SharedReadOnlyFdCache& operator=(const SharedReadOnlyFdCache&) = delete;

    void close_all_locked() {
        for (const auto& kv : fd_by_path_) {
            if (kv.second >= 0) {
                ::close(kv.second);
            }
        }
        fd_by_path_.clear();
    }

    mutable std::mutex mu_;
    std::unordered_map<std::string, int> fd_by_path_;
    int32_t active_runtimes_ = 0;
};

}  // namespace kimi_v7
