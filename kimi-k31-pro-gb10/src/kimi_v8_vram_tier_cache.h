// SPDX-License-Identifier: MIT
// ============================================================================
// KISNnoichigeki V8 / KTR4 — Multi-GPU Silent V100 HBM2 Backing Tier Cache
//   for `kimi_v8_rdma_bus_server` (Orchestra 2nd-Machine Memory Tier)
//
// このファイルの責務 (Responsibility):
//   1. Orchestra ホスト側の `ShardedDramCache` (L1: 48 GiB Pinned DRAM) の直下に
//      L2 として静かな V100 GPU 群（例: GPUs 0,1,2,3,6,7 = 84 GiB HBM2）の
//      固定スロット・スラブキャッシュを提供する。
//   2. 既定は無効 (`gpu_ids` 空 = CUDA コンテキスト未作成、既存動作 100% 不変)。
//   3. 任意の `RangeKey (file_id, file_offset, bytes)`（最大スロット長 10 MiB 以下、
//      Kimi SQ2=9.3 MiB / SQ4 Fine=8.3 MiB をそのまま収容）を O(1) ハッシュ引きし、
//      ヒット時は NVMe SSD を一切読まずに V100 HBM2 -> RDMA ステージングバッファへ
//      直接 `cudaMemcpyDeviceToHost` する (~0.8 ms/exp, SSD 発熱ゼロ)。
//   4. 各 GPU ごとに独立した mutex を持ち、マルチスレッド P0 フェッチと競合しない。
//
// ここでは扱わないこと (Out of Scope):
//   - RTX 3090 GPU の自動選択（呼び出し側が `--vram-cache-gpus 0,1,2,3,6,7` で明示指定する）。
//   - RoCEv2 RDMA 転送そのもの（`kimi_v8_rdma_bus_server.cpp` の責務）。
// ============================================================================

#pragma once

#include "kimi_v8_bus_rdma_proto.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#ifdef KIMI_V8_ENABLE_VRAM_CACHE
#include <cuda_runtime.h>
#endif

namespace kimi_v8 {
namespace rdma_bus {

constexpr size_t kVramCacheSlotStrideBytes = 10ULL * 1024ULL * 1024ULL;  // 10 MiB/slot (SQ2=9.3MiB, Fine=8.3MiB) [bytes]
constexpr uint64_t kVramKeyMixConst        = 0x9E3779B97F4A7C15ULL;

struct VramRangeKeyEq {
    bool operator()(const RangeKey& a, const RangeKey& b) const noexcept {
        return a.file_id == b.file_id && a.file_offset == b.file_offset && a.bytes == b.bytes;
    }
};

struct VramRangeKeyHash {
    size_t operator()(const RangeKey& k) const noexcept {
        uint64_t h = (static_cast<uint64_t>(k.file_id) << 32) ^ k.file_offset ^ (k.bytes * 1315423911ULL);
        h += kVramKeyMixConst;
        h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ULL;
        h = (h ^ (h >> 27)) * 0x94D049BB133111EBULL;
        return static_cast<size_t>(h ^ (h >> 31));
    }
};

struct VramTierStats {
    uint64_t total_slots       = 0u;
    uint64_t used_slots        = 0u;
    uint64_t hit_bytes         = 0u;
    uint64_t insert_bytes      = 0u;
    uint64_t evictions         = 0u;
};

class MultiGpuVramSlabCache {
public:
    MultiGpuVramSlabCache() = default;
    ~MultiGpuVramSlabCache() { destroy(); }

    MultiGpuVramSlabCache(const MultiGpuVramSlabCache&) = delete;
    MultiGpuVramSlabCache& operator=(const MultiGpuVramSlabCache&) = delete;

    bool init(const std::vector<int>& gpu_ids, uint32_t mib_per_gpu) {
        destroy();
        if (gpu_ids.empty() || mib_per_gpu == 0u) return true;
#ifndef KIMI_V8_ENABLE_VRAM_CACHE
        (void)mib_per_gpu;
        std::fprintf(stderr, "[V8-VRAM-CACHE] Built without -DKIMI_V8_ENABLE_VRAM_CACHE; ignoring --vram-cache-gpus\n");
        return false;
#else
        const size_t bytes_per_gpu = static_cast<size_t>(mib_per_gpu) * 1024ULL * 1024ULL;
        const size_t slots_per_gpu = bytes_per_gpu / kVramCacheSlotStrideBytes;
        if (slots_per_gpu == 0u) return false;
        const size_t alloc_bytes = slots_per_gpu * kVramCacheSlotStrideBytes;

        shards_.reserve(gpu_ids.size());
        for (int dev : gpu_ids) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
                std::fprintf(stderr, "[V8-VRAM-CACHE] cudaGetDeviceProperties(%d) failed\n", dev);
                destroy();
                return false;
            }
            if (std::strstr(prop.name, "3090") != nullptr || std::strstr(prop.name, "V100") == nullptr) {
                std::fprintf(stderr,
                             "[V8-VRAM-CACHE][SAFETY] Refusing non-V100/3090 CUDA device %d (%s)! Set CUDA_DEVICE_ORDER=PCI_BUS_ID.\n",
                             dev, prop.name);
                destroy();
                return false;
            }
            if (cudaSetDevice(dev) != cudaSuccess) {
                std::fprintf(stderr, "[V8-VRAM-CACHE] cudaSetDevice(%d) failed\n", dev);
                destroy();
                return false;
            }
            std::fprintf(stderr, "[V8-VRAM-CACHE] Binding PCI-order GPU %d (%s, %zu MiB)\n",
                         dev, prop.name, static_cast<size_t>(alloc_bytes / (1024ULL * 1024ULL)));
            void* d_ptr = nullptr;
            cudaError_t err = cudaMalloc(&d_ptr, alloc_bytes);
            if (err != cudaSuccess || d_ptr == nullptr) {
                std::fprintf(stderr, "[V8-VRAM-CACHE] cudaMalloc(%zu MiB) on GPU %d failed: %s\n",
                             static_cast<size_t>(alloc_bytes / (1024ULL * 1024ULL)), dev, cudaGetErrorString(err));
                destroy();
                return false;
            }
            auto sh = std::make_unique<GpuShard>();
            sh->device_id = dev;
            sh->d_slab = static_cast<uint8_t*>(d_ptr);
            sh->n_slots = slots_per_gpu;
            sh->slot_keys.resize(slots_per_gpu);
            sh->slot_occupied.assign(slots_per_gpu, 0u);
            sh->slot_ref.assign(slots_per_gpu, 0u);
            sh->index.reserve(slots_per_gpu * 2u);
            shards_.push_back(std::move(sh));
            total_slots_ += slots_per_gpu;
        }
        enabled_ = !shards_.empty();
        if (enabled_) {
            std::fprintf(stderr,
                         "[V8-VRAM-CACHE] Enabled silent GPU HBM2 Tier-2 cache: %zu GPUs x %zu slots = %zu slots (%.2f GiB, stride=10 MiB)\n",
                         shards_.size(), slots_per_gpu, total_slots_,
                         static_cast<double>(total_slots_ * kVramCacheSlotStrideBytes) / (1024.0 * 1024.0 * 1024.0));
        }
        return enabled_;
#endif
    }

    void destroy() {
#ifdef KIMI_V8_ENABLE_VRAM_CACHE
        for (auto& sh : shards_) {
            if (sh && sh->d_slab != nullptr) {
                (void)cudaSetDevice(sh->device_id);
                (void)cudaFree(sh->d_slab);
                sh->d_slab = nullptr;
            }
        }
#endif
        shards_.clear();
        total_slots_ = 0u;
        enabled_ = false;
    }

    bool enabled() const noexcept { return enabled_; }

    bool copy_if_present(const RangeKey& key, uint8_t* dst_host) {
        if (!enabled_ || key.bytes == 0u || key.bytes > kVramCacheSlotStrideBytes) return false;
#ifdef KIMI_V8_ENABLE_VRAM_CACHE
        GpuShard& sh = *shards_[shard_for(key)];
        std::lock_guard<std::mutex> lk(sh.mu);
        auto it = sh.index.find(key);
        if (it == sh.index.end()) return false;
        const size_t sl = it->second;
        sh.slot_ref[sl] = 1u;
        if (cudaSetDevice(sh.device_id) != cudaSuccess) return false;
        const uint8_t* d_src = sh.d_slab + sl * kVramCacheSlotStrideBytes;
        if (cudaMemcpy(dst_host, d_src, static_cast<size_t>(key.bytes), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return false;
        }
        stat_hit_bytes_.fetch_add(key.bytes, std::memory_order_relaxed);
        return true;
#else
        (void)dst_host;
        return false;
#endif
    }

    bool insert_bytes(const RangeKey& key, const uint8_t* src_host) {
        if (!enabled_ || key.bytes == 0u || key.bytes > kVramCacheSlotStrideBytes) return false;
#ifdef KIMI_V8_ENABLE_VRAM_CACHE
        GpuShard& sh = *shards_[shard_for(key)];
        std::lock_guard<std::mutex> lk(sh.mu);
        if (sh.index.find(key) != sh.index.end()) return true;

        size_t sl = 0u;
        if (sh.used_slots < sh.n_slots) {
            sl = sh.used_slots++;
            stat_used_slots_.fetch_add(1u, std::memory_order_relaxed);
        } else {
            // CLOCK 退去
            while (true) {
                const size_t cand = sh.clock_hand;
                sh.clock_hand = (sh.clock_hand + 1u) % sh.n_slots;
                if (sh.slot_ref[cand] != 0u) {
                    sh.slot_ref[cand] = 0u;
                    continue;
                }
                sl = cand;
                if (sh.slot_occupied[sl] != 0u) {
                    sh.index.erase(sh.slot_keys[sl]);
                    stat_evictions_.fetch_add(1u, std::memory_order_relaxed);
                }
                break;
            }
        }

        if (cudaSetDevice(sh.device_id) != cudaSuccess) return false;
        uint8_t* d_dst = sh.d_slab + sl * kVramCacheSlotStrideBytes;
        if (cudaMemcpy(d_dst, src_host, static_cast<size_t>(key.bytes), cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
        sh.slot_keys[sl] = key;
        sh.slot_occupied[sl] = 1u;
        sh.slot_ref[sl] = 1u;
        sh.index[key] = sl;
        stat_insert_bytes_.fetch_add(key.bytes, std::memory_order_relaxed);
        return true;
#else
        (void)src_host;
        return false;
#endif
    }

    VramTierStats stats() const noexcept {
        VramTierStats s{};
        s.total_slots  = total_slots_;
        s.used_slots   = stat_used_slots_.load(std::memory_order_relaxed);
        s.hit_bytes    = stat_hit_bytes_.load(std::memory_order_relaxed);
        s.insert_bytes = stat_insert_bytes_.load(std::memory_order_relaxed);
        s.evictions    = stat_evictions_.load(std::memory_order_relaxed);
        return s;
    }

private:
    struct GpuShard {
        int device_id = -1;
        uint8_t* d_slab = nullptr;
        size_t n_slots = 0u;
        size_t used_slots = 0u;
        size_t clock_hand = 0u;
        std::mutex mu;
        std::vector<RangeKey> slot_keys;
        std::vector<uint8_t> slot_occupied;
        std::vector<uint8_t> slot_ref;
        std::unordered_map<RangeKey, size_t, VramRangeKeyHash, VramRangeKeyEq> index;
    };

    size_t shard_for(const RangeKey& key) const noexcept {
        return VramRangeKeyHash{}(key) % shards_.size();
    }

    bool enabled_ = false;
    size_t total_slots_ = 0u;
    std::vector<std::unique_ptr<GpuShard>> shards_;
    std::atomic<uint64_t> stat_used_slots_{0u};
    std::atomic<uint64_t> stat_hit_bytes_{0u};
    std::atomic<uint64_t> stat_insert_bytes_{0u};
    std::atomic<uint64_t> stat_evictions_{0u};
};

}  // namespace rdma_bus
}  // namespace kimi_v8
