#!/usr/bin/env python3
"""KISNnoichigeki V6.5.1 — Opt-In Patcher for Zero-Swap Dynamic Elastic UMA Expert Pool.

このファイルの責務 (Responsibility):
  - `unit_gpu_v63_h64vq_lru.cu` に対して、Swap = 0 B 環境向けの「動的伸縮 UMA キャッシュ
    (`LLAMA_UNIT_GPU_H64_DYNAMIC_RAM=1`)」および「投機汚染防止 2-bit CLOCK 優先度
    (`LLAMA_UNIT_GPU_H64_SPEC_PRIORITY=1`)」を非破壊（出力先別ファイル指定可・冪等）で適用する。
  - 新機能は既定 OFF（opt-in）のため、環境変数を指定しない既存構成には一切影響しない。

ここでは扱わないこと (Out of Scope):
  - 封印済みビルド (`build-r869-h64vq` 等) の上書き、および CMake ビルド実行。
"""

from __future__ import annotations

import argparse
from pathlib import Path

kPatchMarker = "kisn_v651_dynamic_elastic_pool.cuh"


def replace_once(src: str, target: str, replacement: str, label: str) -> str:
    """Replace an exact single occurrence or fail fast with a diagnostic error."""
    count = src.count(target)
    if count != 1:
        raise RuntimeError(f"[PATCH_ERROR] Expected 1 match for {label}, found {count}")
    return src.replace(target, replacement, 1)


def apply_patch(src_text: str) -> str:
    """Apply the V6.5.1 Dynamic Elastic UMA Pool + Speculative-Aware CLOCK patch."""
    if kPatchMarker in src_text:
        return src_text

    # 1. Header include
    src_text = replace_once(
        src_text,
        "#include <vector>\n",
        '#include <vector>\n#include "kisn_v651_dynamic_elastic_pool.cuh"\n',
        "include_header",
    )

    # 2. Upgrade struct ExpertPool with Dynamic Elastic UMA Grow/Shrink + 2-bit CLOCK
    old_pool = """struct ExpertPool {
    size_t slot_bytes = 0;
    int32_t n_slots = 0;
    int32_t used_slots = 0;
    int32_t clock_hand = 0;
    uint8_t* base = nullptr;          // ホスト側ポインタ（pread / TCP recv の書き込み先）
    uint8_t* d_base = nullptr;        // GPU 側ポインタ（UMA では base と同一、Discrete では cudaHostGetDevicePointer）
    std::vector<int32_t> owner_key;   // (il << 12) | e, or -1 if free
    std::vector<uint8_t> ref_bit;
    std::vector<uint8_t> pinned;

    void init(size_t bytes_per_slot, int32_t num_slots, bool discrete_gpu) {
        slot_bytes = bytes_per_slot;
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
            madvise(p, total, MADV_HUGEPAGE);
            base = static_cast<uint8_t*>(p);
            d_base = base;
        } else {
            base = static_cast<uint8_t*>(p);
            cudaError_t err = cudaHostRegister(base, total, cudaHostRegisterMapped);
            if (err == cudaSuccess) {
                V6_CUDA_CHECK(cudaHostGetDevicePointer(&d_base, base, 0));
                std::fprintf(stderr, "[KISN_V6] Registered %.2f GiB ExpertPool via cudaHostRegisterMapped (PCIe zero-copy)\\n",
                             static_cast<double>(total) / (1024.0 * 1024.0 * 1024.0));
            } else {
                std::fprintf(stderr, "[KISN_V6] FATAL: cudaHostRegister(%.2f GiB) failed: %s\\n",
                             static_cast<double>(total) / (1024.0 * 1024.0 * 1024.0), cudaGetErrorString(err));
                std::abort();
            }
        }
        owner_key.assign(static_cast<size_t>(n_slots), -1);
        ref_bit.assign(static_cast<size_t>(n_slots), 0);
        pinned.assign(static_cast<size_t>(n_slots), 0);
    }

    // CLOCK-LRU によるスロット確保（全スロットがピン留め中なら abort せず -1 を返す）。
    // 呼び出し元の前提条件: 退去対象スロットを読む先行 GPU カーネルが同期済みであること。
    int32_t try_allocate_or_evict(int32_t new_key, int32_t* slot_of_table, int n_experts, bool& did_evict) {
        if (n_slots <= 0) {
            did_evict = false;
            return -1;
        }
        if (used_slots < n_slots) {
            int32_t sl = used_slots++;
            owner_key[sl] = new_key;
            ref_bit[sl] = 1;
            did_evict = false;
            return sl;
        }
        for (int pass = 0; pass < 4 * n_slots; ++pass) {
            int32_t sl = clock_hand;
            clock_hand = (clock_hand + 1) % n_slots;
            if (pinned[sl]) continue;
            if (ref_bit[sl] != 0) {
                ref_bit[sl] = 0;
                continue;
            }
            int32_t old_key = owner_key[sl];
            if (old_key >= 0) {
                int old_il = old_key >> 12;
                int old_e = old_key & 0xFFF;
                slot_of_table[old_il * n_experts + old_e] = -1;
            }
            owner_key[sl] = new_key;
            ref_bit[sl] = 1;
            did_evict = true;
            return sl;
        }
        did_evict = false;
        return -1;
    }

    int32_t allocate_or_evict(int32_t new_key, int32_t* slot_of_table, int n_experts, bool& did_evict) {
        int32_t sl = try_allocate_or_evict(new_key, slot_of_table, n_experts, did_evict);
        if (sl >= 0) return sl;
        std::fprintf(stderr, "[KISN_V6] FATAL: all %d LRU slots pinned!\\n", n_slots);
        std::abort();
    }
};"""

    new_pool = """struct ExpertPool {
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

    void init(size_t bytes_per_slot, int32_t num_slots, bool discrete_gpu) {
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
            madvise(p, total, MADV_HUGEPAGE);
            base = static_cast<uint8_t*>(p);
            d_base = base;
        } else {
            base = static_cast<uint8_t*>(p);
            cudaError_t err = cudaHostRegister(base, total, cudaHostRegisterMapped);
            if (err == cudaSuccess) {
                V6_CUDA_CHECK(cudaHostGetDevicePointer(&d_base, base, 0));
                std::fprintf(stderr, "[KISN_V6] Registered %.2f GiB ExpertPool via cudaHostRegisterMapped (PCIe zero-copy)\\n",
                             static_cast<double>(total) / (1024.0 * 1024.0 * 1024.0));
            } else {
                std::fprintf(stderr, "[KISN_V6] FATAL: cudaHostRegister(%.2f GiB) failed: %s\\n",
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
        madvise(p, total_virt, MADV_HUGEPAGE);
        base = static_cast<uint8_t*>(p);
        d_base = base;

        owner_key.assign(static_cast<size_t>(dyn.max_virtual_slots), -1);
        ref_bit.assign(static_cast<size_t>(dyn.max_virtual_slots), 0);
        pinned.assign(static_cast<size_t>(dyn.max_virtual_slots), 0);
        std::fprintf(
            stderr,
            "[KISN_V6.5.1] Dynamic Elastic UMA Pool armed: virt=%d (%.2f GiB) init_limit=%d (%.2f GiB) "
            "reserve=[%.2f..%.2f] GiB page=%zu B\\n",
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
                "[KISN_V6.5.1_SHRINK] released=%d slots (new_limit=%d, %.2f GiB) | avail=%.2f GiB swap=%llu KiB\\n",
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
        std::fprintf(stderr, "[KISN_V6] FATAL: all %d LRU slots pinned!\\n", n_slots);
        std::abort();
    }
};"""

    src_text = replace_once(src_text, old_pool, new_pool, "struct_ExpertPool")

    # 3. Add spec_priority_enabled flag to EngineState
    src_text = replace_once(
        src_text,
        "    bool bg_enabled = true;\n",
        "    bool bg_enabled = true;\n    bool dynamic_ram_enabled = false;\n    bool spec_priority_enabled = false;\n",
        "engine_state_flags",
    )

    # 4. Protect bg_warmup_loop when dynamic RAM is enabled
    src_text = replace_once(
        src_text,
        "                if (pool.used_slots >= pool.n_slots) continue;\n",
        "                if (pool.dyn.enabled) {\n"
        "                    const auto snap = pool.dyn.sample_memory(false);\n"
        "                    if (!snap.valid || snap.swap_used_kib > 0 || snap.mem_available_gib < pool.dyn.reserve_high_gib + kisn_v651::kBgWarmupExtraHeadroomGib) continue;\n"
        "                }\n"
        "                if (pool.used_slots >= pool.n_slots) continue;\n",
        "bg_warmup_guard",
    )

    # 5. Wire opt-in env vars in ensure_initialized
    old_init = """    s.pool20.init(s.lay20.exp_bytes, slots20, s.discrete_gpu);
    s.pool15.init(s.lay15.exp_bytes, slots15, s.discrete_gpu);"""

    new_init = """    if (const char* dr = std::getenv("LLAMA_UNIT_GPU_H64_DYNAMIC_RAM")) {
        s.dynamic_ram_enabled = (std::atoi(dr) != 0) && (!s.discrete_gpu);
    }
    s.spec_priority_enabled = s.dynamic_ram_enabled;
    if (const char* sp = std::getenv("LLAMA_UNIT_GPU_H64_SPEC_PRIORITY")) {
        s.spec_priority_enabled = (std::atoi(sp) != 0);
    }
    double dyn_low_gib = kisn_v651::kDefaultReserveLowGib;
    double dyn_high_gib = kisn_v651::kDefaultReserveHighGib;
    if (const char* lf = std::getenv("LLAMA_UNIT_GPU_H64_MIN_FREE_GB")) dyn_low_gib = std::max(kisn_v651::kMinReserveLowGib, std::atof(lf));
    if (const char* hf = std::getenv("LLAMA_UNIT_GPU_H64_GROW_FREE_GB")) dyn_high_gib = std::max(dyn_low_gib + kisn_v651::kMinHysteresisGapGib, std::atof(hf));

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
    }"""

    src_text = replace_once(src_text, old_init, new_init, "ensure_initialized_pool")

    # 6. Wire Speculative-Aware CLOCK priority + dynamic shrink check into launch_layer_moe
    old_lru_block = """            for (int i = 0; i < n_uniq; ++i) {
                int e = uniq[i];
                int32_t sl = h_layer_slots[e];
                if (sl >= 0) {
                    pool.pinned[sl] = 1;
                    pool.ref_bit[sl] = 1;
                    pinned_slots.push_back(sl);
                    s.stat_hits.fetch_add(1, std::memory_order_relaxed);
                }
            }
            for (int i = 0; i < n_uniq; ++i) {
                int e = uniq[i];
                if (h_layer_slots[e] >= 0) continue;
                bool ev = false;
                int32_t sl = pool.allocate_or_evict((il << 12) | e, s.h_slot_of, s.n_experts, ev);
                pool.pinned[sl] = 1;
                pinned_slots.push_back(sl);
                misses.push_back({e, sl});
                s.stat_misses.fetch_add(1, std::memory_order_relaxed);
                if (ev) {
                    any_eviction = true;
                    s.stat_evictions.fetch_add(1, std::memory_order_relaxed);
                }
            }"""

    new_lru_block = """            const uint8_t hit_ref = s.spec_priority_enabled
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
            }"""

    src_text = replace_once(src_text, old_lru_block, new_lru_block, "launch_layer_moe_lru")

    # 7. Log dynamic pool telemetry inside [KISN_V6_LRU]
    old_log = """        std::fprintf(stderr, "[KISN_V6_LRU] calls=%llu | hit=%.2f%% (h=%llu m=%llu ev=%llu bg=%llu) | resident=%.2f GiB\\n",
                     static_cast<unsigned long long>(c), 100.0 * h / std::max<uint64_t>(1, h + m),
                     static_cast<unsigned long long>(h), static_cast<unsigned long long>(m),
                     static_cast<unsigned long long>(ev), static_cast<unsigned long long>(bg), used_gib);"""

    new_log = """        std::fprintf(stderr, "[KISN_V6_LRU] calls=%llu | hit=%.2f%% (h=%llu m=%llu ev=%llu bg=%llu) | resident=%.2f GiB\\n",
                     static_cast<unsigned long long>(c), 100.0 * h / std::max<uint64_t>(1, h + m),
                     static_cast<unsigned long long>(h), static_cast<unsigned long long>(m),
                     static_cast<unsigned long long>(ev), static_cast<unsigned long long>(bg), used_gib);
        if (s.dynamic_ram_enabled) {
            const double lim_gib = (static_cast<double>(s.pool15.n_slots) * s.lay15.exp_bytes +
                                    static_cast<double>(s.pool20.n_slots) * s.lay20.exp_bytes) / kisn_v651::kBytesPerGib;
            const uint64_t grows = s.pool20.dyn.stat_grows + s.pool15.dyn.stat_grows;
            const uint64_t shrinks = s.pool20.dyn.stat_shrinks + s.pool15.dyn.stat_shrinks;
            const double rec_gib = static_cast<double>(s.pool20.dyn.stat_reclaimed_bytes + s.pool15.dyn.stat_reclaimed_bytes) / kisn_v651::kBytesPerGib;
            const auto& active_dyn = (s.pool20.dyn.last_check_ms >= s.pool15.dyn.last_check_ms && s.pool20.dyn.enabled)
                                         ? s.pool20.dyn
                                         : (s.pool15.dyn.enabled ? s.pool15.dyn : s.pool20.dyn);
            std::fprintf(stderr,
                         "[KISN_V6.5.1_DYN] limit=%.2f GiB | grows=%llu shrinks=%llu reclaimed=%.2f GiB | avail=%.2f GiB swap=%llu KiB\\n",
                         lim_gib, static_cast<unsigned long long>(grows), static_cast<unsigned long long>(shrinks),
                         rec_gib, active_dyn.last_mem_avail_gib, static_cast<unsigned long long>(active_dyn.last_swap_used_kib));
        }"""

    src_text = replace_once(src_text, old_log, new_log, "periodic_lru_log")
    return src_text


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply KISN V6.5.1 Dynamic Elastic UMA Pool patch")
    parser.add_argument("--input", type=Path, required=True, help="Source unit_gpu_v63_h64vq_lru.cu")
    parser.add_argument("--output", type=Path, required=True, help="Patched output .cu file")
    args = parser.parse_args()

    original = args.input.read_text(encoding="utf-8")
    patched = apply_patch(original)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(patched, encoding="utf-8")
    print(f"[PATCH_OK] Wrote V6.5.1 Dynamic Elastic UMA Pool -> {args.output} ({len(patched)} bytes)")


if __name__ == "__main__":
    main()
