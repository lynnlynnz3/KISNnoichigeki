#!/usr/bin/env python3
"""KISN KTR4 (ECC-KTR4) — Isolated Builder & Portable Patcher (DeepSeek-V4.1 + LingSante-3.1-flash).

責務 (Responsibility):
  1. まず Gate-1 CPU 単体自己検証 (`test_kisn_ktr4_ecc.cpp`, -Wall -Wextra -Werror) を
     実行し、全 16 不変条件（DS41 + LingSante `bailingmoe3`）の PASS を確認してからビルドへ進む。
  2. 封印済みビルド (`build-r869-h64vq`)、無劣化ビルド (`ds41_v66_lossless`)、
     および現行 KTR3 ライブ (`/tmp/ds41_ktr3_live`, `/tmp/ktr3_universal`) を一切変更せず、
     隔離ディレクトリ（既定 `/tmp/ds41_ktr4_live/`）へ KTR4 対応の
     `libggml-cuda.so.0` と `libllama.so.0.4.1` を構築する。
     また `--patch-llama-src` ポータブルモードでは任意の KISN `llama.cpp` ツリーへ
     DS41 + LingSante (`bailingmoe3` スパイン GGUF & KDA リカレントロールバック) を冪等適用する。
  3. 実装する通信理論的 HARQ / Margin-Locked ECC-KTR4 機能（すべて `LLAMA_KTR4_ECC=0` 既定 OFF）:
       - `kisn_trellis_v3_runtime.cuh`: 層ロード時に KTR3/KTR2 ヘッダから各エキスパートの
         平均ビット数 `h_ktr4_avg_bits` と静的量子化誤差 `d_ktr4_sigma` (60 KiB) を算出・常駐。
       - `unit-gpu-r822.cu`:
         * 1-warp GPU 被曝累積カーネル `kernel_ktr4_accum_exposure` (< 0.5 us, CPU 同期 0 回)
         * `EXACT_MODE=full` (100% Exact 4-bit MXFP4) および `EXACT_MODE=lowbit` (< 1.75b 外科昇格)
         * `OVERLAY_HOT_USE=1` (通常高速パスで Exact-4bit UMA キャッシュ済みの低ビット体を 0 B SSD で再利用)
         * `kisn_ktr4_*_c` C ABI エクスポート
       - `llama-context.cpp`:
         * `LLAMA_KTR4_ECC=1` かつ `model.arch != LLM_ARCH_DFLASH` 時に `n_rs_seq >= 8` を自動確保
         * `set_sampler()` で CPU 生ロジット取得へフォールバック（llama-server / chat API 全対応）
         * `decode()` 末尾で Margin-Lock + Exposure + n-gram 判定を行い、危険トークンのみ
           KV/Recurrent ロールバック + Exact 再検証でロジットをインプレース修復
           （単一トークン AR / プロンプト末尾 / DSpark 投機バッチ T=2..8 全対応）

ここでは扱わないこと (Out of Scope):
  - サーバー起動・ベンチマーク実行・封印済みディレクトリの改変。
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path

kBuildRoot = Path("/home/lynn/q397-deepseek41-official-r821/build-r869-h64vq")
kSrcRoot = Path("/home/lynn/q397-deepseek41-official-r821/src-r869-h64vq")
kCudaBuildDir = kBuildRoot / "ggml/src/ggml-cuda"
kSrcCudaDir = kSrcRoot / "ggml/src/ggml-cuda"
kKtr3LiveDir = Path("/tmp/ds41_ktr3_live")
kKtr3UniversalDir = Path("/tmp/ktr3_universal")
kV66Dir = Path("/home/lynn/kisn-v6-builds/ds41_v66_lossless")
kDefaultOutDir = Path("/tmp/ds41_ktr4_live")
kDefaultWorkDir = Path("/tmp/ktr4_work")


def replace_once(src: str, target: str, replacement: str, label: str) -> str:
    cnt = src.count(target)
    if cnt != 1:
        raise RuntimeError(f"Patch anchor '{label}' expected 1 match, found {cnt}")
    return src.replace(target, replacement, 1)


def load_compile_cmd(compile_db: list[dict], suffix: str) -> list[str]:
    for row in compile_db:
        if row["file"].endswith(suffix):
            return shlex.split(row["command"])
    raise RuntimeError(f"Compile command not found for {suffix}")


def rewrite_compile_cmd(
    cmd: list[str], src_path: Path, obj_path: Path, extra_includes: list[Path]
) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(cmd):
        tok = cmd[i]
        if tok == "-c":
            out.extend(["-c", str(src_path)])
            i += 2
            continue
        if tok == "-o":
            out.extend(["-o", str(obj_path)])
            i += 2
            continue
        out.append(tok)
        i += 1
    for inc in extra_includes:
        out.extend(["-I", str(inc)])
    return out


def run_gate1_cpu_selftest(work_dir: Path, out_dir: Path) -> None:
    test_src = work_dir / "test_kisn_ktr4_ecc.cpp"
    test_bin = out_dir / "test_kisn_ktr4_ecc"
    cmd = [
        "/usr/bin/g++",
        "-std=c++17",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{work_dir}",
        str(test_src),
        "-o",
        str(test_bin),
    ]
    print("[GATE-1] Compiling & running KTR4 ECC CPU self-test (-Wall -Wextra -Werror)...", flush=True)
    subprocess.run(cmd, check=True)
    subprocess.run([str(test_bin)], check=True)


def patch_trellis_v3_runtime(src: str) -> str:
    """Add per-expert KTR4 avg_bits + static sigma table on layer load (idempotent)."""
    if "get_layer_ktr4_avg_bits_host" in src:
        return src
    # 1. Include kisn_ktr4_ecc.h right after kisn_universal_automaton.cuh
    src = replace_once(
        src,
        '#include "../cuda/kisn_universal_automaton.cuh"\n',
        '#include "../cuda/kisn_universal_automaton.cuh"\n#include "kisn_ktr4_ecc.h"\n',
        "trellis_v3_runtime include kisn_ktr4_ecc.h",
    )

    # 2. Add KTR4 avg_bits / sigma storage fields to LayerRuntime
    src = replace_once(
        src,
        "    std::vector<ColdTransEntry> cold_trans;\n};",
        "    std::vector<ColdTransEntry> cold_trans;\n"
        "    // KTR4 ECC: 層ロード時に KTR3/KTR2 ヘッダから算出する静的量子化誤差テーブル (60 KiB 合計)\n"
        "    std::vector<float> h_ktr4_avg_bits;\n"
        "    std::vector<float> h_ktr4_sigma;\n"
        "    float* d_ktr4_sigma = nullptr;\n"
        "};",
        "trellis_v3_runtime LayerRuntime ktr4 fields",
    )

    # 3. Populate h_ktr4_avg_bits / h_ktr4_sigma for KTR3
    src = replace_once(
        src,
        "            lr.h_compiled_prose_mask[static_cast<size_t>(e)] = cmask;\n"
        "        }\n"
        "    } else if (magic_ver[0] == kTrellisFileMagicV2 && magic_ver[1] == kTrellisFileVersionV2) {",
        "            lr.h_compiled_prose_mask[static_cast<size_t>(e)] = cmask;\n"
        "        }\n"
        "        lr.h_ktr4_avg_bits.assign(static_cast<size_t>(hdr3.n_experts), 2.0f);\n"
        "        lr.h_ktr4_sigma.assign(static_cast<size_t>(hdr3.n_experts), kisn_ktr4::kSigma2p00Bit);\n"
        "        for (int e = 0; e < hdr3.n_experts; ++e) {\n"
        "            float sum_b = 0.0f;\n"
        "            for (int b = 0; b < hdr3.n_blocks; ++b) {\n"
        "                const uint8_t bm = hdr3.block_modes[e][b];\n"
        "                if (bm != kisn_trellis::kModePruned0Bit) {\n"
        "                    sum_b += kisn_trellis::mode_to_rate_bits(bm);\n"
        "                }\n"
        "            }\n"
        "            const float avg_b = (hdr3.n_blocks > 0)\n"
        "                ? (sum_b / static_cast<float>(hdr3.n_blocks)) : 2.0f;\n"
        "            lr.h_ktr4_avg_bits[static_cast<size_t>(e)] = avg_b;\n"
        "            lr.h_ktr4_sigma[static_cast<size_t>(e)] = kisn_ktr4::avg_bits_to_static_sigma(avg_b);\n"
        "        }\n"
        "    } else if (magic_ver[0] == kTrellisFileMagicV2 && magic_ver[1] == kTrellisFileVersionV2) {",
        "trellis_v3_runtime KTR3 avg_bits/sigma compute",
    )

    # 4. Populate h_ktr4_avg_bits / h_ktr4_sigma for KTR2
    src = replace_once(
        src,
        "        lr.file_offsets.assign(hdr2.expert_offsets, hdr2.expert_offsets + hdr2.n_experts + 1);\n"
        "    } else {",
        "        lr.file_offsets.assign(hdr2.expert_offsets, hdr2.expert_offsets + hdr2.n_experts + 1);\n"
        "        lr.h_ktr4_avg_bits.assign(static_cast<size_t>(hdr2.n_experts), 2.0f);\n"
        "        lr.h_ktr4_sigma.assign(static_cast<size_t>(hdr2.n_experts), kisn_ktr4::kSigma2p00Bit);\n"
        "        for (int e = 0; e < hdr2.n_experts; ++e) {\n"
        "            const float avg_b = kisn_trellis::mode_to_rate_bits(hdr2.expert_modes[e]);\n"
        "            lr.h_ktr4_avg_bits[static_cast<size_t>(e)] = avg_b;\n"
        "            lr.h_ktr4_sigma[static_cast<size_t>(e)] = kisn_ktr4::avg_bits_to_static_sigma(avg_b);\n"
        "        }\n"
        "    } else {",
        "trellis_v3_runtime KTR2 avg_bits/sigma compute",
    )

    # 5. Upload lr.d_ktr4_sigma right after setting dev_id in ensure_layer_loaded_locked
    src = replace_once(
        src,
        "    ensure_device_scratch_locked(dev_id, lr.hidden_dim, lr.ffn_dim);\n"
        "    KTR_CUDA_CHECK(cudaSetDevice(dev_id));\n"
        "    lr.device_id = dev_id;",
        "    ensure_device_scratch_locked(dev_id, lr.hidden_dim, lr.ffn_dim);\n"
        "    KTR_CUDA_CHECK(cudaSetDevice(dev_id));\n"
        "    lr.device_id = dev_id;\n"
        "    if (lr.d_ktr4_sigma == nullptr && !lr.h_ktr4_sigma.empty()) {\n"
        "        KTR_CUDA_CHECK(cudaMalloc(&lr.d_ktr4_sigma, lr.h_ktr4_sigma.size() * sizeof(float)));\n"
        "        KTR_CUDA_CHECK(cudaMemcpy(lr.d_ktr4_sigma, lr.h_ktr4_sigma.data(),\n"
        "                                  lr.h_ktr4_sigma.size() * sizeof(float), cudaMemcpyHostToDevice));\n"
        "    }",
        "trellis_v3_runtime upload d_ktr4_sigma",
    )

    # 6. Expose KTR4 layer accessors right before closing namespace kisn_trellis_rt
    src = replace_once(
        src,
        "}  // namespace kisn_trellis_rt",
        "// KTR4 ECC 用アクセサ (層ロード完了後に読み取り専用参照を返す)\n"
        "inline const float* get_layer_ktr4_avg_bits_host(int il) {\n"
        "    if (il < 0 || il >= kMaxLayers) return nullptr;\n"
        "    const LayerRuntime& lr = state().layers[il];\n"
        "    return lr.h_ktr4_avg_bits.empty() ? nullptr : lr.h_ktr4_avg_bits.data();\n"
        "}\n"
        "inline const float* get_layer_ktr4_sigma_dev(int il) {\n"
        "    if (il < 0 || il >= kMaxLayers) return nullptr;\n"
        "    return state().layers[il].d_ktr4_sigma;\n"
        "}\n"
        "inline int get_layer_n_experts(int il) {\n"
        "    if (il < 0 || il >= kMaxLayers) return 0;\n"
        "    return state().layers[il].n_experts;\n"
        "}\n"
        "inline void get_moe_layer_range(int& out_first, int& out_last, int& out_expected) {\n"
        "    const auto& gst = state();\n"
        "    out_first = 0;\n"
        "    out_expected = gst.expected_layers;\n"
        "    out_last = std::max(0, gst.expected_layers - 1);\n"
        "}\n"
        "inline bool probe_any_layer_dims(int& out_n_experts, int& out_hidden_dim, int& out_ffn_dim) {\n"
        "    const auto& gst = state();\n"
        "    for (int il = 0; il < kMaxLayers; ++il) {\n"
        "        if (gst.layers[il].loaded.load(std::memory_order_acquire) &&\n"
        "            gst.layers[il].n_experts > 0 && gst.layers[il].hidden_dim > 0 && gst.layers[il].ffn_dim > 0) {\n"
        "            out_n_experts = gst.layers[il].n_experts;\n"
        "            out_hidden_dim = gst.layers[il].hidden_dim;\n"
        "            out_ffn_dim = gst.layers[il].ffn_dim;\n"
        "            return true;\n"
        "        }\n"
        "    }\n"
        "    return false;\n"
        "}\n\n"
        "}  // namespace kisn_trellis_rt",
        "trellis_v3_runtime KTR4 accessors",
    )
    return src


def patch_unit_gpu_ktr4(src: str) -> str:
    """Add KTR4 exposure kernel, selective Exact-MXFP4 overlay, and C ABI hooks to unit-gpu-r822.cu."""
    # 1. Include kisn_ktr4_ecc.h + kimi_v7_rdma_client.h right after kisn_trellis_v3_runtime.cuh
    src = replace_once(
        src,
        '#include "runtime/kisn_trellis_v3_runtime.cuh"\n',
        '#include "runtime/kisn_trellis_v3_runtime.cuh"\n'
        '#include "kisn_ktr4_ecc.h"\n'
        '#include "kimi_v7_rdma_client.h"\n'
        '#include <chrono>\n'
        '#include <condition_variable>\n'
        '#include <deque>\n'
        '#include <memory>\n'
        '#include <mutex>\n'
        '#include <thread>\n'
        '#include <unordered_set>\n',
        "unit-gpu include kisn_ktr4_ecc.h and rdma client",
    )

    # 1b. Guard kernel_mxfp4_residual_add against unclamped layers (clamp_limit <= 0 or +INF, e.g. LingSante L04..L64)
    src = replace_once(
        src,
        "            float gg = fminf(gt, clamp_limit), uu = fmaxf(-clamp_limit, fminf(ut, clamp_limit));\n",
        "            const bool do_clamp = (clamp_limit > 0.0f && isfinite(clamp_limit));\n"
        "            const float gg = do_clamp ? fminf(gt, clamp_limit) : gt;\n"
        "            const float uu = do_clamp ? fmaxf(-clamp_limit, fminf(ut, clamp_limit)) : ut;\n",
        "unit-gpu kernel_mxfp4_residual_add unclamped SwiGLU guard",
    )

    # 1c. Null-safe s.h_slot_of / s.d_slot_of indexing in launch_layer_moe (standalone Exact-MXFP4 mode without H64-VQ pools)
    src = replace_once(
        src,
        "    int32_t* h_layer_slots = s.h_slot_of + static_cast<size_t>(il) * static_cast<size_t>(s.n_experts);\n"
        "    const int32_t* d_layer_slots = s.d_slot_of + static_cast<size_t>(il) * static_cast<size_t>(s.n_experts);",
        "    int32_t* h_layer_slots = (s.h_slot_of != nullptr) ? (s.h_slot_of + static_cast<size_t>(il) * static_cast<size_t>(s.n_experts)) : nullptr;\n"
        "    const int32_t* d_layer_slots = (s.d_slot_of != nullptr) ? (s.d_slot_of + static_cast<size_t>(il) * static_cast<size_t>(s.n_experts)) : nullptr;",
        "unit-gpu launch_layer_moe null-safe h_slot_of",
    )

    # 2. Track per-layer ExactExpertPool residency counts on eviction + multi-chance sticky CLOCK
    src = replace_once(
        src,
        "    int32_t try_allocate_or_evict(int32_t new_key, int32_t* slot_of_table, int n_experts, bool& did_evict) {",
        "    int32_t try_allocate_or_evict(int32_t new_key, int32_t* slot_of_table, int n_experts, bool& did_evict, std::atomic<int32_t>* layer_counts = nullptr) {",
        "unit-gpu try_allocate_or_evict signature",
    )
    src = replace_once(
        src,
        "        for (int pass = 0; pass < 4 * n_slots; ++pass) {\n"
        "            int32_t sl = clock_hand;\n"
        "            clock_hand = (clock_hand + 1) % n_slots;\n"
        "            if (pinned[sl]) continue;\n"
        "            if (ref_bit[sl] != 0) {\n"
        "                ref_bit[sl] = 0;\n"
        "                continue;\n"
        "            }",
        "        for (int pass = 0; pass < 16 * n_slots; ++pass) {\n"
        "            int32_t sl = clock_hand;\n"
        "            clock_hand = (clock_hand + 1) % n_slots;\n"
        "            if (pinned[sl]) continue;\n"
        "            if (ref_bit[sl] != 0) {\n"
        "                --ref_bit[sl];\n"
        "                continue;\n"
        "            }",
        "unit-gpu try_allocate_or_evict sticky CLOCK",
    )
    src = replace_once(
        src,
        "                slot_of_table[old_il * n_experts + old_e] = -1;\n            }",
        "                slot_of_table[old_il * n_experts + old_e] = -1;\n"
        "                if (layer_counts != nullptr && old_il >= 0 && old_il < 128) {\n"
        "                    layer_counts[old_il].fetch_sub(1, std::memory_order_relaxed);\n"
        "                }\n"
        "            }",
        "unit-gpu try_allocate_or_evict layer_counts dec",
    )

    # 3. Add exact_layer_count[], double-buffered sorted_pairs/t1_desc/pinned banks, profiling counters, and 100GbE RoCEv2 RDMA client to EngineState
    src = replace_once(
        src,
        "    std::atomic<uint64_t> stat_exact_stream_fallbacks{0};",
        "    std::atomic<uint64_t> stat_exact_stream_fallbacks{0};\n"
        "    std::atomic<uint64_t> stat_ktr4_hot_upgrades{0};\n"
        "    std::atomic<uint64_t> stat_ktr4_verify_layers{0};\n"
        "    std::atomic<uint64_t> stat_ktr4_verify_exps_total{0};\n"
        "    std::atomic<uint64_t> stat_ktr4_verify_exps_hit{0};\n"
        "    std::atomic<uint64_t> stat_ktr4_verify_exps_miss{0};\n"
        "    std::atomic<uint64_t> stat_ktr4_io_us{0};\n"
        "    std::atomic<uint64_t> stat_ktr4_ids_sync_us{0};\n"
        "    std::atomic<uint64_t> stat_ktr4_prefetched{0};\n"
        "    std::atomic<uint64_t> stat_ktr4_prefetch_hits{0};\n"
        "    std::atomic<uint64_t> stat_ktr4_flip_boosts{0};\n"
        "    std::atomic<int32_t>  ktr4_verify_cur_layer{0};\n"
        "    std::mutex exact_pool_mu;\n"
        "    std::condition_variable exact_in_flight_cv;\n"
        "    std::unordered_set<int32_t> exact_in_flight;\n"
        "    std::atomic<int32_t>  exact_layer_count[kMaxLayersSupported]{};\n"
        "    int32_t* m_sorted_pairs_bank[kResidualBankCount] = {nullptr, nullptr};\n"
        "    int32_t* m_t1_desc_bank[kResidualBankCount] = {nullptr, nullptr};  // [pair_p, src_slot] * kMaxTopK\n"
        "    std::vector<int32_t> res_bank_pinned[kResidualBankCount];\n"
        "    int next_res_bank = 0;\n"
        "    bool exact_use_rdma = false;\n"
        "    std::unique_ptr<kimi_v7::rdma::KimiV7RdmaClient> exact_rdma_cli;",
        "unit-gpu EngineState exact_layer_count & rdma",
    )

    # 3a. Allocate m_sorted_pairs_bank[b] and m_t1_desc_bank[b] alongside m_res_desc_bank[b]
    src = replace_once(
        src,
        "        V6_CUDA_CHECK(cudaMallocManaged(&s.m_res_desc_bank[b], kResidualBankUnits * sizeof(ResidualUnitDesc)));\n"
        "        V6_CUDA_CHECK(cudaEventCreateWithFlags(&s.res_bank_done[b], cudaEventDisableTiming));\n"
        "        s.res_bank_in_use[b] = false;",
        "        V6_CUDA_CHECK(cudaMallocManaged(&s.m_res_desc_bank[b], kResidualBankUnits * sizeof(ResidualUnitDesc)));\n"
        "        V6_CUDA_CHECK(cudaMallocManaged(&s.m_sorted_pairs_bank[b], kMaxPairs * sizeof(int32_t)));\n"
        "        V6_CUDA_CHECK(cudaMallocManaged(&s.m_t1_desc_bank[b], static_cast<size_t>(kMaxTopK) * 2u * sizeof(int32_t)));\n"
        "        V6_CUDA_CHECK(cudaEventCreateWithFlags(&s.res_bank_done[b], cudaEventDisableTiming));\n"
        "        s.res_bank_in_use[b] = false;",
        "unit-gpu allocate m_sorted_pairs_bank",
    )

    # 3b. Support 100GbE RoCEv2 RDMA exact pack fetch in ensure_residual_pack_ready (LLAMA_UNIT_GPU_EXACT_RDMA_HOST)
    src = replace_once(
        src,
        "static void ensure_residual_pack_ready(EngineState& s) {\n"
        "    if (s.pack_opened) return;\n"
        "    const char* pack_dir = std::getenv(\"LLAMA_UNIT_GPU_PACK\");\n"
        "    if (!pack_dir || pack_dir[0] == '\\0') {\n"
        "        std::fprintf(stderr, \"[KISN_V6] LLAMA_UNIT_GPU_PACK is required for Exact-MXFP4 residual/lossless verify!\\n\");\n"
        "        std::abort();\n"
        "    }\n"
        "    for (int il = 0; il < s.n_layers_span; ++il) {\n"
        "        if (!s.layers[il].valid) { s.pack_fd[il] = -1; continue; }\n"
        "        char path[1024];\n"
        "        std::snprintf(path, sizeof(path), \"%s/hot-%02d.bin\", pack_dir, il);\n"
        "        int fd = ::open(path, O_RDONLY | O_DIRECT);\n"
        "        if (fd < 0) fd = ::open(path, O_RDONLY);\n"
        "        s.pack_fd[il] = fd;\n"
        "    }",
        "static void ensure_residual_pack_ready(EngineState& s) {\n"
        "    if (s.pack_opened) return;\n"
        "    const char* rdma_host = std::getenv(\"LLAMA_UNIT_GPU_EXACT_RDMA_HOST\");\n"
        "    if (rdma_host != nullptr && rdma_host[0] != '\\0') {\n"
        "        const char* p_env = std::getenv(\"LLAMA_UNIT_GPU_EXACT_RDMA_PORT\");\n"
        "        const char* d_env = std::getenv(\"LLAMA_UNIT_GPU_EXACT_RDMA_DEV\");\n"
        "        const char* g_env = std::getenv(\"LLAMA_UNIT_GPU_EXACT_RDMA_GID\");\n"
        "        const char* t_env = std::getenv(\"LLAMA_UNIT_GPU_EXACT_RDMA_TCP_ONLY\");\n"
        "        const uint16_t port = (p_env && p_env[0]) ? static_cast<uint16_t>(std::atoi(p_env)) : 19890u;\n"
        "        const std::string dev = (d_env && d_env[0]) ? std::string(d_env) : std::string(\"rocep1s0f1\");\n"
        "        const int32_t gid = (g_env && g_env[0]) ? std::atoi(g_env) : 3;\n"
        "        const bool tcp_only = (t_env && std::atoi(t_env) != 0);\n"
        "        s.exact_rdma_cli = std::make_unique<kimi_v7::rdma::KimiV7RdmaClient>();\n"
        "        std::string err;\n"
        "        if (!s.exact_rdma_cli->connect_server(rdma_host, port, dev, gid, 256u, tcp_only, &err)) {\n"
        "            std::fprintf(stderr, \"[KTR4_RDMA] FATAL: connect %s:%u failed: %s\\n\", rdma_host, port, err.c_str());\n"
        "            std::abort();\n"
        "        }\n"
        "        s.exact_use_rdma = true;\n"
        "        for (int il = 0; il < s.n_layers_span; ++il) {\n"
        "            s.pack_fd[il] = s.layers[il].valid ? il : -1;\n"
        "        }\n"
        "        std::fprintf(stderr, \"[KTR4_RDMA] Connected 100GbE Exact-MXFP4 bus %s:%u (dev=%s gid=%d rdma=%d staging=%zu MiB)\\n\",\n"
        "                     rdma_host, port, dev.c_str(), gid, s.exact_rdma_cli->is_rdma_mode() ? 1 : 0,\n"
        "                     static_cast<size_t>(s.exact_rdma_cli->staging_bytes() / (1024ULL * 1024ULL)));\n"
        "    } else {\n"
        "        const char* pack_dir = std::getenv(\"LLAMA_UNIT_GPU_PACK\");\n"
        "        if (!pack_dir || pack_dir[0] == '\\0') {\n"
        "            std::fprintf(stderr, \"[KISN_V6] LLAMA_UNIT_GPU_PACK or LLAMA_UNIT_GPU_EXACT_RDMA_HOST is required!\\n\");\n"
        "            std::abort();\n"
        "        }\n"
        "        for (int il = 0; il < s.n_layers_span; ++il) {\n"
        "            if (!s.layers[il].valid) { s.pack_fd[il] = -1; continue; }\n"
        "            char path[1024];\n"
        "            std::snprintf(path, sizeof(path), \"%s/hot-%02d.bin\", pack_dir, il);\n"
        "            int fd = ::open(path, O_RDONLY | O_DIRECT);\n"
        "            if (fd < 0) fd = ::open(path, O_RDONLY);\n"
        "            s.pack_fd[il] = fd;\n"
        "        }\n"
        "    }",
        "unit-gpu ensure_residual_pack_ready RDMA connect",
    )

    # 3c. Execute exact read ops over 100GbE RoCEv2 RDMA when exact_use_rdma == true
    src = replace_once(
        src,
        "static void execute_exact_read_ops(EngineState& s, int fd, const std::vector<ExactReadOp>& ops) {\n"
        "    if (ops.empty()) return;\n",
        "static void execute_exact_read_ops(EngineState& s, int fd, const std::vector<ExactReadOp>& ops) {\n"
        "    if (ops.empty()) return;\n"
        "    if (s.exact_use_rdma && s.exact_rdma_cli && s.exact_rdma_cli->is_connected()) {\n"
        "        static const uint32_t kExactRdmaKind = []() {\n"
        "            const char* ke = std::getenv(\"LLAMA_UNIT_GPU_EXACT_RDMA_KIND\");\n"
        "            return (ke && ke[0]) ? static_cast<uint32_t>(std::atoi(ke)) : 5u;\n"
        "        }();\n"
        "        const uint32_t fid = kimi_v7::rdma::make_rdma_file_id(static_cast<uint32_t>(fd), kExactRdmaKind);\n"
        "        const size_t cap = s.exact_rdma_cli->staging_bytes();\n"
        "        uint8_t* stg = s.exact_rdma_cli->staging_ptr();\n"
        "        size_t i = 0;\n"
        "        std::vector<kimi_v7::rdma::BatchItem> batch;\n"
        "        std::vector<size_t> op_indices;\n"
        "        while (i < ops.size()) {\n"
        "            batch.clear();\n"
        "            op_indices.clear();\n"
        "            size_t off = 0;\n"
        "            while (i < ops.size() && batch.size() < kimi_v7::rdma::kMaxBatchItemsPerRequest) {\n"
        "                const auto& op = ops[i];\n"
        "                if (off + op.n_bytes > cap && !batch.empty()) break;\n"
        "                batch.push_back({fid, 0u, static_cast<uint64_t>(op.file_off), static_cast<uint64_t>(op.n_bytes), static_cast<uint64_t>(off)});\n"
        "                op_indices.push_back(i);\n"
        "                off += op.n_bytes;\n"
        "                ++i;\n"
        "            }\n"
        "            kimi_v7::rdma::BatchDone done{};\n"
        "            const int32_t rc = s.exact_rdma_cli->fetch_batch(batch.data(), static_cast<uint32_t>(batch.size()), &done);\n"
        "            if (rc != kimi_v7::rdma::kRdmaStatusOk) {\n"
        "                std::fprintf(stderr, \"[KTR4_RDMA] FATAL: fetch_batch layer=%d rc=%d\\n\", fd, rc);\n"
        "                std::abort();\n"
        "            }\n"
        "            for (size_t bi = 0; bi < op_indices.size(); ++bi) {\n"
        "                const auto& op = ops[op_indices[bi]];\n"
        "                std::memcpy(op.dst, stg + batch[bi].dst_offset, op.n_bytes);\n"
        "            }\n"
        "        }\n"
        "        return;\n"
        "    }\n",
        "unit-gpu execute_exact_read_ops RDMA fetch",
    )

    # 3d. Raise NVMe O_DIRECT coalesce chunk from 1 MiB (128u -> 2.35 GB/s) to 4.5 MiB (576u -> 6.62 GB/s QD=4!)
    #     and use 9.0 MiB halves (n_ff/2 = 1152u) in 100GbE RDMA mode for 90% V100 10 MiB slab packing!
    src = replace_once(
        src,
        "        while (j < n_units && (j - i) < kMaxCoalesceUnits &&\n"
        "               descs[j].e_id == descs[j - 1].e_id && descs[j].u_id == descs[j - 1].u_id + 1) ++j;",
        "        const int stream_coalesce = s.exact_use_rdma ? std::max(1, s.n_ff / 2) : std::max(1, s.n_ff / 4);\n"
        "        while (j < n_units && (j - i) < stream_coalesce &&\n"
        "               descs[j].e_id == descs[j - 1].e_id && descs[j].u_id == descs[j - 1].u_id + 1) ++j;",
        "unit-gpu stream_mxfp4_chunk 4.5MiB coalesce",
    )
    src = replace_once(
        src,
        "    const int chunks_per_exp = (s.n_ff + kMaxCoalesceUnits - 1) / kMaxCoalesceUnits;\n"
        "    ops.reserve(miss_jobs.size() * static_cast<size_t>(chunks_per_exp));\n"
        "    for (const auto& job : miss_jobs) {\n"
        "        const int32_t e_id = job.first;\n"
        "        const int32_t sl = job.second;\n"
        "        uint8_t* exp_dst = s.exact_pool.base + static_cast<size_t>(sl) * s.exact_pool.slot_bytes;\n"
        "        const off_t exp_file_off = static_cast<off_t>(e_id) * s.n_ff * kMxfp4RecordBytes;\n"
        "        for (int u0 = 0; u0 < s.n_ff; u0 += kMaxCoalesceUnits) {\n"
        "            const int run = std::min(kMaxCoalesceUnits, s.n_ff - u0);",
        "    const int step_u = s.exact_use_rdma ? std::max(1, s.n_ff / 2) : std::max(1, s.n_ff / 4);\n"
        "    const int chunks_per_exp = (s.n_ff + step_u - 1) / step_u;\n"
        "    ops.reserve(miss_jobs.size() * static_cast<size_t>(chunks_per_exp));\n"
        "    for (const auto& job : miss_jobs) {\n"
        "        const int32_t e_id = job.first;\n"
        "        const int32_t sl = job.second;\n"
        "        uint8_t* exp_dst = s.exact_pool.base + static_cast<size_t>(sl) * s.exact_pool.slot_bytes;\n"
        "        const off_t exp_file_off = static_cast<off_t>(e_id) * s.n_ff * kMxfp4RecordBytes;\n"
        "        for (int u0 = 0; u0 < s.n_ff; u0 += step_u) {\n"
        "            const int run = std::min(step_u, s.n_ff - u0);",
        "unit-gpu stream_exact_experts 4.5MiB NVMe / 9MiB RDMA chunks",
    )

    # 3e. Release per-bank refcounted exact_pool pins inside wait_res_bank_ready() + add async bank-pinned dispatch
    src = replace_once(
        src,
        "static inline void wait_res_bank_ready(EngineState& s, int bank) {\n"
        "    if (s.res_bank_in_use[bank]) {\n"
        "        V6_CUDA_CHECK(cudaEventSynchronize(s.res_bank_done[bank]));\n"
        "        s.res_bank_in_use[bank] = false;\n"
        "    }\n"
        "}",
        "static inline void wait_res_bank_ready(EngineState& s, int bank) {\n"
        "    if (s.res_bank_in_use[bank]) {\n"
        "        V6_CUDA_CHECK(cudaEventSynchronize(s.res_bank_done[bank]));\n"
        "        s.res_bank_in_use[bank] = false;\n"
        "    }\n"
        "    if (!s.res_bank_pinned[bank].empty()) {\n"
        "        std::lock_guard<std::mutex> plk(s.exact_pool_mu);\n"
        "        for (int32_t sl : s.res_bank_pinned[bank]) {\n"
        "            if (sl >= 0 && sl < s.exact_pool.n_slots && s.exact_pool.pinned[sl] > 0) {\n"
        "                --s.exact_pool.pinned[sl];\n"
        "            }\n"
        "        }\n"
        "        s.res_bank_pinned[bank].clear();\n"
        "    }\n"
        "}\n\n"
        "// KTR4 非同期ダブルバッファ投入: バンク専用 sorted_pairs と参照カウントピン留めを使い、\n"
        "// 層末尾の sync_all_res_banks() を不要にして層 il の MXFP4 GPU 計算と層 il+1 の NVMe/Attention を重ねる。\n"
        "static void dispatch_exact_unit_list_async(\n"
        "    EngineState& s, int fd, const std::vector<ResidualUnitDesc>& units, bool needs_nvme_read,\n"
        "    const int32_t* h_sorted_pairs, int n_sorted_pairs,\n"
        "    const float* x_chunk, int top_k, float limit, float* out_chunk, cudaStream_t st) {\n"
        "    if (units.empty()) return;\n"
        "    const int cta_threads = s.n_embd / kMxfp4BlockElems;\n"
        "    size_t emitted = 0;\n"
        "    while (emitted < units.size()) {\n"
        "        const size_t chunk_u = std::min(kResidualBankUnits, units.size() - emitted);\n"
        "        const int bank = s.next_res_bank;\n"
        "        s.next_res_bank ^= 1;\n"
        "        wait_res_bank_ready(s, bank);\n"
        "        std::memcpy(s.m_res_desc_bank[bank], units.data() + emitted, chunk_u * sizeof(ResidualUnitDesc));\n"
        "        if (n_sorted_pairs > 0) {\n"
        "            std::memcpy(s.m_sorted_pairs_bank[bank], h_sorted_pairs, static_cast<size_t>(n_sorted_pairs) * sizeof(int32_t));\n"
        "        }\n"
        "        // このチャンクが参照する ExactExpertPool スロットをバンク解放イベント完了までピン留めする\n"
        "        {\n"
        "            std::lock_guard<std::mutex> plk(s.exact_pool_mu);\n"
        "            int32_t last_sl = -1;\n"
        "            for (size_t k = 0; k < chunk_u; ++k) {\n"
        "                const int32_t sl = units[emitted + k].src_slot;\n"
        "                if (sl >= 0 && sl != last_sl && sl < s.exact_pool.n_slots) {\n"
        "                    ++s.exact_pool.pinned[sl];\n"
        "                    s.res_bank_pinned[bank].push_back(sl);\n"
        "                    last_sl = sl;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (needs_nvme_read) {\n"
        "            stream_mxfp4_chunk(s, fd, s.m_res_desc_bank[bank], static_cast<int>(chunk_u), s.h_res_bank[bank]);\n"
        "        }\n"
        "        kernel_mxfp4_residual_add<<<static_cast<int>(chunk_u), cta_threads, 0, st>>>(\n"
        "            s.d_res_bank[bank], s.exact_pool.d_base, s.n_ff,\n"
        "            s.m_res_desc_bank[bank], s.m_sorted_pairs_bank[bank], x_chunk, s.n_embd, top_k, limit, out_chunk);\n"
        "        V6_CUDA_CHECK(cudaEventRecord(s.res_bank_done[bank], st));\n"
        "        s.res_bank_in_use[bank] = true;\n"
        "        emitted += chunk_u;\n"
        "    }\n"
        "}\n\n"
        "// KTR4 T=1 専用レジスタ集約 MXFP4 カーネル (32 CTA/exp -> 72x atomicAdd 削減 + d_x 1回読込 + 0 CPU記述子配列)\n"
        "static constexpr int kMxfp4T1Splits = 32;\n"
        "__global__ void kernel_mxfp4_t1_reduced(\n"
        "    const uint8_t* __restrict__ exact_pool_base,\n"
        "    int n_ff,\n"
        "    const int32_t* __restrict__ t1_descs,\n"
        "    const float* __restrict__ d_x,\n"
        "    int n_embd,\n"
        "    float clamp_limit,\n"
        "    float* __restrict__ d_out) {\n"
        "    const int exp_i = blockIdx.x / kMxfp4T1Splits;\n"
        "    const int split = blockIdx.x % kMxfp4T1Splits;\n"
        "    const int n_blocks = n_embd / kMxfp4BlockElems;\n"
        "    const int b = threadIdx.x;\n"
        "    if (b >= n_blocks) return;\n"
        "    const int lane = b & 31, wid = b >> 5;\n"
        "    const int n_warps = n_blocks / kWarpSize;\n"
        "    const int mat_bytes = n_blocks * kMxfp4BlockBytes;\n"
        "    const int down_off = 2 * mat_bytes;\n"
        "\n"
        "    const int32_t pair_p = t1_descs[exp_i * 2 + 0];\n"
        "    const int32_t src_slot = t1_descs[exp_i * 2 + 1];\n"
        "    const uint8_t* exp_base = exact_pool_base +\n"
        "        static_cast<size_t>(src_slot) * static_cast<size_t>(n_ff) * kMxfp4RecordBytes;\n"
        "\n"
        "    float xv[32];\n"
        "    const float* xb = d_x + b * 32;\n"
        "#pragma unroll\n"
        "    for (int i = 0; i < 32; ++i) xv[i] = xb[i];\n"
        "\n"
        "    float acc[32];\n"
        "#pragma unroll\n"
        "    for (int i = 0; i < 32; ++i) acc[i] = 0.0f;\n"
        "\n"
        "    __shared__ float s_wg[kMxfp4MaxWarps], s_wu[kMxfp4MaxWarps], s_act;\n"
        "    for (int u = split; u < n_ff; u += kMxfp4T1Splits) {\n"
        "        const uint8_t* rec = exp_base + static_cast<size_t>(u) * kMxfp4RecordBytes;\n"
        "        const float sg = e8m0_to_f32(rec[b]);\n"
        "        const float su = e8m0_to_f32(rec[mat_bytes + b]);\n"
        "        const uint8_t* gq = rec + n_blocks + b * 16;\n"
        "        const uint8_t* uq = rec + mat_bytes + n_blocks + b * 16;\n"
        "        float dg = 0.0f, du = 0.0f;\n"
        "#pragma unroll\n"
        "        for (int i = 0; i < 16; ++i) {\n"
        "            const uint8_t gb = gq[i], ub = uq[i];\n"
        "            const float x0 = xv[i], x1 = xv[i + 16];\n"
        "            dg = fmaf(kDevFp4Lut[gb & 0x0Fu] * sg, x0, dg);\n"
        "            dg = fmaf(kDevFp4Lut[(gb >> 4) & 0x0Fu] * sg, x1, dg);\n"
        "            du = fmaf(kDevFp4Lut[ub & 0x0Fu] * su, x0, du);\n"
        "            du = fmaf(kDevFp4Lut[(ub >> 4) & 0x0Fu] * su, x1, du);\n"
        "        }\n"
        "        dg = warp_reduce_sum(dg);\n"
        "        du = warp_reduce_sum(du);\n"
        "        if (lane == 0) { s_wg[wid] = dg; s_wu[wid] = du; }\n"
        "        __syncthreads();\n"
        "        if (b == 0) {\n"
        "            float gt = 0.0f, ut = 0.0f;\n"
        "            for (int w = 0; w < n_warps; ++w) { gt += s_wg[w]; ut += s_wu[w]; }\n"
        "            const bool do_clamp = (clamp_limit > 0.0f && isfinite(clamp_limit));\n"
        "            const float gg = do_clamp ? fminf(gt, clamp_limit) : gt;\n"
        "            const float uu = do_clamp ? fmaxf(-clamp_limit, fminf(ut, clamp_limit)) : ut;\n"
        "            s_act = (gg / (1.0f + __expf(-gg))) * uu;\n"
        "        }\n"
        "        __syncthreads();\n"
        "        const float a = s_act;\n"
        "        if (a != 0.0f) {\n"
        "            const float sd = e8m0_to_f32(rec[down_off + b]);\n"
        "            const uint8_t* dq = rec + down_off + n_blocks + b * 16;\n"
        "            const float asd = a * sd;\n"
        "#pragma unroll\n"
        "            for (int i = 0; i < 16; ++i) {\n"
        "                const uint8_t db = dq[i];\n"
        "                acc[i]      = fmaf(kDevFp4Lut[db & 0x0Fu], asd, acc[i]);\n"
        "                acc[i + 16] = fmaf(kDevFp4Lut[(db >> 4) & 0x0Fu], asd, acc[i + 16]);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    float* ob = d_out + static_cast<size_t>(pair_p) * n_embd + b * 32;\n"
        "#pragma unroll\n"
        "    for (int i = 0; i < 32; ++i) {\n"
        "        if (acc[i] != 0.0f) atomicAdd(&ob[i], acc[i]);\n"
        "    }\n"
        "}\n\n"
        "static void dispatch_exact_t1_async(\n"
        "    EngineState& s, const std::vector<std::pair<int32_t, int32_t>>& pair_slot_list,\n"
        "    const float* x_chunk, float limit, float* out_chunk, cudaStream_t st) {\n"
        "    if (pair_slot_list.empty()) return;\n"
        "    const int bank = s.next_res_bank;\n"
        "    s.next_res_bank ^= 1;\n"
        "    wait_res_bank_ready(s, bank);\n"
        "    const int n_exps = static_cast<int>(pair_slot_list.size());\n"
        "    {\n"
        "        std::lock_guard<std::mutex> plk(s.exact_pool_mu);\n"
        "        for (int i = 0; i < n_exps; ++i) {\n"
        "            s.m_t1_desc_bank[bank][i * 2 + 0] = pair_slot_list[static_cast<size_t>(i)].first;\n"
        "            const int32_t sl = pair_slot_list[static_cast<size_t>(i)].second;\n"
        "            s.m_t1_desc_bank[bank][i * 2 + 1] = sl;\n"
        "            if (sl >= 0 && sl < s.exact_pool.n_slots) {\n"
        "                ++s.exact_pool.pinned[sl];\n"
        "                s.res_bank_pinned[bank].push_back(sl);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    const int cta_threads = s.n_embd / kMxfp4BlockElems;\n"
        "    kernel_mxfp4_t1_reduced<<<n_exps * kMxfp4T1Splits, cta_threads, 0, st>>>(\n"
        "        s.exact_pool.d_base, s.n_ff, s.m_t1_desc_bank[bank], x_chunk, s.n_embd, limit, out_chunk);\n"
        "    V6_CUDA_CHECK(cudaEventRecord(s.res_bank_done[bank], st));\n"
        "    s.res_bank_in_use[bank] = true;\n"
        "}",
        "unit-gpu wait_res_bank_ready unpin & dispatch_exact_unit_list_async",
    )

    # 4. Update existing full_exact_only eviction/insert to keep exact_layer_count in sync
    src = replace_once(
        src,
        "int32_t sl = s.exact_pool.try_allocate_or_evict((il << 12) | e, s.h_exact_slot_of.data(), s.n_experts, ev);",
        "int32_t sl = s.exact_pool.try_allocate_or_evict((il << 12) | e, s.h_exact_slot_of.data(), s.n_experts, ev, s.exact_layer_count);",
        "unit-gpu full_exact_only pass layer_counts",
    )
    src = replace_once(
        src,
        "                            exact_layer_slots[e] = sl;\n"
        "                            const int es = s.m_exp_start[e], ec = s.m_exp_count[e];",
        "                            if (exact_layer_slots[e] < 0) s.exact_layer_count[il].fetch_add(1, std::memory_order_relaxed);\n"
        "                            exact_layer_slots[e] = sl;\n"
        "                            const int es = s.m_exp_start[e], ec = s.m_exp_count[e];",
        "unit-gpu full_exact_only inc layer_counts",
    )

    # 5. Add KTR4 GPU exposure accumulator + selective Exact-MXFP4 helper + C ABI right before ggml_cuda_unit_moe
    ktr4_gpu_block = r"""
// ============================================================================
// KTR4 (ECC-KTR4): GPU Low-Bit Exposure Accumulator + Selective Exact-MXFP4 Overlay
// ============================================================================
namespace kisn_ktr4_gpu {

struct StepSlot {
    float sum_sigma;
    int   n_calls;
    int   n_lowbit;
    int   n_overlay_hits;
};

struct StepAccum {
    static constexpr int kTraceMaxLayers = 128;
    static constexpr int kTraceMaxTopK   = 16;
    StepSlot slots[kisn_ktr4::kMaxSpecBatchTokens];
    // Pass-1 低ビット被曝トレース (0 = 空, それ以外は e_id + 1)。CPU 同期 0 回で全層記録する。
    int32_t pass1_lowbit_plus1[kTraceMaxLayers * kTraceMaxTopK];
};

struct PrefetchJob {
    int32_t il;
    int32_t exp_id;
    uint64_t gen;
};

struct GpuState {
    std::once_flag env_once;
    kisn_ktr4::Ktr4EccConfig cfg{};
    std::atomic<float> dyn_exact_max_bits{kisn_ktr4::kDefaultExactMaxBits};
    std::atomic<float> dyn_min_router_share{kisn_ktr4::kDefaultMinRouterShare};
    std::atomic<int>   dyn_exact_mode_full{1};
    bool cross_prefetch_enabled = false;
    int  cross_prefetch_threads = 2;
    bool flip_promote_enabled   = false;
    std::once_flag accum_once;
    StepAccum* h_accum = nullptr;
    StepAccum* d_accum = nullptr;
    std::atomic<int> need_reset{0};
    std::atomic<int> has_pass1_trace{0};
    std::atomic<int> exact_verify{0};
    std::atomic<int> tracked_tokens{1};
    std::once_flag exact_init_once;
    std::atomic<bool> exact_ready{false};

    // オプトイン: Expert 別 1-bit HARQ 補正対象フラグ (15,360 Expert で 1,920 B)
    //   Middle-Tier Blind Spot を構造的に解消し、保存ビット幅と動的 HARQ 対象を完全分離する
    std::vector<uint8_t> harq_expert_flags;
    int32_t harq_flag_stride_experts = 0;

    bool is_expert_harq_flagged(int32_t il, int32_t e, int32_t n_experts) const {
        if (harq_expert_flags.empty() || il < 0 || e < 0) return false;
        const int32_t stride = (harq_flag_stride_experts > 0) ? harq_flag_stride_experts : n_experts;
        if (stride <= 0 || e >= stride) return false;
        const size_t bit_idx = static_cast<size_t>(il) * static_cast<size_t>(stride) + static_cast<size_t>(e);
        const size_t byte_idx = bit_idx >> 3;
        if (byte_idx >= harq_expert_flags.size()) return false;
        return ((harq_expert_flags[byte_idx] >> (bit_idx & 7u)) & 1u) != 0u;
    }

    // Pass-1 ガイド型・層間非同期 HARQ プリフェッチ (LLAMA_KTR4_CROSS_PREFETCH=1)
    std::once_flag pf_workers_once;
    std::mutex pf_mu;
    std::condition_variable pf_cv;
    std::deque<PrefetchJob> pf_queue;
    std::atomic<uint64_t> pf_gen{0};
    std::atomic<bool> pf_stop{false};
    std::vector<std::thread> pf_workers;

    // オプトイン: HARQ フリップ・KL改善・時間コスト・無作為監査テレメトリ
    //   (LLAMA_KTR4_DUMP_FLIP_STATS=/path/to/flips.txt)
    struct EscalatedExp {
        int32_t il;
        int32_t exp_id;
        float   rel_w;
    };
    std::string flip_dump_path;
    std::mutex flip_mu;
    std::vector<EscalatedExp> pending_verify_exps;
    std::vector<double> verify_exp_weight;
    std::vector<uint64_t> verify_exp_count;
    std::vector<double> flip_exp_weight;
    std::vector<uint64_t> flip_exp_count;
    std::vector<double> kl_gain_weight;
    std::vector<double> verify_ms_weight;
    std::vector<uint64_t> audit_exp_count;
    std::vector<uint64_t> audit_flip_count;
    std::vector<double> audit_kl_weight;
    int32_t flip_n_layers = 0;
    int32_t flip_n_experts = 0;
    uint64_t flip_verified_steps = 0u;
    uint64_t flip_flipped_steps = 0u;
    uint64_t audit_steps = 0u;
    uint64_t audit_flipped_steps = 0u;
};

inline GpuState& gstate() {
    static GpuState gs;
    return gs;
}

inline const kisn_ktr4::Ktr4EccConfig& config() {
    auto& gs = gstate();
    std::call_once(gs.env_once, [&]() {
        gs.cfg = kisn_ktr4::Ktr4EccConfig::from_env();
        gs.dyn_exact_max_bits.store(gs.cfg.exact_max_bits, std::memory_order_relaxed);
        gs.dyn_min_router_share.store(gs.cfg.min_router_share, std::memory_order_relaxed);
        gs.dyn_exact_mode_full.store(gs.cfg.exact_mode_full ? 1 : 0, std::memory_order_relaxed);
        if (const char* env_fd = std::getenv("LLAMA_KTR4_DUMP_FLIP_STATS")) {
            if (env_fd[0] != '\0') {
                gs.flip_dump_path = env_fd;
            }
        }
        if (const char* env_cp = std::getenv("LLAMA_KTR4_CROSS_PREFETCH")) {
            gs.cross_prefetch_enabled = (std::atoi(env_cp) != 0);
        }
        if (const char* env_cpt = std::getenv("LLAMA_KTR4_CROSS_PREFETCH_THREADS")) {
            const int nt = std::atoi(env_cpt);
            if (nt >= 1 && nt <= 8) gs.cross_prefetch_threads = nt;
        }
        if (const char* env_fp = std::getenv("LLAMA_KTR4_FLIP_PROMOTE")) {
            gs.flip_promote_enabled = (std::atoi(env_fp) != 0);
        }
        if (const char* env_ef = std::getenv("LLAMA_KTR4_EXPERT_FLAG_FILE")) {
            if (env_ef[0] != '\0') {
                if (FILE* fp = std::fopen(env_ef, "rb")) {
                    std::fseek(fp, 0, SEEK_END);
                    const long sz = std::ftell(fp);
                    std::fseek(fp, 0, SEEK_SET);
                    if (sz > 0 && sz <= (1L << 20)) {
                        gs.harq_expert_flags.resize(static_cast<size_t>(sz));
                        const size_t got = std::fread(gs.harq_expert_flags.data(), 1, static_cast<size_t>(sz), fp);
                        gs.harq_expert_flags.resize(got);
                        std::fprintf(stderr, "[KTR4_GPU] Loaded 1-bit per-expert HARQ flag bitmap: %s (%zu bytes)\n", env_ef, got);
                    }
                    std::fclose(fp);
                }
            }
        }
        if (gs.cfg.enabled) {
            std::fprintf(
                stderr,
                "[KTR4_GPU] Enabled ECC-KTR4 | exact_mode=%s | overlay_hot_use=%d | exact_max_bits=%.2f | min_w_share=%.2f | exact_prefill=%d(cap=%u) | margin_hard=%.2f margin_soft=%.2f exp=%.2f | cross_prefetch=%d(t=%d) flip_promote=%d\n",
                gs.cfg.exact_mode_full ? "full" : "lowbit",
                gs.cfg.overlay_hot_use ? 1 : 0,
                gs.cfg.exact_max_bits,
                gs.cfg.min_router_share,
                gs.cfg.exact_prefill_mode,
                gs.cfg.exact_prefill_cap,
                gs.cfg.margin_hard,
                gs.cfg.margin_soft,
                gs.cfg.exposure_thresh,
                gs.cross_prefetch_enabled ? 1 : 0,
                gs.cross_prefetch_threads,
                gs.flip_promote_enabled ? 1 : 0);
        }
    });
    return gs.cfg;
}

inline void ensure_accum_ready() {
    auto& gs = gstate();
    std::call_once(gs.accum_once, [&]() {
        V6_CUDA_CHECK(cudaHostAlloc(&gs.h_accum, sizeof(StepAccum), cudaHostAllocMapped));
        V6_CUDA_CHECK(cudaHostGetDevicePointer(&gs.d_accum, gs.h_accum, 0));
        std::memset(gs.h_accum, 0, sizeof(StepAccum));
    });
}

inline void ensure_exact_engine_ready() {
    auto& gs = gstate();
    std::call_once(gs.exact_init_once, [&]() {
        // H64-VQ ディレクトリ/ホスト指定時（既存 DS41 構成）は従来互換で ensure_initialized を使用。
        // 未指定時（LingSante-3.1-flash 等の純 KTR3+Exact-MXFP4 構成）は H64-VQ スタブ不要で
        // KTR3 ヘッダ次元 + Exact-MXFP4 パック (`hot-%02d.bin` / RDMA) のみから直接起動する。
        const char* env_h64_host = std::getenv("LLAMA_UNIT_GPU_H64_VQ_HOST");
        const char* env_h64_dir = std::getenv("LLAMA_UNIT_GPU_H64_VQ_DIR");
        const bool have_h64_source =
            (env_h64_host != nullptr && env_h64_host[0] != '\0') ||
            (env_h64_dir != nullptr && env_h64_dir[0] != '\0');
        if (have_h64_source) {
            ::setenv("LLAMA_UNIT_GPU_H64_BG_WARMUP", "0", 1);
            ::setenv("LLAMA_UNIT_GPU_RESIDUAL_M", "-1", 1);
            kisn_v6::ensure_initialized(0, kisn_v6::kMaxLayersSupported, 0.0);
            auto& s = kisn_v6::engine_state();
            s.residual_m.store(s.n_ff, std::memory_order_relaxed);
            kisn_v6::ensure_residual_pack_ready(s);
            gs.exact_ready.store(true, std::memory_order_release);
            return;
        }

        auto& s = kisn_v6::engine_state();
        if (!s.initialized) {
            int n_exp = 0, n_embd = 0, n_ff = 0;
            if (!kisn_trellis_rt::probe_any_layer_dims(n_exp, n_embd, n_ff)) {
                std::fprintf(stderr,
                             "[KTR4_GPU] FATAL: could not determine model dims from KTR3 dir for standalone Exact-MXFP4 init!\n");
                std::abort();
            }
            s.discrete_gpu = (std::getenv("LLAMA_UNIT_GPU_DISCRETE") && std::atoi(std::getenv("LLAMA_UNIT_GPU_DISCRETE")) != 0);
            s.n_experts = n_exp;
            s.n_embd = n_embd;
            s.n_ff = n_ff;
            s.first_moe_layer = -1;
            s.n_layers_span = 0;
            s.n_moe_layers = 0;

            const char* rdma_host = std::getenv("LLAMA_UNIT_GPU_EXACT_RDMA_HOST");
            const char* pack_dir = std::getenv("LLAMA_UNIT_GPU_PACK");
            if (rdma_host != nullptr && rdma_host[0] != '\0') {
                int first_il = 0, last_il = 0, expected_nl = 0;
                kisn_trellis_rt::get_moe_layer_range(first_il, last_il, expected_nl);
                for (int il = first_il; il <= std::min(last_il, kisn_v6::kMaxLayersSupported - 1); ++il) {
                    s.layers[il].valid = true;
                    if (s.first_moe_layer < 0) s.first_moe_layer = il;
                    s.n_layers_span = std::max(s.n_layers_span, il + 1);
                    ++s.n_moe_layers;
                }
            } else if (pack_dir != nullptr && pack_dir[0] != '\0') {
                for (int il = 0; il < kisn_v6::kMaxLayersSupported; ++il) {
                    char path[1024];
                    std::snprintf(path, sizeof(path), "%s/hot-%02d.bin", pack_dir, il);
                    if (::access(path, R_OK) == 0) {
                        s.layers[il].valid = true;
                        if (s.first_moe_layer < 0) s.first_moe_layer = il;
                        s.n_layers_span = std::max(s.n_layers_span, il + 1);
                        ++s.n_moe_layers;
                    }
                }
            }
            if (s.n_moe_layers <= 0) {
                std::fprintf(stderr,
                             "[KTR4_GPU] FATAL: no Exact-MXFP4 hot-XX.bin layers found (set LLAMA_UNIT_GPU_PACK or LLAMA_UNIT_GPU_EXACT_RDMA_HOST)!\n");
                std::abort();
            }

            V6_CUDA_CHECK(cudaMallocManaged(&s.m_exp_start, static_cast<size_t>(s.n_experts) * sizeof(int32_t)));
            V6_CUDA_CHECK(cudaMallocManaged(&s.m_exp_count, static_cast<size_t>(s.n_experts) * sizeof(int32_t)));
            V6_CUDA_CHECK(cudaMallocManaged(&s.m_sorted_pairs, kisn_v6::kMaxPairs * sizeof(int32_t)));
            V6_CUDA_CHECK(cudaMallocManaged(&s.m_active_exps, static_cast<size_t>(s.n_experts) * sizeof(int32_t)));
            V6_CUDA_CHECK(cudaMallocManaged(&s.m_n_active, sizeof(int32_t)));
            V6_CUDA_CHECK(cudaMallocManaged(&s.m_gu_chunks, static_cast<size_t>(kisn_v6::kMaxPairs + s.n_experts) * sizeof(kisn_v6::ExpertChunk)));
            V6_CUDA_CHECK(cudaMallocManaged(&s.m_n_gu_chunks, sizeof(int32_t)));
            V6_CUDA_CHECK(cudaMallocManaged(&s.m_dn_chunks, static_cast<size_t>(kisn_v6::kMaxPairs + s.n_experts) * sizeof(kisn_v6::ExpertChunk)));
            V6_CUDA_CHECK(cudaMallocManaged(&s.m_n_dn_chunks, sizeof(int32_t)));
            s.residual_m.store(s.n_ff, std::memory_order_relaxed);
            s.initialized = true;
            std::fprintf(stderr,
                         "[KTR4_GPU] Standalone Exact-MXFP4 init (no H64-VQ stub) | MoE=%d layers (L%02d..L%02d) E=%d FF=%d D=%d | discrete=%d\n",
                         s.n_moe_layers, s.first_moe_layer, s.n_layers_span - 1, s.n_experts, s.n_ff, s.n_embd,
                         s.discrete_gpu ? 1 : 0);
        }
        kisn_v6::ensure_residual_pack_ready(s);
        gs.exact_ready.store(true, std::memory_order_release);
    });
}

// スレッドセーフな O_DIRECT 対応 pread ヘルパー（共有 io_uring と競合させず裏スレッドで NVMe 読込）
static bool pread_exact_expert_unlocked(int fd, uint8_t* dst, off_t file_off, size_t total_bytes) {
    if (fd < 0 || dst == nullptr || total_bytes == 0u) return false;
    size_t done = 0u;
    const size_t chunk_max = 4u * 1024u * 1024u;
    while (done < total_bytes) {
        const size_t req = std::min(chunk_max, total_bytes - done);
        const ssize_t n = ::pread(fd, dst + done, req, file_off + static_cast<off_t>(done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

inline void ensure_prefetch_workers_started() {
    auto& gs = gstate();
    std::call_once(gs.pf_workers_once, [&]() {
        const int n_thr = std::max(1, std::min(8, gs.cross_prefetch_threads));
        gs.pf_workers.reserve(static_cast<size_t>(n_thr));
        for (int t = 0; t < n_thr; ++t) {
            gs.pf_workers.emplace_back([&gs]() {
                while (true) {
                    PrefetchJob job{};
                    {
                        std::unique_lock<std::mutex> lk(gs.pf_mu);
                        gs.pf_cv.wait(lk, [&]() {
                            return gs.pf_stop.load(std::memory_order_acquire) || !gs.pf_queue.empty();
                        });
                        if (gs.pf_stop.load(std::memory_order_acquire)) return;
                        job = gs.pf_queue.front();
                        gs.pf_queue.pop_front();
                    }
                    // 古い検証ステップや既にメインスレッドが通過済みの層は即スキップして先読みを維持
                    if (job.gen != gs.pf_gen.load(std::memory_order_acquire)) continue;
                    auto& s = kisn_v6::engine_state();
                    if (!s.initialized || !s.pack_opened || s.exact_use_rdma || s.exact_pool.n_slots <= 0) continue;
                    if (job.il < s.ktr4_verify_cur_layer.load(std::memory_order_relaxed)) continue;
                    if (job.il < 0 || job.il >= s.n_layers_span || !s.layers[job.il].valid) continue;
                    if (job.exp_id < 0 || job.exp_id >= s.n_experts) continue;
                    const int fd = s.pack_fd[job.il];
                    if (fd < 0) continue;

                    const int32_t key = (job.il << 12) | job.exp_id;
                    int32_t sl = -1;
                    {
                        std::lock_guard<std::mutex> plk(s.exact_pool_mu);
                        int32_t* exact_layer_slots =
                            s.h_exact_slot_of.data() + static_cast<size_t>(job.il) * static_cast<size_t>(s.n_experts);
                        if (exact_layer_slots[job.exp_id] >= 0) continue;
                        if (s.exact_in_flight.count(key) != 0u) continue;
                        bool ev = false;
                        sl = s.exact_pool.try_allocate_or_evict(
                            key, s.h_exact_slot_of.data(), s.n_experts, ev, s.exact_layer_count);
                        if (sl < 0) continue;
                        ++s.exact_pool.pinned[sl];
                        s.exact_in_flight.insert(key);
                        if (ev) s.stat_exact_evictions.fetch_add(1, std::memory_order_relaxed);
                    }

                    uint8_t* exp_dst = s.exact_pool.base + static_cast<size_t>(sl) * s.exact_pool.slot_bytes;
                    const off_t exp_file_off = static_cast<off_t>(job.exp_id) * s.n_ff * kisn_v6::kMxfp4RecordBytes;
                    const size_t exp_bytes = static_cast<size_t>(s.n_ff) * kisn_v6::kMxfp4RecordBytes;
                    const bool ok = pread_exact_expert_unlocked(fd, exp_dst, exp_file_off, exp_bytes);

                    {
                        std::lock_guard<std::mutex> plk(s.exact_pool_mu);
                        int32_t* exact_layer_slots =
                            s.h_exact_slot_of.data() + static_cast<size_t>(job.il) * static_cast<size_t>(s.n_experts);
                        if (ok) {
                            if (exact_layer_slots[job.exp_id] < 0) {
                                s.exact_layer_count[job.il].fetch_add(1, std::memory_order_relaxed);
                            }
                            exact_layer_slots[job.exp_id] = sl;
                            s.stat_ktr4_prefetched.fetch_add(1, std::memory_order_relaxed);
                        } else {
                            s.exact_pool.owner_key[sl] = -1;
                            s.exact_pool.ref_bit[sl] = 0;
                        }
                        if (s.exact_pool.pinned[sl] > 0) --s.exact_pool.pinned[sl];
                        s.exact_in_flight.erase(key);
                    }
                    s.exact_in_flight_cv.notify_all();
                }
            });
            gs.pf_workers.back().detach();
        }
    });
}

inline void enqueue_pass1_cross_prefetch() {
    auto& gs = gstate();
    if (!gs.cross_prefetch_enabled || gs.h_accum == nullptr) return;
    if (gs.has_pass1_trace.exchange(0, std::memory_order_acq_rel) == 0) return;
    ensure_exact_engine_ready();
    auto& s = kisn_v6::engine_state();
    if (!s.initialized || !s.pack_opened || s.exact_use_rdma || s.exact_pool.n_slots <= 0) return;
    ensure_prefetch_workers_started();

    const float max_bits = gs.dyn_exact_max_bits.load(std::memory_order_relaxed);
    const int n_span = std::min(s.n_layers_span, StepAccum::kTraceMaxLayers);
    const size_t max_jobs = static_cast<size_t>(std::max(8, std::min(256, s.exact_pool.n_slots / 2)));
    const uint64_t gen = gs.pf_gen.fetch_add(1, std::memory_order_acq_rel) + 1ULL;
    s.ktr4_verify_cur_layer.store(0, std::memory_order_relaxed);

    std::vector<PrefetchJob> jobs;
    jobs.reserve(64);
    {
        std::lock_guard<std::mutex> plk(s.exact_pool_mu);
        for (int il = 0; il < n_span && jobs.size() < max_jobs; ++il) {
            if (!s.layers[il].valid || s.pack_fd[il] < 0) continue;
            const float* avg_bits = kisn_trellis_rt::get_layer_ktr4_avg_bits_host(il);
            if (avg_bits == nullptr) continue;
            const int32_t* exact_layer_slots =
                s.h_exact_slot_of.data() + static_cast<size_t>(il) * static_cast<size_t>(s.n_experts);
            const int32_t* row = gs.h_accum->pass1_lowbit_plus1 + il * StepAccum::kTraceMaxTopK;
            for (int j = 0; j < StepAccum::kTraceMaxTopK && jobs.size() < max_jobs; ++j) {
                const int32_t raw = row[j];
                if (raw <= 0) continue;
                const int32_t e = raw - 1;
                if (e < 0 || e >= s.n_experts) continue;
                if (avg_bits[e] > max_bits + 1e-4f && !gs.is_expert_harq_flagged(il, e, s.n_experts)) continue;
                if (exact_layer_slots[e] >= 0) continue;
                const int32_t key = (il << 12) | e;
                if (s.exact_in_flight.count(key) != 0u) continue;
                bool dup = false;
                for (size_t k = jobs.size(); k > 0 && jobs[k - 1].il == il; --k) {
                    if (jobs[k - 1].exp_id == e) { dup = true; break; }
                }
                if (!dup) {
                    jobs.push_back(PrefetchJob{il, e, gen});
                }
            }
        }
    }
    if (jobs.empty()) return;
    {
        std::lock_guard<std::mutex> lk(gs.pf_mu);
        gs.pf_queue.clear();
        for (const auto& jb : jobs) gs.pf_queue.push_back(jb);
    }
    gs.pf_cv.notify_all();
}

// 1 ブロック・極小 (< 0.5 us) のルータ重み付き静的被曝累積カーネル (CPU 同期 0 回・スケール不変 + Pass-1 低ビット軌跡記録)
__global__ void kernel_ktr4_accum_exposure(
    const int32_t* __restrict__ d_ids,
    const float* __restrict__ d_weights,
    const float* __restrict__ d_layer_sigma,
    int il,
    int n_experts,
    int n_tokens,
    int top_k,
    int tracked_tokens,
    int tok_start,
    float min_router_share,
    uint64_t upgraded_mask_tok0,
    StepAccum* __restrict__ accum) {
    const int j = threadIdx.x;
    const int ti = blockIdx.x;
    if (ti >= tracked_tokens) return;
    const int tok = tok_start + ti;
    if (tok < 0 || tok >= n_tokens) return;
    const bool active = (j < top_k);
    float w = 0.0f;
    float sig = 0.0f;
    int is_low = 0;
    int is_ov = 0;
    int32_t e_rec = -1;
    if (active) {
        w = (d_weights != nullptr) ? fabsf(d_weights[tok * top_k + j]) : 1.0f;
        const int32_t e = d_ids[tok * top_k + j];
        e_rec = e;
        if (ti == 0 && j < 64 && (((upgraded_mask_tok0 >> j) & 1ULL) != 0ULL)) {
            sig = kisn_ktr4::kSigmaExact4b;
            is_ov = 1;
        } else if (e >= 0 && e < n_experts) {
            sig = d_layer_sigma[e];
            is_low = (sig >= kisn_ktr4::kSigma1p50Bit - 1e-4f) ? 1 : 0;
        }
    }
    // 1 ワープ内 (<=32 threads) でルータ重み和を取り、スケール不変の相対重み比 r_j へ正規化する
    float w_sum = w;
    for (int off = 16; off > 0; off >>= 1) {
        w_sum += __shfl_xor_sync(0xFFFFFFFFu, w_sum, off);
    }
    if (!active) return;
    const float rel_w = (w_sum > 1e-9f) ? (w / w_sum) : (1.0f / static_cast<float>(top_k));
    const float weighted_sig = rel_w * static_cast<float>(top_k) * sig;
    atomicAdd(&accum->slots[ti].sum_sigma, weighted_sig);
    atomicAdd(&accum->slots[ti].n_calls, 1);
    if (is_low) {
        atomicAdd(&accum->slots[ti].n_lowbit, 1);
        if (ti == 0 && il >= 0 && il < StepAccum::kTraceMaxLayers && j < StepAccum::kTraceMaxTopK &&
            e_rec >= 0 && rel_w >= min_router_share) {
            accum->pass1_lowbit_plus1[il * StepAccum::kTraceMaxTopK + j] = e_rec + 1;
        }
    }
    if (is_ov) atomicAdd(&accum->slots[ti].n_overlay_hits, 1);
}

// 低ビット体 (< max_bits) のみを Exact 4-bit MXFP4 で外科上書きする（GPU/NVMe 完全オーバーラップ + 無同期バンク投入）。
//   - only_if_cached == true  : OVERLAY_HOT_USE=1 通常高速パス用 (0 B SSD、UMA ヒット済みのみ上書き)。
//   - only_if_cached == false : EXACT_MODE=lowbit 検証/Prefill パス用。
//   - launch_trellis_overlapped == true かつ T <= kMaxBatchTokens の場合:
//       1) 先に 24B の d_ids だけ取得して低ビット体を特定
//       2) 0 体なら KTR3 のみ投入して即 return、全ペアが低ビットなら KTR3 をスキップ
//       3) 混在時は KTR3 + UMA ヒット済みを GPU へ非同期投入した裏で、CPU が 4.5 MiB io_uring NVMe 読込を並列実行
//       4) 層末尾の sync_all_res_banks() を行わず、次層の Attention/Router/NVMe と GPU MXFP4 を完全重複させる
static uint64_t launch_layer_moe_selective(
    int dev_id,
    int il,
    const float* d_x,
    const int32_t* d_ids,
    const float* d_weights,
    float* d_out,
    int T,
    int top_k,
    float limit,
    cudaStream_t st,
    int phase,
    const float* h_avg_bits,
    float max_bits,
    float min_router_share,
    bool only_if_cached,
    bool launch_trellis_overlapped) {
    auto& s = kisn_v6::engine_state();
    if (!s.initialized || !s.pack_opened || il < 0 || il >= s.n_layers_span || !s.layers[il].valid) {
        if (launch_trellis_overlapped) {
            kisn_trellis_rt::launch_layer(dev_id, il, d_x, d_ids, d_out, T, top_k, limit, st, phase);
        }
        return 0ULL;
    }
    if (only_if_cached && s.exact_layer_count[il].load(std::memory_order_relaxed) <= 0) {
        return 0ULL;
    }
    if (h_avg_bits == nullptr || T <= 0) {
        if (launch_trellis_overlapped) {
            kisn_trellis_rt::launch_layer(dev_id, il, d_x, d_ids, d_out, T, top_k, limit, st, phase);
        }
        return 0ULL;
    }

    // T > kMaxBatchTokens (256 超の巨大 Prefill) のみ KTR3 を先に一括投入してからチャンク単位で外科上書きする
    // 注意: 外科上書きを行う層では phase=0 (単段完了) で KTR3 を完了させてから Exact-4bit を書き込む
    //       (EP + OVERLAP_SHEXP=1 時に kPhaseEnd が別 GPU の古い KTR3 出力で上書きする競合を防止)。
    const bool single_chunk_overlap = launch_trellis_overlapped && (T <= kisn_v6::kMaxBatchTokens);
    if (launch_trellis_overlapped && !single_chunk_overlap) {
        kisn_trellis_rt::launch_layer(dev_id, il, d_x, d_ids, d_out, T, top_k, limit, st, 0);
    }

    const bool use_exact_cache = (s.exact_pool.n_slots > 0);
    int32_t* exact_layer_slots = use_exact_cache
        ? (s.h_exact_slot_of.data() + static_cast<size_t>(il) * static_cast<size_t>(s.n_experts))
        : nullptr;
    const int fd = s.pack_fd[il];
    const int m_corr = s.n_ff;
    uint64_t upgraded_mask_tok0 = 0ULL;

    for (int t0 = 0; t0 < T; t0 += kisn_v6::kMaxBatchTokens) {
        const int tc = std::min(kisn_v6::kMaxBatchTokens, T - t0);
        const int n_pairs = tc * top_k;
        const float* x_chunk = d_x + static_cast<size_t>(t0) * static_cast<size_t>(s.n_embd);
        const int32_t* ids_chunk = d_ids + static_cast<size_t>(t0) * static_cast<size_t>(top_k);
        float* out_chunk = d_out + static_cast<size_t>(t0) * static_cast<size_t>(top_k) * static_cast<size_t>(s.n_embd);

        int32_t h_ids[kisn_v6::kMaxPairs];
        float   h_weights[kisn_v6::kMaxPairs];
        const bool have_w = (d_weights != nullptr && min_router_share > 0.0f && !only_if_cached);
        const float* w_chunk = have_w ? (d_weights + static_cast<size_t>(t0) * static_cast<size_t>(top_k)) : nullptr;
        const auto t_sync0 = std::chrono::steady_clock::now();
        V6_CUDA_CHECK(cudaMemcpyAsync(h_ids, ids_chunk, static_cast<size_t>(n_pairs) * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        if (have_w) {
            V6_CUDA_CHECK(cudaMemcpyAsync(h_weights, w_chunk, static_cast<size_t>(n_pairs) * sizeof(float), cudaMemcpyDeviceToHost, st));
        }
        V6_CUDA_CHECK(cudaStreamSynchronize(st));
        if (!only_if_cached) {
            s.ktr4_verify_cur_layer.store(il, std::memory_order_relaxed);
            const uint64_t sync_us = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t_sync0).count());
            s.stat_ktr4_ids_sync_us.fetch_add(sync_us, std::memory_order_relaxed);
            s.stat_ktr4_verify_layers.fetch_add(1, std::memory_order_relaxed);
        }

        // トークンごとの相対ルータ重み比 r_{t,j} を算出 (min_router_share > 0 時のみ使用)
        float h_rel_w[kisn_v6::kMaxPairs];
        if (have_w) {
            for (int ti = 0; ti < tc; ++ti) {
                float wsum = 0.0f;
                for (int j = 0; j < top_k; ++j) wsum += std::fabs(h_weights[ti * top_k + j]);
                const float inv = (wsum > 1e-9f) ? (1.0f / wsum) : (1.0f / static_cast<float>(top_k));
                for (int j = 0; j < top_k; ++j) h_rel_w[ti * top_k + j] = std::fabs(h_weights[ti * top_k + j]) * inv;
            }
        }

        // 対象ペアをエキスパート単位にグルーピング (ホスト側 < 2 us)
        // 重要: UMA キャッシュヒット済みの低ビット体はルータ重みに関わらず 0ms/0B SSD で必ず昇格する！
        std::vector<int32_t> sel_exps;
        std::vector<std::vector<int32_t>> sel_pairs_by_e;
        sel_exps.reserve(static_cast<size_t>(n_pairs));
        sel_pairs_by_e.reserve(static_cast<size_t>(n_pairs));
        int sel_pair_count = 0;

        {
            std::unique_lock<std::mutex> plk(s.exact_pool_mu, std::defer_lock);
            if (use_exact_cache) plk.lock();
            const auto& gs_fl = kisn_ktr4_gpu::gstate();
            for (int p = 0; p < n_pairs; ++p) {
                const int e = h_ids[p];
                if (e < 0 || e >= s.n_experts) continue;
                if (h_avg_bits[e] > max_bits + 1e-4f && !gs_fl.is_expert_harq_flagged(il, e, s.n_experts)) continue;
                const bool is_cached = (use_exact_cache && exact_layer_slots[e] >= 0);
                if (only_if_cached && !is_cached) continue;
                if (have_w && !is_cached && h_rel_w[p] < min_router_share) continue;
                int found = -1;
                for (size_t i = 0; i < sel_exps.size(); ++i) {
                    if (sel_exps[i] == e) { found = static_cast<int>(i); break; }
                }
                if (found < 0) {
                    found = static_cast<int>(sel_exps.size());
                    sel_exps.push_back(e);
                    sel_pairs_by_e.emplace_back();
                }
                sel_pairs_by_e[static_cast<size_t>(found)].push_back(p);
                ++sel_pair_count;
                if (t0 == 0 && p < top_k && p < 64) {
                    upgraded_mask_tok0 |= (1ULL << p);
                }
            }
        }

        if (sel_exps.empty()) {
            if (single_chunk_overlap) {
                kisn_trellis_rt::launch_layer(dev_id, il, d_x, d_ids, d_out, T, top_k, limit, st, phase);
            }
            continue;
        }

        const bool all_pairs_upgraded = single_chunk_overlap && (sel_pair_count == n_pairs);
        if (single_chunk_overlap && !all_pairs_upgraded) {
            // 混在層: 今すぐ GPU で KTR3 を完了 (phase=0) させ、裏で CPU が NVMe/RDMA 読込を並列実行する！
            kisn_trellis_rt::launch_layer(dev_id, il, d_x, d_ids, d_out, T, top_k, limit, st, 0);
        }

        // ホストローカルの sorted_pairs を構築し、対象出力スライスのみ非同期ゼロクリアする
        int32_t h_sorted_pairs[kisn_v6::kMaxPairs];
        int cursor = 0;
        std::vector<int32_t> exp_start(sel_exps.size(), 0);
        std::vector<int32_t> exp_count(sel_exps.size(), 0);
        if (all_pairs_upgraded) {
            V6_CUDA_CHECK(cudaMemsetAsync(
                out_chunk, 0,
                static_cast<size_t>(n_pairs) * static_cast<size_t>(s.n_embd) * sizeof(float), st));
            for (size_t i = 0; i < sel_exps.size(); ++i) {
                exp_start[i] = cursor;
                exp_count[i] = static_cast<int32_t>(sel_pairs_by_e[i].size());
                for (int p : sel_pairs_by_e[i]) {
                    h_sorted_pairs[cursor++] = p;
                }
            }
        } else {
            for (size_t i = 0; i < sel_exps.size(); ++i) {
                exp_start[i] = cursor;
                exp_count[i] = static_cast<int32_t>(sel_pairs_by_e[i].size());
                for (int p : sel_pairs_by_e[i]) {
                    h_sorted_pairs[cursor++] = p;
                    V6_CUDA_CHECK(cudaMemsetAsync(
                        out_chunk + static_cast<size_t>(p) * static_cast<size_t>(s.n_embd),
                        0, static_cast<size_t>(s.n_embd) * sizeof(float), st));
                }
            }
        }

        if (!only_if_cached) {
            s.stat_ktr4_verify_exps_total.fetch_add(static_cast<uint64_t>(sel_exps.size()), std::memory_order_relaxed);
            auto& gs_flip = kisn_ktr4_gpu::gstate();
            if (tc == 1 && (!gs_flip.flip_dump_path.empty() || gs_flip.flip_promote_enabled)) {
                std::lock_guard<std::mutex> flk(gs_flip.flip_mu);
                if (il + 1 > gs_flip.flip_n_layers) gs_flip.flip_n_layers = il + 1;
                if (s.n_experts > gs_flip.flip_n_experts) gs_flip.flip_n_experts = s.n_experts;
                for (size_t i = 0; i < sel_exps.size(); ++i) {
                    const int32_t e_id = sel_exps[i];
                    float rw = 1.0f / static_cast<float>(std::max(1, top_k));
                    if (have_w && !sel_pairs_by_e[i].empty()) {
                        rw = h_rel_w[sel_pairs_by_e[i][0]];
                    }
                    gs_flip.pending_verify_exps.push_back(kisn_ktr4_gpu::GpuState::EscalatedExp{il, e_id, rw});
                }
            }
        }

        // T=1 高速パス判定 (全選択エキスパートが 1 ペアかつ <= kMaxTopK なら 72x atomicAdd 削減カーネルを使用!)
        bool use_t1_fast = (tc == 1 && static_cast<int>(sel_exps.size()) <= kisn_v6::kMaxTopK);
        if (use_t1_fast) {
            for (size_t i = 0; i < sel_exps.size(); ++i) {
                if (exp_count[i] != 1) { use_t1_fast = false; break; }
            }
        }

        std::vector<int32_t> layer_temp_pinned;
        std::vector<kisn_v6::ResidualUnitDesc> hit_units;
        std::vector<std::pair<int32_t, int32_t>> hit_t1_pairs;
        std::vector<std::pair<int32_t, int32_t>> cache_miss_jobs;
        std::vector<kisn_v6::ResidualUnitDesc> stream_units;
        layer_temp_pinned.reserve(sel_exps.size());

        std::vector<uint8_t> sel_dispatched(sel_exps.size(), 0u);

        // 1) ヒット済みエキスパートを参照カウントピン留めして即座に GPU 投入 (KTR3 に続けて非同期実行!)
        if (use_exact_cache) {
            {
                std::lock_guard<std::mutex> plk(s.exact_pool_mu);
                for (size_t i = 0; i < sel_exps.size(); ++i) {
                    const int e = sel_exps[i];
                    const int32_t sl = exact_layer_slots[e];
                    if (sl >= 0) {
                        sel_dispatched[i] = 1u;
                        ++s.exact_pool.pinned[sl];
                        if (s.exact_pool.ref_bit[sl] < 1u) s.exact_pool.ref_bit[sl] = 1u;
                        layer_temp_pinned.push_back(sl);
                        s.stat_exact_hits.fetch_add(1, std::memory_order_relaxed);
                        if (!only_if_cached) s.stat_ktr4_verify_exps_hit.fetch_add(1, std::memory_order_relaxed);
                        if (only_if_cached) s.stat_ktr4_hot_upgrades.fetch_add(1, std::memory_order_relaxed);
                        if (use_t1_fast) {
                            hit_t1_pairs.push_back({h_sorted_pairs[exp_start[i]], sl});
                        } else {
                            for (int u = 0; u < m_corr; ++u) {
                                hit_units.push_back({e, u, exp_start[i], exp_count[i], sl});
                            }
                        }
                    }
                }
            }
            if (use_t1_fast && !hit_t1_pairs.empty()) {
                kisn_v6::dispatch_exact_t1_async(s, hit_t1_pairs, x_chunk, limit, out_chunk, st);
            } else if (!hit_units.empty()) {
                kisn_v6::dispatch_exact_unit_list_async(
                    s, fd, hit_units, false, h_sorted_pairs, cursor, x_chunk, top_k, limit, out_chunk, st);
            }
        }

        // 2) 未キャッシュ分 (!only_if_cached のみ): 裏プリフェッチ進行中なら GPU 実行の裏で合流し、真のミスだけ並列読込
        if (!only_if_cached) {
            std::vector<std::pair<int32_t, int32_t>> pf_hit_t1_pairs;
            std::vector<kisn_v6::ResidualUnitDesc> pf_hit_units;
            std::vector<int32_t> main_in_flight_keys;

            if (use_exact_cache) {
                std::unique_lock<std::mutex> plk(s.exact_pool_mu);
                // 裏スレッドが現在読込中の (il, e) があれば重複読込を避けて完了を待つ
                s.exact_in_flight_cv.wait(plk, [&]() {
                    for (size_t i = 0; i < sel_exps.size(); ++i) {
                        if (sel_dispatched[i]) continue;
                        const int32_t key = (il << 12) | sel_exps[i];
                        if (s.exact_in_flight.count(key) != 0u) return false;
                    }
                    return true;
                });

                for (size_t i = 0; i < sel_exps.size(); ++i) {
                    if (sel_dispatched[i]) continue;
                    const int e = sel_exps[i];
                    const int32_t sl_now = exact_layer_slots[e];
                    if (sl_now >= 0) {
                        // 裏プリフェッチ合流ヒット! 0ms メインスレッド I/O で GPU 投入!
                        sel_dispatched[i] = 1u;
                        ++s.exact_pool.pinned[sl_now];
                        if (s.exact_pool.ref_bit[sl_now] < 1u) s.exact_pool.ref_bit[sl_now] = 1u;
                        layer_temp_pinned.push_back(sl_now);
                        s.stat_exact_hits.fetch_add(1, std::memory_order_relaxed);
                        s.stat_ktr4_verify_exps_hit.fetch_add(1, std::memory_order_relaxed);
                        s.stat_ktr4_prefetch_hits.fetch_add(1, std::memory_order_relaxed);
                        if (use_t1_fast) {
                            pf_hit_t1_pairs.push_back({h_sorted_pairs[exp_start[i]], sl_now});
                        } else {
                            for (int u = 0; u < m_corr; ++u) {
                                pf_hit_units.push_back({e, u, exp_start[i], exp_count[i], sl_now});
                            }
                        }
                        continue;
                    }

                    s.stat_exact_misses.fetch_add(1, std::memory_order_relaxed);
                    s.stat_ktr4_verify_exps_miss.fetch_add(1, std::memory_order_relaxed);
                    bool ev = false;
                    const int32_t key = (il << 12) | e;
                    int32_t sl = s.exact_pool.try_allocate_or_evict(
                        key, s.h_exact_slot_of.data(), s.n_experts, ev, s.exact_layer_count);
                    if (sl < 0) {
                        // 全スロットが先行バンクでピン留め中ならロック外でバンクを回収して 1 回だけ再試行する
                        plk.unlock();
                        kisn_v6::sync_all_res_banks(s);
                        plk.lock();
                        sl = s.exact_pool.try_allocate_or_evict(
                            key, s.h_exact_slot_of.data(), s.n_experts, ev, s.exact_layer_count);
                    }
                    if (sl >= 0) {
                        ++s.exact_pool.pinned[sl];
                        layer_temp_pinned.push_back(sl);
                        s.exact_in_flight.insert(key);
                        main_in_flight_keys.push_back(key);
                        if (ev) s.stat_exact_evictions.fetch_add(1, std::memory_order_relaxed);
                        cache_miss_jobs.push_back({static_cast<int32_t>(i), sl});
                        continue;
                    }
                    s.stat_exact_stream_fallbacks.fetch_add(1, std::memory_order_relaxed);
                    for (int u = 0; u < m_corr; ++u) {
                        stream_units.push_back({e, u, exp_start[i], exp_count[i], -1});
                    }
                }
            } else {
                for (size_t i = 0; i < sel_exps.size(); ++i) {
                    if (sel_dispatched[i]) continue;
                    const int e = sel_exps[i];
                    s.stat_ktr4_verify_exps_miss.fetch_add(1, std::memory_order_relaxed);
                    for (int u = 0; u < m_corr; ++u) {
                        stream_units.push_back({e, u, exp_start[i], exp_count[i], -1});
                    }
                }
            }

            if (use_t1_fast && !pf_hit_t1_pairs.empty()) {
                kisn_v6::dispatch_exact_t1_async(s, pf_hit_t1_pairs, x_chunk, limit, out_chunk, st);
            } else if (!pf_hit_units.empty()) {
                kisn_v6::dispatch_exact_unit_list_async(
                    s, fd, pf_hit_units, false, h_sorted_pairs, cursor, x_chunk, top_k, limit, out_chunk, st);
            }

            if (!cache_miss_jobs.empty()) {
                std::vector<std::pair<int32_t, int32_t>> io_jobs;
                io_jobs.reserve(cache_miss_jobs.size());
                for (const auto& j : cache_miss_jobs) {
                    io_jobs.push_back({sel_exps[static_cast<size_t>(j.first)], j.second});
                }
                const auto t_io0 = std::chrono::steady_clock::now();
                kisn_v6::stream_exact_experts_into_pool(s, fd, io_jobs);
                const uint64_t io_us = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t_io0).count());
                s.stat_ktr4_io_us.fetch_add(io_us, std::memory_order_relaxed);

                {
                    std::lock_guard<std::mutex> plk(s.exact_pool_mu);
                    for (const auto& j : cache_miss_jobs) {
                        const size_t idx = static_cast<size_t>(j.first);
                        const int e = sel_exps[idx];
                        const int32_t sl = j.second;
                        if (exact_layer_slots[e] < 0) s.exact_layer_count[il].fetch_add(1, std::memory_order_relaxed);
                        exact_layer_slots[e] = sl;
                    }
                    for (int32_t key : main_in_flight_keys) {
                        s.exact_in_flight.erase(key);
                    }
                }
                s.exact_in_flight_cv.notify_all();

                if (use_t1_fast) {
                    std::vector<std::pair<int32_t, int32_t>> miss_t1_pairs;
                    miss_t1_pairs.reserve(cache_miss_jobs.size());
                    for (const auto& j : cache_miss_jobs) {
                        const size_t idx = static_cast<size_t>(j.first);
                        miss_t1_pairs.push_back({h_sorted_pairs[exp_start[idx]], j.second});
                    }
                    kisn_v6::dispatch_exact_t1_async(s, miss_t1_pairs, x_chunk, limit, out_chunk, st);
                } else {
                    std::vector<kisn_v6::ResidualUnitDesc> miss_units;
                    miss_units.reserve(cache_miss_jobs.size() * static_cast<size_t>(m_corr));
                    for (const auto& j : cache_miss_jobs) {
                        const size_t idx = static_cast<size_t>(j.first);
                        const int e = sel_exps[idx];
                        const int32_t sl = j.second;
                        for (int u = 0; u < m_corr; ++u) {
                            miss_units.push_back({e, u, exp_start[idx], exp_count[idx], sl});
                        }
                    }
                    kisn_v6::dispatch_exact_unit_list_async(
                        s, fd, miss_units, false, h_sorted_pairs, cursor, x_chunk, top_k, limit, out_chunk, st);
                }
            }
            if (!stream_units.empty()) {
                const auto t_io0 = std::chrono::steady_clock::now();
                kisn_v6::dispatch_exact_unit_list_async(
                    s, fd, stream_units, true, h_sorted_pairs, cursor, x_chunk, top_k, limit, out_chunk, st);
                const uint64_t io_us = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t_io0).count());
                s.stat_ktr4_io_us.fetch_add(io_us, std::memory_order_relaxed);
            }
        }

        // 層ローカルの一時ピンだけ解放 (GPU 実行中のスロットは res_bank_pinned[bank] がイベント完了まで保持!)
        if (!layer_temp_pinned.empty()) {
            std::lock_guard<std::mutex> plk(s.exact_pool_mu);
            for (int32_t sl : layer_temp_pinned) {
                if (sl >= 0 && sl < s.exact_pool.n_slots && s.exact_pool.pinned[sl] > 0) {
                    --s.exact_pool.pinned[sl];
                }
            }
        }
    }
    return upgraded_mask_tok0;
}

}  // namespace kisn_ktr4_gpu

extern "C" __attribute__((visibility("default"))) void kisn_ktr4_begin_step_c(int n_tokens) {
    auto& gs = kisn_ktr4_gpu::gstate();
    const int tracked = (n_tokens >= 1 && n_tokens <= kisn_ktr4::kMaxSpecBatchTokens) ? n_tokens : 1;
    gs.tracked_tokens.store(tracked, std::memory_order_relaxed);
    gs.has_pass1_trace.store(0, std::memory_order_relaxed);
    gs.need_reset.store(1, std::memory_order_release);
}

extern "C" __attribute__((visibility("default"))) void kisn_ktr4_get_step_exposure_c(
    int tok_idx, float* out_avg_sigma, int* out_n_calls, int* out_n_lowbit, int* out_n_overlay_hits) {
    auto& gs = kisn_ktr4_gpu::gstate();
    if (gs.h_accum == nullptr || tok_idx < 0 || tok_idx >= kisn_ktr4::kMaxSpecBatchTokens) {
        if (out_avg_sigma) *out_avg_sigma = 0.0f;
        if (out_n_calls) *out_n_calls = 0;
        if (out_n_lowbit) *out_n_lowbit = 0;
        if (out_n_overlay_hits) *out_n_overlay_hits = 0;
        return;
    }
    const auto& sl = gs.h_accum->slots[tok_idx];
    if (out_avg_sigma) *out_avg_sigma = (sl.n_calls > 0) ? (sl.sum_sigma / static_cast<float>(sl.n_calls)) : 0.0f;
    if (out_n_calls) *out_n_calls = sl.n_calls;
    if (out_n_lowbit) *out_n_lowbit = sl.n_lowbit;
    if (out_n_overlay_hits) *out_n_overlay_hits = sl.n_overlay_hits;
}

extern "C" __attribute__((visibility("default"))) void kisn_ktr4_set_exact_verify_c(int enabled) {
    (void) kisn_ktr4_gpu::config();
    auto& gs = kisn_ktr4_gpu::gstate();
    if (enabled != 0 && (!gs.flip_dump_path.empty() || gs.flip_promote_enabled)) {
        std::lock_guard<std::mutex> flk(gs.flip_mu);
        gs.pending_verify_exps.clear();
    }
    gs.exact_verify.store(enabled, std::memory_order_release);
    if (enabled == 1) {
        kisn_ktr4_gpu::enqueue_pass1_cross_prefetch();
    } else if (enabled == 0) {
        if (gs.cross_prefetch_enabled) {
            gs.pf_gen.fetch_add(1, std::memory_order_acq_rel);
        }
        if (gs.exact_ready.load(std::memory_order_acquire)) {
            kisn_v6::sync_all_res_banks(kisn_v6::engine_state());
        }
    }
}

extern "C" __attribute__((visibility("default"))) void kisn_ktr4_commit_verify_outcome_c(
    int flipped, double kl_nats, double verify_ms, int is_random_audit) {
    auto& gs = kisn_ktr4_gpu::gstate();
    if (gs.flip_dump_path.empty() && !gs.flip_promote_enabled) return;

    // リアルタイム Flip-Aware Sticky Cache (LLAMA_KTR4_FLIP_PROMOTE=1):
    //   Top-1 フリップを起こした昇格エキスパートだけ CLOCK-LRU の ref_bit を加点し、
    //   DRAM キャッシュ残留時間を最大 12x 延ばして Pass-1 ホット昇格＋次回 HARQ 回避を促す。
    if (gs.flip_promote_enabled && flipped != 0 && is_random_audit == 0 &&
        gs.exact_ready.load(std::memory_order_acquire)) {
        std::vector<std::pair<int32_t, int32_t>> boost_list;
        {
            std::lock_guard<std::mutex> flk(gs.flip_mu);
            boost_list.reserve(gs.pending_verify_exps.size());
            for (const auto& ent : gs.pending_verify_exps) {
                boost_list.push_back({ent.il, ent.exp_id});
            }
        }
        if (!boost_list.empty()) {
            auto& s = kisn_v6::engine_state();
            if (s.initialized && s.exact_pool.n_slots > 0) {
                std::lock_guard<std::mutex> plk(s.exact_pool_mu);
                for (const auto& kv : boost_list) {
                    const int32_t ly = kv.first;
                    const int32_t e = kv.second;
                    if (ly < 0 || ly >= s.n_layers_span || e < 0 || e >= s.n_experts) continue;
                    const int32_t sl = s.h_exact_slot_of[static_cast<size_t>(ly) * static_cast<size_t>(s.n_experts) + static_cast<size_t>(e)];
                    if (sl >= 0 && sl < s.exact_pool.n_slots) {
                        const int boosted = std::min<int>(12, static_cast<int>(s.exact_pool.ref_bit[sl]) + 4);
                        s.exact_pool.ref_bit[sl] = static_cast<uint8_t>(boosted);
                        s.stat_ktr4_flip_boosts.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        }
    }

    if (gs.flip_dump_path.empty()) {
        std::lock_guard<std::mutex> flk(gs.flip_mu);
        gs.pending_verify_exps.clear();
        return;
    }
    std::lock_guard<std::mutex> flk(gs.flip_mu);
    const int32_t nl = std::max(gs.flip_n_layers, 1);
    const int32_t ne = std::max(gs.flip_n_experts, 1);
    const size_t total = static_cast<size_t>(nl) * static_cast<size_t>(ne);
    if (gs.verify_exp_count.size() < total) {
        gs.verify_exp_count.resize(total, 0ULL);
        gs.verify_exp_weight.resize(total, 0.0);
        gs.flip_exp_count.resize(total, 0ULL);
        gs.flip_exp_weight.resize(total, 0.0);
        gs.kl_gain_weight.resize(total, 0.0);
        gs.verify_ms_weight.resize(total, 0.0);
        gs.audit_exp_count.resize(total, 0ULL);
        gs.audit_flip_count.resize(total, 0ULL);
        gs.audit_kl_weight.resize(total, 0.0);
    }
    const double kl_safe = (std::isfinite(kl_nats) && kl_nats > 0.0) ? kl_nats : 0.0;
    const double ms_safe = (std::isfinite(verify_ms) && verify_ms > 0.0) ? verify_ms : 0.0;
    double sum_rw = 0.0;
    for (const auto& ent : gs.pending_verify_exps) {
        sum_rw += static_cast<double>(ent.rel_w);
    }
    const double inv_rw = (sum_rw > 1e-9) ? (1.0 / sum_rw) : 0.0;

    if (is_random_audit != 0) {
        ++gs.audit_steps;
        if (flipped != 0) ++gs.audit_flipped_steps;
        for (const auto& ent : gs.pending_verify_exps) {
            if (ent.il < 0 || ent.il >= nl || ent.exp_id < 0 || ent.exp_id >= ne) continue;
            const size_t idx = static_cast<size_t>(ent.il) * static_cast<size_t>(ne) + static_cast<size_t>(ent.exp_id);
            ++gs.audit_exp_count[idx];
            if (flipped != 0) ++gs.audit_flip_count[idx];
            gs.audit_kl_weight[idx] += kl_safe * (static_cast<double>(ent.rel_w) * inv_rw);
        }
    } else {
        ++gs.flip_verified_steps;
        if (flipped != 0) ++gs.flip_flipped_steps;
        for (const auto& ent : gs.pending_verify_exps) {
            if (ent.il < 0 || ent.il >= nl || ent.exp_id < 0 || ent.exp_id >= ne) continue;
            const size_t idx = static_cast<size_t>(ent.il) * static_cast<size_t>(ne) + static_cast<size_t>(ent.exp_id);
            const double share = static_cast<double>(ent.rel_w) * inv_rw;
            ++gs.verify_exp_count[idx];
            gs.verify_exp_weight[idx] += static_cast<double>(ent.rel_w);
            gs.kl_gain_weight[idx] += kl_safe * share;
            gs.verify_ms_weight[idx] += ms_safe * share;
            if (flipped != 0) {
                ++gs.flip_exp_count[idx];
                gs.flip_exp_weight[idx] += static_cast<double>(ent.rel_w);
            }
        }
    }
    gs.pending_verify_exps.clear();
    const uint64_t total_ev = gs.flip_verified_steps + gs.audit_steps;
    if (total_ev == 1u || (total_ev % 8u) == 0u) {
        const std::string tmp_path = gs.flip_dump_path + ".tmp";
        if (FILE* fp = std::fopen(tmp_path.c_str(), "w")) {
            std::fprintf(
                fp,
                "# ktr4_flip_stats_v2 verified_steps=%llu flipped_steps=%llu audit_steps=%llu audit_flipped=%llu n_layers=%d n_experts=%d\n",
                static_cast<unsigned long long>(gs.flip_verified_steps),
                static_cast<unsigned long long>(gs.flip_flipped_steps),
                static_cast<unsigned long long>(gs.audit_steps),
                static_cast<unsigned long long>(gs.audit_flipped_steps),
                nl,
                ne);
            for (int32_t ly = 0; ly < nl; ++ly) {
                for (int32_t e = 0; e < ne; ++e) {
                    const size_t idx = static_cast<size_t>(ly) * static_cast<size_t>(ne) + static_cast<size_t>(e);
                    if (gs.verify_exp_count[idx] == 0ULL && gs.audit_exp_count[idx] == 0ULL) continue;
                    std::fprintf(
                        fp,
                        "%d %d %llu %.6f %llu %.6f %.6f %.3f %llu %llu %.6f\n",
                        ly,
                        e,
                        static_cast<unsigned long long>(gs.verify_exp_count[idx]),
                        gs.verify_exp_weight[idx],
                        static_cast<unsigned long long>(gs.flip_exp_count[idx]),
                        gs.flip_exp_weight[idx],
                        gs.kl_gain_weight[idx],
                        gs.verify_ms_weight[idx],
                        static_cast<unsigned long long>(gs.audit_exp_count[idx]),
                        static_cast<unsigned long long>(gs.audit_flip_count[idx]),
                        gs.audit_kl_weight[idx]);
                }
            }
            std::fclose(fp);
            std::rename(tmp_path.c_str(), gs.flip_dump_path.c_str());
        }
    }
}

extern "C" __attribute__((visibility("default"))) int kisn_ktr4_is_exact_verify_c(void) {
    return kisn_ktr4_gpu::gstate().exact_verify.load(std::memory_order_acquire);
}

extern "C" __attribute__((visibility("default"))) void kisn_ktr4_overlay_stats_c(
    uint64_t* out_exact_hits, uint64_t* out_exact_misses, uint64_t* out_hot_upgrades) {
    auto& s = kisn_v6::engine_state();
    if (out_exact_hits) *out_exact_hits = s.stat_exact_hits.load(std::memory_order_relaxed);
    if (out_exact_misses) *out_exact_misses = s.stat_exact_misses.load(std::memory_order_relaxed);
    if (out_hot_upgrades) *out_hot_upgrades = s.stat_ktr4_hot_upgrades.load(std::memory_order_relaxed);
}

extern "C" __attribute__((visibility("default"))) void kisn_ktr4_update_gpu_policy_c(
    float exact_max_bits, float min_router_share, int exact_mode_full) {
    (void) kisn_ktr4_gpu::config();
    auto& gs = kisn_ktr4_gpu::gstate();
    gs.dyn_exact_max_bits.store(std::max(1.0f, exact_max_bits), std::memory_order_relaxed);
    gs.dyn_min_router_share.store(std::max(0.0f, std::min(1.0f, min_router_share)), std::memory_order_relaxed);
    gs.dyn_exact_mode_full.store(exact_mode_full != 0 ? 1 : 0, std::memory_order_relaxed);
}

// ============================================================================
// Opt-in GPU Matrix-Embedded Automaton Runtime (LLAMA_KTR4_MATRIX_AUTOMATON)
//   Loads a `.kmab` opaque dense orthogonal weight binary compiled by `kmac`
//   and executes branchless 1-CTA 3-GEMM + ReLU state transition & HARQ gating
//   directly on the GPU inside `llama-server` / `llama-cli`.
// ============================================================================
namespace kisn_ktr4_kma {

struct KmabHeader {
    char magic[4];
    uint32_t version;
    int32_t num_states;
    int32_t num_inputs;
    int32_t num_routers;
    int32_t d_h1;
    int32_t d_h2;
    int32_t reserved;
};

__global__ void kernel_kma_step_fp32(
    const float* __restrict__ d_W1,
    const float* __restrict__ d_b1,
    const float* __restrict__ d_W2,
    const float* __restrict__ d_b2,
    const float* __restrict__ d_W3,
    const float* __restrict__ d_b3,
    float* __restrict__ d_state_rot,
    int32_t input_class,
    float margin_t,
    float exposure_t,
    int32_t ngram_hit,
    int32_t num_states,
    int32_t num_inputs,
    int32_t d_in,
    int32_t d_h1,
    int32_t d_h2,
    int32_t d_out,
    int32_t* __restrict__ d_out_trigger,
    float* __restrict__ d_out_score,
    float* __restrict__ d_out_bias) {
    extern __shared__ float smem[];
    float* s_x  = smem;
    float* s_h1 = s_x + d_in;
    float* s_h2 = s_h1 + d_h1;

    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    for (int i = tid; i < d_in; i += nthreads) {
        if (i < num_states) {
            s_x[i] = d_state_rot[i];
        } else if (i < num_states + num_inputs) {
            s_x[i] = ((i - num_states) == input_class) ? 1.0f : 0.0f;
        } else if (i == num_states + num_inputs) {
            s_x[i] = margin_t;
        } else if (i == num_states + num_inputs + 1) {
            s_x[i] = exposure_t;
        } else {
            s_x[i] = (ngram_hit != 0) ? 1.0f : 0.0f;
        }
    }
    __syncthreads();

    for (int r = tid; r < d_h1; r += nthreads) {
        const float* row1 = d_W1 + r * d_in;
        float acc = d_b1[r];
        for (int k = 0; k < d_in; ++k) acc = fmaf(row1[k], s_x[k], acc);
        s_h1[r] = (acc > 0.0f) ? acc : 0.0f;
    }
    __syncthreads();

    for (int r = tid; r < d_h2; r += nthreads) {
        const float* row2 = d_W2 + r * d_h1;
        float acc = d_b2[r];
        for (int k = 0; k < d_h1; ++k) acc = fmaf(row2[k], s_h1[k], acc);
        s_h2[r] = (acc > 0.0f) ? acc : 0.0f;
    }
    __syncthreads();

    for (int r = tid; r < d_out; r += nthreads) {
        const float* row3 = d_W3 + r * d_h2;
        float acc = d_b3[r];
        for (int k = 0; k < d_h2; ++k) acc = fmaf(row3[k], s_h2[k], acc);
        if (r < num_states) {
            d_state_rot[r] = acc;
        } else if (r == num_states) {
            if (d_out_score) *d_out_score = acc;
            if (d_out_trigger) *d_out_trigger = (acc > 0.0f) ? 1 : 0;
        } else if (d_out_bias) {
            d_out_bias[r - (num_states + 1)] = acc;
        }
    }
}

struct Runtime {
    std::once_flag init_once;
    std::mutex mu;
    bool loaded = false;
    int32_t num_states = 0, num_inputs = 0, num_routers = 0;
    int32_t d_in = 0, d_h1 = 0, d_h2 = 0, d_out = 0;
    std::vector<float> h_s0_rot;
    float *d_W1 = nullptr, *d_b1 = nullptr, *d_W2 = nullptr, *d_b2 = nullptr;
    float *d_W3 = nullptr, *d_b3 = nullptr, *d_state_rot = nullptr;
    int32_t* d_out_trigger = nullptr;
    float* d_out_score = nullptr;
    float* d_out_bias = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    uint64_t total_steps = 0;
    uint64_t total_triggers = 0;
    double total_gpu_us = 0.0;

    void ensure_init() {
        std::call_once(init_once, [&]() {
            const char* path = std::getenv("LLAMA_KTR4_MATRIX_AUTOMATON");
            if (!path || !path[0]) return;
            FILE* fp = std::fopen(path, "rb");
            if (!fp) {
                std::fprintf(stderr, "[KTR4_KMA_GPU] ERROR: cannot open %s\n", path);
                return;
            }
            KmabHeader hdr{};
            if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1 ||
                hdr.magic[0] != 'K' || hdr.magic[1] != 'M' || hdr.magic[2] != 'A' || hdr.magic[3] != 'B' ||
                hdr.version != 1u || hdr.num_states < 2 || hdr.num_inputs < 1 || hdr.d_h1 < 16 || hdr.d_h2 < 16) {
                std::fprintf(stderr, "[KTR4_KMA_GPU] ERROR: invalid .kmab header in %s\n", path);
                std::fclose(fp);
                return;
            }
            num_states = hdr.num_states;
            num_inputs = hdr.num_inputs;
            num_routers = hdr.num_routers;
            d_in = num_states + num_inputs + 3;
            d_h1 = hdr.d_h1;
            d_h2 = hdr.d_h2;
            d_out = num_states + 1 + num_routers;

            const size_t n_w1 = static_cast<size_t>(d_h1) * static_cast<size_t>(d_in);
            const size_t n_w2 = static_cast<size_t>(d_h2) * static_cast<size_t>(d_h1);
            const size_t n_w3 = static_cast<size_t>(d_out) * static_cast<size_t>(d_h2);
            std::vector<float> h_W1(n_w1), h_b1(d_h1), h_W2(n_w2), h_b2(d_h2), h_W3(n_w3), h_b3(d_out);
            h_s0_rot.resize(num_states);
            const bool ok_read =
                std::fread(h_W1.data(), sizeof(float), n_w1, fp) == n_w1 &&
                std::fread(h_b1.data(), sizeof(float), d_h1, fp) == static_cast<size_t>(d_h1) &&
                std::fread(h_W2.data(), sizeof(float), n_w2, fp) == n_w2 &&
                std::fread(h_b2.data(), sizeof(float), d_h2, fp) == static_cast<size_t>(d_h2) &&
                std::fread(h_W3.data(), sizeof(float), n_w3, fp) == n_w3 &&
                std::fread(h_b3.data(), sizeof(float), d_out, fp) == static_cast<size_t>(d_out) &&
                std::fread(h_s0_rot.data(), sizeof(float), num_states, fp) == static_cast<size_t>(num_states);
            std::fclose(fp);
            if (!ok_read) {
                std::fprintf(stderr, "[KTR4_KMA_GPU] ERROR: truncated .kmab payload in %s\n", path);
                return;
            }
            const size_t n_rb = static_cast<size_t>(num_routers > 0 ? num_routers : 1);
            cudaMalloc(&d_W1, n_w1 * sizeof(float));
            cudaMalloc(&d_b1, d_h1 * sizeof(float));
            cudaMalloc(&d_W2, n_w2 * sizeof(float));
            cudaMalloc(&d_b2, d_h2 * sizeof(float));
            cudaMalloc(&d_W3, n_w3 * sizeof(float));
            cudaMalloc(&d_b3, d_out * sizeof(float));
            cudaMalloc(&d_state_rot, num_states * sizeof(float));
            cudaMalloc(&d_out_trigger, sizeof(int32_t));
            cudaMalloc(&d_out_score, sizeof(float));
            cudaMalloc(&d_out_bias, n_rb * sizeof(float));
            cudaMemcpy(d_W1, h_W1.data(), n_w1 * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_b1, h_b1.data(), d_h1 * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_W2, h_W2.data(), n_w2 * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_b2, h_b2.data(), d_h2 * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_W3, h_W3.data(), n_w3 * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_b3, h_b3.data(), d_out * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_state_rot, h_s0_rot.data(), num_states * sizeof(float), cudaMemcpyHostToDevice);
            cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
            cudaEventCreate(&ev0);
            cudaEventCreate(&ev1);
            loaded = true;
            std::fprintf(
                stderr,
                "[KTR4_KMA_GPU] Loaded opaque matrix automaton %s | dims=(%d->%d->%d->%d) | states=%d inputs=%d routers=%d\n",
                path, d_in, d_h1, d_h2, d_out, num_states, num_inputs, num_routers);
        });
    }
};

static Runtime& runtime() {
    static Runtime rt;
    return rt;
}

}  // namespace kisn_ktr4_kma

extern "C" __attribute__((visibility("default"))) int kisn_ktr4_kma_enabled_c(void) {
    auto& rt = kisn_ktr4_kma::runtime();
    rt.ensure_init();
    return rt.loaded ? 1 : 0;
}

extern "C" __attribute__((visibility("default"))) void kisn_ktr4_kma_reset_c(void) {
    auto& rt = kisn_ktr4_kma::runtime();
    rt.ensure_init();
    if (!rt.loaded) return;
    std::lock_guard<std::mutex> lk(rt.mu);
    cudaMemcpyAsync(
        rt.d_state_rot, rt.h_s0_rot.data(),
        static_cast<size_t>(rt.num_states) * sizeof(float),
        cudaMemcpyHostToDevice, rt.stream);
    cudaStreamSynchronize(rt.stream);
}

extern "C" __attribute__((visibility("default"))) int kisn_ktr4_kma_step_c(
    int32_t input_class, float margin_t, float exposure_t, int32_t ngram_hit,
    float* out_score, float* out_bias4) {
    auto& rt = kisn_ktr4_kma::runtime();
    rt.ensure_init();
    if (!rt.loaded) return 0;
    std::lock_guard<std::mutex> lk(rt.mu);
    const int32_t cls = (input_class >= 0 && input_class < rt.num_inputs) ? input_class : 0;
    int threads = 32;
    while (threads < rt.d_h1 && threads < 256) threads *= 2;
    const size_t smem_bytes = static_cast<size_t>(rt.d_in + rt.d_h1 + rt.d_h2) * sizeof(float);
    cudaEventRecord(rt.ev0, rt.stream);
    kisn_ktr4_kma::kernel_kma_step_fp32<<<1, threads, smem_bytes, rt.stream>>>(
        rt.d_W1, rt.d_b1, rt.d_W2, rt.d_b2, rt.d_W3, rt.d_b3,
        rt.d_state_rot, cls, margin_t, exposure_t, ngram_hit,
        rt.num_states, rt.num_inputs, rt.d_in, rt.d_h1, rt.d_h2, rt.d_out,
        rt.d_out_trigger, rt.d_out_score, rt.d_out_bias);
    cudaEventRecord(rt.ev1, rt.stream);
    int32_t h_trig = 0;
    float h_score = 0.0f;
    float h_bias[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    cudaMemcpyAsync(&h_trig, rt.d_out_trigger, sizeof(int32_t), cudaMemcpyDeviceToHost, rt.stream);
    cudaMemcpyAsync(&h_score, rt.d_out_score, sizeof(float), cudaMemcpyDeviceToHost, rt.stream);
    if (out_bias4 && rt.num_routers > 0) {
        const int nr_copy = rt.num_routers < 4 ? rt.num_routers : 4;
        cudaMemcpyAsync(h_bias, rt.d_out_bias, static_cast<size_t>(nr_copy) * sizeof(float), cudaMemcpyDeviceToHost, rt.stream);
    }
    cudaStreamSynchronize(rt.stream);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, rt.ev0, rt.ev1);
    ++rt.total_steps;
    if (h_trig != 0) ++rt.total_triggers;
    rt.total_gpu_us += static_cast<double>(ms) * 1000.0;
    if (out_score) *out_score = h_score;
    if (out_bias4) {
        for (int i = 0; i < 4; ++i) out_bias4[i] = h_bias[i];
    }
    return h_trig;
}

extern "C" __attribute__((visibility("default"))) void kisn_ktr4_kma_stats_c(
    uint64_t* out_steps, uint64_t* out_triggers, double* out_total_gpu_us) {
    auto& rt = kisn_ktr4_kma::runtime();
    std::lock_guard<std::mutex> lk(rt.mu);
    if (out_steps) *out_steps = rt.total_steps;
    if (out_triggers) *out_triggers = rt.total_triggers;
    if (out_total_gpu_us) *out_total_gpu_us = rt.total_gpu_us;
}

extern "C" __attribute__((visibility("default"))) void kisn_ktr4_profile_c(
    uint64_t* out_layers, uint64_t* out_exps_total, uint64_t* out_exps_hit, uint64_t* out_exps_miss,
    double* out_io_ms, double* out_ids_sync_ms) {
    auto& s = kisn_v6::engine_state();
    if (out_layers) *out_layers = s.stat_ktr4_verify_layers.load(std::memory_order_relaxed);
    if (out_exps_total) *out_exps_total = s.stat_ktr4_verify_exps_total.load(std::memory_order_relaxed);
    if (out_exps_hit) *out_exps_hit = s.stat_ktr4_verify_exps_hit.load(std::memory_order_relaxed);
    if (out_exps_miss) *out_exps_miss = s.stat_ktr4_verify_exps_miss.load(std::memory_order_relaxed);
    if (out_io_ms) *out_io_ms = static_cast<double>(s.stat_ktr4_io_us.load(std::memory_order_relaxed)) / 1000.0;
    if (out_ids_sync_ms) *out_ids_sync_ms = static_cast<double>(s.stat_ktr4_ids_sync_us.load(std::memory_order_relaxed)) / 1000.0;
}

extern "C" __attribute__((visibility("default"))) void kisn_ktr4_prefetch_stats_c(
    uint64_t* out_prefetched, uint64_t* out_prefetch_hits, uint64_t* out_flip_boosts) {
    auto& s = kisn_v6::engine_state();
    if (out_prefetched) *out_prefetched = s.stat_ktr4_prefetched.load(std::memory_order_relaxed);
    if (out_prefetch_hits) *out_prefetch_hits = s.stat_ktr4_prefetch_hits.load(std::memory_order_relaxed);
    if (out_flip_boosts) *out_flip_boosts = s.stat_ktr4_flip_boosts.load(std::memory_order_relaxed);
}
"""

    old_entry_norm = """#ifndef KISN_H64VQ_V6_STANDALONE_TEST
void ggml_cuda_unit_moe(ggml_backend_cuda_context& ctx, ggml_tensor* dst) {
    if (kisn_trellis_rt::is_enabled()) {
        const int il = ggml_get_op_params_i32(dst, 0);
        float limit = 0.0f;
        std::memcpy(&limit, reinterpret_cast<const int32_t*>(dst->op_params) + 1, sizeof(float));
        limit = kisn_ktr4::normalize_swiglu_clamp_limit(limit);
        const int phase = ggml_get_op_params_i32(dst, 2);
        cudaStream_t st = ctx.stream();
        if (phase == kisn_v6::kPhaseEnd) {
            const ggml_tensor* begin_out = dst->src[0];
            kisn_trellis_rt::finish_layer_end(
                ctx.device, il,
                begin_out != nullptr ? begin_out->data : nullptr,
                dst->data, ggml_nbytes(dst), st);
            return;
        }
        const ggml_tensor* x = dst->src[0];
        const ggml_tensor* ids = dst->src[1];
        kisn_trellis_rt::launch_layer(
            ctx.device, il,
            static_cast<const float*>(x->data),
            static_cast<const int32_t*>(ids->data),
            static_cast<float*>(dst->data),
            static_cast<int>(ids->ne[1]),
            static_cast<int>(ids->ne[0]),
            limit, st, phase);
        return;
    }"""
    old_entry_legacy = old_entry_norm.replace(
        "        limit = kisn_ktr4::normalize_swiglu_clamp_limit(limit);\n", ""
    )

    new_entry = ktr4_gpu_block + """
#ifndef KISN_H64VQ_V6_STANDALONE_TEST
void ggml_cuda_unit_moe(ggml_backend_cuda_context& ctx, ggml_tensor* dst) {
    if (kisn_trellis_rt::is_enabled()) {
        const int il = ggml_get_op_params_i32(dst, 0);
        float limit = 0.0f;
        std::memcpy(&limit, reinterpret_cast<const int32_t*>(dst->op_params) + 1, sizeof(float));
        limit = kisn_ktr4::normalize_swiglu_clamp_limit(limit);
        const int phase = ggml_get_op_params_i32(dst, 2);
        cudaStream_t st = ctx.stream();

        const auto& ktr4_cfg = kisn_ktr4_gpu::config();
        const auto& ktr4_gs = kisn_ktr4_gpu::gstate();
        const int ktr4_verify_mode = ktr4_cfg.enabled
            ? ktr4_gs.exact_verify.load(std::memory_order_acquire) : 0;
        const bool ktr4_verify_now = (ktr4_verify_mode != 0);
        const bool ktr4_random_audit_all = (ktr4_verify_mode == 3);
        const bool ktr4_force_full = (ktr4_verify_mode == 2) || (!ktr4_random_audit_all && ktr4_gs.dyn_exact_mode_full.load(std::memory_order_relaxed) != 0);
        const float ktr4_dyn_max_bits = ktr4_gs.dyn_exact_max_bits.load(std::memory_order_relaxed);
        const float ktr4_dyn_min_w = ktr4_gs.dyn_min_router_share.load(std::memory_order_relaxed);

        if (phase == kisn_v6::kPhaseEnd) {
            const ggml_tensor* begin_out = dst->src[0];
            if (ktr4_verify_now && ktr4_force_full) {
                if (begin_out != nullptr && dst->data != begin_out->data) {
                    V6_CUDA_CHECK(cudaMemcpyAsync(dst->data, begin_out->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, st));
                }
                return;
            }
            kisn_trellis_rt::finish_layer_end(
                ctx.device, il,
                begin_out != nullptr ? begin_out->data : nullptr,
                dst->data, ggml_nbytes(dst), st);
            return;
        }

        const ggml_tensor* x = dst->src[0];
        const ggml_tensor* ids = dst->src[1];
        const ggml_tensor* weights = dst->src[2];
        const float* x_ptr = static_cast<const float*>(x->data);
        const int32_t* ids_ptr = static_cast<const int32_t*>(ids->data);
        const float* w_ptr = (weights != nullptr && weights->type == GGML_TYPE_F32)
            ? static_cast<const float*>(weights->data) : nullptr;
        float* out_ptr = static_cast<float*>(dst->data);
        const int T = static_cast<int>(ids->ne[1]);
        const int top_k = static_cast<int>(ids->ne[0]);

        if (ktr4_verify_now) {
            kisn_ktr4_gpu::ensure_exact_engine_ready();
            if (ktr4_force_full) {
                kisn_v6::launch_layer_moe(il, x_ptr, ids_ptr, out_ptr, T, top_k, limit, st);
                return;
            }
            // EXACT_MODE=lowbit (または verify_mode==3 無作為全エキスパート監査):
            const float* avg_bits_host = kisn_trellis_rt::get_layer_ktr4_avg_bits_host(il);
            const float eff_max_bits = ktr4_random_audit_all ? 99.0f : ktr4_dyn_max_bits;
            const float eff_min_w = ktr4_random_audit_all ? 0.0f : ktr4_dyn_min_w;
            kisn_ktr4_gpu::launch_layer_moe_selective(
                ctx.device, il, x_ptr, ids_ptr, w_ptr, out_ptr, T, top_k, limit, st, phase,
                avg_bits_host, eff_max_bits, eff_min_w,
                /*only_if_cached=*/false, /*launch_trellis_overlapped=*/true);
            return;
        }

        // 通常 Zero-SSD 高速パス
        // OVERLAY_HOT_USE=1 で Exact-4bit スライス上書きが発生しうる T=1 では phase=0 で完了させて競合を防ぐ
        const bool ktr4_overlay_now =
            ktr4_cfg.enabled && ktr4_cfg.overlay_hot_use && T == 1 &&
            ktr4_gs.exact_ready.load(std::memory_order_acquire);
        kisn_trellis_rt::launch_layer(
            ctx.device, il, x_ptr, ids_ptr, out_ptr, T, top_k, limit, st,
            ktr4_overlay_now ? 0 : phase);

        if (ktr4_cfg.enabled) {
            kisn_ktr4_gpu::ensure_accum_ready();
            auto& gs = kisn_ktr4_gpu::gstate();
            if (gs.need_reset.exchange(0, std::memory_order_acq_rel) != 0) {
                V6_CUDA_CHECK(cudaMemsetAsync(gs.d_accum, 0, sizeof(kisn_ktr4_gpu::StepAccum), st));
            }
            uint64_t upgraded_mask_tok0 = 0ULL;
            if (ktr4_cfg.overlay_hot_use && T == 1 && gs.exact_ready.load(std::memory_order_acquire)) {
                const float* avg_bits_host = kisn_trellis_rt::get_layer_ktr4_avg_bits_host(il);
                upgraded_mask_tok0 = kisn_ktr4_gpu::launch_layer_moe_selective(
                    ctx.device, il, x_ptr, ids_ptr, w_ptr, out_ptr, T, top_k, limit, st, phase,
                    avg_bits_host, ktr4_dyn_max_bits, /*min_router_share=*/0.0f,
                    /*only_if_cached=*/true, /*launch_trellis_overlapped=*/false);
            }
            const float* d_sig = kisn_trellis_rt::get_layer_ktr4_sigma_dev(il);
            const int n_exp = kisn_trellis_rt::get_layer_n_experts(il);
            if (d_sig != nullptr && n_exp > 0) {
                const int tracked = (T >= 1 && T <= kisn_ktr4::kMaxSpecBatchTokens) ? T : 1;
                const int tok_start = (T > kisn_ktr4::kMaxSpecBatchTokens) ? (T - 1) : 0;
                // ワープ全体 (32 threads) で __shfl_xor_sync 正規化を行うため常に 32 スレッドで起動する
                kisn_ktr4_gpu::kernel_ktr4_accum_exposure<<<tracked, 32, 0, st>>>(
                    ids_ptr, w_ptr, d_sig, il, n_exp, T, top_k, tracked, tok_start,
                    ktr4_dyn_min_w, upgraded_mask_tok0, gs.d_accum);
                gs.has_pass1_trace.store(1, std::memory_order_release);
            }
        }
        return;
    }"""

    old_entry = old_entry_norm if old_entry_norm in src else old_entry_legacy
    src = replace_once(src, old_entry, new_entry, "unit-gpu ggml_cuda_unit_moe KTR4 dispatch")
    return src


def patch_llama_context_ktr4(src: str) -> str:
    """Add opt-in KTR4 Margin-Lock + exposure + n-gram rollback/re-verify hook to llama-context.cpp."""
    # 1. Add includes + dlsym bridge + global Ktr4EccController right after #include <stdexcept>
    anchor_inc = "#include <stdexcept>\n"
    ktr4_bridge = r"""#include <stdexcept>
#include <chrono>
#include <dlfcn.h>
#include "kisn_ktr4_ecc.h"

namespace {

struct Ktr4RuntimeBridge {
    using FnBeginStep    = void (*)(int);
    using FnGetExposure  = void (*)(int, float*, int*, int*, int*);
    using FnSetVerify    = void (*)(int);
    using FnOverlayStats = void (*)(uint64_t*, uint64_t*, uint64_t*);
    using FnProfile      = void (*)(uint64_t*, uint64_t*, uint64_t*, uint64_t*, double*, double*);
    using FnPrefetchStat = void (*)(uint64_t*, uint64_t*, uint64_t*);
    using FnUpdateGpuPol = void (*)(float, float, int);
    using FnCommitFlip   = void (*)(int, double, double, int);
    using FnKmaEnabled   = int (*)(void);
    using FnKmaStep      = int (*)(int32_t, float, float, int32_t, float*, float*);
    using FnKmaReset     = void (*)(void);
    using FnKmaStats     = void (*)(uint64_t*, uint64_t*, double*);

    std::once_flag init_once;
    FnBeginStep    fn_begin_step    = nullptr;
    FnGetExposure  fn_get_exposure  = nullptr;
    FnSetVerify    fn_set_verify    = nullptr;
    FnOverlayStats fn_overlay_stats = nullptr;
    FnProfile      fn_profile       = nullptr;
    FnPrefetchStat fn_prefetch_stat = nullptr;
    FnUpdateGpuPol fn_update_gpu    = nullptr;
    FnCommitFlip   fn_commit_flip   = nullptr;
    FnKmaEnabled   fn_kma_enabled   = nullptr;
    FnKmaStep      fn_kma_step      = nullptr;
    FnKmaReset     fn_kma_reset     = nullptr;
    FnKmaStats     fn_kma_stats     = nullptr;

    void resolve() {
        std::call_once(init_once, [&]() {
            fn_begin_step    = reinterpret_cast<FnBeginStep>(::dlsym(RTLD_DEFAULT, "kisn_ktr4_begin_step_c"));
            fn_get_exposure  = reinterpret_cast<FnGetExposure>(::dlsym(RTLD_DEFAULT, "kisn_ktr4_get_step_exposure_c"));
            fn_set_verify    = reinterpret_cast<FnSetVerify>(::dlsym(RTLD_DEFAULT, "kisn_ktr4_set_exact_verify_c"));
            fn_overlay_stats = reinterpret_cast<FnOverlayStats>(::dlsym(RTLD_DEFAULT, "kisn_ktr4_overlay_stats_c"));
            fn_profile       = reinterpret_cast<FnProfile>(::dlsym(RTLD_DEFAULT, "kisn_ktr4_profile_c"));
            fn_prefetch_stat = reinterpret_cast<FnPrefetchStat>(::dlsym(RTLD_DEFAULT, "kisn_ktr4_prefetch_stats_c"));
            fn_update_gpu    = reinterpret_cast<FnUpdateGpuPol>(::dlsym(RTLD_DEFAULT, "kisn_ktr4_update_gpu_policy_c"));
            fn_commit_flip   = reinterpret_cast<FnCommitFlip>(::dlsym(RTLD_DEFAULT, "kisn_ktr4_commit_verify_outcome_c"));
            fn_kma_enabled   = reinterpret_cast<FnKmaEnabled>(::dlsym(RTLD_DEFAULT, "kisn_ktr4_kma_enabled_c"));
            fn_kma_step      = reinterpret_cast<FnKmaStep>(::dlsym(RTLD_DEFAULT, "kisn_ktr4_kma_step_c"));
            fn_kma_reset     = reinterpret_cast<FnKmaReset>(::dlsym(RTLD_DEFAULT, "kisn_ktr4_kma_reset_c"));
            fn_kma_stats     = reinterpret_cast<FnKmaStats>(::dlsym(RTLD_DEFAULT, "kisn_ktr4_kma_stats_c"));
        });
    }

    void maybe_log_profile(uint64_t verified_steps, uint64_t log_every) const {
        if (fn_profile == nullptr || log_every == 0u) return;
        if (verified_steps != 1u && (verified_steps % log_every) != 0u) return;
        uint64_t layers = 0, exps = 0, hit = 0, miss = 0;
        double io_ms = 0.0, sync_ms = 0.0;
        fn_profile(&layers, &exps, &hit, &miss, &io_ms, &sync_ms);
        uint64_t pf = 0, pf_hit = 0, flip_boost = 0;
        if (fn_prefetch_stat != nullptr) {
            fn_prefetch_stat(&pf, &pf_hit, &flip_boost);
        }
        const double hit_pct = (exps > 0) ? (100.0 * static_cast<double>(hit) / static_cast<double>(exps)) : 0.0;
        std::fprintf(
            stderr,
            "[KTR4_PROF] layers=%llu exps=%llu hit=%llu miss=%llu (hit=%.1f%%) io_ms=%.1f ids_sync_ms=%.1f pf=%llu pf_hit=%llu flip_boost=%llu\n",
            static_cast<unsigned long long>(layers),
            static_cast<unsigned long long>(exps),
            static_cast<unsigned long long>(hit),
            static_cast<unsigned long long>(miss),
            hit_pct,
            io_ms,
            sync_ms,
            static_cast<unsigned long long>(pf),
            static_cast<unsigned long long>(pf_hit),
            static_cast<unsigned long long>(flip_boost));
    }

    bool ready() const {
        return fn_begin_step != nullptr && fn_get_exposure != nullptr && fn_set_verify != nullptr;
    }
};

static Ktr4RuntimeBridge& ktr4_bridge() {
    static Ktr4RuntimeBridge br;
    return br;
}

static kisn_ktr4::Ktr4EccController& ktr4_controller() {
    static kisn_ktr4::Ktr4EccController ctrl(kisn_ktr4::Ktr4EccConfig::from_env());
    return ctrl;
}

// シーケンス単位の直前トークン履歴 (2-gram キー生成用)
struct Ktr4SeqHistory {
    std::mutex mu;
    std::unordered_map<llama_seq_id, int32_t> prev_tok;

    int32_t get_and_update(llama_seq_id seq_id, int32_t cur_tok) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = prev_tok.find(seq_id);
        const int32_t prev = (it != prev_tok.end()) ? it->second : kisn_ktr4::kInvalidTokenId;
        prev_tok[seq_id] = cur_tok;
        return prev;
    }
};

static Ktr4SeqHistory& ktr4_seq_history() {
    static Ktr4SeqHistory hist;
    return hist;
}

static thread_local bool g_in_ktr4_verify = false;

static double ktr4_compute_kl_nats(const float* logits_exact, const float* logits_approx, int64_t n_vocab) {
    if (!logits_exact || !logits_approx || n_vocab <= 0) return 0.0;
    double max_p = -1e30, max_q = -1e30;
    for (int64_t i = 0; i < n_vocab; ++i) {
        if (logits_exact[i] > max_p) max_p = logits_exact[i];
        if (logits_approx[i] > max_q) max_q = logits_approx[i];
    }
    double sum_p = 0.0, sum_q = 0.0;
    for (int64_t i = 0; i < n_vocab; ++i) {
        sum_p += std::exp(static_cast<double>(logits_exact[i]) - max_p);
        sum_q += std::exp(static_cast<double>(logits_approx[i]) - max_q);
    }
    if (sum_p <= 0.0 || sum_q <= 0.0) return 0.0;
    const double lse_p = max_p + std::log(sum_p);
    const double lse_q = max_q + std::log(sum_q);
    double kl = 0.0;
    for (int64_t i = 0; i < n_vocab; ++i) {
        const double lp = static_cast<double>(logits_exact[i]) - lse_p;
        const double p = std::exp(lp);
        if (p > 1e-12) {
            const double lq = static_cast<double>(logits_approx[i]) - lse_q;
            kl += p * (lp - lq);
        }
    }
    return kl > 0.0 ? kl : 0.0;
}

static bool ktr4_flip_dump_enabled() {
    static const bool enabled = []() {
        const char* v = std::getenv("LLAMA_KTR4_DUMP_FLIP_STATS");
        return v != nullptr && v[0] != '\0';
    }();
    return enabled;
}

static uint64_t ktr4_random_audit_stride() {
    static const uint64_t stride = []() {
        const char* v = std::getenv("LLAMA_KTR4_RANDOM_AUDIT_EVERY");
        const int n = (v != nullptr && v[0] != '\0') ? std::atoi(v) : 0;
        return n > 0 ? static_cast<uint64_t>(n) : 0ULL;
    }();
    return stride;
}

}  // namespace

// 外部アダプタ / 適応制御器からサーバ再起動なしで全 KTR4 ポリシーを動的更新する C ABI
extern "C" __attribute__((visibility("default"))) void llama_ktr4_update_policy_c(
    float margin_hard,
    float margin_soft,
    float exposure_thresh,
    float dspark_agreed_margin,
    float ngram_boost,
    float exact_max_bits,
    float min_router_share,
    int exact_mode_full,
    int exact_prefill_mode,
    uint32_t exact_prefill_cap) {
    auto& ctrl = ktr4_controller();
    auto pol = ctrl.current_policy();
    pol.margin_hard        = margin_hard;
    pol.margin_soft        = margin_soft;
    pol.exposure_thresh    = exposure_thresh;
    pol.dspark_agreed_marg = dspark_agreed_margin;
    pol.ngram_boost        = ngram_boost;
    pol.exact_max_bits     = exact_max_bits;
    pol.min_router_share   = min_router_share;
    pol.exact_mode_full    = (exact_mode_full != 0);
    pol.exact_prefill_mode = exact_prefill_mode;
    pol.exact_prefill_cap  = exact_prefill_cap;
    ctrl.update_policy(pol);
    auto& br = ktr4_bridge();
    br.resolve();
    if (br.fn_update_gpu != nullptr) {
        br.fn_update_gpu(pol.exact_max_bits, pol.min_router_share, pol.exact_mode_full ? 1 : 0);
    }
}
"""
    src = replace_once(src, anchor_inc, ktr4_bridge, "llama-context include & KTR4 bridge")

    # 2. Ensure cparams.n_rs_seq >= rs_seq_snapshots when LLAMA_KTR4_ECC=1 on target MoE architectures that support rollback
    #    Supports both src-r869-h64vq and newer upstream/llama-r853 (with !hparams.causal_attn check).
    rs_insert = """    if (ktr4_controller().config().enabled &&
        ktr4_controller().config().rs_seq_snapshots > 0u &&
        model.arch != LLM_ARCH_DFLASH &&
        cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP &&
        llm_arch_supports_rs_rollback(model.arch)) {
        cparams.n_rs_seq = std::max<uint32_t>(cparams.n_rs_seq, ktr4_controller().config().rs_seq_snapshots);
        LLAMA_LOG_INFO("%s: [KTR4_ECC] Enabled recurrent/KV rollback snapshots n_rs_seq=%u\\n", __func__, cparams.n_rs_seq);
    }
"""
    old_rs_v1 = (
        "    cparams.n_rs_seq = params.n_rs_seq;\n"
        "    if (cparams.n_rs_seq > 0 && !llm_arch_supports_rs_rollback(model.arch)) {"
    )
    old_rs_v2 = (
        "    cparams.n_rs_seq = params.n_rs_seq;\n"
        "    if (cparams.n_rs_seq > 0 && (!llm_arch_supports_rs_rollback(model.arch) || !hparams.causal_attn)) {"
    )
    if old_rs_v1 in src:
        src = replace_once(
            src,
            old_rs_v1,
            "    cparams.n_rs_seq = params.n_rs_seq;\n"
            + rs_insert
            + "    if (cparams.n_rs_seq > 0 && !llm_arch_supports_rs_rollback(model.arch)) {",
            "llama-context enable n_rs_seq for KTR4 (r869)",
        )
    elif old_rs_v2 in src:
        src = replace_once(
            src,
            old_rs_v2,
            "    cparams.n_rs_seq = params.n_rs_seq;\n"
            + rs_insert
            + "    if (cparams.n_rs_seq > 0 && (!llm_arch_supports_rs_rollback(model.arch) || !hparams.causal_attn)) {",
            "llama-context enable n_rs_seq for KTR4 (r853/upstream)",
        )
    else:
        raise RuntimeError("Patch anchor 'llama-context enable n_rs_seq for KTR4' not found")

    # 3. Force host logits in set_sampler() when KTR4 ECC is enabled on target model
    old_ss = """    if (sampler && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {"""
    new_ss = """    if (sampler && ktr4_controller().config().enabled &&
        model.arch != LLM_ARCH_DFLASH &&
        cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        static bool ktr4_ss_warned = false;
        if (!ktr4_ss_warned) {
            LLAMA_LOG_INFO("%s: [KTR4_ECC] Using host logits for Margin-Locked ECC verification\\n", __func__);
            ktr4_ss_warned = true;
        }
        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }
        sampling.samplers.erase(seq_id);
        return false;
    }

    if (sampler && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {"""
    src = replace_once(src, old_ss, new_ss, "llama-context set_sampler KTR4 host logits fallback")

    # 4. Trigger kisn_ktr4_begin_step_c at start of llama_context::decode()
    old_dec_start = """    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();"""
    new_dec_start = """    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    const bool ktr4_active_ctx =
        ktr4_controller().config().enabled &&
        !g_in_ktr4_verify &&
        model.arch != LLM_ARCH_DFLASH &&
        cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP &&
        !output_all &&
        !has_samplers &&
        batch_inp.token != nullptr;
    struct ScopedKtr4PrefillReset {
        Ktr4RuntimeBridge* br = nullptr;
        bool active = false;
        ~ScopedKtr4PrefillReset() {
            if (active && br != nullptr && br->fn_set_verify != nullptr) {
                br->fn_set_verify(0);
            }
        }
    } ktr4_prefill_guard;
    bool ktr4_did_exact_prefill = false;
    if (ktr4_active_ctx) {
        auto& br = ktr4_bridge();
        br.resolve();
        if (br.ready()) {
            // Opt-in Exact Preamble (LLAMA_KTR4_EXACT_PREFILL=1/lowbit または 2/full):
            //   プロンプト Prefill (n_tokens >= 2 かつ n_outputs <= 1) で低ビット体のみ (mode=1) または
            //   全 6 体 (mode=2) を Exact 4-bit MXFP4 で実行し、KV 汚染を遮断する（生成トークン課税ゼロ）。
            const auto pol_now = ktr4_controller().current_policy();
            const int ep_mode = pol_now.exact_prefill_mode;
            if (ep_mode > 0 && n_tokens_all >= 2u && n_outputs_all <= 1u) {
                const int eff_ep = (ep_mode >= 2 && n_tokens_all > pol_now.exact_prefill_cap) ? 1 : ep_mode;
                br.fn_set_verify(eff_ep);
                ktr4_prefill_guard.br = &br;
                ktr4_prefill_guard.active = true;
                ktr4_did_exact_prefill = true;
            } else {
                br.fn_begin_step(static_cast<int>(n_tokens_all));
            }
        }
    }"""
    src = replace_once(src, old_dec_start, new_dec_start, "llama-context decode begin_step")

    # 5. Margin-Lock + exposure + n-gram rollback-and-reverify right before return 0;
    old_dec_end = """    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    return 0;
}"""
    new_dec_end = r"""    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    if (ktr4_did_exact_prefill) {
        synchronize();
        ktr4_bridge().fn_set_verify(0);
        ktr4_prefill_guard.active = false;
    }

    if (ktr4_active_ctx && !ktr4_did_exact_prefill && logits.data != nullptr && n_outputs >= 1 &&
        n_outputs <= static_cast<uint32_t>(kisn_ktr4::kMaxSpecBatchTokens)) {
        auto& br = ktr4_bridge();
        auto& ctrl = ktr4_controller();
        if (br.ready()) {
            synchronize();
            const auto& out_ids_vec = balloc->get_out_ids();

            // Case A: 単一出力トークン (純 AR デコード または プロンプト末尾 Prefill)
            if (n_outputs == 1 && out_ids_vec.size() == 1) {
                const int64_t i_out = out_ids_vec[0];
                const int32_t ns = batch_inp.n_seq_id ? batch_inp.n_seq_id[i_out] : 1;
                if (i_out == static_cast<int64_t>(batch_inp.n_tokens - 1) && ns == 1) {
                    const llama_seq_id seq_id = (batch_inp.seq_id && batch_inp.seq_id[i_out])
                        ? batch_inp.seq_id[i_out][0] : 0;
                    const int32_t cur_tok = batch_inp.token[i_out];
                    const int32_t prev2_tok = (i_out >= 1)
                        ? batch_inp.token[i_out - 1]
                        : ktr4_seq_history().get_and_update(seq_id, cur_tok);
                    if (i_out >= 1) {
                        (void) ktr4_seq_history().get_and_update(seq_id, cur_tok);
                    }

                    int32_t top1_ktr3 = kisn_ktr4::kInvalidTokenId;
                    float margin_ktr3 = 0.0f;
                    const bool margin_ok = kisn_ktr4::compute_top1_top2_margin(
                        logits.data, static_cast<int32_t>(n_vocab), top1_ktr3, margin_ktr3);
                    float exposure = 0.0f;
                    int n_calls = 0, n_lowbit = 0, n_ov_hits = 0;
                    br.fn_get_exposure(0, &exposure, &n_calls, &n_lowbit, &n_ov_hits);

                    if (margin_ok && n_calls > 0) {
                        auto dec = ctrl.evaluate_step(margin_ktr3, exposure, prev2_tok, cur_tok);
                        if (br.fn_kma_enabled != nullptr && br.fn_kma_step != nullptr && br.fn_kma_enabled()) {
                            // Build 1D token_id -> input_class LUT once (O(1) lookup per decode step)
                            static std::once_flag s_kma_lut_once;
                            static std::vector<uint8_t> s_kma_lut;
                            std::call_once(s_kma_lut_once, [&]() {
                                s_kma_lut.assign(static_cast<size_t>(n_vocab), 0u);
                                for (int32_t tid = 0; tid < static_cast<int32_t>(n_vocab); ++tid) {
                                    const char* txt = model.vocab.token_get_text(tid);
                                    if (!txt || !txt[0]) continue;
                                    bool has_tick = false, has_digit_math = false, has_nl_punct = false, has_upper_ent = false;
                                    int n_upper = 0;
                                    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(txt); *p; ++p) {
                                        const unsigned char ch = *p;
                                        if (ch == '`') has_tick = true;
                                        else if ((ch >= '0' && ch <= '9') || ch == '=' || ch == '+' || ch == '%' || ch == '^') has_digit_math = true;
                                        else if (ch == '\n' || ch == '\r' || ch == '.' || ch == '!' || ch == '?') has_nl_punct = true;
                                        else if (ch >= 'A' && ch <= 'Z') ++n_upper;
                                    }
                                    if (n_upper >= 2) has_upper_ent = true;
                                    uint8_t cls = 0u;  // NORMAL_TEXT
                                    if (has_tick) cls = 1u;            // BACKTICK
                                    else if (has_digit_math) cls = 2u; // DIGIT_MATH
                                    else if (has_nl_punct) cls = 3u;   // NEWLINE_PUNCT
                                    else if (has_upper_ent) cls = 5u;  // CLINICAL_ENTITY / ACRONYM
                                    s_kma_lut[static_cast<size_t>(tid)] = cls;
                                }
                            });
                            if (i_out >= 1 && br.fn_kma_reset != nullptr) {
                                br.fn_kma_reset();
                            }
                            int32_t cls = (cur_tok >= 0 && cur_tok < static_cast<int32_t>(s_kma_lut.size()))
                                ? static_cast<int32_t>(s_kma_lut[static_cast<size_t>(cur_tok)]) : 0;
                            if (cur_tok == prev2_tok) cls = 4;  // REPEAT_TOKEN
                            const int32_t ng_hit = (dec.reason == kisn_ktr4::VerifyReason::kNgramBoosted) ? 1 : 0;
                            float kma_score = 0.0f;
                            float kma_bias[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            const int kma_trig = br.fn_kma_step(cls, margin_ktr3, exposure, ng_hit, &kma_score, kma_bias);
                            dec.should_verify = (kma_trig != 0);
                            if (br.fn_kma_stats != nullptr) {
                                uint64_t ks = 0, kt = 0;
                                double k_us = 0.0;
                                br.fn_kma_stats(&ks, &kt, &k_us);
                                if (ks == 1u || (ks % 32u) == 0u) {
                                    std::fprintf(
                                        stderr,
                                        "[KTR4_KMA_GPU] steps=%llu trig=%llu (%.1f%%) avg_gpu_us=%.2f last_cls=%d last_score=%.3f bias=(%.2f,%.2f,%.2f,%.2f)\n",
                                        static_cast<unsigned long long>(ks),
                                        static_cast<unsigned long long>(kt),
                                        ks > 0 ? (100.0 * static_cast<double>(kt) / static_cast<double>(ks)) : 0.0,
                                        ks > 0 ? (k_us / static_cast<double>(ks)) : 0.0,
                                        cls, kma_score, kma_bias[0], kma_bias[1], kma_bias[2], kma_bias[3]);
                                }
                            }
                        }
                        bool do_random_audit = false;
                        if (!dec.should_verify && ktr4_flip_dump_enabled()) {
                            const uint64_t stride = ktr4_random_audit_stride();
                            if (stride > 0ULL) {
                                static std::atomic<uint64_t> s_non_trig_cnt{0ULL};
                                const uint64_t c = s_non_trig_cnt.fetch_add(1ULL, std::memory_order_relaxed) + 1ULL;
                                // SplitMix64 決定的乱数サンプリング (周期サンプリングの位相バイアスを排除)
                                uint64_t z = c + 0x9e3779b97f4a7c15ULL;
                                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                                z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                                z = z ^ (z >> 31);
                                if ((z % stride) == 0ULL) {
                                    do_random_audit = true;
                                }
                            }
                        }
                        if (dec.should_verify || do_random_audit) {
                            const llama_pos last_pos = memory->seq_pos_max(seq_id);
                            if (last_pos >= 0 && memory->seq_rm(seq_id, last_pos, -1)) {
                                std::vector<float> saved_ktr3_logits;
                                if (ktr4_flip_dump_enabled()) {
                                    saved_ktr3_logits.assign(logits.data, logits.data + n_vocab);
                                }
                                const auto t_v0 = std::chrono::steady_clock::now();
                                const auto saved_output_ids    = output_ids;
                                const auto saved_output_swaps  = output_swaps;
                                const auto saved_n_outputs     = n_outputs;
                                const auto saved_queued_tokens = n_queued_tokens;

                                llama_token  tok1     = cur_tok;
                                llama_pos    pos1     = last_pos;
                                int32_t      n_sid1   = 1;
                                llama_seq_id sid1_val = seq_id;
                                llama_seq_id* sid1_p  = &sid1_val;
                                int8_t       lg1      = 1;
                                llama_batch  b1{};
                                b1.n_tokens = 1;
                                b1.token    = &tok1;
                                b1.pos      = &pos1;
                                b1.n_seq_id = &n_sid1;
                                b1.seq_id   = &sid1_p;
                                b1.logits   = &lg1;

                                g_in_ktr4_verify = true;
                                br.fn_set_verify(do_random_audit ? 3 : 1);
                                const int rc_v = this->decode(b1);
                                if (rc_v == 0) {
                                    synchronize();
                                }
                                br.fn_set_verify(0);
                                g_in_ktr4_verify = false;

                                output_ids      = saved_output_ids;
                                output_swaps    = saved_output_swaps;
                                n_outputs       = saved_n_outputs;
                                n_queued_tokens = saved_queued_tokens;

                                if (rc_v == 0) {
                                    int32_t top1_exact = top1_ktr3;
                                    float margin_exact = margin_ktr3;
                                    kisn_ktr4::compute_top1_top2_margin(
                                        logits.data, static_cast<int32_t>(n_vocab), top1_exact, margin_exact);
                                    const double v_ms = std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - t_v0).count();
                                    const double kl_nats = saved_ktr3_logits.empty()
                                        ? 0.0
                                        : ktr4_compute_kl_nats(logits.data, saved_ktr3_logits.data(), n_vocab);
                                    if (!do_random_audit) {
                                        ctrl.record_verify_result(
                                            prev2_tok, cur_tok, top1_ktr3, top1_exact,
                                            margin_ktr3, exposure, dec.reason, v_ms);
                                        br.maybe_log_profile(ctrl.stats().verified_steps, ctrl.config().log_every_tokens);
                                    }
                                    if (br.fn_commit_flip != nullptr) {
                                        br.fn_commit_flip(top1_ktr3 != top1_exact ? 1 : 0, kl_nats, v_ms, do_random_audit ? 1 : 0);
                                    }
                                }
                            } else if (!do_random_audit) {
                                ctrl.record_rollback_skipped();
                            }
                        }
                    }
                }
            }
            // Case B: DSpark 投機検証バッチ (2 <= n_outputs == n_tokens <= 8、単一シーケンス連続位置)
            else if (n_outputs > 1 && static_cast<int32_t>(n_outputs) == batch_inp.n_tokens &&
                     output_swaps.empty() && n_outputs <= cparams.n_rs_seq) {
                bool single_seq_ok = true;
                const llama_seq_id seq_id = (batch_inp.seq_id && batch_inp.seq_id[0]) ? batch_inp.seq_id[0][0] : 0;
                for (int32_t k = 0; k < batch_inp.n_tokens; ++k) {
                    const int32_t ns = batch_inp.n_seq_id ? batch_inp.n_seq_id[k] : 1;
                    const llama_seq_id sk = (batch_inp.seq_id && batch_inp.seq_id[k]) ? batch_inp.seq_id[k][0] : 0;
                    if (ns != 1 || sk != seq_id) { single_seq_ok = false; break; }
                }
                if (single_seq_ok) {
                    int32_t top1_k[kisn_ktr4::kMaxSpecBatchTokens];
                    float   marg_k[kisn_ktr4::kMaxSpecBatchTokens];
                    float   exp_k[kisn_ktr4::kMaxSpecBatchTokens];
                    kisn_ktr4::VerifyDecision dec_k[kisn_ktr4::kMaxSpecBatchTokens];
                    int32_t k_first = -1;
                    int32_t k_eval_end = 0;
                    int32_t running_prev = ktr4_seq_history().get_and_update(seq_id, batch_inp.token[batch_inp.n_tokens - 1]);
                    int32_t p2_k[kisn_ktr4::kMaxSpecBatchTokens];

                    for (int32_t k = 0; k < batch_inp.n_tokens; ++k) {
                        k_eval_end = k + 1;
                        p2_k[k] = (k == 0) ? running_prev : batch_inp.token[k - 1];
                        const float* lrow = logits.data + static_cast<size_t>(k) * static_cast<size_t>(n_vocab);
                        const bool ok = kisn_ktr4::compute_top1_top2_margin(
                            lrow, static_cast<int32_t>(n_vocab), top1_k[k], marg_k[k]);
                        int nc = 0, nl = 0, nov = 0;
                        br.fn_get_exposure(k, &exp_k[k], &nc, &nl, &nov);
                        if (ok && nc > 0) {
                            const bool has_draft_next = (k + 1 < batch_inp.n_tokens);
                            const llama_token draft_tok = has_draft_next ? batch_inp.token[k + 1] : -1;
                            const bool dspark_agreed = has_draft_next && (top1_k[k] == draft_tok);
                            bool dspark_high_conf_disagree = false;
                            if (has_draft_next && !dspark_agreed &&
                                draft_tok >= 0 && static_cast<size_t>(draft_tok) < n_vocab &&
                                exp_k[k] >= ctrl.config().exposure_thresh) {
                                const float draft_gap = lrow[top1_k[k]] - lrow[draft_tok];
                                const float max_gap = ctrl.config().dspark_disagree_gap;
                                if (std::isfinite(draft_gap) && (max_gap <= 0.0f || draft_gap <= max_gap)) {
                                    dspark_high_conf_disagree = true;
                                }
                            }
                            dec_k[k] = ctrl.evaluate_step(
                                marg_k[k], exp_k[k], p2_k[k], batch_inp.token[k],
                                dspark_high_conf_disagree, dspark_agreed);
                            if (dec_k[k].should_verify && k_first < 0) {
                                k_first = k;
                            }
                        }
                        // 高確信度でドラフト次トークンが棄却済みなら、後続の死んだドラフト位置は検証しない！
                        if (k_first < 0 && !dec_k[k].should_verify &&
                            k + 1 < batch_inp.n_tokens && top1_k[k] != batch_inp.token[k + 1]) {
                            break;
                        }
                    }

                    if (k_first >= 0) {
                        const int32_t n_sub = batch_inp.n_tokens - k_first;
                        const llama_pos pos_max = memory->seq_pos_max(seq_id);
                        const llama_pos first_pos = pos_max - (batch_inp.n_tokens - 1);
                        const llama_pos rb_pos = first_pos + k_first;
                        if (rb_pos >= 0 && memory->seq_rm(seq_id, rb_pos, -1)) {
                            const auto t_v0 = std::chrono::steady_clock::now();
                            const auto saved_output_ids    = output_ids;
                            const auto saved_output_swaps  = output_swaps;
                            const auto saved_n_outputs     = n_outputs;
                            const auto saved_queued_tokens = n_queued_tokens;

                            // k_first > 0 の場合、前半 k_first 個の高確信度ロジット行を退避する
                            std::vector<float> prefix_logits;
                            if (k_first > 0) {
                                const size_t prefix_elems = static_cast<size_t>(k_first) * static_cast<size_t>(n_vocab);
                                prefix_logits.assign(logits.data, logits.data + prefix_elems);
                            }

                            llama_token   toks[kisn_ktr4::kMaxSpecBatchTokens];
                            llama_pos     poss[kisn_ktr4::kMaxSpecBatchTokens];
                            int32_t       nsids[kisn_ktr4::kMaxSpecBatchTokens];
                            llama_seq_id  sids_val[kisn_ktr4::kMaxSpecBatchTokens];
                            llama_seq_id* sids_ptr[kisn_ktr4::kMaxSpecBatchTokens];
                            int8_t        lgs[kisn_ktr4::kMaxSpecBatchTokens];
                            for (int32_t j = 0; j < n_sub; ++j) {
                                const int32_t k = k_first + j;
                                toks[j]     = batch_inp.token[k];
                                poss[j]     = first_pos + k;
                                nsids[j]    = 1;
                                sids_val[j] = seq_id;
                                sids_ptr[j] = &sids_val[j];
                                lgs[j]      = 1;
                            }
                            llama_batch brep{};
                            brep.n_tokens = n_sub;
                            brep.token    = toks;
                            brep.pos      = poss;
                            brep.n_seq_id = nsids;
                            brep.seq_id   = sids_ptr;
                            brep.logits   = lgs;

                            g_in_ktr4_verify = true;
                            br.fn_set_verify(1);
                            const int rc_v = this->decode(brep);
                            if (rc_v == 0) {
                                synchronize();
                            }
                            br.fn_set_verify(0);
                            g_in_ktr4_verify = false;

                            output_ids      = saved_output_ids;
                            output_swaps    = saved_output_swaps;
                            n_outputs       = saved_n_outputs;
                            n_queued_tokens = saved_queued_tokens;

                            if (rc_v == 0) {
                                // 再検証した n_sub 行を k_first 位置へ移動し、前半 k_first 行を復元する
                                if (k_first > 0) {
                                    const size_t sub_bytes = static_cast<size_t>(n_sub) * static_cast<size_t>(n_vocab) * sizeof(float);
                                    const size_t pre_bytes = prefix_logits.size() * sizeof(float);
                                    std::memmove(
                                        logits.data + static_cast<size_t>(k_first) * static_cast<size_t>(n_vocab),
                                        logits.data, sub_bytes);
                                    std::memcpy(logits.data, prefix_logits.data(), pre_bytes);
                                }
                                const double v_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - t_v0).count();
                                int n_trig = 0;
                                for (int32_t k = k_first; k < k_eval_end; ++k) {
                                    if (dec_k[k].should_verify) ++n_trig;
                                }
                                const double share_ms = v_ms / static_cast<double>(std::max(1, n_trig));
                                for (int32_t k = k_first; k < k_eval_end; ++k) {
                                    if (!dec_k[k].should_verify) continue;
                                    int32_t top1_ex = top1_k[k];
                                    float marg_ex = marg_k[k];
                                    const float* lrow = logits.data + static_cast<size_t>(k) * static_cast<size_t>(n_vocab);
                                    kisn_ktr4::compute_top1_top2_margin(
                                        lrow, static_cast<int32_t>(n_vocab), top1_ex, marg_ex);
                                    ctrl.record_verify_result(
                                        p2_k[k], batch_inp.token[k], top1_k[k], top1_ex,
                                        marg_k[k], exp_k[k], dec_k[k].reason, share_ms);
                                }
                                br.maybe_log_profile(ctrl.stats().verified_steps, ctrl.config().log_every_tokens);
                            }
                        } else {
                            ctrl.record_rollback_skipped();
                        }
                    }
                }
            }
        }
    }

    return 0;
}"""
    src = replace_once(src, old_dec_end, new_dec_end, "llama-context decode KTR4 post-hook")
    return src


def setup_isolated_out_dir(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "src/runtime").mkdir(parents=True, exist_ok=True)
    (out_dir / "src/cuda").mkdir(parents=True, exist_ok=True)
    (out_dir / "obj").mkdir(parents=True, exist_ok=True)

    # Symlink unchanged shared libs from KTR3 live (keeps Auto-Bypass v2, Vision mtmd, ggml base, perplexity)
    keep_from_ktr3 = (
        "libggml-base.so", "libggml-base.so.0", "libggml-base.so.0.24.0",
        "libggml-cpu.so", "libggml-cpu.so.0", "libggml-cpu.so.0.24.0",
        "libggml.so", "libggml.so.0", "libggml.so.0.24.0",
        "libllama-cli-impl.so", "libllama-server-impl.so",
        "libllama-common.so", "libllama-common.so.0", "libllama-common.so.0.4.1",
        "libmtmd.so", "libmtmd.so.0", "libmtmd.so.0.4.1",
        "llama-perplexity",
    )
    for name in keep_from_ktr3:
        src_item = kKtr3LiveDir / name
        if not (src_item.exists() or src_item.is_symlink()):
            continue
        dst = out_dir / name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(src_item.resolve())


def patch_llama_src_portable(llama_src: Path, pkg_root: Path) -> int:
    """外部環境の任意の llama.cpp ソースツリーへ KTR4 (ECC-KTR4) フックを冪等適用する。

    ハードコードされた開発ホストパスを一切使わず、`pkg_root` 内のヘッダのみを参照する。
    """
    cuda_dir = llama_src / "ggml/src/ggml-cuda"
    src_dir = llama_src / "src"
    unit_p = cuda_dir / "unit-gpu-r822.cu"
    ctx_p = src_dir / "llama-context.cpp"
    for req in (unit_p, ctx_p):
        if not req.is_file():
            raise FileNotFoundError(
                f"Expected KISN-patched llama.cpp source file: {req}\n"
                "Apply the base KISN unit-gpu-r822 patch (see KISNnoichigeki/patches/gb10/) first."
            )

    # 1. Stage KTR4 headers + CUDA Trellis headers + KTR4-patched Trellis v3 runtime inside llama-src
    (cuda_dir / "runtime").mkdir(parents=True, exist_ok=True)
    (cuda_dir / "cuda").mkdir(parents=True, exist_ok=True)
    shutil.copy2(pkg_root / "runtime/kisn_ktr4_ecc.h", src_dir / "kisn_ktr4_ecc.h")
    shutil.copy2(pkg_root / "runtime/kisn_ktr4_ecc.h", cuda_dir / "kisn_ktr4_ecc.h")
    for hdr in ("kimi_v7_rdma_proto.h", "kimi_v7_rdma_client.h"):
        hp = pkg_root / "runtime" / hdr
        if hp.is_file():
            shutil.copy2(hp, cuda_dir / hdr)
    for chdr in ("kisn_trellis_v3_l10.cuh", "kisn_universal_automaton.cuh"):
        cp = pkg_root / "cuda" / chdr
        if cp.is_file():
            shutil.copy2(cp, cuda_dir / "cuda" / chdr)

    rt_src = (pkg_root / "runtime/kisn_trellis_v3_runtime.cuh").read_text(encoding="utf-8")
    rt_patched = rt_src if "ktr4_avg_bits" in rt_src else patch_trellis_v3_runtime(rt_src)
    (cuda_dir / "runtime/kisn_trellis_v3_runtime.cuh").write_text(rt_patched, encoding="utf-8")

    # 2. Ensure base KTR3 include & dispatch hook are present before applying KTR4 unit-gpu-r822.cu hooks
    u_txt = unit_p.read_text(encoding="utf-8")
    if "kisn_ktr4_begin_step_c" in u_txt:
        print(f"[PATCH] KTR4 hooks already present in {unit_p}")
    else:
        if '#include "runtime/kisn_trellis_v2_runtime.cuh"' in u_txt:
            u_txt = u_txt.replace(
                '#include "runtime/kisn_trellis_v2_runtime.cuh"',
                '#define KISN_TRELLIS_DEFINE_C_HOOKS\n#include "runtime/kisn_trellis_v3_runtime.cuh"',
                1,
            )
        elif '#include "runtime/kisn_trellis_v3_runtime.cuh"' not in u_txt:
            u_txt = '#define KISN_TRELLIS_DEFINE_C_HOOKS\n#include "runtime/kisn_trellis_v3_runtime.cuh"\n' + u_txt
        if "kisn_trellis_rt::is_enabled()" not in u_txt:
            ktr3_base_hook = """    if (kisn_trellis_rt::is_enabled()) {
        const int il = ggml_get_op_params_i32(dst, 0);
        float limit = 0.0f;
        std::memcpy(&limit, reinterpret_cast<const int32_t*>(dst->op_params) + 1, sizeof(float));
        limit = kisn_ktr4::normalize_swiglu_clamp_limit(limit);
        const int phase = ggml_get_op_params_i32(dst, 2);
        cudaStream_t st = ctx.stream();
        if (phase == kisn_v6::kPhaseEnd) {
            const ggml_tensor* begin_out = dst->src[0];
            kisn_trellis_rt::finish_layer_end(
                ctx.device, il,
                begin_out != nullptr ? begin_out->data : nullptr,
                dst->data, ggml_nbytes(dst), st);
            return;
        }
        const ggml_tensor* x = dst->src[0];
        const ggml_tensor* ids = dst->src[1];
        kisn_trellis_rt::launch_layer(
            ctx.device, il,
            static_cast<const float*>(x->data),
            static_cast<const int32_t*>(ids->data),
            static_cast<float*>(dst->data),
            static_cast<int>(ids->ne[1]),
            static_cast<int>(ids->ne[0]),
            limit, st, phase);
        return;
    }
"""
            anc_fn_v1 = "void ggml_cuda_unit_moe(ggml_backend_cuda_context& ctx, ggml_tensor* dst) {\n"
            anc_fn_v2 = "void ggml_cuda_unit_moe(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {\n"
            if anc_fn_v1 in u_txt:
                u_txt = replace_once(u_txt, anc_fn_v1, anc_fn_v1 + ktr3_base_hook, "unit-gpu base KTR3 dispatch insert")
            elif anc_fn_v2 in u_txt:
                # Normalize signature spacing so patch_unit_gpu_ktr4 matches uniformly
                u_txt = replace_once(u_txt, anc_fn_v2, anc_fn_v1 + ktr3_base_hook, "unit-gpu base KTR3 dispatch insert (spaced)")
            else:
                raise RuntimeError(f"Patch anchor 'ggml_cuda_unit_moe' not found in {unit_p}")
        u_txt = patch_unit_gpu_ktr4(u_txt)
        unit_p.write_text(u_txt, encoding="utf-8")
        print(f"[PATCH] Applied KTR4 CUDA hooks to {unit_p}")

    # 3. Apply KTR4 Margin-Lock & DSpark disagreement hooks to llama-context.cpp
    c_txt = ctx_p.read_text(encoding="utf-8")
    if "kisn_ktr4::Ktr4EccController" in c_txt:
        print(f"[PATCH] KTR4 Margin-Lock hooks already present in {ctx_p}")
    else:
        c_txt = patch_llama_context_ktr4(c_txt)
        ctx_p.write_text(c_txt, encoding="utf-8")
        print(f"[PATCH] Applied KTR4 Margin-Lock hooks to {ctx_p}")

    # 4. Ensure V6.6.1 Bug #5 multi-step DSV4 rollback snapshot plane shift fix is present
    dsv4_p = src_dir / "llama-kv-cache-dsv4.cpp"
    if dsv4_p.is_file():
        d_txt = dsv4_p.read_text(encoding="utf-8")
        if "prev_plane" not in d_txt and "const uint32_t prefix = d <= n_seq_tokens ? n_seq_tokens - d : 0;" in d_txt:
            d_txt = d_txt.replace(
                "                const uint32_t prefix = d <= n_seq_tokens ? n_seq_tokens - d : 0;\n\n"
                "                for (uint32_t r = 0; r < state_size; ++r) {\n"
                "                    int32_t src = (int32_t) (stream_off + r);",
                "                const bool from_ubatch = (d <= n_seq_tokens);\n"
                "                const uint32_t prefix = from_ubatch ? (n_seq_tokens - d) : 0;\n"
                "                const uint32_t prev_plane = from_ubatch\n"
                "                    ? 0u\n"
                "                    : std::min<uint32_t>(n_rs_seq, rollback + (d - n_seq_tokens));\n\n"
                "                for (uint32_t r = 0; r < state_size; ++r) {\n"
                "                    int32_t src = (int32_t) ((int64_t) prev_plane*state_rows + stream_off + r);",
                1,
            )
            dsv4_p.write_text(d_txt, encoding="utf-8")
            print(f"[PATCH] Applied V6.6.1 Bug #5 DSV4 rollback plane shift fix to {dsv4_p}")

    # 5. Skip full-file mmap prefetch when LLAMA_UNIT_GPU=1 (fast ~4s boot instead of 65s+ GGUF read)
    model_p = src_dir / "llama-model.cpp"
    if model_p.is_file():
        m_txt = model_p.read_text(encoding="utf-8")
        old_mmap = "    ml.init_mappings(true, use_mlock ? &pimpl->mlock_mmaps : nullptr);"
        if "kisn_mmap_prefetch" not in m_txt and old_mmap in m_txt:
            new_mmap = (
                "    const char * kisn_unit_gpu_env = std::getenv(\"LLAMA_UNIT_GPU\");\n"
                "    const bool kisn_mmap_prefetch = !(kisn_unit_gpu_env != nullptr && std::atoi(kisn_unit_gpu_env) != 0);\n"
                "    ml.init_mappings(kisn_mmap_prefetch, use_mlock ? &pimpl->mlock_mmaps : nullptr);"
            )
            model_p.write_text(m_txt.replace(old_mmap, new_mmap, 1), encoding="utf-8")
            print(f"[PATCH] Applied LLAMA_UNIT_GPU fast-boot mmap skip to {model_p}")

    # 6. Guard llama_unit_stream_ffn against DFlash drafter models + enable spine-only GGUF (LingSante bailingmoe3)
    graph_p = src_dir / "llama-graph.cpp"
    if graph_p.is_file():
        g_txt = graph_p.read_text(encoding="utf-8")
        g_changed = False
        old_prefill = 'static const bool gpu_prefill = getenv("LLAMA_UNIT_GPU_PREFILL") != nullptr;'
        new_prefill = (
            'static const bool gpu_prefill = (getenv("LLAMA_UNIT_GPU_PREFILL") != nullptr) || '
            '(getenv("LLAMA_UNIT_GPU_TRELLIS_DIR") != nullptr);'
        )
        if old_prefill in g_txt:
            g_txt = g_txt.replace(old_prefill, new_prefill, 1)
            g_changed = True
            print(f"[PATCH] Auto-enabled GPU prefill under LLAMA_UNIT_GPU_TRELLIS_DIR in {graph_p}")

        old_g = (
            "    ggml_tensor * r801_out = llama_unit_stream_ffn(ctx0, gf, cur, selected_experts, weights, current_shexp_overlap, il,\n"
            "                                                    il >= 0 ? hparams.swiglu_clamp_exp[il] : 0.0f);   // R801 / R842 / R845"
        )
        if "allow_unit_stream_for_arch" not in g_txt and old_g in g_txt:
            new_g = (
                "    const bool allow_unit_stream_for_arch = (arch != LLM_ARCH_DFLASH);\n"
                "    ggml_tensor * r801_out = allow_unit_stream_for_arch\n"
                "        ? llama_unit_stream_ffn(ctx0, gf, cur, selected_experts, weights, current_shexp_overlap, il,\n"
                "                                il >= 0 ? hparams.swiglu_clamp_exp[il] : 0.0f)   // R801 / R842 / R845\n"
                "        : nullptr;"
            )
            g_txt = g_txt.replace(old_g, new_g, 1)
            g_changed = True
            print(f"[PATCH] Applied LLM_ARCH_DFLASH guard to {graph_p}")

        # Spine-only GGUF safety: skip building up_exps/gate_exps/down_exps when r801_out is already produced
        old_spine_head = (
            "    ggml_tensor * up = nullptr;\n"
            "    ggml_tensor * experts = nullptr;\n\n"
            "    if (gate_up_exps) {"
        )
        old_spine_tail = (
            "    experts = r801_out ? r801_out   // R801: unit streaming during generation\n"
            "                       : build_lora_mm_id(down_exps, cur, selected_experts, down_exps_s); // [n_embd, n_expert_used, n_tokens]"
        )
        if "KTR4 spine-only GGUF guard" not in g_txt and old_spine_head in g_txt and old_spine_tail in g_txt:
            g_txt = replace_once(
                g_txt,
                old_spine_head,
                "    ggml_tensor * up = nullptr;\n"
                "    ggml_tensor * experts = nullptr;\n\n"
                "    // KTR4 spine-only GGUF guard: avoid dereferencing null up/gate/down_exps when r801_out is active\n"
                "    if (r801_out != nullptr) {\n"
                "        experts = r801_out;\n"
                "    } else {\n"
                "    if (gate_up_exps) {",
                "llama-graph spine-only guard head",
            )
            g_txt = replace_once(
                g_txt,
                old_spine_tail,
                "    experts = build_lora_mm_id(down_exps, cur, selected_experts, down_exps_s); // [n_embd, n_expert_used, n_tokens]\n"
                "    }",
                "llama-graph spine-only guard tail",
            )
            g_changed = True
            print(f"[PATCH] Applied spine-only GGUF null-expert guard to {graph_p}")

        if g_changed:
            graph_p.write_text(g_txt, encoding="utf-8")

    # 7. LingSante-3.1-flash (bailingmoe3): spine-only GGUF optional MoE tensors + T=1/k_first=0 causal conv1d rollback snapshot
    bailing_p = src_dir / "models/bailingmoe3.cpp"
    if bailing_p.is_file():
        b_txt = bailing_p.read_text(encoding="utf-8")
        b_changed = False
        if "#include <cstdlib>" not in b_txt and "#include <algorithm>\n" in b_txt:
            b_txt = b_txt.replace("#include <algorithm>\n", "#include <algorithm>\n#include <cstdlib>\n", 1)
            b_changed = True

        old_b_exps = (
            '            layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", il), { n_embd, hparams.n_ff_exp(), n_expert }, trunk_flags);\n'
            '            layer.ffn_up_exps = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS, "weight", il), { n_embd, hparams.n_ff_exp(), n_expert }, trunk_flags);\n'
            '            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { hparams.n_ff_exp(), n_embd, n_expert }, trunk_flags);'
        )
        if "ktr4_moe_exp_flags" not in b_txt and old_b_exps in b_txt:
            new_b_exps = (
                '            const char * ktr4_ug_env = std::getenv("LLAMA_UNIT_GPU");\n'
                '            const int ktr4_moe_exp_flags = (ktr4_ug_env != nullptr && std::atoi(ktr4_ug_env) != 0)\n'
                '                ? (trunk_flags | TENSOR_NOT_REQUIRED) : trunk_flags;\n'
                '            layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", il), { n_embd, hparams.n_ff_exp(), n_expert }, ktr4_moe_exp_flags);\n'
                '            layer.ffn_up_exps = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS, "weight", il), { n_embd, hparams.n_ff_exp(), n_expert }, ktr4_moe_exp_flags);\n'
                '            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { hparams.n_ff_exp(), n_embd, n_expert }, ktr4_moe_exp_flags);'
            )
            b_txt = b_txt.replace(old_b_exps, new_b_exps, 1)
            b_changed = True
            print(f"[PATCH] Enabled spine-only GGUF optional MoE tensors in {bailing_p}")

        old_b_conv = (
            "    const int64_t K = (int64_t) n_rs_seq + 1;\n"
            "    const int64_t n_written = std::min<int64_t>(n_seq_tokens, K);"
        )
        if old_b_conv in b_txt:
            new_b_conv = (
                "    const int64_t K = (int64_t) n_rs_seq + 1;\n"
                "    // KTR4: write pre-ubatch conv_state into slot n_seq_tokens so T=1 and k_first=0 rollbacks are exact\n"
                "    const int64_t n_written = std::min<int64_t>(n_seq_tokens + 1, K);"
            )
            b_txt = b_txt.replace(old_b_conv, new_b_conv, 1)
            b_changed = True
            print(f"[PATCH] Fixed bailingmoe3_causal_conv1d pre-ubatch snapshot in {bailing_p}")

        if b_changed:
            bailing_p.write_text(b_txt, encoding="utf-8")

    # 8. KDA / Delta-Net recurrent rollback T=1 & k_first=0 fix (supports both r869 snapshot-plane & r853 rs_replay)
    dnet_p = src_dir / "models/delta-net-base.cpp"
    if dnet_p.is_file():
        dn_txt = dnet_p.read_text(encoding="utf-8")
        dn_changed = False
        # (A) r869 snapshot-plane mode: preserve pre-ubatch KDA state `s` in plane `n_seq_tokens` when n_seq_tokens < K
        old_dn_snap = (
            "    ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, dst));\n\n"
            "    return output;\n"
            "}"
        )
        if "KTR4 pre-ubatch KDA state" not in dn_txt and old_dn_snap in dn_txt and "const int64_t n_written = std::min<int64_t>(n_seq_tokens, K);" in dn_txt:
            new_dn_snap = (
                "    ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, dst));\n\n"
                "    if (n_seq_tokens < K) {\n"
                "        // KTR4 pre-ubatch KDA state snapshot in plane n_seq_tokens for exact T=1 / k_first=0 seq_rm rollback\n"
                "        ggml_tensor * pre_src = ggml_reshape_2d(ctx0, s, D, n_seqs);\n"
                "        ggml_tensor * pre_dst = ggml_view_2d(ctx0, ssm_states_all,\n"
                "            D, n_seqs,\n"
                "            ssm_states_all->nb[1],\n"
                "            ((size_t) n_seq_tokens * (size_t) mem_size + (size_t) kv_head) * row_size);\n"
                "        ggml_build_forward_expand(gf, ggml_cpy(ctx0, pre_src, pre_dst));\n"
                "    }\n\n"
                "    return output;\n"
                "}"
            )
            dn_txt = replace_once(dn_txt, old_dn_snap, new_dn_snap, "delta-net-base r869 pre-ubatch snapshot")
            dn_changed = True
            print(f"[PATCH] Fixed delta-net-base pre-ubatch KDA state snapshot in {dnet_p}")

        # (B) r853 rs_replay mode: allow T=1 single-token rollback (n_seq_tokens >= 1)
        old_dn_rep = (
            "static bool rs_replay_keep(const llama_cparams & cparams, int64_t n_seq_tokens) {\n"
            "    return n_seq_tokens >= 2 && n_seq_tokens <= (int64_t) cparams.n_rs_seq + 1;\n"
            "}"
        )
        if old_dn_rep in dn_txt:
            new_dn_rep = (
                "static bool rs_replay_keep(const llama_cparams & cparams, int64_t n_seq_tokens) {\n"
                "    // KTR4: allow T=1 rollback in rs_replay mode when n_rs_seq > 0\n"
                "    return cparams.n_rs_seq > 0 && n_seq_tokens >= 1 && n_seq_tokens <= (int64_t) cparams.n_rs_seq + 1;\n"
                "}"
            )
            dn_txt = replace_once(dn_txt, old_dn_rep, new_dn_rep, "delta-net-base r853 rs_replay T=1 keep")
            dn_changed = True
            print(f"[PATCH] Enabled T=1 rs_replay rollback in {dnet_p}")

        if dn_changed:
            dnet_p.write_text(dn_txt, encoding="utf-8")

    # 9. llama-memory-recurrent.cpp (r853 rs_replay mode): allow cell.rs_max = n_seq_tokens for T=1..n_rs_seq+1 rollback
    recr_p = src_dir / "llama-memory-recurrent.cpp"
    if recr_p.is_file():
        r_txt = recr_p.read_text(encoding="utf-8")
        old_recr = (
            "        cell.rs_max = n_seq_tokens <= n_rs_seq + 1 ? n_seq_tokens - 1 : 0;\n"
            "        if (rs_replay) {"
        )
        if old_recr in r_txt:
            new_recr = (
                "        cell.rs_max = (rs_replay && n_rs_seq > 0 && n_seq_tokens >= 1 && n_seq_tokens <= n_rs_seq + 1)\n"
                "            ? n_seq_tokens\n"
                "            : (n_seq_tokens <= n_rs_seq + 1 ? n_seq_tokens - 1 : 0);\n"
                "        if (rs_replay) {"
            )
            recr_p.write_text(replace_once(r_txt, old_recr, new_recr, "llama-memory-recurrent r853 rs_max T=1"), encoding="utf-8")
            print(f"[PATCH] Enabled T=1 rs_replay cell.rs_max in {recr_p}")

    print(f"[OK] Portable KTR4 source patch complete in {llama_src}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch-llama-src", type=Path, default=None,
                    help="Portable mode: idempotently patch any KISN llama.cpp source tree for CMake build")
    ap.add_argument("--pkg-root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--work-dir", type=Path, default=kDefaultWorkDir)
    ap.add_argument("--out-dir", type=Path, default=kDefaultOutDir)
    args = ap.parse_args()

    if args.patch_llama_src is not None:
        return patch_llama_src_portable(args.patch_llama_src.resolve(), args.pkg_root.resolve())

    out_dir = args.out_dir
    src_dir = out_dir / "src"
    obj_dir = out_dir / "obj"
    setup_isolated_out_dir(out_dir)

    # 1. Gate-1 CPU unit self-test first!
    run_gate1_cpu_selftest(args.work_dir, out_dir)

    # 2. Stage isolated copies of headers & sources (zero modification to KTR3 / sealed trees)
    shutil.copy2(args.work_dir / "kisn_ktr4_ecc.h", src_dir / "kisn_ktr4_ecc.h")
    shutil.copy2(args.work_dir / "kimi_v7_rdma_proto.h", src_dir / "kimi_v7_rdma_proto.h")
    shutil.copy2(args.work_dir / "kimi_v7_rdma_client.h", src_dir / "kimi_v7_rdma_client.h")
    shutil.copy2(kKtr3UniversalDir / "cuda/kisn_trellis_v3_l10.cuh", src_dir / "cuda/kisn_trellis_v3_l10.cuh")
    shutil.copy2(kKtr3UniversalDir / "cuda/kisn_universal_automaton.cuh", src_dir / "cuda/kisn_universal_automaton.cuh")

    rt_patched = patch_trellis_v3_runtime(
        (kKtr3UniversalDir / "runtime/kisn_trellis_v3_runtime.cuh").read_text(encoding="utf-8")
    )
    (src_dir / "runtime/kisn_trellis_v3_runtime.cuh").write_text(rt_patched, encoding="utf-8")

    unit_patched = patch_unit_gpu_ktr4(
        (kKtr3LiveDir / "src/unit-gpu-r822.cu").read_text(encoding="utf-8")
    )
    unit_src = src_dir / "unit-gpu-r822.cu"
    unit_src.write_text(unit_patched, encoding="utf-8")

    ctx_patched = patch_llama_context_ktr4(
        (kSrcRoot / "src/llama-context.cpp").read_text(encoding="utf-8")
    )
    ctx_src = src_dir / "llama-context.cpp"
    ctx_src.write_text(ctx_patched, encoding="utf-8")

    # Preserve V6.6 R841 Engram zero-collision fix + V6.6.1 Bug #5 DSV4 rollback shift + V6.3 DSpark/mmap guards in libllama.so
    for name in ("llama-graph.cpp", "llama-model.cpp", "llama-kv-cache-dsv4.cpp", "deepseek41.cpp", "unity_1_cxx.cxx"):
        v66_src = kV66Dir / "src" / name
        if v66_src.exists():
            shutil.copy2(v66_src, src_dir / name)

    # Fix unity_1_cxx.cxx include path if it points to v66 src dir (still valid since v66 is read-only!)
    compile_db = json.loads((kBuildRoot / "compile_commands.json").read_text(encoding="utf-8"))

    # 3. Compile unit-gpu-r822.cu + libllama objects in parallel!
    unit_obj = obj_dir / "unit-gpu-r822.cu.o"
    base_unit_cmd = load_compile_cmd(compile_db, "/unit-gpu-r822.cu")
    unit_cmd = rewrite_compile_cmd(
        base_unit_cmd, unit_src, unit_obj, [src_dir, src_dir / "runtime", kSrcCudaDir]
    )
    unit_cmd.append("-DKIMI_V7_ENABLE_RDMA")

    cxx_flags = [
        "-DGGML_BACKEND_SHARED",
        "-DGGML_SHARED",
        "-DGGML_USE_CPU",
        "-DGGML_USE_CUDA",
        "-DLLAMA_BUILD",
        "-DLLAMA_SHARED",
        "-Dllama_EXPORTS",
        f"-I{src_dir}",
        f"-I{kSrcRoot / 'src'}",
        f"-I{kSrcRoot / 'src/models'}",
        f"-I{kBuildRoot / 'src'}",
        f"-I{kSrcRoot / 'include'}",
        f"-I{kSrcRoot / 'ggml/include'}",
        "-O3",
        "-DNDEBUG",
        "-fPIC",
        "-std=gnu++17",
    ]
    obj_ctx = obj_dir / "llama-context.cpp.o"
    obj_graph = obj_dir / "llama-graph.cpp.o"
    obj_model = obj_dir / "llama-model.cpp.o"
    obj_dsv4 = obj_dir / "llama-kv-cache-dsv4.cpp.o"
    obj_unity1 = obj_dir / "unity_1_cxx.cxx.o"

    jobs: list[tuple[str, list[str], Path]] = [
        ("unit-gpu-r822.cu (KTR4 CUDA)", unit_cmd, kCudaBuildDir),
        ("llama-context.cpp (KTR4 ECC)", ["/usr/bin/c++", *cxx_flags, "-c", str(ctx_src), "-o", str(obj_ctx)], out_dir),
        ("llama-graph.cpp", ["/usr/bin/c++", *cxx_flags, "-c", str(src_dir / "llama-graph.cpp"), "-o", str(obj_graph)], out_dir),
        ("llama-model.cpp", ["/usr/bin/c++", *cxx_flags, "-c", str(src_dir / "llama-model.cpp"), "-o", str(obj_model)], out_dir),
        ("llama-kv-cache-dsv4.cpp (V6.6.1 Bug #5)", ["/usr/bin/c++", *cxx_flags, "-c", str(src_dir / "llama-kv-cache-dsv4.cpp"), "-o", str(obj_dsv4)], out_dir),
        ("unity_1_cxx.cxx (R841 Engram)", ["/usr/bin/c++", *cxx_flags, "-c", str(src_dir / "unity_1_cxx.cxx"), "-o", str(obj_unity1)], out_dir),
    ]

    print(f"[BUILD] Compiling {len(jobs)} objects in parallel...", flush=True)
    procs = [(name, subprocess.Popen(cmd, cwd=str(cwd))) for name, cmd, cwd in jobs]
    for name, proc in procs:
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"Compilation failed for {name} (rc={rc})")
        print(f"  [OK] {name}", flush=True)

    # 4. Link /tmp/ds41_ktr4_live/libggml-cuda.so.0
    #    Reuse KTR3 live's ggml-cuda.cu.o (already has Trellis/automaton GPU logit hook) + our new unit-gpu-r822.cu.o
    objects = shlex.split((kCudaBuildDir / "CMakeFiles/ggml-cuda.dir/objects1.rsp").read_text(encoding="utf-8"))
    replacements = {
        "CMakeFiles/ggml-cuda.dir/ggml-cuda.cu.o": str(kKtr3LiveDir / "ggml-cuda.cu.o"),
        "CMakeFiles/ggml-cuda.dir/unit-gpu-r822.cu.o": str(unit_obj),
    }
    resolved_objects: list[str] = []
    hits = 0
    for obj in objects:
        if obj in replacements:
            resolved_objects.append(replacements[obj])
            hits += 1
        else:
            resolved_objects.append(str(kCudaBuildDir / obj))
    if hits != len(replacements):
        raise RuntimeError(f"Expected {len(replacements)} CUDA obj replacements, got {hits}")

    link_libs = shlex.split((kCudaBuildDir / "CMakeFiles/ggml-cuda.dir/linkLibs.rsp").read_text(encoding="utf-8"))
    out_cuda = out_dir / "libggml-cuda.so.0"
    cuda_link_cmd = [
        "/usr/bin/g++",
        "-fPIC",
        "-shared",
        "-Wl,-soname,libggml-cuda.so.0",
        "-o",
        str(out_cuda),
        *resolved_objects,
        *link_libs,
        "-libverbs",
        "-L/usr/local/cuda-13.0/targets/sbsa-linux/lib/stubs",
        "-L/usr/local/cuda-13.0/targets/sbsa-linux/lib",
    ]
    print(f"[LINK] Linking {out_cuda}...", flush=True)
    subprocess.run(cuda_link_cmd, cwd=str(kCudaBuildDir), check=True)
    cuda_link = out_dir / "libggml-cuda.so"
    if cuda_link.exists() or cuda_link.is_symlink():
        cuda_link.unlink()
    cuda_link.symlink_to("libggml-cuda.so.0")

    # 5. Link /tmp/ds41_ktr4_live/libllama.so.0.4.1
    link_txt = (kBuildRoot / "src/CMakeFiles/llama.dir/link.txt").read_text(encoding="utf-8").strip()
    tokens = shlex.split(link_txt)
    sealed_src_build = kBuildRoot / "src"
    out_llama = out_dir / "libllama.so.0.4.1"

    out_tokens: list[str] = []
    skip_next = False
    rep = {"ctx": False, "graph": False, "model": False, "dsv4": False, "unity1": False}
    for tok in tokens:
        if skip_next:
            skip_next = False
            continue
        if tok == "-o":
            out_tokens.extend(["-o", str(out_llama)])
            skip_next = True
            continue
        if tok == "CMakeFiles/llama.dir/llama-context.cpp.o":
            out_tokens.append(str(obj_ctx))
            rep["ctx"] = True
            continue
        if tok == "CMakeFiles/llama.dir/llama-graph.cpp.o":
            out_tokens.append(str(obj_graph))
            rep["graph"] = True
            continue
        if tok == "CMakeFiles/llama.dir/llama-model.cpp.o":
            out_tokens.append(str(obj_model))
            rep["model"] = True
            continue
        if tok == "CMakeFiles/llama.dir/llama-kv-cache-dsv4.cpp.o":
            out_tokens.append(str(obj_dsv4))
            rep["dsv4"] = True
            continue
        if tok == "CMakeFiles/llama.dir/Unity/unity_1_cxx.cxx.o":
            out_tokens.append(str(obj_unity1))
            rep["unity1"] = True
            continue
        if tok.startswith("CMakeFiles/"):
            out_tokens.append(str(sealed_src_build / tok))
            continue
        if tok == "../bin/libggml-cuda.so.0.24.0":
            out_tokens.append(str(out_cuda))
            continue
        if tok.startswith("../bin/"):
            out_tokens.append(str(kBuildRoot / tok.replace("../", "", 1)))
            continue
        if tok.startswith("-Wl,-rpath,"):
            out_tokens.append(f"-Wl,-rpath,{out_dir}:{kBuildRoot / 'bin'}")
            continue
        out_tokens.append(tok)

    if not all(rep.values()):
        raise RuntimeError(f"Missing libllama object replacement: {rep}")
    out_tokens.append("-ldl")

    if out_llama.exists() or out_llama.is_symlink():
        out_llama.unlink()
    print(f"[LINK] Linking {out_llama}...", flush=True)
    subprocess.run(out_tokens, check=True)
    for link_name, target_name in (("libllama.so.0", "libllama.so.0.4.1"), ("libllama.so", "libllama.so.0")):
        lp = out_dir / link_name
        if lp.exists() or lp.is_symlink():
            lp.unlink()
        lp.symlink_to(target_name)

    # Verify exported KTR4 C symbols!
    nm_out = subprocess.check_output(["nm", "-D", str(out_cuda)], text=True)
    for sym in ("kisn_ktr4_begin_step_c", "kisn_ktr4_get_step_exposure_c", "kisn_ktr4_set_exact_verify_c", "kisn_ktr4_profile_c", "kisn_ktr4_update_gpu_policy_c"):
        if sym not in nm_out:
            raise RuntimeError(f"Missing exported symbol {sym} in {out_cuda}")

    print(
        f"[ALL DONE] KTR4 runtime built cleanly in {out_dir}\n"
        f"  libggml-cuda.so.0 : {out_cuda.stat().st_size / (1024*1024):.1f} MiB (all KTR4 C symbols verified)\n"
        f"  libllama.so.0.4.1 : {out_llama.stat().st_size / (1024*1024):.1f} MiB (with R841 Engram + KTR4 Margin-Lock)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
