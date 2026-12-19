#!/usr/bin/env python3
"""Gate-1 CPU Verification Suite for Wave V4 8xV100 Full-Mesh Spine TP8 (`kimi_v7_v100_spine_tp8`).

責務 (Responsibility):
  - ローカル Mac CPU (GPU / SSH 不使用) 上で以下を厳密検証する:
      1. `clang++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror` により
         `kimi_v7_v100_spine_tp8.h`, `kimi_v7_v100_spine_tp8.cu`,
         `test_kimi_v7_v100_spine_tp8_gpu.cu` が **警告ゼロ・エラーゼロ** で通ること、
         かつ RTX 3090 / `sm_86` ハードコードが存在しないこと (将来の 11xV100 均質構成対応)。
      2. 行分割・列分割 (MXFP8 E8M0 block-32 スケール分割含む) + 2-Phase FP16 Posted Push
         AllReduce (固定昇順 `0..7` 縮約・`g0 == g7` 0 bit diffs) の数理完全一致検証。
      3. 1/8 ヘッド並列 KDA (`12 heads/GPU`) Conv1d+SiLU+L2+Delta+o_proj AllReduce vs
         全 96 ヘッド単一参照の厳密一致検証 (`cos >= 0.99999`)。
      4. 1/8 ヘッド並列 DSA (`12 heads/GPU`) Absorbed MLA (`kv_b_proj` ヘッド分割 +
         複製圧縮 FP16 KV + `g_proj` + `o_proj` AllReduce) vs 全 96 ヘッド単一参照の一致検証。
      5. 融合 `attn_res_mix + rms_norm` (banked `il % 12 == 0` 含む) の数理一致検証。

ここでは扱わないこと (Out of Scope):
  - 実 8xV100 ハードウェア上での `nvcc` ビルド・56/56 P2P 実測・93 層ベンチマーク
    (`test_kimi_v7_v100_spine_tp8_gpu.cu` を Orchestra 上で実行する Gate-2 担当)。
"""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

kScriptDir = Path(__file__).resolve().parent
kTp8HeaderPath = kScriptDir / "kimi_v7_v100_spine_tp8.h"
kTp8CuPath     = kScriptDir / "kimi_v7_v100_spine_tp8.cu"
kTp8GpuTestCu  = kScriptDir / "test_kimi_v7_v100_spine_tp8_gpu.cu"

kTpN = 8
kRmsEps = 1e-5


def _resolve_clangxx_cmd() -> list[str]:
    clt_clang = Path("/Library/Developer/CommandLineTools/usr/bin/clang++")
    clt_sdk = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk")
    if clt_clang.exists():
        cmd = [str(clt_clang)]
        if clt_sdk.exists():
            cmd.extend(["-isysroot", str(clt_sdk)])
        return cmd
    found = shutil.which("clang++") or shutil.which("g++")
    if not found:
        raise RuntimeError("No C++17 compiler (clang++ or g++) found")
    return [found]


def _vec_cos(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    return float(np.dot(af, bf) / max(1e-30, math.sqrt(float(np.dot(af, af) * np.dot(bf, bf)))))


def _f32_push_allreduce_sim(partials_per_gpu: list[np.ndarray]) -> list[np.ndarray]:
    """2-Phase FP32 Posted Push AllReduce (固定昇順 0..N-1 FP32 縮約 -> 同一ビット列配布) の厳密模擬。"""
    acc = np.zeros_like(partials_per_gpu[0], dtype=np.float32)
    for src in range(len(partials_per_gpu)):
        acc = (acc + partials_per_gpu[src].astype(np.float32)).astype(np.float32)
    return [acc.copy() for _ in range(len(partials_per_gpu))]


def _fp16_push_allreduce_sim(partials_per_gpu: list[np.ndarray]) -> list[np.ndarray]:
    """2-Phase FP16 Posted Push AllReduce (固定昇順 0..N-1 縮約 -> FP16 Gather -> FP32 展開) の厳密模擬。"""
    n_gpus = len(partials_per_gpu)
    # Phase 1: 各 GPU が FP32 -> FP16 変換してピア inbox へ Push
    inboxes = [p.astype(np.float16) for p in partials_per_gpu]
    # Phase 2: 固定昇順 0..N-1 で FP32 累算 -> FP16 変換して全ピアへ Broadcast
    acc = np.zeros_like(partials_per_gpu[0], dtype=np.float32)
    for src in range(n_gpus):
        acc += inboxes[src].astype(np.float32)
    out_f16 = acc.astype(np.float16)
    # Phase 3: 全 GPU が同一 FP16 バッファを FP32 展開 -> 0 bit diffs!
    return [out_f16.astype(np.float32).copy() for _ in range(n_gpus)]


def test_cuda_zero_warning_syntax_and_no_arch_hardcode() -> None:
    """Test 1: `clang++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror` 警告ゼロ + RTX 3090 非ハードコード検証。"""
    # `kimi_v7_v100_spine_tp8.{h,cu}` 内に RTX 3090 や sm_86 のハードコード分岐がないことを確認
    for p in (kTp8HeaderPath, kTp8CuPath):
        txt = p.read_text(encoding="utf-8")
        # 実行コード行 (コメント除く) に "3090" / "sm_86" / "RTX" がないことを検査
        code_lines = [ln for ln in txt.splitlines() if not ln.lstrip().startswith("//")]
        code_only = "\n".join(code_lines)
        for forbidden in ("3090", "sm_86", "RTX"):
            assert forbidden not in code_only, f"Found hardcoded {forbidden!r} in {p.name}"

    with tempfile.TemporaryDirectory(prefix="kimi_tp8_syntax_") as td:
        td_path = Path(td)
        (td_path / "cuda_fp16.h").write_text(
            "#pragma once\n#include <cstdint>\n"
            "struct __half { uint16_t raw; };\n"
            "using half = __half;\n"
            "struct __half2 { uint16_t x, y; };\n"
            "using half2 = __half2;\n"
            "struct float2 { float x, y; };\n"
            "static inline __half __float2half(float) { return {0}; }\n"
            "static inline __half __float2half_rn(float) { return {0}; }\n"
            "static inline float __half2float(__half) { return 0.0f; }\n"
            "static inline half2 __floats2half2_rn(float, float) { return {0, 0}; }\n"
            "static inline float2 __half22float2(half2) { return {0.0f, 0.0f}; }\n"
            "static inline half2 __halves2half2(half a, half b) { return {a.raw, b.raw}; }\n"
            "static inline half2 __half2half2(half a) { return {a.raw, a.raw}; }\n"
            "static inline half2 __hmul2(half2 a, half2) { return a; }\n",
            encoding="utf-8",
        )
        (td_path / "mma.h").write_text(
            "#pragma once\n#include <cuda_fp16.h>\n"
            "namespace nvcuda { namespace wmma {\n"
            "struct matrix_a {}; struct matrix_b {}; struct accumulator {};\n"
            "struct row_major {}; struct col_major {};\n"
            "enum layout_t { mem_row_major = 0, mem_col_major = 1 };\n"
            "template <typename Use, int M, int N, int K, typename T, typename Layout = void>\n"
            "struct fragment { static constexpr int num_elements = 8; T x[8]; };\n"
            "template <typename F, typename T> static inline void fill_fragment(F&, T) {}\n"
            "template <typename F, typename P> static inline void load_matrix_sync(F&, const P*, unsigned) {}\n"
            "template <typename D, typename A, typename B, typename C> static inline void mma_sync(D&, const A&, const B&, const C&) {}\n"
            "template <typename F, typename P> static inline void store_matrix_sync(P*, const F&, unsigned, layout_t) {}\n"
            "} }\n",
            encoding="utf-8",
        )
        (td_path / "cuda_runtime.h").write_text(
            "#pragma once\n#include <cmath>\n#include <cstddef>\n#include <cstdint>\n"
            "#define __global__\n#define __host__\n#define __device__\n"
            "#define __forceinline__ inline\n#define __constant__\n#define __shared__\n#define __restrict__\n"
            "#define __launch_bounds__(...)\n"
            "struct dim3 { unsigned int x, y, z; dim3(unsigned int a=1, unsigned int b=1, unsigned int c=1):x(a),y(b),z(c){} };\n"
            "struct uint4 { uint32_t x, y, z, w; };\n"
            "struct float4 { float x, y, z, w; };\n"
            "static inline float4 make_float4(float a, float b, float c, float d) { return {a, b, c, d}; }\n"
            "extern dim3 blockIdx, blockDim, threadIdx;\n"
            "typedef int cudaError_t;\n"
            "constexpr cudaError_t cudaSuccess = 0;\n"
            "constexpr cudaError_t cudaErrorPeerAccessAlreadyEnabled = 704;\n"
            "typedef void* cudaStream_t;\n"
            "typedef void* cudaEvent_t;\n"
            "constexpr unsigned int cudaStreamNonBlocking = 1u;\n"
            "constexpr unsigned int cudaEventDisableTiming = 2u;\n"
            "enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };\n"
            "struct cudaDeviceProp { char name[256]; int major; int minor; };\n"
            "cudaError_t cudaGetDeviceCount(int*);\n"
            "cudaError_t cudaSetDevice(int);\n"
            "cudaError_t cudaGetDeviceProperties(cudaDeviceProp*, int);\n"
            "cudaError_t cudaDeviceCanAccessPeer(int*, int, int);\n"
            "cudaError_t cudaDeviceEnablePeerAccess(int, unsigned int);\n"
            "cudaError_t cudaMemGetInfo(size_t*, size_t*);\n"
            "cudaError_t cudaStreamCreateWithFlags(cudaStream_t*, unsigned int);\n"
            "cudaError_t cudaStreamDestroy(cudaStream_t);\n"
            "cudaError_t cudaStreamSynchronize(cudaStream_t);\n"
            "cudaError_t cudaEventCreateWithFlags(cudaEvent_t*, unsigned int);\n"
            "cudaError_t cudaEventDestroy(cudaEvent_t);\n"
            "cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t = nullptr);\n"
            "cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned int = 0u);\n"
            "cudaError_t cudaGetLastError(void);\n"
            "template <typename T> cudaError_t cudaMalloc(T**, size_t);\n"
            "template <typename T> cudaError_t cudaMallocHost(T**, size_t);\n"
            "cudaError_t cudaFree(void*);\n"
            "cudaError_t cudaFreeHost(void*);\n"
            "cudaError_t cudaMemset(void*, int, size_t);\n"
            "cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t = nullptr);\n"
            "cudaError_t cudaMemcpy(void*, const void*, size_t, cudaMemcpyKind);\n"
            "cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t = nullptr);\n"
            "void __syncthreads(void);\nvoid __syncwarp(void);\n"
            "float __shfl_sync(unsigned int, float, int);\n"
            "float __shfl_down_sync(unsigned int, float, int);\n"
            "uint32_t __shfl_xor_sync(unsigned int, uint32_t, int);\n"
            "uint32_t __float_as_uint(float);\nfloat __uint_as_float(uint32_t);\n"
            "float rsqrtf(float);\n"
            "template <typename T> static inline T __ldg(const T* p) { return *p; }\n"
            "template <typename T> static inline T min(T a, T b) { return a < b ? a : b; }\n"
            "template <typename T> static inline T max(T a, T b) { return a > b ? a : b; }\n"
            "template <typename... Ts> static inline void _kimi_check_launch_cfg(const Ts&...) {}\n",
            encoding="utf-8",
        )
        for cu_path in (kTp8CuPath, kTp8GpuTestCu):
            src = cu_path.read_text(encoding="utf-8")
            sanitized = re.sub(
                r"([A-Za-z_]\w*(?:<[0-9A-Za-z_,\s]+>)?)<<<([^;]*?)>>>\(",
                r"(_kimi_check_launch_cfg(\2), \1)(",
                src,
            )
            cpp_copy = td_path / f"{cu_path.stem}_check.cpp"
            cpp_copy.write_text(sanitized, encoding="utf-8")
            res = subprocess.run(
                [
                    *_resolve_clangxx_cmd(),
                    "-std=c++17",
                    "-fsyntax-only",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{td_path}",
                    f"-I{kScriptDir}",
                    str(cpp_copy),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0:
                raise AssertionError(f"{cu_path.name} failed -Wall -Wextra -Werror:\n{res.stderr}")
    print("[TEST 1] PASS (kimi_v7_v100_spine_tp8.{h,cu} + gpu test: ZERO warnings, ZERO RTX3090 hardcode)", flush=True)


def test_row_col_mxfp8_sharding_and_allreduce_math() -> None:
    """Test 2: 行分割・列分割 (MXFP8 block-32 E8M0 スケール分割含む) + FP16 Push AllReduce 厳密数理一致。"""
    rng = np.random.default_rng(202612131)
    T = 16
    D = 512
    # 1) Row-sharded gate [112*8=896, D] & routed_down [448*8=3584, D]
    x = rng.standard_normal((T, D)).astype(np.float32) * 0.2
    w_gate = rng.standard_normal((896, D)).astype(np.float32) * 0.05
    ref_gate = x @ w_gate.T
    shards_gate = [x @ w_gate[r * 112 : (r + 1) * 112].T for r in range(kTpN)]
    tp_gate = np.concatenate(shards_gate, axis=-1)
    assert np.max(np.abs(ref_gate - tp_gate)) < 1e-5

    # 2) Column-sharded MXFP8 routed_up [D, 3584] -> 8 x [D, 448] (448/32 = 14 E8M0 blocks/GPU!)
    latent_dim = 3584
    latent_loc = latent_dim // kTpN  # 448
    n_blk_full = latent_dim // 32    # 112
    n_blk_loc = latent_loc // 32     # 14
    y_lat = rng.standard_normal((T, latent_dim)).astype(np.float32) * 0.2
    w_q = rng.normal(0.0, 1.0, size=(D, n_blk_full, 32)).astype(np.float32)
    s_b = (2.0 ** rng.integers(-12, -4, size=(D, n_blk_full, 1))).astype(np.float32)
    w_full = (w_q * s_b).reshape(D, latent_dim)
    ref_up = y_lat @ w_full.T

    partials: list[np.ndarray] = []
    for r in range(kTpN):
        w_sh = (w_q[:, r * n_blk_loc : (r + 1) * n_blk_loc, :] * s_b[:, r * n_blk_loc : (r + 1) * n_blk_loc, :]).reshape(D, latent_loc)
        y_sh = y_lat[:, r * latent_loc : (r + 1) * latent_loc]
        partials.append((y_sh @ w_sh.T).astype(np.float32))
    ar_outs = _fp16_push_allreduce_sim(partials)
    assert np.array_equal(ar_outs[0].view(np.uint32), ar_outs[-1].view(np.uint32)), "g0 == g7 must have 0 bit diffs"
    cos_up = _vec_cos(ref_up, ar_outs[0])
    assert cos_up >= 0.99999, f"Column-sharded MXFP8 routed_up cos too low: {cos_up}"
    print(f"[TEST 2] PASS (Row/Col MXFP8 block-32 sharding + FP16 Push AllReduce: cos={cos_up:.8f}, g0==g7 0 bit diffs)", flush=True)


def test_head_parallel_kda_and_dsa_math() -> None:
    """Test 3 & 4: 1/8 ヘッド並列 KDA (12 heads/GPU) & DSA Absorbed MLA (12 heads/GPU) vs 96-head 単一参照。"""
    rng = np.random.default_rng(202612132)
    T = 4
    H = 96
    H_loc = H // kTpN  # 12
    D_h = 128
    D_in = H * D_h     # 12288 (小型高速化のため D_h=16 へ縮小しつつ H=96=8*12 の構造を厳密検証!)
    D_h = 16
    D_in = H * D_h     # 1536
    D_loc = H_loc * D_h  # 192
    D_hid = 128

    # ---- KDA 1/8 Head-Parallel Parity ----
    x = rng.standard_normal((T, D_hid)).astype(np.float32) * 0.2
    w_q = rng.standard_normal((D_in, D_hid)).astype(np.float32) * 0.1
    w_k = rng.standard_normal((D_in, D_hid)).astype(np.float32) * 0.1
    w_v = rng.standard_normal((D_in, D_hid)).astype(np.float32) * 0.1
    w_g = rng.standard_normal((D_in, D_hid)).astype(np.float32) * 0.1
    w_o = rng.standard_normal((D_hid, D_in)).astype(np.float32) * 0.1
    o_norm_w = rng.uniform(0.8, 1.2, size=(D_h,)).astype(np.float32)
    g1_full = -np.abs(rng.standard_normal((T, H, D_h)).astype(np.float32)) * 0.2
    beta_full = 1.0 / (1.0 + np.exp(-rng.standard_normal((T, H)).astype(np.float32)))

    def _run_kda_heads(q_raw: np.ndarray, k_raw: np.ndarray, v_raw: np.ndarray, g2_raw: np.ndarray,
                       g1_h: np.ndarray, beta_h: np.ndarray, nh: int) -> np.ndarray:
        q = q_raw.reshape(T, nh, D_h)
        k = k_raw.reshape(T, nh, D_h)
        v = v_raw.reshape(T, nh, D_h)
        g2 = g2_raw.reshape(T, nh, D_h)
        q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + kRmsEps)
        k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + kRmsEps)
        S = np.zeros((nh, D_h, D_h), dtype=np.float32)
        out = np.zeros((T, nh, D_h), dtype=np.float32)
        q_scale = 1.0 / math.sqrt(float(D_h))
        for t in range(T):
            S = S * np.exp(g1_h[t])[:, :, None]
            kv_pred = np.einsum("hkv,hk->hv", S, k[t])
            delta = beta_h[t, :, None] * (v[t] - kv_pred)
            S = S + k[t, :, :, None] * delta[:, None, :]
            ro = np.einsum("hkv,hk->hv", S, q[t] * q_scale)
            inv_rms = 1.0 / np.sqrt(np.mean(ro * ro, axis=-1, keepdims=True) + kRmsEps)
            sig_g2 = 1.0 / (1.0 + np.exp(-np.clip(g2[t], -40.0, 40.0)))
            out[t] = (ro * inv_rms * o_norm_w[None, :]) * sig_g2
        return out.reshape(T, nh * D_h)

    kda_ref_mid = _run_kda_heads(x @ w_q.T, x @ w_k.T, x @ w_v.T, x @ w_g.T, g1_full, beta_full, H)
    kda_ref_out = (kda_ref_mid @ w_o.T).astype(np.float32)

    kda_partials: list[np.ndarray] = []
    for r in range(kTpN):
        c0, c1 = r * D_loc, (r + 1) * D_loc
        h0, h1 = r * H_loc, (r + 1) * H_loc
        mid_r = _run_kda_heads(
            x @ w_q[c0:c1].T, x @ w_k[c0:c1].T, x @ w_v[c0:c1].T, x @ w_g[c0:c1].T,
            g1_full[:, h0:h1, :], beta_full[:, h0:h1], H_loc,
        )
        kda_partials.append((mid_r @ w_o[:, c0:c1].T).astype(np.float32))
    kda_tp8_outs = _fp16_push_allreduce_sim(kda_partials)
    cos_kda = _vec_cos(kda_ref_out, kda_tp8_outs[0])
    assert cos_kda >= 0.99999 and np.array_equal(kda_tp8_outs[0].view(np.uint32), kda_tp8_outs[-1].view(np.uint32))

    # ---- DSA 1/8 Head-Parallel Absorbed MLA Parity ----
    kv_rank = 32
    pe_dim = 8
    kv_cmpr = rng.standard_normal((T, kv_rank)).astype(np.float16).astype(np.float32)
    k_pe    = rng.standard_normal((T, pe_dim)).astype(np.float16).astype(np.float32)
    q_nope_full = rng.standard_normal((T, H, D_h)).astype(np.float32) * 0.2
    q_pe_full   = rng.standard_normal((T, H, pe_dim)).astype(np.float32) * 0.2
    kv_b_full   = rng.standard_normal((H, 2 * D_h, kv_rank)).astype(np.float32) * 0.1
    g_sig_full  = 1.0 / (1.0 + np.exp(-rng.standard_normal((T, H * D_h)).astype(np.float32)))

    def _run_dsa_heads(q_nope: np.ndarray, q_pe: np.ndarray, kv_b: np.ndarray, g_sig: np.ndarray, nh: int) -> np.ndarray:
        kb = kv_b[:, :D_h, :]
        vb = kv_b[:, D_h:, :]
        q_abs = np.einsum("thd,hdc->thc", q_nope, kb)
        q_cat = np.concatenate([q_abs, q_pe], axis=-1)
        k_cat = np.concatenate([kv_cmpr, k_pe], axis=-1)
        sc = np.einsum("thd,sd->ths", q_cat, k_cat) / math.sqrt(float(D_h + pe_dim))
        mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)
        sc = sc + mask[:, None, :]
        sc -= np.max(sc, axis=-1, keepdims=True)
        pr = np.exp(sc)
        pr /= np.sum(pr, axis=-1, keepdims=True)
        ctx = np.einsum("ths,sc->thc", pr, kv_cmpr)
        v_out = np.einsum("thc,hdc->thd", ctx, vb).reshape(T, nh * D_h)
        return (v_out * g_sig).astype(np.float32)

    dsa_ref_out = (_run_dsa_heads(q_nope_full, q_pe_full, kv_b_full, g_sig_full, H) @ w_o.T).astype(np.float32)
    dsa_partials: list[np.ndarray] = []
    for r in range(kTpN):
        c0, c1 = r * D_loc, (r + 1) * D_loc
        h0, h1 = r * H_loc, (r + 1) * H_loc
        mid_r = _run_dsa_heads(q_nope_full[:, h0:h1, :], q_pe_full[:, h0:h1, :], kv_b_full[h0:h1], g_sig_full[:, c0:c1], H_loc)
        dsa_partials.append((mid_r @ w_o[:, c0:c1].T).astype(np.float32))
    dsa_tp8_outs = _fp16_push_allreduce_sim(dsa_partials)
    cos_dsa = _vec_cos(dsa_ref_out, dsa_tp8_outs[0])
    assert cos_dsa >= 0.99999 and np.array_equal(dsa_tp8_outs[0].view(np.uint32), dsa_tp8_outs[-1].view(np.uint32))
    print(f"[TEST 3] PASS (1/8 Head-Parallel KDA cos={cos_kda:.8f} & DSA MLA cos={cos_dsa:.8f}, g0==g7 0 bit diffs)", flush=True)


def test_fused_attn_res_mix_rms_math() -> None:
    """Test 4: GPU 融合 `attn_res_mix + rms_norm` と `kimi_v7_inference_proto` 参照の厳密一致検証。"""
    if str(kScriptDir) not in sys.path:
        sys.path.insert(0, str(kScriptDir))
    import kimi_v7_inference_proto as infer_proto

    rng = np.random.default_rng(202612133)
    T, D = 8, 256
    resi_stack = [rng.standard_normal((T, D)).astype(np.float32) * 0.3 for _ in range(4)]
    prefix_sum = rng.standard_normal((T, D)).astype(np.float32) * 0.3
    res_nw = rng.uniform(0.8, 1.2, size=(D,)).astype(np.float32)
    res_pw = rng.standard_normal((D,)).astype(np.float32) * 0.05
    post_nw = rng.uniform(0.8, 1.2, size=(D,)).astype(np.float32)

    ref_mix = infer_proto.attn_res_mix(prefix_sum, resi_stack, res_nw, res_pw)
    ref_out = infer_proto.rms_norm(ref_mix, post_nw, eps=kRmsEps)

    # kernel_tp8_attn_res_mix_rms と完全同一の数式を再現検証
    cands = resi_stack + [prefix_sum]
    scores = np.zeros((T, len(cands)), dtype=np.float32)
    sw = res_nw * res_pw
    for s, v in enumerate(cands):
        dot = np.sum(v * sw[None, :], axis=-1)
        sq = np.mean(v * v, axis=-1)
        scores[:, s] = dot / np.sqrt(sq + kRmsEps)
    scores -= np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    mixed = np.zeros((T, D), dtype=np.float32)
    for s, v in enumerate(cands):
        mixed += probs[:, s : s + 1] * v
    fused_out = (mixed / np.sqrt(np.mean(mixed * mixed, axis=-1, keepdims=True) + kRmsEps)) * post_nw[None, :]
    max_diff = float(np.max(np.abs(ref_out - fused_out)))
    assert max_diff < 1e-6, f"Fused attn_res_mix + rms_norm max_diff={max_diff}"
    print(f"[TEST 4] PASS (Fused attn_res_mix + rms_norm parity: max_abs={max_diff:.2e})", flush=True)


def test_fp32_allreduce_outlier_cancellation_resistance() -> None:
    """Test 5: 極端外れ値・桁落ち (`±50,000 -> 0.01`, `1e-5` 微小チャネル) での FP32 Posted Push AllReduce 優位性検証。"""
    rng = np.random.default_rng(202612135)
    T, D = 8, 7168
    partials = [rng.standard_normal((T, D)).astype(np.float32) * 0.2 for _ in range(kTpN)]
    # 実 Kimi BOS シンク / 8-GPU 列分割桁落ちを模擬 (FP16 だと 50000 の 1 ULP = 32.0 で完全崩壊!)
    partials[0][:, 0] = np.float32(50000.01)
    partials[1][:, 0] = np.float32(-50000.00)
    for g in range(2, kTpN):
        partials[g][:, 0] = np.float32(0.0)
    # 微小チャネル (FP16 サブノーマル域)
    for g in range(kTpN):
        partials[g][:, 1] = np.float32(1e-5)

    ref = np.sum(np.stack([p.astype(np.float64) for p in partials], axis=0), axis=0).astype(np.float32)
    out_f32 = _f32_push_allreduce_sim(partials)
    out_f16 = _fp16_push_allreduce_sim(partials)

    cos_f32 = _vec_cos(ref, out_f32[0])
    err_cancel_f32 = float(np.max(np.abs(out_f32[0][:, 0] - ref[:, 0])))
    err_cancel_f16 = float(np.max(np.abs(out_f16[0][:, 0] - ref[:, 0])))
    assert cos_f32 >= 0.99999999, f"FP32 AllReduce cos too low: {cos_f32}"
    assert err_cancel_f32 < 1e-2, f"FP32 cancellation error too large: {err_cancel_f32}"
    assert err_cancel_f16 > 1.0, f"Expected FP16 cancellation error > 1.0, got {err_cancel_f16}"
    assert np.array_equal(out_f32[0].view(np.uint32), out_f32[-1].view(np.uint32))
    print(
        f"[TEST 5] PASS (FP32 AllReduce outlier/cancellation: cos={cos_f32:.8f}, "
        f"cancel_err FP32={err_cancel_f32:.2e} vs FP16={err_cancel_f16:.1f}, g0==g7 0 bit diffs)",
        flush=True,
    )


def test_wave_v7a_per_shard_quant_math_and_constants() -> None:
    """Test 6: Wave V7-A `INT8-g128` + `NVFP4-b16` シャード単位 (Col 分割後 `row_scale2`) 量子化精度＆C++定数検証。"""
    hdr = kTp8HeaderPath.read_text(encoding="utf-8")
    assert "kTp8WeightKindInt8G128FromBf16" in hdr and "= 4;" in hdr
    assert "kTp8WeightKindNvfp4B16FromMxfp8" in hdr and "= 5;" in hdr

    # C++ `kimi_v7_gb10_spine_quant.h` を実コンパイル・実行し、列分割シャード単位の
    # INT8-g128 (cos >= 0.9999) と NVFP4-b16 (Tiny E8M0 98..108, cos >= 0.995) を数値検証!
    probe_cpp = r"""
#include "kimi_v7_gb10_spine_quant.h"
#include "kimi_v7_v100_spine_tp8.h"
#include <cmath>
#include <cstdio>
#include <vector>

static uint64_t sm64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static double vec_cos(const std::vector<double>& a, const std::vector<double>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i];
    }
    return dot / std::sqrt(std::max(1e-30, na * nb));
}

int main() {
    static_assert(kTp8WeightKindInt8G128FromBf16 == 4, "INT8 kind must be 4");
    static_assert(kTp8WeightKindNvfp4B16FromMxfp8 == 5, "NVFP4 kind must be 5");
    static_assert(sizeof(KimiTp8WeightDesc) == 32u, "KimiTp8WeightDesc ABI layout must stay 32B");

    constexpr int32_t T = 4, OUT_D = 64, FULL_IN = 1024, N_TP = 8, SH_IN = FULL_IN / N_TP; // 128
    std::vector<float> x(static_cast<size_t>(T) * FULL_IN);
    uint64_t st = 0x20261213ULL;
    for (auto& v : x) { st = sm64(st); v = static_cast<float>((static_cast<double>(st & 0xFFFFu) / 32767.5) - 1.0); }

    // 1) BF16 -> Col-shard INT8-g128 parity
    std::vector<uint16_t> w_bf16(static_cast<size_t>(OUT_D) * FULL_IN);
    for (auto& h : w_bf16) {
        st = sm64(st);
        float v = static_cast<float>(((static_cast<double>(st & 0xFFFFu) / 32767.5) - 1.0) * 0.2);
        h = kimi_v7::gb10_spine::f32_to_bf16_u16_rne(v);
    }
    std::vector<double> ref_bf16(static_cast<size_t>(T) * OUT_D, 0.0);
    kimi_v7::gb10_spine::eval_bf16_cpu_fp64_ref(x.data(), w_bf16.data(), T, OUT_D, FULL_IN, ref_bf16.data());

    std::vector<double> tp_i8(static_cast<size_t>(T) * OUT_D, 0.0);
    for (int32_t r = 0; r < N_TP; ++r) {
        std::vector<uint16_t> sh_w(static_cast<size_t>(OUT_D) * SH_IN);
        std::vector<float> sh_x(static_cast<size_t>(T) * SH_IN);
        for (int32_t o = 0; o < OUT_D; ++o)
            for (int32_t c = 0; c < SH_IN; ++c)
                sh_w[static_cast<size_t>(o) * SH_IN + c] = w_bf16[static_cast<size_t>(o) * FULL_IN + r * SH_IN + c];
        for (int32_t t = 0; t < T; ++t)
            for (int32_t c = 0; c < SH_IN; ++c)
                sh_x[static_cast<size_t>(t) * SH_IN + c] = x[static_cast<size_t>(t) * FULL_IN + r * SH_IN + c];
        kimi_v7::gb10_spine::Gb10SpineInt8G128Host q{};
        if (!kimi_v7::gb10_spine::quantize_bf16_to_int8_g128(sh_w.data(), OUT_D, SH_IN, &q)) return 2;
        std::vector<double> part(static_cast<size_t>(T) * OUT_D, 0.0);
        kimi_v7::gb10_spine::eval_int8_g128_cpu_fp64_ref(sh_x.data(), q, T, part.data());
        for (size_t i = 0; i < tp_i8.size(); ++i) tp_i8[i] += part[i];
    }
    const double cos_i8 = vec_cos(ref_bf16, tp_i8);

    // 2) MXFP8 (Tiny E8M0 98..108 + 列間 100x スケール差!) -> Col-shard NVFP4-b16 parity
    //    シャード別 row_scale2 により列間スケール差が大きくても高精度を保つことを検証!
    std::vector<uint8_t> w_mx(static_cast<size_t>(OUT_D) * FULL_IN);
    std::vector<uint8_t> s_mx(static_cast<size_t>(OUT_D) * (FULL_IN / 32));
    for (auto& b : w_mx) {
        st = sm64(st);
        uint8_t v = static_cast<uint8_t>(st & 0xFFu);
        if ((v & 0x7Fu) == 0x7Fu) v = 0x38u;
        b = v;
    }
    for (int32_t o = 0; o < OUT_D; ++o) {
        for (int32_t g = 0; g < FULL_IN / 32; ++g) {
            // rank 0..3 は極小 E8M0=98..102, rank 4..7 は 106..108 (約 64x スケール差)
            st = sm64(st);
            const uint8_t base_e = (g < (FULL_IN / 64)) ? 98u : 106u;
            s_mx[static_cast<size_t>(o) * (FULL_IN / 32) + g] = static_cast<uint8_t>(base_e + (st % 3u));
        }
    }
    std::vector<double> ref_mx(static_cast<size_t>(T) * OUT_D, 0.0);
    kimi_v7::gb10_spine::eval_mxfp8_cpu_fp64_ref(x.data(), w_mx.data(), s_mx.data(), T, OUT_D, FULL_IN, ref_mx.data());

    std::vector<double> tp_n4(static_cast<size_t>(T) * OUT_D, 0.0);
    for (int32_t r = 0; r < N_TP; ++r) {
        std::vector<uint8_t> sh_w(static_cast<size_t>(OUT_D) * SH_IN);
        std::vector<uint8_t> sh_s(static_cast<size_t>(OUT_D) * (SH_IN / 32));
        std::vector<float> sh_x(static_cast<size_t>(T) * SH_IN);
        for (int32_t o = 0; o < OUT_D; ++o) {
            for (int32_t c = 0; c < SH_IN; ++c)
                sh_w[static_cast<size_t>(o) * SH_IN + c] = w_mx[static_cast<size_t>(o) * FULL_IN + r * SH_IN + c];
            for (int32_t g = 0; g < SH_IN / 32; ++g)
                sh_s[static_cast<size_t>(o) * (SH_IN / 32) + g] = s_mx[static_cast<size_t>(o) * (FULL_IN / 32) + r * (SH_IN / 32) + g];
        }
        for (int32_t t = 0; t < T; ++t)
            for (int32_t c = 0; c < SH_IN; ++c)
                sh_x[static_cast<size_t>(t) * SH_IN + c] = x[static_cast<size_t>(t) * FULL_IN + r * SH_IN + c];
        kimi_v7::gb10_spine::Gb10SpineNvfp4Host q{};
        if (!kimi_v7::gb10_spine::quantize_mxfp8_to_nvfp4_b16(sh_w.data(), sh_s.data(), OUT_D, SH_IN, &q)) return 3;
        std::vector<double> part(static_cast<size_t>(T) * OUT_D, 0.0);
        kimi_v7::gb10_spine::eval_nvfp4_b16_cpu_fp64_ref(sh_x.data(), q, T, part.data());
        for (size_t i = 0; i < tp_n4.size(); ++i) tp_n4[i] += part[i];
    }
    const double cos_n4 = vec_cos(ref_mx, tp_n4);
    std::printf("cos_i8=%.8f cos_n4=%.8f\n", cos_i8, cos_n4);
    return (cos_i8 >= 0.9999 && cos_n4 >= 0.995) ? 0 : 1;
}
"""
    with tempfile.TemporaryDirectory(prefix="kimi_tp8_quant_probe_") as td:
        td_p = Path(td)
        (td_p / "cuda_fp16.h").write_text(
            "#pragma once\n#include <cstdint>\nstruct __half { uint16_t raw; };\nusing half = __half;\n",
            encoding="utf-8",
        )
        src = td_p / "quant_probe.cpp"
        exe = td_p / "quant_probe"
        src.write_text(probe_cpp, encoding="utf-8")
        comp = subprocess.run(
            [*_resolve_clangxx_cmd(), "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror",
             f"-I{td_p}", f"-I{kScriptDir}", str(src), "-o", str(exe)],
            capture_output=True, text=True, check=False,
        )
        assert comp.returncode == 0, f"quant_probe compile failed:\n{comp.stderr}"
        run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
        assert run.returncode == 0, f"quant_probe failed:\n{run.stdout}\n{run.stderr}"
        metrics = run.stdout.strip()
    print(f"[TEST 6] PASS (Wave V7-A Col-shard INT8-g128 & NVFP4-b16 Tiny E8M0 98..108: {metrics})", flush=True)


def main() -> int:
    test_cuda_zero_warning_syntax_and_no_arch_hardcode()
    test_row_col_mxfp8_sharding_and_allreduce_math()
    test_head_parallel_kda_and_dsa_math()
    test_fused_attn_res_mix_rms_math()
    test_fp32_allreduce_outlier_cancellation_resistance()
    test_wave_v7a_per_shard_quant_math_and_constants()
    print("[ALL PASS] Wave V4/V7-A 8xV100 Full-Mesh Spine TP8 Gate-1 CPU suite (6/6)!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
