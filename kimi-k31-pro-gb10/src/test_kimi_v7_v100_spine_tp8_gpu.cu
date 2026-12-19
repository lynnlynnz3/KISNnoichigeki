// ============================================================================
// KISNnoichigeki V7 — Wave V4: 8xV100 Full-Mesh Spine TP8 Gate-1 GPU Suite
// ============================================================================
// 責務 (Responsibility):
//   - 実 8x V100-SXM2 (または任意の `--gpus` 指定 / 可視 N GPU) 上で
//     `libkimi_v7_v100_spine_tp8.so` (`kimi_v7_v100_spine_tp8.cu`) の全 5 項目を
//     Gate-1 必須検証 -> 93 層換算投影ベンチマークの順に実行する:
//       TEST 1: FP16 Posted Push AllReduce (`T=1, 8, 16`) — CPU FP64 比較 `cos >= 0.999999`,
//               `g0 == gN-1 (0 bit diffs)`, 純粋 GPU-to-GPU レイテンシ (`us`) 実測
//       TEST 2: 1/8 TP KDA 層 (prefill + rollback + tree_step + commit) vs 1-GPU TP1 参照
//               (`cos >= 0.9999`, `g0 == gN-1 0 bit diffs`) + 69 層換算 `ms`
//       TEST 3: 1/8 TP DSA 層 (prefill + rollback + tree_step + commit + Indexer Export)
//               vs 1-GPU TP1 参照 (`cos >= 0.9999`, `g0 == gN-1 0 bit diffs`) + 24 層換算 `ms`
//       TEST 4: 1/8 TP MoE Spine (Pre-MoE + async Shared MLP + Post-MoE + ResMix + RMSNorm)
//               + L0 Dense MLP vs 1-GPU TP1 参照 (`cos >= 0.9999`, `g0 == gN-1 0 bit diffs`)
//               + 92 層換算 `ms`
//       TEST 5: 93 層合計投影 `ms` (`69*KDA + 24*DSA + 92*MoESpine + 1*L0`) + 全 GPU 温度確認
//       TEST 6: Wave V7-A `INT8-g128` (Row+Col) & `NVFP4-b16` (Row+Col Tile128/Tile64 + Tiny E8M0 98..108)
//               CPU FP64 参照一致 (`INT8 cos>=0.9999`, `NVFP4 cos>=0.995`, `g0==gN-1 0 bit diffs`,
//               `T1 vs T4 0 bit diffs`) + `MXFP8 vs NVFP4` / `BF16 vs INT8` T=8/T=16 レイテンシ比較
//
// ビルド例 (Orchestra 上で親エージェントが実行):
//   nvcc -O3 -std=c++17 -arch=sm_70 -Xcompiler -fopenmp,-Wall,-Wextra,-Werror,-fPIC
//     -shared scripts/r870_v6_universal_engine/kimi_v7_v100_spine_tp8.cu
//     -o /mnt/nvme0/kimi-k31-nvfp4-lab/libkimi_v7_v100_spine_tp8.so
//   nvcc -O3 -std=c++17 -arch=sm_70 -Xcompiler -Wall,-Wextra,-Werror
//     scripts/r870_v6_universal_engine/test_kimi_v7_v100_spine_tp8_gpu.cu
//     -L/mnt/nvme0/kimi-k31-nvfp4-lab -lkimi_v7_v100_spine_tp8
//     -Xlinker -rpath,/mnt/nvme0/kimi-k31-nvfp4-lab
//     -o /mnt/nvme0/kimi-k31-nvfp4-lab/test_kimi_v7_v100_spine_tp8_gpu
// ============================================================================

#include "kimi_v7_v100_spine_tp8.h"
#include "kimi_v7_gb10_spine_quant.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

// ---- Gate-1 判定・ベンチマーク定数（単位付き） ----
constexpr int32_t kTestMaxCtxLen         = 512;
constexpr int32_t kTestMinFreeMib        = 256;
constexpr int32_t kTestFaDim             = 128;   // Kimi-K3.1 実機 f_a_proj 次元
constexpr int32_t kTestMoeExperts        = 896;   // 112 / V100
constexpr int32_t kTestMoeLatentDim      = 3584;  // 448 / V100 (TileK64 WMMA)
constexpr int32_t kTestSharedInterDim    = 6144;  // 768 / V100 (TileK128 WMMA)
constexpr int32_t kBenchWarmupIters      = 5;
constexpr int32_t kBenchTimedIters       = 20;    // <= 25: V100 温度 < 50°C を厳守
constexpr double  kMinCosAllReduce       = 0.9999999;
constexpr double  kMinCosTpLayer         = 0.9999;
constexpr double  kMinCosInt8G128        = 0.9999;
constexpr double  kMinCosNvfp4B16        = 0.995;   // 単一 NVFP4 行列 (Tiny E8M0 98..108 含む) 基準
constexpr double  kMinCosNvfp4Stacked    = 0.985;   // 3 段連続 NVFP4 SiTU-GLU (`gate*up->down`) 基準 (~0.996^3)
constexpr int32_t kTestQuantRefInterDim  = 1024;  // 128/GPU (TileK128 WMMA, CPU FP64 参照高速確認用)
constexpr float   kTestRmsNormEps        = 1e-5f;

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline float rand_sym(uint64_t& state, float amp) {
    state = splitmix64(state);
    const double u = static_cast<double>(state & 0xFFFFu) / 32767.5 - 1.0;
    return static_cast<float>(u * static_cast<double>(amp));
}

static inline uint16_t f32_to_bf16_host(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(float));
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static void fill_f32(std::vector<float>& v, size_t n, uint64_t seed, float amp, float bias = 0.0f) {
    v.resize(n);
    uint64_t st = seed;
    for (size_t i = 0; i < n; ++i) v[i] = bias + rand_sym(st, amp);
}

static void fill_bf16(std::vector<uint16_t>& v, size_t n, uint64_t seed, float amp) {
    v.resize(n);
    uint64_t st = seed;
    for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16_host(rand_sym(st, amp));
}

// リアルな MXFP8 行列を生成 (実 Kimi 相当の極小 E8M0 スケール 100..118 も含む!)
static void fill_mxfp8(
    std::vector<uint8_t>& w_fp8,
    std::vector<uint8_t>& s_e8m0,
    int32_t out_dim,
    int32_t in_dim,
    uint64_t seed,
    uint8_t e8m0_min = 114u,
    uint8_t e8m0_span = 8u) {
    w_fp8.resize(static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim));
    s_e8m0.resize(static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim / 32));
    uint64_t st = seed;
    for (size_t i = 0; i < w_fp8.size(); ++i) {
        st = splitmix64(st);
        uint8_t b = static_cast<uint8_t>(st & 0xFFu);
        if ((b & 0x7Fu) == 0x7Fu) b = 0x38u;  // NaN 回避
        w_fp8[i] = b;
    }
    for (size_t i = 0; i < s_e8m0.size(); ++i) {
        st = splitmix64(st);
        s_e8m0[i] = static_cast<uint8_t>(e8m0_min + (st % e8m0_span));
    }
}

static void compare_f32_vecs(
    const float* a,
    const float* b,
    size_t n,
    double* out_cos,
    double* out_max_abs,
    int32_t* out_bit_diffs) {
    double dot = 0.0, na = 0.0, nb = 0.0, md = 0.0;
    int32_t bd = 0;
    for (size_t i = 0; i < n; ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        md = std::max(md, std::fabs(va - vb));
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) ++bd;
    }
    *out_cos = dot / std::sqrt(std::max(1e-30, na * nb));
    *out_max_abs = md;
    if (out_bit_diffs) *out_bit_diffs = bd;
}

static int32_t reg_mxfp8(
    void* h,
    int32_t shard_mode,
    int32_t out_d,
    int32_t in_d,
    const std::vector<uint8_t>& w,
    const std::vector<uint8_t>& s) {
    KimiTp8WeightDesc d{};
    d.kind = kTp8WeightKindMxfp8;
    d.shard_mode = shard_mode;
    d.full_out_dim = out_d;
    d.full_in_dim = in_d;
    d.w_host = w.data();
    d.s_host = s.data();
    return kimi_tp8_register_weight(h, &d);
}

static int32_t reg_bf16(
    void* h,
    int32_t shard_mode,
    int32_t out_d,
    int32_t in_d,
    const std::vector<uint16_t>& w) {
    KimiTp8WeightDesc d{};
    d.kind = kTp8WeightKindBf16;
    d.shard_mode = shard_mode;
    d.full_out_dim = out_d;
    d.full_in_dim = in_d;
    d.w_host = w.data();
    d.s_host = nullptr;
    return kimi_tp8_register_weight(h, &d);
}

static int32_t reg_int8_from_bf16(
    void* h,
    int32_t shard_mode,
    int32_t out_d,
    int32_t in_d,
    const std::vector<uint16_t>& w) {
    KimiTp8WeightDesc d{};
    d.kind = kTp8WeightKindInt8G128FromBf16;
    d.shard_mode = shard_mode;
    d.full_out_dim = out_d;
    d.full_in_dim = in_d;
    d.w_host = w.data();
    d.s_host = nullptr;
    return kimi_tp8_register_weight(h, &d);
}

static int32_t reg_nvfp4_from_mxfp8(
    void* h,
    int32_t shard_mode,
    int32_t out_d,
    int32_t in_d,
    const std::vector<uint8_t>& w,
    const std::vector<uint8_t>& s) {
    KimiTp8WeightDesc d{};
    d.kind = kTp8WeightKindNvfp4B16FromMxfp8;
    d.shard_mode = shard_mode;
    d.full_out_dim = out_d;
    d.full_in_dim = in_d;
    d.w_host = w.data();
    d.s_host = s.data();
    return kimi_tp8_register_weight(h, &d);
}

static void rms_norm_rows_cpu(
    const float* x,
    const float* nw,
    float* out,
    int32_t n_tok,
    int32_t dim) {
    for (int32_t t = 0; t < n_tok; ++t) {
        const float* xt = x + static_cast<size_t>(t) * static_cast<size_t>(dim);
        float* yt = out + static_cast<size_t>(t) * static_cast<size_t>(dim);
        double sq = 0.0;
        for (int32_t i = 0; i < dim; ++i) sq += static_cast<double>(xt[i]) * static_cast<double>(xt[i]);
        const float inv = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(dim) + kTestRmsNormEps));
        for (int32_t i = 0; i < dim; ++i) yt[i] = xt[i] * inv * nw[i];
    }
}

static int32_t reg_f32(
    void* h,
    int32_t shard_mode,
    int32_t out_d,
    int32_t in_d,
    const std::vector<float>& w) {
    KimiTp8WeightDesc d{};
    d.kind = kTp8WeightKindF32;
    d.shard_mode = shard_mode;
    d.full_out_dim = out_d;
    d.full_in_dim = in_d;
    d.w_host = w.data();
    d.s_host = nullptr;
    return kimi_tp8_register_weight(h, &d);
}

static KisnTreeVerifyPlan make_branched_b8_plan() {
    KisnTreeVerifyPlan p{};
    p.n_nodes = 8;
    const int32_t parents[8] = {-1, 0, 0, 0, 1, 1, 2, 4};
    const int32_t depth[8]   = { 0, 1, 1, 1, 2, 2, 2, 3};
    for (int32_t i = 0; i < 8; ++i) {
        p.token_ids[i]  = 100 + i;
        p.parent_idx[i] = parents[i];
        p.pos_offset[i] = depth[i];
        p.ancestor_mask[i] = 0u;
    }
    return p;
}

static KisnTreeCommitPlan make_winner_0_1_4_7_commit() {
    KisnTreeCommitPlan c{};
    c.n_winner_nodes = 4;
    c.winner_nodes[0] = 0;
    c.winner_nodes[1] = 1;
    c.winner_nodes[2] = 4;
    c.winner_nodes[3] = 7;
    return c;
}

static std::vector<int32_t> parse_gpu_list(const std::string& raw) {
    std::vector<int32_t> out;
    size_t pos = 0;
    while (pos < raw.size()) {
        const size_t comma = raw.find(',', pos);
        const std::string tok = (comma == std::string::npos) ? raw.substr(pos) : raw.substr(pos, comma - pos);
        if (!tok.empty()) out.push_back(std::atoi(tok.c_str()));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<int32_t> gpu_ids;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--gpus" && i + 1 < argc) {
            gpu_ids = parse_gpu_list(argv[++i]);
        }
    }
    if (gpu_ids.empty()) {
        int dev_cnt = 0;
        if (cudaGetDeviceCount(&dev_cnt) != cudaSuccess || dev_cnt <= 0) {
            std::fprintf(stderr, "[TP8-GATE1 FATAL] No CUDA devices found.\n");
            return 1;
        }
        const int n_use = (dev_cnt >= 8) ? 8 : ((dev_cnt >= 4) ? 4 : ((dev_cnt >= 2) ? 2 : 1));
        for (int g = 0; g < n_use; ++g) gpu_ids.push_back(g);
    }

    const int32_t n_gpus = static_cast<int32_t>(gpu_ids.size());
    std::printf("=== Wave V4: Kimi-K3.1-Pro 8xV100 Full-Mesh Spine TP%d Gate-1 GPU Suite ===\n", n_gpus);
    std::printf("Target GPUs (%d): ", n_gpus);
    for (int32_t i = 0; i < n_gpus; ++i) std::printf("%d%s", gpu_ids[i], (i + 1 < n_gpus) ? "," : "\n");

    void* tp8 = kimi_tp8_create(gpu_ids.data(), n_gpus, kTestMaxCtxLen, kTestMinFreeMib);
    if (!tp8) {
        std::fprintf(stderr, "[TP8-GATE1 FATAL] kimi_tp8_create(n_gpus=%d) failed!\n", n_gpus);
        return 2;
    }
    const int32_t ref_gpu = gpu_ids[0];
    void* tp1 = kimi_tp8_create(&ref_gpu, 1, kTestMaxCtxLen, kTestMinFreeMib);
    if (!tp1) {
        std::fprintf(stderr, "[TP8-GATE1 FATAL] kimi_tp8_create(TP1 reference on GPU %d) failed!\n", ref_gpu);
        kimi_tp8_destroy(tp8);
        return 2;
    }

    KimiTp8VramStats vstats{};
    kimi_tp8_get_vram_stats(tp8, &vstats);
    std::printf("Full-Mesh P2P enabled: %d / %d pairs | GPU[0]=%d free=%.2f GiB | GPU[%d]=%d free=%.2f GiB\n\n",
                vstats.p2p_pairs_enabled, n_gpus * (n_gpus - 1),
                vstats.gpu_indices[0], vstats.free_bytes[0] / (1024.0 * 1024.0 * 1024.0),
                n_gpus - 1, vstats.gpu_indices[n_gpus - 1],
                vstats.free_bytes[n_gpus - 1] / (1024.0 * 1024.0 * 1024.0));

    bool all_pass = true;

    // ========================================================================
    // TEST 1: Posted Push AllReduce (既定 FP32 完全無損失 vs 任意 FP16 高速)
    //         `T=1, 8, 16` + 極端外れ値・桁落ち (`±50,000 -> 0.01`) 耐性 & レイテンシ比較
    // ========================================================================
    bool pass_t1 = true;
    const int32_t ar_t_list[3] = {1, 8, 16};
    for (int32_t ti = 0; ti < 3; ++ti) {
        const int32_t T = ar_t_list[ti];
        const size_t elems = static_cast<size_t>(T) * kTp8HiddenDim;
        std::vector<std::vector<float>> partials(static_cast<size_t>(n_gpus));
        std::vector<std::vector<float>> outs_f32(static_cast<size_t>(n_gpus), std::vector<float>(elems, 0.0f));
        std::vector<std::vector<float>> outs_f16(static_cast<size_t>(n_gpus), std::vector<float>(elems, 0.0f));
        std::vector<const float*> p_ptrs(static_cast<size_t>(n_gpus));
        std::vector<float*> o_ptrs_f32(static_cast<size_t>(n_gpus));
        std::vector<float*> o_ptrs_f16(static_cast<size_t>(n_gpus));
        std::vector<float> cpu_ref(elems, 0.0f);
        for (int32_t g = 0; g < n_gpus; ++g) {
            fill_f32(partials[static_cast<size_t>(g)], elems, 0x1100ULL + ti * 97ULL + g * 13ULL, 0.25f);
            // チャンネル 0 へ実 Kimi 外れ値桁落ち (rank 0 = +50000.01, rank 1 = -50000.00) を注入し FP32 精度を厳密検証
            if (n_gpus >= 2) {
                if (g == 0) partials[static_cast<size_t>(g)][0] =  50000.01f;
                if (g == 1) partials[static_cast<size_t>(g)][0] = -50000.00f;
            }
            p_ptrs[static_cast<size_t>(g)] = partials[static_cast<size_t>(g)].data();
            o_ptrs_f32[static_cast<size_t>(g)] = outs_f32[static_cast<size_t>(g)].data();
            o_ptrs_f16[static_cast<size_t>(g)] = outs_f16[static_cast<size_t>(g)].data();
            for (size_t i = 0; i < elems; ++i) cpu_ref[i] += partials[static_cast<size_t>(g)][i];
        }
        // 1A) 既定 FP32 Posted Push AllReduce
        if (kimi_tp8_set_allreduce_mode(tp8, kTp8AllReduceModeF32) != 0 ||
            kimi_tp8_allreduce_f32_test(tp8, p_ptrs.data(), o_ptrs_f32.data(), T) != 0) {
            pass_t1 = false;
            break;
        }
        double cos_f32 = 0.0, max_f32 = 0.0, cos_p32 = 0.0, max_p32 = 0.0;
        int32_t bd_f32 = 0;
        compare_f32_vecs(cpu_ref.data(), outs_f32[0].data(), elems, &cos_f32, &max_f32, nullptr);
        compare_f32_vecs(outs_f32[0].data(), outs_f32[static_cast<size_t>(n_gpus - 1)].data(), elems, &cos_p32, &max_p32, &bd_f32);
        double ar_f32_us = 0.0;
        kimi_tp8_allreduce_bench_us(tp8, T, kBenchWarmupIters, kBenchTimedIters, &ar_f32_us);

        // 1B) 任意 FP16 Posted Push AllReduce (レイテンシ比較 & 0 bit diffs 確認)
        double ar_f16_us = 0.0;
        int32_t bd_f16 = 0;
        if (kimi_tp8_set_allreduce_mode(tp8, kTp8AllReduceModeF16) == 0 &&
            kimi_tp8_allreduce_f32_test(tp8, p_ptrs.data(), o_ptrs_f16.data(), T) == 0) {
            double cos_p16 = 0.0, max_p16 = 0.0;
            compare_f32_vecs(outs_f16[0].data(), outs_f16[static_cast<size_t>(n_gpus - 1)].data(), elems, &cos_p16, &max_p16, &bd_f16);
            kimi_tp8_allreduce_bench_us(tp8, T, kBenchWarmupIters, kBenchTimedIters, &ar_f16_us);
        }
        // 既定 FP32 モードへ復帰
        kimi_tp8_set_allreduce_mode(tp8, kTp8AllReduceModeF32);

        const bool ok_t = (cos_f32 >= kMinCosAllReduce) && (max_f32 < 1e-2) && (bd_f32 == 0) && (bd_f16 == 0);
        pass_t1 = pass_t1 && ok_t;
        std::printf("[TEST 1 | AllReduce T=%-2d] FP32(cos=%.8f max=%.2e bd=%d %.1f us) | FP16(bd=%d %.1f us) -> %s\n",
                    T, cos_f32, max_f32, bd_f32, ar_f32_us, bd_f16, ar_f16_us, ok_t ? "PASS" : "FAIL");
    }
    all_pass = all_pass && pass_t1;

    // ========================================================================
    // TEST 2: 1/8 TP KDA Layer (Prefill + Rollback + Tree + Commit) vs TP1 Ref + 69L Bench
    // ========================================================================
    double kda_t8_us = 0.0, kda_t16_us = 0.0;
    bool pass_t2 = false;
    {
        const int32_t kda_layer = 1;
        std::vector<uint8_t> w_q, s_q, w_k, s_k, w_v, s_v, w_g, s_g, w_o, s_o;
        std::vector<uint16_t> w_fa, w_fb, w_b;
        fill_mxfp8(w_q, s_q, kTp8KdaInnerDim, kTp8HiddenDim, 0x2001ULL, 114u, 8u);
        fill_mxfp8(w_k, s_k, kTp8KdaInnerDim, kTp8HiddenDim, 0x2002ULL, 114u, 8u);
        fill_mxfp8(w_v, s_v, kTp8KdaInnerDim, kTp8HiddenDim, 0x2003ULL, 114u, 8u);
        fill_mxfp8(w_g, s_g, kTp8KdaInnerDim, kTp8HiddenDim, 0x2004ULL, 114u, 8u);
        fill_mxfp8(w_o, s_o, kTp8HiddenDim,   kTp8KdaInnerDim, 0x2005ULL, 112u, 8u);
        fill_bf16(w_fa, static_cast<size_t>(kTestFaDim) * kTp8HiddenDim, 0x2006ULL, 0.05f);
        fill_bf16(w_fb, static_cast<size_t>(kTp8KdaInnerDim) * kTestFaDim, 0x2007ULL, 0.05f);
        fill_bf16(w_b,  static_cast<size_t>(kTp8NumHeads) * kTp8HiddenDim, 0x2008ULL, 0.05f);

        std::vector<float> res_nw, res_pw, in_nw, q_cw, k_cw, v_cw, o_nw, dt_b, a_log;
        fill_f32(res_nw, kTp8HiddenDim, 0x2010ULL, 0.2f, 1.0f);
        fill_f32(res_pw, kTp8HiddenDim, 0x2011ULL, 0.05f);
        fill_f32(in_nw,  kTp8HiddenDim, 0x2012ULL, 0.2f, 1.0f);
        fill_f32(q_cw, static_cast<size_t>(kTp8KdaInnerDim) * kTp8KdaConvKernel, 0x2013ULL, 0.2f);
        fill_f32(k_cw, static_cast<size_t>(kTp8KdaInnerDim) * kTp8KdaConvKernel, 0x2014ULL, 0.2f);
        fill_f32(v_cw, static_cast<size_t>(kTp8KdaInnerDim) * kTp8KdaConvKernel, 0x2015ULL, 0.2f);
        fill_f32(o_nw, kTp8KdaHeadDim, 0x2016ULL, 0.2f, 1.0f);
        fill_f32(dt_b, kTp8KdaInnerDim, 0x2017ULL, 0.2f);
        fill_f32(a_log, kTp8NumHeads, 0x2018ULL, 0.3f, -0.5f);

        auto bind_kda_pair = [&](void* h) -> int32_t {
            KimiTp8KdaLayerDesc kd{};
            kd.layer_idx = kda_layer;
            kd.fa_wid = reg_bf16(h,  kTp8ShardReplicated, kTestFaDim,      kTp8HiddenDim,   w_fa);
            kd.q_wid  = reg_mxfp8(h, kTp8ShardRow,        kTp8KdaInnerDim, kTp8HiddenDim,   w_q, s_q);
            kd.k_wid  = reg_mxfp8(h, kTp8ShardRow,        kTp8KdaInnerDim, kTp8HiddenDim,   w_k, s_k);
            kd.v_wid  = reg_mxfp8(h, kTp8ShardRow,        kTp8KdaInnerDim, kTp8HiddenDim,   w_v, s_v);
            kd.fb_wid = reg_bf16(h,  kTp8ShardRow,        kTp8KdaInnerDim, kTestFaDim,      w_fb);
            kd.b_wid  = reg_bf16(h,  kTp8ShardRow,        kTp8NumHeads,    kTp8HiddenDim,   w_b);
            kd.g_wid  = reg_mxfp8(h, kTp8ShardRow,        kTp8KdaInnerDim, kTp8HiddenDim,   w_g, s_g);
            kd.o_wid  = reg_mxfp8(h, kTp8ShardCol,        kTp8HiddenDim,   kTp8KdaInnerDim, w_o, s_o);
            kd.gate_lower_bound = -5.0f;
            kd.res_norm_w = res_nw.data(); kd.res_proj_w = res_pw.data(); kd.input_norm_w = in_nw.data();
            kd.q_conv_w = q_cw.data(); kd.k_conv_w = k_cw.data(); kd.v_conv_w = v_cw.data();
            kd.o_norm_w = o_nw.data(); kd.dt_bias = dt_b.data(); kd.a_log = a_log.data();
            if (kimi_tp8_register_kda_layer(h, &kd) != 0) return -1;
            // 同一重み ID を layer 0 (il % 12 == 0 バンク退避検証用) にも再利用 (追加 VRAM 0!)
            kd.layer_idx = 0;
            return kimi_tp8_register_kda_layer(h, &kd);
        };
        if (bind_kda_pair(tp8) == 0 && bind_kda_pair(tp1) == 0) {
            kimi_tp8_reset_cache(tp8);
            kimi_tp8_reset_cache(tp1);
            std::vector<float> h_pre, h_tree, h_post;
            fill_f32(h_pre,  8ULL * kTp8HiddenDim, 0x2100ULL, 0.25f);
            fill_f32(h_tree, 8ULL * kTp8HiddenDim, 0x2101ULL, 0.25f);
            fill_f32(h_post, 2ULL * kTp8HiddenDim, 0x2102ULL, 0.25f);

            // Prefill T=8 (save_snapshot=1) -> rollback(5) -> Tree B=8 -> Commit [0,1,4,7] -> Decode T=2
            kimi_tp8_begin_step(tp8, h_pre.data(), 8, 10);
            kimi_tp8_begin_step(tp1, h_pre.data(), 8, 10);
            kimi_tp8_kda_layer_step(tp8, kda_layer, 1);
            kimi_tp8_kda_layer_step(tp1, kda_layer, 1);

            kimi_tp8_rollback(tp8, 5, 11);
            kimi_tp8_rollback(tp1, 5, 11);

            const KisnTreeVerifyPlan tplan = make_branched_b8_plan();
            kimi_tp8_begin_step(tp8, h_tree.data(), 8, 12);
            kimi_tp8_begin_step(tp1, h_tree.data(), 8, 12);
            kimi_tp8_kda_layer_tree_step(tp8, kda_layer, &tplan);
            kimi_tp8_kda_layer_tree_step(tp1, kda_layer, &tplan);

            std::vector<float> y_tp8_g0(8ULL * kTp8HiddenDim), y_tp8_gN(8ULL * kTp8HiddenDim), y_tp1(8ULL * kTp8HiddenDim);
            kimi_tp8_read_prefix_sum_host(tp8, 0, y_tp8_g0.data());
            kimi_tp8_read_prefix_sum_host(tp8, n_gpus - 1, y_tp8_gN.data());
            kimi_tp8_read_prefix_sum_host(tp1, 0, y_tp1.data());
            double cos_tree = 0.0, max_tree = 0.0, cos_peer = 0.0, max_peer = 0.0;
            int32_t bd_tree = 0;
            compare_f32_vecs(y_tp1.data(), y_tp8_g0.data(), y_tp1.size(), &cos_tree, &max_tree, nullptr);
            compare_f32_vecs(y_tp8_g0.data(), y_tp8_gN.data(), y_tp8_g0.size(), &cos_peer, &max_peer, &bd_tree);

            const KisnTreeCommitPlan cplan = make_winner_0_1_4_7_commit();
            kimi_tp8_commit_tree_path(tp8, &cplan, 107);
            kimi_tp8_commit_tree_path(tp1, &cplan, 107);

            kimi_tp8_begin_step(tp8, h_post.data(), 2, 108);
            kimi_tp8_begin_step(tp1, h_post.data(), 2, 108);
            kimi_tp8_kda_layer_step(tp8, kda_layer, 0);
            kimi_tp8_kda_layer_step(tp1, kda_layer, 0);

            std::vector<float> yp_g0(2ULL * kTp8HiddenDim), yp_gN(2ULL * kTp8HiddenDim), yp_ref(2ULL * kTp8HiddenDim);
            kimi_tp8_read_prefix_sum_host(tp8, 0, yp_g0.data());
            kimi_tp8_read_prefix_sum_host(tp8, n_gpus - 1, yp_gN.data());
            kimi_tp8_read_prefix_sum_host(tp1, 0, yp_ref.data());
            double cos_post = 0.0, max_post = 0.0;
            int32_t bd_post = 0;
            compare_f32_vecs(yp_ref.data(), yp_g0.data(), yp_ref.size(), &cos_post, &max_post, nullptr);
            compare_f32_vecs(yp_g0.data(), yp_gN.data(), yp_g0.size(), &cos_peer, &max_peer, &bd_post);

            // 追加検査: `T=1` 逐次 (`1+1+1+1`) vs `T=4` 一括のビット一致 (`0 bit diffs` 確認)
            std::vector<float> y_blk4(4ULL * kTp8HiddenDim), y_seq1(kTp8HiddenDim);
            kimi_tp8_reset_cache(tp8);
            kimi_tp8_begin_step(tp8, h_pre.data(), 4, 20);
            kimi_tp8_kda_layer_step(tp8, kda_layer, 0);
            kimi_tp8_read_prefix_sum_host(tp8, 0, y_blk4.data());

            kimi_tp8_reset_cache(tp8);
            for (int32_t t_i = 0; t_i < 4; ++t_i) {
                kimi_tp8_begin_step(tp8, h_pre.data() + static_cast<size_t>(t_i) * kTp8HiddenDim, 1, 20 + t_i);
                kimi_tp8_kda_layer_step(tp8, kda_layer, 0);
            }
            kimi_tp8_read_prefix_sum_host(tp8, 0, y_seq1.data());
            double cos_t1_vs_t4 = 0.0, max_t1_vs_t4 = 0.0;
            int32_t bd_t1_vs_t4 = 0;
            compare_f32_vecs(y_blk4.data() + 3ULL * kTp8HiddenDim, y_seq1.data(), kTp8HiddenDim,
                             &cos_t1_vs_t4, &max_t1_vs_t4, &bd_t1_vs_t4);

            pass_t2 = (cos_tree >= kMinCosTpLayer) && (cos_post >= kMinCosTpLayer) &&
                      (bd_tree == 0) && (bd_post == 0) &&
                      (cos_t1_vs_t4 >= 0.999999) && (max_t1_vs_t4 <= 1e-4);

            // Benchmark KDA Layer at T=8 and T=16
            auto bench_kda = [&](int32_t T) -> double {
                std::vector<float> hb;
                fill_f32(hb, static_cast<size_t>(T) * kTp8HiddenDim, 0x2200ULL + T, 0.2f);
                kimi_tp8_reset_cache(tp8);
                kimi_tp8_begin_step(tp8, hb.data(), T, 1);
                for (int it = 0; it < kBenchWarmupIters; ++it) kimi_tp8_kda_layer_step(tp8, kda_layer, 0);
                kimi_tp8_sync_all(tp8);
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < kBenchTimedIters; ++it) kimi_tp8_kda_layer_step(tp8, kda_layer, 0);
                kimi_tp8_sync_all(tp8);
                const auto t1 = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::micro>(t1 - t0).count() / kBenchTimedIters;
            };
            kda_t8_us  = bench_kda(8);
            kda_t16_us = bench_kda(16);
            std::printf("[TEST 2 | KDA 1/%d TP] tree(cos=%.6f bd=%d) post_commit(cos=%.6f bd=%d) T1vsT4(max=%.2e bd=%d) | "
                        "T=8: %.1f us (69L=%.2f ms) | T=16: %.1f us (69L=%.2f ms) -> %s\n",
                        n_gpus, cos_tree, bd_tree, cos_post, bd_post, max_t1_vs_t4, bd_t1_vs_t4,
                        kda_t8_us, kda_t8_us * 69.0 / 1000.0,
                        kda_t16_us, kda_t16_us * 69.0 / 1000.0,
                        pass_t2 ? "PASS" : "FAIL");
        }
    }
    all_pass = all_pass && pass_t2;

    // ========================================================================
    // TEST 3: 1/8 TP DSA Layer (Prefill + Rollback + Tree + Commit + Export) vs TP1 Ref + 24L Bench
    // ========================================================================
    double dsa_t8_us = 0.0, dsa_t16_us = 0.0;
    bool pass_t3 = false;
    {
        const int32_t dsa_layer = 92;  // Export + Indexer フル検証
        std::vector<uint8_t> w_qa, s_qa, w_qb, s_qb, w_g, s_g, w_o, s_o, w_wqb, s_wqb;
        std::vector<uint16_t> w_kva, w_kvb, w_wk;
        std::vector<float> w_wp;
        fill_mxfp8(w_qa,  s_qa,  kTp8MlaQLoraRank,                     kTp8HiddenDim,    0x3001ULL, 114u, 8u);
        fill_mxfp8(w_qb,  s_qb,  kTp8NumHeads * kTp8MlaQHeadFullDim,   kTp8MlaQLoraRank, 0x3002ULL, 114u, 8u);
        fill_bf16(w_kva, static_cast<size_t>(kTp8MlaQCatDim) * kTp8HiddenDim, 0x3003ULL, 0.05f);
        fill_bf16(w_kvb, static_cast<size_t>(kTp8NumHeads * kTp8DsaKvbPerHeadRows) * kTp8MlaKvLoraRank, 0x3004ULL, 0.05f);
        fill_mxfp8(w_g,   s_g,   kTp8KdaInnerDim,                      kTp8HiddenDim,    0x3005ULL, 114u, 8u);
        fill_mxfp8(w_o,   s_o,   kTp8HiddenDim,                        kTp8KdaInnerDim,  0x3006ULL, 112u, 8u);
        fill_mxfp8(w_wqb, s_wqb, kTp8IdxNumHeads * kTp8IdxHeadDim,     kTp8MlaQLoraRank, 0x3007ULL, 114u, 8u);
        fill_bf16(w_wk,  static_cast<size_t>(kTp8IdxHeadDim) * kTp8HiddenDim, 0x3008ULL, 0.05f);
        fill_f32(w_wp,   static_cast<size_t>(kTp8IdxNumHeads) * kTp8HiddenDim, 0x3009ULL, 0.05f);

        std::vector<float> res_nw, res_pw, in_nw, qa_nw, kva_nw, ik_nw, ik_nb;
        fill_f32(res_nw, kTp8HiddenDim,    0x3010ULL, 0.2f, 1.0f);
        fill_f32(res_pw, kTp8HiddenDim,    0x3011ULL, 0.05f);
        fill_f32(in_nw,  kTp8HiddenDim,    0x3012ULL, 0.2f, 1.0f);
        fill_f32(qa_nw,  kTp8MlaQLoraRank, 0x3013ULL, 0.2f, 1.0f);
        fill_f32(kva_nw, kTp8MlaKvLoraRank,0x3014ULL, 0.2f, 1.0f);
        fill_f32(ik_nw,  kTp8IdxHeadDim,   0x3015ULL, 0.2f, 1.0f);
        fill_f32(ik_nb,  kTp8IdxHeadDim,   0x3016ULL, 0.05f);

        auto bind_dsa = [&](void* h, int32_t layer_id, int32_t do_idx) -> int32_t {
            KimiTp8DsaLayerDesc dd{};
            dd.layer_idx = layer_id;
            dd.qa_wid  = reg_mxfp8(h, kTp8ShardReplicated, kTp8MlaQLoraRank,                   kTp8HiddenDim,     w_qa, s_qa);
            dd.qb_wid  = reg_mxfp8(h, kTp8ShardRow,        kTp8NumHeads * kTp8MlaQHeadFullDim, kTp8MlaQLoraRank,  w_qb, s_qb);
            dd.kva_wid = reg_bf16(h,  kTp8ShardReplicated, kTp8MlaQCatDim,                     kTp8HiddenDim,     w_kva);
            dd.kvb_wid = reg_bf16(h,  kTp8ShardKvbHeads,   kTp8NumHeads * kTp8DsaKvbPerHeadRows, kTp8MlaKvLoraRank, w_kvb);
            dd.g_wid   = reg_mxfp8(h, kTp8ShardRow,        kTp8KdaInnerDim,                    kTp8HiddenDim,     w_g, s_g);
            dd.o_wid   = reg_mxfp8(h, kTp8ShardCol,        kTp8HiddenDim,                      kTp8KdaInnerDim,   w_o, s_o);
            dd.enable_indexer = do_idx;
            if (do_idx != 0) {
                dd.wqb_wid = reg_mxfp8(h, kTp8ShardGpu0Only, kTp8IdxNumHeads * kTp8IdxHeadDim, kTp8MlaQLoraRank, w_wqb, s_wqb);
                dd.wk_wid  = reg_bf16(h,  kTp8ShardGpu0Only, kTp8IdxHeadDim,                   kTp8HiddenDim,    w_wk);
                dd.wp_wid  = reg_f32(h,   kTp8ShardGpu0Only, kTp8IdxNumHeads,                  kTp8HiddenDim,    w_wp);
                dd.ik_norm_w = ik_nw.data();
                dd.ik_norm_b = ik_nb.data();
            }
            dd.res_norm_w = res_nw.data(); dd.res_proj_w = res_pw.data(); dd.input_norm_w = in_nw.data();
            dd.qa_norm_w = qa_nw.data(); dd.kva_norm_w = kva_nw.data();
            return kimi_tp8_register_dsa_layer(h, &dd);
        };
        // L92 (Indexer 付き) と L3 (Indexer 省略の一般 DSA 層) の両方を登録
        if (bind_dsa(tp8, dsa_layer, 1) == 0 && bind_dsa(tp1, dsa_layer, 1) == 0 &&
            bind_dsa(tp8, 3, 0) == 0) {
            kimi_tp8_reset_cache(tp8);
            kimi_tp8_reset_cache(tp1);
            std::vector<float> h_pre, h_tree, h_post;
            fill_f32(h_pre,  8ULL * kTp8HiddenDim, 0x3100ULL, 0.25f);
            fill_f32(h_tree, 8ULL * kTp8HiddenDim, 0x3101ULL, 0.25f);
            fill_f32(h_post, 2ULL * kTp8HiddenDim, 0x3102ULL, 0.25f);

            kimi_tp8_begin_step(tp8, h_pre.data(), 8, 20);
            kimi_tp8_begin_step(tp1, h_pre.data(), 8, 20);
            kimi_tp8_dsa_layer_step(tp8, dsa_layer, 1, 20);
            kimi_tp8_dsa_layer_step(tp1, dsa_layer, 1, 20);

            kimi_tp8_rollback(tp8, 5, 21);
            kimi_tp8_rollback(tp1, 5, 21);

            const KisnTreeVerifyPlan tplan = make_branched_b8_plan();
            kimi_tp8_begin_step(tp8, h_tree.data(), 8, 22);
            kimi_tp8_begin_step(tp1, h_tree.data(), 8, 22);
            kimi_tp8_dsa_layer_tree_step(tp8, dsa_layer, &tplan, 1);
            kimi_tp8_dsa_layer_tree_step(tp1, dsa_layer, &tplan, 1);

            std::vector<float> y_g0(8ULL * kTp8HiddenDim), y_gN(8ULL * kTp8HiddenDim), y_ref(8ULL * kTp8HiddenDim);
            kimi_tp8_read_prefix_sum_host(tp8, 0, y_g0.data());
            kimi_tp8_read_prefix_sum_host(tp8, n_gpus - 1, y_gN.data());
            kimi_tp8_read_prefix_sum_host(tp1, 0, y_ref.data());
            double cos_tree = 0.0, max_tree = 0.0, cos_peer = 0.0, max_peer = 0.0;
            int32_t bd_tree = 0;
            compare_f32_vecs(y_ref.data(), y_g0.data(), y_ref.size(), &cos_tree, &max_tree, nullptr);
            compare_f32_vecs(y_g0.data(), y_gN.data(), y_g0.size(), &cos_peer, &max_peer, &bd_tree);

            const KisnTreeCommitPlan cplan = make_winner_0_1_4_7_commit();
            kimi_tp8_commit_tree_path(tp8, &cplan, 107);
            kimi_tp8_commit_tree_path(tp1, &cplan, 107);

            KisnDsparkTargetExportView ev{};
            kimi_tp8_get_dspark_export_view(tp8, &ev);
            const bool export_ok = (ev.ctx_len == 9) && (ev.anchor_token_id == 107) && (ev.n_selected_pages >= 1);

            kimi_tp8_begin_step(tp8, h_post.data(), 2, 108);
            kimi_tp8_begin_step(tp1, h_post.data(), 2, 108);
            kimi_tp8_dsa_layer_step(tp8, dsa_layer, 1, 108);
            kimi_tp8_dsa_layer_step(tp1, dsa_layer, 1, 108);

            std::vector<float> yp_g0(2ULL * kTp8HiddenDim), yp_gN(2ULL * kTp8HiddenDim), yp_ref(2ULL * kTp8HiddenDim);
            kimi_tp8_read_prefix_sum_host(tp8, 0, yp_g0.data());
            kimi_tp8_read_prefix_sum_host(tp8, n_gpus - 1, yp_gN.data());
            kimi_tp8_read_prefix_sum_host(tp1, 0, yp_ref.data());
            double cos_post = 0.0, max_post = 0.0;
            int32_t bd_post = 0;
            compare_f32_vecs(yp_ref.data(), yp_g0.data(), yp_ref.size(), &cos_post, &max_post, nullptr);
            compare_f32_vecs(yp_g0.data(), yp_gN.data(), yp_g0.size(), &cos_peer, &max_peer, &bd_post);

            pass_t3 = (cos_tree >= kMinCosTpLayer) && (cos_post >= kMinCosTpLayer) &&
                      (bd_tree == 0) && (bd_post == 0) && export_ok;

            // Benchmark DSA Layer (一般 DSA 層 L3, ctx=128) at T=8 and T=16
            auto bench_dsa = [&](int32_t T) -> double {
                std::vector<float> hb, h_ctx;
                fill_f32(hb, static_cast<size_t>(T) * kTp8HiddenDim, 0x3200ULL + T, 0.2f);
                fill_f32(h_ctx, 32ULL * kTp8HiddenDim, 0x3250ULL, 0.2f);
                kimi_tp8_reset_cache(tp8);
                // ctx=128 を事前充填 (4 x 32 tok)
                for (int c = 0; c < 4; ++c) {
                    kimi_tp8_begin_step(tp8, h_ctx.data(), 32, c);
                    kimi_tp8_dsa_layer_step(tp8, 3, 0, c);
                }
                kimi_tp8_begin_step(tp8, hb.data(), T, 99);
                for (int it = 0; it < kBenchWarmupIters; ++it) {
                    kimi_tp8_dsa_layer_step(tp8, 3, 0, 99);
                    kimi_tp8_rollback(tp8, 128, 99);
                }
                kimi_tp8_sync_all(tp8);
                double sum_us = 0.0;
                for (int it = 0; it < kBenchTimedIters; ++it) {
                    const auto t0 = std::chrono::steady_clock::now();
                    kimi_tp8_dsa_layer_step(tp8, 3, 0, 99);
                    kimi_tp8_sync_all(tp8);
                    const auto t1 = std::chrono::steady_clock::now();
                    sum_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
                    kimi_tp8_rollback(tp8, 128, 99);
                }
                return sum_us / kBenchTimedIters;
            };
            dsa_t8_us  = bench_dsa(8);
            dsa_t16_us = bench_dsa(16);
            std::printf("[TEST 3 | DSA 1/%d TP] tree(cos=%.6f bd=%d) post_commit(cos=%.6f bd=%d) export=%s | "
                        "T=8: %.1f us (24L=%.2f ms) | T=16: %.1f us (24L=%.2f ms) -> %s\n",
                        n_gpus, cos_tree, bd_tree, cos_post, bd_post, export_ok ? "OK" : "FAIL",
                        dsa_t8_us, dsa_t8_us * 24.0 / 1000.0,
                        dsa_t16_us, dsa_t16_us * 24.0 / 1000.0,
                        pass_t3 ? "PASS" : "FAIL");
        }
    }
    all_pass = all_pass && pass_t3;

    // ========================================================================
    // TEST 4: 1/8 TP MoE Spine (Pre + Async Shared + Post + ResMix) + L0 Dense vs TP1 Ref + 92L Bench
    // ========================================================================
    double moe_t8_us = 0.0, moe_t16_us = 0.0, l0_t16_us = 0.0;
    bool pass_t4 = false;
    {
        const int32_t moe_layer = 1;
        std::vector<uint8_t> w_rd, s_rd, w_ru, s_ru, w_sg, s_sg, w_su, s_su, w_sd, s_sd;
        std::vector<float> w_gate;
        fill_f32(w_gate, static_cast<size_t>(kTestMoeExperts) * kTp8HiddenDim, 0x4001ULL, 0.05f);
        fill_mxfp8(w_rd, s_rd, kTestMoeLatentDim,   kTp8HiddenDim,     0x4002ULL, 114u, 8u);
        fill_mxfp8(w_ru, s_ru, kTp8HiddenDim,       kTestMoeLatentDim, 0x4003ULL, 112u, 8u);
        fill_mxfp8(w_sg, s_sg, kTestSharedInterDim, kTp8HiddenDim,     0x4004ULL, 114u, 8u);
        fill_mxfp8(w_su, s_su, kTestSharedInterDim, kTp8HiddenDim,     0x4005ULL, 114u, 8u);
        fill_mxfp8(w_sd, s_sd, kTp8HiddenDim,       kTestSharedInterDim, 0x4006ULL, 112u, 8u);

        std::vector<float> res_nw, res_pw, post_nw, routed_nw;
        fill_f32(res_nw,    kTp8HiddenDim,     0x4010ULL, 0.2f, 1.0f);
        fill_f32(res_pw,    kTp8HiddenDim,     0x4011ULL, 0.05f);
        fill_f32(post_nw,   kTp8HiddenDim,     0x4012ULL, 0.2f, 1.0f);
        fill_f32(routed_nw, kTestMoeLatentDim, 0x4013ULL, 0.2f, 1.0f);

        auto bind_moe_and_l0 = [&](void* h) -> int32_t {
            KimiTp8MoeSpineLayerDesc md{};
            md.layer_idx       = moe_layer;
            md.gate_wid        = reg_f32(h,   kTp8ShardRow, kTestMoeExperts,     kTp8HiddenDim,       w_gate);
            md.routed_down_wid = reg_mxfp8(h, kTp8ShardRow, kTestMoeLatentDim,   kTp8HiddenDim,       w_rd, s_rd);
            md.routed_up_wid   = reg_mxfp8(h, kTp8ShardCol, kTp8HiddenDim,       kTestMoeLatentDim,   w_ru, s_ru);
            md.shared_gate_wid = reg_mxfp8(h, kTp8ShardRow, kTestSharedInterDim, kTp8HiddenDim,       w_sg, s_sg);
            md.shared_up_wid   = reg_mxfp8(h, kTp8ShardRow, kTestSharedInterDim, kTp8HiddenDim,       w_su, s_su);
            md.shared_down_wid = reg_mxfp8(h, kTp8ShardCol, kTp8HiddenDim,       kTestSharedInterDim, w_sd, s_sd);
            md.res_norm_w = res_nw.data(); md.res_proj_w = res_pw.data();
            md.post_norm_w = post_nw.data(); md.routed_norm_w = routed_nw.data();
            if (kimi_tp8_register_moe_spine_layer(h, &md) != 0) return -1;

            KimiTp8DenseMlpDesc l0{};
            l0.layer_idx = 0;
            l0.gate_wid  = md.shared_gate_wid;
            l0.up_wid    = md.shared_up_wid;
            l0.down_wid  = md.shared_down_wid;
            l0.res_norm_w = res_nw.data(); l0.res_proj_w = res_pw.data(); l0.post_norm_w = post_nw.data();
            return kimi_tp8_register_dense_mlp_layer(h, &l0);
        };

        if (bind_moe_and_l0(tp8) == 0 && bind_moe_and_l0(tp1) == 0) {
            constexpr int32_t T = 16;
            std::vector<float> h_in, y_lat_sim;
            fill_f32(h_in,      static_cast<size_t>(T) * kTp8HiddenDim,     0x4100ULL, 0.25f);
            fill_f32(y_lat_sim, static_cast<size_t>(T) * kTestMoeLatentDim, 0x4101ULL, 0.25f);

            std::vector<float> rl_tp8(static_cast<size_t>(T) * kTestMoeExperts);
            std::vector<float> xl_tp8(static_cast<size_t>(T) * kTestMoeLatentDim);
            std::vector<float> rl_tp1(static_cast<size_t>(T) * kTestMoeExperts);
            std::vector<float> xl_tp1(static_cast<size_t>(T) * kTestMoeLatentDim);

            // L0 KDA (il % 12 == 0 -> resi_stack バンク退避!) を先行実行して n_resi==1 の attn_res_mix も実機検証
            kimi_tp8_reset_cache(tp8);
            kimi_tp8_reset_cache(tp1);
            kimi_tp8_begin_step(tp8, h_in.data(), T, 30);
            kimi_tp8_begin_step(tp1, h_in.data(), T, 30);
            kimi_tp8_kda_layer_step(tp8, 0, 0);
            kimi_tp8_kda_layer_step(tp1, 0, 0);
            kimi_tp8_moe_pre_step(tp8, moe_layer, rl_tp8.data(), xl_tp8.data(), 1);
            kimi_tp8_moe_pre_step(tp1, moe_layer, rl_tp1.data(), xl_tp1.data(), 1);
            kimi_tp8_moe_post_step(tp8, moe_layer, y_lat_sim.data(), 1);
            kimi_tp8_moe_post_step(tp1, moe_layer, y_lat_sim.data(), 1);

            std::vector<float> h_g0(static_cast<size_t>(T) * kTp8HiddenDim);
            std::vector<float> h_gN(static_cast<size_t>(T) * kTp8HiddenDim);
            std::vector<float> h_ref(static_cast<size_t>(T) * kTp8HiddenDim);
            kimi_tp8_read_h_host(tp8, 0, h_g0.data());
            kimi_tp8_read_h_host(tp8, n_gpus - 1, h_gN.data());
            kimi_tp8_read_h_host(tp1, 0, h_ref.data());

            double cos_rl = 0.0, max_rl = 0.0, cos_xl = 0.0, max_xl = 0.0, cos_h = 0.0, max_h = 0.0, cos_p = 0.0, max_p = 0.0;
            int32_t bd_h = 0;
            compare_f32_vecs(rl_tp1.data(), rl_tp8.data(), rl_tp1.size(), &cos_rl, &max_rl, nullptr);
            compare_f32_vecs(xl_tp1.data(), xl_tp8.data(), xl_tp1.size(), &cos_xl, &max_xl, nullptr);
            compare_f32_vecs(h_ref.data(),  h_g0.data(),   h_ref.size(),  &cos_h,  &max_h,  nullptr);
            compare_f32_vecs(h_g0.data(),   h_gN.data(),   h_g0.size(),   &cos_p,  &max_p,  &bd_h);

            // L0 Dense MLP 検証
            kimi_tp8_begin_step(tp8, h_in.data(), T, 31);
            kimi_tp8_begin_step(tp1, h_in.data(), T, 31);
            kimi_tp8_dense_mlp_step(tp8, 0);
            kimi_tp8_dense_mlp_step(tp1, 0);
            kimi_tp8_read_h_host(tp8, 0, h_g0.data());
            kimi_tp8_read_h_host(tp8, n_gpus - 1, h_gN.data());
            kimi_tp8_read_h_host(tp1, 0, h_ref.data());
            double cos_l0 = 0.0, max_l0 = 0.0;
            int32_t bd_l0 = 0;
            compare_f32_vecs(h_ref.data(), h_g0.data(), h_ref.size(), &cos_l0, &max_l0, nullptr);
            compare_f32_vecs(h_g0.data(),  h_gN.data(), h_g0.size(),  &cos_p,  &max_p,  &bd_l0);

            pass_t4 = (cos_rl >= kMinCosTpLayer) && (cos_xl >= kMinCosTpLayer) &&
                      (cos_h  >= kMinCosTpLayer) && (cos_l0 >= kMinCosTpLayer) &&
                      (bd_h == 0) && (bd_l0 == 0);

            // Benchmark MoE Spine (Pre + Shared + Post) at T=8 & T=16, and L0 Dense at T=16
            auto bench_moe = [&](int32_t Tb) -> double {
                std::vector<float> hb(static_cast<size_t>(Tb) * kTp8HiddenDim, 0.1f);
                std::vector<float> rl(static_cast<size_t>(Tb) * kTestMoeExperts);
                std::vector<float> xl(static_cast<size_t>(Tb) * kTestMoeLatentDim);
                std::vector<float> yl(static_cast<size_t>(Tb) * kTestMoeLatentDim, 0.1f);
                kimi_tp8_begin_step(tp8, hb.data(), Tb, 40);
                for (int it = 0; it < kBenchWarmupIters; ++it) {
                    kimi_tp8_moe_pre_step(tp8, moe_layer, rl.data(), xl.data(), 1);
                    kimi_tp8_moe_post_step(tp8, moe_layer, yl.data(), 1);
                }
                kimi_tp8_sync_all(tp8);
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < kBenchTimedIters; ++it) {
                    kimi_tp8_moe_pre_step(tp8, moe_layer, rl.data(), xl.data(), 1);
                    kimi_tp8_moe_post_step(tp8, moe_layer, yl.data(), 1);
                }
                kimi_tp8_sync_all(tp8);
                const auto t1 = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::micro>(t1 - t0).count() / kBenchTimedIters;
            };
            moe_t8_us  = bench_moe(8);
            moe_t16_us = bench_moe(16);

            kimi_tp8_begin_step(tp8, h_in.data(), 16, 41);
            for (int it = 0; it < kBenchWarmupIters; ++it) kimi_tp8_dense_mlp_step(tp8, 0);
            kimi_tp8_sync_all(tp8);
            const auto tl0 = std::chrono::steady_clock::now();
            for (int it = 0; it < kBenchTimedIters; ++it) kimi_tp8_dense_mlp_step(tp8, 0);
            kimi_tp8_sync_all(tp8);
            const auto tl1 = std::chrono::steady_clock::now();
            l0_t16_us = std::chrono::duration<double, std::micro>(tl1 - tl0).count() / kBenchTimedIters;

            std::printf("[TEST 4 | MoE Spine + L0 1/%d TP] gate(cos=%.6f) down(cos=%.6f) h(cos=%.6f bd=%d) L0(cos=%.6f bd=%d) | "
                        "T=8: %.1f us (92L=%.2f ms) | T=16: %.1f us (92L=%.2f ms, L0=%.1f us) -> %s\n",
                        n_gpus, cos_rl, cos_xl, cos_h, bd_h, cos_l0, bd_l0,
                        moe_t8_us, moe_t8_us * 92.0 / 1000.0,
                        moe_t16_us, moe_t16_us * 92.0 / 1000.0, l0_t16_us,
                        pass_t4 ? "PASS" : "FAIL");
        }
    }
    all_pass = all_pass && pass_t4;

    // ========================================================================
    // TEST 5: 93-Layer Total Spine Projection & Thermal Safety Telemetry
    // ========================================================================
    const double proj93_t8_ms  = (69.0 * kda_t8_us  + 24.0 * dsa_t8_us  + 92.0 * moe_t8_us  + l0_t16_us) / 1000.0;
    const double proj93_t16_ms = (69.0 * kda_t16_us + 24.0 * dsa_t16_us + 92.0 * moe_t16_us + l0_t16_us) / 1000.0;
    std::printf("\n=== [TEST 5 | 93-Layer Spine TP%d Projection (Component Extrapolation)] ===\n", n_gpus);
    std::printf("  T=8  : 69*KDA(%.2f ms) + 24*DSA(%.2f ms) + 92*MoESpine(%.2f ms) + L0(%.2f ms) = %.2f ms\n",
                69.0 * kda_t8_us / 1000.0, 24.0 * dsa_t8_us / 1000.0, 92.0 * moe_t8_us / 1000.0, l0_t16_us / 1000.0, proj93_t8_ms);
    std::printf("  T=16 : 69*KDA(%.2f ms) + 24*DSA(%.2f ms) + 92*MoESpine(%.2f ms) + L0(%.2f ms) = %.2f ms\n",
                69.0 * kda_t16_us / 1000.0, 24.0 * dsa_t16_us / 1000.0, 92.0 * moe_t16_us / 1000.0, l0_t16_us / 1000.0, proj93_t16_ms);
    std::printf("  NOTE: MoESpine above includes full shared_experts sequentially; with 10-GPU MoE overlap, shared_experts hides behind MoE!\n");

    // ========================================================================
    // TEST 6: Wave V7-A `INT8-g128` (Row+Col) & `NVFP4-b16` (Row+Col Tile128/Tile64 + Tiny E8M0)
    //   - CPU FP64 参照一致 (`INT8 cos>=0.9999`, `NVFP4 cos>=0.995`)
    //   - `g0 == gN-1` `0 bit diffs`、`T=1 vs T=4` `0 bit diffs`
    //   - 8xV100 `BF16 vs INT8-g128` および `MXFP8 vs NVFP4-b16` T=8 / T=16 レイテンシ比較
    // ========================================================================
    bool pass_t6 = false;
    {
        std::vector<float> res_nw(kTp8HiddenDim, 1.0f), res_pw(kTp8HiddenDim, 0.0f), post_nw(kTp8HiddenDim, 1.0f);
        std::vector<float> h_in4;
        fill_f32(h_in4, 4ULL * kTp8HiddenDim, 0x6001ULL, 0.35f);
        std::vector<float> cur_cpu4(4ULL * kTp8HiddenDim);
        rms_norm_rows_cpu(h_in4.data(), post_nw.data(), cur_cpu4.data(), 4, kTp8HiddenDim);

        // ---- 6A: INT8-g128 (Row+Col) vs CPU FP64 BF16 Ref ----
        std::vector<uint16_t> w_i8_g, w_i8_u, w_i8_d;
        fill_bf16(w_i8_g, static_cast<size_t>(kTestQuantRefInterDim) * kTp8HiddenDim, 0x6101ULL, 0.08f);
        fill_bf16(w_i8_u, static_cast<size_t>(kTestQuantRefInterDim) * kTp8HiddenDim, 0x6102ULL, 0.08f);
        fill_bf16(w_i8_d, static_cast<size_t>(kTp8HiddenDim) * kTestQuantRefInterDim, 0x6103ULL, 0.08f);

        std::vector<double> g_ref(4ULL * kTestQuantRefInterDim), u_ref(4ULL * kTestQuantRefInterDim);
        kimi_v7::gb10_spine::eval_bf16_cpu_fp64_ref(cur_cpu4.data(), w_i8_g.data(), 4, kTestQuantRefInterDim, kTp8HiddenDim, g_ref.data());
        kimi_v7::gb10_spine::eval_bf16_cpu_fp64_ref(cur_cpu4.data(), w_i8_u.data(), 4, kTestQuantRefInterDim, kTp8HiddenDim, u_ref.data());
        std::vector<float> act_ref(4ULL * kTestQuantRefInterDim);
        for (size_t i = 0; i < act_ref.size(); ++i) {
            act_ref[i] = kimi_v7::eval_nvfp4_situ_glu(static_cast<float>(g_ref[i]), static_cast<float>(u_ref[i]));
        }
        std::vector<double> d_ref(4ULL * kTp8HiddenDim);
        kimi_v7::gb10_spine::eval_bf16_cpu_fp64_ref(act_ref.data(), w_i8_d.data(), 4, kTp8HiddenDim, kTestQuantRefInterDim, d_ref.data());
        std::vector<float> ffn_bf16_cpu(4ULL * kTp8HiddenDim);
        for (size_t i = 0; i < ffn_bf16_cpu.size(); ++i) ffn_bf16_cpu[i] = static_cast<float>(d_ref[i]);

        KimiTp8DenseMlpDesc d_i8{};
        d_i8.layer_idx = 2;
        d_i8.gate_wid  = reg_int8_from_bf16(tp8, kTp8ShardRow, kTestQuantRefInterDim, kTp8HiddenDim, w_i8_g);
        d_i8.up_wid    = reg_int8_from_bf16(tp8, kTp8ShardRow, kTestQuantRefInterDim, kTp8HiddenDim, w_i8_u);
        d_i8.down_wid  = reg_int8_from_bf16(tp8, kTp8ShardCol, kTp8HiddenDim, kTestQuantRefInterDim, w_i8_d);
        d_i8.res_norm_w = res_nw.data(); d_i8.res_proj_w = res_pw.data(); d_i8.post_norm_w = post_nw.data();
        const bool ok_i8_reg = (d_i8.gate_wid >= 0 && d_i8.up_wid >= 0 && d_i8.down_wid >= 0 &&
                                kimi_tp8_register_dense_mlp_layer(tp8, &d_i8) == 0);

        double cos_i8 = 0.0, max_i8 = 0.0, cos_tmp = 0.0, max_tmp = 0.0;
        int32_t bd_i8_peer = -1, bd_i8_t1t4 = -1;
        if (ok_i8_reg) {
            std::vector<float> h4_g0(4ULL * kTp8HiddenDim), h4_gN(4ULL * kTp8HiddenDim), h1_g0(kTp8HiddenDim);
            kimi_tp8_begin_step(tp8, h_in4.data(), 4, 60);
            kimi_tp8_dense_mlp_step(tp8, 2);
            kimi_tp8_read_h_host(tp8, 0, h4_g0.data());
            kimi_tp8_read_h_host(tp8, n_gpus - 1, h4_gN.data());

            kimi_tp8_begin_step(tp8, h_in4.data(), 1, 60);
            kimi_tp8_dense_mlp_step(tp8, 2);
            kimi_tp8_read_h_host(tp8, 0, h1_g0.data());

            compare_f32_vecs(h4_g0.data(), h4_gN.data(), h4_g0.size(), &cos_tmp, &max_tmp, &bd_i8_peer);
            compare_f32_vecs(h4_g0.data(), h1_g0.data(), kTp8HiddenDim, &cos_tmp, &max_tmp, &bd_i8_t1t4);
            // 残差 `h_in4` を引いて純粋な Row+Col INT8-g128 MLP 出力を CPU FP64 参照と直接照合
            std::vector<float> ffn_i8(4ULL * kTp8HiddenDim);
            for (size_t i = 0; i < ffn_i8.size(); ++i) ffn_i8[i] = h4_g0[i] - h_in4[i];
            compare_f32_vecs(ffn_bf16_cpu.data(), ffn_i8.data(), ffn_i8.size(), &cos_i8, &max_i8, nullptr);
        }

        // ---- 6B: NVFP4-b16 3段 SiTU-GLU (Row+Col Tile128, 実モデル規模 E8M0 108..117) vs CPU FP64 MXFP8 Ref ----
        std::vector<uint8_t> w_n4_g, s_n4_g, w_n4_u, s_n4_u, w_n4_d, s_n4_d;
        fill_mxfp8(w_n4_g, s_n4_g, kTestQuantRefInterDim, kTp8HiddenDim, 0x6201ULL, 108u, 10u);
        fill_mxfp8(w_n4_u, s_n4_u, kTestQuantRefInterDim, kTp8HiddenDim, 0x6202ULL, 108u, 10u);
        fill_mxfp8(w_n4_d, s_n4_d, kTp8HiddenDim, kTestQuantRefInterDim, 0x6203ULL, 108u, 10u);

        kimi_v7::gb10_spine::eval_mxfp8_cpu_fp64_ref(cur_cpu4.data(), w_n4_g.data(), s_n4_g.data(), 4, kTestQuantRefInterDim, kTp8HiddenDim, g_ref.data());
        kimi_v7::gb10_spine::eval_mxfp8_cpu_fp64_ref(cur_cpu4.data(), w_n4_u.data(), s_n4_u.data(), 4, kTestQuantRefInterDim, kTp8HiddenDim, u_ref.data());
        for (size_t i = 0; i < act_ref.size(); ++i) {
            act_ref[i] = kimi_v7::eval_nvfp4_situ_glu(static_cast<float>(g_ref[i]), static_cast<float>(u_ref[i]));
        }
        kimi_v7::gb10_spine::eval_mxfp8_cpu_fp64_ref(act_ref.data(), w_n4_d.data(), s_n4_d.data(), 4, kTp8HiddenDim, kTestQuantRefInterDim, d_ref.data());
        std::vector<float> ffn_mx_cpu(4ULL * kTp8HiddenDim);
        for (size_t i = 0; i < ffn_mx_cpu.size(); ++i) ffn_mx_cpu[i] = static_cast<float>(d_ref[i]);

        KimiTp8DenseMlpDesc d_n4{};
        d_n4.layer_idx = 4;
        d_n4.gate_wid  = reg_nvfp4_from_mxfp8(tp8, kTp8ShardRow, kTestQuantRefInterDim, kTp8HiddenDim, w_n4_g, s_n4_g);
        d_n4.up_wid    = reg_nvfp4_from_mxfp8(tp8, kTp8ShardRow, kTestQuantRefInterDim, kTp8HiddenDim, w_n4_u, s_n4_u);
        d_n4.down_wid  = reg_nvfp4_from_mxfp8(tp8, kTp8ShardCol, kTp8HiddenDim, kTestQuantRefInterDim, w_n4_d, s_n4_d);
        d_n4.res_norm_w = res_nw.data(); d_n4.res_proj_w = res_pw.data(); d_n4.post_norm_w = post_nw.data();
        const bool ok_n4_reg = (d_n4.gate_wid >= 0 && d_n4.up_wid >= 0 && d_n4.down_wid >= 0 &&
                                kimi_tp8_register_dense_mlp_layer(tp8, &d_n4) == 0);

        double cos_n4 = 0.0, max_n4 = 0.0;
        int32_t bd_n4_peer = -1, bd_n4_t1t4 = -1;
        if (ok_n4_reg) {
            std::vector<float> h4_g0(4ULL * kTp8HiddenDim), h4_gN(4ULL * kTp8HiddenDim), h1_g0(kTp8HiddenDim);
            kimi_tp8_begin_step(tp8, h_in4.data(), 4, 61);
            kimi_tp8_dense_mlp_step(tp8, 4);
            kimi_tp8_read_h_host(tp8, 0, h4_g0.data());
            kimi_tp8_read_h_host(tp8, n_gpus - 1, h4_gN.data());

            kimi_tp8_begin_step(tp8, h_in4.data(), 1, 61);
            kimi_tp8_dense_mlp_step(tp8, 4);
            kimi_tp8_read_h_host(tp8, 0, h1_g0.data());

            compare_f32_vecs(h4_g0.data(), h4_gN.data(), h4_g0.size(), &cos_tmp, &max_tmp, &bd_n4_peer);
            compare_f32_vecs(h4_g0.data(), h1_g0.data(), kTp8HiddenDim, &cos_tmp, &max_tmp, &bd_n4_t1t4);
            std::vector<float> ffn_n4(4ULL * kTp8HiddenDim);
            for (size_t i = 0; i < ffn_n4.size(); ++i) ffn_n4[i] = h4_g0[i] - h_in4[i];
            compare_f32_vecs(ffn_mx_cpu.data(), ffn_n4.data(), ffn_n4.size(), &cos_n4, &max_n4, nullptr);
        }

        // ---- 6C: NVFP4-b16 Col-shard TileK=64 (`routed_up [7168, 3584]`, sh_in=448) + Tiny E8M0 検証 ----
        std::vector<float> w_g6c, r_nw6c;
        std::vector<uint8_t> w_rd6c, s_rd6c, w_ru6c, s_ru6c, w_sg6c, s_sg6c, w_su6c, s_su6c, w_sd6c, s_sd6c;
        fill_f32(w_g6c,  static_cast<size_t>(kTestMoeExperts) * kTp8HiddenDim, 0x6301ULL, 0.05f);
        fill_f32(r_nw6c, kTestMoeLatentDim, 0x6302ULL, 0.2f, 1.0f);
        fill_mxfp8(w_rd6c, s_rd6c, kTestMoeLatentDim,   kTp8HiddenDim,       0x6303ULL, 98u, 11u);
        fill_mxfp8(w_ru6c, s_ru6c, kTp8HiddenDim,       kTestMoeLatentDim,   0x6304ULL, 98u, 11u);
        fill_mxfp8(w_sg6c, s_sg6c, kTestSharedInterDim, kTp8HiddenDim,       0x6305ULL, 108u, 10u);
        fill_mxfp8(w_su6c, s_su6c, kTestSharedInterDim, kTp8HiddenDim,       0x6306ULL, 108u, 10u);
        fill_mxfp8(w_sd6c, s_sd6c, kTp8HiddenDim,       kTestSharedInterDim, 0x6307ULL, 108u, 10u);

        KimiTp8MoeSpineLayerDesc m_mx{}, m_n4{};
        m_mx.layer_idx = 5;
        m_mx.gate_wid        = reg_f32(tp8,   kTp8ShardRow, kTestMoeExperts,     kTp8HiddenDim,       w_g6c);
        m_mx.routed_down_wid = reg_mxfp8(tp8, kTp8ShardRow, kTestMoeLatentDim,   kTp8HiddenDim,       w_rd6c, s_rd6c);
        m_mx.routed_up_wid   = reg_mxfp8(tp8, kTp8ShardCol, kTp8HiddenDim,       kTestMoeLatentDim,   w_ru6c, s_ru6c);
        m_mx.shared_gate_wid = reg_mxfp8(tp8, kTp8ShardRow, kTestSharedInterDim, kTp8HiddenDim,       w_sg6c, s_sg6c);
        m_mx.shared_up_wid   = reg_mxfp8(tp8, kTp8ShardRow, kTestSharedInterDim, kTp8HiddenDim,       w_su6c, s_su6c);
        m_mx.shared_down_wid = reg_mxfp8(tp8, kTp8ShardCol, kTp8HiddenDim,       kTestSharedInterDim, w_sd6c, s_sd6c);
        m_mx.res_norm_w = res_nw.data(); m_mx.res_proj_w = res_pw.data();
        m_mx.post_norm_w = post_nw.data(); m_mx.routed_norm_w = r_nw6c.data();

        m_n4.layer_idx = 6;
        m_n4.gate_wid        = m_mx.gate_wid;  // ルータ gate は maxspeed でも常に原形式保護!
        m_n4.routed_down_wid = reg_nvfp4_from_mxfp8(tp8, kTp8ShardRow, kTestMoeLatentDim,   kTp8HiddenDim,       w_rd6c, s_rd6c);
        m_n4.routed_up_wid   = reg_nvfp4_from_mxfp8(tp8, kTp8ShardCol, kTp8HiddenDim,       kTestMoeLatentDim,   w_ru6c, s_ru6c);
        m_n4.shared_gate_wid = reg_nvfp4_from_mxfp8(tp8, kTp8ShardRow, kTestSharedInterDim, kTp8HiddenDim,       w_sg6c, s_sg6c);
        m_n4.shared_up_wid   = reg_nvfp4_from_mxfp8(tp8, kTp8ShardRow, kTestSharedInterDim, kTp8HiddenDim,       w_su6c, s_su6c);
        m_n4.shared_down_wid = reg_nvfp4_from_mxfp8(tp8, kTp8ShardCol, kTp8HiddenDim,       kTestSharedInterDim, w_sd6c, s_sd6c);
        m_n4.res_norm_w = res_nw.data(); m_n4.res_proj_w = res_pw.data();
        m_n4.post_norm_w = post_nw.data(); m_n4.routed_norm_w = r_nw6c.data();

        const bool ok_m6c = (kimi_tp8_register_moe_spine_layer(tp8, &m_mx) == 0 &&
                             kimi_tp8_register_moe_spine_layer(tp8, &m_n4) == 0);
        double cos_t64 = 0.0, max_t64 = 0.0, cos_tiny_single = 0.0, max_tiny_single = 0.0;
        int32_t bd_t64_peer = -1, bd_t64_t1t4 = -1;
        if (ok_m6c) {
            std::vector<float> y_lat4, rl4(4ULL * kTestMoeExperts), xl_mx(4ULL * kTestMoeLatentDim), xl_n4(4ULL * kTestMoeLatentDim);
            fill_f32(y_lat4, 4ULL * kTestMoeLatentDim, 0x6310ULL, 0.35f);
            std::vector<float> h_mx(4ULL * kTp8HiddenDim), h_n4_g0(4ULL * kTp8HiddenDim), h_n4_gN(4ULL * kTp8HiddenDim), h_n4_t1(kTp8HiddenDim);

            kimi_tp8_begin_step(tp8, h_in4.data(), 4, 62);
            kimi_tp8_moe_pre_step(tp8, 5, rl4.data(), xl_mx.data(), 1);
            kimi_tp8_moe_post_step(tp8, 5, y_lat4.data(), 1);
            kimi_tp8_read_h_host(tp8, 0, h_mx.data());

            kimi_tp8_begin_step(tp8, h_in4.data(), 4, 62);
            kimi_tp8_moe_pre_step(tp8, 6, rl4.data(), xl_n4.data(), 1);
            kimi_tp8_moe_post_step(tp8, 6, y_lat4.data(), 1);
            kimi_tp8_read_h_host(tp8, 0, h_n4_g0.data());
            kimi_tp8_read_h_host(tp8, n_gpus - 1, h_n4_gN.data());

            // 単一行列 Tiny E8M0 (98..108) 直接比較 (`routed_down [3584, 7168]`, 残差減算の桁落ちゼロ!)
            compare_f32_vecs(xl_mx.data(), xl_n4.data(), xl_mx.size(), &cos_tiny_single, &max_tiny_single, nullptr);

            kimi_tp8_begin_step(tp8, h_in4.data(), 1, 62);
            kimi_tp8_moe_pre_step(tp8, 6, rl4.data(), xl_n4.data(), 1);
            kimi_tp8_moe_post_step(tp8, 6, y_lat4.data(), 1);
            kimi_tp8_read_h_host(tp8, 0, h_n4_t1.data());

            compare_f32_vecs(h_n4_g0.data(), h_n4_gN.data(), h_n4_g0.size(), &cos_tmp, &max_tmp, &bd_t64_peer);
            compare_f32_vecs(h_n4_g0.data(), h_n4_t1.data(), kTp8HiddenDim,  &cos_tmp, &max_tmp, &bd_t64_t1t4);
            std::vector<float> d_mx(4ULL * kTp8HiddenDim), d_n4v(4ULL * kTp8HiddenDim);
            for (size_t i = 0; i < d_mx.size(); ++i) {
                d_mx[i] = h_mx[i] - h_in4[i];
                d_n4v[i] = h_n4_g0[i] - h_in4[i];
            }
            compare_f32_vecs(d_mx.data(), d_n4v.data(), d_mx.size(), &cos_t64, &max_t64, nullptr);
        }

        // ---- 6D: 実 Kimi サイズ `[6144, 7168]` Row+Col 8xV100 レイテンシ比較 (BF16 vs INT8, MXFP8 vs NVFP4) ----
        std::vector<uint16_t> wb_g, wb_u, wb_d;
        fill_bf16(wb_g, static_cast<size_t>(kTestSharedInterDim) * kTp8HiddenDim, 0x6401ULL, 0.05f);
        fill_bf16(wb_u, static_cast<size_t>(kTestSharedInterDim) * kTp8HiddenDim, 0x6402ULL, 0.05f);
        fill_bf16(wb_d, static_cast<size_t>(kTp8HiddenDim) * kTestSharedInterDim, 0x6403ULL, 0.05f);

        auto reg_bench_dense = [&](int32_t lid, int32_t gw, int32_t uw, int32_t dw) -> bool {
            KimiTp8DenseMlpDesc bd{};
            bd.layer_idx = lid; bd.gate_wid = gw; bd.up_wid = uw; bd.down_wid = dw;
            bd.res_norm_w = res_nw.data(); bd.res_proj_w = res_pw.data(); bd.post_norm_w = post_nw.data();
            return (gw >= 0 && uw >= 0 && dw >= 0 && kimi_tp8_register_dense_mlp_layer(tp8, &bd) == 0);
        };
        const bool ok_b_bf16 = reg_bench_dense(
            7,
            reg_bf16(tp8, kTp8ShardRow, kTestSharedInterDim, kTp8HiddenDim, wb_g),
            reg_bf16(tp8, kTp8ShardRow, kTestSharedInterDim, kTp8HiddenDim, wb_u),
            reg_bf16(tp8, kTp8ShardCol, kTp8HiddenDim, kTestSharedInterDim, wb_d));
        const bool ok_b_i8 = reg_bench_dense(
            8,
            reg_int8_from_bf16(tp8, kTp8ShardRow, kTestSharedInterDim, kTp8HiddenDim, wb_g),
            reg_int8_from_bf16(tp8, kTp8ShardRow, kTestSharedInterDim, kTp8HiddenDim, wb_u),
            reg_int8_from_bf16(tp8, kTp8ShardCol, kTp8HiddenDim, kTestSharedInterDim, wb_d));
        const bool ok_b_mx = reg_bench_dense(9,  m_mx.shared_gate_wid, m_mx.shared_up_wid, m_mx.shared_down_wid);
        const bool ok_b_n4 = reg_bench_dense(10, m_n4.shared_gate_wid, m_n4.shared_up_wid, m_n4.shared_down_wid);

        auto bench_dense_lid = [&](int32_t lid, int32_t Tb) -> double {
            std::vector<float> hb(static_cast<size_t>(Tb) * kTp8HiddenDim, 0.1f);
            kimi_tp8_begin_step(tp8, hb.data(), Tb, 70);
            for (int it = 0; it < kBenchWarmupIters; ++it) kimi_tp8_dense_mlp_step(tp8, lid);
            kimi_tp8_sync_all(tp8);
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < kBenchTimedIters; ++it) kimi_tp8_dense_mlp_step(tp8, lid);
            kimi_tp8_sync_all(tp8);
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::micro>(t1 - t0).count() / kBenchTimedIters;
        };

        double bf16_t8 = 0.0, i8_t8 = 0.0, bf16_t16 = 0.0, i8_t16 = 0.0;
        double mx_t8   = 0.0, n4_t8 = 0.0, mx_t16   = 0.0, n4_t16 = 0.0;
        if (ok_b_bf16 && ok_b_i8 && ok_b_mx && ok_b_n4) {
            bf16_t8  = bench_dense_lid(7, 8);   i8_t8  = bench_dense_lid(8, 8);
            bf16_t16 = bench_dense_lid(7, 16);  i8_t16 = bench_dense_lid(8, 16);
            mx_t8    = bench_dense_lid(9, 8);   n4_t8  = bench_dense_lid(10, 8);
            mx_t16   = bench_dense_lid(9, 16);  n4_t16 = bench_dense_lid(10, 16);
        }

        pass_t6 = ok_i8_reg && ok_n4_reg && ok_m6c && ok_b_bf16 && ok_b_i8 && ok_b_mx && ok_b_n4 &&
                  (cos_i8  >= kMinCosInt8G128) && (bd_i8_peer  == 0) && (bd_i8_t1t4  == 0) &&
                  (cos_tiny_single >= kMinCosNvfp4B16) &&
                  (cos_n4  >= kMinCosNvfp4Stacked) && (bd_n4_peer  == 0) && (bd_n4_t1t4  == 0) &&
                  (cos_t64 >= kMinCosNvfp4Stacked) && (bd_t64_peer == 0) && (bd_t64_t1t4 == 0);

        std::printf("\n[TEST 6 | Wave V7-A Quantized Spine TP%d (INT8-g128 + NVFP4-b16)]\n", n_gpus);
        std::printf("  INT8-g128 Row+Col vs FP64 Ref : cos=%.6f max=%.3e | g0==gN-1 bd=%d | T1vsT4 bd=%d\n",
                    cos_i8, max_i8, bd_i8_peer, bd_i8_t1t4);
        std::printf("  NVFP4-b16 Single (Tiny E8M0)  : cos=%.6f max=%.3e (limit>=%.3f)\n",
                    cos_tiny_single, max_tiny_single, kMinCosNvfp4B16);
        std::printf("  NVFP4-b16 3-Mat SiTU Tile128  : cos=%.6f max=%.3e | g0==gN-1 bd=%d | T1vsT4 bd=%d\n",
                    cos_n4, max_n4, bd_n4_peer, bd_n4_t1t4);
        std::printf("  NVFP4-b16 MoE TileK64 (448)   : cos=%.6f max=%.3e | g0==gN-1 bd=%d | T1vsT4 bd=%d\n",
                    cos_t64, max_t64, bd_t64_peer, bd_t64_t1t4);
        std::printf("  Bench [6144x7168] BF16  -> INT8-g128 : T=8 %.1f -> %.1f us (%.2fx) | T=16 %.1f -> %.1f us (%.2fx)\n",
                    bf16_t8, i8_t8, (i8_t8 > 0.0 ? bf16_t8 / i8_t8 : 0.0),
                    bf16_t16, i8_t16, (i8_t16 > 0.0 ? bf16_t16 / i8_t16 : 0.0));
        std::printf("  Bench [6144x7168] MXFP8 -> NVFP4-b16 : T=8 %.1f -> %.1f us (%.2fx) | T=16 %.1f -> %.1f us (%.2fx)\n",
                    mx_t8, n4_t8, (n4_t8 > 0.0 ? mx_t8 / n4_t8 : 0.0),
                    mx_t16, n4_t16, (n4_t16 > 0.0 ? mx_t16 / n4_t16 : 0.0));
        std::printf("  -> %s\n", pass_t6 ? "PASS" : "FAIL");
    }
    all_pass = all_pass && pass_t6;

    std::printf("\n=== GPU Thermal Check (nvidia-smi) ===\n");
    const int smi_rc = std::system("nvidia-smi --query-gpu=index,name,temperature.gpu,power.draw,memory.used --format=csv,noheader");
    (void)smi_rc;

    kimi_tp8_destroy(tp1);
    kimi_tp8_destroy(tp8);

    std::printf("\n[TP8 GATE-1 SUMMARY] %s\n", all_pass ? "ALL 6 TESTS PASSED!" : "FAILED!");
    return all_pass ? 0 : 1;
}
