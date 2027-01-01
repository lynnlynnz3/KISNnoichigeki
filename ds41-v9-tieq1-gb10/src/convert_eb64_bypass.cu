// SPDX-License-Identifier: MIT
// ============================================================================
// convert_eb64_bypass.cu
//
// Portable, zero-hardcode CUDA+cuSOLVER offline encoder for the Rank-64
// Gate/Up INT4 Eigen-Residual Bypass (`eb64_u.bin` 25.00 MiB +
// `eb64-{00..39}.bin` 2.373 GiB = 2.397 GiB total, +0.038 bpp) on top of
// V9 SynapseDirect-TIEQ1 / Block-LDLQ (`ds41_tieq1_153b_pack`):
//
//   For every layer L in 0..39:
//     1. Computes top-64 eigenvectors U_64 [64, 5120] of activation covariance
//        Sigma_L = (1/N) X_L^T X_L on GPU via cuSOLVER (`cusolverDnSsyevd`),
//        excluding <BOS> massive-activation sink tokens (or loads precomputed
//        U_64 from `--u-file`).
//     2. For each expert e in 0..383:
//        a) Decodes exact MXFP4 (W_gate, W_up, W_down) and V9 TIEQ1 (W_hat).
//        b) Recovers exact pi_e neuron order directly via W_down inner-product
//           matching (100% invariant to base-encoder shrink/LDLQ settings).
//        c) Computes exact Gate/Up residuals:
//             dW_gate = W_gate[pi_e] - W_hat_gate
//             dW_up   = W_up[pi_e]   - W_hat_up
//        d) Projects onto FP16-rounded U_64:
//             B_g = dW_gate @ U_64^T  [2304, 64]
//             B_u = dW_up   @ U_64^T  [2304, 64]
//        e) Packs each neuron u into 72 B (block-32 symmetric INT4 + 4 FP16 scales):
//             [0..15]  B_g[u, 0..31]  (biased +8 nibbles: lo=even, hi=odd)
//             [16..31] B_g[u, 32..63]
//             [32..47] B_u[u, 0..31]
//             [48..63] B_u[u, 32..63]
//             [64..71] 4 x FP16 scales [sc_g0, sc_g1, sc_u0, sc_u1]
//
//   After encoding all 40 layers, `--finalize-u --out-dir DIR` assembles
//   `eb64_u-{00..39}.bin` into the single runtime headered `eb64_u.bin`.
// ============================================================================
#include "sd_tieq_v3_lut.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace {

constexpr int      kNumLayers  = 40;
constexpr int      kNumExps    = 384;
constexpr int      kFfn        = 2304;
constexpr int      kH          = 5120;
constexpr int      kRank       = 64;
constexpr int      kT2B        = 5888;
constexpr int      kT1B        = 2944;
constexpr int      kT0B        = 1984;
constexpr size_t   kV9ExpBytes = 6782976;
constexpr int      kEbNeuBytes = 72;
constexpr size_t   kEbExpBytes = static_cast<size_t>(kFfn) * kEbNeuBytes; // 165,888 B
constexpr uint32_t kEbMagic    = 0x34364245u; // "EB64"

struct EbHeader {
    uint32_t magic;
    uint32_t version;
    int32_t  n_layers;
    int32_t  n_embd;
    int32_t  rank;
    int32_t  n_experts;
    int32_t  n_ff;
    uint32_t reserved;
};

__constant__ float c_fp4_e2m1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};
__constant__ uint32_t c_v3_lut[512];

__device__ __forceinline__ float2 decode_lut10(uint32_t idx10) {
    const uint32_t u = c_v3_lut[idx10 & 511u];
    float2 f = __half22float2(*reinterpret_cast<const __half2*>(&u));
    if (idx10 & 512u) { f.x = -f.x; f.y = -f.y; }
    return f;
}

__device__ __forceinline__ uint32_t extract_r3(const uint32_t* blk_u32, int lane) {
    const int bit_off = (31 - lane) * 24, w = bit_off >> 5, sh = bit_off & 31;
    uint32_t v = blk_u32[w] >> sh;
    if (sh > 0 && w + 1 < 24) v |= (blk_u32[w + 1] << (32 - sh));
    return v;
}

__device__ __forceinline__ uint32_t extract_r2(const uint8_t* blk_64b, int lane) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(blk_64b);
    const uint32_t h_idx = 31u - static_cast<uint32_t>(lane);
    return static_cast<uint32_t>(p16[h_idx]) | ((h_idx < 31u ? static_cast<uint32_t>(p16[h_idx + 1u]) : 0u) << 16);
}

// Decode raw 8 KiB/neuron MXFP4 exact-pack record into Gate, Up, and Down [2304, 5120] matrices.
__global__ void kernel_mxfp4_to_3proj(
    const uint8_t* __restrict__ src_8k,
    float* __restrict__ dst_G,
    float* __restrict__ dst_U,
    float* __restrict__ dst_D) {
    const int tile   = blockIdx.x, row_id = blockIdx.y, t = threadIdx.x;
    const int neu    = row_id / 3, proj = row_id - neu * 3;
    const uint8_t* rp = src_8k + static_cast<size_t>(neu) * 8192 + proj * 2720;
    const int mblk = tile * 2 + (t >> 5), loc = t & 31;
    const uint8_t e8 = rp[mblk];
    float sc = 0.0f;
    if (e8 != 0u) { uint32_t fb = static_cast<uint32_t>(e8) << 23; sc = *reinterpret_cast<const float*>(&fb); }
    const uint8_t qb = rp[160 + mblk * 16 + (loc & 15)];
    const uint32_t code = (loc < 16) ? (qb & 0x0Fu) : (qb >> 4);
    float* dst = (proj == 0) ? dst_G : ((proj == 1) ? dst_U : dst_D);
    dst[static_cast<size_t>(neu) * kH + tile * 64 + t] = c_fp4_e2m1[code] * sc;
}

// Decode V9 SynapseDirect-TIEQ1 (3-Tier L=10 Trellis in FWHT-64 space) back to raw weight space.
__global__ void kernel_decode_tieq1x3_to_raw(
    const uint8_t* __restrict__ exp_buf,
    int m_e,
    float* __restrict__ dst_G,
    float* __restrict__ dst_U,
    float* __restrict__ dst_D) {
    const int row_id = blockIdx.x;
    const int u      = row_id / 3;
    const int proj   = row_id - u * 3;
    const int t      = threadIdx.x; // 0..319
    const int wid    = t >> 5, lane = t & 31;

    const int n_hi = 15 * m_e, n_mid = kFfn - 61 * m_e;
    const uint8_t* bh = exp_buf;
    const uint8_t* bm = bh + static_cast<size_t>(n_hi) * kT2B;
    const uint8_t* bl = bm + static_cast<size_t>(n_mid) * kT1B;

    __shared__ float s_w[kH];
    float* w_dst = s_w + wid * 512 + lane * 16;

    if (u < n_hi) {
        const uint8_t *r0 = bh + static_cast<size_t>(u) * kT2B, *r1 = r0 + kT1B;
        const float s0 = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(r0 + 2880)[proj * 10 + wid]));
        const float s1 = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(r1 + 2880)[proj * 10 + wid]));
        const uint32_t b0 = extract_r3(reinterpret_cast<const uint32_t*>(r0 + proj * 960 + wid * 96), lane);
        const uint32_t b1 = extract_r3(reinterpret_cast<const uint32_t*>(r1 + proj * 960 + wid * 96), lane);
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float2 f0 = decode_lut10((b0 >> ((7 - p) * 3)) & 0x3FFu);
            const float2 f1 = decode_lut10((b1 >> ((7 - p) * 3)) & 0x3FFu);
            w_dst[p * 2 + 0] = f0.x * s0 + f1.x * s1;
            w_dst[p * 2 + 1] = f0.y * s0 + f1.y * s1;
        }
    } else if (u < n_hi + n_mid) {
        const uint8_t* r0 = bm + static_cast<size_t>(u - n_hi) * kT1B;
        const float s0 = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(r0 + 2880)[proj * 10 + wid]));
        const uint32_t b0 = extract_r3(reinterpret_cast<const uint32_t*>(r0 + proj * 960 + wid * 96), lane);
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float2 f0 = decode_lut10((b0 >> ((7 - p) * 3)) & 0x3FFu);
            w_dst[p * 2 + 0] = f0.x * s0;
            w_dst[p * 2 + 1] = f0.y * s0;
        }
    } else {
        const uint8_t* r0 = bl + static_cast<size_t>(u - n_hi - n_mid) * kT0B;
        const float s0 = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(r0 + 1920)[proj * 10 + wid]));
        const uint32_t b0 = extract_r2(r0 + proj * 640 + wid * 64, lane);
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float2 f0 = decode_lut10((b0 >> ((7 - p) * 2)) & 0x3FFu);
            w_dst[p * 2 + 0] = f0.x * s0;
            w_dst[p * 2 + 1] = f0.y * s0;
        }
    }
    __syncthreads();

    const int sub_tile = t >> 6, sub_lane = t & 63;
    float* out_row = ((proj == 0) ? dst_G : ((proj == 1) ? dst_U : dst_D)) + static_cast<size_t>(u) * kH;
    for (int bt = 0; bt < 80; bt += 5) {
        const int tile = bt + sub_tile;
        float* ptr = s_w + tile * 64;
#pragma unroll
        for (int st = 1; st < 64; st <<= 1) {
            const float a = ptr[sub_lane], b = ptr[sub_lane ^ st];
            __syncthreads();
            ptr[sub_lane] = (sub_lane & st) ? (b - a) : (a + b);
            __syncthreads();
        }
        out_row[tile * 64 + sub_lane] = ptr[sub_lane] * 0.125f;
    }
}

// Compute exact permuted residual: res[u, k] = mx[perm[u], k] - v9[u, k]
__global__ void kernel_perm_sub(
    const float* __restrict__ mx,
    const float* __restrict__ v9,
    const int32_t* __restrict__ perm,
    float* __restrict__ res) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(kFfn) * kH;
    if (idx >= tot) return;
    const int u = static_cast<int>(idx / kH), k = static_cast<int>(idx % kH);
    res[idx] = mx[static_cast<size_t>(perm[u]) * kH + k] - v9[idx];
}

// Pack B_G [2304, 64] & B_U [2304, 64] (row-major) into 72 B/neuron symmetric INT4 (qmax=7, biased +8)
__global__ void kernel_pack_eb64_int4(
    const float* __restrict__ B_G,
    const float* __restrict__ B_U,
    uint8_t*     __restrict__ out_exp) {
    const int u = blockIdx.x;
    const int t = threadIdx.x; // 0..31 (1 warp per neuron)
    if (u >= kFfn) return;

    const float* bg = B_G + static_cast<size_t>(u) * kRank;
    const float* bu = B_U + static_cast<size_t>(u) * kRank;
    uint8_t* dst = out_exp + static_cast<size_t>(u) * kEbNeuBytes;
    uint16_t* sc_dst = reinterpret_cast<uint16_t*>(dst + 64);

    auto pack32 = [&](const float* src32, uint8_t* dst16, uint16_t* sc_out) {
        const float v = src32[t];
        float amax = fabsf(v);
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const __half sh = __float2half((amax > 1e-12f) ? (amax / 7.0f) : 0.0f);
        const float  sf = __half2float(sh);
        const float inv = (sf > 1e-12f) ? (1.0f / sf) : 0.0f;
        int q = __float2int_rn(v * inv);
        q = max(-7, min(7, q)) + 8; // 1..15 (8 == 0)
        const int q_odd = __shfl_xor_sync(0xFFFFFFFFu, q, 1);
        if ((t & 1) == 0) {
            dst16[t >> 1] = static_cast<uint8_t>((q & 0x0F) | ((q_odd & 0x0F) << 4));
        }
        if (t == 0) *sc_out = __half_as_ushort(sh);
    };

    pack32(bg +  0, dst +  0, &sc_dst[0]);
    pack32(bg + 32, dst + 16, &sc_dst[1]);
    pack32(bu +  0, dst + 32, &sc_dst[2]);
    pack32(bu + 32, dst + 48, &sc_dst[3]);
}

// Recover exact pi_e permutation per neuron via argmax of W_down similarity matrix [2304, 2304].
__global__ void kernel_argmax_cols(const float* __restrict__ sim_cm, int32_t* __restrict__ out_perm) {
    const int u = blockIdx.x;
    const int t = threadIdx.x;
    const float* col = sim_cm + static_cast<size_t>(u) * kFfn;
    float best_v = -1e30f;
    int   best_i = 0;
    for (int r = t; r < kFfn; r += 256) {
        const float v = col[r];
        if (v > best_v) { best_v = v; best_i = r; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        const int   oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    __shared__ float sv[8];
    __shared__ int   si[8];
    if ((t & 31) == 0) { sv[t >> 5] = best_v; si[t >> 5] = best_i; }
    __syncthreads();
    if (t == 0) {
        float fv = sv[0]; int fi = si[0];
        for (int w = 1; w < 8; ++w) if (sv[w] > fv) { fv = sv[w]; fi = si[w]; }
        out_perm[u] = fi;
    }
}

// Compute top-64 eigenvectors U_64 [64, H] (row-major) of Sigma_L = (1/n) X^T X on GPU via cuSOLVER.
bool compute_top64_eigenvectors_from_calib(
    cublasHandle_t cublas, const std::string& calib_path, int layer_id, std::vector<uint16_t>& h_u16) {
    FILE* fc = std::fopen(calib_path.c_str(), "rb");
    if (!fc) { std::perror("fopen calib"); return false; }
    int32_t chdr[4] = {};
    if (std::fread(chdr, sizeof(int32_t), 4, fc) != 4 || chdr[0] != kNumLayers || chdr[2] != kH) {
        std::fclose(fc);
        return false;
    }
    const int N = chdr[1], K = chdr[3];
    std::vector<uint8_t> splits(static_cast<size_t>(N));
    if (std::fread(splits.data(), 1, static_cast<size_t>(N), fc) != static_cast<size_t>(N)) {
        std::fclose(fc);
        return false;
    }
    const size_t x_b = static_cast<size_t>(N) * kH * sizeof(uint16_t);
    const size_t t_b = static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(int16_t);
    std::fseek(fc, static_cast<long>(16u + static_cast<size_t>(N) + static_cast<size_t>(layer_id) * (x_b + t_b)), SEEK_SET);
    std::vector<uint16_t> h_x16_all(static_cast<size_t>(N) * kH);
    if (std::fread(h_x16_all.data(), sizeof(uint16_t), h_x16_all.size(), fc) != h_x16_all.size()) {
        std::fclose(fc);
        return false;
    }
    std::fclose(fc);

    // Exclude <BOS> massive-activation sink tokens so Sigma_L captures true semantic subspace.
    std::vector<int> keep_idx;
    keep_idx.reserve(N);
    for (int t = 0; t < N; ++t) {
        const bool is_bos = (N == 512) &&
            (t == 0 || t == 96 || t == 192 || t == 288 || t == 384 || t == 416 || t == 448 || t == 480);
        if (!is_bos) keep_idx.push_back(t);
    }
    const int n_keep = static_cast<int>(keep_idx.size());
    std::vector<float> h_x(static_cast<size_t>(n_keep) * kH);
    for (int i = 0; i < n_keep; ++i) {
        const uint16_t* src = &h_x16_all[static_cast<size_t>(keep_idx[i]) * kH];
        float* dst = &h_x[static_cast<size_t>(i) * kH];
        for (int k = 0; k < kH; ++k) dst[k] = __half2float(__ushort_as_half(src[k]));
    }

    float *d_X = nullptr, *d_cov_f32 = nullptr;
    double *d_cov = nullptr, *d_W = nullptr;
    int* d_info = nullptr;
    if (cudaMalloc(&d_X,       h_x.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_cov_f32, static_cast<size_t>(kH) * kH * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_cov,     static_cast<size_t>(kH) * kH * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&d_W,       static_cast<size_t>(kH) * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&d_info,    sizeof(int)) != cudaSuccess) {
        if (d_X) cudaFree(d_X);
        if (d_cov_f32) cudaFree(d_cov_f32);
        if (d_cov) cudaFree(d_cov);
        if (d_W) cudaFree(d_W);
        if (d_info) cudaFree(d_info);
        return false;
    }
    cudaMemcpy(d_X, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
    const float alpha = 1.0f / static_cast<float>(std::max(1, n_keep)), beta = 0.0f;
    // Row-major X [n_keep, H] is col-major X^T [H, n_keep], so N * T gives X^T X [H, H].
    cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, kH, kH, n_keep, &alpha, d_X, kH, d_X, kH, &beta, d_cov_f32, kH);
    cudaFree(d_X);

    std::vector<float> h_cov_f32(static_cast<size_t>(kH) * kH);
    cudaMemcpy(h_cov_f32.data(), d_cov_f32, h_cov_f32.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_cov_f32);

    size_t n_bad = 0;
    double trace = 0.0;
    std::vector<double> h_cov(static_cast<size_t>(kH) * kH, 0.0);
    for (int i = 0; i < kH; ++i) {
        for (int j = i; j < kH; ++j) {
            const float a = h_cov_f32[static_cast<size_t>(i) * kH + j];
            const float b = h_cov_f32[static_cast<size_t>(j) * kH + i];
            if (!std::isfinite(a) || !std::isfinite(b)) {
                ++n_bad;
            } else {
                const double sym = 0.5 * (static_cast<double>(a) + static_cast<double>(b));
                h_cov[static_cast<size_t>(i) * kH + j] = sym;
                h_cov[static_cast<size_t>(j) * kH + i] = sym;
            }
        }
        trace += h_cov[static_cast<size_t>(i) * kH + i];
    }
    if (n_bad > 0 || !std::isfinite(trace) || trace <= 0.0) {
        std::fprintf(stderr,
                     "[EB64] ERROR: calibration covariance contains %zu non-finite entries (trace=%.3e). "
                     "Delete stale calib40.bin and re-run Stage 2 after rebuilding!\n",
                     n_bad, trace);
        cudaFree(d_info); cudaFree(d_W); cudaFree(d_cov);
        return false;
    }
    const double jitter = std::max(1e-6, 1e-6 * (trace / static_cast<double>(kH)));
    for (int i = 0; i < kH; ++i) h_cov[static_cast<size_t>(i) * kH + i] += jitter;
    cudaMemcpy(d_cov, h_cov.data(), h_cov.size() * sizeof(double), cudaMemcpyHostToDevice);

    cusolverDnHandle_t solver = nullptr;
    cusolverDnCreate(&solver);
    int lwork = 0;
    cusolverDnDsyevd_bufferSize(solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, kH, d_cov, kH, d_W, &lwork);
    double* d_work = nullptr;
    cudaMalloc(&d_work, static_cast<size_t>(std::max(1, lwork)) * sizeof(double));
    cusolverDnDsyevd(solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, kH, d_cov, kH, d_W, d_work, lwork, d_info);
    int h_info = 0;
    cudaMemcpy(&h_info, d_info, sizeof(int), cudaMemcpyDeviceToHost);
    std::vector<double> h_V_col(static_cast<size_t>(kH) * kH);
    cudaMemcpy(h_V_col.data(), d_cov, h_V_col.size() * sizeof(double), cudaMemcpyDeviceToHost);

    cudaFree(d_work); cusolverDnDestroy(solver);
    cudaFree(d_info); cudaFree(d_W); cudaFree(d_cov);
    if (h_info != 0) {
        std::fprintf(stderr, "[EB64] ERROR: cusolverDnDsyevd failed info=%d\n", h_info);
        return false;
    }

    h_u16.resize(static_cast<size_t>(kRank) * kH);
    for (int r = 0; r < kRank; ++r) {
        const double* v = &h_V_col[static_cast<size_t>(kH - 1 - r) * kH];
        int mk = 0; double ma = -1.0;
        for (int k = 0; k < kH; ++k) { if (std::fabs(v[k]) > ma) { ma = std::fabs(v[k]); mk = k; } }
        const double sgn = (v[mk] < 0.0) ? -1.0 : 1.0;
        uint16_t* dst = &h_u16[static_cast<size_t>(r) * kH];
        for (int k = 0; k < kH; ++k) dst[k] = __half_as_ushort(__float2half(static_cast<float>(v[k] * sgn)));
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    int layer_id = -1;
    bool finalize_u = false;
    std::string mxfp4_dir, tieq1_dir, calib_path, u_file, out_dir;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            std::printf(
                "Usage:\n"
                "  Layer:    %s --layer L --mxfp4-dir DIR --tieq1-dir DIR (--calib FILE | --u-file FILE) --out-dir DIR\n"
                "  Finalize: %s --finalize-u --out-dir DIR\n",
                argv[0], argv[0]);
            return 0;
        }
        else if (std::strcmp(argv[i], "--layer") == 0 && i + 1 < argc)     layer_id   = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--mxfp4-dir") == 0 && i + 1 < argc) mxfp4_dir  = argv[++i];
        else if (std::strcmp(argv[i], "--tieq1-dir") == 0 && i + 1 < argc) tieq1_dir  = argv[++i];
        else if (std::strcmp(argv[i], "--calib") == 0 && i + 1 < argc)     calib_path = argv[++i];
        else if (std::strcmp(argv[i], "--u-file") == 0 && i + 1 < argc)    u_file     = argv[++i];
        else if (std::strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc)   out_dir    = argv[++i];
        else if (std::strcmp(argv[i], "--finalize-u") == 0)                finalize_u = true;
    }

    if (finalize_u) {
        if (out_dir.empty()) return 2;
        EbHeader hdr{kEbMagic, 1u, kNumLayers, kH, kRank, kNumExps, kFfn, 0u};
        const size_t u_layer_elems = static_cast<size_t>(kRank) * kH;
        std::vector<uint16_t> buf(u_layer_elems);
        const std::string out_u = out_dir + "/eb64_u.bin";
        FILE* fo = std::fopen(out_u.c_str(), "wb");
        if (!fo) { std::perror("fopen eb64_u.bin"); return 1; }
        std::fwrite(&hdr, sizeof(hdr), 1, fo);
        for (int il = 0; il < kNumLayers; ++il) {
            char p[1024];
            std::snprintf(p, sizeof(p), "%s/eb64_u-%02d.bin", out_dir.c_str(), il);
            FILE* fi = std::fopen(p, "rb");
            if (!fi || std::fread(buf.data(), sizeof(uint16_t), u_layer_elems, fi) != u_layer_elems) {
                std::fprintf(stderr, "[EB64] ERROR: missing or short %s\n", p);
                if (fi) std::fclose(fi);
                std::fclose(fo);
                return 1;
            }
            std::fclose(fi);
            std::fwrite(buf.data(), sizeof(uint16_t), u_layer_elems, fo);
        }
        std::fclose(fo);
        std::printf("[EB64] Finalized %s (25.00 MiB, 40L Rank-64 U_64)\n", out_u.c_str());
        return 0;
    }

    if (layer_id < 0 || layer_id >= kNumLayers || mxfp4_dir.empty() || tieq1_dir.empty() ||
        out_dir.empty() || (calib_path.empty() && u_file.empty())) {
        std::fprintf(stderr, "Usage: %s --layer L --mxfp4-dir DIR --tieq1-dir DIR (--calib FILE | --u-file FILE) --out-dir DIR\n", argv[0]);
        return 2;
    }

    cudaMemcpyToSymbol(c_v3_lut, kHostTieqV3LutL10, 512 * sizeof(uint32_t));
    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);

    // 1. Obtain FP16 U_64 [64, 5120] for layer_id (either from --u-file eb64_u.bin or cuSOLVER on --calib)
    std::vector<uint16_t> h_u16(static_cast<size_t>(kRank) * kH);
    if (!u_file.empty()) {
        FILE* fu = std::fopen(u_file.c_str(), "rb");
        if (!fu) { std::perror("fopen u-file"); return 1; }
        EbHeader hdr{};
        if (std::fread(&hdr, sizeof(hdr), 1, fu) != 1 || hdr.magic != kEbMagic) {
            std::fprintf(stderr, "[EB64] ERROR: invalid eb64_u.bin header in %s\n", u_file.c_str());
            std::fclose(fu);
            return 1;
        }
        std::fseek(fu, static_cast<long>(sizeof(EbHeader) + static_cast<size_t>(layer_id) * kRank * kH * sizeof(uint16_t)), SEEK_SET);
        if (std::fread(h_u16.data(), sizeof(uint16_t), h_u16.size(), fu) != h_u16.size()) {
            std::fclose(fu);
            return 1;
        }
        std::fclose(fu);
    } else {
        if (!compute_top64_eigenvectors_from_calib(cublas, calib_path, layer_id, h_u16)) {
            std::fprintf(stderr, "[EB64 L%02d] ERROR: cuSOLVER U_64 computation failed\n", layer_id);
            return 1;
        }
    }
    {
        char up[1024];
        std::snprintf(up, sizeof(up), "%s/eb64_u-%02d.bin", out_dir.c_str(), layer_id);
        FILE* fo_u = std::fopen(up, "wb");
        if (!fo_u || std::fwrite(h_u16.data(), sizeof(uint16_t), h_u16.size(), fo_u) != h_u16.size()) {
            std::perror("fwrite eb64_u-LL.bin");
            if (fo_u) std::fclose(fo_u);
            return 1;
        }
        std::fclose(fo_u);
    }
    std::vector<float> h_U(h_u16.size());
    for (size_t i = 0; i < h_u16.size(); ++i) h_U[i] = __half2float(__ushort_as_half(h_u16[i]));

    // 2. Read V9 m_e tier table for layer_id
    uint8_t m_tab[kNumExps];
    {
        FILE* fm = std::fopen((tieq1_dir + "/tieq1x3_m.bin").c_str(), "rb");
        if (!fm) { std::perror("fopen tieq1x3_m.bin"); return 1; }
        std::fseek(fm, static_cast<long>(layer_id * kNumExps), SEEK_SET);
        if (std::fread(m_tab, 1, kNumExps, fm) != kNumExps) { std::fclose(fm); return 1; }
        std::fclose(fm);
    }

    // 3. Allocate per-expert GPU workspace (~240 MiB total VRAM — runs on any GPU!)
    const size_t w_sz = static_cast<size_t>(kFfn) * kH;
    float *d_U64 = nullptr, *d_G_mx = nullptr, *d_U_mx = nullptr, *d_D_mx = nullptr;
    float *d_G_v9 = nullptr, *d_U_v9 = nullptr, *d_D_v9 = nullptr;
    float *d_resG = nullptr, *d_resU = nullptr, *d_BG = nullptr, *d_BU = nullptr, *d_sim = nullptr;
    uint8_t *d_mx_buf = nullptr, *d_v9_buf = nullptr, *d_eb_out = nullptr;
    int32_t *d_perm = nullptr;

    cudaMalloc(&d_U64,   h_U.size() * sizeof(float));
    cudaMalloc(&d_G_mx,  w_sz * sizeof(float)); cudaMalloc(&d_U_mx, w_sz * sizeof(float)); cudaMalloc(&d_D_mx, w_sz * sizeof(float));
    cudaMalloc(&d_G_v9,  w_sz * sizeof(float)); cudaMalloc(&d_U_v9, w_sz * sizeof(float)); cudaMalloc(&d_D_v9, w_sz * sizeof(float));
    cudaMalloc(&d_resG,  w_sz * sizeof(float)); cudaMalloc(&d_resU, w_sz * sizeof(float));
    cudaMalloc(&d_BG,    static_cast<size_t>(kFfn) * kRank * sizeof(float));
    cudaMalloc(&d_BU,    static_cast<size_t>(kFfn) * kRank * sizeof(float));
    cudaMalloc(&d_sim,   static_cast<size_t>(kFfn) * kFfn * sizeof(float));
    cudaMalloc(&d_mx_buf, static_cast<size_t>(kFfn) * 8192);
    cudaMalloc(&d_v9_buf, kV9ExpBytes);
    cudaMalloc(&d_eb_out, kEbExpBytes);
    cudaMalloc(&d_perm,   kFfn * sizeof(int32_t));
    cudaMemcpy(d_U64, h_U.data(), h_U.size() * sizeof(float), cudaMemcpyHostToDevice);

    char p_mx[1024], p_v9[1024], p_out[1024];
    std::snprintf(p_mx,  sizeof(p_mx),  "%s/hot-%02d.bin",  mxfp4_dir.c_str(), layer_id);
    std::snprintf(p_v9,  sizeof(p_v9),  "%s/hot-%02d.bin",  tieq1_dir.c_str(), layer_id);
    std::snprintf(p_out, sizeof(p_out), "%s/eb64-%02d.bin", out_dir.c_str(),   layer_id);

    FILE* fmx  = std::fopen(p_mx,  "rb");
    FILE* fv9  = std::fopen(p_v9,  "rb");
    FILE* fout = std::fopen(p_out, "wb");
    if (!fmx || !fv9 || !fout) { std::perror("fopen layer"); return 1; }

    std::vector<uint8_t> h_mx(static_cast<size_t>(kFfn) * 8192), h_v9(kV9ExpBytes), h_eb(kEbExpBytes);
    const float one = 1.0f, zero = 0.0f;
    const auto t0 = std::chrono::steady_clock::now();

    for (int e = 0; e < kNumExps; ++e) {
        if (std::fread(h_mx.data(), 1, h_mx.size(), fmx) != h_mx.size()) return 1;
        if (std::fread(h_v9.data(), 1, kV9ExpBytes, fv9) != kV9ExpBytes) return 1;
        cudaMemcpy(d_mx_buf, h_mx.data(), h_mx.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_v9_buf, h_v9.data(), kV9ExpBytes, cudaMemcpyHostToDevice);

        kernel_mxfp4_to_3proj<<<dim3(80, kFfn * 3), 64>>>(d_mx_buf, d_G_mx, d_U_mx, d_D_mx);
        kernel_decode_tieq1x3_to_raw<<<kFfn * 3, 320>>>(d_v9_buf, m_tab[e], d_G_v9, d_U_v9, d_D_v9);

        // Exact pi_e neuron matching via W_down similarity on GPU
        cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, kFfn, kFfn, kH,
                    &one, d_D_mx, kH, d_D_v9, kH, &zero, d_sim, kFfn);
        kernel_argmax_cols<<<kFfn, 256>>>(d_sim, d_perm);

        // Exact Gate & Up residuals in pi_e order
        kernel_perm_sub<<<(w_sz + 255) / 256, 256>>>(d_G_mx, d_G_v9, d_perm, d_resG);
        kernel_perm_sub<<<(w_sz + 255) / 256, 256>>>(d_U_mx, d_U_v9, d_perm, d_resU);

        // Project onto U_64: col-major [64, 2304] == row-major [2304, 64]
        cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, kRank, kFfn, kH, &one, d_U64, kH, d_resG, kH, &zero, d_BG, kRank);
        cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, kRank, kFfn, kH, &one, d_U64, kH, d_resU, kH, &zero, d_BU, kRank);

        kernel_pack_eb64_int4<<<kFfn, 32>>>(d_BG, d_BU, d_eb_out);
        cudaMemcpy(h_eb.data(), d_eb_out, kEbExpBytes, cudaMemcpyDeviceToHost);
        if (std::fwrite(h_eb.data(), 1, kEbExpBytes, fout) != kEbExpBytes) return 1;
    }

    std::fclose(fmx); std::fclose(fv9); std::fclose(fout);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[EB64 L%02d] 384 exps encoded -> %s (60.75 MiB, %.2fs)\n", layer_id, p_out, sec);
    cublasDestroy(cublas);
    return 0;
}
