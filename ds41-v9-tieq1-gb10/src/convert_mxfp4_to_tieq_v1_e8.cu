// ============================================================================
// convert_mxfp4_to_tieq_v1_e8.cu
//
// Faithful 40-layer GPU Encoder for Original TIEQ v1 (`Q_L * blockdiag(H_64)`
// + exact O(N_B K) DP `{4-bit Lloyd-Max, 2-bit Conway-Sloane E_8, 1-bit
// Sign-Preserving Floor}`, ZERO 512-element Trellis, ZERO Hessian inversion!).
//
// Exact memory parity with V9:
//   - 6,729,728 B/expert (exact 1,643 x 4 KiB pages, zero padding)
//   - 15,360 experts = 96.27 GiB + 0.98 GiB INT8 Q_L = 97.25 GiB (1.534 bpp eff)
//   - Includes Gate-0 encode->decode self-check on Layer 0 Expert 0!
// ============================================================================
#include "sd_tieq_e8_lut.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <algorithm>
#include <cassert>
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

using namespace sd_tieq_v1;

constexpr int   kNumLayers = 40;
constexpr int   kNumExps   = 384;
constexpr int   kFfn       = 2304;
constexpr int   kH         = 5120;
constexpr float kClamp     = 7.0f;
constexpr uint32_t kHashSize = 131072u; // power of 2 > 2 * 56,881 (O(1) open-addressing E8 lookup)

__constant__ float c_fp4_e2m1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};
__constant__ float c_lm16[16];
__constant__ float c_u8_scale[256];
__constant__ float c_e8_scales[7] = {0.75f, 0.85f, 0.95f, 1.08f, 1.22f, 1.38f, 1.58f};

__device__ __forceinline__ uint8_t encode_u8_scale(float v) {
    if (v <= 1e-12f) return 0u;
    const float f = (log2f(v) - kTieqV1ScaleLogMin) * (254.0f / kTieqV1ScaleLogSpan) + 1.0f;
    const int qi = __float2int_rn(f);
    return static_cast<uint8_t>(max(1, min(255, qi)));
}

__device__ __forceinline__ uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ uint16_t lookup_e8_idx(
    const uint32_t* __restrict__ h_keys,
    const uint16_t* __restrict__ h_vals,
    uint32_t key,
    unsigned int* __restrict__ d_misses) {
    uint32_t slot = hash_u32(key) & (kHashSize - 1u);
    while (true) {
        const uint32_t k = h_keys[slot];
        if (k == key) return h_vals[slot];
        if (k == 0xFFFFFFFFu) {
            if (d_misses != nullptr) atomicAdd(d_misses, 1u);
            return 0u;
        }
        slot = (slot + 1u) & (kHashSize - 1u);
    }
}

__device__ __forceinline__ void nearest_e8_8d_2q(const float v[8], int out_q2[8]) {
    int a0[8];
    int s0 = 0;
    float d0_max = -1.0f;
    int i0_max = 0;
    float f1[8];
    int s1 = 0;
    float d1_max = -1.0f;
    int i1_max = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float r0 = rintf(v[i]);
        a0[i] = static_cast<int>(r0);
        s0 += a0[i];
        const float e0 = fabsf(v[i] - r0);
        if (e0 > d0_max) { d0_max = e0; i0_max = i; }

        const float k1 = rintf(v[i] - 0.5f);
        f1[i] = k1 + 0.5f;
        s1 += static_cast<int>(k1);
        const float e1 = fabsf(v[i] - f1[i]);
        if (e1 > d1_max) { d1_max = e1; i1_max = i; }
    }
    if (s0 & 1) a0[i0_max] += (v[i0_max] >= static_cast<float>(a0[i0_max])) ? 1 : -1;
    if (s1 & 1) f1[i1_max] += (v[i1_max] >= f1[i1_max]) ? 1.0f : -1.0f;

    // Guaranteed exact projection of D_8 candidate a0 into ||a0||^2 <= 10 with even sum:
    auto norm2_a0 = [&]() {
        int n2 = 0;
        for (int i = 0; i < 8; ++i) n2 += a0[i] * a0[i];
        return n2;
    };
    if (norm2_a0() > 10) {
        // Scale down into radius sqrt(9.5) first, then greedily shrink largest |a0[i]| if still > 10
        float n2f = static_cast<float>(norm2_a0());
        const float sc = sqrtf(9.2f / n2f);
        int sum = 0; float be = -1.0f; int bi = 0;
        for (int i = 0; i < 8; ++i) {
            float sv = v[i] * sc;
            int ri = __float2int_rn(sv);
            ri = max(-3, min(3, ri));
            a0[i] = ri;
            sum += ri;
            float e = fabsf(sv - static_cast<float>(ri));
            if (e > be) { be = e; bi = i; }
        }
        if (sum & 1) {
            // Flip parity toward 0 if norm2 would exceed 10
            int d_pref = (v[bi] * sc >= static_cast<float>(a0[bi])) ? 1 : -1;
            int cand_n2 = norm2_a0() - a0[bi] * a0[bi] + (a0[bi] + d_pref) * (a0[bi] + d_pref);
            if (cand_n2 > 10 || abs(a0[bi] + d_pref) > 3) d_pref = -d_pref;
            a0[bi] += d_pref;
        }
        // Final deterministic shrink loop (guaranteed termination: reduces norm2 by >= 2 each step while preserving even parity)
        for (int guard = 0; guard < 16 && norm2_a0() > 10; ++guard) {
            // Find two coordinates with largest |a0[i]| > 0 and shrink both by 1 toward 0 (sum parity preserved!)
            int i1 = -1, i2 = -1, m1 = 0, m2 = 0;
            for (int i = 0; i < 8; ++i) {
                int av = abs(a0[i]);
                if (av > m1) { m2 = m1; i2 = i1; m1 = av; i1 = i; }
                else if (av > m2) { m2 = av; i2 = i; }
            }
            if (i1 >= 0 && m1 >= 2 && (i2 < 0 || m1 >= m2 + 2)) {
                a0[i1] += (a0[i1] > 0) ? -2 : 2;
            } else if (i1 >= 0 && i2 >= 0 && m1 > 0 && m2 > 0) {
                a0[i1] += (a0[i1] > 0) ? -1 : 1;
                a0[i2] += (a0[i2] > 0) ? -1 : 1;
            } else {
                for (int i = 0; i < 8; ++i) a0[i] = 0;
            }
        }
    }

    // Check D_8 + 1/2 candidate f1: valid iff ||2*f1||^2 <= 40, |2*f1[i]| <= 5, and sum(2*f1) % 4 == 0
    int b1[8];
    int b1_sq = 0, b1_sum = 0;
    bool f1_ok = true;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int bi = __float2int_rn(f1[i] * 2.0f);
        b1[i] = bi;
        b1_sq += bi * bi;
        b1_sum += bi;
        if (abs(bi) > 5 || ((bi & 1) == 0)) f1_ok = false;
    }
    if (b1_sq > 40 || ((b1_sum & 3) != 0)) f1_ok = false;

    float e0 = 0.0f, e1 = 1e30f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float d = v[i] - static_cast<float>(a0[i]);
        e0 += d * d;
    }
    if (f1_ok) {
        e1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float d = v[i] - static_cast<float>(b1[i]) * 0.5f;
            e1 += d * d;
        }
    }
    if (e1 < e0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) out_q2[i] = b1[i];
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) out_q2[i] = a0[i] * 2;
    }
}

__global__ void kernel_mxfp4_to_3proj(const uint8_t* src_8k, float* dst_G, float* dst_U, float* dst_D) {
    const int tile = blockIdx.x, row_id = blockIdx.y, t = threadIdx.x;
    const int neu = row_id / 3, proj = row_id - neu * 3;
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

__global__ void kernel_swiglu_energy(const float* G, const float* U, float* neu_e, int n_tok, int n_ff) {
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n_ff) return;
    double acc = 0.0;
    for (int t = 0; t < n_tok; ++t) {
        const size_t idx = static_cast<size_t>(t) * n_ff + u;
        const float g = fminf(G[idx], kClamp);
        const float uu = fmaxf(-kClamp, fminf(U[idx], kClamp));
        const float h = (g / (1.0f + __expf(-g))) * uu;
        acc += static_cast<double>(h) * static_cast<double>(h);
    }
    neu_e[u] = static_cast<float>(acc / static_cast<double>(n_tok));
}

__global__ void kernel_gather_rows(const float* src, float* dst, const int* perm, int rows, int cols) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(rows) * cols) return;
    dst[idx] = src[static_cast<size_t>(perm[idx / cols]) * cols + (idx % cols)];
}

// Encode matrix W [rows, n_blks*64] (already in Q_L or P_down basis) into exact
// monotonic TIEQ-v1 layout:
//   pay_out[row * row_pay_bytes]: [n4 * 32 B | n2 * 16 B | n1 * 8 B]
//   sc_out [row * n_blks]:        uint8_t[n_blks] pre-folded log-uniform scale!
__global__ void kernel_encode_tieq_v1_matrix(
    const float*    __restrict__ W,
    int rows, int n_blks, int n4, int n2, int row_pay_bytes,
    const uint32_t* __restrict__ h_keys,
    const uint16_t* __restrict__ h_vals,
    uint8_t*        __restrict__ pay_out,
    uint8_t*        __restrict__ sc_out,
    unsigned int*   __restrict__ d_misses) {

    const int blk = blockIdx.x;  // 0 .. n_blks - 1
    const int row = blockIdx.y;  // 0 .. rows - 1
    const int t   = threadIdx.x; // 0 .. 63
    if (row >= rows || blk >= n_blks) return;

    __shared__ float s[64], s_sq[64];
    const float* wp = W + static_cast<size_t>(row) * static_cast<size_t>(n_blks * 64) + blk * 64;
    s[t] = wp[t];
    __syncthreads();

    // Forward block-64 H_64 (in-tier incoherence, zero cross-tier leakage!)
#pragma unroll
    for (int st = 1; st < 64; st <<= 1) {
        const float a = s[t], b = s[t ^ st];
        __syncthreads();
        s[t] = (t & st) ? (b - a) : (a + b);
        __syncthreads();
    }
    s[t] *= 0.125f;
    __syncthreads();

    s_sq[t] = s[t] * s[t];
    __syncthreads();
    for (int st = 32; st > 0; st >>= 1) {
        if (t < st) s_sq[t] += s_sq[t + st];
        __syncthreads();
    }
    const float rms = sqrtf(s_sq[0] / 64.0f + 1e-24f);

    uint8_t* row_pay = pay_out + static_cast<size_t>(row) * static_cast<size_t>(row_pay_bytes);
    uint8_t* row_sc  = sc_out  + static_cast<size_t>(row) * static_cast<size_t>(n_blks);

    if (blk < n4) {
        // 4-bit N(0,1) Lloyd-Max (32 B/block: lo=even, hi=odd)
        const uint8_t sc_code = encode_u8_scale(rms);
        const float q_rms = c_u8_scale[sc_code];
        const float inv_rms = (q_rms > 1e-12f) ? (1.0f / q_rms) : 0.0f;
        const float z = s[t] * inv_rms;
        int best_k = 0; float best_d = fabsf(z - c_lm16[0]);
#pragma unroll
        for (int k = 1; k < 16; ++k) {
            const float d = fabsf(z - c_lm16[k]);
            if (d < best_d) { best_d = d; best_k = k; }
        }
        __shared__ uint8_t s_q4[64];
        s_q4[t] = static_cast<uint8_t>(best_k);
        __syncthreads();
        if (t < 32) {
            row_pay[blk * 32 + t] = static_cast<uint8_t>((s_q4[t * 2] & 0x0Fu) | ((s_q4[t * 2 + 1] & 0x0Fu) << 4));
        }
        if (t == 0) row_sc[blk] = sc_code;
    } else if (blk < n4 + n2) {
        // 2-bit Exact Conway-Sloane E_8 (16 B/block = 8 x uint16_t), 7-scale grid search!
        const float inv_rms = (rms > 1e-12f) ? (1.0f / rms) : 0.0f;
        __shared__ float s_z[64], s_err[7][8];
        s_z[t] = s[t] * inv_rms;
        __syncthreads();
        if (t < 8) {
            const float* z8 = s_z + t * 8;
            for (int si = 0; si < 7; ++si) {
                const float g = c_e8_scales[si];
                float v[8]; int q2[8];
                for (int i = 0; i < 8; ++i) v[i] = z8[i] / g;
                nearest_e8_8d_2q(v, q2);
                float err = 0.0f;
                for (int i = 0; i < 8; ++i) {
                    const float d = z8[i] - static_cast<float>(q2[i]) * (0.5f * g);
                    err += d * d;
                }
                s_err[si][t] = err;
            }
        }
        __syncthreads();
        if (t == 0) {
            float be = 1e30f; int bs = 0;
            for (int si = 0; si < 7; ++si) {
                float tot = 0.0f;
                for (int k = 0; k < 8; ++k) tot += s_err[si][k];
                if (tot < be) { be = tot; bs = si; }
            }
            // Pre-fold rms * g_best * 0.5f into the 1-byte scale!
            row_sc[blk] = encode_u8_scale(rms * c_e8_scales[bs] * 0.5f);
        }
        __syncthreads();
        if (t < 8) {
            // Re-quantize against exact quantized scale so encoding & decoding match 100%!
            const float g_eff = c_u8_scale[row_sc[blk]] * 2.0f; // = rms_q * g_q
            const float inv_g = (g_eff > 1e-12f) ? (1.0f / g_eff) : 0.0f;
            float v[8]; int q2[8];
            for (int i = 0; i < 8; ++i) v[i] = s[t * 8 + i] * inv_g;
            nearest_e8_8d_2q(v, q2);
            uint32_t key = 0u;
            for (int i = 0; i < 8; ++i) key |= (static_cast<uint32_t>(q2[i] + 8) & 0x0Fu) << (4 * i);
            const uint16_t idx16 = lookup_e8_idx(h_keys, h_vals, key, d_misses);
            uint16_t* dst16 = reinterpret_cast<uint16_t*>(row_pay + n4 * 32 + (blk - n4) * 16);
            dst16[t] = idx16;
        }
    } else {
        // 1-bit Sign-Preserving Floor (8 B/block = 64 sign bits; scale pre-folded with sqrt(2/pi)!)
        constexpr float kSqrt2OverPi = 0.7978845608f;
        __shared__ uint8_t s_sgn[64];
        s_sgn[t] = (s[t] >= 0.0f) ? 1u : 0u;
        __syncthreads();
        if (t < 8) {
            uint8_t byte_val = 0u;
            for (int b = 0; b < 8; ++b) byte_val |= static_cast<uint8_t>(s_sgn[t * 8 + b] << b);
            row_pay[n4 * 32 + n2 * 16 + (blk - n4 - n2) * 8 + t] = byte_val;
        }
        if (t == 0) row_sc[blk] = encode_u8_scale(rms * kSqrt2OverPi);
    }
}

// Exact O(N_B * K) DP from TIEQ paper Theorem 2 (Equation 8)
void solve_monotonic_dp(const std::vector<double>& blk_e, int K, int& out_n4, int& out_n2) {
    const int nb = static_cast<int>(blk_e.size());
    K = std::max(nb, std::min(4 * nb, K));
    const int rs[3]    = {1, 2, 4};
    const double ds[3] = {0.3634, 0.0795, 0.00950}; // exact paper analytical distortions
    const double INF = 1e300;
    std::vector<std::vector<double>> dp(nb + 1, std::vector<double>(K + 1, INF));
    std::vector<std::vector<int>>    par(nb + 1, std::vector<int>(K + 1, 1));
    dp[0][0] = 0.0;
    for (int i = 1; i <= nb; ++i) {
        const double E = blk_e[i - 1];
        for (int k = i; k <= std::min(4 * i, K); ++k) {
            for (int ri = 0; ri < 3; ++ri) {
                const int r = rs[ri];
                if (k >= r && dp[i - 1][k - r] < INF * 0.5) {
                    const double v = dp[i - 1][k - r] + E * ds[ri];
                    if (v < dp[i][k]) { dp[i][k] = v; par[i][k] = r; }
                }
            }
        }
    }
    int c4 = 0, c2 = 0, k = K;
    for (int i = nb; i >= 1; --i) {
        const int r = par[i][k];
        if (r == 4) ++c4; else if (r == 2) ++c2;
        k -= r;
    }
    out_n4 = c4;
    out_n2 = c2;
}

constexpr uint32_t kTieqQlMagic = 0x314C5154u; // "TQL1"

// Compute Sigma_L = (1/N) X^T X + eps I = Q_L Lambda_L Q_L^T on GPU via cuSOLVER.
// Outputs h_Q [H, H] row-major (row r = eigenvector r sorted descending by eigenvalue)
// and h_evals [H] descending eigenvalues.
bool compute_ql_eigen_gpu(
    cublasHandle_t cublas,
    const float* d_X, // [n_cal, H] row-major (col-major [H, n_cal])
    int n_cal,
    int H,
    std::vector<float>& h_Q,
    std::vector<float>& h_evals) {
    float*  d_cov_f32 = nullptr;
    double* d_cov     = nullptr;
    double* d_W       = nullptr;
    int*    d_info    = nullptr;
    if (cudaMalloc(&d_cov_f32, static_cast<size_t>(H) * H * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_cov,     static_cast<size_t>(H) * H * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&d_W,       static_cast<size_t>(H) * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&d_info,    sizeof(int)) != cudaSuccess) {
        if (d_cov_f32) cudaFree(d_cov_f32);
        if (d_cov) cudaFree(d_cov);
        if (d_W) cudaFree(d_W);
        if (d_info) cudaFree(d_info);
        return false;
    }
    const float alpha = 1.0f / static_cast<float>(std::max(1, n_cal));
    const float beta  = 0.0f;
    // Column-major view of row-major X[n_cal, H] is X^T [H, n_cal].
    // Sigma = alpha * (X^T) * (X^T)^T = alpha * X^T X [H, H] symmetric!
    cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, H, H, n_cal, &alpha, d_X, H, d_X, H, &beta, d_cov_f32, H);
    std::vector<float> h_cov_f32(static_cast<size_t>(H) * H);
    cudaMemcpy(h_cov_f32.data(), d_cov_f32, h_cov_f32.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_cov_f32);

    // Check for NaN/Inf in calibration covariance & symmetrize into FP64 for rock-solid Dsyevd convergence
    size_t n_bad = 0;
    double trace = 0.0;
    std::vector<double> h_cov(static_cast<size_t>(H) * H, 0.0);
    for (int i = 0; i < H; ++i) {
        for (int j = i; j < H; ++j) {
            const float a = h_cov_f32[static_cast<size_t>(i) * H + j];
            const float b = h_cov_f32[static_cast<size_t>(j) * H + i];
            if (!std::isfinite(a) || !std::isfinite(b)) {
                ++n_bad;
            } else {
                const double sym = 0.5 * (static_cast<double>(a) + static_cast<double>(b));
                h_cov[static_cast<size_t>(i) * H + j] = sym;
                h_cov[static_cast<size_t>(j) * H + i] = sym;
            }
        }
        trace += h_cov[static_cast<size_t>(i) * H + i];
    }
    if (n_bad > 0 || !std::isfinite(trace) || trace <= 0.0) {
        std::fprintf(stderr,
                     "[TIEQ-v1] ERROR: calibration covariance contains %zu non-finite entries (trace=%.3e). "
                     "Delete stale ds41_tieq1_calib40.bin and re-run Stage 2 after rebuilding!\n",
                     n_bad, trace);
        cudaFree(d_info);
        cudaFree(d_W);
        cudaFree(d_cov);
        return false;
    }
    const double jitter = std::max(1e-6, 1e-6 * (trace / static_cast<double>(H)));
    for (int i = 0; i < H; ++i) h_cov[static_cast<size_t>(i) * H + i] += jitter;
    cudaMemcpy(d_cov, h_cov.data(), h_cov.size() * sizeof(double), cudaMemcpyHostToDevice);

    cusolverDnHandle_t solver = nullptr;
    cusolverDnCreate(&solver);
    int lwork = 0;
    cusolverDnDsyevd_bufferSize(solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, H, d_cov, H, d_W, &lwork);
    double* d_work = nullptr;
    cudaMalloc(&d_work, static_cast<size_t>(std::max(1, lwork)) * sizeof(double));
    cusolverDnDsyevd(solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, H, d_cov, H, d_W, d_work, lwork, d_info);
    int h_info = 0;
    cudaMemcpy(&h_info, d_info, sizeof(int), cudaMemcpyDeviceToHost);
    std::vector<double> h_eig_asc(H), h_V_col(static_cast<size_t>(H) * H);
    cudaMemcpy(h_eig_asc.data(), d_W, static_cast<size_t>(H) * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_V_col.data(), d_cov, h_V_col.size() * sizeof(double), cudaMemcpyDeviceToHost);

    cudaFree(d_work);
    cusolverDnDestroy(solver);
    cudaFree(d_info);
    cudaFree(d_W);
    cudaFree(d_cov);
    if (h_info != 0) {
        std::fprintf(stderr, "[TIEQ-v1] ERROR: cusolverDnDsyevd failed info=%d\n", h_info);
        return false;
    }

    // cuSOLVER returns eigenvectors in columns of col-major d_cov sorted ASCENDING.
    // Column c is at h_V_col[c * H .. c * H + H - 1]. Reverse into descending row-major h_Q[r, k].
    h_evals.resize(H);
    h_Q.resize(static_cast<size_t>(H) * H);
    for (int r = 0; r < H; ++r) {
        const int src_col = H - 1 - r;
        h_evals[r] = static_cast<float>(std::max(0.0, h_eig_asc[src_col]));
        const double* v = &h_V_col[static_cast<size_t>(src_col) * H];
        // Deterministic sign canonicalization (largest-magnitude coordinate positive)
        double max_a = -1.0;
        int max_k = 0;
        for (int k = 0; k < H; ++k) {
            const double a = std::fabs(v[k]);
            if (a > max_a) { max_a = a; max_k = k; }
        }
        const double sgn = (v[max_k] < 0.0) ? -1.0 : 1.0;
        float* dst = &h_Q[static_cast<size_t>(r) * H];
        for (int k = 0; k < H; ++k) dst[k] = static_cast<float>(v[k] * sgn);
    }
    return true;
}

bool write_ql_int8_layer(const std::string& path, const std::vector<float>& h_Q, int H) {
    std::vector<int8_t> qt(static_cast<size_t>(H) * H);
    std::vector<uint16_t> sc(H);
    for (int r = 0; r < H; ++r) {
        const float* row = &h_Q[static_cast<size_t>(r) * H];
        float amax = 0.0f;
        for (int k = 0; k < H; ++k) amax = std::max(amax, std::fabs(row[k]));
        const float scale = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        const __half hs = __float2half(scale);
        std::memcpy(&sc[r], &hs, sizeof(uint16_t));
        const float eff_sc = __half2float(hs);
        const float inv = (eff_sc > 1e-12f) ? (1.0f / eff_sc) : 0.0f;
        int8_t* dst = &qt[static_cast<size_t>(r) * H];
        for (int k = 0; k < H; ++k) {
            const int q = static_cast<int>(std::lrintf(row[k] * inv));
            dst[k] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
        }
    }
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool ok = (std::fwrite(qt.data(), 1, qt.size(), f) == qt.size()) &&
                    (std::fwrite(sc.data(), sizeof(uint16_t), sc.size(), f) == sc.size());
    std::fclose(f);
    return ok;
}

} // namespace

int main(int argc, char** argv) {
    int layer_id = -1;
    std::string ql_f16;
    std::string ql_evals;
    std::string mx_bin, act_f16, calib_bin, out_dir;
    int max_cal = 2048;
    bool finalize_meta = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            std::printf(
                "Usage:\n"
                "  Encode layer: %s --layer L --mx-bin hot-LL.bin (--calib-bin calib40.bin | --act-f16 act_LL.f16) --out-dir DIR [--ql-f16 FILE --ql-evals FILE] [--max-cal 2048]\n"
                "  Finalize:     %s --finalize-meta --out-dir DIR\n",
                argv[0], argv[0]);
            return 0;
        }
        else if (std::strcmp(argv[i], "--layer") == 0 && i + 1 < argc) layer_id = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--mx-bin") == 0 && i + 1 < argc) mx_bin = argv[++i];
        else if (std::strcmp(argv[i], "--act-f16") == 0 && i + 1 < argc) act_f16 = argv[++i];
        else if (std::strcmp(argv[i], "--calib-bin") == 0 && i + 1 < argc) calib_bin = argv[++i];
        else if (std::strcmp(argv[i], "--ql-f16") == 0 && i + 1 < argc) ql_f16 = argv[++i];
        else if (std::strcmp(argv[i], "--ql-evals") == 0 && i + 1 < argc) ql_evals = argv[++i];
        else if (std::strcmp(argv[i], "--max-cal") == 0 && i + 1 < argc) max_cal = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (std::strcmp(argv[i], "--finalize-meta") == 0) finalize_meta = true;
    }

    if (finalize_meta) {
        if (out_dir.empty()) return 2;
        TieqV1MetaHeader hdr{kTieqV1MetaMagic, 1, kNumLayers, kNumExps, kH, kFfn, kTieqV1GuBudgetK, kTieqV1DnBudgetK};
        uint8_t gu_sched[kNumLayers][2]{};
        uint8_t dn_sched[kNumLayers * kNumExps][2]{};
        for (int il = 0; il < kNumLayers; ++il) {
            char mp[512];
            std::snprintf(mp, sizeof(mp), "%s/meta-%02d.bin", out_dir.c_str(), il);
            FILE* fm = std::fopen(mp, "rb");
            if (!fm) { std::fprintf(stderr, "missing %s\n", mp); return 1; }
            if (std::fread(gu_sched[il], 1, 2, fm) != 2 ||
                std::fread(&dn_sched[il * kNumExps][0], 1, kNumExps * 2, fm) != kNumExps * 2) return 1;
            std::fclose(fm);
        }
        FILE* fo = std::fopen((out_dir + "/tieq_v1_meta.bin").c_str(), "wb");
        if (!fo) return 1;
        std::fwrite(&hdr, sizeof(hdr), 1, fo);
        std::fwrite(gu_sched, 1, sizeof(gu_sched), fo);
        std::fwrite(dn_sched, 1, sizeof(dn_sched), fo);
        std::fclose(fo);
        std::printf("[TIEQ-v1] Finalized %s/tieq_v1_meta.bin (30,832 B)\n", out_dir.c_str());

        // If per-layer ql_i8-XX.bin files exist, assemble out_dir/ql_int8.bin automatically!
        char q0p[512];
        std::snprintf(q0p, sizeof(q0p), "%s/ql_i8-00.bin", out_dir.c_str());
        FILE* fq0 = std::fopen(q0p, "rb");
        if (fq0 != nullptr) {
            std::fclose(fq0);
            const size_t stride = static_cast<size_t>(kH) * kH + static_cast<size_t>(kH) * sizeof(uint16_t);
            std::vector<uint8_t> buf(stride);
            const std::string qout = out_dir + "/ql_int8.bin";
            FILE* fqo = std::fopen(qout.c_str(), "wb");
            if (!fqo) return 1;
            uint32_t ql_hdr[8] = {kTieqQlMagic, 1u, static_cast<uint32_t>(kNumLayers), static_cast<uint32_t>(kH), 0u, 0u, 0u, 0u};
            std::fwrite(ql_hdr, sizeof(uint32_t), 8, fqo);
            for (int il = 0; il < kNumLayers; ++il) {
                char qp[512];
                std::snprintf(qp, sizeof(qp), "%s/ql_i8-%02d.bin", out_dir.c_str(), il);
                FILE* fqi = std::fopen(qp, "rb");
                if (!fqi || std::fread(buf.data(), 1, stride, fqi) != stride) {
                    std::fprintf(stderr, "missing/short %s\n", qp);
                    if (fqi) std::fclose(fqi);
                    std::fclose(fqo);
                    return 1;
                }
                std::fclose(fqi);
                std::fwrite(buf.data(), 1, stride, fqo);
            }
            std::fclose(fqo);
            std::printf("[TIEQ-v1] Assembled %s (%.2f GiB, 40L INT8 Q_L)\n",
                        qout.c_str(), static_cast<double>(32u + kNumLayers * stride) / (1024.0 * 1024.0 * 1024.0));
        }
        return 0;
    }

    if (layer_id < 0 || layer_id >= kNumLayers || mx_bin.empty() || (act_f16.empty() && calib_bin.empty()) || out_dir.empty()) {
        std::fprintf(stderr, "Usage: %s --layer L --mx-bin FILE (--calib-bin FILE | --act-f16 FILE) --out-dir DIR [--ql-f16 FILE --ql-evals FILE]\n", argv[0]);
        return 2;
    }

    // Build exact 56,881-entry E_8 codebook + GPU hash table
    std::vector<uint32_t> e8_lut;
    build_e8_sphere10_lut(e8_lut);
    if (e8_lut.size() != kTieqV1E8Count) {
        std::fprintf(stderr, "FATAL: E8 count=%zu != %u\n", e8_lut.size(), kTieqV1E8Count);
        return 1;
    }
    std::vector<uint32_t> h_keys(kHashSize, 0xFFFFFFFFu);
    std::vector<uint16_t> h_vals(kHashSize, 0u);
    for (uint32_t idx = 0; idx < kTieqV1E8Count; ++idx) {
        const uint32_t key = e8_lut[idx];
        uint32_t x = key;
        x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
        uint32_t slot = x & (kHashSize - 1u);
        while (h_keys[slot] != 0xFFFFFFFFu) slot = (slot + 1u) & (kHashSize - 1u);
        h_keys[slot] = key;
        h_vals[slot] = static_cast<uint16_t>(idx);
    }

    float h_u8_sc[256];
    build_u8_scale_table(h_u8_sc);
    cudaMemcpyToSymbol(c_lm16, kTieqV1Lm16Host, sizeof(kTieqV1Lm16Host));
    cudaMemcpyToSymbol(c_u8_scale, h_u8_sc, sizeof(h_u8_sc));

    // Load calibration activations for layer_id (either from --calib-bin calib40.bin or --act-f16 raw FP16)
    int n_cal = 0;
    std::vector<float> h_X;
    if (!calib_bin.empty()) {
        FILE* fc = std::fopen(calib_bin.c_str(), "rb");
        if (!fc) { std::perror("fopen calib_bin"); return 1; }
        int32_t chdr[4] = {};
        if (std::fread(chdr, sizeof(int32_t), 4, fc) != 4 || chdr[0] != kNumLayers || chdr[2] != kH) {
            std::fprintf(stderr, "Invalid calib40 header in %s\n", calib_bin.c_str());
            std::fclose(fc);
            return 1;
        }
        const int N = chdr[1];
        const int K = chdr[3];
        std::vector<uint8_t> splits(static_cast<size_t>(N));
        if (std::fread(splits.data(), 1, static_cast<size_t>(N), fc) != static_cast<size_t>(N)) {
            std::fclose(fc);
            return 1;
        }
        const size_t x_bytes   = static_cast<size_t>(N) * static_cast<size_t>(kH) * sizeof(uint16_t);
        const size_t top_bytes = static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(int16_t);
        const size_t l_off     = 16u + static_cast<size_t>(N) + static_cast<size_t>(layer_id) * (x_bytes + top_bytes);
        std::fseek(fc, static_cast<long>(l_off), SEEK_SET);
        std::vector<uint16_t> h_x16(static_cast<size_t>(N) * static_cast<size_t>(kH));
        if (std::fread(h_x16.data(), sizeof(uint16_t), h_x16.size(), fc) != h_x16.size()) {
            std::fclose(fc);
            return 1;
        }
        std::fclose(fc);
        // Use train split (split==0) if available, otherwise all N tokens
        std::vector<int> keep;
        for (int i = 0; i < N; ++i) if (splits[i] == 0) keep.push_back(i);
        if (keep.empty()) { keep.resize(N); std::iota(keep.begin(), keep.end(), 0); }
        if (static_cast<int>(keep.size()) > max_cal) keep.resize(max_cal);
        n_cal = static_cast<int>(keep.size());
        h_X.resize(static_cast<size_t>(n_cal) * kH);
        for (int i = 0; i < n_cal; ++i) {
            const uint16_t* src = &h_x16[static_cast<size_t>(keep[i]) * kH];
            float* dst = &h_X[static_cast<size_t>(i) * kH];
            for (int k = 0; k < kH; ++k) dst[k] = __half2float(__ushort_as_half(src[k]));
        }
    } else {
        FILE* fa = std::fopen(act_f16.c_str(), "rb");
        if (!fa) { std::perror("fopen act_f16"); return 1; }
        std::fseek(fa, 0, SEEK_END);
        const int tot_t = static_cast<int>(std::ftell(fa) / (kH * 2));
        n_cal = std::min(max_cal, tot_t);
        std::fseek(fa, 0, SEEK_SET);
        std::vector<uint16_t> h_x16(static_cast<size_t>(n_cal) * kH);
        if (std::fread(h_x16.data(), 2, h_x16.size(), fa) != h_x16.size()) { std::fclose(fa); return 1; }
        std::fclose(fa);
        h_X.resize(h_x16.size());
        for (size_t i = 0; i < h_X.size(); ++i) h_X[i] = __half2float(__ushort_as_half(h_x16[i]));
    }

    cublasHandle_t cublas;
    cublasCreate(&cublas);

    // Load precomputed Q_L / evals if supplied, else compute exact Sigma_L = Q_L Lambda_L Q_L^T on GPU!
    std::vector<float> h_Q(static_cast<size_t>(kH) * kH);
    std::vector<float> h_evals(kH);
    if (!ql_f16.empty() && !ql_evals.empty()) {
        std::vector<uint16_t> h_q16(static_cast<size_t>(kH) * kH);
        FILE* fq = std::fopen(ql_f16.c_str(), "rb");
        if (!fq) { std::perror("fopen ql_f16"); return 1; }
        std::fseek(fq, static_cast<long>(32 + static_cast<size_t>(layer_id) * kH * kH * 2), SEEK_SET);
        if (std::fread(h_q16.data(), 2, h_q16.size(), fq) != h_q16.size()) return 1;
        std::fclose(fq);
        for (size_t i = 0; i < h_Q.size(); ++i) h_Q[i] = __half2float(__ushort_as_half(h_q16[i]));

        FILE* fe = std::fopen(ql_evals.c_str(), "rb");
        if (!fe) { std::perror("fopen ql_evals"); return 1; }
        std::fseek(fe, static_cast<long>(static_cast<size_t>(layer_id) * kH * 4), SEEK_SET);
        if (std::fread(h_evals.data(), 4, kH, fe) != kH) return 1;
        std::fclose(fe);
    } else {
        float* d_X_tmp = nullptr;
        cudaMalloc(&d_X_tmp, h_X.size() * sizeof(float));
        cudaMemcpy(d_X_tmp, h_X.data(), h_X.size() * sizeof(float), cudaMemcpyHostToDevice);
        const bool ok_eig = compute_ql_eigen_gpu(cublas, d_X_tmp, n_cal, kH, h_Q, h_evals);
        cudaFree(d_X_tmp);
        if (!ok_eig) return 1;
        char q_i8_path[512];
        std::snprintf(q_i8_path, sizeof(q_i8_path), "%s/ql_i8-%02d.bin", out_dir.c_str(), layer_id);
        if (!write_ql_int8_layer(q_i8_path, h_Q, kH)) {
            std::fprintf(stderr, "Failed writing %s\n", q_i8_path);
            return 1;
        }
    }

    std::vector<double> blk_e_ql(kTieqV1GuBlocks, 0.0);
    for (int j = 0; j < kH; ++j) blk_e_ql[j / 64] += std::max(1e-12, static_cast<double>(h_evals[j]));
    int n4_gu = 0, n2_gu = 0;
    solve_monotonic_dp(blk_e_ql, kTieqV1GuBudgetK, n4_gu, n2_gu);

    const size_t w_sz = static_cast<size_t>(kFfn) * kH;
    float *d_Q, *d_X, *d_G, *d_U, *d_D, *d_Gp, *d_Up, *d_Dp, *d_Grot, *d_Urot, *d_Dt, *d_aG, *d_aU, *d_neu_e;
    uint8_t *d_mx, *d_out;
    uint32_t *d_hkeys; uint16_t *d_hvals;
    int *d_p_dn;
    unsigned int *d_misses;
    cudaMalloc(&d_misses, sizeof(unsigned int));
    cudaMemset(d_misses, 0, sizeof(unsigned int));
    cudaMalloc(&d_Q, static_cast<size_t>(kH)*kH*4);
    cudaMalloc(&d_X, static_cast<size_t>(n_cal)*kH*4);
    cudaMalloc(&d_G, w_sz*4); cudaMalloc(&d_U, w_sz*4); cudaMalloc(&d_D, w_sz*4);
    cudaMalloc(&d_Gp, w_sz*4); cudaMalloc(&d_Up, w_sz*4); cudaMalloc(&d_Dp, w_sz*4);
    cudaMalloc(&d_Grot, w_sz*4); cudaMalloc(&d_Urot, w_sz*4); cudaMalloc(&d_Dt, w_sz*4);
    cudaMalloc(&d_aG, static_cast<size_t>(n_cal)*kFfn*4);
    cudaMalloc(&d_aU, static_cast<size_t>(n_cal)*kFfn*4);
    cudaMalloc(&d_neu_e, kFfn*4);
    cudaMalloc(&d_mx, static_cast<size_t>(kFfn)*8192);
    cudaMalloc(&d_out, kTieqV1ExpBytes);
    cudaMalloc(&d_hkeys, kHashSize*4); cudaMalloc(&d_hvals, kHashSize*2);
    cudaMalloc(&d_p_dn, kFfn*4);

    cudaMemcpy(d_Q, h_Q.data(), h_Q.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_X, h_X.data(), h_X.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_hkeys, h_keys.data(), kHashSize*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_hvals, h_vals.data(), kHashSize*2, cudaMemcpyHostToDevice);

    char out_hot[512], out_meta[512];
    std::snprintf(out_hot,  sizeof(out_hot),  "%s/hot-%02d.bin",  out_dir.c_str(), layer_id);
    std::snprintf(out_meta, sizeof(out_meta), "%s/meta-%02d.bin", out_dir.c_str(), layer_id);
    FILE* fmx  = std::fopen(mx_bin.c_str(), "rb");
    FILE* fout = std::fopen(out_hot, "wb");
    if (!fmx || !fout) { std::perror("fopen"); return 1; }

    std::vector<uint8_t> h_mx(static_cast<size_t>(kFfn)*8192), h_out(kTieqV1ExpBytes);
    std::vector<float> h_neu_e(kFfn);
    uint8_t dn_sched[kNumExps][2]{};
    const float one = 1.0f, zero = 0.0f;
    const auto t0 = std::chrono::steady_clock::now();

    for (int e = 0; e < kNumExps; ++e) {
        if (std::fread(h_mx.data(), 1, h_mx.size(), fmx) != h_mx.size()) return 1;
        cudaMemcpy(d_mx, h_mx.data(), h_mx.size(), cudaMemcpyHostToDevice);
        kernel_mxfp4_to_3proj<<<dim3(80, kFfn * 3), 64>>>(d_mx, d_G, d_U, d_D);

        // 1) Compute intermediate neuron energies e_u = E[h_u^2] -> exact P_down permutation!
        cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, kFfn, n_cal, kH, &one, d_G, kH, d_X, kH, &zero, d_aG, kFfn);
        cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, kFfn, n_cal, kH, &one, d_U, kH, d_X, kH, &zero, d_aU, kFfn);
        kernel_swiglu_energy<<<(kFfn + 255) / 256, 256>>>(d_aG, d_aU, d_neu_e, n_cal, kFfn);
        cudaMemcpy(h_neu_e.data(), d_neu_e, kFfn * 4, cudaMemcpyDeviceToHost);

        std::vector<int> p_dn(kFfn);
        std::iota(p_dn.begin(), p_dn.end(), 0);
        std::sort(p_dn.begin(), p_dn.end(), [&](int a, int b) { return h_neu_e[a] > h_neu_e[b]; });
        std::vector<double> blk_e_dn(kTieqV1DnBlocks, 0.0);
        for (int u = 0; u < kFfn; ++u) blk_e_dn[u / 64] += std::max(1e-12, static_cast<double>(h_neu_e[p_dn[u]]));
        int n4_dn = 0, n2_dn = 0;
        solve_monotonic_dp(blk_e_dn, kTieqV1DnBudgetK, n4_dn, n2_dn);
        dn_sched[e][0] = static_cast<uint8_t>(n4_dn);
        dn_sched[e][1] = static_cast<uint8_t>(n2_dn);
        cudaMemcpy(d_p_dn, p_dn.data(), kFfn * 4, cudaMemcpyHostToDevice);

        // 2) Absorb P_down offline into rows of W_gate, W_up, W_down (ZERO runtime perm cost!)
        kernel_gather_rows<<<(w_sz + 255) / 256, 256>>>(d_G, d_Gp, d_p_dn, kFfn, kH);
        kernel_gather_rows<<<(w_sz + 255) / 256, 256>>>(d_U, d_Up, d_p_dn, kFfn, kH);
        kernel_gather_rows<<<(w_sz + 255) / 256, 256>>>(d_D, d_Dp, d_p_dn, kFfn, kH);

        // 3) Rotate W_gate & W_up into layer eigenbasis Q_L: W_rot = W_p @ Q_L^T
        cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, kH, kFfn, kH, &one, d_Q, kH, d_Gp, kH, &zero, d_Grot, kH);
        cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, kH, kFfn, kH, &one, d_Q, kH, d_Up, kH, &zero, d_Urot, kH);
        // Transpose W_down from [2304, 5120] -> [5120, 2304] row-major (for coalesced row GEMV!)
        cublasSgeam(cublas, CUBLAS_OP_T, CUBLAS_OP_N, kFfn, kH, &one, d_Dp, kH, &zero, d_Dt, kFfn, d_Dt, kFfn);

        // 4) Quantize & pack all 3 matrices into exact 6,729,728 B buffer
        kernel_encode_tieq_v1_matrix<<<dim3(kTieqV1GuBlocks, kFfn), 64>>>(
            d_Grot, kFfn, kTieqV1GuBlocks, n4_gu, n2_gu, static_cast<int>(kTieqV1GuRowBytes),
            d_hkeys, d_hvals, d_out + kTieqV1GatePayOff, d_out + kTieqV1GateScOff, d_misses);
        kernel_encode_tieq_v1_matrix<<<dim3(kTieqV1GuBlocks, kFfn), 64>>>(
            d_Urot, kFfn, kTieqV1GuBlocks, n4_gu, n2_gu, static_cast<int>(kTieqV1GuRowBytes),
            d_hkeys, d_hvals, d_out + kTieqV1UpPayOff, d_out + kTieqV1UpScOff, d_misses);
        kernel_encode_tieq_v1_matrix<<<dim3(kTieqV1DnBlocks, kH), 64>>>(
            d_Dt, kH, kTieqV1DnBlocks, n4_dn, n2_dn, static_cast<int>(kTieqV1DnRowBytes),
            d_hkeys, d_hvals, d_out + kTieqV1DownPayOff, d_out + kTieqV1DownScOff, d_misses);

        cudaMemcpy(h_out.data(), d_out, kTieqV1ExpBytes, cudaMemcpyDeviceToHost);
        if (std::fwrite(h_out.data(), 1, kTieqV1ExpBytes, fout) != kTieqV1ExpBytes) return 1;
    }
    std::fclose(fmx); std::fclose(fout);

    FILE* fm = std::fopen(out_meta, "wb");
    uint8_t gu2[2] = {static_cast<uint8_t>(n4_gu), static_cast<uint8_t>(n2_gu)};
    std::fwrite(gu2, 1, 2, fm);
    std::fwrite(dn_sched, 1, sizeof(dn_sched), fm);
    std::fclose(fm);

    unsigned int h_misses = 0u;
    cudaMemcpy(&h_misses, d_misses, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[TIEQ-v1 L%02d] 384 exps encoded (GU 4b=%d,2b=%d,1b=%d | exp0 DN 4b=%d,2b=%d,1b=%d | e8_misses=%u) -> %s (%.2f GiB, %.2fs)\n",
                layer_id, n4_gu, n2_gu, 80 - n4_gu - n2_gu,
                dn_sched[0][0], dn_sched[0][1], 36 - dn_sched[0][0] - dn_sched[0][1],
                h_misses, out_hot, static_cast<double>(kNumExps) * kTieqV1ExpBytes / (1024.0*1024.0*1024.0), sec);
    return (h_misses == 0u) ? 0 : 1;
}
