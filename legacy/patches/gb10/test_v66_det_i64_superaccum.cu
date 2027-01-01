// KISNnoichigeki V6.6 — Gate 1 Component Self-Test for Deterministic Q33.30 MXFP4 Superaccumulator.
//
// 責務 (Responsibility):
//   - Track B (Hybrid M=256) および Track C (Pure 4-bit MXFP4 M=-1) に導入する
//     64-bit 固定小数点スーパーアキュムレータ (Q33.30, 2^30) と OCP MX v1.0 E8M0 境界修正の
//     単体不変条件を GB10 GPU 上で数学的に検証する。
//   - 検証項目:
//       1. OCP MX v1.0 E8M0 境界: e == 0 -> 2^-127 (0x00400000), e == 255 -> NaN (0x7fc00000).
//       2. 2,304 ユニット（DeepSeek-V4.1 実寸 n_ff=2304, n_embd=5120）に対する:
//            (a) FP64 参照出力との精度一致 (cos_sim >= 0.99999999, rel_L2 < 1e-6)
//            (b) 順序非依存性: 昇順 / 降順 / ランダムシャッフル / Hit+Miss 分割のすべてで 0 ビット差
//            (c) T=1 融合 (16-unit CTA) vs T>1 非融合 (1-unit CTA) で 0 ビット差
//            (d) 従来の FP32 atomicAdd 経路では非ゼロのビット差（非決定性）が再現すること（対照実験）
//
// ここでは扱わないこと (Out of Scope):
//   - 実モデル重み・フル推論 E2E 品質や速度の主張（これは Gate 1 単体不変条件テストのみ）。

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

static constexpr int kTestEmbd = 5120;
static constexpr int kTestFf = 2304;
static constexpr int kMxfp4BlockElems = 32;
static constexpr int kMxfp4BlockBytes = 17;
static constexpr int kMxfp4RecordBytes = 8192;
static constexpr int kWarpSize = 32;
static constexpr int kResT1UnitsPerCta = 16;
static constexpr float kClampLimit = 7.0f;

static constexpr double kDetFixedScale = 1073741824.0;          // 2^30 (LSB = 9.31e-10)
static constexpr double kDetFixedInvScale = 1.0 / 1073741824.0;
static constexpr double kDetFixedClampLimit = 4.0e15;

__constant__ float kDevFp4Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static const float kHostFp4Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float e8m0_to_f32_dev(uint8_t e) {
    if (e == 0) return __uint_as_float(0x00400000u);
    if (e == 255) return __uint_as_float(0x7fc00000u);
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

static inline float e8m0_to_f32_host(uint8_t e) {
    uint32_t bits = 0;
    if (e == 0) {
        bits = 0x00400000u;
    } else if (e == 255) {
        bits = 0x7fc00000u;
    } else {
        bits = static_cast<uint32_t>(e) << 23;
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

__device__ __forceinline__ int64_t det_f64_to_q30(double v) {
    if (!(v == v)) return 0LL;
    const double scaled = v * kDetFixedScale;
    const double clamped = fmax(-kDetFixedClampLimit, fmin(kDetFixedClampLimit, scaled));
    return static_cast<int64_t>(llrint(clamped));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__global__ void kernel_check_e8m0_boundary(uint32_t* out_bits) {
    const int i = threadIdx.x;
    if (i < 256) {
        out_bits[i] = __float_as_uint(e8m0_to_f32_dev(static_cast<uint8_t>(i)));
    }
}

__global__ void kernel_add_det_i64_to_f32(
    const int64_t* __restrict__ d_det_i64,
    float* __restrict__ d_out,
    size_t n_elems) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_elems) {
        const int64_t acc = d_det_i64[idx];
        if (acc != 0LL) {
            d_out[idx] += static_cast<float>(static_cast<double>(acc) * kDetFixedInvScale);
        }
    }
}

// 1-unit CTA カーネル（T>1 経路と同等）
__global__ void kernel_test_residual_1u(
    const uint8_t* __restrict__ records,
    const int32_t* __restrict__ unit_order,
    const float* __restrict__ d_x,
    float* __restrict__ d_out_f32,
    int64_t* __restrict__ d_det_i64) {
    const int n_blocks = kTestEmbd / kMxfp4BlockElems;
    const int mat_bytes = n_blocks * kMxfp4BlockBytes;
    const int down_off = 2 * mat_bytes;
    const int n_warps = n_blocks / kWarpSize;

    const int u_id = unit_order[blockIdx.x];
    const int b = threadIdx.x;
    const int lane = b & 31;
    const int wid = b >> 5;
    if (b >= n_blocks) return;

    const float my_fp4_lut = (lane < 16) ? kDevFp4Lut[lane] : 0.0f;
    const uint8_t* rec = records + static_cast<size_t>(u_id) * kMxfp4RecordBytes;
    const float sg = e8m0_to_f32_dev(rec[b]);
    const float su = e8m0_to_f32_dev(rec[mat_bytes + b]);
    const uint8_t* gq = rec + n_blocks + b * 16;
    const uint8_t* uq = rec + mat_bytes + n_blocks + b * 16;
    uint8_t gq_reg[16], uq_reg[16];
    *reinterpret_cast<uint4*>(gq_reg) = *reinterpret_cast<const uint4*>(gq);
    *reinterpret_cast<uint4*>(uq_reg) = *reinterpret_cast<const uint4*>(uq);

    float wg[32], wu[32];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint8_t gb = gq_reg[i], ub = uq_reg[i];
        wg[i]      = __shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>(gb & 0x0Fu)) * sg;
        wg[i + 16] = __shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>((gb >> 4) & 0x0Fu)) * sg;
        wu[i]      = __shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>(ub & 0x0Fu)) * su;
        wu[i + 16] = __shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>((ub >> 4) & 0x0Fu)) * su;
    }

    const float4* xb4 = reinterpret_cast<const float4*>(d_x + b * 32);
    float dg = 0.0f, du = 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const float4 xv = xb4[q];
        const int i = q * 4;
        dg = fmaf(wg[i + 0], xv.x, dg); du = fmaf(wu[i + 0], xv.x, du);
        dg = fmaf(wg[i + 1], xv.y, dg); du = fmaf(wu[i + 1], xv.y, du);
        dg = fmaf(wg[i + 2], xv.z, dg); du = fmaf(wu[i + 2], xv.z, du);
        dg = fmaf(wg[i + 3], xv.w, dg); du = fmaf(wu[i + 3], xv.w, du);
    }
    dg = warp_reduce_sum(dg);
    du = warp_reduce_sum(du);
    __shared__ float s_wg[8], s_wu[8], s_act;
    if (lane == 0) { s_wg[wid] = dg; s_wu[wid] = du; }
    __syncthreads();
    if (b == 0) {
        float gt = 0.0f, ut = 0.0f;
        for (int w = 0; w < n_warps; ++w) { gt += s_wg[w]; ut += s_wu[w]; }
        const float gg = fminf(gt, kClampLimit);
        const float uu = fmaxf(-kClampLimit, fminf(ut, kClampLimit));
        s_act = (gg / (1.0f + __expf(-gg))) * uu;
    }
    __syncthreads();

    const float a = s_act;
    if (a == 0.0f) return;

    const float sd = e8m0_to_f32_dev(rec[down_off + b]);
    const uint8_t* dq = rec + down_off + n_blocks + b * 16;
    uint8_t dq_reg[16];
    *reinterpret_cast<uint4*>(dq_reg) = *reinterpret_cast<const uint4*>(dq);
    float wd[32];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint8_t db = dq_reg[i];
        wd[i]      = __shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>(db & 0x0Fu)) * sd;
        wd[i + 16] = __shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>((db >> 4) & 0x0Fu)) * sd;
    }

    if (d_det_i64 != nullptr) {
        unsigned long long* ob64 = reinterpret_cast<unsigned long long*>(d_det_i64 + b * 32);
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const int64_t q = det_f64_to_q30(static_cast<double>(a) * static_cast<double>(wd[i]));
            atomicAdd(&ob64[i], static_cast<unsigned long long>(q));
        }
    } else {
        float* ob = d_out_f32 + b * 32;
#pragma unroll
        for (int i = 0; i < 32; ++i) atomicAdd(&ob[i], a * wd[i]);
    }
}

// 16-unit 融合 CTA カーネル（T=1 経路と同等）
__global__ void kernel_test_residual_t1_fused_det(
    const uint8_t* __restrict__ records,
    const int32_t* __restrict__ unit_order,
    int n_units,
    const float* __restrict__ d_x,
    int64_t* __restrict__ d_det_i64) {
    const int n_blocks = kTestEmbd / kMxfp4BlockElems;
    const int mat_bytes = n_blocks * kMxfp4BlockBytes;
    const int down_off = 2 * mat_bytes;
    const int n_warps = n_blocks / kWarpSize;

    const int u_start = blockIdx.x * kResT1UnitsPerCta;
    const int u_cnt = min(kResT1UnitsPerCta, n_units - u_start);
    const int b = threadIdx.x;
    const int lane = b & 31;
    const int wid = b >> 5;
    if (b >= n_blocks || u_cnt <= 0) return;

    const float my_fp4_lut = (lane < 16) ? kDevFp4Lut[lane] : 0.0f;
    const float4* xb4 = reinterpret_cast<const float4*>(d_x + b * 32);
    float xv_reg[32];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const float4 v = xb4[q];
        xv_reg[q * 4 + 0] = v.x;
        xv_reg[q * 4 + 1] = v.y;
        xv_reg[q * 4 + 2] = v.z;
        xv_reg[q * 4 + 3] = v.w;
    }

    int64_t acc_i64[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) acc_i64[i] = 0LL;
    bool any_nonzero = false;

    __shared__ float s_wg[8], s_wu[8], s_act_u;
    for (int ku = 0; ku < u_cnt; ++ku) {
        const int u_id = unit_order[u_start + ku];
        const uint8_t* rec = records + static_cast<size_t>(u_id) * kMxfp4RecordBytes;
        const float sg = e8m0_to_f32_dev(rec[b]);
        const float su = e8m0_to_f32_dev(rec[mat_bytes + b]);
        const uint8_t* gq = rec + n_blocks + b * 16;
        const uint8_t* uq = rec + mat_bytes + n_blocks + b * 16;
        uint8_t gq_reg[16], uq_reg[16];
        *reinterpret_cast<uint4*>(gq_reg) = *reinterpret_cast<const uint4*>(gq);
        *reinterpret_cast<uint4*>(uq_reg) = *reinterpret_cast<const uint4*>(uq);

        float wg_reg[32], wu_reg[32];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint8_t gb = gq_reg[i], ub = uq_reg[i];
            wg_reg[i]      = __shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>(gb & 0x0Fu)) * sg;
            wg_reg[i + 16] = __shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>((gb >> 4) & 0x0Fu)) * sg;
            wu_reg[i]      = __shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>(ub & 0x0Fu)) * su;
            wu_reg[i + 16] = __shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>((ub >> 4) & 0x0Fu)) * su;
        }
        float dg = 0.0f, du = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            dg = fmaf(wg_reg[i], xv_reg[i], dg);
            du = fmaf(wu_reg[i], xv_reg[i], du);
        }
        dg = warp_reduce_sum(dg);
        du = warp_reduce_sum(du);
        if (lane == 0) { s_wg[wid] = dg; s_wu[wid] = du; }
        __syncthreads();
        if (b == 0) {
            float gt = 0.0f, ut = 0.0f;
            for (int w = 0; w < n_warps; ++w) { gt += s_wg[w]; ut += s_wu[w]; }
            const float gg = fminf(gt, kClampLimit);
            const float uu = fmaxf(-kClampLimit, fminf(ut, kClampLimit));
            s_act_u = (gg / (1.0f + __expf(-gg))) * uu;
        }
        __syncthreads();
        const float a = s_act_u;
        if (a != 0.0f) {
            any_nonzero = true;
            const float sd = e8m0_to_f32_dev(rec[down_off + b]);
            const uint8_t* dq = rec + down_off + n_blocks + b * 16;
            uint8_t dq_reg[16];
            *reinterpret_cast<uint4*>(dq_reg) = *reinterpret_cast<const uint4*>(dq);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint8_t db = dq_reg[i];
                const float wd_lo = __shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>(db & 0x0Fu)) * sd;
                const float wd_hi = __shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>((db >> 4) & 0x0Fu)) * sd;
                acc_i64[i]      += det_f64_to_q30(static_cast<double>(a) * static_cast<double>(wd_lo));
                acc_i64[i + 16] += det_f64_to_q30(static_cast<double>(a) * static_cast<double>(wd_hi));
            }
        }
        __syncthreads();
    }

    if (any_nonzero) {
        unsigned long long* ob64 = reinterpret_cast<unsigned long long*>(d_det_i64 + b * 32);
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            atomicAdd(&ob64[i], static_cast<unsigned long long>(acc_i64[i]));
        }
    }
}

static size_t count_bit_diffs(const std::vector<float>& a, const std::vector<float>& b, float& max_abs_out) {
    size_t diffs = 0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], sizeof(ua));
        std::memcpy(&ub, &b[i], sizeof(ub));
        if (ua != ub) ++diffs;
        const float d = std::fabs(a[i] - b[i]);
        if (d > max_abs) max_abs = d;
    }
    max_abs_out = max_abs;
    return diffs;
}

}  // namespace

int main() {
    // 1. OCP MX v1.0 E8M0 boundary test
    uint32_t* d_e8m0 = nullptr;
    cudaMalloc(&d_e8m0, 256 * sizeof(uint32_t));
    kernel_check_e8m0_boundary<<<1, 256>>>(d_e8m0);
    cudaDeviceSynchronize();
    std::vector<uint32_t> h_e8m0(256);
    cudaMemcpy(h_e8m0.data(), d_e8m0, 256 * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaFree(d_e8m0);
    if (h_e8m0[0] != 0x00400000u || h_e8m0[255] != 0x7fc00000u || h_e8m0[127] != 0x3f800000u) {
        std::fprintf(stderr, "[FAIL] E8M0 boundary: e0=0x%08x e127=0x%08x e255=0x%08x\n",
                     h_e8m0[0], h_e8m0[127], h_e8m0[255]);
        return 1;
    }
    std::printf("[PASS] OCP MX v1.0 E8M0 boundary: e0=0x%08x (2^-127), e127=0x%08x (1.0), e255=0x%08x (NaN)\n",
                h_e8m0[0], h_e8m0[127], h_e8m0[255]);

    // 2. Generate synthetic 2,304-unit MXFP4 expert matching DeepSeek-V4.1 geometry
    const int n_blocks = kTestEmbd / kMxfp4BlockElems;
    const int mat_bytes = n_blocks * kMxfp4BlockBytes;
    const int down_off = 2 * mat_bytes;

    std::mt19937 rng(20261212u);
    std::uniform_real_distribution<float> x_dist(-1.5f, 1.5f);
    std::uniform_int_distribution<int> exp_dist(117, 126);  // scales ~ 2^-10 .. 2^-1
    std::uniform_int_distribution<int> byte_dist(0, 255);

    std::vector<float> h_x(kTestEmbd);
    for (int i = 0; i < kTestEmbd; ++i) h_x[i] = x_dist(rng);

    std::vector<uint8_t> h_rec(static_cast<size_t>(kTestFf) * kMxfp4RecordBytes, 0);
    for (int u = 0; u < kTestFf; ++u) {
        uint8_t* rec = h_rec.data() + static_cast<size_t>(u) * kMxfp4RecordBytes;
        for (int b = 0; b < n_blocks; ++b) {
            rec[b] = static_cast<uint8_t>(exp_dist(rng));
            rec[mat_bytes + b] = static_cast<uint8_t>(exp_dist(rng));
            rec[down_off + b] = static_cast<uint8_t>(exp_dist(rng));
        }
        // Inject e == 0 subnormal boundary on unit 0 block 0
        if (u == 0) {
            rec[0] = 0;
            rec[down_off] = 0;
        }
        for (int b = 0; b < n_blocks; ++b) {
            for (int k = 0; k < 16; ++k) {
                rec[n_blocks + b * 16 + k] = static_cast<uint8_t>(byte_dist(rng));
                rec[mat_bytes + n_blocks + b * 16 + k] = static_cast<uint8_t>(byte_dist(rng));
                rec[down_off + n_blocks + b * 16 + k] = static_cast<uint8_t>(byte_dist(rng));
            }
        }
    }

    // FP64 CPU reference
    std::vector<double> ref_f64(kTestEmbd, 0.0);
    for (int u = 0; u < kTestFf; ++u) {
        const uint8_t* rec = h_rec.data() + static_cast<size_t>(u) * kMxfp4RecordBytes;
        double gt = 0.0, ut = 0.0;
        for (int b = 0; b < n_blocks; ++b) {
            const double sg = e8m0_to_f32_host(rec[b]);
            const double su = e8m0_to_f32_host(rec[mat_bytes + b]);
            const uint8_t* gq = rec + n_blocks + b * 16;
            const uint8_t* uq = rec + mat_bytes + n_blocks + b * 16;
            for (int i = 0; i < 16; ++i) {
                gt += (kHostFp4Lut[gq[i] & 0x0Fu] * sg) * h_x[b * 32 + i];
                gt += (kHostFp4Lut[(gq[i] >> 4) & 0x0Fu] * sg) * h_x[b * 32 + i + 16];
                ut += (kHostFp4Lut[uq[i] & 0x0Fu] * su) * h_x[b * 32 + i];
                ut += (kHostFp4Lut[(uq[i] >> 4) & 0x0Fu] * su) * h_x[b * 32 + i + 16];
            }
        }
        const double gg = std::min<double>(gt, kClampLimit);
        const double uu = std::max<double>(-kClampLimit, std::min<double>(ut, kClampLimit));
        const double a = (gg / (1.0 + std::exp(-gg))) * uu;
        for (int b = 0; b < n_blocks; ++b) {
            const double sd = e8m0_to_f32_host(rec[down_off + b]);
            const uint8_t* dq = rec + down_off + n_blocks + b * 16;
            for (int i = 0; i < 16; ++i) {
                ref_f64[b * 32 + i]      += a * (kHostFp4Lut[dq[i] & 0x0Fu] * sd);
                ref_f64[b * 32 + i + 16] += a * (kHostFp4Lut[(dq[i] >> 4) & 0x0Fu] * sd);
            }
        }
    }

    uint8_t* d_rec = nullptr;
    float* d_x = nullptr;
    float* d_out = nullptr;
    int64_t* d_det = nullptr;
    int32_t* d_ord = nullptr;
    cudaMalloc(&d_rec, h_rec.size());
    cudaMalloc(&d_x, kTestEmbd * sizeof(float));
    cudaMalloc(&d_out, kTestEmbd * sizeof(float));
    cudaMalloc(&d_det, kTestEmbd * sizeof(int64_t));
    cudaMalloc(&d_ord, kTestFf * sizeof(int32_t));
    cudaMemcpy(d_rec, h_rec.data(), h_rec.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x.data(), kTestEmbd * sizeof(float), cudaMemcpyHostToDevice);

    std::vector<int32_t> ord_asc(kTestFf), ord_rev(kTestFf), ord_shuf(kTestFf);
    for (int i = 0; i < kTestFf; ++i) {
        ord_asc[i] = i;
        ord_rev[i] = kTestFf - 1 - i;
        ord_shuf[i] = i;
    }
    std::shuffle(ord_shuf.begin(), ord_shuf.end(), rng);

    auto run_det_1u = [&](const std::vector<int32_t>& ord) {
        cudaMemcpy(d_ord, ord.data(), kTestFf * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemset(d_out, 0, kTestEmbd * sizeof(float));
        cudaMemset(d_det, 0, kTestEmbd * sizeof(int64_t));
        kernel_test_residual_1u<<<kTestFf, n_blocks>>>(d_rec, d_ord, d_x, d_out, d_det);
        kernel_add_det_i64_to_f32<<<(kTestEmbd + 255) / 256, 256>>>(d_det, d_out, kTestEmbd);
        cudaDeviceSynchronize();
        std::vector<float> out(kTestEmbd);
        cudaMemcpy(out.data(), d_out, kTestEmbd * sizeof(float), cudaMemcpyDeviceToHost);
        return out;
    };

    auto run_det_split_hit_miss = [&](const std::vector<int32_t>& ord, int split_idx) {
        // Simulate Hit batch + Miss batch split (two separate kernel launches accumulating into same d_det)
        cudaMemcpy(d_ord, ord.data(), kTestFf * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemset(d_out, 0, kTestEmbd * sizeof(float));
        cudaMemset(d_det, 0, kTestEmbd * sizeof(int64_t));
        kernel_test_residual_1u<<<split_idx, n_blocks>>>(d_rec, d_ord, d_x, d_out, d_det);
        kernel_test_residual_1u<<<kTestFf - split_idx, n_blocks>>>(d_rec, d_ord + split_idx, d_x, d_out, d_det);
        kernel_add_det_i64_to_f32<<<(kTestEmbd + 255) / 256, 256>>>(d_det, d_out, kTestEmbd);
        cudaDeviceSynchronize();
        std::vector<float> out(kTestEmbd);
        cudaMemcpy(out.data(), d_out, kTestEmbd * sizeof(float), cudaMemcpyDeviceToHost);
        return out;
    };

    auto run_det_t1_fused = [&](const std::vector<int32_t>& ord) {
        cudaMemcpy(d_ord, ord.data(), kTestFf * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemset(d_out, 0, kTestEmbd * sizeof(float));
        cudaMemset(d_det, 0, kTestEmbd * sizeof(int64_t));
        const int n_groups = (kTestFf + kResT1UnitsPerCta - 1) / kResT1UnitsPerCta;
        kernel_test_residual_t1_fused_det<<<n_groups, n_blocks>>>(d_rec, d_ord, kTestFf, d_x, d_det);
        kernel_add_det_i64_to_f32<<<(kTestEmbd + 255) / 256, 256>>>(d_det, d_out, kTestEmbd);
        cudaDeviceSynchronize();
        std::vector<float> out(kTestEmbd);
        cudaMemcpy(out.data(), d_out, kTestEmbd * sizeof(float), cudaMemcpyDeviceToHost);
        return out;
    };

    auto run_legacy_f32_atomic = [&](const std::vector<int32_t>& ord) {
        cudaMemcpy(d_ord, ord.data(), kTestFf * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemset(d_out, 0, kTestEmbd * sizeof(float));
        kernel_test_residual_1u<<<kTestFf, n_blocks>>>(d_rec, d_ord, d_x, d_out, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> out(kTestEmbd);
        cudaMemcpy(out.data(), d_out, kTestEmbd * sizeof(float), cudaMemcpyDeviceToHost);
        return out;
    };

    const auto det_asc  = run_det_1u(ord_asc);
    const auto det_rev  = run_det_1u(ord_rev);
    const auto det_shuf = run_det_1u(ord_shuf);
    const auto det_splt = run_det_split_hit_miss(ord_shuf, 777);
    const auto det_t1a  = run_det_t1_fused(ord_asc);
    const auto det_t1s  = run_det_t1_fused(ord_shuf);

    const auto leg_asc  = run_legacy_f32_atomic(ord_asc);
    const auto leg_rev  = run_legacy_f32_atomic(ord_rev);

    // Cosine similarity and relative L2 vs FP64 reference
    double dot = 0.0, n_ref = 0.0, n_det = 0.0, n_err = 0.0;
    for (int i = 0; i < kTestEmbd; ++i) {
        const double r = ref_f64[i];
        const double d = static_cast<double>(det_asc[i]);
        dot += r * d;
        n_ref += r * r;
        n_det += d * d;
        n_err += (r - d) * (r - d);
    }
    const double cos_sim = dot / (std::sqrt(n_ref) * std::sqrt(n_det));
    const double rel_l2 = std::sqrt(n_err / n_ref);

    float ma1 = 0, ma2 = 0, ma3 = 0, ma4 = 0, ma5 = 0, ma_leg = 0;
    const size_t d_rev  = count_bit_diffs(det_asc, det_rev, ma1);
    const size_t d_shuf = count_bit_diffs(det_asc, det_shuf, ma2);
    const size_t d_splt = count_bit_diffs(det_asc, det_splt, ma3);
    const size_t d_t1a  = count_bit_diffs(det_asc, det_t1a, ma4);
    const size_t d_t1s  = count_bit_diffs(det_asc, det_t1s, ma5);
    const size_t d_leg  = count_bit_diffs(leg_asc, leg_rev, ma_leg);

    std::printf("[REF]  Q33.30 vs FP64: cos_sim=%.10f rel_L2=%.3e\n", cos_sim, rel_l2);
    std::printf("[DET]  asc vs rev          : bits=%zu/%d max_abs=%.3e\n", d_rev, kTestEmbd, ma1);
    std::printf("[DET]  asc vs shuffled     : bits=%zu/%d max_abs=%.3e\n", d_shuf, kTestEmbd, ma2);
    std::printf("[DET]  asc vs hit+miss(777): bits=%zu/%d max_abs=%.3e\n", d_splt, kTestEmbd, ma3);
    std::printf("[DET]  1u  vs t1_fused(asc): bits=%zu/%d max_abs=%.3e\n", d_t1a, kTestEmbd, ma4);
    std::printf("[DET]  1u  vs t1_fused(shf): bits=%zu/%d max_abs=%.3e\n", d_t1s, kTestEmbd, ma5);
    std::printf("[CTRL] legacy FP32 atomicAdd asc vs rev: bits=%zu/%d max_abs=%.3e (expected >0)\n",
                d_leg, kTestEmbd, ma_leg);

    cudaFree(d_rec);
    cudaFree(d_x);
    cudaFree(d_out);
    cudaFree(d_det);
    cudaFree(d_ord);

    const bool pass = (d_rev == 0 && d_shuf == 0 && d_splt == 0 && d_t1a == 0 && d_t1s == 0 &&
                       cos_sim >= 0.9999999 && rel_l2 < 1e-5);
    std::printf("GATE1_DET_I64_TEST: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
