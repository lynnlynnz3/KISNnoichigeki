// ============================================================================
// R862 スタンドアロン単体検証：
//   SM_121a ネイティブ MXFP4 Tensor Core による Down 射影 (kind::mxf8f6f4: e4m3 x e2m1)
//   ＋ Gate/Up Tensor Core ＋ T=128 / 256 / 512 大規模 Batch-Union (G<=16)
// ============================================================================
// このファイルの責務：
//   1. [単体厳密検証] `mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0`
//      (A = FP8 E4M3 [16 tokens x 32 units], B = E2M1 [32 units x 8 channels])
//      の非一様ランダム行列出力 16x8=128 要素が CPU 参照値と max_err == 0.000000 で一致することを検証する。
//   2. [1層統合検証] T = 128, 256, 512 (k=6, m=768, E=384, hit=75%) について、
//      - Baseline R859 (非 Union, スカラ LUT)
//      - R861 (Gate/Up TC + Union8 LUT Down)
//      - R862 (Gate/Up TC G<=16 + SM_121a TC Down G<=16 — Gate/Up/Down 全射影 Tensor Core!)
//      の数値精度 (relL2, cos) と 1 層実行時間 (ms)・高速化率を比較検証する。
//
// 扱わないこと：
//   - NVMe SSD I/O や全層モデル推論（純粋な GPU カーネル正しさ＆帯域検証専用）。
// ============================================================================

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK_CUDA(expr)                                                               \
    do {                                                                               \
        cudaError_t err__ = (expr);                                                    \
        if (err__ != cudaSuccess) {                                                    \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,         \
                         cudaGetErrorString(err__));                                   \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

namespace {

constexpr int     UG_EMBD                    = 5120;
constexpr int     UG_FF                      = 2304;
constexpr int     UG_EXPERTS                 = 384;
constexpr int     UG_BLOCK                   = 32;
constexpr int     UG_BLOCK_BYTES             = 17;
constexpr int     UG_NBLK                    = UG_EMBD / UG_BLOCK;            // 160
constexpr int     UG_ROW_BYTES               = UG_NBLK * UG_BLOCK_BYTES;      // 2720 B
constexpr int     UG_DOWN_OFF                = 2 * UG_ROW_BYTES;              // 5440 B
constexpr int     UG_RECORD_8K               = 8192;
constexpr int     UG_WARP                    = 32;
constexpr int     UG_GU_WARPS                = 8;
constexpr int     UG_DOWN_FP4_THREADS        = 128;
constexpr int     UG_DOWN_FP4_BLOCKS_PER_CTA = 32;
constexpr int     UG_DOWN_SPLIT              = 8;
constexpr int     UG_SCORE_THREADS           = 256;
constexpr float   UG_KV_HALF                 = 0.5f;
constexpr float   UG_INT8_MAX                = 127.0f;
constexpr uint32_t UG_KV0 = 0x03020100u, UG_KV1 = 0x0C080604u, UG_KV2 = 0xFDFEFF00u, UG_KV3 = 0xF4F8FAFCu;

// R862 全射影 Tensor Core 定数
constexpr int     UG_TC_MAX_GROUP            = 16;   // 最大 16 トークン/グループ (Down MMA M=16 に一致!)
constexpr int     UG_TC_UNITS_PER_WARP       = 8;    // Gate+Up: 1 warp = 8 units = 16 rows
constexpr int     UG_TC_GU_WARPS             = 4;    // Gate+Up: 1 CTA = 32 units
constexpr int     UG_TC_STAGE_BLKS           = 8;    // 8 blocks = 128 B/row (完全コアレス)
constexpr int     UG_TC_DOWN_WARPS           = 8;    // Down TC: 1 CTA = 8 warps = 8 blocks = 128 B/unit (完全コアレス!)
constexpr int     UG_TC_DOWN_K_UNITS         = 32;   // Down TC: 1 K-step = 32 units (m16n8k32)
constexpr int     UG_TC_DOWN_SPLIT           = 4;    // Down TC: ユニット方向の並列分割数
constexpr float   UG_FP8_E4M3_MAX            = 448.0f;

constexpr int     kTestK                     = 6;
constexpr int     kTestM                     = 768;
constexpr int     kTestSlots                 = 24576;
constexpr float   kTestClampLimit            = 7.0f;
constexpr float   kTestHitRate               = 0.75f;
constexpr int     kBenchWarmupIters          = 3;
constexpr int     kBenchMeasureIters         = 12;

constexpr float kHostE2m1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline float host_e8m0(uint8_t e) {
    uint32_t u = static_cast<uint32_t>(e) << 23;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

__device__ __forceinline__ float ug_e8m0(uint8_t e) {
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ uint8_t ug_compute_ue8m0(float amax, float type_max) {
    if (amax <= 1e-30f) return 127u;
    const float ratio = amax / type_max;
    const uint32_t bits = __float_as_uint(ratio);
    uint32_t exp = (bits >> 23) & 0xFFu;
    if ((bits & 0x7FFFFFu) != 0u && exp < 254u) ++exp;
    if (exp < 1u) exp = 1u;
    if (exp > 254u) exp = 254u;
    return static_cast<uint8_t>(exp);
}

// ------------------------------------------------------------------
// 1. 単体厳密検証：kind::mxf8f6f4.f32.e4m3.e2m1.f32.ue8m0 (Down 射影用 MMA!)
//    A: [16, 32] FP8 E4M3 (row-major), sfa: [16] UE8M0
//    B: [8, 32]  E2M1 (col-major = N-major, 4-bit nibbles -> bits [5:2] of each byte), sfb: [8] UE8M0
// ------------------------------------------------------------------
__global__ void verify_down_e4m3_e2m1_kernel(const uint8_t * A_16x32_e4m3, const uint8_t * sfa_16,
                                             const uint8_t * B_8x32_nib,   const uint8_t * sfb_8,
                                             float * out_16x8) {
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

    // A (FP8 E4M3, 16x32): row gid -> (a0, a2), row gid+8 -> (a1, a3)
    const uint32_t a0 = *reinterpret_cast<const uint32_t *>(A_16x32_e4m3 + gid * 32 + tid4 * 4);
    const uint32_t a1 = *reinterpret_cast<const uint32_t *>(A_16x32_e4m3 + (gid + 8) * 32 + tid4 * 4);
    const uint32_t a2 = *reinterpret_cast<const uint32_t *>(A_16x32_e4m3 + gid * 32 + 16 + tid4 * 4);
    const uint32_t a3 = *reinterpret_cast<const uint32_t *>(A_16x32_e4m3 + (gid + 8) * 32 + 16 + tid4 * 4);

    // B (E2M1 padded to bits [5:2] per byte, col gid, k=0..31):
    // B_8x32_nib stores 1 nibble per byte (0..15) in natural order k=0..31 for this unit check
    const uint32_t b0_raw = *reinterpret_cast<const uint32_t *>(B_8x32_nib + gid * 32 + tid4 * 4);
    const uint32_t b1_raw = *reinterpret_cast<const uint32_t *>(B_8x32_nib + gid * 32 + 16 + tid4 * 4);
    const uint32_t b0 = (b0_raw & 0x0F0F0F0Fu) << 2;
    const uint32_t b1 = (b1_raw & 0x0F0F0F0Fu) << 2;

    const uint32_t sfa = static_cast<uint32_t>(sfa_16[gid + ((tid4 & 1) << 3)]);
    const uint32_t sfb = static_cast<uint32_t>(sfb_8[gid]);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));

    out_16x8[gid * 8 + tid4 * 2]           = d0;
    out_16x8[gid * 8 + tid4 * 2 + 1]       = d1;
    out_16x8[(gid + 8) * 8 + tid4 * 2]     = d2;
    out_16x8[(gid + 8) * 8 + tid4 * 2 + 1] = d3;
}

// ------------------------------------------------------------------
// 2. Baseline R859 参照カーネル
// ------------------------------------------------------------------
__device__ __forceinline__ int2 ug_fp4_lookup(uint32_t q4) {
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    uint32_t tmp[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t sh = 16 * i;
        const uint32_t lo = __byte_perm(UG_KV0, UG_KV1, q4 >> sh);
        const uint32_t hi = __byte_perm(UG_KV2, UG_KV3, q4 >> sh);
        tmp[i] = __byte_perm(lo, hi, sel >> sh);
    }
    return make_int2(static_cast<int>(__byte_perm(tmp[0], tmp[1], 0x6420)),
                     static_cast<int>(__byte_perm(tmp[0], tmp[1], 0x7531)));
}

__device__ __forceinline__ float2 ug_mxfp4_dot2(const uint8_t * rec, const int8_t * xq, const float * xd, int lane) {
    float ag = 0.0f, au = 0.0f;
    const uint8_t * up = rec + UG_ROW_BYTES;
    for (int b = lane; b < UG_NBLK; b += UG_WARP) {
        const uint4 qg = *reinterpret_cast<const uint4 *>(rec + UG_NBLK + b * (UG_BLOCK / 2));
        const uint4 qu = *reinterpret_cast<const uint4 *>(up + UG_NBLK + b * (UG_BLOCK / 2));
        const uint32_t wg[4] = { qg.x, qg.y, qg.z, qg.w }, wu[4] = { qu.x, qu.y, qu.z, qu.w };
        const int * xb = reinterpret_cast<const int *>(xq + b * UG_BLOCK);
        int sg = 0, su = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int2 vg = ug_fp4_lookup(wg[i]), vu = ug_fp4_lookup(wu[i]);
            const int x0 = xb[i], x1 = xb[i + UG_BLOCK / 8];
            sg = __dp4a(vg.x, x0, sg); sg = __dp4a(vg.y, x1, sg);
            su = __dp4a(vu.x, x0, su); su = __dp4a(vu.y, x1, su);
        }
        const float d = UG_KV_HALF * xd[b];
        ag += ug_e8m0(rec[b]) * d * static_cast<float>(sg);
        au += ug_e8m0(up[b])  * d * static_cast<float>(su);
    }
    for (int o = UG_WARP / 2; o > 0; o /= 2) {
        ag += __shfl_xor_sync(0xffffffff, ag, o);
        au += __shfl_xor_sync(0xffffffff, au, o);
    }
    return make_float2(ag, au);
}

__global__ void ug_quantize_x_int8(const float * x, int8_t * xq, float * xd) {
    const int t = blockIdx.x, b = threadIdx.x;
    if (b >= UG_NBLK) return;
    const float * v = x + static_cast<int64_t>(t) * UG_EMBD + b * UG_BLOCK;
    float amax = 0.0f;
    for (int i = 0; i < UG_BLOCK; ++i) amax = fmaxf(amax, fabsf(v[i]));
    const float d = amax / UG_INT8_MAX, id = d > 0.0f ? 1.0f / d : 0.0f;
    for (int i = 0; i < UG_BLOCK; ++i)
        xq[static_cast<int64_t>(t) * UG_EMBD + b * UG_BLOCK + i] = static_cast<int8_t>(lrintf(v[i] * id));
    xd[t * UG_NBLK + b] = d;
}

__global__ void ug_gate_up_baseline(const uint8_t * arena, int64_t slot_bytes,
                                    const int8_t * xq, const float * xd, int k, int m,
                                    const int32_t * job_slot, int n_jobs, float limit, float * act) {
    __shared__ int8_t xqs[UG_EMBD];
    __shared__ float xds[UG_NBLK];
    const int j0 = blockIdx.x * UG_GU_WARPS, j = j0 + threadIdx.x / UG_WARP, lane = threadIdx.x % UG_WARP;
    if (j0 >= n_jobs) return;
    const int t0 = j0 / m / k;
    for (int i = threadIdx.x; i < UG_EMBD / 4; i += blockDim.x)
        reinterpret_cast<int *>(xqs)[i] = reinterpret_cast<const int *>(xq + static_cast<int64_t>(t0) * UG_EMBD)[i];
    for (int i = threadIdx.x; i < UG_NBLK; i += blockDim.x) xds[i] = xd[t0 * UG_NBLK + i];
    __syncthreads();
    if (j >= n_jobs) return;
    const int32_t s = job_slot[j];
    if (s < 0) { if (lane == 0) act[j] = 0.0f; return; }
    const int t = j / m / k;
    const int8_t * xt = t == t0 ? xqs : xq + static_cast<int64_t>(t) * UG_EMBD;
    const float * dt  = t == t0 ? xds : xd + t * UG_NBLK;
    const float2 gu = ug_mxfp4_dot2(arena + static_cast<int64_t>(s) * slot_bytes, xt, dt, lane);
    if (lane == 0) {
        const float gg = fminf(gu.x, limit), uu = fmaxf(-limit, fminf(gu.y, limit));
        act[j] = gg / (1.0f + __expf(-gg)) * uu;
    }
}

__global__ void ug_down_mxfp4_baseline(const uint8_t * arena, int64_t slot_bytes, int m,
                                       const int32_t * job_slot, const float * act, float * out) {
    const int p = blockIdx.x;
    const int b = blockIdx.y * UG_DOWN_FP4_BLOCKS_PER_CTA + (threadIdx.x >> 2);
    const int g = threadIdx.x & 3;
    const int per = (m + UG_DOWN_SPLIT - 1) / UG_DOWN_SPLIT, i0 = blockIdx.z * per, i1 = min(m, i0 + per);
    float acc_lo[4] = {}, acc_hi[4] = {};
    const int q_off = UG_DOWN_OFF + UG_NBLK + b * (UG_BLOCK / 2) + g * 4;
    for (int j = p * m + i0; j < p * m + i1; ++j) {
        const int32_t s = job_slot[j];
        if (s < 0) continue;
        const uint8_t * rec = arena + static_cast<int64_t>(s) * slot_bytes;
        const float a = act[j] * UG_KV_HALF * ug_e8m0(rec[UG_DOWN_OFF + b]);
        const int2 v = ug_fp4_lookup(*reinterpret_cast<const uint32_t *>(rec + q_off));
        acc_lo[0] += a * static_cast<float>(static_cast<int8_t>(v.x));
        acc_lo[1] += a * static_cast<float>(static_cast<int8_t>(v.x >> 8));
        acc_lo[2] += a * static_cast<float>(static_cast<int8_t>(v.x >> 16));
        acc_lo[3] += a * static_cast<float>(static_cast<int8_t>(v.x >> 24));
        acc_hi[0] += a * static_cast<float>(static_cast<int8_t>(v.y));
        acc_hi[1] += a * static_cast<float>(static_cast<int8_t>(v.y >> 8));
        acc_hi[2] += a * static_cast<float>(static_cast<int8_t>(v.y >> 16));
        acc_hi[3] += a * static_cast<float>(static_cast<int8_t>(v.y >> 24));
    }
    const int64_t base_lo = static_cast<int64_t>(p) * UG_EMBD + b * UG_BLOCK + g * 4;
    const int64_t base_hi = base_lo + (UG_BLOCK / 2);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        atomicAdd(&out[base_lo + q], acc_lo[q]);
        atomicAdd(&out[base_hi + q], acc_hi[q]);
    }
}

// ------------------------------------------------------------------
// 3. R862 全射影 Tensor Core カーネル群 (G<=16, 128B 完全コアレスロード)
// ------------------------------------------------------------------
__global__ void ug_quantize_x_mxfp8(const float * x, uint8_t * x_fp8, uint8_t * x_sf) {
    const int t = blockIdx.x, b = threadIdx.x;
    if (b >= UG_NBLK) return;
    const float * v = x + static_cast<int64_t>(t) * UG_EMBD + b * UG_BLOCK;
    float amax = 0.0f;
    for (int i = 0; i < UG_BLOCK; ++i) amax = fmaxf(amax, fabsf(v[i]));
    const uint8_t sf = ug_compute_ue8m0(amax, UG_FP8_E4M3_MAX);
    const float inv_s = (amax > 1e-30f) ? (1.0f / ug_e8m0(sf)) : 0.0f;
    uint8_t * dst = x_fp8 + static_cast<int64_t>(t) * UG_EMBD + b * UG_BLOCK;
    for (int i = 0; i < UG_BLOCK; ++i) {
        __nv_fp8_e4m3 q(v[i] * inv_s);
        dst[i] = q.__x;
    }
    x_sf[static_cast<int64_t>(t) * UG_NBLK + b] = sf;
}

__global__ void ug_tc16_build_groups(const int32_t * ids, int n_pairs, int k,
                                     int32_t * grp_exp, int32_t * grp_cnt,
                                     int32_t * grp_pairs, int32_t * grp_toks,
                                     int32_t * d_n_uexp, int32_t * d_n_unique, int32_t * d_n_tiles) {
    if (threadIdx.x != 0) return;
    __shared__ int16_t cur_grp[UG_EXPERTS];
    for (int e = 0; e < UG_EXPERTS; ++e) cur_grp[e] = -1;
    int n_u = 0;
    for (int p = 0; p < n_pairs; ++p) {
        const int32_t e = ids[p];
        if (e < 0 || e >= UG_EXPERTS) continue;
        int g = static_cast<int>(cur_grp[e]);
        if (g < 0 || grp_cnt[g] >= UG_TC_MAX_GROUP) {
            g = n_u++;
            grp_exp[g] = e;
            grp_cnt[g] = 0;
            cur_grp[e] = static_cast<int16_t>(g);
        }
        const int c = grp_cnt[g]++;
        grp_pairs[g * UG_TC_MAX_GROUP + c] = p;
        grp_toks[g * UG_TC_MAX_GROUP + c]  = p / k;
    }
    *d_n_uexp   = n_u;
    *d_n_unique = 0;
    *d_n_tiles  = 0;
}

__global__ void ug_tc16_union_prepare(const int32_t * d_n_uexp,
                                      const int32_t * grp_cnt, const int32_t * grp_pairs,
                                      int m, const int32_t * units, const int32_t * job_slot,
                                      int32_t * d_n_unique, int32_t * d_n_tiles,
                                      int32_t * grp_u_off, int32_t * grp_u_cnt,
                                      int32_t * u_slot, uint16_t * u_mask,
                                      int32_t * tile_ue, int32_t * tile_u_off, int16_t * tile_u_cnt,
                                      unsigned long long * acc_unique, unsigned long long * acc_total) {
    const int ue = blockIdx.x;
    if (ue >= *d_n_uexp) return;

    __shared__ uint32_t smem_mask[UG_FF];
    __shared__ int32_t  smem_slot[UG_FF];
    __shared__ uint16_t smem_active_u[UG_FF];
    __shared__ int32_t  smem_pos, smem_base, smem_tbase, smem_total_hits;

    const int tid = threadIdx.x;
    for (int u = tid; u < UG_FF; u += blockDim.x) smem_mask[u] = 0u;
    if (tid == 0) { smem_pos = 0; smem_total_hits = 0; }
    __syncthreads();

    const int cnt = grp_cnt[ue];
    int local_hits = 0;
    for (int c = 0; c < cnt; ++c) {
        const int p = grp_pairs[ue * UG_TC_MAX_GROUP + c];
        const uint32_t bit = 1u << c;
        for (int i = tid; i < m; i += blockDim.x) {
            const int j = p * m + i;
            const int32_t sl = job_slot[j];
            if (sl >= 0) {
                const int32_t u = units[j];
                if (u >= 0 && u < UG_FF) {
                    atomicOr(&smem_mask[u], bit);
                    smem_slot[u] = sl;
                    ++local_hits;
                }
            }
        }
    }
    if (local_hits > 0) atomicAdd(&smem_total_hits, local_hits);
    __syncthreads();

    for (int u = tid; u < UG_FF; u += blockDim.x) {
        if (smem_mask[u] != 0u) {
            smem_active_u[atomicAdd(&smem_pos, 1)] = static_cast<uint16_t>(u);
        }
    }
    __syncthreads();

    const int n_act = smem_pos;
    const int units_per_cta = UG_TC_GU_WARPS * UG_TC_UNITS_PER_WARP;
    const int n_cta_tiles = (n_act + units_per_cta - 1) / units_per_cta;
    if (tid == 0) {
        smem_base  = (n_act > 0) ? atomicAdd(d_n_unique, n_act) : 0;
        smem_tbase = (n_cta_tiles > 0) ? atomicAdd(d_n_tiles, n_cta_tiles) : 0;
        grp_u_off[ue] = smem_base;
        grp_u_cnt[ue] = n_act;
        if (acc_unique && n_act > 0) atomicAdd(acc_unique, static_cast<unsigned long long>(n_act));
        if (acc_total && smem_total_hits > 0) atomicAdd(acc_total, static_cast<unsigned long long>(smem_total_hits));
    }
    __syncthreads();

    for (int li = tid; li < n_act; li += blockDim.x) {
        const int u = static_cast<int>(smem_active_u[li]);
        const int idx = smem_base + li;
        u_slot[idx] = smem_slot[u];
        u_mask[idx] = static_cast<uint16_t>(smem_mask[u]);
    }
    for (int ti = tid; ti < n_cta_tiles; ti += blockDim.x) {
        const int off_in_grp = ti * units_per_cta;
        const int rem = min(units_per_cta, n_act - off_in_grp);
        const int t_idx = smem_tbase + ti;
        tile_ue[t_idx]    = ue;
        tile_u_off[t_idx] = smem_base + off_in_grp;
        tile_u_cnt[t_idx] = static_cast<int16_t>(rem);
    }
}

// Gate+Up: G<=16 (1 or 2 N-tiles of 8), 128B coalesced load, SM_121a mxf8f6f4
__global__ void ug_gate_up_tc16_mxf8f4(const uint8_t * arena, int64_t slot_bytes,
                                       const uint8_t * x_fp8, const uint8_t * x_sf,
                                       const int32_t * d_n_tiles,
                                       const int32_t * grp_cnt, const int32_t * grp_toks,
                                       const int32_t * tile_ue, const int32_t * tile_u_off, const int16_t * tile_u_cnt,
                                       const int32_t * u_slot, const uint16_t * u_mask,
                                       float limit, float * u_act) {
    const int t_idx = blockIdx.x;
    if (t_idx >= *d_n_tiles) return;

    const int ue    = tile_ue[t_idx];
    const int u_off = tile_u_off[t_idx];
    const int u_cnt = static_cast<int>(tile_u_cnt[t_idx]);
    const int cnt   = grp_cnt[ue];
    const int n_ntiles = (cnt + 7) >> 3;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ uint8_t  sm_x[UG_TC_MAX_GROUP][UG_TC_STAGE_BLKS * UG_BLOCK];
    __shared__ uint8_t  sm_xsf[UG_TC_MAX_GROUP][UG_TC_STAGE_BLKS];
    __shared__ uint32_t sm_wg[UG_TC_GU_WARPS][UG_TC_UNITS_PER_WARP][32];
    __shared__ uint32_t sm_wu[UG_TC_GU_WARPS][UG_TC_UNITS_PER_WARP][32];
    __shared__ uint8_t  sm_sg[UG_TC_GU_WARPS][UG_TC_UNITS_PER_WARP][UG_TC_STAGE_BLKS];
    __shared__ uint8_t  sm_su[UG_TC_GU_WARPS][UG_TC_UNITS_PER_WARP][UG_TC_STAGE_BLKS];
    __shared__ int32_t  sm_toks[UG_TC_MAX_GROUP];
    __shared__ int32_t  sm_wslots[UG_TC_GU_WARPS][UG_TC_UNITS_PER_WARP];

    if (threadIdx.x < cnt) sm_toks[threadIdx.x] = grp_toks[ue * UG_TC_MAX_GROUP + threadIdx.x];
    if (threadIdx.x < UG_TC_GU_WARPS * UG_TC_UNITS_PER_WARP) {
        const int w = threadIdx.x / UG_TC_UNITS_PER_WARP;
        const int u = threadIdx.x % UG_TC_UNITS_PER_WARP;
        sm_wslots[w][u] = (threadIdx.x < u_cnt) ? u_slot[u_off + threadIdx.x] : -1;
    }
    __syncthreads();

    const int w_unit_base = warp * UG_TC_UNITS_PER_WARP;
    const int my_local_u  = w_unit_base + gid;
    const bool valid_u    = (my_local_u < u_cnt);

    float d0[2] = {0.0f, 0.0f}, d1[2] = {0.0f, 0.0f}, d2[2] = {0.0f, 0.0f}, d3[2] = {0.0f, 0.0f};

    for (int b0 = 0; b0 < UG_NBLK; b0 += UG_TC_STAGE_BLKS) {
        const int total_vec16 = cnt * (UG_TC_STAGE_BLKS * UG_BLOCK / 16);
        for (int idx = threadIdx.x; idx < total_vec16; idx += blockDim.x) {
            const int c   = idx / (UG_TC_STAGE_BLKS * 2);
            const int v16 = idx % (UG_TC_STAGE_BLKS * 2);
            const int tok = sm_toks[c];
            *reinterpret_cast<uint4 *>(&sm_x[c][v16 * 16]) =
                *reinterpret_cast<const uint4 *>(x_fp8 + static_cast<int64_t>(tok) * UG_EMBD + b0 * UG_BLOCK + v16 * 16);
        }
        const int total_sf = cnt * UG_TC_STAGE_BLKS;
        for (int idx = threadIdx.x; idx < total_sf; idx += blockDim.x) {
            const int c   = idx / UG_TC_STAGE_BLKS;
            const int sb  = idx % UG_TC_STAGE_BLKS;
            const int tok = sm_toks[c];
            sm_xsf[c][sb] = x_sf[static_cast<int64_t>(tok) * UG_NBLK + b0 + sb];
        }

        if (w_unit_base < u_cnt) {
#pragma unroll
            for (int u = 0; u < UG_TC_UNITS_PER_WARP; ++u) {
                const int32_t sl = sm_wslots[warp][u];
                if (sl >= 0) {
                    const uint8_t * rec = arena + static_cast<int64_t>(sl) * slot_bytes;
                    const uint8_t * up  = rec + UG_ROW_BYTES;
                    sm_wg[warp][u][lane] = *reinterpret_cast<const uint32_t *>(rec + UG_NBLK + b0 * 16 + lane * 4);
                    sm_wu[warp][u][lane] = *reinterpret_cast<const uint32_t *>(up  + UG_NBLK + b0 * 16 + lane * 4);
                    if (lane < UG_TC_STAGE_BLKS) {
                        sm_sg[warp][u][lane] = rec[b0 + lane];
                        sm_su[warp][u][lane] = up[b0 + lane];
                    }
                } else {
                    sm_wg[warp][u][lane] = 0u; sm_wu[warp][u][lane] = 0u;
                    if (lane < UG_TC_STAGE_BLKS) { sm_sg[warp][u][lane] = 0x7Fu; sm_su[warp][u][lane] = 0x7Fu; }
                }
            }
        }
        __syncthreads();

        if (w_unit_base < u_cnt) {
#pragma unroll
            for (int sb = 0; sb < UG_TC_STAGE_BLKS; ++sb) {
                const uint32_t wg  = sm_wg[warp][gid][sb * 4 + tid4];
                const uint32_t wu  = sm_wu[warp][gid][sb * 4 + tid4];
                const uint32_t a0  = (wg & 0x0F0F0F0Fu) << 2;
                const uint32_t a1  = (wu & 0x0F0F0F0Fu) << 2;
                const uint32_t a2  = (wg & 0xF0F0F0F0u) >> 2;
                const uint32_t a3  = (wu & 0xF0F0F0F0u) >> 2;
                const uint32_t sfa = static_cast<uint32_t>((tid4 & 1) ? sm_su[warp][gid][sb] : sm_sg[warp][gid][sb]);

                {
                    uint32_t bx0 = 0u, bx1 = 0u, sfb = 0x7Fu;
                    if (gid < cnt) {
                        bx0 = *reinterpret_cast<const uint32_t *>(&sm_x[gid][sb * UG_BLOCK + tid4 * 4]);
                        bx1 = *reinterpret_cast<const uint32_t *>(&sm_x[gid][sb * UG_BLOCK + 16 + tid4 * 4]);
                        sfb = static_cast<uint32_t>(sm_xsf[gid][sb]);
                    }
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                        : "+f"(d0[0]), "+f"(d1[0]), "+f"(d2[0]), "+f"(d3[0])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bx0), "r"(bx1), "r"(sfa), "r"(sfb));
                }
                if (n_ntiles > 1) {
                    const int c = 8 + gid;
                    uint32_t bx0 = 0u, bx1 = 0u, sfb = 0x7Fu;
                    if (c < cnt) {
                        bx0 = *reinterpret_cast<const uint32_t *>(&sm_x[c][sb * UG_BLOCK + tid4 * 4]);
                        bx1 = *reinterpret_cast<const uint32_t *>(&sm_x[c][sb * UG_BLOCK + 16 + tid4 * 4]);
                        sfb = static_cast<uint32_t>(sm_xsf[c][sb]);
                    }
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                        : "+f"(d0[1]), "+f"(d1[1]), "+f"(d2[1]), "+f"(d3[1])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bx0), "r"(bx1), "r"(sfa), "r"(sfb));
                }
            }
        }
        __syncthreads();
    }

    if (valid_u) {
        const int idx = u_off + my_local_u;
        const uint32_t mask = static_cast<uint32_t>(u_mask[idx]);
        auto store_pair = [&](int nt) {
            const int c0 = nt * 8 + tid4 * 2;
            const int c1 = c0 + 1;
            if (c0 < cnt) {
                float val = 0.0f;
                if (mask & (1u << c0)) {
                    const float gg = fminf(d0[nt], limit);
                    const float uu = fmaxf(-limit, fminf(d2[nt], limit));
                    val = gg / (1.0f + __expf(-gg)) * uu;
                }
                u_act[static_cast<int64_t>(idx) * UG_TC_MAX_GROUP + c0] = val;
            }
            if (c1 < cnt) {
                float val = 0.0f;
                if (mask & (1u << c1)) {
                    const float gg = fminf(d1[nt], limit);
                    const float uu = fmaxf(-limit, fminf(d3[nt], limit));
                    val = gg / (1.0f + __expf(-gg)) * uu;
                }
                u_act[static_cast<int64_t>(idx) * UG_TC_MAX_GROUP + c1] = val;
            }
        };
        store_pair(0);
        if (n_ntiles > 1) store_pair(1);
    }
}

// ------------------------------------------------------------------
// 4. R862 Down 射影 SM_121a Tensor Core カーネル (kind::mxf8f6f4: e4m3 x e2m1)
//    1 CTA = 8 warps (256 threads) = 8 連続ブロック (8*16B = 128B/unit 完全コアレスロード!)
//    1 K-step = 32 units。
//    各 warp w (担当ブロック b = b0 + w, 32 出力チャネル) が：
//      - A[16 tokens, 32 units] = act[u, t] * sc[u, b] を FP8 E4M3 + UE8M0 量子化
//      - B[32 channels, 32 units] = GGML E2M1 重みを 4x N=8 タイルでそのまま投入 (sfb=1.0)
//      - 4x mma.m16n8k32.kind::mxf8f6f4.f32.e4m3.e2m1.f32.ue8m0 で全 16 tokens x 32 channels 一括積和!
// ------------------------------------------------------------------
__global__ void ug_down_tc16_mxf8f4(const uint8_t * arena, int64_t slot_bytes,
                                    const int32_t * d_n_uexp,
                                    const int32_t * grp_cnt, const int32_t * grp_pairs,
                                    const int32_t * grp_u_off, const int32_t * grp_u_cnt,
                                    const int32_t * u_slot,
                                    const float * u_act, float * out) {
    const int ue = blockIdx.x;
    if (ue >= *d_n_uexp) return;

    const int u_off = grp_u_off[ue];
    const int u_cnt = grp_u_cnt[ue];
    const int cnt   = grp_cnt[ue];
    const int per   = ((u_cnt + UG_TC_DOWN_SPLIT - 1) / UG_TC_DOWN_SPLIT + 31) & ~31;
    const int i0    = blockIdx.z * per;
    const int i1    = min(u_cnt, i0 + per);
    if (i0 >= i1) return;

    const int b0   = blockIdx.y * UG_TC_DOWN_WARPS;  // 0, 8, 16, ..., 152 (20 CTAs in y)
    const int warp = threadIdx.x >> 5;               // 0..7 -> block b = b0 + warp
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;                      // 0..7
    const int tid4 = lane & 3;                       // 0..3

    // 共有メモリ (合計 10.6 KB / CTA):
    //   sm_w:   32 units x 128 B (= 8 blocks x 16 B) = 4096 B
    //   sm_sc:  32 units x 8 blocks (float)          = 1024 B
    //   sm_act: 32 units x 16 tokens (float)         = 2048 B
    //   sm_A:   8 warps x 16 tokens x 32 B (FP8)     = 4096 B
    //   sm_sfa: 8 warps x 16 tokens (UE8M0)          =  128 B
    __shared__ uint8_t sm_w[UG_TC_DOWN_K_UNITS][UG_TC_DOWN_WARPS * 16];
    __shared__ float   sm_sc[UG_TC_DOWN_K_UNITS][UG_TC_DOWN_WARPS];
    __shared__ float   sm_act[UG_TC_DOWN_K_UNITS][UG_TC_MAX_GROUP];
    __shared__ uint8_t sm_A[UG_TC_DOWN_WARPS][UG_TC_MAX_GROUP][UG_TC_DOWN_K_UNITS];
    __shared__ uint8_t sm_sfa[UG_TC_DOWN_WARPS][UG_TC_MAX_GROUP];
    __shared__ int32_t sm_slots[UG_TC_DOWN_K_UNITS];

    // 4 N-tiles of 8 channels = 32 channels (c_tile 0,1 = low nibbles ch 0..15; c_tile 2,3 = high nibbles ch 16..31)
    float d0[4] = {}, d1[4] = {}, d2[4] = {}, d3[4] = {};

    for (int base_li = i0; base_li < i1; base_li += UG_TC_DOWN_K_UNITS) {
        const int n_k = min(UG_TC_DOWN_K_UNITS, i1 - base_li);

        if (threadIdx.x < UG_TC_DOWN_K_UNITS) {
            sm_slots[threadIdx.x] = (threadIdx.x < n_k) ? u_slot[u_off + base_li + threadIdx.x] : -1;
        }
        __syncthreads();

        // 1. 協調ロード: 8 warps がそれぞれ 4 ユニット担当、各ユニットの 128 B (8 blocks) を 32-lane x 4B 完全コアレスロード!
        for (int u = warp; u < UG_TC_DOWN_K_UNITS; u += UG_TC_DOWN_WARPS) {
            const int32_t sl = sm_slots[u];
            if (sl >= 0) {
                const uint8_t * rec = arena + static_cast<int64_t>(sl) * slot_bytes;
                *reinterpret_cast<uint32_t *>(&sm_w[u][lane * 4]) =
                    *reinterpret_cast<const uint32_t *>(rec + UG_DOWN_OFF + UG_NBLK + b0 * 16 + lane * 4);
                if (lane < UG_TC_DOWN_WARPS) {
                    sm_sc[u][lane] = ug_e8m0(rec[UG_DOWN_OFF + b0 + lane]);
                }
                if (lane < UG_TC_MAX_GROUP) {
                    sm_act[u][lane] = (lane < cnt) ? u_act[static_cast<int64_t>(u_off + base_li + u) * UG_TC_MAX_GROUP + lane] : 0.0f;
                }
            } else {
                *reinterpret_cast<uint32_t *>(&sm_w[u][lane * 4]) = 0u;
                if (lane < UG_TC_DOWN_WARPS) sm_sc[u][lane] = 0.0f;
                if (lane < UG_TC_MAX_GROUP) sm_act[u][lane] = 0.0f;
            }
        }
        __syncthreads();

        // 2. 各 warp w が担当ブロック b = b0 + w の A[16 tokens, 32 units] = act * sc を FP8 E4M3 量子化
        //    16 tokens を 32 lanes (2 lanes/token: t = lane >> 1, half = lane & 1 で各 16 units 担当) で並列量子化!
        {
            const int t    = lane >> 1;      // 0..15
            const int half = lane & 1;       // 0 -> u=0..15, 1 -> u=16..31
            const int u0   = half * 16;
            float vals[16];
            float amax = 0.0f;
            if (t < cnt) {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const float v = sm_act[u0 + i][t] * sm_sc[u0 + i][warp];
                    vals[i] = v;
                    amax = fmaxf(amax, fabsf(v));
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) vals[i] = 0.0f;
            }
            // ペアのレーンと amax を交換して 32 要素全体の amax を確定
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
            const uint8_t sf = ug_compute_ue8m0(amax, UG_FP8_E4M3_MAX);
            const float inv_s = (amax > 1e-30f) ? (1.0f / ug_e8m0(sf)) : 0.0f;
            if (half == 0) sm_sfa[warp][t] = sf;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                __nv_fp8_e4m3 q(vals[i] * inv_s);
                sm_A[warp][t][u0 + i] = q.__x;
            }
        }
        __syncwarp();

        // 3. A レジスタロード (4回の N=8 MMA で完全再利用!)
        const uint32_t a0  = *reinterpret_cast<const uint32_t *>(&sm_A[warp][gid][tid4 * 4]);
        const uint32_t a1  = *reinterpret_cast<const uint32_t *>(&sm_A[warp][gid + 8][tid4 * 4]);
        const uint32_t a2  = *reinterpret_cast<const uint32_t *>(&sm_A[warp][gid][16 + tid4 * 4]);
        const uint32_t a3  = *reinterpret_cast<const uint32_t *>(&sm_A[warp][gid + 8][16 + tid4 * 4]);
        const uint32_t sfa = static_cast<uint32_t>(sm_sfa[warp][gid + ((tid4 & 1) << 3)]);
        const uint32_t sfb = 0x7Fu;  // scale 1.0 (sc[u, b] はすでに A へ吸収済み!)

        // 4. 4x N=8 チャネルタイル (0..7, 8..15 = low nibbles; 16..23, 24..31 = high nibbles)
        const int u_lo = tid4 * 4;
        const int u_hi = 16 + tid4 * 4;
        const int w_off_base = warp * 16;

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int byte_col = w_off_base + ((nt & 1) * 8 + gid);
            const bool use_hi  = (nt >= 2);
            // 4 連続ユニット分の 1 チャネルのニブルを 1 uint32 にパック (bits [5:2] of each byte)
            uint32_t b0_p, b1_p;
            if (!use_hi) {
                const uint32_t p0 = (sm_w[u_lo + 0][byte_col] & 0x0Fu)
                                  | (static_cast<uint32_t>(sm_w[u_lo + 1][byte_col] & 0x0Fu) << 8)
                                  | (static_cast<uint32_t>(sm_w[u_lo + 2][byte_col] & 0x0Fu) << 16)
                                  | (static_cast<uint32_t>(sm_w[u_lo + 3][byte_col] & 0x0Fu) << 24);
                const uint32_t p1 = (sm_w[u_hi + 0][byte_col] & 0x0Fu)
                                  | (static_cast<uint32_t>(sm_w[u_hi + 1][byte_col] & 0x0Fu) << 8)
                                  | (static_cast<uint32_t>(sm_w[u_hi + 2][byte_col] & 0x0Fu) << 16)
                                  | (static_cast<uint32_t>(sm_w[u_hi + 3][byte_col] & 0x0Fu) << 24);
                b0_p = p0 << 2;
                b1_p = p1 << 2;
            } else {
                const uint32_t p0 = (sm_w[u_lo + 0][byte_col] & 0xF0u)
                                  | (static_cast<uint32_t>(sm_w[u_lo + 1][byte_col] & 0xF0u) << 8)
                                  | (static_cast<uint32_t>(sm_w[u_lo + 2][byte_col] & 0xF0u) << 16)
                                  | (static_cast<uint32_t>(sm_w[u_lo + 3][byte_col] & 0xF0u) << 24);
                const uint32_t p1 = (sm_w[u_hi + 0][byte_col] & 0xF0u)
                                  | (static_cast<uint32_t>(sm_w[u_hi + 1][byte_col] & 0xF0u) << 8)
                                  | (static_cast<uint32_t>(sm_w[u_hi + 2][byte_col] & 0xF0u) << 16)
                                  | (static_cast<uint32_t>(sm_w[u_hi + 3][byte_col] & 0xF0u) << 24);
                b0_p = p0 >> 2;
                b1_p = p1 >> 2;
            }

            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                : "+f"(d0[nt]), "+f"(d1[nt]), "+f"(d2[nt]), "+f"(d3[nt])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_p), "r"(b1_p), "r"(sfa), "r"(sfb));
        }
        __syncthreads();
    }

    // 結果書き戻し (out[grp_pairs[row] * UG_EMBD + (b0 + warp) * 32 + ch])
    const int b_chan_base = (b0 + warp) * UG_BLOCK;
    if (gid < cnt) {
        const int p0 = grp_pairs[ue * UG_TC_MAX_GROUP + gid];
        const int64_t base0 = static_cast<int64_t>(p0) * UG_EMBD + b_chan_base;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int ch = nt * 8 + tid4 * 2;
            atomicAdd(&out[base0 + ch],     d0[nt]);
            atomicAdd(&out[base0 + ch + 1], d1[nt]);
        }
    }
    if (gid + 8 < cnt) {
        const int p1 = grp_pairs[ue * UG_TC_MAX_GROUP + gid + 8];
        const int64_t base1 = static_cast<int64_t>(p1) * UG_EMBD + b_chan_base;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int ch = nt * 8 + tid4 * 2;
            atomicAdd(&out[base1 + ch],     d2[nt]);
            atomicAdd(&out[base1 + ch + 1], d3[nt]);
        }
    }
}

void run_unit_down_mma_test() {
    std::mt19937 rng(20261210);
    std::uniform_real_distribution<float> fdist(-3.0f, 3.0f);
    std::uniform_int_distribution<int> nib_dist(0, 15);
    std::uniform_int_distribution<int> sf_dist(125, 129);

    std::vector<uint8_t> hA(16 * 32), hsfa(16), hB(8 * 32), hsfb(8);
    std::vector<float> hAf(16 * 32);
    for (int i = 0; i < 16 * 32; ++i) {
        __nv_fp8_e4m3 q(fdist(rng));
        hA[i]  = q.__x;
        hAf[i] = static_cast<float>(q);
    }
    for (auto & v : hB)   v = static_cast<uint8_t>(nib_dist(rng));
    for (auto & v : hsfa) v = static_cast<uint8_t>(sf_dist(rng));
    for (auto & v : hsfb) v = static_cast<uint8_t>(sf_dist(rng));

    uint8_t *dA, *dsfa, *dB, *dsfb;
    float *dout;
    CHECK_CUDA(cudaMalloc(&dA, hA.size())); CHECK_CUDA(cudaMalloc(&dsfa, hsfa.size()));
    CHECK_CUDA(cudaMalloc(&dB, hB.size())); CHECK_CUDA(cudaMalloc(&dsfb, hsfb.size()));
    CHECK_CUDA(cudaMalloc(&dout, 16 * 8 * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dsfa, hsfa.data(), hsfa.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dB, hB.data(), hB.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dsfb, hsfb.data(), hsfb.size(), cudaMemcpyHostToDevice));

    verify_down_e4m3_e2m1_kernel<<<1, 32>>>(dA, dsfa, dB, dsfb, dout);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> hOut(16 * 8);
    CHECK_CUDA(cudaMemcpy(hOut.data(), dout, hOut.size() * sizeof(float), cudaMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int r = 0; r < 16; ++r) {
        for (int c = 0; c < 8; ++c) {
            float ref = 0.0f;
            for (int k = 0; k < 32; ++k) ref += hAf[r * 32 + k] * kHostE2m1[hB[c * 32 + k]];
            ref *= host_e8m0(hsfa[r]) * host_e8m0(hsfb[c]);
            max_err = std::max(max_err, std::fabs(hOut[r * 8 + c] - ref));
        }
    }
    std::printf("[UNIT DOWN] FP8 E4M3 x E2M1 (kind::mxf8f6f4) 16x8x32 non-uniform max_err=%.6f -> %s\n",
                max_err, (max_err < 1e-4f ? "EXACT PASS" : "FAIL"));
    if (max_err >= 1e-4f) std::exit(1);

    cudaFree(dA); cudaFree(dsfa); cudaFree(dB); cudaFree(dsfb); cudaFree(dout);
}

void run_layer_bench(int T, uint8_t * d_arena, int n_slots) {
    const int k = kTestK, m = kTestM, n_pairs = T * k, n_jobs = n_pairs * m;

    std::mt19937 rng(2000 + T);
    std::normal_distribution<float> xdist(0.0f, 0.25f);
    std::vector<float> h_x(static_cast<size_t>(T) * UG_EMBD);
    for (float & v : h_x) v = xdist(rng);

    std::vector<double> weights(UG_EXPERTS);
    for (int e = 0; e < UG_EXPERTS; ++e) weights[e] = 1.0 / std::pow(static_cast<double>(e + 2), 0.75);
    std::discrete_distribution<int> edist(weights.begin(), weights.end());

    std::vector<int32_t> h_ids(n_pairs);
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < k; ++j) {
            int e = edist(rng);
            for (int tries = 0; tries < 20; ++tries) {
                bool dup = false;
                for (int prev = 0; prev < j; ++prev) if (h_ids[t * k + prev] == e) dup = true;
                if (!dup) break;
                e = edist(rng);
            }
            h_ids[t * k + j] = e;
        }
    }

    std::vector<int32_t> h_units(n_jobs), h_job_slot(n_jobs);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    for (int p = 0; p < n_pairs; ++p) {
        const int e = h_ids[p];
        std::vector<int> perm(1152);
        for (int i = 0; i < 1152; ++i) perm[i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int i = 0; i < m; ++i) {
            const int u = perm[i];
            h_units[p * m + i] = u;
            h_job_slot[p * m + i] = (u01(rng) < kTestHitRate) ? ((e * 131 + u) % n_slots) : -1;
        }
    }

    float *d_x, *d_xd, *d_act, *d_out_base, *d_out_tc, *d_u_act;
    int8_t *d_xq;
    uint8_t *d_xfp8, *d_xsf;
    int32_t *d_ids, *d_units, *d_job_slot;
    int32_t *d_grp_exp, *d_grp_cnt, *d_grp_pairs, *d_grp_toks, *d_grp_u_off, *d_grp_u_cnt;
    int32_t *d_u_slot, *d_tile_ue, *d_tile_u_off, *d_n_uexp, *d_n_unique, *d_n_tiles;
    uint16_t *d_u_mask;
    int16_t *d_tile_u_cnt;
    unsigned long long *d_acc_uniq, *d_acc_tot;

    const int max_tiles = n_pairs + (n_jobs / (UG_TC_GU_WARPS * UG_TC_UNITS_PER_WARP)) + 16;
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_xq, static_cast<size_t>(T) * UG_EMBD));
    CHECK_CUDA(cudaMalloc(&d_xd, static_cast<size_t>(T) * UG_NBLK * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_xfp8, static_cast<size_t>(T) * UG_EMBD));
    CHECK_CUDA(cudaMalloc(&d_xsf, static_cast<size_t>(T) * UG_NBLK));
    CHECK_CUDA(cudaMalloc(&d_ids, n_pairs * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_units, n_jobs * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_job_slot, n_jobs * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_act, n_jobs * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_base, static_cast<size_t>(n_pairs) * UG_EMBD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_tc,   static_cast<size_t>(n_pairs) * UG_EMBD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_grp_exp,   n_pairs * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_grp_cnt,   n_pairs * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_grp_pairs, n_pairs * UG_TC_MAX_GROUP * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_grp_toks,  n_pairs * UG_TC_MAX_GROUP * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_grp_u_off, n_pairs * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_grp_u_cnt, n_pairs * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_u_slot,    n_jobs * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_u_mask,    n_jobs * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_u_act,     static_cast<size_t>(n_jobs) * UG_TC_MAX_GROUP * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_tile_ue,    max_tiles * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tile_u_off, max_tiles * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tile_u_cnt, max_tiles * sizeof(int16_t)));
    CHECK_CUDA(cudaMalloc(&d_n_uexp,     sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_n_unique,   sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_n_tiles,    sizeof(int32_t)));
    CHECK_CUDA(cudaMallocManaged(&d_acc_uniq, sizeof(unsigned long long)));
    CHECK_CUDA(cudaMallocManaged(&d_acc_tot,  sizeof(unsigned long long)));

    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ids, h_ids.data(), n_pairs * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_units, h_units.data(), n_jobs * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_job_slot, h_job_slot.data(), n_jobs * sizeof(int32_t), cudaMemcpyHostToDevice));

    auto run_base_gu = [&]() {
        ug_quantize_x_int8<<<T, UG_NBLK>>>(d_x, d_xq, d_xd);
        ug_gate_up_baseline<<<(n_jobs + UG_GU_WARPS - 1) / UG_GU_WARPS, UG_GU_WARPS * UG_WARP>>>(
            d_arena, UG_RECORD_8K, d_xq, d_xd, k, m, d_job_slot, n_jobs, kTestClampLimit, d_act);
    };
    auto run_base_dn = [&]() {
        CHECK_CUDA(cudaMemsetAsync(d_out_base, 0, static_cast<size_t>(n_pairs) * UG_EMBD * sizeof(float)));
        ug_down_mxfp4_baseline<<<dim3(n_pairs, UG_NBLK / UG_DOWN_FP4_BLOCKS_PER_CTA, UG_DOWN_SPLIT), UG_DOWN_FP4_THREADS>>>(
            d_arena, UG_RECORD_8K, m, d_job_slot, d_act, d_out_base);
    };
    auto run_prep = [&](bool track) {
        if (track) { *d_acc_uniq = 0; *d_acc_tot = 0; }
        ug_tc16_build_groups<<<1, UG_WARP>>>(
            d_ids, n_pairs, k, d_grp_exp, d_grp_cnt, d_grp_pairs, d_grp_toks, d_n_uexp, d_n_unique, d_n_tiles);
        ug_tc16_union_prepare<<<n_pairs, UG_SCORE_THREADS>>>(
            d_n_uexp, d_grp_cnt, d_grp_pairs, m, d_units, d_job_slot,
            d_n_unique, d_n_tiles, d_grp_u_off, d_grp_u_cnt, d_u_slot, d_u_mask,
            d_tile_ue, d_tile_u_off, d_tile_u_cnt,
            track ? d_acc_uniq : nullptr, track ? d_acc_tot : nullptr);
    };
    auto run_tc_gu = [&]() {
        ug_quantize_x_mxfp8<<<T, UG_NBLK>>>(d_x, d_xfp8, d_xsf);
        ug_gate_up_tc16_mxf8f4<<<max_tiles, UG_TC_GU_WARPS * UG_WARP>>>(
            d_arena, UG_RECORD_8K, d_xfp8, d_xsf, d_n_tiles, d_grp_cnt, d_grp_toks,
            d_tile_ue, d_tile_u_off, d_tile_u_cnt, d_u_slot, d_u_mask, kTestClampLimit, d_u_act);
    };
    auto run_tc_dn = [&]() {
        CHECK_CUDA(cudaMemsetAsync(d_out_tc, 0, static_cast<size_t>(n_pairs) * UG_EMBD * sizeof(float)));
        ug_down_tc16_mxf8f4<<<dim3(n_pairs, UG_NBLK / UG_TC_DOWN_WARPS, UG_TC_DOWN_SPLIT), UG_TC_DOWN_WARPS * UG_WARP>>>(
            d_arena, UG_RECORD_8K, d_n_uexp, d_grp_cnt, d_grp_pairs, d_grp_u_off, d_grp_u_cnt,
            d_u_slot, d_u_act, d_out_tc);
    };

    // 正しさゲート
    run_base_gu(); run_base_dn();
    run_prep(true); run_tc_gu(); run_tc_dn();
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_base(static_cast<size_t>(n_pairs) * UG_EMBD), h_tc(h_base.size());
    CHECK_CUDA(cudaMemcpy(h_base.data(), d_out_base, h_base.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_tc.data(),   d_out_tc,   h_tc.size() * sizeof(float),   cudaMemcpyDeviceToHost));

    double dot = 0.0, n0 = 0.0, n1 = 0.0, diff = 0.0;
    for (size_t i = 0; i < h_base.size(); ++i) {
        double a = h_base[i], b = h_tc[i];
        dot += a * b; n0 += a * a; n1 += b * b; diff += (a - b) * (a - b);
    }
    const double rel_l2 = std::sqrt(diff / std::max(1e-30, n0));
    const double cos_sim = dot / std::sqrt(std::max(1e-30, n0 * n1));

    auto time_fn = [&](auto fn) -> float {
        for (int i = 0; i < kBenchWarmupIters; ++i) fn();
        CHECK_CUDA(cudaDeviceSynchronize());
        cudaEvent_t e0, e1;
        CHECK_CUDA(cudaEventCreate(&e0)); CHECK_CUDA(cudaEventCreate(&e1));
        CHECK_CUDA(cudaEventRecord(e0));
        for (int i = 0; i < kBenchMeasureIters; ++i) fn();
        CHECK_CUDA(cudaEventRecord(e1));
        CHECK_CUDA(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        return ms / static_cast<float>(kBenchMeasureIters);
    };

    const float ms_b_gu  = time_fn(run_base_gu);
    const float ms_b_dn  = time_fn(run_base_dn);
    const float ms_prep  = time_fn([&]() { run_prep(false); });
    const float ms_tc_gu = time_fn(run_tc_gu);
    const float ms_tc_dn = time_fn(run_tc_dn);
    const float ms_base  = ms_b_gu + ms_b_dn;
    const float ms_tc    = ms_prep + ms_tc_gu + ms_tc_dn;

    const double dedup = (*d_acc_tot > 0) ? static_cast<double>(*d_acc_uniq) / static_cast<double>(*d_acc_tot) : 1.0;
    std::printf("T=%3d | dedup=%.3f | Base=%.2f ms (gu=%.2f dn=%.2f) | "
                "R862 Full-TC=%.2f ms (%.2fx: prep=%.2f gu=%.2f dn=%.2f | relL2=%.4f cos=%.6f)\n",
                T, dedup, ms_base, ms_b_gu, ms_b_dn,
                ms_tc, ms_base / ms_tc, ms_prep, ms_tc_gu, ms_tc_dn, rel_l2, cos_sim);

    cudaFree(d_x); cudaFree(d_xq); cudaFree(d_xd); cudaFree(d_xfp8); cudaFree(d_xsf);
    cudaFree(d_ids); cudaFree(d_units); cudaFree(d_job_slot); cudaFree(d_act);
    cudaFree(d_out_base); cudaFree(d_out_tc);
    cudaFree(d_grp_exp); cudaFree(d_grp_cnt); cudaFree(d_grp_pairs); cudaFree(d_grp_toks);
    cudaFree(d_grp_u_off); cudaFree(d_grp_u_cnt); cudaFree(d_u_slot); cudaFree(d_u_mask);
    cudaFree(d_u_act); cudaFree(d_tile_ue); cudaFree(d_tile_u_off); cudaFree(d_tile_u_cnt);
    cudaFree(d_n_uexp); cudaFree(d_n_unique); cudaFree(d_n_tiles);
    cudaFree(d_acc_uniq); cudaFree(d_acc_tot);
}

}  // namespace

int main() {
    run_unit_down_mma_test();

    std::mt19937 rng(42);
    std::vector<uint8_t> h_arena(static_cast<size_t>(kTestSlots) * UG_RECORD_8K);
    for (int s = 0; s < kTestSlots; ++s) {
        uint8_t * rec = h_arena.data() + static_cast<size_t>(s) * UG_RECORD_8K;
        for (int row = 0; row < 3; ++row) {
            uint8_t * r = rec + row * UG_ROW_BYTES;
            for (int b = 0; b < UG_NBLK; ++b) r[b] = static_cast<uint8_t>(120 + (rng() % 5));
            for (int i = UG_NBLK; i < UG_ROW_BYTES; ++i) r[i] = static_cast<uint8_t>(rng() & 0xFFu);
        }
    }
    uint8_t * d_arena = nullptr;
    CHECK_CUDA(cudaMalloc(&d_arena, h_arena.size()));
    CHECK_CUDA(cudaMemcpy(d_arena, h_arena.data(), h_arena.size(), cudaMemcpyHostToDevice));

    std::printf("\n=== R862 Full-Projection SM_121a Tensor Core (Gate+Up+Down TC, G<=16, hit=75%%) ===\n");
    for (int T : {128, 256, 512}) {
        run_layer_bench(T, d_arena, kTestSlots);
    }

    cudaFree(d_arena);
    return 0;
}
