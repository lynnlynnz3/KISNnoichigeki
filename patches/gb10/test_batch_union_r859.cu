// ============================================================================
// R859 スタンドアロン CUDA 単体テスト：Batch-Union 重複排除カーネルの数値等価性＆速度検証
// ============================================================================
// このファイルの責務：
//   - unit_gpu_r859.cu の Batch-Union パス（ug_build_expert_groups -> ug_union_pass0_prepare
//     -> ug_gate_up_union -> ug_down_mxfp4_union）と、従来の R845 パス（ug_gate_up -> ug_down_mxfp4）
//     を同一入力（T=2, 3, 4, 5; k=6; m=768; 現実的なエキスパート重複率および極端ケース）で実行し、
//     出力テンソル [UG_EMBD, k, T] の最大絶対誤差・相対誤差が許容範囲内であることを検証する。
//   - 正しさテスト通過後に、1層あたりのカーネル実行時間（us）を比較計測する。
//
// 扱わないこと：
//   - NVMe SSD I/O や全層モデル推論（本テストは純粋な GPU カーネル正しさ＆帯域検証専用）。
//   - テスト専用仮定：ランダム生成した 8 KB MXFP4 レコードと擬似ルーティング表を使用する。
// ============================================================================
#include <cuda_runtime.h>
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

// unit_gpu_r859.cu と同一の定数・カーネル定義
static constexpr int     UG_EMBD                    = 5120;
static constexpr int     UG_FF                      = 2304;
static constexpr int     UG_BLOCK                   = 32;
static constexpr int     UG_BLOCK_BYTES             = 17;
static constexpr int     UG_NBLK                    = UG_EMBD / UG_BLOCK;
static constexpr int     UG_ROW_BYTES               = UG_NBLK * UG_BLOCK_BYTES;
static constexpr int     UG_DOWN_OFF                = 2 * UG_ROW_BYTES;
static constexpr int     UG_RECORD_8K               = 8192;
static constexpr int     UG_WARP                    = 32;
static constexpr int     UG_GU_WARPS                = 8;
static constexpr int     UG_DOWN_FP4_THREADS        = 128;
static constexpr int     UG_DOWN_FP4_BLOCKS_PER_CTA = 32;
static constexpr int     UG_DOWN_SPLIT              = 8;
static constexpr int     UG_SCORE_THREADS           = 256;
static constexpr int     UG_UNION_MAX_GROUP         = 4;
static constexpr float   UG_KV_HALF                 = 0.5f;
static constexpr float   UG_INT8_MAX                = 127.0f;
static constexpr uint32_t UG_KV0 = 0x03020100u, UG_KV1 = 0x0C080604u, UG_KV2 = 0xFDFEFF00u, UG_KV3 = 0xF4F8FAFCu;

// テストシナリオ定数
static constexpr int   kTestK                 = 6;
static constexpr int   kTestM                 = 768;
static constexpr int   kTestSlots             = 16384;
static constexpr float kTestClampLimit        = 7.0f;
static constexpr float kMaxAllowedRelErr      = 1e-4f;
static constexpr int   kBenchWarmupIters      = 10;
static constexpr int   kBenchMeasureIters     = 60;

__device__ __forceinline__ float ug_e8m0(uint8_t e) { return __uint_as_float((uint32_t) e << 23); }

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
    return make_int2((int) __byte_perm(tmp[0], tmp[1], 0x6420), (int) __byte_perm(tmp[0], tmp[1], 0x7531));
}

__device__ __forceinline__ float2 ug_mxfp4_dot2(const uint8_t * rec, const int8_t * xq, const float * xd, int lane) {
    float ag = 0.0f, au = 0.0f;
    const uint8_t * up = rec + UG_ROW_BYTES;
    for (int b = lane; b < UG_NBLK; b += UG_WARP) {
        const uint4 qg = *(const uint4 *) (rec + UG_NBLK + b * (UG_BLOCK / 2));
        const uint4 qu = *(const uint4 *) (up + UG_NBLK + b * (UG_BLOCK / 2));
        const uint32_t wg[4] = { qg.x, qg.y, qg.z, qg.w }, wu[4] = { qu.x, qu.y, qu.z, qu.w };
        const int * xb = (const int *) (xq + b * UG_BLOCK);
        int sg = 0, su = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int2 vg = ug_fp4_lookup(wg[i]), vu = ug_fp4_lookup(wu[i]);
            const int x0 = xb[i], x1 = xb[i + UG_BLOCK / 8];
            sg = __dp4a(vg.x, x0, sg); sg = __dp4a(vg.y, x1, sg);
            su = __dp4a(vu.x, x0, su); su = __dp4a(vu.y, x1, su);
        }
        const float d = UG_KV_HALF * xd[b];
        ag += ug_e8m0(rec[b]) * d * (float) sg;
        au += ug_e8m0(up[b]) * d * (float) su;
    }
    for (int o = UG_WARP / 2; o > 0; o /= 2) {
        ag += __shfl_xor_sync(0xffffffff, ag, o);
        au += __shfl_xor_sync(0xffffffff, au, o);
    }
    return make_float2(ag, au);
}

__global__ void ug_quantize_x(const float * x, int8_t * xq, float * xd) {
    const int t = blockIdx.x, b = threadIdx.x;
    if (b >= UG_NBLK) return;
    const float * v = x + (int64_t) t * UG_EMBD + b * UG_BLOCK;
    float amax = 0.0f;
    for (int i = 0; i < UG_BLOCK; ++i) amax = fmaxf(amax, fabsf(v[i]));
    const float d = amax / UG_INT8_MAX, id = d > 0.0f ? 1.0f / d : 0.0f;
    for (int i = 0; i < UG_BLOCK; ++i) xq[(int64_t) t * UG_EMBD + b * UG_BLOCK + i] = (int8_t) lrintf(v[i] * id);
    xd[t * UG_NBLK + b] = d;
}

__global__ void ug_gate_up(const uint8_t * arena, int64_t slot_bytes, const int8_t * xq, const float * xd, int k, int m,
                           const int32_t * job_slot, int n_jobs, float limit, float * act) {
    __shared__ int8_t xqs[UG_EMBD];
    __shared__ float xds[UG_NBLK];
    const int j0 = blockIdx.x * UG_GU_WARPS, j = j0 + threadIdx.x / UG_WARP, lane = threadIdx.x % UG_WARP;
    if (j0 >= n_jobs) return;
    const int t0 = j0 / m / k;
    for (int i = threadIdx.x; i < UG_EMBD / 4; i += blockDim.x) ((int *) xqs)[i] = ((const int *) (xq + (int64_t) t0 * UG_EMBD))[i];
    for (int i = threadIdx.x; i < UG_NBLK; i += blockDim.x) xds[i] = xd[t0 * UG_NBLK + i];
    __syncthreads();
    if (j >= n_jobs) return;
    const int32_t s = job_slot[j];
    if (s < 0) { if (lane == 0) act[j] = 0.0f; return; }
    const int t = j / m / k;
    const int8_t * xt = t == t0 ? xqs : xq + (int64_t) t * UG_EMBD;
    const float * dt = t == t0 ? xds : xd + t * UG_NBLK;
    const float2 gu = ug_mxfp4_dot2(arena + (int64_t) s * slot_bytes, xt, dt, lane);
    const float g = gu.x, u = gu.y;
    if (lane == 0) {
        const float gg = fminf(g, limit), uu = fmaxf(-limit, fminf(u, limit));
        act[j] = gg / (1.0f + __expf(-gg)) * uu;
    }
}

__global__ void ug_down_mxfp4(const uint8_t * arena, int64_t slot_bytes, int m, const int32_t * job_slot, const float * act, float * out) {
    const int p = blockIdx.x;
    const int b = blockIdx.y * UG_DOWN_FP4_BLOCKS_PER_CTA + (threadIdx.x >> 2);
    const int g = threadIdx.x & 3;
    const int per = (m + UG_DOWN_SPLIT - 1) / UG_DOWN_SPLIT, i0 = blockIdx.z * per, i1 = min(m, i0 + per);
    float acc_lo[4] = {};
    float acc_hi[4] = {};
    const int q_off = UG_DOWN_OFF + UG_NBLK + b * (UG_BLOCK / 2) + g * 4;
    for (int j = p * m + i0; j < p * m + i1; ++j) {
        const int32_t s = job_slot[j];
        if (s < 0) continue;
        const uint8_t * rec = arena + (int64_t) s * slot_bytes;
        const float a = act[j] * UG_KV_HALF * ug_e8m0(rec[UG_DOWN_OFF + b]);
        const uint32_t q4 = *(const uint32_t *) (rec + q_off);
        const int2 v = ug_fp4_lookup(q4);
        acc_lo[0] += a * (float) (int8_t) (v.x);
        acc_lo[1] += a * (float) (int8_t) (v.x >> 8);
        acc_lo[2] += a * (float) (int8_t) (v.x >> 16);
        acc_lo[3] += a * (float) (int8_t) (v.x >> 24);
        acc_hi[0] += a * (float) (int8_t) (v.y);
        acc_hi[1] += a * (float) (int8_t) (v.y >> 8);
        acc_hi[2] += a * (float) (int8_t) (v.y >> 16);
        acc_hi[3] += a * (float) (int8_t) (v.y >> 24);
    }
    const int64_t base_lo = (int64_t) p * UG_EMBD + b * UG_BLOCK + g * 4;
    const int64_t base_hi = base_lo + (UG_BLOCK / 2);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        atomicAdd(&out[base_lo + q], acc_lo[q]);
        atomicAdd(&out[base_hi + q], acc_hi[q]);
    }
}

__global__ void ug_build_expert_groups(const int32_t * ids, int n_pairs, int k,
                                       int32_t * grp_exp, int32_t * grp_cnt,
                                       int32_t * grp_pairs, int32_t * grp_toks,
                                       int32_t * d_n_uexp, int32_t * d_n_unique) {
    if (threadIdx.x != 0) return;
    int n_u = 0;
    for (int p = 0; p < n_pairs; ++p) {
        const int32_t e = ids[p];
        if (e < 0) continue;
        int found = -1;
        for (int g = 0; g < n_u; ++g) {
            if (grp_exp[g] == e && grp_cnt[g] < UG_UNION_MAX_GROUP) { found = g; break; }
        }
        if (found < 0) {
            found = n_u++;
            grp_exp[found] = e;
            grp_cnt[found] = 0;
        }
        const int c = grp_cnt[found]++;
        grp_pairs[found * UG_UNION_MAX_GROUP + c] = p;
        grp_toks[found * UG_UNION_MAX_GROUP + c]  = p / k;
    }
    *d_n_uexp   = n_u;
    *d_n_unique = 0;
}

__global__ void ug_union_pass0_prepare(const int32_t * d_n_uexp,
                                       const int32_t * grp_cnt, const int32_t * grp_pairs,
                                       int m, const int32_t * units, const int32_t * job_slot,
                                       int32_t * d_n_unique,
                                       int32_t * grp_u_off, int32_t * grp_u_cnt,
                                       int32_t * u_slot, uint8_t * u_mask, uint16_t * u_group) {
    const int ue = blockIdx.x;
    if (ue >= *d_n_uexp) return;
    __shared__ uint32_t smem_mask[UG_FF];
    __shared__ int32_t  smem_slot[UG_FF];
    __shared__ uint16_t smem_active_u[UG_FF];
    __shared__ int32_t  smem_pos, smem_base;
    const int tid = threadIdx.x;
    for (int u = tid; u < UG_FF; u += blockDim.x) smem_mask[u] = 0u;
    if (tid == 0) smem_pos = 0;
    __syncthreads();
    const int cnt = grp_cnt[ue];
    for (int c = 0; c < cnt; ++c) {
        const int p = grp_pairs[ue * UG_UNION_MAX_GROUP + c];
        const uint32_t bit = 1u << c;
        for (int i = tid; i < m; i += blockDim.x) {
            const int j = p * m + i;
            const int32_t sl = job_slot[j];
            if (sl >= 0) {
                const int32_t u = units[j];
                if (u >= 0 && u < UG_FF) { atomicOr(&smem_mask[u], bit); smem_slot[u] = sl; }
            }
        }
    }
    __syncthreads();
    for (int u = tid; u < UG_FF; u += blockDim.x) {
        if (smem_mask[u] != 0u) smem_active_u[atomicAdd(&smem_pos, 1)] = (uint16_t) u;
    }
    __syncthreads();
    if (tid == 0) {
        const int n_act = smem_pos;
        smem_base = (n_act > 0) ? atomicAdd(d_n_unique, n_act) : 0;
        grp_u_off[ue] = smem_base;
        grp_u_cnt[ue] = n_act;
    }
    __syncthreads();
    for (int li = tid; li < smem_pos; li += blockDim.x) {
        const int u = (int) smem_active_u[li];
        const int idx = smem_base + li;
        u_slot[idx]  = smem_slot[u];
        u_mask[idx]  = (uint8_t) smem_mask[u];
        u_group[idx] = (uint16_t) ue;
    }
}

__global__ void ug_gate_up_union(const uint8_t * arena, int64_t slot_bytes,
                                 const int8_t * xq, const float * xd, int T,
                                 const int32_t * d_n_unique,
                                 const int32_t * grp_toks,
                                 const int32_t * u_slot, const uint8_t * u_mask, const uint16_t * u_group,
                                 float limit, float * u_act) {
    const int n_unique = *d_n_unique;
    const int idx0 = blockIdx.x * UG_GU_WARPS;
    if (idx0 >= n_unique) return;
    extern __shared__ uint8_t smem[];
    int8_t * xqs = reinterpret_cast<int8_t *>(smem);
    float  * xds = reinterpret_cast<float *>(smem + (size_t) T * UG_EMBD);
    for (int i = threadIdx.x; i < (T * UG_EMBD) / 4; i += blockDim.x)
        reinterpret_cast<int *>(xqs)[i] = reinterpret_cast<const int *>(xq)[i];
    for (int i = threadIdx.x; i < T * UG_NBLK; i += blockDim.x) xds[i] = xd[i];
    __syncthreads();
    const int idx = idx0 + threadIdx.x / UG_WARP, lane = threadIdx.x % UG_WARP;
    if (idx >= n_unique) return;
    const int32_t s = u_slot[idx];
    const uint32_t mask = (uint32_t) u_mask[idx];
    const int ue = (int) u_group[idx];
    if (s < 0 || mask == 0u) return;
    int toks[UG_UNION_MAX_GROUP];
#pragma unroll
    for (int c = 0; c < UG_UNION_MAX_GROUP; ++c) toks[c] = (mask & (1u << c)) ? grp_toks[ue * UG_UNION_MAX_GROUP + c] : 0;
    float ag[UG_UNION_MAX_GROUP] = {}, au[UG_UNION_MAX_GROUP] = {};
    const uint8_t * rec = arena + (int64_t) s * slot_bytes;
    const uint8_t * up  = rec + UG_ROW_BYTES;
    for (int b = lane; b < UG_NBLK; b += UG_WARP) {
        const uint4 qg = *(const uint4 *) (rec + UG_NBLK + b * (UG_BLOCK / 2));
        const uint4 qu = *(const uint4 *) (up + UG_NBLK + b * (UG_BLOCK / 2));
        const uint32_t wg[4] = { qg.x, qg.y, qg.z, qg.w }, wu[4] = { qu.x, qu.y, qu.z, qu.w };
        const float eg = ug_e8m0(rec[b]) * UG_KV_HALF, eu = ug_e8m0(up[b]) * UG_KV_HALF;
        int sg[UG_UNION_MAX_GROUP] = {}, su[UG_UNION_MAX_GROUP] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int2 vg = ug_fp4_lookup(wg[i]), vu = ug_fp4_lookup(wu[i]);
#pragma unroll
            for (int c = 0; c < UG_UNION_MAX_GROUP; ++c) {
                if (mask & (1u << c)) {
                    const int * xb = reinterpret_cast<const int *>(xqs + (int64_t) toks[c] * UG_EMBD + b * UG_BLOCK);
                    sg[c] = __dp4a(vg.x, xb[i], sg[c]);
                    sg[c] = __dp4a(vg.y, xb[i + UG_BLOCK / 8], sg[c]);
                    su[c] = __dp4a(vu.x, xb[i], su[c]);
                    su[c] = __dp4a(vu.y, xb[i + UG_BLOCK / 8], su[c]);
                }
            }
        }
#pragma unroll
        for (int c = 0; c < UG_UNION_MAX_GROUP; ++c) {
            if (mask & (1u << c)) {
                const float xd_val = xds[toks[c] * UG_NBLK + b];
                ag[c] += eg * xd_val * (float) sg[c];
                au[c] += eu * xd_val * (float) su[c];
            }
        }
    }
#pragma unroll
    for (int c = 0; c < UG_UNION_MAX_GROUP; ++c) {
        if (mask & (1u << c)) {
            float g = ag[c], u = au[c];
            for (int o = UG_WARP / 2; o > 0; o /= 2) {
                g += __shfl_xor_sync(0xffffffff, g, o);
                u += __shfl_xor_sync(0xffffffff, u, o);
            }
            if (lane == 0) {
                const float gg = fminf(g, limit), uu = fmaxf(-limit, fminf(u, limit));
                u_act[(int64_t) idx * UG_UNION_MAX_GROUP + c] = gg / (1.0f + __expf(-gg)) * uu;
            }
        }
    }
}

__global__ void ug_down_mxfp4_union(const uint8_t * arena, int64_t slot_bytes,
                                    const int32_t * d_n_uexp,
                                    const int32_t * grp_cnt, const int32_t * grp_pairs,
                                    const int32_t * grp_u_off, const int32_t * grp_u_cnt,
                                    const int32_t * u_slot, const uint8_t * u_mask,
                                    const float * u_act, float * out) {
    const int ue = blockIdx.x;
    if (ue >= *d_n_uexp) return;
    const int u_off = grp_u_off[ue], u_cnt = grp_u_cnt[ue];
    const int per = (u_cnt + UG_DOWN_SPLIT - 1) / UG_DOWN_SPLIT;
    const int i0 = blockIdx.z * per, i1 = min(u_cnt, i0 + per);
    if (i0 >= i1) return;
    const int b = blockIdx.y * UG_DOWN_FP4_BLOCKS_PER_CTA + (threadIdx.x >> 2);
    const int g = threadIdx.x & 3;
    const int q_off = UG_DOWN_OFF + UG_NBLK + b * (UG_BLOCK / 2) + g * 4;
    float acc_lo[UG_UNION_MAX_GROUP][4] = {}, acc_hi[UG_UNION_MAX_GROUP][4] = {};
    for (int li = i0; li < i1; ++li) {
        const int idx = u_off + li;
        const uint32_t mask = (uint32_t) u_mask[idx];
        const uint8_t * rec = arena + (int64_t) u_slot[idx] * slot_bytes;
        const float sc = UG_KV_HALF * ug_e8m0(rec[UG_DOWN_OFF + b]);
        const int2 v = ug_fp4_lookup(*(const uint32_t *) (rec + q_off));
        const float w_lo0 = (float) (int8_t) (v.x),       w_lo1 = (float) (int8_t) (v.x >> 8);
        const float w_lo2 = (float) (int8_t) (v.x >> 16), w_lo3 = (float) (int8_t) (v.x >> 24);
        const float w_hi0 = (float) (int8_t) (v.y),       w_hi1 = (float) (int8_t) (v.y >> 8);
        const float w_hi2 = (float) (int8_t) (v.y >> 16), w_hi3 = (float) (int8_t) (v.y >> 24);
#pragma unroll
        for (int c = 0; c < UG_UNION_MAX_GROUP; ++c) {
            if (mask & (1u << c)) {
                const float a = u_act[(int64_t) idx * UG_UNION_MAX_GROUP + c] * sc;
                acc_lo[c][0] += a * w_lo0; acc_lo[c][1] += a * w_lo1;
                acc_lo[c][2] += a * w_lo2; acc_lo[c][3] += a * w_lo3;
                acc_hi[c][0] += a * w_hi0; acc_hi[c][1] += a * w_hi1;
                acc_hi[c][2] += a * w_hi2; acc_hi[c][3] += a * w_hi3;
            }
        }
    }
    const int cnt = grp_cnt[ue];
    for (int c = 0; c < cnt; ++c) {
        const int p = grp_pairs[ue * UG_UNION_MAX_GROUP + c];
        const int64_t base_lo = (int64_t) p * UG_EMBD + b * UG_BLOCK + g * 4;
        const int64_t base_hi = base_lo + (UG_BLOCK / 2);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            atomicAdd(&out[base_lo + q], acc_lo[c][q]);
            atomicAdd(&out[base_hi + q], acc_hi[c][q]);
        }
    }
}

static void run_case(const char * name, int T, int shared_experts, double hit_prob,
                     const uint8_t * d_arena, std::mt19937 & rng) {
    const int n_pairs = T * kTestK;
    const int n_jobs  = n_pairs * kTestM;

    // 現実的な連続トークンのエキスパート重複を合成する
    std::vector<int32_t> h_ids(n_pairs);
    for (int t = 0; t < T; ++t) {
        for (int s = 0; s < kTestK; ++s) {
            h_ids[t * kTestK + s] = (s < shared_experts) ? s : (10 + t * kTestK + s);
        }
    }

    // 同一 (expert, unit) は同一 arena スロットを引く不変条件を満たす合成テーブル
    std::vector<int32_t> h_units(n_jobs), h_job_slot(n_jobs);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    int total_hits = 0;
    for (int p = 0; p < n_pairs; ++p) {
        const int e = h_ids[p];
        const int u_shift = (p / kTestK) * 128; // トークン間でホット領域が一部重なる
        for (int i = 0; i < kTestM; ++i) {
            const int u = (i + u_shift) % UG_FF;
            h_units[p * kTestM + i] = u;
            // (e, u) 決定的にスロットを決定し、キャッシュヒット率を模擬
            const int32_t sl = ((e * 131 + u) % kTestSlots);
            const bool is_hit = (((e * 17 + u * 31) % 1000) < (int) (hit_prob * 1000.0));
            h_job_slot[p * kTestM + i] = is_hit ? sl : -1;
            if (is_hit) ++total_hits;
        }
    }

    std::vector<float> h_x((size_t) T * UG_EMBD);
    std::normal_distribution<float> norm(0.0f, 0.25f);
    for (auto & v : h_x) v = norm(rng);

    float * d_x = nullptr, * d_xd = nullptr, * d_act = nullptr, * d_out_ref = nullptr, * d_out_uni = nullptr;
    int8_t * d_xq = nullptr;
    int32_t * d_ids = nullptr, * d_units = nullptr, * d_job_slot = nullptr;
    int32_t * d_n_uexp = nullptr, * d_n_unique = nullptr;
    int32_t * d_grp_exp = nullptr, * d_grp_cnt = nullptr, * d_grp_pairs = nullptr, * d_grp_toks = nullptr;
    int32_t * d_grp_u_off = nullptr, * d_grp_u_cnt = nullptr, * d_u_slot = nullptr;
    uint8_t * d_u_mask = nullptr;
    uint16_t * d_u_group = nullptr;
    float * d_u_act = nullptr;

    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_xq, (size_t) T * UG_EMBD));
    CHECK_CUDA(cudaMalloc(&d_xd, (size_t) T * UG_NBLK * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ids, n_pairs * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_units, n_jobs * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_job_slot, n_jobs * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_act, n_jobs * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_ref, (size_t) n_pairs * UG_EMBD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_uni, (size_t) n_pairs * UG_EMBD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_n_uexp, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_n_unique, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_grp_exp, n_pairs * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_grp_cnt, n_pairs * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_grp_pairs, n_pairs * UG_UNION_MAX_GROUP * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_grp_toks, n_pairs * UG_UNION_MAX_GROUP * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_grp_u_off, n_pairs * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_grp_u_cnt, n_pairs * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_u_slot, n_jobs * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_u_mask, n_jobs * sizeof(uint8_t)));
    CHECK_CUDA(cudaMalloc(&d_u_group, n_jobs * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_u_act, (size_t) n_jobs * UG_UNION_MAX_GROUP * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ids, h_ids.data(), n_pairs * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_units, h_units.data(), n_jobs * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_job_slot, h_job_slot.data(), n_jobs * sizeof(int32_t), cudaMemcpyHostToDevice));
    ug_quantize_x<<<T, UG_NBLK>>>(d_x, d_xq, d_xd);

    // 1. 従来パス（基準）
    CHECK_CUDA(cudaMemset(d_out_ref, 0, (size_t) n_pairs * UG_EMBD * sizeof(float)));
    ug_gate_up<<<(n_jobs + UG_GU_WARPS - 1) / UG_GU_WARPS, UG_GU_WARPS * UG_WARP>>>(
        d_arena, UG_RECORD_8K, d_xq, d_xd, kTestK, kTestM, d_job_slot, n_jobs, kTestClampLimit, d_act);
    ug_down_mxfp4<<<dim3(n_pairs, UG_NBLK / UG_DOWN_FP4_BLOCKS_PER_CTA, UG_DOWN_SPLIT), UG_DOWN_FP4_THREADS>>>(
        d_arena, UG_RECORD_8K, kTestM, d_job_slot, d_act, d_out_ref);

    // 2. R859 Batch-Union パス
    const size_t smem_bytes = (size_t) T * (UG_EMBD + UG_NBLK * sizeof(float));
    CHECK_CUDA(cudaMemset(d_out_uni, 0, (size_t) n_pairs * UG_EMBD * sizeof(float)));
    ug_build_expert_groups<<<1, UG_WARP>>>(d_ids, n_pairs, kTestK, d_grp_exp, d_grp_cnt, d_grp_pairs, d_grp_toks, d_n_uexp, d_n_unique);
    ug_union_pass0_prepare<<<n_pairs, UG_SCORE_THREADS>>>(d_n_uexp, d_grp_cnt, d_grp_pairs, kTestM, d_units, d_job_slot,
                                                          d_n_unique, d_grp_u_off, d_grp_u_cnt, d_u_slot, d_u_mask, d_u_group);
    ug_gate_up_union<<<(n_jobs + UG_GU_WARPS - 1) / UG_GU_WARPS, UG_GU_WARPS * UG_WARP, smem_bytes>>>(
        d_arena, UG_RECORD_8K, d_xq, d_xd, T, d_n_unique, d_grp_toks, d_u_slot, d_u_mask, d_u_group, kTestClampLimit, d_u_act);
    ug_down_mxfp4_union<<<dim3(n_pairs, UG_NBLK / UG_DOWN_FP4_BLOCKS_PER_CTA, UG_DOWN_SPLIT), UG_DOWN_FP4_THREADS>>>(
        d_arena, UG_RECORD_8K, d_n_uexp, d_grp_cnt, d_grp_pairs, d_grp_u_off, d_grp_u_cnt, d_u_slot, d_u_mask, d_u_act, d_out_uni);
    CHECK_CUDA(cudaDeviceSynchronize());

    int32_t h_uexp = 0, h_unique = 0;
    CHECK_CUDA(cudaMemcpy(&h_uexp, d_n_uexp, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&h_unique, d_n_unique, sizeof(int32_t), cudaMemcpyDeviceToHost));

    std::vector<float> out_ref((size_t) n_pairs * UG_EMBD), out_uni((size_t) n_pairs * UG_EMBD);
    CHECK_CUDA(cudaMemcpy(out_ref.data(), d_out_ref, out_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(out_uni.data(), d_out_uni, out_uni.size() * sizeof(float), cudaMemcpyDeviceToHost));

    double max_abs = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < out_ref.size(); ++i) {
        const double d = std::fabs((double) out_ref[i] - (double) out_uni[i]);
        if (d > max_abs) max_abs = d;
        const double r = std::fabs((double) out_ref[i]);
        if (r > max_ref) max_ref = r;
    }
    const double rel_err = max_ref > 0.0 ? max_abs / max_ref : max_abs;

    // 3. マイクロベンチ（正しさ確認後）
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    for (int i = 0; i < kBenchWarmupIters; ++i) {
        ug_gate_up<<<(n_jobs + UG_GU_WARPS - 1) / UG_GU_WARPS, UG_GU_WARPS * UG_WARP>>>(
            d_arena, UG_RECORD_8K, d_xq, d_xd, kTestK, kTestM, d_job_slot, n_jobs, kTestClampLimit, d_act);
        ug_down_mxfp4<<<dim3(n_pairs, UG_NBLK / UG_DOWN_FP4_BLOCKS_PER_CTA, UG_DOWN_SPLIT), UG_DOWN_FP4_THREADS>>>(
            d_arena, UG_RECORD_8K, kTestM, d_job_slot, d_act, d_out_ref);
    }
    CHECK_CUDA(cudaEventRecord(ev0));
    for (int i = 0; i < kBenchMeasureIters; ++i) {
        ug_gate_up<<<(n_jobs + UG_GU_WARPS - 1) / UG_GU_WARPS, UG_GU_WARPS * UG_WARP>>>(
            d_arena, UG_RECORD_8K, d_xq, d_xd, kTestK, kTestM, d_job_slot, n_jobs, kTestClampLimit, d_act);
        ug_down_mxfp4<<<dim3(n_pairs, UG_NBLK / UG_DOWN_FP4_BLOCKS_PER_CTA, UG_DOWN_SPLIT), UG_DOWN_FP4_THREADS>>>(
            d_arena, UG_RECORD_8K, kTestM, d_job_slot, d_act, d_out_ref);
    }
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms_ref = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_ref, ev0, ev1));

    for (int i = 0; i < kBenchWarmupIters; ++i) {
        ug_build_expert_groups<<<1, UG_WARP>>>(d_ids, n_pairs, kTestK, d_grp_exp, d_grp_cnt, d_grp_pairs, d_grp_toks, d_n_uexp, d_n_unique);
        ug_union_pass0_prepare<<<n_pairs, UG_SCORE_THREADS>>>(d_n_uexp, d_grp_cnt, d_grp_pairs, kTestM, d_units, d_job_slot,
                                                              d_n_unique, d_grp_u_off, d_grp_u_cnt, d_u_slot, d_u_mask, d_u_group);
        ug_gate_up_union<<<(n_jobs + UG_GU_WARPS - 1) / UG_GU_WARPS, UG_GU_WARPS * UG_WARP, smem_bytes>>>(
            d_arena, UG_RECORD_8K, d_xq, d_xd, T, d_n_unique, d_grp_toks, d_u_slot, d_u_mask, d_u_group, kTestClampLimit, d_u_act);
        ug_down_mxfp4_union<<<dim3(n_pairs, UG_NBLK / UG_DOWN_FP4_BLOCKS_PER_CTA, UG_DOWN_SPLIT), UG_DOWN_FP4_THREADS>>>(
            d_arena, UG_RECORD_8K, d_n_uexp, d_grp_cnt, d_grp_pairs, d_grp_u_off, d_grp_u_cnt, d_u_slot, d_u_mask, d_u_act, d_out_uni);
    }
    CHECK_CUDA(cudaEventRecord(ev0));
    for (int i = 0; i < kBenchMeasureIters; ++i) {
        ug_build_expert_groups<<<1, UG_WARP>>>(d_ids, n_pairs, kTestK, d_grp_exp, d_grp_cnt, d_grp_pairs, d_grp_toks, d_n_uexp, d_n_unique);
        ug_union_pass0_prepare<<<n_pairs, UG_SCORE_THREADS>>>(d_n_uexp, d_grp_cnt, d_grp_pairs, kTestM, d_units, d_job_slot,
                                                              d_n_unique, d_grp_u_off, d_grp_u_cnt, d_u_slot, d_u_mask, d_u_group);
        ug_gate_up_union<<<(n_jobs + UG_GU_WARPS - 1) / UG_GU_WARPS, UG_GU_WARPS * UG_WARP, smem_bytes>>>(
            d_arena, UG_RECORD_8K, d_xq, d_xd, T, d_n_unique, d_grp_toks, d_u_slot, d_u_mask, d_u_group, kTestClampLimit, d_u_act);
        ug_down_mxfp4_union<<<dim3(n_pairs, UG_NBLK / UG_DOWN_FP4_BLOCKS_PER_CTA, UG_DOWN_SPLIT), UG_DOWN_FP4_THREADS>>>(
            d_arena, UG_RECORD_8K, d_n_uexp, d_grp_cnt, d_grp_pairs, d_grp_u_off, d_grp_u_cnt, d_u_slot, d_u_mask, d_u_act, d_out_uni);
    }
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms_uni = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_uni, ev0, ev1));

    const double us_ref = (ms_ref * 1000.0) / kBenchMeasureIters;
    const double us_uni = (ms_uni * 1000.0) / kBenchMeasureIters;
    const double speedup = us_ref / us_uni;
    const bool pass = (rel_err <= kMaxAllowedRelErr);

    std::printf("%-24s T=%d uexp=%2d/%2d uniq=%5d/%5d (%.2f) max_abs=%.3e rel=%.3e [%s] ref=%6.1f us uni=%6.1f us (%.2fx)\n",
                name, T, h_uexp, n_pairs, h_unique, total_hits,
                total_hits > 0 ? (double) h_unique / total_hits : 1.0,
                max_abs, rel_err, pass ? "PASS" : "FAIL", us_ref, us_uni, speedup);
    if (!pass) std::exit(2);

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_x); cudaFree(d_xq); cudaFree(d_xd); cudaFree(d_ids); cudaFree(d_units); cudaFree(d_job_slot);
    cudaFree(d_act); cudaFree(d_out_ref); cudaFree(d_out_uni);
    cudaFree(d_n_uexp); cudaFree(d_n_unique); cudaFree(d_grp_exp); cudaFree(d_grp_cnt);
    cudaFree(d_grp_pairs); cudaFree(d_grp_toks); cudaFree(d_grp_u_off); cudaFree(d_grp_u_cnt);
    cudaFree(d_u_slot); cudaFree(d_u_mask); cudaFree(d_u_group); cudaFree(d_u_act);
}

int main() {
    std::mt19937 rng(20261208);
    std::vector<uint8_t> h_arena((size_t) kTestSlots * UG_RECORD_8K);
    for (int s = 0; s < kTestSlots; ++s) {
        uint8_t * rec = h_arena.data() + (size_t) s * UG_RECORD_8K;
        // 現実的な e8m0 指数（120..126 = 2^-7..2^-1）とランダム FP4 ニブル
        for (int b = 0; b < UG_NBLK; ++b) {
            rec[b]                = (uint8_t) (120 + (rng() % 6));
            rec[UG_ROW_BYTES + b] = (uint8_t) (120 + (rng() % 6));
            rec[UG_DOWN_OFF + b]  = (uint8_t) (120 + (rng() % 6));
        }
        for (int i = UG_NBLK; i < UG_ROW_BYTES; ++i) rec[i] = (uint8_t) rng();
        for (int i = UG_ROW_BYTES + UG_NBLK; i < UG_DOWN_OFF; ++i) rec[i] = (uint8_t) rng();
        for (int i = UG_DOWN_OFF + UG_NBLK; i < UG_DOWN_OFF + UG_ROW_BYTES; ++i) rec[i] = (uint8_t) rng();
    }
    uint8_t * d_arena = nullptr;
    CHECK_CUDA(cudaMalloc(&d_arena, h_arena.size()));
    CHECK_CUDA(cudaMemcpy(d_arena, h_arena.data(), h_arena.size(), cudaMemcpyHostToDevice));

    run_case("T2_overlap_4of6", 2, 4, 0.88, d_arena, rng);
    run_case("T3_overlap_3of6", 3, 3, 0.88, d_arena, rng);
    run_case("T3_overlap_5of6", 3, 5, 0.88, d_arena, rng);
    run_case("T3_disjoint_0of6", 3, 0, 0.88, d_arena, rng);
    run_case("T4_overlap_4of6", 4, 4, 0.88, d_arena, rng);
    run_case("T5_group_split_6of6", 5, 6, 0.88, d_arena, rng);

    cudaFree(d_arena);
    std::printf("ALL R859 BATCH-UNION TESTS PASSED\n");
    return 0;
}
