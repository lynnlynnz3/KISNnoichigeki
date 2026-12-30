// ============================================================================
// sd_tieq_moe.cu
//
// 責務 (Responsibility):
//   - Blackwell sm_121a 向け GPU 主導 TIEQ-v2 SM-SVQ8-H64 (2.25 bpw) MoE エンジン実装。
//   - 0-barrier warp-shuffle FWHT64、バケット化 GPU ドアベル、間接起動 v82c<1..6>
//     HFMA2 カーネル、および重み付き合算＋逆 FWHT64（トークンあたり 1 回）を提供する。
//   - すべてのカーネルは「スタック 0 B / スピル 0 B」を維持する。
//
// ここでは扱わないこと (Out of Scope):
//   - 密行列 GEMV（sd_dense_kernels.cu）、Attention（sd_attention.cu）。
// ============================================================================
#include "sd_tieq_moe.cuh"
#include "sd_tieq_svq8_lut.cuh"
#include "sd_tieq_v3_lut.cuh"
#include "sd_early_la.cuh"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace sd_gpu {
namespace {

constexpr uint32_t kHotManifestMagic   = 0x4D544F48u;  // 'HOTM'
constexpr int      kPreloadThreads     = 16;           // 起動時並列 pread スレッド数
constexpr size_t   kPreadChunkBytes    = 4u * 1024u * 1024u;

__constant__ uint64_t kDevSvq8CbLoH2[256];
__constant__ uint64_t kDevSvq8CbHiH2[256];
bool g_svq8_cb_initialized = false;
__constant__ uint32_t kDevTieqV3LutL10[512];
bool g_tieqv3_lut_initialized = false;
constexpr int kTieqV3ActiveUint4 = kTieqV3NeuronBytes / 16;  // 2944 B / 16 B = 184 uint4

// TIEQ-v3 (L=10, k=2, r=3): 1 レーンが担当する 8 ペア (16 重み) 分の連続 31 ビットを一括抽出
// - エンコーダはステップ t (0..255) をビット位置 (255 - t) * 3 に MSB-step-first で格納。
// - レーン lane (0..31) は t = lane*8 .. lane*8+7 を担当し、最下位ビットは (31 - lane) * 24。
// - ペア p (0..7) の 10 ビット窓は (bits >> ((7 - p) * 3)) & 0x3FFu で 100% ビット一致！
__device__ __forceinline__ uint32_t tieqv3_extract_lane_31bits(
    const uint32_t* __restrict__ blk_u32, int lane) {
    const int bit_lo = (31 - lane) * 24;
    const int w  = bit_lo >> 5;
    const int sh = bit_lo & 31;
    const uint32_t lo = blk_u32[w];
    const uint32_t hi = (w + 1 < 24) ? blk_u32[w + 1] : 0u;
    return __funnelshift_r(lo, hi, sh);
}

// Sign-Folded L=10 LUT 引数 (0..1023) -> 回転空間内 FP16 ペア (__half2)
__device__ __forceinline__ __half2 tieqv3_decode_pair(
    const uint32_t* __restrict__ s_v3_lut, uint32_t win) {
    const uint32_t sgn = ((win & 0x200u) << 22) | ((win & 0x200u) << 6);
    const uint32_t raw = s_v3_lut[win & 0x1FFu] ^ sgn;
    return *reinterpret_cast<const __half2*>(&raw);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint64_t svq8_expand_sgn4_to_h4_mask(uint32_t s4) {
    return (static_cast<uint64_t>(s4 & 0xFu) * 0x1000200040008000ULL) & 0x8000800080008000ULL;
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr));
    return r;
}

constexpr int kTieqSvq8ActiveUint4 = 270;  // 4320 B (3 * 1440 B) / 16 B = 270 uint4 (100% 16B アライン!)

// ============================================================================
// 1. 0-Barrier Warp-Shuffle FWHT64 (順変換・逆変換共通、自己逆行列 H^-1 = H)
// ============================================================================
template <bool kEmitH2>
__global__ void kernel_sd_fwht64(
    const float* __restrict__ src,
    float* __restrict__ dst_f32,
    __half2* __restrict__ dst_h2,
    int n_rows, int n_embd) {

    const int n_blks_per_row = n_embd >> 6;
    const int g_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (g_warp >= n_rows * n_blks_per_row) return;
    const int lane = threadIdx.x & 31;
    const size_t base = static_cast<size_t>(g_warp) * 64u;

    float v0 = src[base + lane];
    float v1 = src[base + lane + 32];
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, s);
        const float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, s);
        v0 = (lane & s) ? (o0 - v0) : (v0 + o0);
        v1 = (lane & s) ? (o1 - v1) : (v1 + o1);
    }
    const float y0 = (v0 + v1) * kTieqSvq8InvSqrt64;
    const float y1 = (v0 - v1) * kTieqSvq8InvSqrt64;
    if (dst_f32 != nullptr) {
        dst_f32[base + lane]      = y0;
        dst_f32[base + lane + 32] = y1;
    }
    if constexpr (kEmitH2) {
        const float y0_odd = __shfl_xor_sync(0xFFFFFFFFu, y0, 1);
        const float y1_odd = __shfl_xor_sync(0xFFFFFFFFu, y1, 1);
        if ((lane & 1) == 0) {
            const size_t hbase = static_cast<size_t>(g_warp) * 32u + (lane >> 1);
            dst_h2[hbase]      = __floats2half2_rn(y0, y0_odd);
            dst_h2[hbase + 16] = __floats2half2_rn(y1, y1_odd);
        }
    }
}

// ============================================================================
// 2. GPU 内ヒットテーブル参照＋ m=1..6 バケット分割＋ゼロコピードアベル書込
//    1 block, 32 threads, 0B stack (shared memory)
// ============================================================================
__global__ void kernel_tieq_bucket_hits_misses(
    const int32_t* __restrict__ top_ids,       // [M, top_k]
    const int32_t* __restrict__ layer_slots,   // [n_experts]
    uint8_t* __restrict__ slot_ref_bit,        // [n_resident_slots] CLOCK 保護ビット
    TieqBucketedJobs* __restrict__ hit_bkt,
    TieqGpuDoorbell* __restrict__ doorbell,
    int M, int top_k, int n_experts) {

    __shared__ int32_t uniq_e[64];
    __shared__ int32_t uniq_cnt[64];
    __shared__ int32_t uniq_pairs[64][kGpuFusedMaxM];
    if (threadIdx.x != 0) return;

    int n_uniq = 0;
    const int total_pairs = M * top_k;
    for (int p = 0; p < total_pairs; ++p) {
        const int32_t e = top_ids[p];
        if (e < 0 || e >= n_experts) continue;
        int idx = -1;
        for (int u = 0; u < n_uniq; ++u) {
            if (uniq_e[u] == e) { idx = u; break; }
        }
        if (idx < 0 && n_uniq < 64) {
            idx = n_uniq++;
            uniq_e[idx]   = e;
            uniq_cnt[idx] = 0;
        }
        if (idx >= 0 && uniq_cnt[idx] < kGpuFusedMaxM) {
            uniq_pairs[idx][uniq_cnt[idx]++] = p;
        }
    }

    int bkt_cnt[kTieqSvq8MaxBucketM + 1];
#pragma unroll
    for (int m = 0; m <= kTieqSvq8MaxBucketM; ++m) bkt_cnt[m] = 0;
    int n_misses = 0;

    for (int u = 0; u < n_uniq; ++u) {
        const int32_t e   = uniq_e[u];
        const int32_t sl  = layer_slots[e];
        const int32_t cnt = uniq_cnt[u];
        if (sl >= 0) {
            if (slot_ref_bit[sl] < 3) {
                slot_ref_bit[sl] = static_cast<uint8_t>(slot_ref_bit[sl] + 1);
            }
            // cnt > kTieqSvq8MaxBucketM (例: M=7..9 で同一 expert に 7 回ヒット) は 6+残りに分割
            int off = 0;
            while (off < cnt) {
                const int bm = (cnt - off > kTieqSvq8MaxBucketM) ? kTieqSvq8MaxBucketM : (cnt - off);
                const int jidx = bkt_cnt[bm];
                if (jidx < kTieqSvq8MaxJobsPerBkt) {
                    GpuFusedExpertJob job{};
                    job.slot = sl;
                    job.m    = bm;
                    for (int ci = 0; ci < bm; ++ci) {
                        const int p = uniq_pairs[u][off + ci];
                        job.pair_idx[ci] = p;
                        job.tok_idx[ci]  = p / top_k;
                    }
                    hit_bkt->by_m[bm][jidx] = job;
                    bkt_cnt[bm] = jidx + 1;
                }
                off += bm;
            }
        } else if (n_misses < kMaxMissDoorbellExps) {
            doorbell->miss_exp_ids[n_misses]     = e;
            doorbell->miss_pair_counts[n_misses] = cnt;
            for (int ci = 0; ci < cnt; ++ci) {
                const int p = uniq_pairs[u][ci];
                doorbell->miss_pair_idx[n_misses][ci] = p;
                doorbell->miss_tok_idx[n_misses][ci]  = p / top_k;
            }
            ++n_misses;
        }
    }

#pragma unroll
    for (int m = 0; m <= kTieqSvq8MaxBucketM; ++m) {
        doorbell->n_hit_by_m[m] = bkt_cnt[m];
    }
    doorbell->n_miss_exps = n_misses;
    doorbell->n_la_misses = 0;
}

// ============================================================================
// 2B. SynapseDirect 1-hop/2-hop GPU 先読みミス収集カーネル
//     1 block, 32 threads, 0B stack (shared memory)
//     現層と同じ ev_doorbell_ でゼロ追加同期取得！
// ============================================================================
__global__ void kernel_tieq_collect_la_misses(
    const int32_t* __restrict__ la_top_ids,      // [M, la_top_k]
    const int32_t* __restrict__ tgt_layer_slots, // [n_experts]
    TieqGpuDoorbell* __restrict__ doorbell,
    int tgt_il, int M, int la_top_k, int n_experts,
    int min_votes, int max_emit) {

    __shared__ int32_t uniq_e[64];
    __shared__ int32_t uniq_cnt[64];
    if (threadIdx.x != 0) return;

    int n_uniq = 0;
    const int total = M * la_top_k;
    for (int p = 0; p < total; ++p) {
        const int32_t e = la_top_ids[p];
        if (e < 0 || e >= n_experts) continue;
        if (tgt_layer_slots[e] >= 0) continue;  // すでに常駐ヒットなので先読み不要
        int idx = -1;
        for (int u = 0; u < n_uniq; ++u) {
            if (uniq_e[u] == e) { idx = u; break; }
        }
        if (idx < 0 && n_uniq < 64) {
            idx = n_uniq++;
            uniq_e[idx]   = e;
            uniq_cnt[idx] = 1;
        } else if (idx >= 0) {
            uniq_cnt[idx] += 1;
        }
    }

    int cur_la = doorbell->n_la_misses;
    const int cap = kTieqMaxLaPerLayer * 2;
    for (int em = 0; em < max_emit && cur_la < cap; ++em) {
        int best_u = -1;
        int best_c = min_votes - 1;
        for (int u = 0; u < n_uniq; ++u) {
            if (uniq_cnt[u] > best_c) {
                best_c = uniq_cnt[u];
                best_u = u;
            }
        }
        if (best_u < 0) break;
        doorbell->la_target_layer[cur_la] = tgt_il;
        doorbell->la_exp_ids[cur_la]      = uniq_e[best_u];
        ++cur_la;
        uniq_cnt[best_u] = 0;
    }
    doorbell->n_la_misses = cur_la;
}

// ============================================================================
// 3. Blackwell sm_121a TIEQ-v2 SVQ8-H64 融合エキスパートカーネル (v82c 相当、間接起動対応)
//    - n_jobs_ptr != nullptr のとき、GPU 内の n_jobs を直接参照（CPU 同期ゼロ！）
//    - 2 ニューロン/ループ、HFMA2 Down 累積（64 ニューロンごとに FP32 flush で 6-nines 維持）
// ============================================================================
template <int kM, bool kUseAtomic, bool kHfma2Down>
__global__ void kernel_sd_svq8_expert_fused(
    const uint8_t* __restrict__ pool_base,
    size_t slot_bytes,
    int n_ff,
    int n_embd,
    float clamp_limit,
    const GpuFusedExpertJob* __restrict__ jobs,
    const int32_t* __restrict__ n_jobs_dev_ptr,  // nullable: non-null = GPU indirect count
    int n_jobs_imm,
    int ctas_per_exp,
    const __half2* __restrict__ d_x_rot_h2,
    float* __restrict__ d_out_rot) {

    const int n_jobs = (n_jobs_dev_ptr != nullptr) ? (*n_jobs_dev_ptr) : n_jobs_imm;
    const int ji = blockIdx.x;
    const int c_id = blockIdx.y;
    if (ji >= n_jobs) return;

    const int t = threadIdx.x;
    const int n_thr = n_embd >> 4;  // 5120 / 16 = 320 threads = 10 warps
    if (t >= n_thr) return;

    const int lane    = t & 31;
    const int wid     = t >> 5;
    const int n_warps = n_thr >> 5;
    const int h_blk   = t >> 2;     // 0..79 (80 H64 blocks)
    const int n_h64   = n_embd >> 6;
    const int mat_bytes = n_h64 * 18;
    const int idx_off   = n_h64 * 2;
    const int sgn_off   = n_h64 * 10;

    const GpuFusedExpertJob job = jobs[ji];
    const uint8_t* exp_base = pool_base + static_cast<size_t>(job.slot) * slot_bytes;
    const int units_per_cta = (n_ff + ctas_per_exp - 1) / ctas_per_exp;
    const int u_begin = c_id * units_per_cta;
    const int u_end   = min(n_ff, u_begin + units_per_cta);
    if (u_begin >= u_end) return;

    __shared__ uint64_t s_cb_lo[256], s_cb_hi[256];
    if (t < 256) {
        s_cb_lo[t] = kDevSvq8CbLoH2[t];
        s_cb_hi[t] = kDevSvq8CbHiH2[t];
    }
    __syncthreads();

    uint4 xh_reg[kM][2];
#pragma unroll
    for (int c = 0; c < kM; ++c) {
        const uint4* xp = reinterpret_cast<const uint4*>(
            d_x_rot_h2 + static_cast<size_t>(job.tok_idx[c]) * static_cast<size_t>(n_embd >> 1) + t * 8);
        xh_reg[c][0] = __ldg(&xp[0]);
        xh_reg[c][1] = __ldg(&xp[1]);
    }

    float   acc_f32[kHfma2Down ? 1 : kM][kHfma2Down ? 1 : 16];
    __half2 acc_h2[kHfma2Down ? kM : 1][kHfma2Down ? 8 : 1];
    if constexpr (kHfma2Down) {
#pragma unroll
        for (int c = 0; c < kM; ++c)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc_h2[c][i] = __float2half2_rn(0.0f);
    } else {
#pragma unroll
        for (int c = 0; c < kM; ++c)
#pragma unroll
            for (int i = 0; i < 16; ++i) acc_f32[c][i] = 0.0f;
    }

    __shared__ __align__(16) uint4 s_rec[2][kTieqSvq8ActiveUint4 + 2];
    __shared__ float s_wg[2][2][kM][16];
    __shared__ float s_wu[2][2][kM][16];
    __shared__ float s_act[2][2][kM];

    bool flushed_once = false;
    auto flush_h2 = [&]() {
        if constexpr (kHfma2Down) {
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                float* ob = d_out_rot + static_cast<size_t>(job.pair_idx[c]) * static_cast<size_t>(n_embd) + t * 16;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 fv = __half22float2(acc_h2[c][i]);
                    if constexpr (kUseAtomic) {
                        atomicAdd(&ob[i * 2 + 0], fv.x);
                        atomicAdd(&ob[i * 2 + 1], fv.y);
                    } else {
                        if (flushed_once) { ob[i * 2 + 0] += fv.x; ob[i * 2 + 1] += fv.y; }
                        else { ob[i * 2 + 0] = fv.x; ob[i * 2 + 1] = fv.y; }
                    }
                    acc_h2[c][i] = __float2half2_rn(0.0f);
                }
            }
            flushed_once = true;
        }
    };

    // ========================================================================
    // 100% Lossless 16B (uint4) コアレス連続バースト読込＋ソフトウェア先読みパイプライン
    // - 1 ニューロン = 4320 B (= 270 uint4, 16B 完全アライン) を 270 スレッドが 1 命令で読込
    // - 現タイル (u, u+1) を共有メモリ上で演算している間に、次タイル (u+2, u+3) を
    //   レジスタ pf0/pf1 へ先行発行し、LPDDR5X レイテンシを完全隠蔽する！
    // ========================================================================
    uint4 pf0 = make_uint4(0, 0, 0, 0);
    uint4 pf1 = make_uint4(0, 0, 0, 0);
    if (t < kTieqSvq8ActiveUint4) {
        const uint4* r0 = reinterpret_cast<const uint4*>(exp_base + static_cast<size_t>(u_begin) * kTieqSvq8RecordBytes);
        pf0 = ld_cs_u4(r0 + t);
        if (u_begin + 1 < u_end) {
            const uint4* r1 = reinterpret_cast<const uint4*>(exp_base + static_cast<size_t>(u_begin + 1) * kTieqSvq8RecordBytes);
            pf1 = ld_cs_u4(r1 + t);
        }
    }

    const uint8_t* rec0 = reinterpret_cast<const uint8_t*>(s_rec[0]);
    const uint8_t* rec1 = reinterpret_cast<const uint8_t*>(s_rec[1]);

    for (int u = u_begin, tile_i = 0; u < u_end; u += 2, ++tile_i) {
        const int sb = tile_i & 1;
        const int n_tile = (u + 1 < u_end) ? 2 : 1;

        // 1) 先読み済み 16B バーストを共有メモリへ展開（前タイルの Down 読込完了を保証）
        if (tile_i > 0) __syncthreads();
        if (t < kTieqSvq8ActiveUint4) {
            s_rec[0][t] = pf0;
            if (n_tile == 2) s_rec[1][t] = pf1;
        }
        __syncthreads();

        // 2) 次タイル (u+2, u+3) の 16B グローバル読込を演算開始前に先行発行！
        if (u + 2 < u_end && t < kTieqSvq8ActiveUint4) {
            const uint4* nr0 = reinterpret_cast<const uint4*>(exp_base + static_cast<size_t>(u + 2) * kTieqSvq8RecordBytes);
            pf0 = ld_cs_u4(nr0 + t);
            if (u + 3 < u_end) {
                const uint4* nr1 = reinterpret_cast<const uint4*>(exp_base + static_cast<size_t>(u + 3) * kTieqSvq8RecordBytes);
                pf1 = ld_cs_u4(nr1 + t);
            }
        }

        const float dg_s0 = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(rec0)[h_blk]));
        const float du_s0 = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(rec0 + mat_bytes)[h_blk]));
        const uint32_t g_idx0 = reinterpret_cast<const uint16_t*>(rec0 + idx_off)[t];
        const uint32_t g_sgn0 = reinterpret_cast<const uint16_t*>(rec0 + sgn_off)[t];
        const uint32_t u_idx0 = reinterpret_cast<const uint16_t*>(rec0 + mat_bytes + idx_off)[t];
        const uint32_t u_sgn0 = reinterpret_cast<const uint16_t*>(rec0 + mat_bytes + sgn_off)[t];

        float dg_s1 = 0.0f, du_s1 = 0.0f;
        uint32_t g_idx1 = 0, g_sgn1 = 0, u_idx1 = 0, u_sgn1 = 0;
        if (n_tile == 2) {
            dg_s1 = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(rec1)[h_blk]));
            du_s1 = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(rec1 + mat_bytes)[h_blk]));
            g_idx1 = reinterpret_cast<const uint16_t*>(rec1 + idx_off)[t];
            g_sgn1 = reinterpret_cast<const uint16_t*>(rec1 + sgn_off)[t];
            u_idx1 = reinterpret_cast<const uint16_t*>(rec1 + mat_bytes + idx_off)[t];
            u_sgn1 = reinterpret_cast<const uint16_t*>(rec1 + mat_bytes + sgn_off)[t];
        }

        __half2 dg2_0[kM], du2_0[kM], dg2_1[kM], du2_1[kM];
#pragma unroll
        for (int c = 0; c < kM; ++c) {
            dg2_0[c] = __float2half2_rn(0.0f); du2_0[c] = __float2half2_rn(0.0f);
            dg2_1[c] = __float2half2_rn(0.0f); du2_1[c] = __float2half2_rn(0.0f);
        }

#pragma unroll
        for (int sv = 0; sv < 2; ++sv) {
            const uint32_t gi0 = (g_idx0 >> (sv * 8)) & 0xFFu, gs0 = (g_sgn0 >> (sv * 8)) & 0xFFu;
            const uint32_t ui0 = (u_idx0 >> (sv * 8)) & 0xFFu, us0 = (u_sgn0 >> (sv * 8)) & 0xFFu;
            const uint64_t glo0 = s_cb_lo[gi0] ^ svq8_expand_sgn4_to_h4_mask(gs0);
            const uint64_t ghi0 = s_cb_hi[gi0] ^ svq8_expand_sgn4_to_h4_mask(gs0 >> 4);
            const uint64_t ulo0 = s_cb_lo[ui0] ^ svq8_expand_sgn4_to_h4_mask(us0);
            const uint64_t uhi0 = s_cb_hi[ui0] ^ svq8_expand_sgn4_to_h4_mask(us0 >> 4);

            uint64_t glo1 = 0, ghi1 = 0, ulo1 = 0, uhi1 = 0;
            if (n_tile == 2) {
                const uint32_t gi1 = (g_idx1 >> (sv * 8)) & 0xFFu, gs1 = (g_sgn1 >> (sv * 8)) & 0xFFu;
                const uint32_t ui1 = (u_idx1 >> (sv * 8)) & 0xFFu, us1 = (u_sgn1 >> (sv * 8)) & 0xFFu;
                glo1 = s_cb_lo[gi1] ^ svq8_expand_sgn4_to_h4_mask(gs1);
                ghi1 = s_cb_hi[gi1] ^ svq8_expand_sgn4_to_h4_mask(gs1 >> 4);
                ulo1 = s_cb_lo[ui1] ^ svq8_expand_sgn4_to_h4_mask(us1);
                uhi1 = s_cb_hi[ui1] ^ svq8_expand_sgn4_to_h4_mask(us1 >> 4);
            }

            const __half2* gp0 = reinterpret_cast<const __half2*>(&glo0);
            const __half2* gq0 = reinterpret_cast<const __half2*>(&ghi0);
            const __half2* up0 = reinterpret_cast<const __half2*>(&ulo0);
            const __half2* uq0 = reinterpret_cast<const __half2*>(&uhi0);
            const __half2* gp1 = reinterpret_cast<const __half2*>(&glo1);
            const __half2* gq1 = reinterpret_cast<const __half2*>(&ghi1);
            const __half2* up1 = reinterpret_cast<const __half2*>(&ulo1);
            const __half2* uq1 = reinterpret_cast<const __half2*>(&uhi1);

#pragma unroll
            for (int c = 0; c < kM; ++c) {
                const __half2* xh = reinterpret_cast<const __half2*>(&xh_reg[c][sv]);
                dg2_0[c] = __hfma2(gp0[0], xh[0], __hfma2(gp0[1], xh[1], __hfma2(gq0[0], xh[2], __hfma2(gq0[1], xh[3], dg2_0[c]))));
                du2_0[c] = __hfma2(up0[0], xh[0], __hfma2(up0[1], xh[1], __hfma2(uq0[0], xh[2], __hfma2(uq0[1], xh[3], du2_0[c]))));
                if (n_tile == 2) {
                    dg2_1[c] = __hfma2(gp1[0], xh[0], __hfma2(gp1[1], xh[1], __hfma2(gq1[0], xh[2], __hfma2(gq1[1], xh[3], dg2_1[c]))));
                    du2_1[c] = __hfma2(up1[0], xh[0], __hfma2(up1[1], xh[1], __hfma2(uq1[0], xh[2], __hfma2(uq1[1], xh[3], du2_1[c]))));
                }
            }
        }

#pragma unroll
        for (int c = 0; c < kM; ++c) {
            const float2 g0f = __half22float2(dg2_0[c]), u0f = __half22float2(du2_0[c]);
            const float wg0 = warp_sum((g0f.x + g0f.y) * dg_s0);
            const float wu0 = warp_sum((u0f.x + u0f.y) * du_s0);
            if (lane == 0) { s_wg[sb][0][c][wid] = wg0; s_wu[sb][0][c][wid] = wu0; }
            if (n_tile == 2) {
                const float2 g1f = __half22float2(dg2_1[c]), u1f = __half22float2(du2_1[c]);
                const float wg1 = warp_sum((g1f.x + g1f.y) * dg_s1);
                const float wu1 = warp_sum((u1f.x + u1f.y) * du_s1);
                if (lane == 0) { s_wg[sb][1][c][wid] = wg1; s_wu[sb][1][c][wid] = wu1; }
            }
        }
        __syncthreads();

        if (t < n_tile * kM) {
            const int st_i = t / kM, ci = t % kM;
            float gt = 0.0f, ut = 0.0f;
            for (int w = 0; w < n_warps; ++w) { gt += s_wg[sb][st_i][ci][w]; ut += s_wu[sb][st_i][ci][w]; }
            const float gg = fminf(gt, clamp_limit);
            const float uu = fmaxf(-clamp_limit, fminf(ut, clamp_limit));
            s_act[sb][st_i][ci] = (gg / (1.0f + __expf(-gg))) * uu;
        }
        __syncthreads();

        const uint8_t* md0 = rec0 + 2 * mat_bytes;
        const float dd_s0 = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(md0)[h_blk]));
        const uint32_t d_idx0 = reinterpret_cast<const uint16_t*>(md0 + idx_off)[t];
        const uint32_t d_sgn0 = reinterpret_cast<const uint16_t*>(md0 + sgn_off)[t];

        const uint8_t* md1 = rec1 + 2 * mat_bytes;
        float dd_s1 = 0.0f;
        uint32_t d_idx1 = 0, d_sgn1 = 0;
        if (n_tile == 2) {
            dd_s1  = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(md1)[h_blk]));
            d_idx1 = reinterpret_cast<const uint16_t*>(md1 + idx_off)[t];
            d_sgn1 = reinterpret_cast<const uint16_t*>(md1 + sgn_off)[t];
        }

        auto do_down = [&](uint32_t d_idx, uint32_t d_sgn, float dd_s, int st_i) {
            if constexpr (kHfma2Down) {
                __half2 ah2[kM];
                bool nz = false;
#pragma unroll
                for (int c = 0; c < kM; ++c) {
                    const float a = s_act[sb][st_i][c] * dd_s;
                    if (a != 0.0f) nz = true;
                    ah2[c] = __float2half2_rn(a);
                }
                if (!nz) return;
#pragma unroll
                for (int sv = 0; sv < 2; ++sv) {
                    const uint32_t di = (d_idx >> (sv * 8)) & 0xFFu, ds = (d_sgn >> (sv * 8)) & 0xFFu;
                    const uint64_t dlo = s_cb_lo[di] ^ svq8_expand_sgn4_to_h4_mask(ds);
                    const uint64_t dhi = s_cb_hi[di] ^ svq8_expand_sgn4_to_h4_mask(ds >> 4);
                    const __half2* dp = reinterpret_cast<const __half2*>(&dlo);
                    const __half2* dq = reinterpret_cast<const __half2*>(&dhi);
                    const int hb = sv * 4;
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        const __half2 a = ah2[c];
                        acc_h2[c][hb + 0] = __hfma2(dp[0], a, acc_h2[c][hb + 0]);
                        acc_h2[c][hb + 1] = __hfma2(dp[1], a, acc_h2[c][hb + 1]);
                        acc_h2[c][hb + 2] = __hfma2(dq[0], a, acc_h2[c][hb + 2]);
                        acc_h2[c][hb + 3] = __hfma2(dq[1], a, acc_h2[c][hb + 3]);
                    }
                }
            } else {
                float asd[kM];
                bool nz = false;
#pragma unroll
                for (int c = 0; c < kM; ++c) {
                    const float a = s_act[sb][st_i][c] * dd_s;
                    if (a != 0.0f) nz = true;
                    asd[c] = a;
                }
                if (!nz) return;
#pragma unroll
                for (int sv = 0; sv < 2; ++sv) {
                    const uint32_t di = (d_idx >> (sv * 8)) & 0xFFu, ds = (d_sgn >> (sv * 8)) & 0xFFu;
                    const uint64_t dlo = s_cb_lo[di] ^ svq8_expand_sgn4_to_h4_mask(ds);
                    const uint64_t dhi = s_cb_hi[di] ^ svq8_expand_sgn4_to_h4_mask(ds >> 4);
                    const __half2* dp = reinterpret_cast<const __half2*>(&dlo);
                    const __half2* dq = reinterpret_cast<const __half2*>(&dhi);
                    const float2 f0 = __half22float2(dp[0]);
                    const float2 f1 = __half22float2(dp[1]);
                    const float2 f2 = __half22float2(dq[0]);
                    const float2 f3 = __half22float2(dq[1]);
                    const int base = sv * 8;
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        const float a = asd[c];
                        acc_f32[c][base + 0] = fmaf(f0.x, a, acc_f32[c][base + 0]);
                        acc_f32[c][base + 1] = fmaf(f0.y, a, acc_f32[c][base + 1]);
                        acc_f32[c][base + 2] = fmaf(f1.x, a, acc_f32[c][base + 2]);
                        acc_f32[c][base + 3] = fmaf(f1.y, a, acc_f32[c][base + 3]);
                        acc_f32[c][base + 4] = fmaf(f2.x, a, acc_f32[c][base + 4]);
                        acc_f32[c][base + 5] = fmaf(f2.y, a, acc_f32[c][base + 5]);
                        acc_f32[c][base + 6] = fmaf(f3.x, a, acc_f32[c][base + 6]);
                        acc_f32[c][base + 7] = fmaf(f3.y, a, acc_f32[c][base + 7]);
                    }
                }
            }
        };
        do_down(d_idx0, d_sgn0, dd_s0, 0);
        if (n_tile == 2) do_down(d_idx1, d_sgn1, dd_s1, 1);

        if constexpr (kHfma2Down) {
            if ((tile_i & 31) == 31) flush_h2();
        }
    }

    if constexpr (kHfma2Down) {
        flush_h2();
    } else {
#pragma unroll
        for (int c = 0; c < kM; ++c) {
            float* ob = d_out_rot + static_cast<size_t>(job.pair_idx[c]) * static_cast<size_t>(n_embd) + t * 16;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                if constexpr (kUseAtomic) atomicAdd(&ob[i], acc_f32[c][i]);
                else ob[i] = acc_f32[c][i];
            }
        }
    }
}


// ============================================================================
// 3B. Blackwell sm_121a TIEQ-v3 (1.531 bpw, L=10, k=2, r=3) 融合エキスパートカーネル
//    - 1 ニューロン = 2944 B (= 184 uint4, V2 より 32% 省帯域、スピル 0 B)
//    - 10 ワープ = 10 ブロック (各 512 重み) に 1-to-1 マッピング
//    - 2.0 KiB Sign-Folded LUT を __shared__ に常駐させ、逆 Hadamard 変換ゼロで
//      Parseval 回転空間のまま Gate/Up/SwiGLU/Down を一気通貫で演算する。
// ============================================================================
template <int kM, bool kUseAtomic, bool kHfma2Down>
__global__ void kernel_sd_tieqv3_expert_fused(
    const uint8_t* __restrict__ pool_base,
    size_t slot_bytes,
    int n_ff,
    int n_embd,
    float clamp_limit,
    const GpuFusedExpertJob* __restrict__ jobs,
    const int32_t* __restrict__ n_jobs_dev_ptr,
    int n_jobs_imm,
    int ctas_per_exp,
    const __half2* __restrict__ d_x_rot_h2,
    float* __restrict__ d_out_rot) {

    const int n_jobs = (n_jobs_dev_ptr != nullptr) ? (*n_jobs_dev_ptr) : n_jobs_imm;
    const int ji = blockIdx.x;
    const int c_id = blockIdx.y;
    if (ji >= n_jobs) return;

    const int t = threadIdx.x;
    const int n_thr = n_embd >> 4;  // 5120 / 16 = 320 threads = 10 warps (1 warp / 512-wt block)
    if (t >= n_thr) return;

    const int lane    = t & 31;
    const int wid     = t >> 5;     // 0..9 = blk_idx
    const int n_warps = n_thr >> 5; // 10

    const GpuFusedExpertJob job = jobs[ji];
    const uint8_t* exp_base = pool_base + static_cast<size_t>(job.slot) * slot_bytes;
    const int units_per_cta = (n_ff + ctas_per_exp - 1) / ctas_per_exp;
    const int u_begin = c_id * units_per_cta;
    const int u_end   = min(n_ff, u_begin + units_per_cta);
    if (u_begin >= u_end) return;

    // 2.0 KiB Sign-Folded L=10 LUT を共有メモリへロード（全ニューロンで共有）
    __shared__ uint32_t s_v3_lut[512];
    if (t < 256) {
        s_v3_lut[t]       = kDevTieqV3LutL10[t];
        s_v3_lut[t + 256] = kDevTieqV3LutL10[t + 256];
    }
    __syncthreads();

    uint4 xh_reg[kM][2];
#pragma unroll
    for (int c = 0; c < kM; ++c) {
        const uint4* xp = reinterpret_cast<const uint4*>(
            d_x_rot_h2 + static_cast<size_t>(job.tok_idx[c]) * static_cast<size_t>(n_embd >> 1) + t * 8);
        xh_reg[c][0] = __ldg(&xp[0]);
        xh_reg[c][1] = __ldg(&xp[1]);
    }

    float   acc_f32[kHfma2Down ? 1 : kM][kHfma2Down ? 1 : 16];
    __half2 acc_h2[kHfma2Down ? kM : 1][kHfma2Down ? 8 : 1];
    if constexpr (kHfma2Down) {
#pragma unroll
        for (int c = 0; c < kM; ++c)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc_h2[c][i] = __float2half2_rn(0.0f);
    } else {
#pragma unroll
        for (int c = 0; c < kM; ++c)
#pragma unroll
            for (int i = 0; i < 16; ++i) acc_f32[c][i] = 0.0f;
    }

    __shared__ __align__(16) uint4 s_rec[2][kTieqV3ActiveUint4 + 2];
    __shared__ float s_wg[2][2][kM][16];
    __shared__ float s_wu[2][2][kM][16];
    __shared__ float s_act[2][2][kM];

    bool flushed_once = false;
    auto flush_h2 = [&]() {
        if constexpr (kHfma2Down) {
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                float* ob = d_out_rot + static_cast<size_t>(job.pair_idx[c]) * static_cast<size_t>(n_embd) + t * 16;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 fv = __half22float2(acc_h2[c][i]);
                    if constexpr (kUseAtomic) {
                        atomicAdd(&ob[i * 2 + 0], fv.x);
                        atomicAdd(&ob[i * 2 + 1], fv.y);
                    } else {
                        if (flushed_once) { ob[i * 2 + 0] += fv.x; ob[i * 2 + 1] += fv.y; }
                        else { ob[i * 2 + 0] = fv.x; ob[i * 2 + 1] = fv.y; }
                    }
                    acc_h2[c][i] = __float2half2_rn(0.0f);
                }
            }
            flushed_once = true;
        }
    };

    // 184 x uint4 (2944 B/neuron) コアレス連続バースト先読み
    uint4 pf0 = make_uint4(0, 0, 0, 0);
    uint4 pf1 = make_uint4(0, 0, 0, 0);
    if (t < kTieqV3ActiveUint4) {
        const uint4* r0 = reinterpret_cast<const uint4*>(exp_base + static_cast<size_t>(u_begin) * kTieqV3NeuronBytes);
        pf0 = ld_cs_u4(r0 + t);
        if (u_begin + 1 < u_end) {
            const uint4* r1 = reinterpret_cast<const uint4*>(exp_base + static_cast<size_t>(u_begin + 1) * kTieqV3NeuronBytes);
            pf1 = ld_cs_u4(r1 + t);
        }
    }

    const uint8_t* rec0 = reinterpret_cast<const uint8_t*>(s_rec[0]);
    const uint8_t* rec1 = reinterpret_cast<const uint8_t*>(s_rec[1]);
    const int blk_byte_off = wid * kTieqV3PayloadBytes; // wid * 96

    for (int u = u_begin, tile_i = 0; u < u_end; u += 2, ++tile_i) {
        const int sb = tile_i & 1;
        const int n_tile = (u + 1 < u_end) ? 2 : 1;

        if (tile_i > 0) __syncthreads();
        if (t < kTieqV3ActiveUint4) {
            s_rec[0][t] = pf0;
            if (n_tile == 2) s_rec[1][t] = pf1;
        }
        __syncthreads();

        if (u + 2 < u_end && t < kTieqV3ActiveUint4) {
            const uint4* nr0 = reinterpret_cast<const uint4*>(exp_base + static_cast<size_t>(u + 2) * kTieqV3NeuronBytes);
            pf0 = ld_cs_u4(nr0 + t);
            if (u + 3 < u_end) {
                const uint4* nr1 = reinterpret_cast<const uint4*>(exp_base + static_cast<size_t>(u + 3) * kTieqV3NeuronBytes);
                pf1 = ld_cs_u4(nr1 + t);
            }
        }

        // スケール読込: scales[proj * 10 + wid] (offset 2880)
        const uint16_t* sc0 = reinterpret_cast<const uint16_t*>(rec0 + 2880);
        const float dg_s0 = __half2float(__ushort_as_half(sc0[0 * 10 + wid]));
        const float du_s0 = __half2float(__ushort_as_half(sc0[1 * 10 + wid]));
        const uint32_t g_bits0 = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec0 + blk_byte_off), lane);
        const uint32_t u_bits0 = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec0 + 960 + blk_byte_off), lane);

        float dg_s1 = 0.0f, du_s1 = 0.0f;
        uint32_t g_bits1 = 0u, u_bits1 = 0u;
        if (n_tile == 2) {
            const uint16_t* sc1 = reinterpret_cast<const uint16_t*>(rec1 + 2880);
            dg_s1 = __half2float(__ushort_as_half(sc1[0 * 10 + wid]));
            du_s1 = __half2float(__ushort_as_half(sc1[1 * 10 + wid]));
            g_bits1 = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec1 + blk_byte_off), lane);
            u_bits1 = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec1 + 960 + blk_byte_off), lane);
        }

        __half2 dg2_0[kM], du2_0[kM], dg2_1[kM], du2_1[kM];
#pragma unroll
        for (int c = 0; c < kM; ++c) {
            dg2_0[c] = __float2half2_rn(0.0f); du2_0[c] = __float2half2_rn(0.0f);
            dg2_1[c] = __float2half2_rn(0.0f); du2_1[c] = __float2half2_rn(0.0f);
        }

#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int sh = (7 - p) * 3;
            const __half2 gw0 = tieqv3_decode_pair(s_v3_lut, (g_bits0 >> sh) & 0x3FFu);
            const __half2 uw0 = tieqv3_decode_pair(s_v3_lut, (u_bits0 >> sh) & 0x3FFu);
            __half2 gw1 = __float2half2_rn(0.0f), uw1 = __float2half2_rn(0.0f);
            if (n_tile == 2) {
                gw1 = tieqv3_decode_pair(s_v3_lut, (g_bits1 >> sh) & 0x3FFu);
                uw1 = tieqv3_decode_pair(s_v3_lut, (u_bits1 >> sh) & 0x3FFu);
            }
            const int sv = p >> 2;
            const int idx_in_sv = p & 3;
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                const __half2 xh = reinterpret_cast<const __half2*>(&xh_reg[c][sv])[idx_in_sv];
                dg2_0[c] = __hfma2(gw0, xh, dg2_0[c]);
                du2_0[c] = __hfma2(uw0, xh, du2_0[c]);
                if (n_tile == 2) {
                    dg2_1[c] = __hfma2(gw1, xh, dg2_1[c]);
                    du2_1[c] = __hfma2(uw1, xh, du2_1[c]);
                }
            }
        }

#pragma unroll
        for (int c = 0; c < kM; ++c) {
            const float2 g0f = __half22float2(dg2_0[c]), u0f = __half22float2(du2_0[c]);
            const float wg0 = warp_sum(g0f.x + g0f.y) * dg_s0;
            const float wu0 = warp_sum(u0f.x + u0f.y) * du_s0;
            if (lane == 0) { s_wg[sb][0][c][wid] = wg0; s_wu[sb][0][c][wid] = wu0; }
            if (n_tile == 2) {
                const float2 g1f = __half22float2(dg2_1[c]), u1f = __half22float2(du2_1[c]);
                const float wg1 = warp_sum(g1f.x + g1f.y) * dg_s1;
                const float wu1 = warp_sum(u1f.x + u1f.y) * du_s1;
                if (lane == 0) { s_wg[sb][1][c][wid] = wg1; s_wu[sb][1][c][wid] = wu1; }
            }
        }
        __syncthreads();

        if (t < n_tile * kM) {
            const int st_i = t / kM, ci = t % kM;
            float gt = 0.0f, ut = 0.0f;
            for (int w = 0; w < n_warps; ++w) { gt += s_wg[sb][st_i][ci][w]; ut += s_wu[sb][st_i][ci][w]; }
            const float gg = fminf(gt, clamp_limit);
            const float uu = fmaxf(-clamp_limit, fminf(ut, clamp_limit));
            s_act[sb][st_i][ci] = (gg / (1.0f + __expf(-gg))) * uu;
        }
        __syncthreads();

        const float dd_s0 = __half2float(__ushort_as_half(sc0[2 * 10 + wid]));
        const uint32_t d_bits0 = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec0 + 1920 + blk_byte_off), lane);
        float dd_s1 = 0.0f;
        uint32_t d_bits1 = 0u;
        if (n_tile == 2) {
            const uint16_t* sc1 = reinterpret_cast<const uint16_t*>(rec1 + 2880);
            dd_s1 = __half2float(__ushort_as_half(sc1[2 * 10 + wid]));
            d_bits1 = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec1 + 1920 + blk_byte_off), lane);
        }

        auto do_down = [&](uint32_t d_bits, float dd_s, int st_i) {
            if constexpr (kHfma2Down) {
                __half2 ah2[kM];
                bool nz = false;
#pragma unroll
                for (int c = 0; c < kM; ++c) {
                    const float a = s_act[sb][st_i][c] * dd_s;
                    if (a != 0.0f) nz = true;
                    ah2[c] = __float2half2_rn(a);
                }
                if (!nz) return;
#pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const __half2 dw = tieqv3_decode_pair(s_v3_lut, (d_bits >> ((7 - p) * 3)) & 0x3FFu);
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        acc_h2[c][p] = __hfma2(dw, ah2[c], acc_h2[c][p]);
                    }
                }
            } else {
                float asd[kM];
                bool nz = false;
#pragma unroll
                for (int c = 0; c < kM; ++c) {
                    const float a = s_act[sb][st_i][c] * dd_s;
                    if (a != 0.0f) nz = true;
                    asd[c] = a;
                }
                if (!nz) return;
#pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const __half2 dw = tieqv3_decode_pair(s_v3_lut, (d_bits >> ((7 - p) * 3)) & 0x3FFu);
                    const float2 fv = __half22float2(dw);
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        const float a = asd[c];
                        acc_f32[c][p * 2 + 0] = fmaf(fv.x, a, acc_f32[c][p * 2 + 0]);
                        acc_f32[c][p * 2 + 1] = fmaf(fv.y, a, acc_f32[c][p * 2 + 1]);
                    }
                }
            }
        };
        do_down(d_bits0, dd_s0, 0);
        if (n_tile == 2) do_down(d_bits1, dd_s1, 1);

        if constexpr (kHfma2Down) {
            if ((tile_i & 31) == 31) flush_h2();
        }
    }

    if constexpr (kHfma2Down) {
        flush_h2();
    } else {
#pragma unroll
        for (int c = 0; c < kM; ++c) {
            float* ob = d_out_rot + static_cast<size_t>(job.pair_idx[c]) * static_cast<size_t>(n_embd) + t * 16;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                if constexpr (kUseAtomic) atomicAdd(&ob[i], acc_f32[c][i]);
                else ob[i] = acc_f32[c][i];
            }
        }
    }
}

// ============================================================================
// 4. 重み付き Top-K 合算（回転空間内で合算し、逆 FWHT64 をトークンあたり 1 回に削減！）
// ============================================================================
__global__ void kernel_moe_weighted_reduce(
    const float* __restrict__ out_rot,      // [M * top_k, H]
    const float* __restrict__ top_weights,  // [M, top_k]
    float* __restrict__ dst_rot,            // [M, H]
    int M, int top_k, int H) {

    const int m = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || i >= H) return;

    float acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const float w = top_weights[m * top_k + k];
        acc = fmaf(w, out_rot[static_cast<size_t>(m * top_k + k) * H + i], acc);
    }
    dst_rot[static_cast<size_t>(m) * H + i] = acc;
}

// GB10 48-SM 満杯波に揃える最適 CTA/expert 選択
int choose_gb10_wave_ctas(int count, int pref_ctas) {
    if (count <= 0) return pref_ctas;
    if (count >= 48) return 1;  // プリフィル等の大バッチは 1 CTA/expert で atomicAdd ゼロ & 全 48 SM 満杯!
    if (count == 1) return 48;
    if (count == 2) return 24;
    if (count == 3) return 16;
    if (count == 4) return 12;
    int best_c = pref_ctas;
    double best_score = -1.0;
    const int min_c = std::max(1, pref_ctas / 2);
    const int max_c = std::min(32, pref_ctas * 2);
    for (int c = min_c; c <= max_c; ++c) {
        const int tot = count * c;
        const int waves = (tot + 47) / 48;
        const double eff = static_cast<double>(tot) / static_cast<double>(waves * 48);
        double score = eff - 0.002 * static_cast<double>(std::abs(c - pref_ctas));
        if (tot >= 48) score += 0.15;
        if (score > best_score) {
            best_score = score;
            best_c = c;
        }
    }
    return best_c;
}

template <int kM>
void launch_svq8_bucket(
    const uint8_t* pool_base, size_t slot_bytes, int n_ff, int n_embd, float clamp_limit,
    const GpuFusedExpertJob* jobs, const int32_t* n_jobs_dev_ptr, int max_grid_x,
    int ctas_per_exp, const __half2* d_x_rot_h2, float* d_out_rot, cudaStream_t stream) {

    if (max_grid_x <= 0) return;
    const dim3 grid(max_grid_x, ctas_per_exp, 1);
    const int n_thr = n_embd >> 4;
    constexpr bool kHfma2Down = (kM >= 5);
    const bool is_v3 = (slot_bytes == static_cast<size_t>(n_ff) * static_cast<size_t>(kTieqV3NeuronBytes));
    if (is_v3) {
        if (ctas_per_exp > 1) {
            kernel_sd_tieqv3_expert_fused<kM, true, kHfma2Down><<<grid, n_thr, 0, stream>>>(
                pool_base, slot_bytes, n_ff, n_embd, clamp_limit,
                jobs, n_jobs_dev_ptr, max_grid_x, ctas_per_exp, d_x_rot_h2, d_out_rot);
        } else {
            kernel_sd_tieqv3_expert_fused<kM, false, kHfma2Down><<<grid, n_thr, 0, stream>>>(
                pool_base, slot_bytes, n_ff, n_embd, clamp_limit,
                jobs, n_jobs_dev_ptr, max_grid_x, 1, d_x_rot_h2, d_out_rot);
        }
    } else if (ctas_per_exp > 1) {
        kernel_sd_svq8_expert_fused<kM, true, kHfma2Down><<<grid, n_thr, 0, stream>>>(
            pool_base, slot_bytes, n_ff, n_embd, clamp_limit,
            jobs, n_jobs_dev_ptr, max_grid_x, ctas_per_exp, d_x_rot_h2, d_out_rot);
    } else {
        kernel_sd_svq8_expert_fused<kM, false, kHfma2Down><<<grid, n_thr, 0, stream>>>(
            pool_base, slot_bytes, n_ff, n_embd, clamp_limit,
            jobs, n_jobs_dev_ptr, max_grid_x, 1, d_x_rot_h2, d_out_rot);
    }
}

bool pread_exact_fd(int fd, void* dst, size_t n_bytes, off_t offset) {
    uint8_t* ptr = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < n_bytes) {
        const size_t chunk = std::min(kPreadChunkBytes, n_bytes - done);
        const ssize_t got = ::pread(fd, ptr + done, chunk, offset + static_cast<off_t>(done));
        if (got <= 0) return false;
        done += static_cast<size_t>(got);
    }
    return true;
}

}  // namespace

TieqSvq8MoeEngine::~TieqSvq8MoeEngine() {
    drain_lookahead();
    {
        std::lock_guard<std::mutex> lk(la_mu_);
        la_stop_ = true;
    }
    la_cv_.notify_all();
    for (auto& w : la_workers_) {
        if (w.joinable()) w.join();
    }
    la_workers_.clear();

    for (int fd : layer_fds_) {
        if (fd >= 0) ::close(fd);
    }
    if (ev_doorbell_    != nullptr) cudaEventDestroy(ev_doorbell_);
    if (ev_spec_la_     != nullptr) cudaEventDestroy(ev_spec_la_);
    if (ev_prof_a_      != nullptr) cudaEventDestroy(ev_prof_a_);
    if (ev_prof_b_      != nullptr) cudaEventDestroy(ev_prof_b_);
    for (int i = 0; i < kStagingBufCount; ++i) {
        if (staging_bufs_[i] != nullptr) { std::free(staging_bufs_[i]); staging_bufs_[i] = nullptr; }
    }
    if (d_pool_base_    != nullptr && pool_bytes_ > 0) ::munmap(d_pool_base_, pool_bytes_);
    if (m_slot_table_   != nullptr) cudaFreeHost(m_slot_table_);
    if (m_slot_ref_bit_ != nullptr) cudaFreeHost(m_slot_ref_bit_);
    if (m_doorbell_     != nullptr) cudaFreeHost(m_doorbell_);
    if (d_hit_buckets_  != nullptr) cudaFree(d_hit_buckets_);
    if (m_miss_jobs_    != nullptr) cudaFreeHost(m_miss_jobs_);
    if (d_miss_jobs_    != nullptr) cudaFree(d_miss_jobs_);
    if (m_pf_jobs_      != nullptr) cudaFreeHost(m_pf_jobs_);
    if (d_la_top_ids_     != nullptr) cudaFree(d_la_top_ids_);
    if (d_la_top_weights_ != nullptr) cudaFree(d_la_top_weights_);
    if (d_spec_hit_moe_   != nullptr) cudaFree(d_spec_hit_moe_);
    if (d_top_ids_     != nullptr) cudaFree(d_top_ids_);
    if (d_top_weights_ != nullptr) cudaFree(d_top_weights_);
    if (d_x_rot_h2_    != nullptr) cudaFree(d_x_rot_h2_);
    if (d_out_rot_     != nullptr) cudaFree(d_out_rot_);
    if (d_reduced_rot_ != nullptr) cudaFree(d_reduced_rot_);
    if (early_la_pred_ != nullptr) {
        delete static_cast<EarlyLookaheadPredictor*>(early_la_pred_);
        early_la_pred_ = nullptr;
    }
    for (int s = 0; s < kTieqMaxOooSlots; ++s) {
        if (ev_ooo_doorbell_[s]   != nullptr) cudaEventDestroy(ev_ooo_doorbell_[s]);
        if (m_ooo_doorbell_[s]    != nullptr) cudaFreeHost(m_ooo_doorbell_[s]);
        if (m_ooo_miss_jobs_[s]   != nullptr) cudaFreeHost(m_ooo_miss_jobs_[s]);
        if (d_ooo_miss_jobs_[s]   != nullptr) cudaFree(d_ooo_miss_jobs_[s]);
        if (d_ooo_top_weights_[s] != nullptr) cudaFree(d_ooo_top_weights_[s]);
        if (d_ooo_x_rot_h2_[s]    != nullptr) cudaFree(d_ooo_x_rot_h2_[s]);
        if (d_ooo_out_rot_[s]     != nullptr) cudaFree(d_ooo_out_rot_[s]);
    }
}

bool TieqSvq8MoeEngine::init(const ModelConfig& cfg,
                             const std::string& pack_dir,
                             const std::string& hot_manifest_path,
                             double cache_gib,
                             int max_batch_tokens,
                             int ctas_per_exp) {
    cfg_          = cfg;
    max_batch_    = max_batch_tokens;
    ctas_per_exp_ = std::max(1, ctas_per_exp);
    // 1. SVQ8 (V2) & TIEQ-v3 (L=10) LUT を __constant__ へ転送（1 回だけ）
    if (!g_svq8_cb_initialized) {
        float4 h_lo[256], h_hi[256];
        if (cudaMemcpyFromSymbol(h_lo, kDevSvq8Lo, sizeof(h_lo)) != cudaSuccess ||
            cudaMemcpyFromSymbol(h_hi, kDevSvq8Hi, sizeof(h_hi)) != cudaSuccess) {
            std::fprintf(stderr, "[sd_tieq_moe] ERROR: failed to copy SVQ8 LUT\n");
            return false;
        }
        uint64_t cb_lo[256], cb_hi[256];
        for (int ci = 0; ci < 256; ++ci) {
            __half2 h01 = __floats2half2_rn(h_lo[ci].x, h_lo[ci].y);
            __half2 h23 = __floats2half2_rn(h_lo[ci].z, h_lo[ci].w);
            __half2 h45 = __floats2half2_rn(h_hi[ci].x, h_hi[ci].y);
            __half2 h67 = __floats2half2_rn(h_hi[ci].z, h_hi[ci].w);
            uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
            std::memcpy(&w0, &h01, 4); std::memcpy(&w1, &h23, 4);
            std::memcpy(&w2, &h45, 4); std::memcpy(&w3, &h67, 4);
            cb_lo[ci] = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32);
            cb_hi[ci] = static_cast<uint64_t>(w2) | (static_cast<uint64_t>(w3) << 32);
        }
        if (cudaMemcpyToSymbol(kDevSvq8CbLoH2, cb_lo, sizeof(cb_lo)) != cudaSuccess ||
            cudaMemcpyToSymbol(kDevSvq8CbHiH2, cb_hi, sizeof(cb_hi)) != cudaSuccess) {
            return false;
        }
        g_svq8_cb_initialized = true;
    }
    if (!g_tieqv3_lut_initialized) {
        if (cudaMemcpyToSymbol(kDevTieqV3LutL10, kHostTieqV3LutL10, sizeof(kHostTieqV3LutL10)) != cudaSuccess) {
            std::fprintf(stderr, "[sd_tieq_moe] ERROR: failed to copy TIEQ-v3 LUT\n");
            return false;
        }
        g_tieqv3_lut_initialized = true;
    }

    // 2. 全層の hot-LL.bin を O_DIRECT でオープンし、ファイルサイズから TIEQ-v3 / TIEQ-v2 を自動判定
    layer_fds_.assign(static_cast<size_t>(cfg_.n_layers), -1);
    for (int il = 0; il < cfg_.n_layers; ++il) {
        char path[512];
        std::snprintf(path, sizeof(path), "%s/hot-%02d.bin", pack_dir.c_str(), il);
        int fd = ::open(path, O_RDONLY | O_DIRECT);
        if (fd < 0) fd = ::open(path, O_RDONLY);
        if (fd < 0) {
            std::fprintf(stderr, "[sd_tieq_moe] ERROR: cannot open %s\n", path);
            return false;
        }
        layer_fds_[static_cast<size_t>(il)] = fd;
    }
    struct stat st0{};
    const size_t v3_layer_bytes = static_cast<size_t>(cfg_.n_experts) * static_cast<size_t>(cfg_.n_ff_exp) * static_cast<size_t>(kTieqV3NeuronBytes);
    if (::fstat(layer_fds_[0], &st0) == 0 && static_cast<size_t>(st0.st_size) == v3_layer_bytes) {
        is_tieq_v3_ = true;
        slot_bytes_ = static_cast<size_t>(cfg_.n_ff_exp) * static_cast<size_t>(kTieqV3NeuronBytes);
        std::printf("[sd_tieq_moe] Auto-detected TIEQ-v3 (1.531 bpw, L=10, slot=%.2f MiB, 2.0 KiB LUT)\n",
                    static_cast<double>(slot_bytes_) / (1024.0 * 1024.0));
    } else {
        is_tieq_v3_ = false;
        slot_bytes_ = static_cast<size_t>(cfg_.n_ff_exp) * static_cast<size_t>(kTieqSvq8RecordBytes);
        std::printf("[sd_tieq_moe] Auto-detected TIEQ-v2 (2.250 bpw, SVQ8, slot=%.2f MiB)\n",
                    static_cast<double>(slot_bytes_) / (1024.0 * 1024.0));
    }

    // 3. GPU/UMA キャッシュプール確保（全エキスパート 100% 常駐時はスクラッチ枠 0 で省メモリ化！）
    const int max_possible_exps = cfg_.n_layers * cfg_.n_experts;
    const size_t budget_bytes = static_cast<size_t>(cache_gib * 1024.0 * 1024.0 * 1024.0);
    n_resident_slots_ = static_cast<int>(std::min<size_t>(
        static_cast<size_t>(max_possible_exps), budget_bytes / slot_bytes_));
    all_resident_  = (n_resident_slots_ >= max_possible_exps);
    n_total_slots_ = all_resident_
                   ? n_resident_slots_
                   : (n_resident_slots_ + kTieqScratchMissSlots);
    if (all_resident_) {
        enable_lookahead_ = false;  // 100% 常駐時は先読み・M2 投機 Attention 不要
    }

    pool_bytes_ = static_cast<size_t>(n_total_slots_) * slot_bytes_;
    void* raw_pool = ::mmap(nullptr, pool_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw_pool == MAP_FAILED) {
        std::fprintf(stderr, "[sd_tieq_moe] ERROR: mmap pool %.2f GiB failed\n",
                     static_cast<double>(pool_bytes_) / (1024.0 * 1024.0 * 1024.0));
        return false;
    }
    // GB10 ATS では MADV_NOHUGEPAGE (4 KiB) の方が THP ページ移動・帯域低下を回避できる
    (void)::madvise(raw_pool, pool_bytes_, MADV_NOHUGEPAGE);
    d_pool_base_ = static_cast<uint8_t*>(raw_pool);

    for (int i = 0; i < kStagingBufCount; ++i) {
        void* p = nullptr;
        if (::posix_memalign(&p, 4096u, slot_bytes_) != 0 || p == nullptr) {
            std::fprintf(stderr, "[sd_tieq_moe] ERROR: staging buffer alloc failed\n");
            return false;
        }
        std::memset(p, 0, slot_bytes_);  // 起動時に事前ページフォールト完了（実行時フォールト 0！）
        staging_bufs_[i] = static_cast<uint8_t*>(p);
    }

    slot_owner_layer_.assign(static_cast<size_t>(n_resident_slots_), -1);
    slot_owner_eid_.assign(static_cast<size_t>(n_resident_slots_), -1);
    slot_pinned_io_.assign(static_cast<size_t>(n_resident_slots_), 0);
    miss_seen_count_.assign(static_cast<size_t>(max_possible_exps), 0);
    la_inflight_slot_.assign(static_cast<size_t>(max_possible_exps), -1);

    // 4. GPU テーブル (ゼロコピー 60 KiB)・CLOCK ref_bit・ドアベル・作業バッファ確保
    if (cudaHostAlloc(&m_slot_table_, static_cast<size_t>(max_possible_exps) * sizeof(int32_t), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&d_slot_table_, m_slot_table_, 0) != cudaSuccess ||
        cudaHostAlloc(&m_slot_ref_bit_, static_cast<size_t>(std::max(1, n_resident_slots_)), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&d_slot_ref_bit_, m_slot_ref_bit_, 0) != cudaSuccess ||
        cudaHostAlloc(&m_doorbell_, sizeof(TieqGpuDoorbell), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&d_doorbell_, m_doorbell_, 0) != cudaSuccess ||
        cudaMalloc(&d_hit_buckets_, sizeof(TieqBucketedJobs)) != cudaSuccess ||
        cudaHostAlloc(&m_miss_jobs_, static_cast<size_t>(cfg_.n_layers) * kMaxMissDoorbellExps * sizeof(GpuFusedExpertJob), cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(&d_miss_jobs_, static_cast<size_t>(cfg_.n_layers) * kMaxMissDoorbellExps * sizeof(GpuFusedExpertJob)) != cudaSuccess ||
        cudaHostAlloc(&m_pf_jobs_, 16384u * sizeof(GpuFusedExpertJob), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&d_pf_jobs_, m_pf_jobs_, 0) != cudaSuccess ||
        cudaMalloc(&d_la_top_ids_, static_cast<size_t>(max_batch_) * 8u * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_la_top_weights_, static_cast<size_t>(max_batch_) * 8u * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_spec_hit_moe_, static_cast<size_t>(kGpuFusedMaxM) * cfg_.n_embd * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_top_ids_, static_cast<size_t>(max_batch_) * cfg_.n_experts_used * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_top_weights_, static_cast<size_t>(max_batch_) * cfg_.n_experts_used * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_x_rot_h2_, static_cast<size_t>(max_batch_) * (cfg_.n_embd / 2) * sizeof(__half2)) != cudaSuccess ||
        cudaMalloc(&d_out_rot_, static_cast<size_t>(max_batch_) * cfg_.n_experts_used * cfg_.n_embd * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_reduced_rot_, static_cast<size_t>(max_batch_) * cfg_.n_embd * sizeof(float)) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_doorbell_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_spec_la_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreate(&ev_prof_a_) != cudaSuccess ||
        cudaEventCreate(&ev_prof_b_) != cudaSuccess) {
        std::fprintf(stderr, "[sd_tieq_moe] ERROR: auxiliary GPU allocation failed\n");
        return false;
    }
    for (int i = 0; i < max_possible_exps; ++i) m_slot_table_[i] = -1;
    std::memset(m_slot_ref_bit_, 0, static_cast<size_t>(std::max(1, n_resident_slots_)));

    // 4B. 2-Slot Out-of-Order 専用独立バッファ (< 2 MiB)
    for (int s = 0; s < kTieqMaxOooSlots; ++s) {
        if (cudaHostAlloc(&m_ooo_doorbell_[s], sizeof(TieqGpuDoorbell), cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer(&d_ooo_doorbell_[s], m_ooo_doorbell_[s], 0) != cudaSuccess ||
            cudaHostAlloc(&m_ooo_miss_jobs_[s], static_cast<size_t>(kMaxMissDoorbellExps) * sizeof(GpuFusedExpertJob), cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc(&d_ooo_miss_jobs_[s], static_cast<size_t>(kMaxMissDoorbellExps) * sizeof(GpuFusedExpertJob)) != cudaSuccess ||
            cudaMalloc(&d_ooo_top_weights_[s], static_cast<size_t>(kGpuFusedMaxM) * cfg_.n_experts_used * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_ooo_x_rot_h2_[s], static_cast<size_t>(kGpuFusedMaxM) * (cfg_.n_embd / 2) * sizeof(__half2)) != cudaSuccess ||
            cudaMalloc(&d_ooo_out_rot_[s], static_cast<size_t>(kGpuFusedMaxM) * cfg_.n_experts_used * cfg_.n_embd * sizeof(float)) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_ooo_doorbell_[s], cudaEventDisableTiming) != cudaSuccess) {
            std::fprintf(stderr, "[sd_tieq_moe] ERROR: OOO slot %d allocation failed\n", s);
            return false;
        }
    }

    // 5. 'HOTM' マニフェスト優先で常駐スロットへ並列先読み
    struct PreloadItem { int il; int eid; int slot; };
    std::vector<PreloadItem> items;
    items.reserve(static_cast<size_t>(n_resident_slots_));

    int next_slot = 0;
    if (!hot_manifest_path.empty()) {
        FILE* fp = std::fopen(hot_manifest_path.c_str(), "rb");
        if (fp != nullptr) {
            uint32_t hdr[2] = {0, 0};
            if (std::fread(hdr, sizeof(uint32_t), 2, fp) == 2 && hdr[0] == kHotManifestMagic) {
                const uint32_t count = hdr[1];
                struct HotEntry { uint16_t il; uint16_t eid; };
                std::vector<HotEntry> entries(count);
                if (std::fread(entries.data(), sizeof(HotEntry), count, fp) == count) {
                    for (uint32_t i = 0; i < count && next_slot < n_resident_slots_; ++i) {
                        const int il  = entries[i].il;
                        const int eid = entries[i].eid;
                        if (il < 0 || il >= cfg_.n_layers || eid < 0 || eid >= cfg_.n_experts) continue;
                        const size_t flat = static_cast<size_t>(il) * cfg_.n_experts + eid;
                        if (m_slot_table_[flat] >= 0) continue;
                        m_slot_table_[flat] = next_slot;
                        slot_owner_layer_[static_cast<size_t>(next_slot)] = il;
                        slot_owner_eid_[static_cast<size_t>(next_slot)]   = eid;
                        m_slot_ref_bit_[next_slot]                        = 1;
                        items.push_back({il, eid, next_slot});
                        ++next_slot;
                    }
                }
            }
            std::fclose(fp);
        }
    }
    // 'HOTM' 上位 25% を永久固定保護し、25%..75% に ref=2、75%..100% に ref=1 を初期設定。
    // FREQ_GATE_ADMIT + CLOCK_MAX_REF=3 + cold-only 先読みにより、スラッシングを完全防止！
    n_pinned_slots_ = std::min(next_slot, static_cast<int>(0.25 * static_cast<double>(n_resident_slots_)));
    clock_hand_     = n_pinned_slots_;
    const int warm_cutoff = std::min(next_slot, static_cast<int>(0.75 * static_cast<double>(n_resident_slots_)));
    for (int sl = 0; sl < n_pinned_slots_; ++sl) {
        m_slot_ref_bit_[sl] = 3;
    }
    for (int sl = n_pinned_slots_; sl < warm_cutoff; ++sl) {
        m_slot_ref_bit_[sl] = 2;
    }
    for (int sl = warm_cutoff; sl < next_slot; ++sl) {
        m_slot_ref_bit_[sl] = 1;
    }

    // 残スロットはラウンドロビンで均等充填
    for (int eid = 0; eid < cfg_.n_experts && next_slot < n_resident_slots_; ++eid) {
        for (int il = 0; il < cfg_.n_layers && next_slot < n_resident_slots_; ++il) {
            const size_t flat = static_cast<size_t>(il) * cfg_.n_experts + eid;
            if (m_slot_table_[flat] >= 0) continue;
            m_slot_table_[flat] = next_slot;
            slot_owner_layer_[static_cast<size_t>(next_slot)] = il;
            slot_owner_eid_[static_cast<size_t>(next_slot)]   = eid;
            m_slot_ref_bit_[next_slot]                        = 0;
            items.push_back({il, eid, next_slot});
            ++next_slot;
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> workers;
    const int n_thr = std::min<int>(kPreloadThreads, std::max<int>(1, static_cast<int>(items.size())));
    bool load_ok = true;
    for (int ti = 0; ti < n_thr; ++ti) {
        workers.emplace_back([&, ti]() {
            for (size_t idx = static_cast<size_t>(ti); idx < items.size(); idx += static_cast<size_t>(n_thr)) {
                if (!pread_expert_to_slot(items[idx].il, items[idx].eid, items[idx].slot)) {
                    load_ok = false;
                }
            }
        });
    }
    for (auto& w : workers) w.join();
    if (!load_ok) {
        std::fprintf(stderr, "[sd_tieq_moe] ERROR: failed preloading TIEQ-v2 pack\n");
        return false;
    }

    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double gib = static_cast<double>(items.size() * slot_bytes_) / (1024.0 * 1024.0 * 1024.0);

    // 6. 統一優先度常駐 I/O スレッドプール起動（フォアグラウンド最優先・スレッド生成ゼロ！）
    if (const char* la_env = std::getenv("SD_GPU_TIEQ_LA"); la_env != nullptr && la_env[0] == '0') {
        enable_lookahead_ = false;
    }
    if (const char* nb_env = std::getenv("SD_GPU_NONBLOCK_LA"); nb_env != nullptr && nb_env[0] == '0') {
        nonblock_la_ = false;
    }
    if (const char* qd_env = std::getenv("SD_GPU_LA_QD_TARGET"); qd_env != nullptr && qd_env[0] != '\0') {
        la_qd_target_ = std::max(0, std::min(4, std::atoi(qd_env)));
    }
    if (const char* m2_env = std::getenv("SD_GPU_M2_HIT_FROM_LAYER"); m2_env != nullptr && m2_env[0] != '\0') {
        m2_hit_from_layer_ = std::atoi(m2_env);
    }
    if (const char* tr_env = std::getenv("SD_GPU_MID_TRIM"); tr_env != nullptr && tr_env[0] == '1') {
        mid_trim_enabled_ = true;
    }
    if (const char* tf_env = std::getenv("SD_GPU_TRIM_FUTURE_MS"); tf_env != nullptr && tf_env[0] != '\0') {
        mid_trim_future_ms_ = static_cast<float>(std::atof(tf_env));
    }
    if (const char* tm_env = std::getenv("SD_GPU_TRIM_MIN_M"); tm_env != nullptr && tm_env[0] != '\0') {
        mid_trim_min_m_ = std::max(2, std::atoi(tm_env));
    }
    la_stop_ = false;
    la_workers_.reserve(kIoWorkerCount);
    for (int wi = 0; wi < kIoWorkerCount; ++wi) {
        la_workers_.emplace_back(&TieqSvq8MoeEngine::io_worker_loop, this, wi);
    }

    std::printf("[sd_tieq_moe] Preloaded %zu / %d experts (%.2f GiB, %.1f%% | pinned=%d dynamic=%d | io_workers=%d la=%s nonblock_la=%s la_qd=%d m2_hit>=L%d mid_trim=%s(fut=%.2fms,minM=%d)) in %.2f s (%.2f GiB/s)\n",
                items.size(), max_possible_exps, gib,
                100.0 * static_cast<double>(items.size()) / static_cast<double>(max_possible_exps),
                n_pinned_slots_, n_resident_slots_ - n_pinned_slots_, kIoWorkerCount,
                enable_lookahead_ ? "ON" : "OFF",
                nonblock_la_ ? "ON" : "OFF",
                la_qd_target_,
                m2_hit_from_layer_,
                mid_trim_enabled_ ? "ON" : "OFF",
                mid_trim_future_ms_, mid_trim_min_m_,
                sec, (sec > 0.0) ? (gib / sec) : 0.0);
    return true;
}

bool TieqSvq8MoeEngine::pread_expert_to_slot(int il, int eid, int slot_idx) {
    const int fd = layer_fds_[static_cast<size_t>(il)];
    const off_t off = static_cast<off_t>(static_cast<size_t>(eid) * slot_bytes_);
    uint8_t* dst = d_pool_base_ + static_cast<size_t>(slot_idx) * slot_bytes_;
    return pread_exact_fd(fd, dst, slot_bytes_, off);
}

bool TieqSvq8MoeEngine::pread_expert_to_slot_coherent(int il, int eid, int slot_idx, int staging_idx,
                                                      size_t byte_off, size_t byte_len) {
    const size_t len = (byte_len > 0) ? byte_len : slot_bytes_;
    const int fd = layer_fds_[static_cast<size_t>(il)];
    const off_t off = static_cast<off_t>(static_cast<size_t>(eid) * slot_bytes_ + byte_off);
    uint8_t* dst = d_pool_base_ + static_cast<size_t>(slot_idx) * slot_bytes_ + byte_off;
    uint8_t* tmp = staging_bufs_[staging_idx % kStagingBufCount];
    if (tmp == nullptr) return false;
    if (!pread_exact_fd(fd, tmp, len, off)) {
        std::fprintf(stderr, "[sd_tieq_moe] ERROR: pread_expert_to_slot_coherent failed il=%d eid=%d slot=%d\n",
                     il, eid, slot_idx);
        return false;
    }
    // 事前フォールト済み一時バッファから CPU コヒーレント memcpy（mmap/munmap・ページフォールトゼロ！）
    std::memcpy(dst, tmp, len);
    return true;
}

void TieqSvq8MoeEngine::drain_lookahead() {
    std::unique_lock<std::mutex> lk(la_mu_);
    la_done_cv_.wait(lk, [this]() {
        if (fg_pending_ != 0) return false;
        for (int s = 0; s < kTieqMaxOooSlots; ++s) {
            if (fg_pending_slot_[s] != 0) return false;
        }
        return fg_queue_.empty() && la_queue_.empty() && la_active_count_ == 0;
    });
}

int TieqSvq8MoeEngine::admit_or_evict_clock_locked(
    int il, int eid, int forbidden_layer_a, int forbidden_layer_b,
    bool cold_only, int& out_evicted_layer, int& out_evicted_eid) {
    out_evicted_layer = -1;
    out_evicted_eid   = -1;
    const int dyn_n = n_resident_slots_ - n_pinned_slots_;
    if (dyn_n <= 0) return -1;
    if (clock_hand_ < n_pinned_slots_ || clock_hand_ >= n_resident_slots_) {
        clock_hand_ = n_pinned_slots_;
    }
    // cold_only (先読み用): ref==0 または ref==1 のコールド枠だけ最大 dyn_n/4 探索し、warm 'HOTM' (ref>=2) は絶対に削らない！
    const int max_steps = cold_only ? std::max(64, dyn_n / 4) : (5 * dyn_n);
    for (int step = 0; step < max_steps; ++step) {
        const int sl = clock_hand_;
        clock_hand_ = n_pinned_slots_ + ((sl - n_pinned_slots_ + 1) % dyn_n);
        if (slot_pinned_io_[static_cast<size_t>(sl)] != 0) {
            continue;
        }
        const int owner_l = slot_owner_layer_[static_cast<size_t>(sl)];
        if (owner_l == il || owner_l == forbidden_layer_a || owner_l == forbidden_layer_b) {
            continue;
        }
        if (m_slot_ref_bit_[sl] == 0) {
            out_evicted_layer = owner_l;
            out_evicted_eid   = slot_owner_eid_[static_cast<size_t>(sl)];
            slot_owner_layer_[static_cast<size_t>(sl)] = il;
            slot_owner_eid_[static_cast<size_t>(sl)]   = eid;
            m_slot_ref_bit_[sl]                        = 1;
            return sl;
        }
        if (!cold_only || m_slot_ref_bit_[sl] == 1) {
            m_slot_ref_bit_[sl] = static_cast<uint8_t>(m_slot_ref_bit_[sl] - 1);
        }
    }
    return -1;
}


bool TieqSvq8MoeEngine::load_early_lookahead(const std::string& path, float prob_thresh) {
    if (path.empty()) return false;
    auto* p = new EarlyLookaheadPredictor();
    if (!p->load(path, prob_thresh)) {
        delete p;
        return false;
    }
    if (early_la_pred_ != nullptr) {
        delete static_cast<EarlyLookaheadPredictor*>(early_la_pred_);
    }
    early_la_pred_ = p;
    return true;
}

void TieqSvq8MoeEngine::enqueue_early_lookahead_miss(int tgt_il, int eid) {
    if (all_resident_ || debug_no_evict_ || tgt_il < 0 || tgt_il >= cfg_.n_layers ||
        eid < 0 || eid >= cfg_.n_experts) {
        return;
    }
    constexpr size_t kMaxEarlyQueueDepth = 24;
    const int E = cfg_.n_experts;
    const size_t flat = static_cast<size_t>(tgt_il) * E + eid;
    {
        std::lock_guard<std::mutex> lk(la_mu_);
        if (m_slot_table_[flat] >= 0 || la_inflight_slot_[flat] >= 0) return;
        for (int bi = 0; bi < kTieqEarlyLaScratchCap; ++bi) {
            if (early_la_scratch_[bi].layer == tgt_il && early_la_scratch_[bi].eid == eid) return;
        }
        if (la_queue_.size() >= kMaxEarlyQueueDepth) return;
        // Pick next non-inflight ring slot in early_la_scratch_ (+56..+87, zero 'HOTM' eviction!)
        int chosen = -1;
        for (int tries = 0; tries < kTieqEarlyLaScratchCap; ++tries) {
            const int idx = (early_la_ring_hand_ + tries) % kTieqEarlyLaScratchCap;
            if (!early_la_scratch_[idx].inflight) {
                chosen = idx;
                early_la_ring_hand_ = (idx + 1) % kTieqEarlyLaScratchCap;
                break;
            }
        }
        if (chosen < 0) return;
        const int sl = n_resident_slots_ + 32 + 2 * kTieqLaScratchPerBank + chosen; // +56..+87
        early_la_scratch_[chosen] = {tgt_il, eid, true};
        la_inflight_slot_[flat] = sl;
        la_queue_.push_back({tgt_il, eid, sl, true, true, 2, chosen, -1, 0, 0});
        ++stat_la_submitted_;
        ++stat_early_la_submitted_;
    }
    la_cv_.notify_one();
}

void TieqSvq8MoeEngine::run_early_lookahead_at_layer(
    int il, const float* d_x_f32, int M, cudaStream_t stream) {
    if (all_resident_ || !enable_lookahead_ || early_la_pred_ == nullptr || M <= 0 || M > kGpuFusedMaxM) {
        return;
    }
    auto* pred = static_cast<EarlyLookaheadPredictor*>(early_la_pred_);
    if (il != pred->anchor_layer()) return;
    std::vector<std::pair<int, int>> cands;
    const int n = pred->predict_cold_misses(d_x_f32, M, d_slot_table_, stream, cands, /*max_emit=*/16);
    for (int i = 0; i < n; ++i) {
        enqueue_early_lookahead_miss(cands[static_cast<size_t>(i)].first,
                                     cands[static_cast<size_t>(i)].second);
    }
}

void TieqSvq8MoeEngine::enqueue_lookahead_miss(int cur_il, int tgt_il, int eid) {
    if (debug_no_evict_ || tgt_il < 0 || tgt_il >= cfg_.n_layers || eid < 0 || eid >= cfg_.n_experts) return;
    constexpr size_t kMaxLaQueueDepth = 12;
    const int E = cfg_.n_experts;
    const size_t flat = static_cast<size_t>(tgt_il) * E + eid;
    const int bank = tgt_il & 1;
    {
        std::lock_guard<std::mutex> lk(la_mu_);
        if (m_slot_table_[flat] >= 0 || la_inflight_slot_[flat] >= 0) return;
        for (int bi = 0; bi < kTieqLaScratchPerBank; ++bi) {
            if (la_scratch_[bank][bi].layer == tgt_il && la_scratch_[bank][bi].eid == eid) return;
        }
        if (la_queue_.size() >= kMaxLaQueueDepth) return;

        // M2 は 95% 適合率！再出現エキスパート (miss_seen_count >= 1) は CLOCK 昇格、
        // 単発 (== 0) は 'HOTM' を一切駆逐せず偶数/奇数ダブルバンクの専用スクラッチ枠へ先読み！
        if (miss_seen_count_[flat] >= 1) {
            int ev_l = -1, ev_e = -1;
            const int next_il = (cur_il + 1) % cfg_.n_layers;
            const int sl = admit_or_evict_clock_locked(tgt_il, eid, cur_il, next_il, /*cold_only=*/false, ev_l, ev_e);
            if (sl >= 0) {
                if (ev_l >= 0 && ev_e >= 0) {
                    m_slot_table_[static_cast<size_t>(ev_l) * E + ev_e] = -1;
                    __sync_synchronize();
                }
                slot_pinned_io_[static_cast<size_t>(sl)] = 1;
                la_inflight_slot_[flat] = sl;
                la_queue_.push_back({tgt_il, eid, sl, true, false, -1, -1, -1, 0, 0});
                ++stat_la_submitted_;
                la_cv_.notify_one();
                return;
            }
        }

        // 'HOTM' 無駆逐スクラッチ先読み (slots n_resident_slots_ + 32 + bank*8 + bi)
        int free_bi = -1;
        for (int bi = 0; bi < kTieqLaScratchPerBank; ++bi) {
            if (!la_scratch_[bank][bi].inflight && la_scratch_[bank][bi].layer != tgt_il) {
                free_bi = bi;
                break;
            }
        }
        if (free_bi < 0) return;
        const int sl = n_resident_slots_ + 32 + bank * kTieqLaScratchPerBank + free_bi;
        la_scratch_[bank][free_bi] = {tgt_il, eid, true};
        la_inflight_slot_[flat] = sl;
        la_queue_.push_back({tgt_il, eid, sl, true, true, bank, free_bi, -1, 0, 0});
        ++stat_la_submitted_;
    }
    la_cv_.notify_one();
}

void TieqSvq8MoeEngine::io_worker_loop(int worker_idx) {
    while (true) {
        IoJob job{};
        {
            std::unique_lock<std::mutex> lk(la_mu_);
            auto total_fg_busy = [this]() -> int {
                int tot = fg_pending_;
                for (int s = 0; s < kTieqMaxOooSlots; ++s) {
                    tot += fg_pending_slot_[s];
                }
                return tot;
            };
            auto can_take_la = [this, &total_fg_busy]() -> bool {
                if (la_queue_.empty()) return false;
                const int fg_n = total_fg_busy();
                if (fg_n == 0) return true;
                if (nonblock_la_) return la_active_count_ < 4;
                // QD-Adaptive Early Prefetch: fill idle NVMe channel when FG tail drops below la_qd_target_
                return (la_qd_target_ > 0) && (fg_n + la_active_count_ < la_qd_target_);
            };
            la_cv_.wait(lk, [this, &can_take_la]() {
                return la_stop_ || !fg_queue_.empty() || can_take_la();
            });
            if (la_stop_ && fg_queue_.empty() && la_queue_.empty()) break;
            if (!fg_queue_.empty()) {
                job = fg_queue_.front();
                fg_queue_.pop_front();
            } else if (can_take_la()) {
                job = la_queue_.front();
                la_queue_.pop_front();
                ++la_active_count_;
            } else {
                continue;
            }
        }

        const bool ok = pread_expert_to_slot_coherent(job.il, job.eid, job.slot, worker_idx, job.byte_off, job.byte_len);
        __sync_synchronize();

        if (!job.is_la) {
            bool notify = false;
            {
                std::lock_guard<std::mutex> lk(la_mu_);
                if (job.fg_slot >= 0 && job.fg_slot < kTieqMaxOooSlots) {
                    if (--fg_pending_slot_[job.fg_slot] == 0) notify = true;
                } else {
                    if (--fg_pending_ == 0) notify = true;
                }
            }
            if (notify) {
                la_done_cv_.notify_all();
                la_cv_.notify_all();
            } else if (nonblock_la_ || la_qd_target_ > 0) {
                la_cv_.notify_one();
            }
        } else {
            {
                std::lock_guard<std::mutex> lk(la_mu_);
                const size_t flat = static_cast<size_t>(job.il) * cfg_.n_experts + job.eid;
                if (job.la_is_scratch) {
                    if (job.la_bank == 2 && job.la_idx >= 0 && job.la_idx < kTieqEarlyLaScratchCap) {
                        early_la_scratch_[job.la_idx].inflight = false;
                        if (!ok) {
                            early_la_scratch_[job.la_idx].layer = -1;
                            early_la_scratch_[job.la_idx].eid   = -1;
                        }
                    } else if (job.la_bank >= 0 && job.la_bank < 2 &&
                               job.la_idx >= 0 && job.la_idx < kTieqLaScratchPerBank) {
                        la_scratch_[job.la_bank][job.la_idx].inflight = false;
                        if (!ok) {
                            la_scratch_[job.la_bank][job.la_idx].layer = -1;
                            la_scratch_[job.la_bank][job.la_idx].eid   = -1;
                        }
                    }
                } else {
                    if (ok) {
                        m_slot_table_[flat] = job.slot;
                        m_slot_ref_bit_[job.slot] = 1;
                    } else {
                        slot_owner_layer_[static_cast<size_t>(job.slot)] = -1;
                        slot_owner_eid_[static_cast<size_t>(job.slot)]   = -1;
                        m_slot_ref_bit_[job.slot] = 0;
                    }
                    slot_pinned_io_[static_cast<size_t>(job.slot)] = 0;
                }
                la_inflight_slot_[flat] = -1;
                --la_active_count_;
            }
            la_done_cv_.notify_all();
        }
    }
}

void TieqSvq8MoeEngine::launch_spec_collect_la_misses(
    int tgt_il,
    const float* d_spec_ffn_norm_f32,
    const __nv_bfloat16* d_tgt_gate_w,
    const float* d_tgt_bias,
    int M,
    cudaStream_t stream) {

    const int E = cfg_.n_experts;
    const int H = cfg_.n_embd;
    constexpr int kSpecTopK = 6;  // M2 Top-6 (v>=1): 95.4% 再現率 / 94.9% 適合率!
    launch_gpu_router_topk(d_spec_ffn_norm_f32, d_tgt_gate_w, d_tgt_bias,
                           d_la_top_ids_, d_la_top_weights_,
                           M, E, H, kSpecTopK,
                           cfg_.expert_weights_norm, cfg_.expert_weights_scale, stream);
    kernel_tieq_collect_la_misses<<<1, 32, 0, stream>>>(
        d_la_top_ids_, d_slot_table_ + static_cast<size_t>(tgt_il) * E,
        d_doorbell_, tgt_il, M, kSpecTopK, E, /*min_votes=*/1, kTieqMaxLaPerLayer);
}

bool TieqSvq8MoeEngine::forward_decode_gpu_driven_begin(
    int il,
    const __nv_bfloat16* d_gate_inp_w,
    const float* d_exp_bias,
    const float* d_x_norm_f32,
    int M,
    float /*clamp_limit*/,
    cudaStream_t stream) {

    const int E     = cfg_.n_experts;
    const int H     = cfg_.n_embd;
    const int top_k = cfg_.n_experts_used;
    const int total_pairs = M * top_k;

    // 1) GPU ルータ (BF16 + sqrt(softplus) + bias + Top-6)
    if (profile_detail_) cudaEventRecord(ev_prof_a_, stream);
    launch_gpu_router_topk(d_x_norm_f32, d_gate_inp_w, d_exp_bias,
                           d_top_ids_, d_top_weights_,
                           M, E, H, top_k,
                           cfg_.expert_weights_norm, cfg_.expert_weights_scale, stream);

    // 2) GPU 内ヒットテーブル参照＋ m=1..6 バケット分割＋ゼロコピードアベル書込
    kernel_tieq_bucket_hits_misses<<<1, 32, 0, stream>>>(
        d_top_ids_, d_slot_table_ + static_cast<size_t>(il) * E, d_slot_ref_bit_,
        d_hit_buckets_, d_doorbell_, M, top_k, E);

    // ドアベル書込完了イベントを記録（100% 常駐・ゼロ同期パスでは記録すら不要！）
    cudaEventRecord(ev_doorbell_, stream);
    if (profile_detail_) {
        cudaEventRecord(ev_prof_b_, stream);
        cudaEventSynchronize(ev_prof_b_);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev_prof_a_, ev_prof_b_);
        stat_router_ms_ += static_cast<double>(ms);
    }

    // 3) 同期ゼロで入力 FWHT64 + 出力ゼロ初期化を先行投入
    const int n_warps = M * (H >> 6);
    kernel_sd_fwht64<true><<<(n_warps + 7) / 8, 256, 0, stream>>>(
        d_x_norm_f32, nullptr, d_x_rot_h2_, M, H);

    cudaMemsetAsync(d_out_rot_, 0, static_cast<size_t>(total_pairs) * H * sizeof(float), stream);
    return true;
}

void TieqSvq8MoeEngine::finish_stage_all_resident_zero_sync(
    float* d_moe_out_f32, int M, float clamp_limit, cudaStream_t stream) {

    const int H     = cfg_.n_embd;
    const int top_k = cfg_.n_experts_used;
    const int max_bm = std::min(M, kTieqSvq8MaxBucketM);

    // GPU 間接起動: 各バケット bm=1..min(M,6) の実ジョブ数は GPU メモリ d_doorbell_->n_hit_by_m[bm]
    // をカーネル先頭で直接参照するため、CPU 同期バブルは 0 回！
    for (int bm = 1; bm <= max_bm; ++bm) {
        const int max_grid_x = std::min(kTieqSvq8MaxJobsPerBkt, (M * top_k) / bm);
        if (max_grid_x <= 0) continue;
        // GB10 48-SM を満杯にしつつ、余剰ブロックは 2 サイクルで即 return させる最適 CTA 数
        const int ctas = (bm == 1 && M == 1) ? 8
                       : (bm == 1) ? 6
                       : (bm == 2) ? 8
                       : 12;
        const int32_t* n_dev = &d_doorbell_->n_hit_by_m[bm];
        switch (bm) {
            case 1: launch_svq8_bucket<1>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                          d_hit_buckets_->by_m[1], n_dev, max_grid_x, ctas, d_x_rot_h2_, d_out_rot_, stream); break;
            case 2: launch_svq8_bucket<2>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                          d_hit_buckets_->by_m[2], n_dev, max_grid_x, ctas, d_x_rot_h2_, d_out_rot_, stream); break;
            case 3: launch_svq8_bucket<3>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                          d_hit_buckets_->by_m[3], n_dev, max_grid_x, ctas, d_x_rot_h2_, d_out_rot_, stream); break;
            case 4: launch_svq8_bucket<4>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                          d_hit_buckets_->by_m[4], n_dev, max_grid_x, ctas, d_x_rot_h2_, d_out_rot_, stream); break;
            case 5: launch_svq8_bucket<5>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                          d_hit_buckets_->by_m[5], n_dev, max_grid_x, ctas, d_x_rot_h2_, d_out_rot_, stream); break;
            case 6: launch_svq8_bucket<6>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                          d_hit_buckets_->by_m[6], n_dev, max_grid_x, ctas, d_x_rot_h2_, d_out_rot_, stream); break;
            default: break;
        }
    }

    // 回転空間内で重み付き Top-K 合算 -> 逆 FWHT64（トークンあたり 1 回）
    const dim3 rgrid((H + 255) / 256, M, 1);
    kernel_moe_weighted_reduce<<<rgrid, 256, 0, stream>>>(
        d_out_rot_, d_top_weights_, d_reduced_rot_, M, top_k, H);
    const int n_warps = M * (H >> 6);
    kernel_sd_fwht64<false><<<(n_warps + 7) / 8, 256, 0, stream>>>(
        d_reduced_rot_, d_moe_out_f32, nullptr, M, H);

    stat_hit_exps_ += static_cast<uint64_t>(M * top_k);
}

int TieqSvq8MoeEngine::finish_stage_sync_doorbell() {
    cudaEventSynchronize(ev_doorbell_);
    return m_doorbell_->n_miss_exps;
}

void TieqSvq8MoeEngine::finish_stage_launch_hits(
    int /*il*/, int M, float clamp_limit, cudaStream_t stream, int& out_n_misses,
    bool already_synced) {

    const int H     = cfg_.n_embd;
    const int top_k = cfg_.n_experts_used;

    if (!already_synced) {
        cudaEventSynchronize(ev_doorbell_);
    }

    if (profile_detail_) cudaEventRecord(ev_prof_a_, stream);
    int n_hits_layer = 0;
    for (int bm = 1; bm <= kTieqSvq8MaxBucketM; ++bm) {
        const int nj = m_doorbell_->n_hit_by_m[bm];
        if (nj <= 0) continue;
        n_hits_layer += nj;
        stat_bkt_hits_[bm] += static_cast<uint64_t>(nj);
        const int ctas = debug_sync_miss_ ? 1 : choose_gb10_wave_ctas(nj, ctas_per_exp_);
        switch (bm) {
            case 1: launch_svq8_bucket<1>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                          d_hit_buckets_->by_m[1], nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream); break;
            case 2: launch_svq8_bucket<2>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                          d_hit_buckets_->by_m[2], nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream); break;
            case 3: launch_svq8_bucket<3>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                          d_hit_buckets_->by_m[3], nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream); break;
            case 4: launch_svq8_bucket<4>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                          d_hit_buckets_->by_m[4], nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream); break;
            case 5: launch_svq8_bucket<5>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                          d_hit_buckets_->by_m[5], nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream); break;
            case 6: launch_svq8_bucket<6>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                          d_hit_buckets_->by_m[6], nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream); break;
            default: break;
        }
    }
    if (profile_detail_) {
        cudaEventRecord(ev_prof_b_, stream);
        cudaEventSynchronize(ev_prof_b_);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev_prof_a_, ev_prof_b_);
        stat_svq8_ms_ += static_cast<double>(ms);
    }
    out_n_misses = m_doorbell_->n_miss_exps;
    stat_hit_exps_  += static_cast<uint64_t>(n_hits_layer);
    stat_miss_exps_ += static_cast<uint64_t>(out_n_misses);

    if (d_hit_only_moe_out_ != nullptr) {
        const dim3 rgrid((H + 255) / 256, M, 1);
        kernel_moe_weighted_reduce<<<rgrid, 256, 0, stream>>>(
            d_out_rot_, d_top_weights_, d_reduced_rot_, M, top_k, H);
        const int n_warps_ho = M * (H >> 6);
        kernel_sd_fwht64<false><<<(n_warps_ho + 7) / 8, 256, 0, stream>>>(
            d_reduced_rot_, d_hit_only_moe_out_, nullptr, M, H);
    }
}

void TieqSvq8MoeEngine::finish_stage_emit_hit_only_moe(int M, float* d_dst, cudaStream_t stream) {
    const int H     = cfg_.n_embd;
    const int top_k = cfg_.n_experts_used;
    const dim3 rgrid((H + 255) / 256, M, 1);
    kernel_moe_weighted_reduce<<<rgrid, 256, 0, stream>>>(
        d_out_rot_, d_top_weights_, d_reduced_rot_, M, top_k, H);
    const int n_warps_ho = M * (H >> 6);
    kernel_sd_fwht64<false><<<(n_warps_ho + 7) / 8, 256, 0, stream>>>(
        d_reduced_rot_, d_dst, nullptr, M, H);
}

void TieqSvq8MoeEngine::finish_stage_enqueue_doorbell_la(int cur_il) {
    const int n_la = std::min(m_doorbell_->n_la_misses, kTieqMaxLaPerLayer * 2);
    for (int li = 0; li < n_la; ++li) {
        enqueue_lookahead_miss(cur_il, m_doorbell_->la_target_layer[li], m_doorbell_->la_exp_ids[li]);
    }
}

void TieqSvq8MoeEngine::finish_stage_prepare_and_submit_fg(
    int il, int n_misses, int& io_M,
    std::vector<int>& target_slots,
    std::vector<int>& read_mis,
    std::vector<int>& inflight_mis,
    std::vector<int>& admitted_mis) {

    const int prev_il = (il + cfg_.n_layers - 1) % cfg_.n_layers;
    const int next_il = (il + 1) % cfg_.n_layers;
    const int E       = cfg_.n_experts;
    const int n_use   = std::min(n_misses, 32);
    const int bank    = il & 1;

    target_slots.assign(static_cast<size_t>(n_use), -1);
    read_mis.clear(); read_mis.reserve(static_cast<size_t>(n_use));
    inflight_mis.clear(); inflight_mis.reserve(static_cast<size_t>(n_use));
    admitted_mis.clear(); admitted_mis.reserve(static_cast<size_t>(n_use));

    {
        std::lock_guard<std::mutex> lk(la_mu_);

        // Mid-Flight Speculative Trim (100% ロスレス):
        int eff_M = io_M;
        int min_tok_for_miss[32];
        for (int mi = 0; mi < n_use; ++mi) {
            int mt = io_M;
            const int cnt = m_doorbell_->miss_pair_counts[mi];
            for (int ci = 0; ci < cnt; ++ci) {
                const int tk = m_doorbell_->miss_tok_idx[mi][ci];
                if (tk < mt) mt = tk;
            }
            min_tok_for_miss[mi] = mt;
        }

        if (mid_trim_enabled_ && trim_confs_ != nullptr && eff_M > mid_trim_min_m_ && eff_M <= kGpuFusedMaxM) {
            int new_nvme_for_k[kGpuFusedMaxM + 1] = {};
            for (int mi = 0; mi < n_use; ++mi) {
                const int eid = m_doorbell_->miss_exp_ids[mi];
                const size_t flat = static_cast<size_t>(il) * E + eid;
                if (m_slot_table_[flat] >= 0 || la_inflight_slot_[flat] >= 0) continue;
                bool in_scr = false;
                for (int bi = 0; bi < kTieqLaScratchPerBank; ++bi) {
                    if (la_scratch_[bank][bi].layer == il && la_scratch_[bank][bi].eid == eid) {
                        in_scr = true;
                        break;
                    }
                }
                if (in_scr) continue;
                const int mt = min_tok_for_miss[mi];
                for (int k = mid_trim_min_m_; k <= eff_M; ++k) {
                    if (mt < k) ++new_nvme_for_k[k];
                }
            }

            float e_tok[kGpuFusedMaxM + 1] = {};
            e_tok[1] = 1.0f;
            float cum_p = 1.0f;
            for (int k = 2; k <= eff_M; ++k) {
                const int ci = k - 2;
                const float pc = (ci < trim_n_confs_) ? std::max(0.05f, std::min(0.99f, trim_confs_[ci])) : 0.65f;
                cum_p *= pc;
                e_tok[k] = e_tok[k - 1] + cum_p;
            }

            const int rem_layers = std::max(0, cfg_.n_layers - 1 - il);
            const float base_ms  = 74.0f;
            const float ms_per_exp = 2.15f;
            const float t_full = base_ms + static_cast<float>(new_nvme_for_k[eff_M]) * ms_per_exp
                               + mid_trim_future_ms_ * static_cast<float>(rem_layers) * static_cast<float>(eff_M - 1);
            const float score_full = e_tok[eff_M] / std::max(t_full, 1.0f);
            int best_k = eff_M;
            float best_score = score_full * 1.02f;
            for (int k = mid_trim_min_m_; k < eff_M; ++k) {
                if (new_nvme_for_k[k] >= new_nvme_for_k[eff_M]) continue;
                const float t_k = base_ms + static_cast<float>(new_nvme_for_k[k]) * ms_per_exp
                                + mid_trim_future_ms_ * static_cast<float>(rem_layers) * static_cast<float>(k - 1);
                const float sc = e_tok[k] / std::max(t_k, 1.0f);
                if (sc > best_score) {
                    best_score = sc;
                    best_k = k;
                }
            }
            if (best_k < eff_M) {
                stat_trim_events_ += 1;
                stat_trim_saved_misses_ += static_cast<uint64_t>(new_nvme_for_k[eff_M] - new_nvme_for_k[best_k]);
                eff_M = best_k;
                io_M  = eff_M;
            }
        }

        for (int mi = 0; mi < n_use; ++mi) {
            if (min_tok_for_miss[mi] >= eff_M) {
                continue;
            }
            const int eid = m_doorbell_->miss_exp_ids[mi];
            const size_t flat = static_cast<size_t>(il) * E + eid;
            if (m_slot_table_[flat] >= 0) {
                const int sl = m_slot_table_[flat];
                target_slots[static_cast<size_t>(mi)] = sl;
                if (m_slot_ref_bit_[sl] < 3) m_slot_ref_bit_[sl] = static_cast<uint8_t>(m_slot_ref_bit_[sl] + 1);
                ++stat_la_hits_;
                continue;
            }
            // M2 専用スクラッチ先読みバンク (偶数/奇数) を確認！('HOTM' 無駆逐ヒット!)
            int scr_slot = -1;
            bool scr_inflight = false;
            bool from_early = false;
            for (int bi = 0; bi < kTieqLaScratchPerBank; ++bi) {
                if (la_scratch_[bank][bi].layer == il && la_scratch_[bank][bi].eid == eid) {
                    scr_slot     = n_resident_slots_ + 32 + bank * kTieqLaScratchPerBank + bi;
                    scr_inflight = la_scratch_[bank][bi].inflight;
                    break;
                }
            }
            if (scr_slot < 0) {
                for (int bi = 0; bi < kTieqEarlyLaScratchCap; ++bi) {
                    if (early_la_scratch_[bi].layer == il && early_la_scratch_[bi].eid == eid) {
                        scr_slot     = n_resident_slots_ + 32 + 2 * kTieqLaScratchPerBank + bi;
                        scr_inflight = early_la_scratch_[bi].inflight;
                        from_early   = true;
                        break;
                    }
                }
            }
            if (from_early && !scr_inflight) {
                ++stat_early_la_hits_;
            }
            if (scr_slot >= 0) {
                if (miss_seen_count_[flat] < 255) ++miss_seen_count_[flat];
                target_slots[static_cast<size_t>(mi)] = scr_slot;
                if (!scr_inflight) {
                    ++stat_la_hits_;
                } else {
                    inflight_mis.push_back(mi);
                }
                continue;
            }
            if (la_inflight_slot_[flat] >= 0) {
                inflight_mis.push_back(mi);
                continue;
            }

            if (miss_seen_count_[flat] < 255) ++miss_seen_count_[flat];
            int sl = -1;
            if (!debug_no_evict_ && miss_seen_count_[flat] >= 2) {
                int ev_l = -1, ev_e = -1;
                sl = admit_or_evict_clock_locked(il, eid, prev_il, next_il, /*cold_only=*/false, ev_l, ev_e);
                if (sl >= 0) {
                    if (ev_l >= 0 && ev_e >= 0) {
                        m_slot_table_[static_cast<size_t>(ev_l) * E + ev_e] = -1;
                        __sync_synchronize();
                    }
                    slot_pinned_io_[static_cast<size_t>(sl)] = 1;
                    target_slots[static_cast<size_t>(mi)] = sl;
                    admitted_mis.push_back(mi);
                }
            }
            if (sl < 0) {
                target_slots[static_cast<size_t>(mi)] = n_resident_slots_ + mi;
            }
            read_mis.push_back(mi);
        }

        // 真の新規ミスを即座に非ブロッキング投入（この直後に GPU で M2 を並列実行！）
        const int n_read = static_cast<int>(read_mis.size());
        if (n_read > 0) {
            const int n_stripes = (n_read == 1 && (slot_bytes_ % (8u * 4096u) == 0)) ? 8
                                : (n_read == 2 && (slot_bytes_ % (4u * 4096u) == 0)) ? 4 : 1;
            const size_t stripe_bytes = slot_bytes_ / static_cast<size_t>(n_stripes);
            fg_pending_ += n_read * n_stripes;
            for (int ri = 0; ri < n_read; ++ri) {
                const int mi  = read_mis[static_cast<size_t>(ri)];
                const int eid = m_doorbell_->miss_exp_ids[mi];
                const int sl  = target_slots[static_cast<size_t>(mi)];
                for (int si = 0; si < n_stripes; ++si) {
                    fg_queue_.push_back({il, eid, sl, false, false, -1, -1, -1,
                                         static_cast<size_t>(si) * stripe_bytes,
                                         (n_stripes > 1) ? stripe_bytes : 0u});
                }
            }
        }
    }
    if (!read_mis.empty()) {
        la_cv_.notify_all();
    }
}

void TieqSvq8MoeEngine::finish_stage_complete_misses_and_reduce(
    int il, float* d_moe_out_f32, int M, float clamp_limit, cudaStream_t stream,
    int n_misses,
    std::vector<int>& target_slots,
    const std::vector<int>& read_mis,
    const std::vector<int>& inflight_mis,
    const std::vector<int>& admitted_mis,
    const std::chrono::steady_clock::time_point& tio0) {

    const int H     = cfg_.n_embd;
    const int top_k = cfg_.n_experts_used;
    const int E     = cfg_.n_experts;

    if (n_misses > 0) {
        if (debug_sync_miss_) cudaStreamSynchronize(stream);
        const int n_use = std::min(n_misses, 32);

        if (!read_mis.empty()) {
            std::unique_lock<std::mutex> lk(la_mu_);
            la_done_cv_.wait(lk, [this]() { return fg_pending_ == 0; });
        }
        __sync_synchronize();

        std::vector<int> fallback_mis;
        {
            std::unique_lock<std::mutex> lk(la_mu_);
            for (int mi : admitted_mis) {
                const int eid = m_doorbell_->miss_exp_ids[mi];
                const int sl  = target_slots[static_cast<size_t>(mi)];
                const size_t flat = static_cast<size_t>(il) * E + eid;
                m_slot_table_[flat] = sl;
                slot_pinned_io_[static_cast<size_t>(sl)] = 0;
            }
            if (!inflight_mis.empty()) {
                la_cv_.notify_all();
            }
            for (int mi : inflight_mis) {
                const int eid = m_doorbell_->miss_exp_ids[mi];
                const size_t flat = static_cast<size_t>(il) * E + eid;
                la_done_cv_.wait(lk, [&]() { return la_inflight_slot_[flat] < 0; });
                if (m_slot_table_[flat] >= 0) {
                    const int sl = m_slot_table_[flat];
                    target_slots[static_cast<size_t>(mi)] = sl;
                    if (m_slot_ref_bit_[sl] < 3) m_slot_ref_bit_[sl] = static_cast<uint8_t>(m_slot_ref_bit_[sl] + 1);
                    ++stat_la_hits_;
                } else if (target_slots[static_cast<size_t>(mi)] >= n_resident_slots_ + 32) {
                    // スクラッチ先読み完了確認
                    const int bank = il & 1;
                    bool ok_scr = false;
                    for (int bi = 0; bi < kTieqLaScratchPerBank; ++bi) {
                        if (la_scratch_[bank][bi].layer == il && la_scratch_[bank][bi].eid == eid) {
                            ok_scr = true;
                            break;
                        }
                    }
                    if (!ok_scr) {
                        for (int bi = 0; bi < kTieqEarlyLaScratchCap; ++bi) {
                            if (early_la_scratch_[bi].layer == il && early_la_scratch_[bi].eid == eid) {
                                ok_scr = true;
                                ++stat_early_la_hits_;
                                break;
                            }
                        }
                    }
                    if (ok_scr) {
                        ++stat_la_hits_;
                    } else {
                        target_slots[static_cast<size_t>(mi)] = n_resident_slots_ + mi;
                        fallback_mis.push_back(mi);
                    }
                } else {
                    target_slots[static_cast<size_t>(mi)] = n_resident_slots_ + mi;
                    fallback_mis.push_back(mi);
                }
            }
        }
        if (!fallback_mis.empty()) {
            {
                std::lock_guard<std::mutex> lk(la_mu_);
                fg_pending_ += static_cast<int>(fallback_mis.size());
                for (int mi : fallback_mis) {
                    fg_queue_.push_back({il, m_doorbell_->miss_exp_ids[mi], target_slots[static_cast<size_t>(mi)],
                                         false, false, -1, -1, -1, 0, 0});
                }
            }
            la_cv_.notify_all();
            std::unique_lock<std::mutex> lk(la_mu_);
            la_done_cv_.wait(lk, [this]() { return fg_pending_ == 0; });
        }

        stat_miss_io_ms_ += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tio0).count();

        GpuFusedExpertJob* m_layer_jobs = m_miss_jobs_ + static_cast<size_t>(il) * kMaxMissDoorbellExps;
        GpuFusedExpertJob* d_layer_jobs = d_miss_jobs_ + static_cast<size_t>(il) * kMaxMissDoorbellExps;
        std::vector<GpuFusedExpertJob> miss_by_m[kTieqSvq8MaxBucketM + 1];
        for (int mi = 0; mi < n_use; ++mi) {
            const int slot = target_slots[static_cast<size_t>(mi)];
            if (slot < 0) continue;
            const int cnt = m_doorbell_->miss_pair_counts[mi];
            int kept_pairs[kGpuFusedMaxM * 6];
            int kept_toks[kGpuFusedMaxM * 6];
            int kept_n = 0;
            for (int ci = 0; ci < cnt; ++ci) {
                const int tk = m_doorbell_->miss_tok_idx[mi][ci];
                if (tk < M) {
                    kept_pairs[kept_n] = m_doorbell_->miss_pair_idx[mi][ci];
                    kept_toks[kept_n]  = tk;
                    ++kept_n;
                }
            }
            int off = 0;
            while (off < kept_n) {
                const int bm = (kept_n - off > kTieqSvq8MaxBucketM) ? kTieqSvq8MaxBucketM : (kept_n - off);
                GpuFusedExpertJob job{};
                job.slot = slot;
                job.m    = bm;
                for (int ci = 0; ci < bm; ++ci) {
                    job.pair_idx[ci] = kept_pairs[off + ci];
                    job.tok_idx[ci]  = kept_toks[off + ci];
                }
                miss_by_m[bm].push_back(job);
                off += bm;
            }
        }

        int flat_n = 0;
        for (int bm = 1; bm <= kTieqSvq8MaxBucketM; ++bm) {
            for (const auto& jb : miss_by_m[bm]) {
                if (flat_n < kMaxMissDoorbellExps) {
                    m_layer_jobs[flat_n++] = jb;
                }
            }
        }
        if (flat_n > 0) {
            cudaMemcpyAsync(d_layer_jobs, m_layer_jobs,
                            static_cast<size_t>(flat_n) * sizeof(GpuFusedExpertJob),
                            cudaMemcpyHostToDevice, stream);
        }

        int d_off = 0;
        for (int bm = 1; bm <= kTieqSvq8MaxBucketM; ++bm) {
            const int nj = static_cast<int>(miss_by_m[bm].size());
            if (nj == 0) continue;
            const int ctas = debug_sync_miss_ ? 1 : choose_gb10_wave_ctas(nj, ctas_per_exp_);
            switch (bm) {
                case 1: launch_svq8_bucket<1>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                              d_layer_jobs + d_off, nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream); break;
                case 2: launch_svq8_bucket<2>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                              d_layer_jobs + d_off, nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream); break;
                case 3: launch_svq8_bucket<3>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                              d_layer_jobs + d_off, nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream); break;
                case 4: launch_svq8_bucket<4>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                              d_layer_jobs + d_off, nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream); break;
                case 5: launch_svq8_bucket<5>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                              d_layer_jobs + d_off, nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream); break;
                case 6: launch_svq8_bucket<6>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                              d_layer_jobs + d_off, nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream); break;
                default: break;
            }
            d_off += nj;
        }
        if (debug_sync_miss_) cudaStreamSynchronize(stream);
    }

    // 4) 重み付き合算（回転空間内）＋ 逆 FWHT64（トークンあたり 1 回のみ！）
    const dim3 rgrid((H + 255) / 256, M, 1);
    kernel_moe_weighted_reduce<<<rgrid, 256, 0, stream>>>(
        d_out_rot_, d_top_weights_, d_reduced_rot_, M, top_k, H);
    const int n_warps = M * (H >> 6);
    kernel_sd_fwht64<false><<<(n_warps + 7) / 8, 256, 0, stream>>>(
        d_reduced_rot_, d_moe_out_f32, nullptr, M, H);
}

bool TieqSvq8MoeEngine::forward_prefill_onepass(
    int il,
    const __nv_bfloat16* d_gate_inp_w,
    const float* d_exp_bias,
    const float* d_x_norm_f32,
    float* d_moe_out_f32,
    int M,
    float clamp_limit,
    cudaStream_t stream) {

    const int E     = cfg_.n_experts;
    const int H     = cfg_.n_embd;
    const int top_k = cfg_.n_experts_used;
    const int total_pairs = M * top_k;

    // プリフィル開始前にバックグラウンド先読み I/O をすべて完了させ、スクラッチ先読みバンクも無効化
    if (!all_resident_) {
        drain_lookahead();
        std::lock_guard<std::mutex> lk(la_mu_);
        for (int b = 0; b < 2; ++b) {
            for (int bi = 0; bi < kTieqLaScratchPerBank; ++bi) {
                la_scratch_[b][bi] = {-1, -1, false};
            }
        }
        for (int bi = 0; bi < kTieqEarlyLaScratchCap; ++bi) {
            early_la_scratch_[bi] = {-1, -1, false};
        }
    }

    // 1) GPU ルータ＋全トークン入力 FWHT64
    launch_gpu_router_topk(d_x_norm_f32, d_gate_inp_w, d_exp_bias,
                           d_top_ids_, d_top_weights_,
                           M, E, H, top_k,
                           cfg_.expert_weights_norm, cfg_.expert_weights_scale, stream);
    const int n_warps = M * (H >> 6);
    kernel_sd_fwht64<true><<<(n_warps + 7) / 8, 256, 0, stream>>>(
        d_x_norm_f32, nullptr, d_x_rot_h2_, M, H);
    if (ctas_per_exp_ > 1) {
        cudaMemsetAsync(d_out_rot_, 0, static_cast<size_t>(total_pairs) * H * sizeof(float), stream);
    }

    // 2) 全 M * top_k ペアをホストへコピーし、エキスパート単位で 1-Pass グルーピング
    std::vector<int32_t> h_ids(static_cast<size_t>(total_pairs));
    cudaMemcpyAsync(h_ids.data(), d_top_ids_, static_cast<size_t>(total_pairs) * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    std::vector<std::vector<int32_t>> by_exp(static_cast<size_t>(E));
    for (int p = 0; p < total_pairs; ++p) {
        const int32_t e = h_ids[static_cast<size_t>(p)];
        if (e >= 0 && e < E) by_exp[static_cast<size_t>(e)].push_back(p);
    }

    // 3) 常駐ヒットを 6 ペア単位で一括実行、ミスはスクラッチへ 16 並列 pread して実行（キャッシュ汚染なし）
    std::vector<GpuFusedExpertJob> hit_by_m[kTieqSvq8MaxBucketM + 1];
    std::vector<int> miss_eids;
    for (int e = 0; e < E; ++e) {
        const auto& ps = by_exp[static_cast<size_t>(e)];
        if (ps.empty()) continue;
        const int32_t sl = m_slot_table_[static_cast<size_t>(il) * E + e];
        if (sl >= 0) {
            ++stat_hit_exps_;
            size_t off = 0;
            while (off < ps.size()) {
                const int bm = static_cast<int>(std::min<size_t>(kTieqSvq8MaxBucketM, ps.size() - off));
                GpuFusedExpertJob job{};
                job.slot = sl;
                job.m    = bm;
                for (int ci = 0; ci < bm; ++ci) {
                    job.pair_idx[ci] = ps[off + ci];
                    job.tok_idx[ci]  = ps[off + ci] / top_k;
                }
                hit_by_m[bm].push_back(job);
                off += bm;
            }
        } else {
            ++stat_miss_exps_;
            miss_eids.push_back(e);
        }
    }

    // ダブルバッファ付き非同期ディスパッチ（buf_half = 0 or 1、各 8192 ジョブ枠）
    // GPU で前バッチ計算中に CPU で次バッチの SSD 読込を並列オーバーラップ！
    constexpr int kPfHalfCap = 8192;
    auto dispatch_buckets_async = [&](const std::vector<GpuFusedExpertJob> bkt[kTieqSvq8MaxBucketM + 1], int buf_half) {
        const int base_off = (buf_half & 1) * kPfHalfCap;
        int off = 0;
        int start_off[kTieqSvq8MaxBucketM + 1] = {};
        for (int bm = 1; bm <= kTieqSvq8MaxBucketM; ++bm) {
            start_off[bm] = off;
            const int nj = static_cast<int>(bkt[bm].size());
            if (nj == 0) continue;
            if (off + nj > kPfHalfCap) break;
            std::memcpy(m_pf_jobs_ + base_off + off, bkt[bm].data(), static_cast<size_t>(nj) * sizeof(GpuFusedExpertJob));
            off += nj;
        }
        if (off == 0) return;
        __sync_synchronize();
        for (int bm = 1; bm <= kTieqSvq8MaxBucketM; ++bm) {
            const int nj = static_cast<int>(bkt[bm].size());
            if (nj == 0 || start_off[bm] + nj > kPfHalfCap) continue;
            const int ctas = choose_gb10_wave_ctas(nj, ctas_per_exp_);
            const GpuFusedExpertJob* dp = d_pf_jobs_ + base_off + start_off[bm];
            switch (bm) {
                case 1: launch_svq8_bucket<1>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, dp, nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream); break;
                case 2: launch_svq8_bucket<2>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, dp, nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream); break;
                case 3: launch_svq8_bucket<3>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, dp, nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream); break;
                case 4: launch_svq8_bucket<4>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, dp, nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream); break;
                case 5: launch_svq8_bucket<5>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, dp, nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream); break;
                case 6: launch_svq8_bucket<6>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, dp, nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream); break;
                default: break;
            }
        }
    };

    // 3A) まず常駐ヒットを非同期投入（GPU がヒット計算中に CPU が miss バッチ 0 を先読み！）
    dispatch_buckets_async(hit_by_m, 0);

    // 3B) ダブルバッファ・スクラッチ並列 pread（bank 0/1 と m_pf_jobs_ half 0/1 を交互に使用）
    const int half_bank = kTieqScratchMissSlots / 2;
    const size_t n_miss_batches = (miss_eids.size() + static_cast<size_t>(half_bank) - 1) / static_cast<size_t>(half_bank);
    int cur_buf_half = 0;
    for (size_t b = 0; b < n_miss_batches; ++b) {
        const size_t base = b * static_cast<size_t>(half_bank);
        const int cnt = static_cast<int>(std::min<size_t>(static_cast<size_t>(half_bank), miss_eids.size() - base));
        const int bank_slot0 = n_resident_slots_ + (static_cast<int>(b & 1u) * half_bank);

        // GPU が「ヒット (b==0)」または「前 miss バッチ (b-1, 別バンク)」を実行中に CPU で並列 pread！
        // ただし b >= 2 のときは 2 つ前 (同じ bank_slot0) の GPU 読込完了を待つ（単一ストリームなので前バッチ完了で保証）
        if (b >= 2) {
            cudaStreamSynchronize(stream);
        }
        // 統一常駐 I/O プールへ投入（プリフィル時もスレッド生成ゼロ！）
        {
            std::lock_guard<std::mutex> lk(la_mu_);
            fg_pending_ += cnt;
            for (int i = 0; i < cnt; ++i) {
                fg_queue_.push_back({il, miss_eids[base + i], bank_slot0 + i, false, false, -1, -1, -1, 0, 0});
            }
        }
        la_cv_.notify_all();
        {
            std::unique_lock<std::mutex> lk(la_mu_);
            la_done_cv_.wait(lk, [this]() { return fg_pending_ == 0; });
        }

        // cur_buf_half ^ 1 が空いていることを保証するため、b >= 1 の前バッチ起動後に同期
        if (b >= 1) {
            cudaStreamSynchronize(stream);
        }
        cur_buf_half ^= 1;

        std::vector<GpuFusedExpertJob> miss_bkt[kTieqSvq8MaxBucketM + 1];
        for (int i = 0; i < cnt; ++i) {
            const int eid  = miss_eids[base + i];
            const int slot = bank_slot0 + i;
            const auto& ps = by_exp[static_cast<size_t>(eid)];
            size_t off = 0;
            while (off < ps.size()) {
                const int bm = static_cast<int>(std::min<size_t>(kTieqSvq8MaxBucketM, ps.size() - off));
                GpuFusedExpertJob job{};
                job.slot = slot;
                job.m    = bm;
                for (int ci = 0; ci < bm; ++ci) {
                    job.pair_idx[ci] = ps[off + ci];
                    job.tok_idx[ci]  = ps[off + ci] / top_k;
                }
                miss_bkt[bm].push_back(job);
                off += bm;
            }
        }
        dispatch_buckets_async(miss_bkt, cur_buf_half);
    }
    cudaStreamSynchronize(stream);

    // 4) 重み付き合算＋逆 FWHT64
    const dim3 rgrid((H + 255) / 256, M, 1);
    kernel_moe_weighted_reduce<<<rgrid, 256, 0, stream>>>(
        d_out_rot_, d_top_weights_, d_reduced_rot_, M, top_k, H);
    kernel_sd_fwht64<false><<<(n_warps + 7) / 8, 256, 0, stream>>>(
        d_reduced_rot_, d_moe_out_f32, nullptr, M, H);
    return true;
}

// ============================================================================
// 方法 A: 2-Slot 層 Out-of-Order インタリーブ用 非ブロッキング MoE 実装
// ============================================================================
bool TieqSvq8MoeEngine::ooo_layer_begin_and_launch_hits(
    int slot, int il,
    const __nv_bfloat16* d_gate_inp_w,
    const float* d_exp_bias,
    const float* d_x_norm_f32,
    float* d_moe_out_f32,
    int M, float clamp_limit,
    cudaStream_t stream,
    TieqOooMissState& st) {

    const int E     = cfg_.n_experts;
    const int H     = cfg_.n_embd;
    const int top_k = cfg_.n_experts_used;
    const int total_pairs = M * top_k;

    st.waiting_io = false;
    st.n_misses   = 0;

    launch_gpu_router_topk(d_x_norm_f32, d_gate_inp_w, d_exp_bias,
                           d_top_ids_, d_ooo_top_weights_[slot],
                           M, E, H, top_k,
                           cfg_.expert_weights_norm, cfg_.expert_weights_scale, stream);
    kernel_tieq_bucket_hits_misses<<<1, 32, 0, stream>>>(
        d_top_ids_, d_slot_table_ + static_cast<size_t>(il) * E, d_slot_ref_bit_,
        d_hit_buckets_, d_ooo_doorbell_[slot], M, top_k, E);
    cudaEventRecord(ev_ooo_doorbell_[slot], stream);

    const int n_warps = M * (H >> 6);
    kernel_sd_fwht64<true><<<(n_warps + 7) / 8, 256, 0, stream>>>(
        d_x_norm_f32, nullptr, d_ooo_x_rot_h2_[slot], M, H);
    cudaMemsetAsync(d_ooo_out_rot_[slot], 0, static_cast<size_t>(total_pairs) * H * sizeof(float), stream);

    cudaEventSynchronize(ev_ooo_doorbell_[slot]);
    TieqGpuDoorbell* db = m_ooo_doorbell_[slot];

    int n_hits_layer = 0;
    for (int bm = 1; bm <= kTieqSvq8MaxBucketM; ++bm) {
        const int nj = db->n_hit_by_m[bm];
        if (nj <= 0) continue;
        n_hits_layer += nj;
        stat_bkt_hits_[bm] += static_cast<uint64_t>(nj);
        const int ctas = choose_gb10_wave_ctas(nj, ctas_per_exp_);
        switch (bm) {
            case 1: launch_svq8_bucket<1>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, d_hit_buckets_->by_m[1], nullptr, nj, ctas, d_ooo_x_rot_h2_[slot], d_ooo_out_rot_[slot], stream); break;
            case 2: launch_svq8_bucket<2>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, d_hit_buckets_->by_m[2], nullptr, nj, ctas, d_ooo_x_rot_h2_[slot], d_ooo_out_rot_[slot], stream); break;
            case 3: launch_svq8_bucket<3>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, d_hit_buckets_->by_m[3], nullptr, nj, ctas, d_ooo_x_rot_h2_[slot], d_ooo_out_rot_[slot], stream); break;
            case 4: launch_svq8_bucket<4>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, d_hit_buckets_->by_m[4], nullptr, nj, ctas, d_ooo_x_rot_h2_[slot], d_ooo_out_rot_[slot], stream); break;
            case 5: launch_svq8_bucket<5>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, d_hit_buckets_->by_m[5], nullptr, nj, ctas, d_ooo_x_rot_h2_[slot], d_ooo_out_rot_[slot], stream); break;
            case 6: launch_svq8_bucket<6>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, d_hit_buckets_->by_m[6], nullptr, nj, ctas, d_ooo_x_rot_h2_[slot], d_ooo_out_rot_[slot], stream); break;
            default: break;
        }
    }

    const int n_misses = db->n_miss_exps;
    stat_hit_exps_  += static_cast<uint64_t>(n_hits_layer);
    stat_miss_exps_ += static_cast<uint64_t>(n_misses);

    if (n_misses == 0) {
        const dim3 rgrid((H + 255) / 256, M, 1);
        kernel_moe_weighted_reduce<<<rgrid, 256, 0, stream>>>(
            d_ooo_out_rot_[slot], d_ooo_top_weights_[slot], d_reduced_rot_, M, top_k, H);
        kernel_sd_fwht64<false><<<(n_warps + 7) / 8, 256, 0, stream>>>(
            d_reduced_rot_, d_moe_out_f32, nullptr, M, H);
        return true;
    }

    st.tio0     = std::chrono::steady_clock::now();
    st.n_misses = std::min(n_misses, 32);
    st.target_slots.assign(static_cast<size_t>(st.n_misses), -1);
    st.read_mis.clear();
    st.inflight_mis.clear();
    st.admitted_mis.clear();

    const int prev_il = (il + cfg_.n_layers - 1) % cfg_.n_layers;
    const int next_il = (il + 1) % cfg_.n_layers;
    const int scratch_base = n_resident_slots_ + slot * 32;

    {
        std::lock_guard<std::mutex> lk(la_mu_);
        for (int mi = 0; mi < st.n_misses; ++mi) {
            const int eid = db->miss_exp_ids[mi];
            const size_t flat = static_cast<size_t>(il) * E + eid;
            if (m_slot_table_[flat] >= 0) {
                const int sl = m_slot_table_[flat];
                st.target_slots[static_cast<size_t>(mi)] = sl;
                if (m_slot_ref_bit_[sl] < 3) m_slot_ref_bit_[sl] = static_cast<uint8_t>(m_slot_ref_bit_[sl] + 1);
                continue;
            }
            if (la_inflight_slot_[flat] >= 0) {
                st.inflight_mis.push_back(mi);
                continue;
            }
            if (miss_seen_count_[flat] < 255) ++miss_seen_count_[flat];
            int sl = -1;
            if (!debug_no_evict_ && miss_seen_count_[flat] >= 2) {
                int ev_l = -1, ev_e = -1;
                sl = admit_or_evict_clock_locked(il, eid, prev_il, next_il, /*cold_only=*/false, ev_l, ev_e);
                if (sl >= 0) {
                    if (ev_l >= 0 && ev_e >= 0) {
                        m_slot_table_[static_cast<size_t>(ev_l) * E + ev_e] = -1;
                        __sync_synchronize();
                    }
                    slot_pinned_io_[static_cast<size_t>(sl)] = 1;
                    st.target_slots[static_cast<size_t>(mi)] = sl;
                    st.admitted_mis.push_back(mi);
                }
            }
            if (sl < 0) {
                st.target_slots[static_cast<size_t>(mi)] = scratch_base + mi;
            }
            st.read_mis.push_back(mi);
        }

        const int n_read = static_cast<int>(st.read_mis.size());
        if (n_read > 0) {
            const int n_stripes = (n_read == 1 && (slot_bytes_ % (4u * 4096u) == 0)) ? 4 : 1;
            const size_t stripe_bytes = slot_bytes_ / static_cast<size_t>(n_stripes);
            fg_pending_slot_[slot] += n_read * n_stripes;
            for (int ri = 0; ri < n_read; ++ri) {
                const int mi  = st.read_mis[static_cast<size_t>(ri)];
                const int eid = db->miss_exp_ids[mi];
                const int sl  = st.target_slots[static_cast<size_t>(mi)];
                for (int si = 0; si < n_stripes; ++si) {
                    fg_queue_.push_back({il, eid, sl, false, false, -1, -1, slot,
                                         static_cast<size_t>(si) * stripe_bytes,
                                         (n_stripes > 1) ? stripe_bytes : 0u});
                }
            }
        }
    }
    if (!st.read_mis.empty()) {
        la_cv_.notify_all();
    }
    st.waiting_io = true;
    return true;
}

bool TieqSvq8MoeEngine::ooo_is_io_ready(int slot, const TieqOooMissState& st) {
    if (!st.waiting_io) return true;
    std::lock_guard<std::mutex> lk(la_mu_);
    if (fg_pending_slot_[slot] > 0) return false;
    if (!st.inflight_mis.empty() && (la_active_count_ > 0 || !la_queue_.empty())) return false;
    return true;
}

void TieqSvq8MoeEngine::ooo_wait_any_ready(const TieqOooMissState& st0, const TieqOooMissState& st1) {
    TieqOooMissState arr[2] = {st0, st1};
    int ids[2] = {0, 1};
    ooo_wait_any_ready_n(arr, ids, 2);
}

void TieqSvq8MoeEngine::ooo_wait_any_ready_n(
    const TieqOooMissState* states, const int* active_slots, int n_active) {
    std::unique_lock<std::mutex> lk(la_mu_);
    la_done_cv_.wait(lk, [&]() {
        for (int i = 0; i < n_active; ++i) {
            const int s = active_slots[i];
            if (states[i].waiting_io && fg_pending_slot_[s] == 0 &&
                (states[i].inflight_mis.empty() || (la_active_count_ == 0 && la_queue_.empty()))) {
                return true;
            }
        }
        return false;
    });
}

bool TieqSvq8MoeEngine::ooo_layer_finish_after_io(
    int slot, int il,
    float* d_moe_out_f32,
    int M, float clamp_limit,
    cudaStream_t stream,
    TieqOooMissState& st) {

    const int H     = cfg_.n_embd;
    const int top_k = cfg_.n_experts_used;
    const int E     = cfg_.n_experts;
    TieqGpuDoorbell* db = m_ooo_doorbell_[slot];
    const int scratch_base = n_resident_slots_ + slot * 32;

    __sync_synchronize();
    std::vector<int> fallback_mis;
    {
        std::unique_lock<std::mutex> lk(la_mu_);
        la_done_cv_.wait(lk, [&]() { return fg_pending_slot_[slot] == 0; });
        for (int mi : st.admitted_mis) {
            const int eid = db->miss_exp_ids[mi];
            const int sl  = st.target_slots[static_cast<size_t>(mi)];
            m_slot_table_[static_cast<size_t>(il) * E + eid] = sl;
            slot_pinned_io_[static_cast<size_t>(sl)] = 0;
        }
        for (int mi : st.inflight_mis) {
            const int eid = db->miss_exp_ids[mi];
            const size_t flat = static_cast<size_t>(il) * E + eid;
            la_done_cv_.wait(lk, [&]() { return la_inflight_slot_[flat] < 0; });
            if (m_slot_table_[flat] >= 0) {
                st.target_slots[static_cast<size_t>(mi)] = m_slot_table_[flat];
            } else {
                st.target_slots[static_cast<size_t>(mi)] = scratch_base + mi;
                fallback_mis.push_back(mi);
            }
        }
    }
    if (!fallback_mis.empty()) {
        {
            std::lock_guard<std::mutex> lk(la_mu_);
            fg_pending_slot_[slot] += static_cast<int>(fallback_mis.size());
            for (int mi : fallback_mis) {
                fg_queue_.push_back({il, db->miss_exp_ids[mi], st.target_slots[static_cast<size_t>(mi)],
                                     false, false, -1, -1, slot, 0, 0});
            }
        }
        la_cv_.notify_all();
        std::unique_lock<std::mutex> lk(la_mu_);
        la_done_cv_.wait(lk, [&]() { return fg_pending_slot_[slot] == 0; });
    }

    stat_miss_io_ms_ += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - st.tio0).count();

    std::vector<GpuFusedExpertJob> miss_by_m[kTieqSvq8MaxBucketM + 1];
    for (int mi = 0; mi < st.n_misses; ++mi) {
        const int cnt  = db->miss_pair_counts[mi];
        const int sl   = st.target_slots[static_cast<size_t>(mi)];
        int off = 0;
        while (off < cnt) {
            const int bm = (cnt - off > kTieqSvq8MaxBucketM) ? kTieqSvq8MaxBucketM : (cnt - off);
            GpuFusedExpertJob job{};
            job.slot = sl;
            job.m    = bm;
            for (int ci = 0; ci < bm; ++ci) {
                job.pair_idx[ci] = db->miss_pair_idx[mi][off + ci];
                job.tok_idx[ci]  = db->miss_tok_idx[mi][off + ci];
            }
            miss_by_m[bm].push_back(job);
            off += bm;
        }
    }

    int flat_n = 0;
    for (int bm = 1; bm <= kTieqSvq8MaxBucketM; ++bm) {
        for (const auto& jb : miss_by_m[bm]) {
            if (flat_n < kMaxMissDoorbellExps) {
                m_ooo_miss_jobs_[slot][flat_n++] = jb;
            }
        }
    }
    if (flat_n > 0) {
        cudaMemcpyAsync(d_ooo_miss_jobs_[slot], m_ooo_miss_jobs_[slot],
                        static_cast<size_t>(flat_n) * sizeof(GpuFusedExpertJob),
                        cudaMemcpyHostToDevice, stream);
    }
    int d_off = 0;
    for (int bm = 1; bm <= kTieqSvq8MaxBucketM; ++bm) {
        const int nj = static_cast<int>(miss_by_m[bm].size());
        if (nj == 0) continue;
        const int ctas = choose_gb10_wave_ctas(nj, ctas_per_exp_);
        switch (bm) {
            case 1: launch_svq8_bucket<1>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, d_ooo_miss_jobs_[slot] + d_off, nullptr, nj, ctas, d_ooo_x_rot_h2_[slot], d_ooo_out_rot_[slot], stream); break;
            case 2: launch_svq8_bucket<2>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, d_ooo_miss_jobs_[slot] + d_off, nullptr, nj, ctas, d_ooo_x_rot_h2_[slot], d_ooo_out_rot_[slot], stream); break;
            case 3: launch_svq8_bucket<3>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, d_ooo_miss_jobs_[slot] + d_off, nullptr, nj, ctas, d_ooo_x_rot_h2_[slot], d_ooo_out_rot_[slot], stream); break;
            case 4: launch_svq8_bucket<4>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, d_ooo_miss_jobs_[slot] + d_off, nullptr, nj, ctas, d_ooo_x_rot_h2_[slot], d_ooo_out_rot_[slot], stream); break;
            case 5: launch_svq8_bucket<5>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, d_ooo_miss_jobs_[slot] + d_off, nullptr, nj, ctas, d_ooo_x_rot_h2_[slot], d_ooo_out_rot_[slot], stream); break;
            case 6: launch_svq8_bucket<6>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, d_ooo_miss_jobs_[slot] + d_off, nullptr, nj, ctas, d_ooo_x_rot_h2_[slot], d_ooo_out_rot_[slot], stream); break;
            default: break;
        }
        d_off += nj;
    }

    const dim3 rgrid((H + 255) / 256, M, 1);
    kernel_moe_weighted_reduce<<<rgrid, 256, 0, stream>>>(
        d_ooo_out_rot_[slot], d_ooo_top_weights_[slot], d_reduced_rot_, M, top_k, H);
    const int n_warps = M * (H >> 6);
    kernel_sd_fwht64<false><<<(n_warps + 7) / 8, 256, 0, stream>>>(
        d_reduced_rot_, d_moe_out_f32, nullptr, M, H);
    st.waiting_io = false;
    return true;
}

}  // namespace sd_gpu
