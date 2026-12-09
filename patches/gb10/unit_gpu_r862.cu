// ============================================================================
// KISNnoichigeki R859 — Single-Node UMA Unit-Level SSD Streaming Engine (CUDA)
//   + Batch-Union Multi-Token Unit Deduplication (T = 2..8)
//   + Speculative Verification Demand Budgeting & Zero-Alloc CPU Dedup
// ============================================================================
// このファイルの責務：
//   - 510 GB スパース MoE モデル（DeepSeek-V4.1-Flash 等）の GGML_OP_UNIT_MOE 演算を、
//     GB10 単一 UMA ノード上でサブエキスパート（ニューロンユニット）単位で実行する。
//   - R845 からの R859 拡張（すべて opt-in、既定値は R845/R846a と完全互換）：
//     1. LLAMA_UNIT_GPU_M_DEMAND_MAX_T（既定 1）：
//        T <= max_t の投機デコード検証バッチにも m_demand / w_demand を適用する
//        （長文 prefill T > max_t は従来通り全 M 本を維持）。
//     2. LLAMA_UNIT_GPU_SPEC_DECAY（既定 1.0 = 無効）：
//        投機検証バッチ（2 <= T <= m_demand_max_t）で、確定アンカー t=0 は全量 m_demand、
//        破棄確率が高いドラフト位置 t >= 1 の SSD 要求本数を decay^t で段階圧縮する
//        （キャッシュヒット計算は全 t で M=768 フル使用）。
//     3. LLAMA_UNIT_GPU_BATCH_UNION（既定 0 = 無効、1 = 有効）：
//        2 <= T <= 8 かつ 8 KB MXFP4 パック時に、複数トークン間で重複する (expert, unit)
//        スロットを GPU 上でエキスパート単位に集約（Batch-Union）し、
//        ug_gate_up_union / ug_down_mxfp4_union で 8 KB 重みを LPDDR5X から 1 回だけ
//        読み込んで全該当トークン分を一括計算する（数学的に従来パスと等価）。
//     4. 世代番号付きフラットハッシュ表によるゼロ malloc の CPU ミス重複排除：
//        T > 1 時の std::unordered_map 毎回生成・解放を廃し、assign 時間を圧縮する。
//
// 扱わないこと：
//   - Engram テーブルの直接 I/O（apply_engram_direct_r841.py が担当）。
//   - 区間 CUDA Graph のマルチスロット管理（apply_segment_graph_r859.py が担当）。
//
// 所有権と同期不変条件：
//   - s.arena は mlock 済みの 2 MB Hugepage ホストメモリであり、GB10 GPU から UMA 経由で直接参照する。
//   - ev_lookup は GPU の ug_lookup 完了を保証してから CPU I/O スレッドへ miss リストの読み取りを許可する。
//   - Batch-Union Pass 0 カーネル群は同一ストリーム st 上で ug_lookup の直後に非同期投入され、
//     CPU との追加同期は一切発生しない。
//   - UG_BG_PENDING -> UG_BG_DONE の間は bg_worker のみが s.miss/s.miss_slot/s.ring/s.dedup_* を操作する。
//   - core.bin に登録されたスロット（UG_PIN_CORE）は GCLOCK によって絶対に追い出されない。
// ============================================================================
#include "unit-gpu-r822.cuh"

#include <cuda_fp8.h>
#include <fcntl.h>
#include <liburing.h>
#include <sys/mman.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

// ---------------------------------------------------------------- モデル・ハードウェア定数（単位付き）
static constexpr int     UG_EMBD                    = 5120;
static constexpr int     UG_FF                      = 2304;
static constexpr int     UG_EXPERTS                 = 384;
static constexpr int     UG_LAYERS                  = 64;
static constexpr int     UG_BLOCK                   = 32;
static constexpr int     UG_BLOCK_BYTES             = 17;
static constexpr int     UG_NBLK                    = UG_EMBD / UG_BLOCK;            // 160
static constexpr int     UG_ROW_BYTES               = UG_NBLK * UG_BLOCK_BYTES;      // 2720 B
static constexpr int     UG_DOWN_OFF                = 2 * UG_ROW_BYTES;              // 5440 B
static constexpr int     UG_DOWN_SCALE_OFF          = UG_DOWN_OFF + UG_EMBD;         // 10560 B
static constexpr int     UG_RECORD_FP8              = UG_DOWN_SCALE_OFF + 16;        // 10576 B (R819 FP8 down)
static constexpr int     UG_RECORD_8K               = 8192;                          // 8192 B (R844 4KBx2 MXFP4 down)
static constexpr int     UG_DOWN_FP4_THREADS        = 128;
static constexpr int     UG_DOWN_FP4_BLOCKS_PER_CTA = 32;                            // 160 / 32 = 5 CTA
static constexpr int     UG_SKETCH_FILE_RANK        = 128;
static constexpr int     UG_WARP                    = 32;
static constexpr int     UG_GU_WARPS                = 8;
static constexpr int     UG_DOWN_THREADS            = 256;
static constexpr int     UG_DOWN_PER_THREAD         = 4;
static constexpr int     UG_DOWN_SPLIT              = 8;
static constexpr int     UG_SCORE_THREADS           = 256;
static constexpr int     UG_MEMSET_MINUS_ONE        = 0xFF;
static constexpr int     UG_SCORE_BITS              = 31;
static constexpr int     UG_LOOKUP_THREADS          = 256;
static constexpr int64_t UG_ALIGN                   = 4096;
static constexpr int64_t UG_DEFAULT_GAP_RECORDS     = 0;
static constexpr int64_t UG_MAX_SPAN                = 2 << 20;
static constexpr int     UG_DEFAULT_M               = 256;
static constexpr int     UG_DEFAULT_M_DEMAND        = 0;
static constexpr int     UG_DEFAULT_M_MIN           = 64;
static constexpr int     UG_DEFAULT_M_DEMAND_MAX_T  = 1;     // R859: 既定 1 = R845 互換、投機検証時は 8 等を指定
static constexpr float   UG_DEFAULT_SPEC_DECAY      = 1.0f;  // R859: 既定 1.0 = 減衰なし（完全互換）
static constexpr int     UG_DEFAULT_BATCH_UNION     = 0;     // R859: 既定 0 = 無効（opt-in）
static constexpr int     UG_UNION_MAX_T             = 8;     // R859: Batch-Union が動的 SMEM で対応する最大トークン数 T
static constexpr int     UG_UNION_MAX_GROUP         = 4;     // R859: 1 エキスパートグループあたり最大メンバー数（レジスタスピル防止）
// R861: Blackwell SM_121a ネイティブ MXFP4 Tensor Core + 大規模 Batch-Union 定数（opt-in）
static constexpr int     UG_DEFAULT_TC_UNION        = 0;     // 既定 0 = 無効, 1 = kind::mxf8f6f4 (MXFP4xFP8), 2 = kind::mxf4 (MXFP4xMXFP4)
static constexpr int     UG_DEFAULT_TC_UNION_MIN_T  = 16;    // R861: TC Batch-Union を発動する最小トークン数 T
static constexpr int     UG_TC_MAX_GROUP            = 8;     // 1 エキスパートグループ最大 8 トークン (MMA N=8 ちょうど 1 タイル)
static constexpr int     UG_TC_UNITS_PER_WARP       = 8;     // 1 warp = 8 ユニット = 16 行 (8 gate + 8 up) を M=16 で同時計算
static constexpr int     UG_TC_GU_WARPS             = 4;     // 1 CTA = 4 warps = 32 ユニークユニット
static constexpr int     UG_TC_STAGE_BLKS           = 8;     // 8 ブロック = 128 B/行 (1 キャッシュライン完全コアレスロード)
static constexpr float   UG_FP8_E4M3_MAX            = 448.0f;
static constexpr float   UG_FP4_E2M1_MAX            = 6.0f;
// R862: 全射影 SM_121a TC (G<=16) + Cache-Bonus + 中間層 Mid-TopK 定数（すべて opt-in）
static constexpr int     UG_TC16_MAX_GROUP          = 16;    // R862: Gate+Up+Down 全射影 TC グループ最大 16 トークン (Down MMA M=16 一致)
static constexpr int     UG_TC_DOWN_WARPS           = 8;     // R862: Down TC 1 CTA = 8 warps = 8 blocks = 128 B/unit 完全コアレス
static constexpr int     UG_TC_DOWN_K_UNITS         = 32;    // R862: Down TC 1 K-step = 32 units (m16n8k32)
static constexpr int     UG_TC_DOWN_SPLIT           = 4;     // R862: Down TC ユニット方向並列分割数
static constexpr float   UG_DEFAULT_CACHE_BONUS     = 0.0f;  // R862: 既定 0.0 = 無効 (例: 0.15)
static constexpr int     UG_DEFAULT_MID_TOPK        = 0;     // R862: 既定 0 = 無効 (例: 4 = 中間層 top-4)
static constexpr int     UG_DEFAULT_MID_START       = 6;     // R862: Mid-TopK 開始層 (含む)
static constexpr int     UG_DEFAULT_MID_END         = 34;    // R862: Mid-TopK 終了層 (含まない)
static constexpr float   UG_MAX_RENORM_SCALE        = 3.0f;  // R862: 残差ノルム暴走防止クランプ
static constexpr float   UG_WEIGHT_SUM_EPS          = 1e-6f;
static constexpr int     UG_DEFAULT_URING_FIXED     = 1;
static constexpr int     UG_MAX_FAST_PAIRS          = 16;
static constexpr int     UG_PHASE_ONESHOT           = 0;
static constexpr int     UG_PHASE_BEGIN             = 1;
static constexpr int     UG_PHASE_END               = 2;
static constexpr int     UG_BG_IDLE                 = 0;
static constexpr int     UG_BG_PENDING              = 1;
static constexpr int     UG_BG_DONE                 = 2;
static constexpr int     UG_DEFAULT_RANK            = 64;
static constexpr double  UG_DEFAULT_CACHE_GB        = 48.0;
static constexpr int     UG_DEFAULT_IO_THREADS      = 64;
static constexpr int     UG_DEFAULT_IO_DEPTH        = 128;
static constexpr int     UG_DEFAULT_IO_RINGS        = 1;
static constexpr int     UG_DEFAULT_REF_MAX         = 4;
static constexpr int     UG_DEFAULT_PF_EXPERTS      = 6;
static constexpr int     UG_DEFAULT_PF_DEPTH        = 3;
static constexpr int64_t UG_URING_SPAN              = 256 << 10;
static constexpr int64_t UG_REPORT_EVERY            = 4000;
static constexpr uint8_t UG_PIN_CORE                = 1;
static constexpr uint8_t UG_PIN_PREFETCH            = 2;
static constexpr int32_t UG_INFLIGHT_BASE           = -2;
static constexpr long long UG_DEFAULT_DUMP_CALLS    = 40 * 64;
static constexpr double  UG_GB                      = 1e9;
static constexpr size_t  UG_DEDUP_MIN_CAP           = 4096;

// ---------------------------------------------------------------- デバイス補助関数・カーネル
__device__ __forceinline__ float ug_e8m0(uint8_t e) { return __uint_as_float((uint32_t) e << 23); }

static constexpr uint32_t UG_KV0 = 0x03020100u, UG_KV1 = 0x0C080604u, UG_KV2 = 0xFDFEFF00u, UG_KV3 = 0xF4F8FAFCu;
static constexpr float    UG_KV_HALF  = 0.5f;
static constexpr float    UG_INT8_MAX = 127.0f;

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

__global__ void ug_project(const int8_t * vh0, const int8_t * vh1, const float * vs0, const float * vs1, int r,
                           const float * x, const int32_t * ids, int k, float * h) {
    const int p = blockIdx.x, w = blockIdx.y, ri = blockIdx.z, lane = threadIdx.x;
    const int64_t e = ids[p];
    if (e < 0) return;
    const int8_t * row = (w ? vh1 : vh0) + (e * r + ri) * UG_EMBD;
    const float * xt = x + (int64_t) (p / k) * UG_EMBD;
    float acc = 0.0f;
    for (int i = lane * 4; i < UG_EMBD; i += UG_WARP * 4) {
        const int q = *(const int *) (row + i);
        acc += xt[i] * (float) (int8_t) q + xt[i + 1] * (float) (int8_t) (q >> 8) + xt[i + 2] * (float) (int8_t) (q >> 16) + xt[i + 3] * (float) (int8_t) (q >> 24);
    }
    for (int o = UG_WARP / 2; o > 0; o /= 2) acc += __shfl_xor_sync(0xffffffff, acc, o);
    if (lane == 0) h[((int64_t) p * 2 + w) * r + ri] = acc * (w ? vs1 : vs0)[e * r + ri];
}

__global__ void ug_project_dp4a(const int8_t * vh0, const int8_t * vh1, const float * vs0, const float * vs1, int r,
                                const int8_t * xq, const float * xd, const int32_t * ids, int k, float * h) {
    const int p = blockIdx.x, w = blockIdx.y, ri = blockIdx.z, lane = threadIdx.x;
    const int64_t e = ids[p];
    if (e < 0) return;
    const int t = p / k;
    const int8_t * row = (w ? vh1 : vh0) + (e * r + ri) * UG_EMBD;
    const int8_t * xqt = xq + (int64_t) t * UG_EMBD;
    const float * xdt = xd + t * UG_NBLK;
    float acc = 0.0f;
    for (int b = lane; b < UG_NBLK; b += UG_WARP) {
        const int * wb = (const int *) (row + b * UG_BLOCK);
        const int * xb = (const int *) (xqt + b * UG_BLOCK);
        int s = 0;
#pragma unroll
        for (int i = 0; i < UG_BLOCK / 4; ++i) s = __dp4a(wb[i], xb[i], s);
        acc += (float) s * xdt[b];
    }
    for (int o = UG_WARP / 2; o > 0; o /= 2) acc += __shfl_xor_sync(0xffffffff, acc, o);
    if (lane == 0) h[((int64_t) p * 2 + w) * r + ri] = acc * (w ? vs1 : vs0)[e * r + ri];
}

// R845 / R859: トークンごとに router weights 比率と位置別投機減衰（spec_decay^t）から pair_demand[p] を算出する。
// spec_decay == 1.0f のときは全トークン t に対して R845 と完全同一の予算を配分する。
__global__ void ug_calc_pair_demand(const float * weights, int k, int T, int m, int m_demand, int m_min,
                                    bool use_weighted, float spec_decay, int32_t * pair_demand) {
    const int t = blockIdx.x;
    if (t >= T || threadIdx.x >= k) return;
    const int e = threadIdx.x;
    const int p = t * k + e;
    int tok_m_demand = m_demand;
    if (t > 0 && spec_decay < 1.0f && m_demand < m) {
        float scale = 1.0f;
        for (int s = 0; s < t; ++s) scale *= spec_decay;
        tok_m_demand = (int) lrintf((float) m_demand * scale);
        if (tok_m_demand < m_min) tok_m_demand = m_min;
        if (tok_m_demand > m) tok_m_demand = m;
    }
    if (!use_weighted || weights == nullptr || tok_m_demand >= m) {
        pair_demand[p] = tok_m_demand;
        return;
    }
    float wsum = 0.0f;
    for (int j = 0; j < k; ++j) wsum += fmaxf(0.0f, weights[t * k + j]);
    const float w = fmaxf(0.0f, weights[p]);
    int d = (wsum > UG_WEIGHT_SUM_EPS) ? (int) lrintf((float) (k * tok_m_demand) * (w / wsum)) : tok_m_demand;
    if (d < m_min) d = m_min;
    if (d > m) d = m;
    pair_demand[p] = d;
}

__global__ void ug_score_topk(const int8_t * us0, const int8_t * us1, const float * ss0, const float * ss1, int r,
                              const float * h, const int32_t * ids, int m, int32_t * units) {
    __shared__ float hs[2][UG_SKETCH_FILE_RANK];
    __shared__ uint32_t sb[UG_FF];
    __shared__ int count, pos;
    const int p = blockIdx.x, tid = threadIdx.x;
    const int64_t e = ids[p];
    if (e < 0) {
        for (int i = tid; i < m; i += UG_SCORE_THREADS) units[(int64_t) p * m + i] = -1;
        return;
    }
    for (int i = tid; i < 2 * r; i += UG_SCORE_THREADS) hs[i / r][i % r] = h[(int64_t) p * 2 * r + i];
    __syncthreads();
    for (int u = tid; u < UG_FF; u += UG_SCORE_THREADS) {
        float gv[2];
        for (int w = 0; w < 2; ++w) {
            const int8_t * row = (w ? us1 : us0) + (e * UG_FF + u) * r;
            float acc = 0.0f;
            for (int q = 0; q < r; q += 4) {
                const int v = *(const int *) (row + q);
                acc += hs[w][q] * (float) (int8_t) v + hs[w][q + 1] * (float) (int8_t) (v >> 8) + hs[w][q + 2] * (float) (int8_t) (v >> 16) + hs[w][q + 3] * (float) (int8_t) (v >> 24);
            }
            gv[w] = acc * (w ? ss1 : ss0)[e * UG_FF + u];
        }
        sb[u] = __float_as_uint(fabsf(gv[0] / (1.0f + __expf(-gv[0])) * gv[1]));
    }
    uint32_t thr = 0;
    for (int b = UG_SCORE_BITS - 1; b >= 0; --b) {
        const uint32_t cand = thr | (1u << b);
        if (tid == 0) count = 0;
        __syncthreads();
        int mine = 0;
        for (int u = tid; u < UG_FF; u += UG_SCORE_THREADS) mine += sb[u] >= cand;
        atomicAdd(&count, mine);
        __syncthreads();
        if (count >= m) thr = cand;
        __syncthreads();
    }
    if (tid == 0) pos = 0;
    __syncthreads();
    for (int u = tid; u < UG_FF; u += UG_SCORE_THREADS)
        if (sb[u] > thr) { const int i = atomicAdd(&pos, 1); if (i < m) units[(int64_t) p * m + i] = u; }
    __syncthreads();
    for (int u = tid; u < UG_FF; u += UG_SCORE_THREADS)
        if (sb[u] == thr) { const int i = atomicAdd(&pos, 1); if (i < m) units[(int64_t) p * m + i] = u; }
}

__global__ void ug_score(const int8_t * us0, const int8_t * us1, const float * ss0, const float * ss1, int r,
                         const float * h, const int32_t * ids, float * score) {
    __shared__ float hs[2][UG_SKETCH_FILE_RANK];
    const int p = blockIdx.x, u = blockIdx.y * blockDim.x + threadIdx.x;
    const int64_t e = ids[p];
    if (e < 0) return;
    for (int i = threadIdx.x; i < 2 * r; i += blockDim.x) hs[i / r][i % r] = h[(int64_t) p * 2 * r + i];
    __syncthreads();
    if (u >= UG_FF) return;
    float gv[2];
    for (int w = 0; w < 2; ++w) {
        const int8_t * row = (w ? us1 : us0) + (e * UG_FF + u) * r;
        float acc = 0.0f;
        for (int q = 0; q < r; q += 4) {
            const int v = *(const int *) (row + q);
            acc += hs[w][q] * (float) (int8_t) v + hs[w][q + 1] * (float) (int8_t) (v >> 8) + hs[w][q + 2] * (float) (int8_t) (v >> 16) + hs[w][q + 3] * (float) (int8_t) (v >> 24);
        }
        gv[w] = acc * (w ? ss1 : ss0)[e * UG_FF + u];
    }
    score[(int64_t) p * UG_FF + u] = fabsf(gv[0] / (1.0f + __expf(-gv[0])) * gv[1]);
}

// R862: cache_bonus > 0 のとき、既に Arena キャッシュ常駐 (slot_of >= 0) のユニットスコアを
// (1 + cache_bonus) 倍して僅差の SSD ミスとキャッシュ追い出しを抑止する (cache_bonus==0 なら R859 と完全同一)。
__global__ void ug_score_bonus(const int8_t * us0, const int8_t * us1, const float * ss0, const float * ss1, int r,
                               const float * h, const int32_t * ids,
                               const int32_t * slot_of, int il, float cache_bonus, float * score) {
    __shared__ float hs[2][UG_SKETCH_FILE_RANK];
    const int p = blockIdx.x, u = blockIdx.y * blockDim.x + threadIdx.x;
    const int64_t e = ids[p];
    if (e < 0) {
        if (u < UG_FF) score[(int64_t) p * UG_FF + u] = 0.0f;
        return;
    }
    for (int i = threadIdx.x; i < 2 * r; i += blockDim.x) hs[i / r][i % r] = h[(int64_t) p * 2 * r + i];
    __syncthreads();
    if (u >= UG_FF) return;
    float gv[2];
    for (int w = 0; w < 2; ++w) {
        const int8_t * row = (w ? us1 : us0) + (e * UG_FF + u) * r;
        float acc = 0.0f;
        for (int q = 0; q < r; q += 4) {
            const int v = *(const int *) (row + q);
            acc += hs[w][q] * (float) (int8_t) v + hs[w][q + 1] * (float) (int8_t) (v >> 8)
                 + hs[w][q + 2] * (float) (int8_t) (v >> 16) + hs[w][q + 3] * (float) (int8_t) (v >> 24);
        }
        gv[w] = acc * (w ? ss1 : ss0)[e * UG_FF + u];
    }
    float sc = fabsf(gv[0] / (1.0f + __expf(-gv[0])) * gv[1]);
    if (cache_bonus > 0.0f && slot_of[((int64_t) il * UG_EXPERTS + e) * UG_FF + u] >= 0) {
        sc *= (1.0f + cache_bonus);
    }
    score[(int64_t) p * UG_FF + u] = sc;
}

// R862: 中間層 [mid_start, mid_end) 用の垂直ショートカット (Mid-TopK) カーネル。
// 元の ids テンソルを破壊せず、スクラッチ eff_ids へ上位 mid_topk エキスパートのみコピーし、
// 落としたエキスパートを -1 にする。残存エキスパートには w_sum_all / w_sum_kept を pair_renorm へ記録する。
__global__ void ug_apply_mid_topk(const int32_t * ids, const float * weights, int k, int T,
                                  int keep_k, int32_t * eff_ids, float * pair_renorm) {
    const int t = blockIdx.x;
    if (t >= T || threadIdx.x != 0) return;
    const int base = t * k;
    if (keep_k <= 0 || keep_k >= k || weights == nullptr) {
        for (int j = 0; j < k; ++j) {
            eff_ids[base + j]     = ids[base + j];
            pair_renorm[base + j] = 1.0f;
        }
        return;
    }
    // k <= 16 (DS41 は k=6) のため小配列で厳密な上位 keep_k を選択
    float w_all = 0.0f;
    float w_tmp[UG_MAX_FAST_PAIRS];
    bool  kept[UG_MAX_FAST_PAIRS];
    for (int j = 0; j < k; ++j) {
        const float w = (ids[base + j] >= 0) ? fmaxf(0.0f, weights[base + j]) : -1.0f;
        w_tmp[j] = w;
        kept[j]  = false;
        if (w > 0.0f) w_all += w;
    }
    float w_kept = 0.0f;
    for (int pick = 0; pick < keep_k; ++pick) {
        int best = -1;
        float best_w = -1.0f;
        for (int j = 0; j < k; ++j) {
            if (!kept[j] && w_tmp[j] > best_w) {
                best_w = w_tmp[j];
                best   = j;
            }
        }
        if (best >= 0 && best_w > 0.0f) {
            kept[best] = true;
            w_kept += best_w;
        }
    }
    float renorm = (w_kept > UG_WEIGHT_SUM_EPS && w_all > UG_WEIGHT_SUM_EPS) ? (w_all / w_kept) : 1.0f;
    if (renorm > UG_MAX_RENORM_SCALE) renorm = UG_MAX_RENORM_SCALE;
    for (int j = 0; j < k; ++j) {
        eff_ids[base + j]     = kept[j] ? ids[base + j] : -1;
        pair_renorm[base + j] = kept[j] ? renorm : 0.0f;
    }
}

__global__ void ug_topk(const float * score, const int32_t * ids, int m, const int32_t * pair_demand, int32_t * units) {
    __shared__ uint32_t sb[UG_FF];
    __shared__ int count, pos;
    const int p = blockIdx.x, tid = threadIdx.x;
    if (ids[p] < 0) {
        for (int i = tid; i < m; i += blockDim.x) units[(int64_t) p * m + i] = -1;
        return;
    }
    const int m_demand = pair_demand[p];
    for (int u = tid; u < UG_FF; u += blockDim.x) sb[u] = __float_as_uint(score[(int64_t) p * UG_FF + u]);
    __syncthreads();
    uint32_t thr = 0;
    for (int b = UG_SCORE_BITS - 1; b >= 0; --b) {
        const uint32_t cand = thr | (1u << b);
        if (tid == 0) count = 0;
        __syncthreads();
        int mine = 0;
        for (int u = tid; u < UG_FF; u += blockDim.x) mine += sb[u] >= cand;
        atomicAdd(&count, mine);
        __syncthreads();
        if (count >= m) thr = cand;
        __syncthreads();
    }
    uint32_t thr_d = thr;
    if (m_demand < m) {
        thr_d = 0;
        for (int b = UG_SCORE_BITS - 1; b >= 0; --b) {
            const uint32_t cand = thr_d | (1u << b);
            if (tid == 0) count = 0;
            __syncthreads();
            int mine = 0;
            for (int u = tid; u < UG_FF; u += blockDim.x) mine += sb[u] >= cand;
            atomicAdd(&count, mine);
            __syncthreads();
            if (count >= m_demand) thr_d = cand;
            __syncthreads();
        }
    }
    if (tid == 0) pos = 0;
    __syncthreads();
    for (int u = tid; u < UG_FF; u += blockDim.x)
        if (sb[u] > thr_d) { const int i = atomicAdd(&pos, 1); if (i < m) units[(int64_t) p * m + i] = u; }
    __syncthreads();
    for (int u = tid; u < UG_FF; u += blockDim.x)
        if (sb[u] == thr_d) { const int i = atomicAdd(&pos, 1); if (i < m) units[(int64_t) p * m + i] = u; }
    if (thr_d > thr) {
        __syncthreads();
        for (int u = tid; u < UG_FF; u += blockDim.x)
            if (sb[u] > thr && sb[u] < thr_d) { const int i = atomicAdd(&pos, 1); if (i < m) units[(int64_t) p * m + i] = u; }
        __syncthreads();
        for (int u = tid; u < UG_FF; u += blockDim.x)
            if (sb[u] == thr) { const int i = atomicAdd(&pos, 1); if (i < m) units[(int64_t) p * m + i] = u; }
    }
}

__global__ void ug_lookup(const int32_t * slot_of, int il, const int32_t * ids, int m, const int32_t * pair_demand, int n_jobs, const int32_t * units,
                          int32_t * job_slot, uint8_t * ref, int ref_max,
                          int32_t * miss, int32_t * miss_e, int32_t * miss_u, int32_t * n_miss, int32_t * n_skip) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_jobs) return;
    const int p = j / m;
    const int e = ids[p], u = units[j];
    if (e < 0 || u < 0) { job_slot[j] = -1; return; }
    const int32_t s = slot_of[((int64_t) il * UG_EXPERTS + e) * UG_FF + u];
    job_slot[j] = s;
    if (s >= 0) {
        ref[s] = (uint8_t) min((int) ref[s] + 1, ref_max);
    } else if ((j % m) < pair_demand[p]) {
        const int mi = atomicAdd(n_miss, 1);
        miss[mi] = j;
        miss_e[mi] = e;
        miss_u[mi] = u;
    } else {
        atomicAdd(n_skip, 1);
    }
}

__global__ void ug_gate_up(const uint8_t * arena, int64_t slot_bytes, const int8_t * xq, const float * xd, int k, int m,
                           const int32_t * job_slot, int n_jobs, const float * pair_renorm, float limit, float * act) {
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
        act[j] = (gg / (1.0f + __expf(-gg)) * uu) * pair_renorm[j / m];
    }
}

__global__ void ug_down(const uint8_t * arena, int64_t slot_bytes, int m, const int32_t * job_slot, const float * act, float * out) {
    const int p = blockIdx.x;
    const int r0 = (blockIdx.y * UG_DOWN_THREADS + threadIdx.x) * UG_DOWN_PER_THREAD;
    const int per = (m + UG_DOWN_SPLIT - 1) / UG_DOWN_SPLIT, i0 = blockIdx.z * per, i1 = min(m, i0 + per);
    float acc[UG_DOWN_PER_THREAD] = {};
    for (int j = p * m + i0; j < p * m + i1; ++j) {
        const int32_t s = job_slot[j];
        if (s < 0) continue;
        const uint8_t * rec = arena + (int64_t) s * slot_bytes;
        const float a = act[j] * ug_e8m0(rec[UG_DOWN_SCALE_OFF]);
        const uint32_t w4 = *(const uint32_t *) (rec + UG_DOWN_OFF + r0);
#pragma unroll
        for (int q = 0; q < UG_DOWN_PER_THREAD; ++q) {
            __nv_fp8_e4m3 v; v.__x = (uint8_t) (w4 >> (8 * q));
            acc[q] += a * (float) v;
        }
    }
#pragma unroll
    for (int q = 0; q < UG_DOWN_PER_THREAD; ++q) atomicAdd(&out[(int64_t) p * UG_EMBD + r0 + q], acc[q]);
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

// ============================================================================
// R859: Batch-Union マルチトークン重複排除カーネル群（2 <= T <= UG_UNION_MAX_T）
// 数学的妥当性：
//   同一層 il 内で複数トークンが同じ expert e の同じニューロン u（同じ arena スロット）を
//   参照する場合、gate/up/down 重みは完全に同一である。
//   重みを LPDDR5X から 1 回だけロードし、動的共有メモリ上の全トークン入力 xq[0..T-1] に
//   対して同時に内積・積和することで、浮動小数点加算順を除き従来のペア別計算と完全等価になる。
// ============================================================================

// 1-warp カーネル：ids[0..n_pairs-1] を同一 expert ごとに最大 UG_UNION_MAX_GROUP メンバーのグループへ束ねる。
// 併せて d_n_unique = 0 を初期化し、追加の cudaMemsetAsync と CPU 同期を不要にする。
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
            if (grp_exp[g] == e && grp_cnt[g] < UG_UNION_MAX_GROUP) {
                found = g;
                break;
            }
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

// 1 CTA = 1 エキスパートグループ ue：グループ内メンバー（最大 4 ペア）のキャッシュヒットユニットを
// 共有メモリ上のビットマスク smem_mask[UG_FF] で O(m) 重複排除し、連続領域へ書き出す。
__global__ void ug_union_pass0_prepare(const int32_t * d_n_uexp,
                                       const int32_t * grp_cnt, const int32_t * grp_pairs,
                                       int m, const int32_t * units, const int32_t * job_slot,
                                       int32_t * d_n_unique,
                                       int32_t * grp_u_off, int32_t * grp_u_cnt,
                                       int32_t * u_slot, uint8_t * u_mask, uint16_t * u_group,
                                       unsigned long long * acc_unique_hits,
                                       unsigned long long * acc_total_hits) {
    const int ue = blockIdx.x;
    if (ue >= *d_n_uexp) return;

    __shared__ uint32_t smem_mask[UG_FF];
    __shared__ int32_t  smem_slot[UG_FF];
    __shared__ uint16_t smem_active_u[UG_FF];
    __shared__ int32_t  smem_pos;
    __shared__ int32_t  smem_base;
    __shared__ int32_t  smem_total_hits;

    const int tid = threadIdx.x;
    for (int u = tid; u < UG_FF; u += blockDim.x) {
        smem_mask[u] = 0u;
    }
    if (tid == 0) {
        smem_pos = 0;
        smem_total_hits = 0;
    }
    __syncthreads();

    const int cnt = grp_cnt[ue];
    int local_hits = 0;
    for (int c = 0; c < cnt; ++c) {
        const int p = grp_pairs[ue * UG_UNION_MAX_GROUP + c];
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
    if (local_hits > 0) {
        atomicAdd(&smem_total_hits, local_hits);
    }
    __syncthreads();

    for (int u = tid; u < UG_FF; u += blockDim.x) {
        if (smem_mask[u] != 0u) {
            const int li = atomicAdd(&smem_pos, 1);
            smem_active_u[li] = (uint16_t) u;
        }
    }
    __syncthreads();

    if (tid == 0) {
        const int n_act = smem_pos;
        smem_base = (n_act > 0) ? atomicAdd(d_n_unique, n_act) : 0;
        grp_u_off[ue] = smem_base;
        grp_u_cnt[ue] = n_act;
        if (acc_unique_hits != nullptr && n_act > 0) {
            atomicAdd(acc_unique_hits, (unsigned long long) n_act);
        }
        if (acc_total_hits != nullptr && smem_total_hits > 0) {
            atomicAdd(acc_total_hits, (unsigned long long) smem_total_hits);
        }
    }
    __syncthreads();

    const int n_act = smem_pos;
    const int base  = smem_base;
    for (int li = tid; li < n_act; li += blockDim.x) {
        const int u   = (int) smem_active_u[li];
        const int idx = base + li;
        u_slot[idx]  = smem_slot[u];
        u_mask[idx]  = (uint8_t) smem_mask[u];
        u_group[idx] = (uint16_t) ue;
    }
}

// 1 warp = 1 ユニークユニットスロット idx。動的共有メモリに全 T トークンの (xq, xd) を展開し、
// arena から 5,440 B の gate+up MXFP4 重みを 1 回だけ読んで u_mask[idx] の該当メンバー全員へ __dp4a する。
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

    const int total_xq_ints = (T * UG_EMBD) / 4;
    for (int i = threadIdx.x; i < total_xq_ints; i += blockDim.x) {
        reinterpret_cast<int *>(xqs)[i] = reinterpret_cast<const int *>(xq)[i];
    }
    const int total_xd = T * UG_NBLK;
    for (int i = threadIdx.x; i < total_xd; i += blockDim.x) {
        xds[i] = xd[i];
    }
    __syncthreads();

    const int idx  = idx0 + threadIdx.x / UG_WARP;
    const int lane = threadIdx.x % UG_WARP;
    if (idx >= n_unique) return;

    const int32_t  s    = u_slot[idx];
    const uint32_t mask = (uint32_t) u_mask[idx];
    const int      ue   = (int) u_group[idx];
    if (s < 0 || mask == 0u) return;

    int toks[UG_UNION_MAX_GROUP];
#pragma unroll
    for (int c = 0; c < UG_UNION_MAX_GROUP; ++c) {
        toks[c] = (mask & (1u << c)) ? grp_toks[ue * UG_UNION_MAX_GROUP + c] : 0;
    }

    float ag[UG_UNION_MAX_GROUP] = {};
    float au[UG_UNION_MAX_GROUP] = {};
    const uint8_t * rec = arena + (int64_t) s * slot_bytes;
    const uint8_t * up  = rec + UG_ROW_BYTES;

    for (int b = lane; b < UG_NBLK; b += UG_WARP) {
        const uint4 qg = *(const uint4 *) (rec + UG_NBLK + b * (UG_BLOCK / 2));
        const uint4 qu = *(const uint4 *) (up + UG_NBLK + b * (UG_BLOCK / 2));
        const uint32_t wg[4] = { qg.x, qg.y, qg.z, qg.w };
        const uint32_t wu[4] = { qu.x, qu.y, qu.z, qu.w };
        const float eg = ug_e8m0(rec[b]) * UG_KV_HALF;
        const float eu = ug_e8m0(up[b])  * UG_KV_HALF;

        int sg[UG_UNION_MAX_GROUP] = {};
        int su[UG_UNION_MAX_GROUP] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int2 vg = ug_fp4_lookup(wg[i]);
            const int2 vu = ug_fp4_lookup(wu[i]);
#pragma unroll
            for (int c = 0; c < UG_UNION_MAX_GROUP; ++c) {
                if (mask & (1u << c)) {
                    const int * xb = reinterpret_cast<const int *>(xqs + (int64_t) toks[c] * UG_EMBD + b * UG_BLOCK);
                    const int x0 = xb[i];
                    const int x1 = xb[i + UG_BLOCK / 8];
                    sg[c] = __dp4a(vg.x, x0, sg[c]);
                    sg[c] = __dp4a(vg.y, x1, sg[c]);
                    su[c] = __dp4a(vu.x, x0, su[c]);
                    su[c] = __dp4a(vu.y, x1, su[c]);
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
                const float gg = fminf(g, limit);
                const float uu = fmaxf(-limit, fminf(u, limit));
                u_act[(int64_t) idx * UG_UNION_MAX_GROUP + c] = gg / (1.0f + __expf(-gg)) * uu;
            }
        }
    }
}

// 1 CTA = (エキスパートグループ ue, 32-block スライス, split)。
// 共有 down MXFP4 重みを 1 回だけロード＆デコードし、u_mask[idx] の該当メンバー全員の累算器へ足し込む。
__global__ void ug_down_mxfp4_union(const uint8_t * arena, int64_t slot_bytes,
                                    const int32_t * d_n_uexp,
                                    const int32_t * grp_cnt, const int32_t * grp_pairs,
                                    const int32_t * grp_u_off, const int32_t * grp_u_cnt,
                                    const int32_t * u_slot, const uint8_t * u_mask,
                                    const float * u_act, float * out) {
    const int ue = blockIdx.x;
    if (ue >= *d_n_uexp) return;

    const int u_off = grp_u_off[ue];
    const int u_cnt = grp_u_cnt[ue];
    const int per   = (u_cnt + UG_DOWN_SPLIT - 1) / UG_DOWN_SPLIT;
    const int i0    = blockIdx.z * per;
    const int i1    = min(u_cnt, i0 + per);
    if (i0 >= i1) return;

    const int b     = blockIdx.y * UG_DOWN_FP4_BLOCKS_PER_CTA + (threadIdx.x >> 2);
    const int g     = threadIdx.x & 3;
    const int q_off = UG_DOWN_OFF + UG_NBLK + b * (UG_BLOCK / 2) + g * 4;

    float acc_lo[UG_UNION_MAX_GROUP][4] = {};
    float acc_hi[UG_UNION_MAX_GROUP][4] = {};

    for (int li = i0; li < i1; ++li) {
        const int      idx  = u_off + li;
        const uint32_t mask = (uint32_t) u_mask[idx];
        const uint8_t * rec = arena + (int64_t) u_slot[idx] * slot_bytes;
        const float sc      = UG_KV_HALF * ug_e8m0(rec[UG_DOWN_OFF + b]);
        const uint32_t q4   = *(const uint32_t *) (rec + q_off);
        const int2 v        = ug_fp4_lookup(q4);

        const float w_lo0 = (float) (int8_t) (v.x);
        const float w_lo1 = (float) (int8_t) (v.x >> 8);
        const float w_lo2 = (float) (int8_t) (v.x >> 16);
        const float w_lo3 = (float) (int8_t) (v.x >> 24);
        const float w_hi0 = (float) (int8_t) (v.y);
        const float w_hi1 = (float) (int8_t) (v.y >> 8);
        const float w_hi2 = (float) (int8_t) (v.y >> 16);
        const float w_hi3 = (float) (int8_t) (v.y >> 24);

#pragma unroll
        for (int c = 0; c < UG_UNION_MAX_GROUP; ++c) {
            if (mask & (1u << c)) {
                const float a = u_act[(int64_t) idx * UG_UNION_MAX_GROUP + c] * sc;
                acc_lo[c][0] += a * w_lo0;
                acc_lo[c][1] += a * w_lo1;
                acc_lo[c][2] += a * w_lo2;
                acc_lo[c][3] += a * w_lo3;
                acc_hi[c][0] += a * w_hi0;
                acc_hi[c][1] += a * w_hi1;
                acc_hi[c][2] += a * w_hi2;
                acc_hi[c][3] += a * w_hi3;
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


// ============================================================================
// R861: Blackwell SM_121a ネイティブ MXFP4 Tensor Core + T>=16 Batch-Union (G<=8)
// 数学的妥当性と所有権・同期不変条件：
//   - 既存 8 KB MXFP4 パック (s.arena) を 1 バイトも変換せず、同一エキスパートを共有する
//     最大 8 トークンに対して 128 B キャッシュライン完全コアレスロードで重みを 1 回だけ読み込む。
//   - mode=1 (kind::mxf8f6f4): GGML block_mxfp4 の low/high ニブルを 1 命令のシフトで
//     自然線形順の 6-bit padded e2m1 ([5:2]) へ展開し、FP8 E4M3 活性と 246 TFLOPS で積和する
//     (単体検証 max_err=0.000000, 1層 cos=0.99923)。
//   - mode=2 (kind::mxf4): 活性 X も GGML 同一ニブル順で MXFP4 量子化し、重み無変換のまま
//     492.6 TFLOPS の m16n8k64 (scale_vec::2X) へ直接投入する (単体検証 max_err=0.000000)。
//   - 全カーネルは同一ストリーム st 上で非同期実行され、CPU 追加同期は一切発生しない。
// ============================================================================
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

__device__ __forceinline__ uint8_t ug_float_to_e2m1(float v) {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint8_t code;
    if (a < 0.25f)      code = 0u;
    else if (a < 0.75f) code = 1u;
    else if (a < 1.25f) code = 2u;
    else if (a < 1.75f) code = 3u;
    else if (a < 2.5f)  code = 4u;
    else if (a < 3.5f)  code = 5u;
    else if (a < 5.0f)  code = 6u;
    else                code = 7u;
    return sign | code;
}

__global__ void ug_quantize_x_mxfp8(const float * x, uint8_t * x_fp8, uint8_t * x_sf) {
    const int t = blockIdx.x, b = threadIdx.x;
    if (b >= UG_NBLK) return;
    const float * v = x + (int64_t) t * UG_EMBD + b * UG_BLOCK;
    float amax = 0.0f;
    for (int i = 0; i < UG_BLOCK; ++i) amax = fmaxf(amax, fabsf(v[i]));
    const uint8_t sf = ug_compute_ue8m0(amax, UG_FP8_E4M3_MAX);
    const float inv_s = (amax > 1e-30f) ? (1.0f / ug_e8m0(sf)) : 0.0f;
    uint8_t * dst = x_fp8 + (int64_t) t * UG_EMBD + b * UG_BLOCK;
    for (int i = 0; i < UG_BLOCK; ++i) {
        __nv_fp8_e4m3 q(v[i] * inv_s);
        dst[i] = q.__x;
    }
    x_sf[(int64_t) t * UG_NBLK + b] = sf;
}

__global__ void ug_quantize_x_mxfp4_ggml(const float * x, uint8_t * x_fp4, uint8_t * x_sf) {
    const int t = blockIdx.x, b = threadIdx.x;
    if (b >= UG_NBLK) return;
    const float * v = x + (int64_t) t * UG_EMBD + b * UG_BLOCK;
    float amax = 0.0f;
    for (int i = 0; i < UG_BLOCK; ++i) amax = fmaxf(amax, fabsf(v[i]));
    const uint8_t sf = ug_compute_ue8m0(amax, UG_FP4_E2M1_MAX);
    const float inv_s = (amax > 1e-30f) ? (1.0f / ug_e8m0(sf)) : 0.0f;
    uint8_t * dst = x_fp4 + (int64_t) t * (UG_EMBD / 2) + b * (UG_BLOCK / 2);
    for (int j = 0; j < UG_BLOCK / 2; ++j) {
        const uint8_t lo = ug_float_to_e2m1(v[j] * inv_s);
        const uint8_t hi = ug_float_to_e2m1(v[j + UG_BLOCK / 2] * inv_s);
        dst[j] = (uint8_t) ((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
    }
    x_sf[(int64_t) t * UG_NBLK + b] = sf;
}

__global__ void ug_tc_build_expert_groups(const int32_t * ids, int n_pairs, int k,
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
        int g = (int) cur_grp[e];
        if (g < 0 || grp_cnt[g] >= UG_TC_MAX_GROUP) {
            g = n_u++;
            grp_exp[g] = e;
            grp_cnt[g] = 0;
            cur_grp[e] = (int16_t) g;
        }
        const int c = grp_cnt[g]++;
        grp_pairs[g * UG_TC_MAX_GROUP + c] = p;
        grp_toks[g * UG_TC_MAX_GROUP + c]  = p / k;
    }
    *d_n_uexp   = n_u;
    *d_n_unique = 0;
    *d_n_tiles  = 0;
}

__global__ void ug_tc_union_prepare(const int32_t * d_n_uexp,
                                    const int32_t * grp_cnt, const int32_t * grp_pairs,
                                    int m, const int32_t * units, const int32_t * job_slot,
                                    int32_t * d_n_unique, int32_t * d_n_tiles,
                                    int32_t * grp_u_off, int32_t * grp_u_cnt,
                                    int32_t * u_slot, uint8_t * u_mask,
                                    int32_t * tile_ue, int32_t * tile_u_off, int16_t * tile_u_cnt,
                                    unsigned long long * acc_unique_hits,
                                    unsigned long long * acc_total_hits) {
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
            smem_active_u[atomicAdd(&smem_pos, 1)] = (uint16_t) u;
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
        if (acc_unique_hits != nullptr && n_act > 0) atomicAdd(acc_unique_hits, (unsigned long long) n_act);
        if (acc_total_hits != nullptr && smem_total_hits > 0) atomicAdd(acc_total_hits, (unsigned long long) smem_total_hits);
    }
    __syncthreads();

    for (int li = tid; li < n_act; li += blockDim.x) {
        const int u = (int) smem_active_u[li];
        const int idx = smem_base + li;
        u_slot[idx] = smem_slot[u];
        u_mask[idx] = (uint8_t) smem_mask[u];
    }
    for (int ti = tid; ti < n_cta_tiles; ti += blockDim.x) {
        const int off_in_grp = ti * units_per_cta;
        const int rem = min(units_per_cta, n_act - off_in_grp);
        const int t_idx = smem_tbase + ti;
        tile_ue[t_idx]    = ue;
        tile_u_off[t_idx] = smem_base + off_in_grp;
        tile_u_cnt[t_idx] = (int16_t) rem;
    }
}

__global__ void ug_gate_up_tc_mxf8f4(const uint8_t * arena, int64_t slot_bytes,
                                     const uint8_t * x_fp8, const uint8_t * x_sf,
                                     const int32_t * d_n_tiles,
                                     const int32_t * grp_cnt, const int32_t * grp_toks,
                                     const int32_t * tile_ue, const int32_t * tile_u_off, const int16_t * tile_u_cnt,
                                     const int32_t * u_slot, const uint8_t * u_mask,
                                     float limit, float * u_act) {
    const int t_idx = blockIdx.x;
    if (t_idx >= *d_n_tiles) return;

    const int ue    = tile_ue[t_idx];
    const int u_off = tile_u_off[t_idx];
    const int u_cnt = (int) tile_u_cnt[t_idx];
    const int cnt   = grp_cnt[ue];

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

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int b0 = 0; b0 < UG_NBLK; b0 += UG_TC_STAGE_BLKS) {
        const int total_vec16 = cnt * (UG_TC_STAGE_BLKS * UG_BLOCK / 16);
        for (int idx = threadIdx.x; idx < total_vec16; idx += blockDim.x) {
            const int c   = idx / (UG_TC_STAGE_BLKS * 2);
            const int v16 = idx % (UG_TC_STAGE_BLKS * 2);
            const int tok = sm_toks[c];
            *reinterpret_cast<uint4 *>(&sm_x[c][v16 * 16]) =
                *reinterpret_cast<const uint4 *>(x_fp8 + (int64_t) tok * UG_EMBD + b0 * UG_BLOCK + v16 * 16);
        }
        const int total_sf = cnt * UG_TC_STAGE_BLKS;
        for (int idx = threadIdx.x; idx < total_sf; idx += blockDim.x) {
            const int c   = idx / UG_TC_STAGE_BLKS;
            const int sb  = idx % UG_TC_STAGE_BLKS;
            const int tok = sm_toks[c];
            sm_xsf[c][sb] = x_sf[(int64_t) tok * UG_NBLK + b0 + sb];
        }

        if (w_unit_base < u_cnt) {
#pragma unroll
            for (int u = 0; u < UG_TC_UNITS_PER_WARP; ++u) {
                const int32_t sl = sm_wslots[warp][u];
                if (sl >= 0) {
                    const uint8_t * rec = arena + (int64_t) sl * slot_bytes;
                    const uint8_t * up  = rec + UG_ROW_BYTES;
                    sm_wg[warp][u][lane] = *reinterpret_cast<const uint32_t *>(rec + UG_NBLK + b0 * 16 + lane * 4);
                    sm_wu[warp][u][lane] = *reinterpret_cast<const uint32_t *>(up  + UG_NBLK + b0 * 16 + lane * 4);
                    if (lane < UG_TC_STAGE_BLKS) {
                        sm_sg[warp][u][lane] = rec[b0 + lane];
                        sm_su[warp][u][lane] = up[b0 + lane];
                    }
                } else {
                    sm_wg[warp][u][lane] = 0u;
                    sm_wu[warp][u][lane] = 0u;
                    if (lane < UG_TC_STAGE_BLKS) {
                        sm_sg[warp][u][lane] = 0x7Fu;
                        sm_su[warp][u][lane] = 0x7Fu;
                    }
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
                const uint32_t sfa = (uint32_t) ((tid4 & 1) ? sm_su[warp][gid][sb] : sm_sg[warp][gid][sb]);

                uint32_t bx0 = 0u, bx1 = 0u, sfb = 0x7Fu;
                if (gid < cnt) {
                    bx0 = *reinterpret_cast<const uint32_t *>(&sm_x[gid][sb * UG_BLOCK + tid4 * 4]);
                    bx1 = *reinterpret_cast<const uint32_t *>(&sm_x[gid][sb * UG_BLOCK + 16 + tid4 * 4]);
                    sfb = (uint32_t) sm_xsf[gid][sb];
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bx0), "r"(bx1), "r"(sfa), "r"(sfb));
#endif
            }
        }
        __syncthreads();
    }

    if (valid_u) {
        const int idx = u_off + my_local_u;
        const uint32_t mask = (uint32_t) u_mask[idx];
        const int c0 = tid4 * 2;
        const int c1 = c0 + 1;
        if (c0 < cnt) {
            float val = 0.0f;
            if (mask & (1u << c0)) {
                const float gg = fminf(d0, limit);
                const float uu = fmaxf(-limit, fminf(d2, limit));
                val = gg / (1.0f + __expf(-gg)) * uu;
            }
            u_act[(int64_t) idx * UG_TC_MAX_GROUP + c0] = val;
        }
        if (c1 < cnt) {
            float val = 0.0f;
            if (mask & (1u << c1)) {
                const float gg = fminf(d1, limit);
                const float uu = fmaxf(-limit, fminf(d3, limit));
                val = gg / (1.0f + __expf(-gg)) * uu;
            }
            u_act[(int64_t) idx * UG_TC_MAX_GROUP + c1] = val;
        }
    }
}

__global__ void ug_gate_up_tc_mxf4(const uint8_t * arena, int64_t slot_bytes,
                                   const uint8_t * x_fp4, const uint8_t * x_sf,
                                   const int32_t * d_n_tiles,
                                   const int32_t * grp_cnt, const int32_t * grp_toks,
                                   const int32_t * tile_ue, const int32_t * tile_u_off, const int16_t * tile_u_cnt,
                                   const int32_t * u_slot, const uint8_t * u_mask,
                                   float limit, float * u_act) {
    const int t_idx = blockIdx.x;
    if (t_idx >= *d_n_tiles) return;

    const int ue    = tile_ue[t_idx];
    const int u_off = tile_u_off[t_idx];
    const int u_cnt = (int) tile_u_cnt[t_idx];
    const int cnt   = grp_cnt[ue];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ uint8_t  sm_x[UG_TC_MAX_GROUP][UG_TC_STAGE_BLKS * 16];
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

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int b0 = 0; b0 < UG_NBLK; b0 += UG_TC_STAGE_BLKS) {
        const int total_vec16 = cnt * UG_TC_STAGE_BLKS;
        for (int idx = threadIdx.x; idx < total_vec16; idx += blockDim.x) {
            const int c   = idx / UG_TC_STAGE_BLKS;
            const int sb  = idx % UG_TC_STAGE_BLKS;
            const int tok = sm_toks[c];
            *reinterpret_cast<uint4 *>(&sm_x[c][sb * 16]) =
                *reinterpret_cast<const uint4 *>(x_fp4 + (int64_t) tok * (UG_EMBD / 2) + (b0 + sb) * 16);
            sm_xsf[c][sb] = x_sf[(int64_t) tok * UG_NBLK + b0 + sb];
        }

        if (w_unit_base < u_cnt) {
#pragma unroll
            for (int u = 0; u < UG_TC_UNITS_PER_WARP; ++u) {
                const int32_t sl = sm_wslots[warp][u];
                if (sl >= 0) {
                    const uint8_t * rec = arena + (int64_t) sl * slot_bytes;
                    const uint8_t * up  = rec + UG_ROW_BYTES;
                    sm_wg[warp][u][lane] = *reinterpret_cast<const uint32_t *>(rec + UG_NBLK + b0 * 16 + lane * 4);
                    sm_wu[warp][u][lane] = *reinterpret_cast<const uint32_t *>(up  + UG_NBLK + b0 * 16 + lane * 4);
                    if (lane < UG_TC_STAGE_BLKS) {
                        sm_sg[warp][u][lane] = rec[b0 + lane];
                        sm_su[warp][u][lane] = up[b0 + lane];
                    }
                } else {
                    sm_wg[warp][u][lane] = 0u;
                    sm_wu[warp][u][lane] = 0u;
                    if (lane < UG_TC_STAGE_BLKS) {
                        sm_sg[warp][u][lane] = 0x7Fu;
                        sm_su[warp][u][lane] = 0x7Fu;
                    }
                }
            }
        }
        __syncthreads();

        if (w_unit_base < u_cnt) {
#pragma unroll
            for (int sb = 0; sb < UG_TC_STAGE_BLKS; sb += 2) {
                const uint32_t a0 = sm_wg[warp][gid][sb * 4 + tid4];
                const uint32_t a1 = sm_wu[warp][gid][sb * 4 + tid4];
                const uint32_t a2 = sm_wg[warp][gid][(sb + 1) * 4 + tid4];
                const uint32_t a3 = sm_wu[warp][gid][(sb + 1) * 4 + tid4];
                const uint32_t sfa = (tid4 & 1)
                    ? ((uint32_t) sm_su[warp][gid][sb] | ((uint32_t) sm_su[warp][gid][sb + 1] << 8))
                    : ((uint32_t) sm_sg[warp][gid][sb] | ((uint32_t) sm_sg[warp][gid][sb + 1] << 8));

                uint32_t bx0 = 0u, bx1 = 0u, sfb = 0x7F7Fu;
                if (gid < cnt) {
                    bx0 = *reinterpret_cast<const uint32_t *>(&sm_x[gid][sb * 16 + tid4 * 4]);
                    bx1 = *reinterpret_cast<const uint32_t *>(&sm_x[gid][(sb + 1) * 16 + tid4 * 4]);
                    sfb = (uint32_t) sm_xsf[gid][sb] | ((uint32_t) sm_xsf[gid][sb + 1] << 8);
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
                asm volatile(
                    "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bx0), "r"(bx1), "r"(sfa), "r"(sfb));
#endif
            }
        }
        __syncthreads();
    }

    if (valid_u) {
        const int idx = u_off + my_local_u;
        const uint32_t mask = (uint32_t) u_mask[idx];
        const int c0 = tid4 * 2;
        const int c1 = c0 + 1;
        if (c0 < cnt) {
            float val = 0.0f;
            if (mask & (1u << c0)) {
                const float gg = fminf(d0, limit);
                const float uu = fmaxf(-limit, fminf(d2, limit));
                val = gg / (1.0f + __expf(-gg)) * uu;
            }
            u_act[(int64_t) idx * UG_TC_MAX_GROUP + c0] = val;
        }
        if (c1 < cnt) {
            float val = 0.0f;
            if (mask & (1u << c1)) {
                const float gg = fminf(d1, limit);
                const float uu = fmaxf(-limit, fminf(d3, limit));
                val = gg / (1.0f + __expf(-gg)) * uu;
            }
            u_act[(int64_t) idx * UG_TC_MAX_GROUP + c1] = val;
        }
    }
}

__global__ void ug_down_mxfp4_union8(const uint8_t * arena, int64_t slot_bytes,
                                     const int32_t * d_n_uexp,
                                     const int32_t * grp_cnt, const int32_t * grp_pairs,
                                     const int32_t * grp_u_off, const int32_t * grp_u_cnt,
                                     const int32_t * u_slot, const uint8_t * u_mask,
                                     const float * u_act, float * out) {
    const int ue = blockIdx.x;
    if (ue >= *d_n_uexp) return;

    const int u_off = grp_u_off[ue];
    const int u_cnt = grp_u_cnt[ue];
    const int cnt   = grp_cnt[ue];
    const int per   = (u_cnt + UG_DOWN_SPLIT - 1) / UG_DOWN_SPLIT;
    const int i0    = blockIdx.z * per;
    const int i1    = min(u_cnt, i0 + per);
    if (i0 >= i1) return;

    const int b     = blockIdx.y * UG_DOWN_FP4_BLOCKS_PER_CTA + (threadIdx.x >> 2);
    const int g     = threadIdx.x & 3;
    const int q_off = UG_DOWN_OFF + UG_NBLK + b * (UG_BLOCK / 2) + g * 4;

    if (cnt == 1) {
        float alo[4] = {}, ahi[4] = {};
        for (int li = i0; li < i1; ++li) {
            const int idx = u_off + li;
            const uint8_t * rec = arena + (int64_t) u_slot[idx] * slot_bytes;
            const float a = u_act[(int64_t) idx * UG_TC_MAX_GROUP] * UG_KV_HALF * ug_e8m0(rec[UG_DOWN_OFF + b]);
            const int2 v  = ug_fp4_lookup(*(const uint32_t *) (rec + q_off));
            alo[0] += a * (float) (int8_t) (v.x);
            alo[1] += a * (float) (int8_t) (v.x >> 8);
            alo[2] += a * (float) (int8_t) (v.x >> 16);
            alo[3] += a * (float) (int8_t) (v.x >> 24);
            ahi[0] += a * (float) (int8_t) (v.y);
            ahi[1] += a * (float) (int8_t) (v.y >> 8);
            ahi[2] += a * (float) (int8_t) (v.y >> 16);
            ahi[3] += a * (float) (int8_t) (v.y >> 24);
        }
        const int p = grp_pairs[ue * UG_TC_MAX_GROUP];
        const int64_t base_lo = (int64_t) p * UG_EMBD + b * UG_BLOCK + g * 4;
        const int64_t base_hi = base_lo + (UG_BLOCK / 2);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            atomicAdd(&out[base_lo + q], alo[q]);
            atomicAdd(&out[base_hi + q], ahi[q]);
        }
        return;
    }

    float acc_lo[UG_TC_MAX_GROUP][4] = {};
    float acc_hi[UG_TC_MAX_GROUP][4] = {};
    for (int li = i0; li < i1; ++li) {
        const int idx = u_off + li;
        const uint32_t mask = (uint32_t) u_mask[idx];
        if (mask == 0u) continue;
        const uint8_t * rec = arena + (int64_t) u_slot[idx] * slot_bytes;
        const float sc      = UG_KV_HALF * ug_e8m0(rec[UG_DOWN_OFF + b]);
        const int2 v        = ug_fp4_lookup(*(const uint32_t *) (rec + q_off));
        const float wl0 = (float) (int8_t) (v.x);
        const float wl1 = (float) (int8_t) (v.x >> 8);
        const float wl2 = (float) (int8_t) (v.x >> 16);
        const float wl3 = (float) (int8_t) (v.x >> 24);
        const float wh0 = (float) (int8_t) (v.y);
        const float wh1 = (float) (int8_t) (v.y >> 8);
        const float wh2 = (float) (int8_t) (v.y >> 16);
        const float wh3 = (float) (int8_t) (v.y >> 24);
        const float * act_row = u_act + (int64_t) idx * UG_TC_MAX_GROUP;
#pragma unroll
        for (int c = 0; c < UG_TC_MAX_GROUP; ++c) {
            if (mask & (1u << c)) {
                const float a = act_row[c] * sc;
                acc_lo[c][0] += a * wl0; acc_lo[c][1] += a * wl1;
                acc_lo[c][2] += a * wl2; acc_lo[c][3] += a * wl3;
                acc_hi[c][0] += a * wh0; acc_hi[c][1] += a * wh1;
                acc_hi[c][2] += a * wh2; acc_hi[c][3] += a * wh3;
            }
        }
    }
#pragma unroll
    for (int c = 0; c < UG_TC_MAX_GROUP; ++c) {
        if (c < cnt) {
            const int p = grp_pairs[ue * UG_TC_MAX_GROUP + c];
            const int64_t base_lo = (int64_t) p * UG_EMBD + b * UG_BLOCK + g * 4;
            const int64_t base_hi = base_lo + (UG_BLOCK / 2);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                atomicAdd(&out[base_lo + q], acc_lo[c][q]);
                atomicAdd(&out[base_hi + q], acc_hi[c][q]);
            }
        }
    }
}


// ============================================================================
// R862: Gate + Up + Down 全 3 射影 SM_121a ネイティブ Tensor Core (G<=16)
//   - ug_tc16_build_groups -> ug_tc16_union_prepare -> ug_gate_up_tc16_mxf8f4 -> ug_down_tc16_mxf8f4
//   - pair_renorm[p] を u_act に掛けて中間層 Mid-TopK の残差ノルムを厳密に保存する。
//   - 単体検証 (test_tc_down_r862.cu): Down MMA max_err=0.000000, T=512 で 2.17x 高速化, cos=0.99888, スピル 0 B。
// ============================================================================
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
        int g = (int) cur_grp[e];
        if (g < 0 || grp_cnt[g] >= UG_TC16_MAX_GROUP) {
            g = n_u++;
            grp_exp[g] = e;
            grp_cnt[g] = 0;
            cur_grp[e] = (int16_t) g;
        }
        const int c = grp_cnt[g]++;
        grp_pairs[g * UG_TC16_MAX_GROUP + c] = p;
        grp_toks[g * UG_TC16_MAX_GROUP + c]  = p / k;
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
                                      int32_t * u_slot, uint16_t * u_mask16,
                                      int32_t * tile_ue, int32_t * tile_u_off, int16_t * tile_u_cnt,
                                      unsigned long long * acc_unique_hits,
                                      unsigned long long * acc_total_hits) {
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
        const int p = grp_pairs[ue * UG_TC16_MAX_GROUP + c];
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
        if (smem_mask[u] != 0u) smem_active_u[atomicAdd(&smem_pos, 1)] = (uint16_t) u;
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
        if (acc_unique_hits != nullptr && n_act > 0) atomicAdd(acc_unique_hits, (unsigned long long) n_act);
        if (acc_total_hits != nullptr && smem_total_hits > 0) atomicAdd(acc_total_hits, (unsigned long long) smem_total_hits);
    }
    __syncthreads();

    for (int li = tid; li < n_act; li += blockDim.x) {
        const int u = (int) smem_active_u[li];
        const int idx = smem_base + li;
        u_slot[idx]   = smem_slot[u];
        u_mask16[idx] = (uint16_t) smem_mask[u];
    }
    for (int ti = tid; ti < n_cta_tiles; ti += blockDim.x) {
        const int off_in_grp = ti * units_per_cta;
        const int rem = min(units_per_cta, n_act - off_in_grp);
        const int t_idx = smem_tbase + ti;
        tile_ue[t_idx]    = ue;
        tile_u_off[t_idx] = smem_base + off_in_grp;
        tile_u_cnt[t_idx] = (int16_t) rem;
    }
}

__global__ void ug_gate_up_tc16_mxf8f4(const uint8_t * arena, int64_t slot_bytes,
                                       const uint8_t * x_fp8, const uint8_t * x_sf,
                                       const int32_t * d_n_tiles,
                                       const int32_t * grp_cnt, const int32_t * grp_pairs, const int32_t * grp_toks,
                                       const int32_t * tile_ue, const int32_t * tile_u_off, const int16_t * tile_u_cnt,
                                       const int32_t * u_slot, const uint16_t * u_mask16,
                                       const float * pair_renorm, float limit, float * u_act) {
    const int t_idx = blockIdx.x;
    if (t_idx >= *d_n_tiles) return;

    const int ue    = tile_ue[t_idx];
    const int u_off = tile_u_off[t_idx];
    const int u_cnt = (int) tile_u_cnt[t_idx];
    const int cnt   = grp_cnt[ue];
    const int n_ntiles = (cnt + 7) >> 3;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ uint8_t  sm_x[UG_TC16_MAX_GROUP][UG_TC_STAGE_BLKS * UG_BLOCK];
    __shared__ uint8_t  sm_xsf[UG_TC16_MAX_GROUP][UG_TC_STAGE_BLKS];
    __shared__ uint32_t sm_wg[UG_TC_GU_WARPS][UG_TC_UNITS_PER_WARP][32];
    __shared__ uint32_t sm_wu[UG_TC_GU_WARPS][UG_TC_UNITS_PER_WARP][32];
    __shared__ uint8_t  sm_sg[UG_TC_GU_WARPS][UG_TC_UNITS_PER_WARP][UG_TC_STAGE_BLKS];
    __shared__ uint8_t  sm_su[UG_TC_GU_WARPS][UG_TC_UNITS_PER_WARP][UG_TC_STAGE_BLKS];
    __shared__ int32_t  sm_toks[UG_TC16_MAX_GROUP];
    __shared__ float    sm_renorm[UG_TC16_MAX_GROUP];
    __shared__ int32_t  sm_wslots[UG_TC_GU_WARPS][UG_TC_UNITS_PER_WARP];

    if (threadIdx.x < cnt) {
        sm_toks[threadIdx.x]   = grp_toks[ue * UG_TC16_MAX_GROUP + threadIdx.x];
        const int p            = grp_pairs[ue * UG_TC16_MAX_GROUP + threadIdx.x];
        sm_renorm[threadIdx.x] = pair_renorm[p];
    }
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
                *reinterpret_cast<const uint4 *>(x_fp8 + (int64_t) tok * UG_EMBD + b0 * UG_BLOCK + v16 * 16);
        }
        const int total_sf = cnt * UG_TC_STAGE_BLKS;
        for (int idx = threadIdx.x; idx < total_sf; idx += blockDim.x) {
            const int c   = idx / UG_TC_STAGE_BLKS;
            const int sb  = idx % UG_TC_STAGE_BLKS;
            const int tok = sm_toks[c];
            sm_xsf[c][sb] = x_sf[(int64_t) tok * UG_NBLK + b0 + sb];
        }

        if (w_unit_base < u_cnt) {
#pragma unroll
            for (int u = 0; u < UG_TC_UNITS_PER_WARP; ++u) {
                const int32_t sl = sm_wslots[warp][u];
                if (sl >= 0) {
                    const uint8_t * rec = arena + (int64_t) sl * slot_bytes;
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
                const uint32_t sfa = (uint32_t) ((tid4 & 1) ? sm_su[warp][gid][sb] : sm_sg[warp][gid][sb]);

                {
                    uint32_t bx0 = 0u, bx1 = 0u, sfb = 0x7Fu;
                    if (gid < cnt) {
                        bx0 = *reinterpret_cast<const uint32_t *>(&sm_x[gid][sb * UG_BLOCK + tid4 * 4]);
                        bx1 = *reinterpret_cast<const uint32_t *>(&sm_x[gid][sb * UG_BLOCK + 16 + tid4 * 4]);
                        sfb = (uint32_t) sm_xsf[gid][sb];
                    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                        : "+f"(d0[0]), "+f"(d1[0]), "+f"(d2[0]), "+f"(d3[0])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bx0), "r"(bx1), "r"(sfa), "r"(sfb));
#endif
                }
                if (n_ntiles > 1) {
                    const int c = 8 + gid;
                    uint32_t bx0 = 0u, bx1 = 0u, sfb = 0x7Fu;
                    if (c < cnt) {
                        bx0 = *reinterpret_cast<const uint32_t *>(&sm_x[c][sb * UG_BLOCK + tid4 * 4]);
                        bx1 = *reinterpret_cast<const uint32_t *>(&sm_x[c][sb * UG_BLOCK + 16 + tid4 * 4]);
                        sfb = (uint32_t) sm_xsf[c][sb];
                    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                        : "+f"(d0[1]), "+f"(d1[1]), "+f"(d2[1]), "+f"(d3[1])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bx0), "r"(bx1), "r"(sfa), "r"(sfb));
#endif
                }
            }
        }
        __syncthreads();
    }

    if (valid_u) {
        const int idx = u_off + my_local_u;
        const uint32_t mask = (uint32_t) u_mask16[idx];
        auto store_pair = [&](int nt) {
            const int c0 = nt * 8 + tid4 * 2;
            const int c1 = c0 + 1;
            if (c0 < cnt) {
                float val = 0.0f;
                if (mask & (1u << c0)) {
                    const float gg = fminf(d0[nt], limit);
                    const float uu = fmaxf(-limit, fminf(d2[nt], limit));
                    val = (gg / (1.0f + __expf(-gg)) * uu) * sm_renorm[c0];
                }
                u_act[(int64_t) idx * UG_TC16_MAX_GROUP + c0] = val;
            }
            if (c1 < cnt) {
                float val = 0.0f;
                if (mask & (1u << c1)) {
                    const float gg = fminf(d1[nt], limit);
                    const float uu = fmaxf(-limit, fminf(d3[nt], limit));
                    val = (gg / (1.0f + __expf(-gg)) * uu) * sm_renorm[c1];
                }
                u_act[(int64_t) idx * UG_TC16_MAX_GROUP + c1] = val;
            }
        };
        store_pair(0);
        if (n_ntiles > 1) store_pair(1);
    }
}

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

    const int b0   = blockIdx.y * UG_TC_DOWN_WARPS;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ uint8_t sm_w[UG_TC_DOWN_K_UNITS][UG_TC_DOWN_WARPS * 16];
    __shared__ float   sm_sc[UG_TC_DOWN_K_UNITS][UG_TC_DOWN_WARPS];
    __shared__ float   sm_act[UG_TC_DOWN_K_UNITS][UG_TC16_MAX_GROUP];
    __shared__ uint8_t sm_A[UG_TC_DOWN_WARPS][UG_TC16_MAX_GROUP][UG_TC_DOWN_K_UNITS];
    __shared__ uint8_t sm_sfa[UG_TC_DOWN_WARPS][UG_TC16_MAX_GROUP];
    __shared__ int32_t sm_slots[UG_TC_DOWN_K_UNITS];

    float d0[4] = {}, d1[4] = {}, d2[4] = {}, d3[4] = {};

    for (int base_li = i0; base_li < i1; base_li += UG_TC_DOWN_K_UNITS) {
        const int n_k = min(UG_TC_DOWN_K_UNITS, i1 - base_li);

        if (threadIdx.x < UG_TC_DOWN_K_UNITS) {
            sm_slots[threadIdx.x] = (threadIdx.x < n_k) ? u_slot[u_off + base_li + threadIdx.x] : -1;
        }
        __syncthreads();

        for (int u = warp; u < UG_TC_DOWN_K_UNITS; u += UG_TC_DOWN_WARPS) {
            const int32_t sl = sm_slots[u];
            if (sl >= 0) {
                const uint8_t * rec = arena + (int64_t) sl * slot_bytes;
                *reinterpret_cast<uint32_t *>(&sm_w[u][lane * 4]) =
                    *reinterpret_cast<const uint32_t *>(rec + UG_DOWN_OFF + UG_NBLK + b0 * 16 + lane * 4);
                if (lane < UG_TC_DOWN_WARPS) sm_sc[u][lane] = ug_e8m0(rec[UG_DOWN_OFF + b0 + lane]);
                if (lane < UG_TC16_MAX_GROUP) {
                    sm_act[u][lane] = (lane < cnt) ? u_act[(int64_t) (u_off + base_li + u) * UG_TC16_MAX_GROUP + lane] : 0.0f;
                }
            } else {
                *reinterpret_cast<uint32_t *>(&sm_w[u][lane * 4]) = 0u;
                if (lane < UG_TC_DOWN_WARPS)  sm_sc[u][lane]  = 0.0f;
                if (lane < UG_TC16_MAX_GROUP) sm_act[u][lane] = 0.0f;
            }
        }
        __syncthreads();

        {
            const int t    = lane >> 1;
            const int half = lane & 1;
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

        const uint32_t a0  = *reinterpret_cast<const uint32_t *>(&sm_A[warp][gid][tid4 * 4]);
        const uint32_t a1  = *reinterpret_cast<const uint32_t *>(&sm_A[warp][gid + 8][tid4 * 4]);
        const uint32_t a2  = *reinterpret_cast<const uint32_t *>(&sm_A[warp][gid][16 + tid4 * 4]);
        const uint32_t a3  = *reinterpret_cast<const uint32_t *>(&sm_A[warp][gid + 8][16 + tid4 * 4]);
        const uint32_t sfa = (uint32_t) sm_sfa[warp][gid + ((tid4 & 1) << 3)];
        const uint32_t sfb = 0x7Fu;

        const int u_lo = tid4 * 4;
        const int u_hi = 16 + tid4 * 4;
        const int w_off_base = warp * 16;

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int byte_col = w_off_base + ((nt & 1) * 8 + gid);
            const bool use_hi  = (nt >= 2);
            uint32_t b0_p, b1_p;
            if (!use_hi) {
                const uint32_t p0 = (sm_w[u_lo + 0][byte_col] & 0x0Fu)
                                  | ((uint32_t) (sm_w[u_lo + 1][byte_col] & 0x0Fu) << 8)
                                  | ((uint32_t) (sm_w[u_lo + 2][byte_col] & 0x0Fu) << 16)
                                  | ((uint32_t) (sm_w[u_lo + 3][byte_col] & 0x0Fu) << 24);
                const uint32_t p1 = (sm_w[u_hi + 0][byte_col] & 0x0Fu)
                                  | ((uint32_t) (sm_w[u_hi + 1][byte_col] & 0x0Fu) << 8)
                                  | ((uint32_t) (sm_w[u_hi + 2][byte_col] & 0x0Fu) << 16)
                                  | ((uint32_t) (sm_w[u_hi + 3][byte_col] & 0x0Fu) << 24);
                b0_p = p0 << 2;
                b1_p = p1 << 2;
            } else {
                const uint32_t p0 = (sm_w[u_lo + 0][byte_col] & 0xF0u)
                                  | ((uint32_t) (sm_w[u_lo + 1][byte_col] & 0xF0u) << 8)
                                  | ((uint32_t) (sm_w[u_lo + 2][byte_col] & 0xF0u) << 16)
                                  | ((uint32_t) (sm_w[u_lo + 3][byte_col] & 0xF0u) << 24);
                const uint32_t p1 = (sm_w[u_hi + 0][byte_col] & 0xF0u)
                                  | ((uint32_t) (sm_w[u_hi + 1][byte_col] & 0xF0u) << 8)
                                  | ((uint32_t) (sm_w[u_hi + 2][byte_col] & 0xF0u) << 16)
                                  | ((uint32_t) (sm_w[u_hi + 3][byte_col] & 0xF0u) << 24);
                b0_p = p0 >> 2;
                b1_p = p1 >> 2;
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                : "+f"(d0[nt]), "+f"(d1[nt]), "+f"(d2[nt]), "+f"(d3[nt])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_p), "r"(b1_p), "r"(sfa), "r"(sfb));
#endif
        }
        __syncthreads();
    }

    const int b_chan_base = (b0 + warp) * UG_BLOCK;
    if (gid < cnt) {
        const int p0 = grp_pairs[ue * UG_TC16_MAX_GROUP + gid];
        const int64_t base0 = (int64_t) p0 * UG_EMBD + b_chan_base;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int ch = nt * 8 + tid4 * 2;
            atomicAdd(&out[base0 + ch],     d0[nt]);
            atomicAdd(&out[base0 + ch + 1], d1[nt]);
        }
    }
    if (gid + 8 < cnt) {
        const int p1 = grp_pairs[ue * UG_TC16_MAX_GROUP + gid + 8];
        const int64_t base1 = (int64_t) p1 * UG_EMBD + b_chan_base;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int ch = nt * 8 + tid4 * 2;
            atomicAdd(&out[base1 + ch],     d2[nt]);
            atomicAdd(&out[base1 + ch + 1], d3[nt]);
        }
    }
}

__global__ void ug_gate_up_miss(const uint8_t * arena, int64_t slot_bytes, const int8_t * xq, const float * xd, int k, int m,
                                const int32_t * miss, const int32_t * miss_slot, int n_miss, const float * pair_renorm, float limit, float * act_miss) {
    const int i = blockIdx.x * UG_GU_WARPS + threadIdx.x / UG_WARP, lane = threadIdx.x % UG_WARP;
    if (i >= n_miss) return;
    const int t = miss[i] / m / k;
    const float2 gu = ug_mxfp4_dot2(arena + (int64_t) miss_slot[i] * slot_bytes, xq + (int64_t) t * UG_EMBD, xd + t * UG_NBLK, lane);
    const float g = gu.x, u = gu.y;
    if (lane == 0) {
        const float gg = fminf(g, limit), uu = fmaxf(-limit, fminf(u, limit));
        act_miss[i] = (gg / (1.0f + __expf(-gg)) * uu) * pair_renorm[miss[i] / m];
    }
}

__global__ void ug_scatter_miss(const int32_t * miss, const int32_t * miss_slot, const float * act_miss, int n_miss, int32_t * job_slot, float * act) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_miss) return;
    job_slot[miss[i]] = miss_slot[i];
    act[miss[i]] = act_miss[i];
}

static constexpr int   UG_ROUTER_WARPS    = 8;
static constexpr float UG_SOFTPLUS_LINEAR = 20.0f;
__global__ void ug_router_topk(const __half * r, const float * b, const float * x, int k, int32_t * ids) {
    __shared__ float sc[UG_EXPERTS];
    const int t = blockIdx.x, warp = threadIdx.x / UG_WARP, lane = threadIdx.x % UG_WARP;
    const float * xt = x + (int64_t) t * UG_EMBD;
    for (int e = warp; e < UG_EXPERTS; e += UG_ROUTER_WARPS) {
        const __half2 * row = (const __half2 *) (r + (int64_t) e * UG_EMBD);
        float acc = 0.0f;
        for (int i = lane; i < UG_EMBD / 2; i += UG_WARP) {
            const float2 w = __half22float2(row[i]);
            acc += w.x * xt[2 * i] + w.y * xt[2 * i + 1];
        }
        for (int o = UG_WARP / 2; o > 0; o /= 2) acc += __shfl_xor_sync(0xffffffff, acc, o);
        if (lane == 0) sc[e] = sqrtf(acc > UG_SOFTPLUS_LINEAR ? acc : log1pf(__expf(acc))) + b[e];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 0; i < k; ++i) {
            int best = 0;
            for (int e = 1; e < UG_EXPERTS; ++e) if (sc[e] > sc[best]) best = e;
            ids[t * k + i] = best;
            sc[best] = -INFINITY;
        }
    }
}

__global__ void ug_pf_lookup(const int32_t * slot_of, int il, const int32_t * ids, int m, int n_jobs, const int32_t * units,
                             uint8_t * ref, int ref_max, int32_t * miss, int32_t * n_miss) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_jobs) return;
    const int e = ids[j / m], u = units[j];
    if (e < 0 || u < 0) return;
    const int32_t sl = slot_of[((int64_t) il * UG_EXPERTS + e) * UG_FF + u];
    if (sl >= 0) ref[sl] = (uint8_t) min((int) ref[sl] + 1, ref_max);
    else miss[atomicAdd(n_miss, 1)] = j;
}

// ---------------------------------------------------------------- ランタイム状態
struct ug_sketch { int r = 0; int8_t * vh[2] = {}; float * vh_s[2] = {}; int8_t * us[2] = {}; float * us_s[2] = {}; };

struct ug_state {
    bool ok = false;
    bool down_mxfp4 = false;
    int n_layers = 0, m = UG_DEFAULT_M, m_demand = UG_DEFAULT_M, m_min = UG_DEFAULT_M_MIN;
    int m_demand_max_t = UG_DEFAULT_M_DEMAND_MAX_T;   // R859: 投機検証バッチへ m_demand を適用する上限 T
    float spec_decay = UG_DEFAULT_SPEC_DECAY;         // R859: ドラフト位置 t>=1 の要求減衰率（1.0 = 無効）
    bool batch_union = false;                         // R859: true = T=2..8 で Batch-Union GPU 重複排除を有効化
    int tc_union = UG_DEFAULT_TC_UNION;               // R861: 0=無効, 1=SM_121a mxf8f6f4, 2=SM_121a mxf4
    int tc_union_min_t = UG_DEFAULT_TC_UNION_MIN_T;   // R861: TC Batch-Union 発動下限 T
    float cache_bonus = UG_DEFAULT_CACHE_BONUS;       // R862: キャッシュ済みニューロンのスコア優先係数
    int mid_topk = UG_DEFAULT_MID_TOPK;               // R862: 中間層で維持するエキスパート数 (0=無効)
    int mid_start = UG_DEFAULT_MID_START;             // R862: Mid-TopK 開始層
    int mid_end = UG_DEFAULT_MID_END;                 // R862: Mid-TopK 終了層
    int rank = UG_DEFAULT_RANK, io_threads = UG_DEFAULT_IO_THREADS, io_depth = UG_DEFAULT_IO_DEPTH;
    bool m_demand_prefill = false;
    bool w_demand = false;
    bool proj_dp4a = false;
    bool uring_ok = false;
    bool uring_fixed_files = false;
    bool uring_fixed_bufs = false;
    struct io_uring ring;
    std::vector<void *> ring_buf;
    int io_rings = UG_DEFAULT_IO_RINGS;
    int64_t gap_records = UG_DEFAULT_GAP_RECORDS;
    int ref_max = UG_DEFAULT_REF_MAX;
    std::vector<struct io_uring> xring;
    std::vector<std::vector<void *>> xbuf;
    struct io_uring pf_ring;
    std::vector<void *> pf_buf;
    std::mutex mu_slots;
    std::mutex mu_pf;
    std::condition_variable cv_pf;
    int pf_k = 0;
    int pf_depth = UG_DEFAULT_PF_DEPTH;
    __half * router[UG_LAYERS] = {}; float * router_b[UG_LAYERS] = {};
    struct pf_set {
        int32_t * ids = nullptr, * units = nullptr, * miss = nullptr, * n_miss = nullptr; float * h = nullptr;
        size_t cap_ids = 0, cap_units = 0, cap_miss = 0, cap_h = 0;
        cudaEvent_t ev = nullptr;
        int layer = -1, pairs = 0;
    };
    std::vector<pf_set> pf_sets;
    std::deque<int> pf_queue;
    long long pf_issued[UG_LAYERS] = {}, pf_done[UG_LAYERS] = {};
    long long step = 0;
    long long pf_reads = 0, pf_waits = 0; double pf_wait_s = 0;
    int64_t record = 0, slot_bytes = 0, n_slots = 0, hand = 0;
    uint8_t * arena = nullptr;
    int32_t * slot_of = nullptr;
    uint8_t * ref = nullptr;
    float * score = nullptr;
    std::vector<int64_t> slot_key;
    std::vector<uint8_t> pinned;
    bool pf_nowait = false;
    std::vector<std::vector<uint16_t>> rank_of;
    std::vector<int> pack_fd;
    ug_sketch sk[UG_LAYERS];
    // 呼び出し単位スクラッチ（GPU / Managed）
    float * h = nullptr; int32_t * units = nullptr, * job_slot = nullptr, * miss = nullptr, * n_miss = nullptr; float * act = nullptr;
    int32_t * miss_e = nullptr, * miss_u = nullptr, * n_skip = nullptr;
    int32_t * pair_demand = nullptr;
    int8_t * xq = nullptr; float * xdq = nullptr;
    int32_t * miss_slot = nullptr; float * act_miss = nullptr;
    cudaEvent_t ev_lookup = nullptr;
    // R859: Batch-Union GPU スクラッチ（GPU デバイスメモリ専用・同期不要）
    int32_t  * d_n_uexp = nullptr;
    int32_t  * d_n_unique = nullptr;
    int32_t  * grp_exp = nullptr;
    int32_t  * grp_cnt = nullptr;
    int32_t  * grp_pairs = nullptr;
    int32_t  * grp_toks = nullptr;
    int32_t  * grp_u_off = nullptr;
    int32_t  * grp_u_cnt = nullptr;
    int32_t  * u_slot = nullptr;
    uint8_t  * u_mask = nullptr;
    uint16_t * u_group = nullptr;
    float    * u_act = nullptr;
    unsigned long long * union_unique_hits = nullptr;
    unsigned long long * union_total_hits  = nullptr;
    size_t cap_u_pairs = 0, cap_u_jobs = 0;
    // R861: SM_121a TC + T>=16 Batch-Union 専用 GPU スクラッチ
    int32_t  * d_n_tiles = nullptr;
    int32_t  * tc_tile_ue = nullptr;
    int32_t  * tc_tile_u_off = nullptr;
    int16_t  * tc_tile_u_cnt = nullptr;
    uint8_t  * tc_x_q = nullptr;
    uint8_t  * tc_x_sf = nullptr;
    size_t cap_tc_tiles = 0, cap_tc_x = 0, cap_tc_xsf = 0;
    uint16_t * tc_u_mask16 = nullptr;
    size_t cap_tc_mask16 = 0;
    int32_t  * eff_ids = nullptr;
    float    * pair_renorm = nullptr;
    size_t cap_eff_ids = 0, cap_renorm = 0;
    // R859: CPU 側ゼロ malloc 世代番号式ミス重複排除ハッシュ表（bg_worker またはメインスレッドが排他所有）
    std::vector<int64_t>  dedup_keys;
    std::vector<int64_t>  dedup_slots;
    std::vector<uint32_t> dedup_gen;
    uint32_t dedup_cur_gen = 0;
    // R842: 共有 expert オーバーラップ用バックグラウンド I/O 状態
    struct bg_io_req {
        int il = -1, T = 0, k = 0, m = 0, n_pairs = 0, n_jobs = 0;
        float limit = 0.0f;
    };
    std::mutex mu_bg;
    std::condition_variable cv_bg;
    bool bg_started = false;
    int bg_state = UG_BG_IDLE;
    bg_io_req bg_req;
    int bg_n_miss = 0;
    double bg_wait_s = 0.0, bg_io_s = 0.0;
    // 統計
    long long calls = 0, jobs = 0, misses = 0, skipped = 0, reads = 0, calls_window = 0, clock_steps = 0;
    double io_s = 0, wait_s = 0, assign_s = 0, read_s = 0;
    std::chrono::steady_clock::time_point t_start = std::chrono::steady_clock::now();
};

static ug_state & ug() { static ug_state & s = *new ug_state; return s; }

static bool ug_read_all(int fd, void * dst, size_t n, off_t off) {
    size_t got = 0;
    while (got < n) {
        const ssize_t r = pread(fd, (char *) dst + got, n - got, off + got);
        if (r <= 0) return false;
        got += r;
    }
    return true;
}

static void ug_load_sketch(ug_state & s, int il, const std::string & dir) {
    const size_t E = UG_EXPERTS, R = UG_SKETCH_FILE_RANK, r = s.rank;
    const size_t vh_b = E * R * UG_EMBD, vhs_b = E * R * 4, us_b = E * UG_FF * R, uss_b = E * UG_FF * 4, part = vh_b + vhs_b + us_b + uss_b;
    char path[1024];
    snprintf(path, sizeof(path), "%s/sketch-%02d.bin", dir.c_str(), il);
    const int fd = open(path, O_RDONLY);
    GGML_ASSERT(fd >= 0 && "R822: sketch file missing");
    std::vector<char> buf(2 * part);
    GGML_ASSERT(ug_read_all(fd, buf.data(), buf.size(), 0));
    close(fd);
    ug_sketch & k = s.sk[il];
    k.r = (int) r;
    if (r == R) {
        for (int w = 0; w < 2; ++w) {
            const char * b = buf.data() + w * part;
            CUDA_CHECK(cudaMalloc(&k.vh[w], vh_b));    CUDA_CHECK(cudaMemcpy(k.vh[w], b, vh_b, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&k.vh_s[w], vhs_b)); CUDA_CHECK(cudaMemcpy(k.vh_s[w], b + vh_b, vhs_b, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&k.us[w], us_b));    CUDA_CHECK(cudaMemcpy(k.us[w], b + vh_b + vhs_b, us_b, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&k.us_s[w], uss_b)); CUDA_CHECK(cudaMemcpy(k.us_s[w], b + vh_b + vhs_b + us_b, uss_b, cudaMemcpyHostToDevice));
        }
        return;
    }
    std::vector<int8_t> vh(E * r * UG_EMBD), us(E * UG_FF * r);
    std::vector<float> vhs(E * r);
    for (int w = 0; w < 2; ++w) {
        const char * b = buf.data() + w * part;
        for (size_t e = 0; e < E; ++e) {
            memcpy(&vh[e * r * UG_EMBD], b + e * R * UG_EMBD, r * UG_EMBD);
            memcpy(&vhs[e * r], b + vh_b + e * R * 4, r * 4);
            for (int u = 0; u < UG_FF; ++u) memcpy(&us[(e * UG_FF + u) * r], b + vh_b + vhs_b + (e * UG_FF + u) * R, r);
        }
        CUDA_CHECK(cudaMalloc(&k.vh[w], vh.size()));       CUDA_CHECK(cudaMemcpy(k.vh[w], vh.data(), vh.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&k.us[w], us.size()));       CUDA_CHECK(cudaMemcpy(k.us[w], us.data(), us.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&k.vh_s[w], vhs.size() * 4)); CUDA_CHECK(cudaMemcpy(k.vh_s[w], vhs.data(), vhs.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&k.us_s[w], uss_b));         CUDA_CHECK(cudaMemcpy(k.us_s[w], b + vh_b + vhs_b + us_b, uss_b, cudaMemcpyHostToDevice));
    }
}

struct ug_unit_read { int il, e, u; int64_t slot; };

static void ug_read_units(ug_state & s, std::vector<ug_unit_read> & want, struct io_uring * ring, std::vector<void *> & rbuf) {
    if (want.empty()) return;
    std::sort(want.begin(), want.end(), [&](const ug_unit_read & a, const ug_unit_read & b) {
        if (a.il != b.il) return a.il < b.il;
        if (a.e != b.e) return a.e < b.e;
        return s.rank_of[a.il][a.e * UG_FF + a.u] < s.rank_of[b.il][b.e * UG_FF + b.u];
    });
    struct span { size_t first, last; };
    std::vector<span> spans;
    for (size_t i = 0; i < want.size(); ++i) {
        const auto & w = want[i];
        const int64_t rk = s.rank_of[w.il][w.e * UG_FF + w.u];
        if (!spans.empty()) {
            const auto & pw = want[spans.back().last];
            const int64_t prk = s.rank_of[pw.il][pw.e * UG_FF + pw.u];
            const int64_t frk = s.rank_of[want[spans.back().first].il][want[spans.back().first].e * UG_FF + want[spans.back().first].u];
            if (pw.il == w.il && pw.e == w.e && rk - prk <= s.gap_records && (rk - frk + 1) * s.record <= UG_MAX_SPAN) { spans.back().last = i; continue; }
        }
        spans.push_back({ i, i });
    }
    std::vector<span> reads;
    for (const auto & sp : spans) {
        size_t a = sp.first;
        while (a <= sp.last) {
            size_t b = a;
            const auto rk = [&](size_t i) { return (int64_t) s.rank_of[want[i].il][want[i].e * UG_FF + want[i].u]; };
            while (b + 1 <= sp.last && (rk(b + 1) - rk(a) + 1) * s.record + 2 * UG_ALIGN <= UG_URING_SPAN) ++b;
            reads.push_back({ a, b });
            a = b + 1;
        }
    }
    auto bounds = [&](const span & r, int64_t & abegin, int64_t & aend) {
        const auto & a = want[r.first];
        const auto & b = want[r.last];
        const int64_t r0 = s.rank_of[a.il][a.e * UG_FF + a.u], r1 = s.rank_of[b.il][b.e * UG_FF + b.u];
        const int64_t begin = ((int64_t) a.e * UG_FF + r0) * s.record, end = ((int64_t) a.e * UG_FF + r1 + 1) * s.record;
        abegin = begin / UG_ALIGN * UG_ALIGN;
        aend = (end + UG_ALIGN - 1) / UG_ALIGN * UG_ALIGN;
    };
    auto scatter = [&](const span & r, const char * buf, int64_t abegin) {
        for (size_t i = r.first; i <= r.last; ++i) {
            const auto & w = want[i];
            const int64_t off = ((int64_t) w.e * UG_FF + s.rank_of[w.il][w.e * UG_FF + w.u]) * s.record - abegin;
            memcpy(s.arena + w.slot * s.slot_bytes, buf + off, s.record);
        }
    };
    long long fails = 0;
    auto uring_range = [&](struct io_uring * ring, std::vector<void *> & rbuf, size_t r_begin, size_t r_end) -> long long {
        long long fails = 0;
        const bool use_fixed_files = (ring == &s.ring) && s.uring_fixed_files;
        const bool use_fixed_bufs  = (ring == &s.ring) && s.uring_fixed_bufs;
        const bool direct_arena    = s.down_mxfp4 && (s.record == UG_RECORD_8K) && ((s.slot_bytes % UG_ALIGN) == 0);
        std::vector<int> free_buf;
        for (int i = 0; i < (int) rbuf.size(); ++i) free_buf.push_back(i);
        struct inflight_read { size_t ri; int64_t ab; int expected; bool is_direct; };
        std::vector<inflight_read> inflight(rbuf.size());
        size_t next = r_begin, done = r_begin;
        while (done < r_end) {
            int queued = 0;
            while (next < r_end && !free_buf.empty()) {
                const int bi = free_buf.back(); free_buf.pop_back();
                struct io_uring_sqe * sqe = io_uring_get_sqe(ring);
                const int il_r = want[reads[next].first].il;
                const int fd_or_idx = use_fixed_files ? il_r : s.pack_fd[il_r];
                if (direct_arena && reads[next].first == reads[next].last) {
                    const auto & w = want[reads[next].first];
                    const int64_t off = ((int64_t) w.e * UG_FF + s.rank_of[w.il][w.e * UG_FF + w.u]) * s.record;
                    io_uring_prep_read(sqe, fd_or_idx, s.arena + w.slot * s.slot_bytes, (unsigned) s.record, off);
                    inflight[bi] = { next, off, (int) s.record, true };
                } else {
                    int64_t ab, ae;
                    bounds(reads[next], ab, ae);
                    if (use_fixed_bufs) {
                        io_uring_prep_read_fixed(sqe, fd_or_idx, rbuf[bi], (unsigned) (ae - ab), ab, bi);
                    } else {
                        io_uring_prep_read(sqe, fd_or_idx, rbuf[bi], (unsigned) (ae - ab), ab);
                    }
                    inflight[bi] = { next, ab, (int) (ae - ab), false };
                }
                if (use_fixed_files) {
                    sqe->flags |= IOSQE_FIXED_FILE;
                }
                io_uring_sqe_set_data64(sqe, (uint64_t) bi);
                ++next; ++queued;
            }
            if (queued) io_uring_submit(ring);
            struct io_uring_cqe * cqe;
            if (io_uring_wait_cqe(ring, &cqe) < 0) { ++fails; break; }
            unsigned head; unsigned n = 0;
            io_uring_for_each_cqe(ring, head, cqe) {
                const int bi = (int) io_uring_cqe_get_data64(cqe);
                const auto ent = inflight[bi];
                if (cqe->res != ent.expected) ++fails;
                else if (!ent.is_direct) scatter(reads[ent.ri], (const char *) rbuf[bi], ent.ab);
                free_buf.push_back(bi);
                ++done; ++n;
            }
            io_uring_cq_advance(ring, n);
        }
        return fails;
    };
    if (s.uring_ok) {
        const bool split = ring == &s.ring && s.io_rings > 1 && reads.size() >= (size_t) s.io_rings;
        if (!split) {
            fails = uring_range(ring, rbuf, 0, reads.size());
        } else {
            const size_t n = reads.size(), per = (n + s.io_rings - 1) / s.io_rings;
            std::vector<long long> f(s.io_rings, 0);
            std::vector<std::thread> pool;
            for (int i = 1; i < s.io_rings; ++i) {
                const size_t b = std::min(n, i * per), e = std::min(n, (i + 1) * per);
                pool.emplace_back([&, i, b, e] { f[i] = uring_range(&s.xring[i - 1], s.xbuf[i - 1], b, e); });
            }
            f[0] = uring_range(ring, rbuf, 0, std::min(n, per));
            for (auto & t : pool) t.join();
            for (long long v : f) fails += v;
        }
    } else {
        std::atomic<size_t> next{0};
        std::atomic<long long> afails{0};
        auto worker = [&]() {
            void * buf = nullptr;
            if (posix_memalign(&buf, UG_ALIGN, UG_URING_SPAN)) { ++afails; return; }
            for (size_t k; (k = next.fetch_add(1)) < reads.size();) {
                int64_t ab, ae;
                bounds(reads[k], ab, ae);
                if (!ug_read_all(s.pack_fd[want[reads[k].first].il], buf, ae - ab, ab)) { ++afails; continue; }
                scatter(reads[k], (const char *) buf, ab);
            }
            free(buf);
        };
        std::vector<std::thread> pool;
        const int n = std::min<int>(s.io_threads, (int) std::max<size_t>(1, reads.size()));
        for (int i = 0; i < n; ++i) pool.emplace_back(worker);
        for (auto & t : pool) t.join();
        fails = afails;
    }
    s.reads += (long long) reads.size();
    GGML_ASSERT(fails == 0 && "R822: pack read failed");
}

static int64_t ug_take_slot(ug_state & s) {
    for (;;) {
        ++s.clock_steps;
        const int64_t i = s.hand;
        s.hand = (s.hand + 1) % s.n_slots;
        if (s.pinned[i]) continue;
        if (s.ref[i]) { --s.ref[i]; continue; }
        if (s.slot_key[i] >= 0) s.slot_of[s.slot_key[i]] = -1;
        s.slot_key[i] = -1;
        return i;
    }
}

static void ug_pf_loop(ug_state * sp) {
    ug_state & s = *sp;
    for (;;) {
        int si;
        {
            std::unique_lock<std::mutex> lk(s.mu_pf);
            s.cv_pf.wait(lk, [&] { return !s.pf_queue.empty(); });
            si = s.pf_queue.front();
        }
        auto & ps = s.pf_sets[si];
        CUDA_CHECK(cudaEventSynchronize(ps.ev));
        const int il = ps.layer, n = *ps.n_miss, m = s.m;
        std::vector<ug_unit_read> want;
        {
            std::lock_guard<std::mutex> lk(s.mu_slots);
            std::unordered_map<int64_t, int64_t> seen;
            for (int i = 0; i < n; ++i) {
                const int j = ps.miss[i];
                if (j / m >= ps.pairs) continue;
                const int e = ps.ids[j / m], u = ps.units[j];
                const int64_t key = ((int64_t) il * UG_EXPERTS + e) * UG_FF + u;
                if (s.slot_of[key] != -1 || seen.count(key)) continue;
                const int64_t slot = ug_take_slot(s);
                s.slot_key[slot] = key;
                s.ref[slot] = 1;
                s.pinned[slot] = UG_PIN_PREFETCH;
                s.slot_of[key] = UG_INFLIGHT_BASE - (int32_t) slot;
                seen.emplace(key, slot);
                want.push_back({ il, e, u, slot });
            }
        }
        if (!want.empty()) ug_read_units(s, want, &s.pf_ring, s.pf_buf);
        {
            std::lock_guard<std::mutex> lk(s.mu_slots);
            for (const auto & w : want) {
                s.slot_of[((int64_t) w.il * UG_EXPERTS + w.e) * UG_FF + w.u] = (int32_t) w.slot;
                s.pinned[w.slot] = 0;
            }
        }
        std::lock_guard<std::mutex> lk(s.mu_pf);
        s.pf_reads += (long long) want.size();
        s.pf_done[il] = s.pf_issued[il];
        s.pf_queue.pop_front();
        s.cv_pf.notify_all();
    }
}

static int ug_meta_int(const std::string & text, const char * key) {
    const size_t p = text.find(std::string("\"") + key + "\"");
    GGML_ASSERT(p != std::string::npos);
    return atoi(text.c_str() + text.find(':', p) + 1);
}

static void ug_init(ug_state & s) {
    const char * pack = getenv("LLAMA_UNIT_GPU_PACK");
    const char * sketch = getenv("LLAMA_UNIT_GPU_SKETCH");
    GGML_ASSERT(pack && sketch && "R822: LLAMA_UNIT_GPU_PACK and LLAMA_UNIT_GPU_SKETCH are required");
    if (const char * v = getenv("LLAMA_UNIT_GPU_M")) s.m = atoi(v);
    s.m_demand = s.m;
    if (const char * v = getenv("LLAMA_UNIT_GPU_M_DEMAND")) {
        const int md = atoi(v);
        if (md > 0 && md < s.m) s.m_demand = md;
    }
    s.m_demand_prefill = getenv("LLAMA_UNIT_GPU_M_DEMAND_PREFILL") && atoi(getenv("LLAMA_UNIT_GPU_M_DEMAND_PREFILL")) != 0;
    s.m_demand_max_t   = getenv("LLAMA_UNIT_GPU_M_DEMAND_MAX_T") ? std::max(1, atoi(getenv("LLAMA_UNIT_GPU_M_DEMAND_MAX_T"))) : UG_DEFAULT_M_DEMAND_MAX_T;
    if (const char * v = getenv("LLAMA_UNIT_GPU_SPEC_DECAY")) {
        const float d = (float) atof(v);
        s.spec_decay = std::max(0.1f, std::min(1.0f, d));
    }
    s.batch_union = (getenv("LLAMA_UNIT_GPU_BATCH_UNION") ? atoi(getenv("LLAMA_UNIT_GPU_BATCH_UNION")) : UG_DEFAULT_BATCH_UNION) != 0;
    s.tc_union = getenv("LLAMA_UNIT_GPU_TC_UNION") ? atoi(getenv("LLAMA_UNIT_GPU_TC_UNION")) : UG_DEFAULT_TC_UNION;
    s.tc_union_min_t = getenv("LLAMA_UNIT_GPU_TC_UNION_MIN_T") ? std::max(2, atoi(getenv("LLAMA_UNIT_GPU_TC_UNION_MIN_T"))) : UG_DEFAULT_TC_UNION_MIN_T;
    if (const char * v = getenv("LLAMA_UNIT_GPU_CACHE_BONUS")) s.cache_bonus = std::max(0.0f, (float) atof(v));
    if (const char * v = getenv("LLAMA_UNIT_GPU_MID_TOPK"))    s.mid_topk    = std::max(0, atoi(v));
    if (const char * v = getenv("LLAMA_UNIT_GPU_MID_START"))   s.mid_start   = std::max(0, atoi(v));
    if (const char * v = getenv("LLAMA_UNIT_GPU_MID_END"))     s.mid_end     = std::max(0, atoi(v));
    s.w_demand = getenv("LLAMA_UNIT_GPU_W_DEMAND") && atoi(getenv("LLAMA_UNIT_GPU_W_DEMAND")) != 0;
    if (const char * v = getenv("LLAMA_UNIT_GPU_M_MIN")) s.m_min = std::max(1, std::min(s.m, atoi(v)));
    s.proj_dp4a = getenv("LLAMA_UNIT_GPU_PROJ_DP4A") && atoi(getenv("LLAMA_UNIT_GPU_PROJ_DP4A")) != 0;
    if (const char * v = getenv("LLAMA_UNIT_GPU_RANK")) s.rank = atoi(v);
    if (const char * v = getenv("LLAMA_UNIT_GPU_IO_THREADS")) s.io_threads = atoi(v);
    if (const char * v = getenv("LLAMA_UNIT_GPU_IO_DEPTH")) s.io_depth = atoi(v);
    if (const char * v = getenv("LLAMA_UNIT_GPU_GAP")) s.gap_records = atoll(v);
    if (const char * v = getenv("LLAMA_UNIT_GPU_REF_MAX")) s.ref_max = std::max(1, std::min(UINT8_MAX, atoi(v)));
    GGML_ASSERT(s.rank > 0 && s.rank <= UG_SKETCH_FILE_RANK && s.rank % 4 == 0 && s.m > 0 && s.m <= UG_FF);
    const double cache_gb = getenv("LLAMA_UNIT_GPU_CACHE_GB") ? atof(getenv("LLAMA_UNIT_GPU_CACHE_GB")) : UG_DEFAULT_CACHE_GB;
    std::string meta;
    {
        FILE * f = fopen((std::string(pack) + "/meta.json").c_str(), "r");
        GGML_ASSERT(f);
        char b[4096]; const size_t n = fread(b, 1, sizeof(b) - 1, f); b[n] = 0; meta = b; fclose(f);
    }
    s.record = ug_meta_int(meta, "record");
    GGML_ASSERT((s.record == UG_RECORD_FP8 || s.record == UG_RECORD_8K) && ug_meta_int(meta, "h") == UG_FF && ug_meta_int(meta, "experts") == UG_EXPERTS);
    s.down_mxfp4 = (s.record == UG_RECORD_8K);
    s.slot_bytes = s.record;
    for (int il = 0; il < UG_LAYERS; ++il) {
        char p[1024];
        snprintf(p, sizeof(p), "%s/hot-%02d.bin", pack, il);
        const int fd = open(p, O_RDONLY | O_DIRECT);
        if (fd < 0) break;
        s.pack_fd.push_back(fd);
        snprintf(p, sizeof(p), "%s/hot-units-%02d.u16", pack, il);
        std::vector<uint16_t> order((size_t) UG_EXPERTS * UG_FF), rank((size_t) UG_EXPERTS * UG_FF);
        const int uf = open(p, O_RDONLY);
        GGML_ASSERT(uf >= 0 && ug_read_all(uf, order.data(), order.size() * 2, 0));
        close(uf);
        for (int e = 0; e < UG_EXPERTS; ++e) for (int r = 0; r < UG_FF; ++r) rank[(size_t) e * UG_FF + order[(size_t) e * UG_FF + r]] = (uint16_t) r;
        s.rank_of.push_back(std::move(rank));
    }
    s.n_layers = (int) s.pack_fd.size();
    GGML_ASSERT(s.n_layers > 0);
    if (s.io_depth > 0 && io_uring_queue_init(s.io_depth, &s.ring, 0) == 0) {
        s.ring_buf.resize(s.io_depth);
        for (auto & b : s.ring_buf) GGML_ASSERT(posix_memalign(&b, UG_ALIGN, UG_URING_SPAN) == 0);
        s.uring_ok = true;
        const int want_fixed = getenv("LLAMA_UNIT_GPU_URING_FIXED") ? atoi(getenv("LLAMA_UNIT_GPU_URING_FIXED")) : UG_DEFAULT_URING_FIXED;
        if (want_fixed != 0) {
            if (io_uring_register_files(&s.ring, s.pack_fd.data(), (unsigned) s.pack_fd.size()) == 0) {
                s.uring_fixed_files = true;
            }
            std::vector<struct iovec> iovs(s.ring_buf.size());
            for (size_t i = 0; i < s.ring_buf.size(); ++i) {
                iovs[i].iov_base = s.ring_buf[i];
                iovs[i].iov_len  = UG_URING_SPAN;
            }
            if (io_uring_register_buffers(&s.ring, iovs.data(), (unsigned) iovs.size()) == 0) {
                s.uring_fixed_bufs = true;
            }
        }
        if (const char * v = getenv("LLAMA_UNIT_GPU_IO_RINGS")) s.io_rings = std::max(1, atoi(v));
        s.xring.resize(s.io_rings - 1);
        s.xbuf.resize(s.io_rings - 1);
        for (int i = 0; i + 1 < s.io_rings; ++i) {
            GGML_ASSERT(io_uring_queue_init(s.io_depth, &s.xring[i], 0) == 0);
            s.xbuf[i].resize(s.io_depth);
            for (auto & b : s.xbuf[i]) GGML_ASSERT(posix_memalign(&b, UG_ALIGN, UG_URING_SPAN) == 0);
        }
    }
    s.n_slots = (int64_t) (cache_gb * UG_GB / s.slot_bytes);
    void * a = mmap(nullptr, s.n_slots * s.slot_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    GGML_ASSERT(a != MAP_FAILED);
    if (madvise(a, s.n_slots * s.slot_bytes, MADV_HUGEPAGE) != 0) fprintf(stderr, "R822: madvise(MADV_HUGEPAGE) failed (%s)\n", strerror(errno));
    s.arena = (uint8_t *) a;
    if (mlock(s.arena, s.n_slots * s.slot_bytes) != 0) fprintf(stderr, "R822: mlock of the cache failed (%s); continuing\n", strerror(errno));
    const size_t table = (size_t) s.n_layers * UG_EXPERTS * UG_FF;
    CUDA_CHECK(cudaMallocManaged(&s.slot_of, table * sizeof(int32_t)));
    std::fill(s.slot_of, s.slot_of + table, -1);
    CUDA_CHECK(cudaMallocManaged(&s.ref, s.n_slots));
    memset(s.ref, 0, s.n_slots);
    s.slot_key.assign(s.n_slots, -1);
    s.pinned.assign(s.n_slots, 0);
    CUDA_CHECK(cudaMallocManaged(&s.n_miss, sizeof(int32_t)));
    CUDA_CHECK(cudaMallocManaged(&s.n_skip, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&s.d_n_uexp, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&s.d_n_unique, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&s.d_n_tiles, sizeof(int32_t)));
    CUDA_CHECK(cudaMallocManaged(&s.union_unique_hits, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMallocManaged(&s.union_total_hits, sizeof(unsigned long long)));
    *s.union_unique_hits = 0;
    *s.union_total_hits  = 0;
    for (int il = 0; il < s.n_layers; ++il) ug_load_sketch(s, il, sketch);
    int64_t n_core = 0;
    if (const char * core = getenv("LLAMA_UNIT_GPU_CORE")) {
        const int cf = open(core, O_RDONLY);
        GGML_ASSERT(cf >= 0);
        const off_t n = lseek(cf, 0, SEEK_END);
        std::vector<uint32_t> keys(n / 4);
        GGML_ASSERT(ug_read_all(cf, keys.data(), n, 0));
        close(cf);
        std::vector<ug_unit_read> want;
        for (uint32_t key : keys) {
            const int il = key >> 24, e = (key >> 12) & 0xFFF, u = key & 0xFFF;
            if (il >= s.n_layers || n_core >= s.n_slots / 2) continue;
            want.push_back({ il, e, u, n_core });
            s.slot_key[n_core] = ((int64_t) il * UG_EXPERTS + e) * UG_FF + u;
            s.slot_of[s.slot_key[n_core]] = (int32_t) n_core;
            s.pinned[n_core] = UG_PIN_CORE;
            ++n_core;
        }
        const auto t0 = std::chrono::steady_clock::now();
        ug_read_units(s, want, &s.ring, s.ring_buf);
        fprintf(stderr, "R822: core %lld units (%.1f GB) in %.1f s\n", (long long) n_core, n_core * s.slot_bytes / UG_GB,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    s.hand = n_core;
    if (const char * rp = getenv("LLAMA_UNIT_GPU_ROUTER")) {
        s.pf_k = getenv("LLAMA_UNIT_GPU_PF_EXPERTS") ? atoi(getenv("LLAMA_UNIT_GPU_PF_EXPERTS")) : UG_DEFAULT_PF_EXPERTS;
        const int rf = open(rp, O_RDONLY);
        GGML_ASSERT(rf >= 0);
        int32_t hdr[3];
        GGML_ASSERT(ug_read_all(rf, hdr, sizeof(hdr), 0) && hdr[1] == UG_EXPERTS && hdr[2] == UG_EMBD);
        const size_t wb = (size_t) UG_EXPERTS * UG_EMBD * sizeof(__half), bb = UG_EXPERTS * sizeof(float);
        std::vector<char> buf(wb + bb);
        for (int il = 0; il < std::min<int>(hdr[0], s.n_layers); ++il) {
            GGML_ASSERT(ug_read_all(rf, buf.data(), buf.size(), sizeof(hdr) + (off_t) il * (wb + bb)));
            CUDA_CHECK(cudaMalloc(&s.router[il], wb)); CUDA_CHECK(cudaMemcpy(s.router[il], buf.data(), wb, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&s.router_b[il], bb)); CUDA_CHECK(cudaMemcpy(s.router_b[il], buf.data() + wb, bb, cudaMemcpyHostToDevice));
        }
        close(rf);
        if (const char * v = getenv("LLAMA_UNIT_GPU_PF_DEPTH")) s.pf_depth = std::max(1, atoi(v));
        s.pf_nowait = getenv("LLAMA_UNIT_GPU_PF_NOWAIT") && atoi(getenv("LLAMA_UNIT_GPU_PF_NOWAIT")) != 0;
        if (s.pf_k > 0 && io_uring_queue_init(s.io_depth, &s.pf_ring, 0) == 0) {
            s.pf_buf.resize(s.io_depth);
            for (auto & b : s.pf_buf) GGML_ASSERT(posix_memalign(&b, UG_ALIGN, UG_URING_SPAN) == 0);
            s.pf_sets.resize(s.pf_depth + 1);
            for (auto & ps : s.pf_sets) {
                CUDA_CHECK(cudaEventCreateWithFlags(&ps.ev, cudaEventDisableTiming));
                CUDA_CHECK(cudaMallocManaged(&ps.n_miss, sizeof(int32_t)));
            }
            std::thread(ug_pf_loop, &s).detach();
        } else {
            s.pf_k = 0;
        }
        fprintf(stderr, "R826: prefetch %d layers ahead with %d experts per token\n", s.pf_depth, s.pf_k);
    }
    fprintf(stderr, "R862: %d layers, cache %.1f GB (%lld slots of %lld B, down=%s), M %d (demand %d, w_demand=%d min=%d max_t=%d decay=%.2f), batch_union=%d, tc_union=%d (min_t=%d), cache_bonus=%.2f, mid_topk=%d [%d..%d), sketch rank %d (dp4a=%d), io %s depth %d (fixed_f=%d fixed_b=%d)\n",
            s.n_layers, s.n_slots * s.slot_bytes / UG_GB, (long long) s.n_slots, (long long) s.slot_bytes,
            s.down_mxfp4 ? "mxfp4-8k" : "fp8", s.m, s.m_demand, (int) s.w_demand, s.m_min, s.m_demand_max_t,
            s.spec_decay, (int) s.batch_union, s.tc_union, s.tc_union_min_t, s.cache_bonus, s.mid_topk, s.mid_start, s.mid_end,
            s.rank, (int) s.proj_dp4a, s.uring_ok ? "io_uring" : "pread threads",
            s.uring_ok ? s.io_depth : s.io_threads, (int) s.uring_fixed_files, (int) s.uring_fixed_bufs);
    s.ok = true;
}

template <class T> static T * ug_grow(T *& p, size_t & cap, size_t n) {
    if (n > cap) { if (p) CUDA_CHECK(cudaFree(p)); CUDA_CHECK(cudaMallocManaged(&p, n * sizeof(T))); cap = n; }
    return p;
}

template <class T> static T * ug_grow_dev(T *& p, size_t & cap, size_t n) {
    if (n > cap) { if (p) CUDA_CHECK(cudaFree(p)); CUDA_CHECK(cudaMalloc(&p, n * sizeof(T))); cap = n; }
    return p;
}

// R859: 世代番号付きフラットハッシュ表によるゼロ malloc の重複排除ヘルパー
static void ug_dedup_reset(ug_state & s, size_t n_miss) {
    size_t need = UG_DEDUP_MIN_CAP;
    while (need < n_miss * 4) need <<= 1;
    if (s.dedup_keys.size() < need) {
        s.dedup_keys.assign(need, -1);
        s.dedup_slots.assign(need, -1);
        s.dedup_gen.assign(need, 0);
        s.dedup_cur_gen = 1;
        return;
    }
    ++s.dedup_cur_gen;
    if (s.dedup_cur_gen == 0) {
        std::fill(s.dedup_gen.begin(), s.dedup_gen.end(), 0);
        s.dedup_cur_gen = 1;
    }
}

static int ug_process_misses_cpu(ug_state & s, int il, int T, int m, int n_pairs) {
    const int n_miss = *s.n_miss;
    s.skipped += (long long) (*s.n_skip);
    if (n_miss <= 0) return 0;
    const auto ta = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> slots_lk(s.mu_slots);
    std::vector<ug_unit_read> want;
    want.reserve((size_t) n_miss);
    bool wait_pf = false;
    bool all_distinct_experts = (T == 1 && s.pf_k == 0 && n_pairs <= UG_MAX_FAST_PAIRS);
    if (all_distinct_experts) {
        int32_t pair_e[UG_MAX_FAST_PAIRS];
        for (int p = 0; p < n_pairs; ++p) pair_e[p] = -1;
        for (int i = 0; i < n_miss; ++i) {
            const int p = s.miss[i] / m;
            const int e = s.miss_e[i];
            if (pair_e[p] == -1) {
                for (int q = 0; q < n_pairs; ++q) {
                    if (q != p && pair_e[q] == e) { all_distinct_experts = false; break; }
                }
                if (!all_distinct_experts) break;
                pair_e[p] = e;
            }
        }
    }
    if (all_distinct_experts) {
        for (int i = 0; i < n_miss; ++i) {
            const int e = s.miss_e[i], u = s.miss_u[i];
            const int64_t key = ((int64_t) il * UG_EXPERTS + e) * UG_FF + u;
            const int64_t slot = ug_take_slot(s);
            s.slot_key[slot] = key;
            s.ref[slot] = 1;
            want.push_back({ il, e, u, slot });
            s.miss_slot[i] = (int32_t) slot;
        }
    } else {
        ug_dedup_reset(s, (size_t) n_miss);
        const size_t mask = s.dedup_keys.size() - 1;
        const uint32_t gen = s.dedup_cur_gen;
        for (int i = 0; i < n_miss; ++i) {
            const int e = s.miss_e[i], u = s.miss_u[i];
            const int64_t key = ((int64_t) il * UG_EXPERTS + e) * UG_FF + u;
            size_t pos = ((uint64_t) key * 11400714819323198485ull >> 32) & mask;
            int64_t slot = -1;
            for (;;) {
                if (s.dedup_gen[pos] != gen) {
                    const int32_t cur = s.slot_of[key];
                    if (cur != -1) {
                        slot = cur >= 0 ? cur : UG_INFLIGHT_BASE - cur;
                        s.ref[slot] = std::max<uint8_t>(s.ref[slot], 1);
                        if (cur < 0) wait_pf = true;
                    } else {
                        slot = ug_take_slot(s);
                        s.slot_key[slot] = key;
                        s.ref[slot] = 1;
                        want.push_back({ il, e, u, slot });
                    }
                    s.dedup_gen[pos]   = gen;
                    s.dedup_keys[pos]  = key;
                    s.dedup_slots[pos] = slot;
                    break;
                }
                if (s.dedup_keys[pos] == key) {
                    slot = s.dedup_slots[pos];
                    break;
                }
                pos = (pos + 1) & mask;
            }
            s.miss_slot[i] = (int32_t) slot;
        }
    }
    slots_lk.unlock();
    const auto tb = std::chrono::steady_clock::now();
    ug_read_units(s, want, &s.ring, s.ring_buf);
    s.assign_s += std::chrono::duration<double>(tb - ta).count();
    if (wait_pf) {
        std::unique_lock<std::mutex> lk(s.mu_pf);
        const auto tw = std::chrono::steady_clock::now();
        s.cv_pf.wait(lk, [&] { return s.pf_done[il] >= s.pf_issued[il]; });
        ++s.pf_waits;
        s.pf_wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tw).count();
    }
    s.read_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tb).count();
    slots_lk.lock();
    for (const auto & w : want) s.slot_of[((int64_t) w.il * UG_EXPERTS + w.e) * UG_FF + w.u] = (int32_t) w.slot;
    slots_lk.unlock();
    s.misses += (long long) want.size();
    return n_miss;
}

static void ug_bg_io_loop(ug_state * sp) {
    ug_state & s = *sp;
    CUDA_CHECK(cudaSetDevice(0));
    for (;;) {
        ug_state::bg_io_req req;
        {
            std::unique_lock<std::mutex> lk(s.mu_bg);
            s.cv_bg.wait(lk, [&] { return s.bg_state == UG_BG_PENDING; });
            req = s.bg_req;
        }
        const auto t0 = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaEventSynchronize(s.ev_lookup));
        const auto t1 = std::chrono::steady_clock::now();
        const int n_miss = ug_process_misses_cpu(s, req.il, req.T, req.m, req.n_pairs);
        const auto t2 = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lk(s.mu_bg);
            s.bg_n_miss = n_miss;
            s.bg_wait_s = std::chrono::duration<double>(t1 - t0).count();
            s.bg_io_s   = std::chrono::duration<double>(t2 - t1).count();
            s.bg_state  = UG_BG_DONE;
        }
        s.cv_bg.notify_one();
    }
}

static void ug_launch_down(ug_state & s, cudaStream_t st, int n_pairs, int m, void * dst_data) {
    if (s.down_mxfp4) {
        ug_down_mxfp4<<<dim3(n_pairs, UG_NBLK / UG_DOWN_FP4_BLOCKS_PER_CTA, UG_DOWN_SPLIT), UG_DOWN_FP4_THREADS, 0, st>>>(
            s.arena, s.slot_bytes, m, s.job_slot, s.act, (float *) dst_data);
    } else {
        ug_down<<<dim3(n_pairs, UG_EMBD / (UG_DOWN_THREADS * UG_DOWN_PER_THREAD), UG_DOWN_SPLIT), UG_DOWN_THREADS, 0, st>>>(
            s.arena, s.slot_bytes, m, s.job_slot, s.act, (float *) dst_data);
    }
}

static void ug_launch_pass1(ug_state & s, cudaStream_t st, int k, int m, int n_pairs, int n_jobs, int n_miss, float limit, void * dst_data) {
    ug_gate_up_miss<<<(n_miss + UG_GU_WARPS - 1) / UG_GU_WARPS, UG_GU_WARPS * UG_WARP, 0, st>>>(
        s.arena, s.slot_bytes, s.xq, s.xdq, k, m, s.miss, s.miss_slot, n_miss, s.pair_renorm, limit, s.act_miss);
    CUDA_CHECK(cudaMemsetAsync(s.job_slot, UG_MEMSET_MINUS_ONE, (size_t) n_jobs * sizeof(int32_t), st));
    ug_scatter_miss<<<(n_miss + UG_LOOKUP_THREADS - 1) / UG_LOOKUP_THREADS, UG_LOOKUP_THREADS, 0, st>>>(
        s.miss, s.miss_slot, s.act_miss, n_miss, s.job_slot, s.act);
    ug_launch_down(s, st, n_pairs, m, dst_data);
}

static void ug_report_stats(ug_state & s, int n_jobs, double wait_dt, double io_dt) {
    ++s.calls;
    s.jobs += n_jobs;
    s.wait_s += wait_dt;
    s.io_s += io_dt;
    static const long long report_every = getenv("LLAMA_UNIT_GPU_REPORT") ? atoll(getenv("LLAMA_UNIT_GPU_REPORT")) : UG_REPORT_EVERY;
    if (s.calls % report_every == 0) {
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - s.t_start).count();
        const unsigned long long u_uniq = *s.union_unique_hits;
        const unsigned long long u_tot  = *s.union_total_hits;
        const double dedup_ratio = u_tot > 0 ? (double) u_uniq / (double) u_tot : 1.0;
        fprintf(stderr, "R862: calls %lld, units %lld, read %lld (hit rate %.3f, skipped %lld), reads %lld, union %.3f (%llu/%llu), GPU wait %.2f s, I/O %.2f s (assign %.2f, read %.2f, clock steps %lld), wall %.2f s\n",
                s.calls, s.jobs, s.misses, 1.0 - (double) (s.misses + s.skipped) / std::max<long long>(1, s.jobs),
                s.skipped, s.reads, dedup_ratio, u_uniq, u_tot,
                s.wait_s, s.io_s, s.assign_s, s.read_s, s.clock_steps, wall);
        if (s.pf_k > 0) fprintf(stderr, "R826: prefetched %lld units, waits %lld (%.2f s)\n", s.pf_reads, s.pf_waits, s.pf_wait_s);
        s.calls_window = 0;
    }
}

void ggml_cuda_unit_moe(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ug_state & s = ug();
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    if (!s.ok) ug_init(s);
    const int il = ggml_get_op_params_i32(dst, 0);
    float limit;
    memcpy(&limit, (const int32_t *) dst->op_params + 1, sizeof(float));
    const int phase = ggml_get_op_params_i32(dst, 2);
    cudaStream_t st = ctx.stream();

    if (phase == UG_PHASE_END) {
        ug_state::bg_io_req req;
        int n_miss = 0;
        double wait_dt = 0.0, io_dt = 0.0;
        {
            std::unique_lock<std::mutex> lk(s.mu_bg);
            s.cv_bg.wait(lk, [&] { return s.bg_state == UG_BG_DONE; });
            req = s.bg_req;
            n_miss = s.bg_n_miss;
            wait_dt = s.bg_wait_s;
            io_dt = s.bg_io_s;
            s.bg_state = UG_BG_IDLE;
        }
        GGML_ASSERT(req.il == il && "R842: unit_moe phase=2 layer mismatch");
        const ggml_tensor * begin_out = dst->src[0];
        GGML_ASSERT(begin_out != nullptr && ggml_nbytes(begin_out) == ggml_nbytes(dst));
        if (dst->data != begin_out->data) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, begin_out->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, st));
        }
        if (n_miss > 0) {
            ug_launch_pass1(s, st, req.k, req.m, req.n_pairs, req.n_jobs, n_miss, req.limit, dst->data);
        }
        CUDA_CHECK(cudaGetLastError());
        ug_report_stats(s, req.n_jobs, wait_dt, io_dt);
        return;
    }

    const ggml_tensor * x = dst->src[0], * ids = dst->src[1];
    if (s.pf_k > 0 && !s.pf_nowait) {
        std::unique_lock<std::mutex> lk(s.mu_pf);
        if (s.pf_done[il] < s.pf_issued[il]) {
            const auto tw = std::chrono::steady_clock::now();
            s.cv_pf.wait(lk, [&] { return s.pf_done[il] >= s.pf_issued[il]; });
            ++s.pf_waits;
            s.pf_wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tw).count();
        }
    }
    GGML_ASSERT(il < s.n_layers && x->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 && x->ne[0] == UG_EMBD);
    const int k = (int) ids->ne[0], T = (int) ids->ne[1], n_pairs = k * T, m = s.m, n_jobs = n_pairs * m;
    static FILE * dump_f = getenv("LLAMA_UNIT_GPU_DUMP") ? fopen(getenv("LLAMA_UNIT_GPU_DUMP"), "wb") : nullptr;
    static long long dump_left = getenv("LLAMA_UNIT_GPU_DUMP_CALLS") ? atoll(getenv("LLAMA_UNIT_GPU_DUMP_CALLS")) : UG_DEFAULT_DUMP_CALLS;
    if (dump_f && T == 1 && dump_left > 0) {
        std::vector<int32_t> hid(k);
        std::vector<float> hx(UG_EMBD);
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaMemcpy(hid.data(), ids->data, k * sizeof(int32_t), cudaMemcpyDefault));
        CUDA_CHECK(cudaMemcpy(hx.data(), x->data, UG_EMBD * sizeof(float), cudaMemcpyDefault));
        const int32_t head[2] = {il, k};
        fwrite(head, sizeof(head), 1, dump_f);
        fwrite(hid.data(), sizeof(int32_t), k, dump_f);
        fwrite(hx.data(), sizeof(float), UG_EMBD, dump_f);
        if (--dump_left == 0) fflush(dump_f);
    }
    const ug_sketch & sk = s.sk[il];
    static size_t cap_h = 0, cap_u = 0, cap_j = 0, cap_m = 0, cap_a = 0, cap_xq = 0, cap_xd = 0;
    ug_grow(s.xq, cap_xq, (size_t) T * UG_EMBD);
    ug_grow(s.xdq, cap_xd, (size_t) T * UG_NBLK);
    ug_grow(s.h, cap_h, (size_t) n_pairs * 2 * s.rank);
    ug_grow(s.units, cap_u, (size_t) n_jobs);
    ug_grow(s.job_slot, cap_j, (size_t) n_jobs);
    ug_grow(s.miss, cap_m, (size_t) n_jobs);
    ug_grow(s.act, cap_a, (size_t) n_jobs);
    const float * xd = (const float *) x->data;
    const int32_t * idd = (const int32_t *) ids->data;
    static size_t cap_ms = 0, cap_am = 0, cap_me = 0, cap_mu = 0, cap_pd = 0;
    ug_grow(s.miss_slot, cap_ms, (size_t) n_jobs);
    ug_grow(s.act_miss, cap_am, (size_t) n_jobs);
    ug_grow(s.miss_e, cap_me, (size_t) n_jobs);
    ug_grow(s.miss_u, cap_mu, (size_t) n_jobs);
    ug_grow(s.pair_demand, cap_pd, (size_t) n_pairs);
    if (!s.ev_lookup) CUDA_CHECK(cudaEventCreateWithFlags(&s.ev_lookup, cudaEventDisableTiming));

    const bool apply_demand = (T <= s.m_demand_max_t || s.m_demand_prefill);
    const int eff_m_demand  = apply_demand ? s.m_demand : m;
    const ggml_tensor * w_tensor = dst->src[2];
    const float * wd = (w_tensor != nullptr && w_tensor->type == GGML_TYPE_F32) ? (const float *) w_tensor->data : nullptr;
    const bool use_weighted = s.w_demand && apply_demand && wd != nullptr && eff_m_demand < m;
    const float eff_decay   = (T > 1 && T <= s.m_demand_max_t) ? s.spec_decay : 1.0f;
    ug_grow_dev(s.eff_ids,     s.cap_eff_ids, (size_t) n_pairs);
    ug_grow_dev(s.pair_renorm, s.cap_renorm,  (size_t) n_pairs);
    const int eff_keep_k = (s.mid_topk > 0 && s.mid_topk < k && il >= s.mid_start && il < s.mid_end) ? s.mid_topk : 0;
    ug_apply_mid_topk<<<T, UG_WARP, 0, st>>>(idd, wd, k, T, eff_keep_k, s.eff_ids, s.pair_renorm);
    const int32_t * active_ids = s.eff_ids;
    ug_calc_pair_demand<<<T, UG_WARP, 0, st>>>(wd, k, T, m, eff_m_demand, s.m_min, use_weighted, eff_decay, s.pair_demand);

    ug_quantize_x<<<T, UG_NBLK, 0, st>>>(xd, s.xq, s.xdq);
    if (s.proj_dp4a) {
        ug_project_dp4a<<<dim3(n_pairs, 2, s.rank), UG_WARP, 0, st>>>(sk.vh[0], sk.vh[1], sk.vh_s[0], sk.vh_s[1], s.rank, s.xq, s.xdq, active_ids, k, s.h);
    } else {
        ug_project<<<dim3(n_pairs, 2, s.rank), UG_WARP, 0, st>>>(sk.vh[0], sk.vh[1], sk.vh_s[0], sk.vh_s[1], s.rank, xd, active_ids, k, s.h);
    }
    static size_t cap_sc = 0;
    ug_grow(s.score, cap_sc, (size_t) n_pairs * UG_FF);
    ug_score_bonus<<<dim3(n_pairs, (UG_FF + UG_SCORE_THREADS - 1) / UG_SCORE_THREADS), UG_SCORE_THREADS, 0, st>>>(
        sk.us[0], sk.us[1], sk.us_s[0], sk.us_s[1], s.rank, s.h, active_ids, s.slot_of, il, s.cache_bonus, s.score);
    ug_topk<<<n_pairs, UG_SCORE_THREADS, 0, st>>>(s.score, active_ids, m, s.pair_demand, s.units);
    CUDA_CHECK(cudaMemsetAsync(s.n_miss, 0, sizeof(int32_t), st));
    CUDA_CHECK(cudaMemsetAsync(s.n_skip, 0, sizeof(int32_t), st));
    ug_lookup<<<(n_jobs + UG_LOOKUP_THREADS - 1) / UG_LOOKUP_THREADS, UG_LOOKUP_THREADS, 0, st>>>(
        s.slot_of, il, active_ids, m, s.pair_demand, n_jobs, s.units,
        s.job_slot, s.ref, s.ref_max, s.miss, s.miss_e, s.miss_u, s.n_miss, s.n_skip);
    CUDA_CHECK(cudaEventRecord(s.ev_lookup, st));

    // Pass 0：キャッシュヒット計算
    //   - R861: tc_union > 0 かつ T >= tc_union_min_t かつ 8KB MXFP4 なら SM_121a TC + 大規模 Batch-Union (G<=8)
    //   - R859: batch_union 有効かつ T=2..8 かつ 8KB MXFP4 なら R859 Batch-Union (G<=4)
    CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), st));
    const bool use_tc_union = (s.tc_union > 0) && s.down_mxfp4 && T >= s.tc_union_min_t;
    const bool use_union    = !use_tc_union && s.batch_union && s.down_mxfp4 && T >= 2 && T <= UG_UNION_MAX_T;
    if (use_tc_union) {
        const size_t need_pairs = (size_t) n_pairs;
        if (need_pairs > s.cap_u_pairs) {
            size_t c1 = s.cap_u_pairs, c2 = s.cap_u_pairs;
            size_t c3 = s.cap_u_pairs * UG_TC16_MAX_GROUP, c4 = s.cap_u_pairs * UG_TC16_MAX_GROUP;
            size_t c5 = s.cap_u_pairs, c6 = s.cap_u_pairs;
            ug_grow_dev(s.grp_exp,   c1, need_pairs);
            ug_grow_dev(s.grp_cnt,   c2, need_pairs);
            ug_grow_dev(s.grp_pairs, c3, need_pairs * UG_TC16_MAX_GROUP);
            ug_grow_dev(s.grp_toks,  c4, need_pairs * UG_TC16_MAX_GROUP);
            ug_grow_dev(s.grp_u_off, c5, need_pairs);
            ug_grow_dev(s.grp_u_cnt, c6, need_pairs);
            s.cap_u_pairs = need_pairs;
        }
        if ((size_t) n_jobs > s.cap_u_jobs) {
            size_t c1 = s.cap_u_jobs, c2 = s.cap_u_jobs, c3 = s.cap_u_jobs;
            size_t c4 = s.cap_u_jobs * UG_TC16_MAX_GROUP;
            ug_grow_dev(s.u_slot,  c1, (size_t) n_jobs);
            ug_grow_dev(s.u_mask,  c2, (size_t) n_jobs);
            ug_grow_dev(s.u_group, c3, (size_t) n_jobs);
            ug_grow_dev(s.u_act,   c4, (size_t) n_jobs * UG_TC16_MAX_GROUP);
            s.cap_u_jobs = (size_t) n_jobs;
        }
        const int max_tiles = n_pairs + (n_jobs / (UG_TC_GU_WARPS * UG_TC_UNITS_PER_WARP)) + 16;
        if ((size_t) max_tiles > s.cap_tc_tiles) {
            size_t t1 = s.cap_tc_tiles, t2 = s.cap_tc_tiles, t3 = s.cap_tc_tiles;
            ug_grow_dev(s.tc_tile_ue,    t1, (size_t) max_tiles);
            ug_grow_dev(s.tc_tile_u_off, t2, (size_t) max_tiles);
            ug_grow_dev(s.tc_tile_u_cnt, t3, (size_t) max_tiles);
            s.cap_tc_tiles = (size_t) max_tiles;
        }
        ug_grow_dev(s.tc_x_q,      s.cap_tc_x,      (size_t) T * UG_EMBD);
        ug_grow_dev(s.tc_x_sf,     s.cap_tc_xsf,    (size_t) T * UG_NBLK);
        ug_grow_dev(s.tc_u_mask16, s.cap_tc_mask16, (size_t) n_jobs);

        if (s.tc_union == 3) {
            // R862: Gate + Up + Down 全 3 射影 SM_121a Tensor Core (G<=16, 128B コアレス)
            ug_tc16_build_groups<<<1, UG_WARP, 0, st>>>(
                active_ids, n_pairs, k, s.grp_exp, s.grp_cnt, s.grp_pairs, s.grp_toks,
                s.d_n_uexp, s.d_n_unique, s.d_n_tiles);
            ug_tc16_union_prepare<<<n_pairs, UG_SCORE_THREADS, 0, st>>>(
                s.d_n_uexp, s.grp_cnt, s.grp_pairs, m, s.units, s.job_slot,
                s.d_n_unique, s.d_n_tiles, s.grp_u_off, s.grp_u_cnt, s.u_slot, s.tc_u_mask16,
                s.tc_tile_ue, s.tc_tile_u_off, s.tc_tile_u_cnt,
                s.union_unique_hits, s.union_total_hits);
            ug_quantize_x_mxfp8<<<T, UG_NBLK, 0, st>>>(xd, s.tc_x_q, s.tc_x_sf);
            ug_gate_up_tc16_mxf8f4<<<max_tiles, UG_TC_GU_WARPS * UG_WARP, 0, st>>>(
                s.arena, s.slot_bytes, s.tc_x_q, s.tc_x_sf, s.d_n_tiles, s.grp_cnt, s.grp_pairs, s.grp_toks,
                s.tc_tile_ue, s.tc_tile_u_off, s.tc_tile_u_cnt, s.u_slot, s.tc_u_mask16, s.pair_renorm, limit, s.u_act);
            ug_down_tc16_mxf8f4<<<dim3(n_pairs, UG_NBLK / UG_TC_DOWN_WARPS, UG_TC_DOWN_SPLIT), UG_TC_DOWN_WARPS * UG_WARP, 0, st>>>(
                s.arena, s.slot_bytes, s.d_n_uexp, s.grp_cnt, s.grp_pairs, s.grp_u_off, s.grp_u_cnt,
                s.u_slot, s.u_act, (float *) dst->data);
        } else {
            ug_tc_build_expert_groups<<<1, UG_WARP, 0, st>>>(
                active_ids, n_pairs, k, s.grp_exp, s.grp_cnt, s.grp_pairs, s.grp_toks,
                s.d_n_uexp, s.d_n_unique, s.d_n_tiles);
            ug_tc_union_prepare<<<n_pairs, UG_SCORE_THREADS, 0, st>>>(
                s.d_n_uexp, s.grp_cnt, s.grp_pairs, m, s.units, s.job_slot,
                s.d_n_unique, s.d_n_tiles, s.grp_u_off, s.grp_u_cnt, s.u_slot, s.u_mask,
                s.tc_tile_ue, s.tc_tile_u_off, s.tc_tile_u_cnt,
                s.union_unique_hits, s.union_total_hits);
            if (s.tc_union == 2) {
                ug_quantize_x_mxfp4_ggml<<<T, UG_NBLK, 0, st>>>(xd, s.tc_x_q, s.tc_x_sf);
                ug_gate_up_tc_mxf4<<<max_tiles, UG_TC_GU_WARPS * UG_WARP, 0, st>>>(
                    s.arena, s.slot_bytes, s.tc_x_q, s.tc_x_sf, s.d_n_tiles, s.grp_cnt, s.grp_toks,
                    s.tc_tile_ue, s.tc_tile_u_off, s.tc_tile_u_cnt, s.u_slot, s.u_mask, limit, s.u_act);
            } else {
                ug_quantize_x_mxfp8<<<T, UG_NBLK, 0, st>>>(xd, s.tc_x_q, s.tc_x_sf);
                ug_gate_up_tc_mxf8f4<<<max_tiles, UG_TC_GU_WARPS * UG_WARP, 0, st>>>(
                    s.arena, s.slot_bytes, s.tc_x_q, s.tc_x_sf, s.d_n_tiles, s.grp_cnt, s.grp_toks,
                    s.tc_tile_ue, s.tc_tile_u_off, s.tc_tile_u_cnt, s.u_slot, s.u_mask, limit, s.u_act);
            }
            ug_down_mxfp4_union8<<<dim3(n_pairs, UG_NBLK / UG_DOWN_FP4_BLOCKS_PER_CTA, UG_DOWN_SPLIT), UG_DOWN_FP4_THREADS, 0, st>>>(
                s.arena, s.slot_bytes, s.d_n_uexp, s.grp_cnt, s.grp_pairs, s.grp_u_off, s.grp_u_cnt,
                s.u_slot, s.u_mask, s.u_act, (float *) dst->data);
        }
    } else if (use_union) {
        if ((size_t) n_pairs > s.cap_u_pairs) {
            size_t c1 = s.cap_u_pairs;
            size_t c2 = s.cap_u_pairs;
            size_t c3 = s.cap_u_pairs * UG_UNION_MAX_GROUP;
            size_t c4 = s.cap_u_pairs * UG_UNION_MAX_GROUP;
            size_t c5 = s.cap_u_pairs;
            size_t c6 = s.cap_u_pairs;
            ug_grow_dev(s.grp_exp,   c1, (size_t) n_pairs);
            ug_grow_dev(s.grp_cnt,   c2, (size_t) n_pairs);
            ug_grow_dev(s.grp_pairs, c3, (size_t) n_pairs * UG_UNION_MAX_GROUP);
            ug_grow_dev(s.grp_toks,  c4, (size_t) n_pairs * UG_UNION_MAX_GROUP);
            ug_grow_dev(s.grp_u_off, c5, (size_t) n_pairs);
            ug_grow_dev(s.grp_u_cnt, c6, (size_t) n_pairs);
            s.cap_u_pairs = (size_t) n_pairs;
        }
        if ((size_t) n_jobs > s.cap_u_jobs) {
            size_t c1 = s.cap_u_jobs;
            size_t c2 = s.cap_u_jobs;
            size_t c3 = s.cap_u_jobs;
            size_t c4 = s.cap_u_jobs * UG_UNION_MAX_GROUP;
            ug_grow_dev(s.u_slot,  c1, (size_t) n_jobs);
            ug_grow_dev(s.u_mask,  c2, (size_t) n_jobs);
            ug_grow_dev(s.u_group, c3, (size_t) n_jobs);
            ug_grow_dev(s.u_act,   c4, (size_t) n_jobs * UG_UNION_MAX_GROUP);
            s.cap_u_jobs = (size_t) n_jobs;
        }
        ug_build_expert_groups<<<1, UG_WARP, 0, st>>>(
            active_ids, n_pairs, k, s.grp_exp, s.grp_cnt, s.grp_pairs, s.grp_toks, s.d_n_uexp, s.d_n_unique);
        ug_union_pass0_prepare<<<n_pairs, UG_SCORE_THREADS, 0, st>>>(
            s.d_n_uexp, s.grp_cnt, s.grp_pairs, m, s.units, s.job_slot,
            s.d_n_unique, s.grp_u_off, s.grp_u_cnt, s.u_slot, s.u_mask, s.u_group,
            s.union_unique_hits, s.union_total_hits);
        const size_t smem_bytes = (size_t) T * (UG_EMBD + UG_NBLK * sizeof(float));
        ug_gate_up_union<<<(n_jobs + UG_GU_WARPS - 1) / UG_GU_WARPS, UG_GU_WARPS * UG_WARP, smem_bytes, st>>>(
            s.arena, s.slot_bytes, s.xq, s.xdq, T, s.d_n_unique, s.grp_toks,
            s.u_slot, s.u_mask, s.u_group, limit, s.u_act);
        ug_down_mxfp4_union<<<dim3(n_pairs, UG_NBLK / UG_DOWN_FP4_BLOCKS_PER_CTA, UG_DOWN_SPLIT), UG_DOWN_FP4_THREADS, 0, st>>>(
            s.arena, s.slot_bytes, s.d_n_uexp, s.grp_cnt, s.grp_pairs, s.grp_u_off, s.grp_u_cnt,
            s.u_slot, s.u_mask, s.u_act, (float *) dst->data);
    } else {
        ug_gate_up<<<(n_jobs + UG_GU_WARPS - 1) / UG_GU_WARPS, UG_GU_WARPS * UG_WARP, 0, st>>>(
            s.arena, s.slot_bytes, s.xq, s.xdq, k, m, s.job_slot, n_jobs, s.pair_renorm, limit, s.act);
        ug_launch_down(s, st, n_pairs, m, dst->data);
    }

    if (phase == UG_PHASE_BEGIN) {
        if (!s.bg_started) {
            std::thread(ug_bg_io_loop, &s).detach();
            s.bg_started = true;
        }
        {
            std::lock_guard<std::mutex> lk(s.mu_bg);
            GGML_ASSERT(s.bg_state == UG_BG_IDLE && "R842: nested unit_moe begin without end");
            s.bg_req = { il, T, k, m, n_pairs, n_jobs, limit };
            s.bg_state = UG_BG_PENDING;
        }
        s.cv_bg.notify_one();
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const auto t0 = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaEventSynchronize(s.ev_lookup));
    const auto t1 = std::chrono::steady_clock::now();
    const int n_miss = ug_process_misses_cpu(s, il, T, m, n_pairs);
    if (n_miss > 0) {
        ug_launch_pass1(s, st, k, m, n_pairs, n_jobs, n_miss, limit, dst->data);
    }
    const auto t2 = std::chrono::steady_clock::now();
    if (s.pf_k > 0) {
        if (il == 0) ++s.step;
        const int first = il == 0 ? 1 : il + s.pf_depth, last = il + s.pf_depth;
        for (int t = first; t <= last && t < s.n_layers; ++t) {
            if (!s.router[t]) continue;
            const int si = t % (int) s.pf_sets.size();
            auto & ps = s.pf_sets[si];
            {
                std::unique_lock<std::mutex> lk(s.mu_pf);
                s.cv_pf.wait(lk, [&] { return ps.layer < 0 || s.pf_done[ps.layer] >= s.pf_issued[ps.layer]; });
            }
            const int pk = s.pf_k, p_pairs = T * pk, p_jobs = p_pairs * m;
            ug_grow(ps.ids, ps.cap_ids, (size_t) p_pairs);
            ug_grow(ps.units, ps.cap_units, (size_t) p_jobs);
            ug_grow(ps.miss, ps.cap_miss, (size_t) p_jobs);
            ug_grow(ps.h, ps.cap_h, (size_t) p_pairs * 2 * s.rank);
            const ug_sketch & nk = s.sk[t];
            ug_router_topk<<<T, UG_ROUTER_WARPS * UG_WARP, 0, st>>>(s.router[t], s.router_b[t], xd, pk, ps.ids);
            ug_project<<<dim3(p_pairs, 2, s.rank), UG_WARP, 0, st>>>(nk.vh[0], nk.vh[1], nk.vh_s[0], nk.vh_s[1], s.rank, xd, ps.ids, pk, ps.h);
            ug_score_topk<<<p_pairs, UG_SCORE_THREADS, 0, st>>>(nk.us[0], nk.us[1], nk.us_s[0], nk.us_s[1], s.rank, ps.h, ps.ids, m, ps.units);
            CUDA_CHECK(cudaMemsetAsync(ps.n_miss, 0, sizeof(int32_t), st));
            ug_pf_lookup<<<(p_jobs + UG_LOOKUP_THREADS - 1) / UG_LOOKUP_THREADS, UG_LOOKUP_THREADS, 0, st>>>(
                s.slot_of, t, ps.ids, m, p_jobs, ps.units, s.ref, s.ref_max, ps.miss, ps.n_miss);
            CUDA_CHECK(cudaEventRecord(ps.ev, st));
            std::lock_guard<std::mutex> lk(s.mu_pf);
            ps.layer = t;
            ps.pairs = p_pairs;
            ++s.pf_issued[t];
            s.pf_queue.push_back(si);
            s.cv_pf.notify_all();
        }
    }
    CUDA_CHECK(cudaGetLastError());
    ug_report_stats(s, n_jobs, std::chrono::duration<double>(t1 - t0).count(), std::chrono::duration<double>(t2 - t1).count());
}
