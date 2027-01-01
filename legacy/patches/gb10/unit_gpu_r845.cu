// ============================================================================
// KISNnoichigeki — Single-Node UMA Unit-Level SSD Streaming Engine (CUDA)
// ============================================================================
// Overview (English):
//   Implements GGML_OP_UNIT_MOE for 510 GB sparse MoE models on a swap-free
//   unified-memory node (NVIDIA GB10, 117 GiB LPDDR5X, single NVMe SSD).
//   Instead of transferring entire 2,304-neuron experts, each layer executes:
//     1. GPU Sketch Projection (ug_quantize_x -> ug_project_dp4a -> ug_score -> ug_topk):
//        Predicts the top-M (=768) active neurons per routed expert using a
//        training-free SVD sketch (rank 64) and int8 __dp4a dot products.
//     2. GPU Cache Lookup (ug_lookup):
//        Checks the shared-memory GCLOCK slot table (mlock'd 2 MB hugepage arena).
//        Cache hits are computed immediately in Pass 0; misses are capped by a
//        router-weight-proportional budget (M_demand=256, M_min=64).
//     3. Overlapped Background NVMe DMA (2-phase BEGIN/END):
//        While the GPU computes Pass 0 + the shared expert (ffn_shexp), a dedicated
//        CPU I/O thread evicts GCLOCK slots and issues 8,192 B (4 KB x 2 page-aligned)
//        O_DIRECT + io_uring reads directly into the hugepage arena (zero-copy DMA).
//     4. GPU Miss Completion (Pass 1: ug_gate_up + ug_down_mxfp4):
//        Computes the freshly loaded miss neurons and accumulates into [D, n_used, T].
//
// Responsibilities / Out of Scope:
//   - Owns: unit-level sketch selection, GCLOCK arena management, io_uring NVMe reads,
//     and MXFP4/FP8 unit GEMV kernels.
//   - Does NOT own: Engram table loading (apply_engram_direct_r841.py) or segmented
//     CUDA Graph capture (apply_segment_graph_r843.py).
//
// Ownership & Synchronization Invariants:
//   - s.arena is mlock'd 2 MB hugepage host memory directly readable by GB10 GPU (UMA).
//   - ev_lookup guards D2H visibility of miss lists before the BG I/O thread reads them.
//   - BG I/O thread must finish all io_uring CQEs before Pass 1 launches in phase=2 (END).
//   - Core pinned units (core.bin) are never evicted by GCLOCK.
//
// R845（GB10）：R844 に以下を追加した CUDA 実装。
//   1. Router 重み比例の動的 M_demand 配分（LLAMA_UNIT_GPU_W_DEMAND=1, LLAMA_UNIT_GPU_M_MIN=64）：
//      src[2] の router weights に比例して各 expert の M_demand を配分（主役 expert に多く割り当て、脇役を絞る）。
//   2. ug_project の int8 dp4a 高速化（LLAMA_UNIT_GPU_PROJ_DP4A=1）：ug_quantize_x の結果を再利用して 4 要素同時内積。
//
// R844（GB10）：R842 に以下を追加した CUDA 実装。
//   1. 8 KB 整列パック（record=8192 B、down 列 MXFP4）と従来パック（record=10576 B、down 列 FP8）の両自動対応。
//   2. 8 KB パック時の単発 miss 読み込みで、rbuf と memcpy (scatter) を経由せず arena スロットへ直接 O_DIRECT DMA（ゼロコピー）。
//   3. MXFP4 down 専用カーネル ug_down_mxfp4（帯域半減、ug_fp4_lookup で 8 要素一括デコード）。
//
// R842（GB10）：R841 に以下を追加した CUDA 実装。
//   1. 2-phase 共有 expert オーバーラップ（LLAMA_UNIT_GPU_OVERLAP_SHEXP=1）：
//      phase=1（begin）で lookup + pass 0 を GPU へ投入し、専用 I/O スレッドへ miss 読み込みを委譲して即リターン。
//      GPU が pass 0 + ffn_shexp（共有 expert）を走らせる裏で SSD 読み込みを完了し、phase=2（end）で pass 1 を合流する。
//   2. ug_load_sketch で r == UG_SKETCH_FILE_RANK の場合に CPU 側コピーを省略して直接 cudaMemcpy する（起動時間短縮）。
//
// R841（GB10）：R822（GGML_OP_UNIT_MOE）をベースに、以下の高速化を opt-in / 安全フォールバック付きで追加した CUDA 実装。
//   1. 2 段階 M（LLAMA_UNIT_GPU_M_DEMAND）：キャッシュヒット計算は上位 M 本、SSD 読み込みは上位 M_demand 本（T=1）に絞る
//   2. io_uring 固定ファイル・固定バッファ登録（LLAMA_UNIT_GPU_URING_FIXED、既定 1）：毎リードの fget / get_user_pages 費用を削減
//   3. 同期 cudaMemcpy(eids) 排除（ug_lookup が miss_e/miss_u を共有メモリへ直接出力）と T=1 時の unordered_map 省略
//
// R822（GB10）：routed expert をユニット単位で SSD から読みながら、計算はすべて GPU で行う op（GGML_OP_UNIT_MOE）の CUDA 実装。
// ggml-cuda に unit-gpu-r822.cu として足す（apply_unit_gpu_r822.py）。CPU は SSD からの読み出しと表の書き換えだけを行う。
// 1 層・1 回の呼び出し:
//   1. GPU：スケッチ（R795 の並び、rank を LLAMA_UNIT_GPU_RANK に切る）で、(語, slot) ごとに |silu(g)·u| の上位 M 本を選ぶ
//   2. GPU：ユニット → 枠の表（全層・全 expert・全ユニット、CPU と GPU の共有メモリ）を引く。当たりは参照の印、外れは一覧へ
//   3. CPU：外れを重複なしにまとめ、CLOCK で枠を空け、pack（R819 の MXFP4 pack、使用頻度の順）から近いものをまとめて読み、表を直す
//      （その間、GPU は当たったユニットを先に計算している。外れの分は読み終えてから足し込む）
//   4. GPU：ユニットを計算（gate・up は MXFP4 × 32 値ごとに int8 にした x の dp4a、down は FP8 の列）し、出力 [n_embd, n_used, T] に書く（routing の重みは呼び出し側で掛ける）
// キャッシュの領域（arena）は CPU のメモリ（mlock）。GB10 では GPU が pageable memory を直接読めるので写さない。
// 設定（環境変数）：
//   LLAMA_UNIT_GPU_PACK    pack の dir（hot-LL.bin・hot-units-LL.u16・meta.json）
//   LLAMA_UNIT_GPU_SKETCH  スケッチの dir（sketch-LL.bin、rank 128、R795 の並び）
//   LLAMA_UNIT_GPU_CACHE_GB キャッシュの大きさ、LLAMA_UNIT_GPU_M 1 (語, slot) あたりのユニット数、LLAMA_UNIT_GPU_RANK スケッチの rank
//   LLAMA_UNIT_GPU_CORE    常駐させるユニットの一覧（R793 の core.bin、layer << 24 | expert << 12 | unit）。起動時に読み、追い出さない
//   LLAMA_UNIT_GPU_IO_THREADS 読み出しの thread 数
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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

static constexpr int UG_EMBD = 5120;
static constexpr int UG_FF = 2304;
static constexpr int UG_EXPERTS = 384;
static constexpr int UG_LAYERS = 64;
static constexpr int UG_BLOCK = 32;
static constexpr int UG_BLOCK_BYTES = 17;
static constexpr int UG_NBLK = UG_EMBD / UG_BLOCK;
static constexpr int UG_ROW_BYTES = UG_NBLK * UG_BLOCK_BYTES;     // 2720
static constexpr int UG_DOWN_OFF = 2 * UG_ROW_BYTES;               // 5440
static constexpr int UG_DOWN_SCALE_OFF = UG_DOWN_OFF + UG_EMBD;    // 10560
static constexpr int UG_RECORD_FP8 = UG_DOWN_SCALE_OFF + 16;       // 10576 (従来 R819 パック：down FP8)
static constexpr int UG_RECORD_8K = 8192;                          // 8192 (R844 パック：gate+up+down すべて MXFP4、4KB×2 整列)
static constexpr int UG_DOWN_FP4_THREADS = 128;                    // R844: 32 ブロック × 4 スレッド = 128 スレッドで 1024 要素を担当
static constexpr int UG_DOWN_FP4_BLOCKS_PER_CTA = 32;              // UG_NBLK(160) / 32 = 5 CTA で EMBD(5120) をカバー
static constexpr int UG_SKETCH_FILE_RANK = 128;
static constexpr int UG_WARP = 32;
static constexpr int UG_GU_WARPS = 8;
static constexpr int UG_DOWN_THREADS = 256;
static constexpr int UG_DOWN_PER_THREAD = 4;
static constexpr int UG_DOWN_SPLIT = 8;            // blocks that share one pair's jobs (atomicAdd into out)
static constexpr int UG_SCORE_THREADS = 256;
static constexpr int UG_MEMSET_MINUS_ONE = 0xFF;   // bytes of int32 -1
static constexpr int UG_SCORE_BITS = 31;
static constexpr int UG_LOOKUP_THREADS = 256;
static constexpr int64_t UG_ALIGN = 4096;
static constexpr int64_t UG_DEFAULT_GAP_RECORDS = 0;   // merge two reads of one expert when at most this many records apart (LLAMA_UNIT_GPU_GAP)
static constexpr int64_t UG_MAX_SPAN = 2 << 20;        // bytes per read
static constexpr int UG_DEFAULT_M = 256;
static constexpr int UG_DEFAULT_M_DEMAND = 0;         // R841: 0 = M と同じ（全 miss を SSD から読む）
static constexpr int UG_DEFAULT_M_MIN = 64;           // R845: 動的 M_demand 配分時の 1 expert あたり下限本数
static constexpr float UG_WEIGHT_SUM_EPS = 1e-6f;     // R845: 重み和 0 割り防止
static constexpr int UG_DEFAULT_URING_FIXED = 1;      // R841: 1 = io_uring_register_files/buffers を使用（失敗時は通常 read へフォールバック）
static constexpr int UG_MAX_FAST_PAIRS = 16;          // R841: T=1 高速 distinct 判定で扱う最大 expert 数
static constexpr int UG_PHASE_ONESHOT = 0;            // R842: 従来の 1 回呼び出し
static constexpr int UG_PHASE_BEGIN = 1;              // R842: lookup + pass 0 + バックグラウンド I/O 起動
static constexpr int UG_PHASE_END = 2;                // R842: バックグラウンド I/O 待ち + pass 1 合流
static constexpr int UG_BG_IDLE = 0;
static constexpr int UG_BG_PENDING = 1;
static constexpr int UG_BG_DONE = 2;
static constexpr int UG_DEFAULT_RANK = 64;
static constexpr double UG_DEFAULT_CACHE_GB = 48.0;
static constexpr int UG_DEFAULT_IO_THREADS = 64;
static constexpr int UG_DEFAULT_IO_DEPTH = 128;
static constexpr int UG_DEFAULT_IO_RINGS = 1;       // R833: one thread submitting and copying reached ~120k reads/s (8 us per read); 4 rings no faster
static constexpr int UG_DEFAULT_REF_MAX = 4;        // R834: GCLOCK count limit (1 = plain CLOCK; 4: hit rate 0.833 -> 0.850 at M=512, 64 GB; 15 no better)
static constexpr int UG_DEFAULT_PF_EXPERTS = 6;     // R826: experts per token guessed for a coming layer
static constexpr int UG_DEFAULT_PF_DEPTH = 3;       // R826b: layers ahead (one layer of GPU time is shorter than one layer of reads)      // io_uring reads in flight (GB10 NVMe: 12 KB reads 0.9 GB/s at QD 8, 5.1 GB/s at QD 128)
static constexpr int64_t UG_URING_SPAN = 256 << 10;   // bytes per io_uring read buffer (longer runs are split)
static constexpr int64_t UG_REPORT_EVERY = 4000;      // calls between reports
static constexpr uint8_t UG_PIN_CORE = 1;           // core slots: never evicted
static constexpr uint8_t UG_PIN_PREFETCH = 2;
static constexpr int32_t UG_INFLIGHT_BASE = -2;     // R835: slot_of = UG_INFLIGHT_BASE - slot while a prefetch read fills that slot (-1 = absent)
static constexpr long long UG_DEFAULT_DUMP_CALLS = 40 * 64;   // R828: decode calls written by LLAMA_UNIT_GPU_DUMP
static constexpr double UG_GB = 1e9;

// ---------------------------------------------------------------- kernels
__device__ __forceinline__ float ug_e8m0(uint8_t e) { return __uint_as_float((uint32_t) e << 23); }

// MXFP4 values doubled as int8 (ggml's kvalues_mxfp4), packed four per register for __byte_perm lookups
static constexpr uint32_t UG_KV0 = 0x03020100u, UG_KV1 = 0x0C080604u, UG_KV2 = 0xFDFEFF00u, UG_KV3 = 0xF4F8FAFCu;
static constexpr float UG_KV_HALF = 0.5f;            // the int8 table holds 2x the FP4 values
static constexpr float UG_INT8_MAX = 127.0f;

// 8 nibbles of q4 -> int8 values: .x = low nibbles (values j..j+3), .y = high nibbles (values j+16..j+19) (as ggml's get_int_from_table_16)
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

// dot of a record's gate and up rows (each: scales [UG_NBLK] then values [UG_NBLK][16]) with x quantized per 32 values (xq int8, xd scale),
// warp-cooperative; R836: both rows in one loop (twice the loads in flight per lane; one row at a time ran at ~88 GB/s)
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

// one block per token, one thread per 32-value block: xq = round(x / d), d = max|x| / 127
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

// grid (n_pairs, 2, r): h[(p * 2 + w) * r + ri] = vh[e][ri] . x[token]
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

// R845: x を 32 要素ブロック int8 量子化済みの (xq, xd) を使って __dp4a で高速内積する ug_project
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

// R845: トークンごとに 6 expert の router weights 比率から各 pair の M_demand を算出する。
// weights が nullptr または use_weighted == false の場合は全 pair に一律 m_demand を設定する。
__global__ void ug_calc_pair_demand(const float * weights, int k, int T, int m, int m_demand, int m_min, bool use_weighted, int32_t * pair_demand) {
    const int t = blockIdx.x;
    if (t >= T || threadIdx.x >= k) return;
    const int e = threadIdx.x;
    const int p = t * k + e;
    if (!use_weighted || weights == nullptr || m_demand >= m) {
        pair_demand[p] = m_demand;
        return;
    }
    float wsum = 0.0f;
    for (int j = 0; j < k; ++j) wsum += fmaxf(0.0f, weights[t * k + j]);
    const float w = fmaxf(0.0f, weights[p]);
    int d = (wsum > UG_WEIGHT_SUM_EPS) ? (int) lrintf((float) (k * m_demand) * (w / wsum)) : m_demand;
    if (d < m_min) d = m_min;
    if (d > m) d = m;
    pair_demand[p] = d;
}

// grid n_pairs: exactly m units per pair (the m largest |silu(g~) u~|)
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

// R836: the scores of ug_score_topk spread over (n_pairs, FF / threads) blocks (one block per pair kept 6 blocks busy for ~100 us)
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

// R836 / R841 / R845: per pair, the m units with the largest score.
// R845: pair ごとの閾値 pair_demand[p] を使い、先頭 pair_demand[p] 個が SSD 読み込み対象になるよう配置する。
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

// one thread per job (p * m + i): slot from the table; hits get the reference mark, misses go to the list.
// R845: pair_demand[p] 未満の miss のみ SSD 読み込みリストへ追加する。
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

// warp = one job (p * m + i). The quantized x of the block's first job's token is staged in shared memory (jobs are pair-major and
// m >= the warps of a block, so a block spans at most two tokens; a warp on the other token reads from global memory).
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

// grid (n_pairs, EMBD / (threads * per_thread), UG_DOWN_SPLIT): out[p][r] += sum over this block's share of the pair's jobs of act * down[r]
// (out is zeroed first; the split gives enough blocks for one token: 6 pairs x 5 x 8 = 240)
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

// R844: MXFP4 形式の down 列（scales[UG_NBLK] | ggml qs[UG_NBLK][16]）に対する積和カーネル。
// 1 スレッドが 32 要素ブロック b 内の 8 要素（4*g..4*g+3 と 16+4*g..16+4*g+3）を担当し、ug_fp4_lookup で一括デコードする。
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

// pass 1 (after the CPU has read the misses): the missed jobs only. i indexes the miss list; job j = miss[i] reads slot miss_slot[i].
__global__ void ug_gate_up_miss(const uint8_t * arena, int64_t slot_bytes, const int8_t * xq, const float * xd, int k, int m,
                                const int32_t * miss, const int32_t * miss_slot, int n_miss, float limit, float * act_miss) {
    const int i = blockIdx.x * UG_GU_WARPS + threadIdx.x / UG_WARP, lane = threadIdx.x % UG_WARP;
    if (i >= n_miss) return;
    const int t = miss[i] / m / k;
    const float2 gu = ug_mxfp4_dot2(arena + (int64_t) miss_slot[i] * slot_bytes, xq + (int64_t) t * UG_EMBD, xd + t * UG_NBLK, lane);
    const float g = gu.x, u = gu.y;
    if (lane == 0) {
        const float gg = fminf(g, limit), uu = fmaxf(-limit, fminf(u, limit));
        act_miss[i] = gg / (1.0f + __expf(-gg)) * uu;
    }
}

// R836: pass 1's down reuses ug_down (per-thread sums, one atomicAdd per output per block) instead of one atomicAdd per miss and output:
// the missed jobs get their slot and act in job_slot/act; every other job is set to -1 first (pass 0 has already run in the stream)
__global__ void ug_scatter_miss(const int32_t * miss, const int32_t * miss_slot, const float * act_miss, int n_miss, int32_t * job_slot, float * act) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_miss) return;
    job_slot[miss[i]] = miss_slot[i];
    act[miss[i]] = act_miss[i];
}

// R826: guess the next layer's experts from this layer's FFN input with the next layer's router (sqrt(softplus(r . x)) + bias, top k),
// as R801's prefetch did. grid T, block UG_ROUTER_WARPS warps; one warp per expert.
static constexpr int UG_ROUTER_WARPS = 8;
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

// R826: units of the guessed experts that are not in the cache go to the prefetch list (hits get the reference mark)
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

// ---------------------------------------------------------------- state
struct ug_sketch { int r = 0; int8_t * vh[2] = {}; float * vh_s[2] = {}; int8_t * us[2] = {}; float * us_s[2] = {}; };

struct ug_state {
    bool ok = false;
    bool down_mxfp4 = false;                 // R844: true = 8 KB 整列パック（down MXFP4 + ゼロコピー DMA）
    int n_layers = 0, m = UG_DEFAULT_M, m_demand = UG_DEFAULT_M, m_min = UG_DEFAULT_M_MIN, rank = UG_DEFAULT_RANK, io_threads = UG_DEFAULT_IO_THREADS, io_depth = UG_DEFAULT_IO_DEPTH;
    bool m_demand_prefill = false;           // R841: 既定は decode (T=1) のみ m_demand を適用、prefill は m 全数
    bool w_demand = false;                   // R845: true = router weights に比例して pair ごとの m_demand を配分
    bool proj_dp4a = false;                  // R845: true = ug_project に int8 __dp4a 版を使用
    bool uring_ok = false;
    bool uring_fixed_files = false;          // R841: ring 0 に pack_fd を io_uring_register_files 済みか
    bool uring_fixed_bufs = false;           // R841: ring 0 に ring_buf を io_uring_register_buffers 済みか
    struct io_uring ring;
    std::vector<void *> ring_buf;   // one aligned buffer per read in flight
    // R826 prefetch of the next layer: its own ring, a worker thread, and the slot bookkeeping lock shared with the demand reads
    int io_rings = UG_DEFAULT_IO_RINGS;
    int64_t gap_records = UG_DEFAULT_GAP_RECORDS;   // R833
    int ref_max = UG_DEFAULT_REF_MAX;               // R834   // R833: rings (one thread each) that split the misses of one call
    std::vector<struct io_uring> xring;     // rings 1..io_rings-1 (ring 0 is `ring`)
    std::vector<std::vector<void *>> xbuf;
    struct io_uring pf_ring;
    std::vector<void *> pf_buf;
    std::mutex mu_slots;
    std::mutex mu_pf;
    std::condition_variable cv_pf;
    int pf_k = 0;                   // experts per token guessed for the coming layers (0 = off)
    int pf_depth = UG_DEFAULT_PF_DEPTH;   // how many layers ahead are guessed and read
    __half * router[UG_LAYERS] = {}; float * router_b[UG_LAYERS] = {};
    struct pf_set {                 // buffers of one queued layer (set = layer % (depth + 1))
        int32_t * ids = nullptr, * units = nullptr, * miss = nullptr, * n_miss = nullptr; float * h = nullptr;
        size_t cap_ids = 0, cap_units = 0, cap_miss = 0, cap_h = 0;
        cudaEvent_t ev = nullptr;
        int layer = -1, pairs = 0;
    };
    std::vector<pf_set> pf_sets;
    std::deque<int> pf_queue;       // set indices in issue order
    long long pf_issued[UG_LAYERS] = {}, pf_done[UG_LAYERS] = {};   // generations per layer
    long long step = 0;             // incremented at layer 0
    long long pf_reads = 0, pf_waits = 0; double pf_wait_s = 0;
    int64_t record = 0, slot_bytes = 0, n_slots = 0, hand = 0;
    uint8_t * arena = nullptr;
    int32_t * slot_of = nullptr;          // [layers][experts][ff], shared with the GPU
    uint8_t * ref = nullptr;              // [n_slots], shared
    float * score = nullptr;              // R836: [pairs][FF] predicted unit scores
    std::vector<int64_t> slot_key;        // layer * E * FF + e * FF + u, or -1
    std::vector<uint8_t> pinned;          // UG_PIN_CORE or UG_PIN_PREFETCH: not evicted
    bool pf_nowait = false;               // R832: a layer does not wait for its prefetch (in-flight units are read again as misses)
    std::vector<std::vector<uint16_t>> rank_of;   // [layer][e * FF + u] -> rank in the pack
    std::vector<int> pack_fd;
    ug_sketch sk[UG_LAYERS];
    // per-call scratch (device / shared)
    float * h = nullptr; int32_t * units = nullptr, * job_slot = nullptr, * miss = nullptr, * n_miss = nullptr; float * act = nullptr;
    int32_t * miss_e = nullptr, * miss_u = nullptr, * n_skip = nullptr;   // R841: lookup が直接書く (e, u) とスキップ miss 数
    int32_t * pair_demand = nullptr;         // R845: [n_pairs] pair ごとの動的 M_demand 本数
    int8_t * xq = nullptr; float * xdq = nullptr;   // x quantized per 32 values for the gate/up dot products
    int32_t * miss_slot = nullptr; float * act_miss = nullptr;   // pass 1: slot and activation of each missed job
    cudaEvent_t ev_lookup = nullptr;
    size_t cap_pairs = 0, cap_jobs = 0;
    // R842: 共有 expert オーバーラップ用の常駐バックグラウンド I/O ワーカースレッド状態
    // 所有権：UG_BG_PENDING -> UG_BG_DONE の間は bg_worker のみが s.miss/s.miss_e/s.miss_u/s.miss_slot/s.ring を操作する。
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
    // statistics
    long long calls = 0, jobs = 0, misses = 0, skipped = 0, reads = 0, calls_window = 0, clock_steps = 0; double io_s = 0, wait_s = 0, assign_s = 0, read_s = 0;
    std::chrono::steady_clock::time_point t_start = std::chrono::steady_clock::now();
};

// never destroyed: the detached prefetch worker may still wait on its condition variable at exit (as R801's state)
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
        // R842: ファイルの rank と実行 rank が一致する場合は再配置不要のため直接 GPU へ転送する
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
        CUDA_CHECK(cudaMalloc(&k.vh[w], vh.size()));   CUDA_CHECK(cudaMemcpy(k.vh[w], vh.data(), vh.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&k.us[w], us.size()));   CUDA_CHECK(cudaMemcpy(k.us[w], us.data(), us.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&k.vh_s[w], vhs.size() * 4)); CUDA_CHECK(cudaMemcpy(k.vh_s[w], vhs.data(), vhs.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&k.us_s[w], uss_b)); CUDA_CHECK(cudaMemcpy(k.us_s[w], b + vh_b + vhs_b + us_b, uss_b, cudaMemcpyHostToDevice));
    }
}

// read the given units (key, slot) from the pack: per (layer, expert), sorted by rank, nearby records in one read
struct ug_unit_read { int il, e, u; int64_t slot; };

static void ug_read_units(ug_state & s, std::vector<ug_unit_read> & want, struct io_uring * ring, std::vector<void *> & rbuf) {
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
    // split runs longer than one read buffer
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
    // one thread keeps a ring's reads in flight over reads[r_begin, r_end); completions are copied into their slots
    auto uring_range = [&](struct io_uring * ring, std::vector<void *> & rbuf, size_t r_begin, size_t r_end) -> long long {
        long long fails = 0;
        // R841 / R844: ring 0 に固定ファイル・固定バッファが登録されている場合のみ fixed API を使用する。
        // さらに 8 KB 整列パック（record=8192, slot_bytes=8192）の単発リードでは rbuf を経由せず arena へ直接 O_DIRECT DMA する。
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
        } else {   // R833: rings 1.. on their own threads, ring 0 on this one; reads are in (layer, expert, rank) order, so chunks stay contiguous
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
        if (s.ref[i]) { --s.ref[i]; continue; }   // R834: GCLOCK (ref_max 1 = CLOCK)
        if (s.slot_key[i] >= 0) s.slot_of[s.slot_key[i]] = -1;
        s.slot_key[i] = -1;
        return i;
    }
}


// R826: the prefetch worker reads the guessed misses of the queued layers in order with its own ring, then publishes their slots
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
                if (s.slot_of[key] != -1 || seen.count(key)) continue;   // cached or already being read
                const int64_t slot = ug_take_slot(s);
                s.slot_key[slot] = key;
                s.ref[slot] = 1;
                s.pinned[slot] = UG_PIN_PREFETCH;   // R832: a layer that does not wait must not take a slot being filled
                s.slot_of[key] = UG_INFLIGHT_BASE - (int32_t) slot;   // R835: a no-wait layer waits for this read instead of reading again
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
        // R841: 固定ファイル・固定バッファ登録で毎リードのカーネル側オーバーヘッドを減らす（失敗時は通常 read へフォールバック）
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
    // R837: 2 MB pages for the cache the GPU reads through the host page tables (4 KB pages: ug_gate_up ran at ~75 GB/s)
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
    for (int il = 0; il < s.n_layers; ++il) ug_load_sketch(s, il, sketch);
    // core units: read once, never evicted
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
            if (il >= s.n_layers || n_core >= s.n_slots / 2) continue;   // keep at least half the cache for demand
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
    // R826: routers for the next-layer guess, and the prefetch worker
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
    fprintf(stderr, "R822: %d layers, cache %.1f GB (%lld slots of %lld B, down=%s), M %d (demand %d, w_demand=%d min=%d), sketch rank %d (dp4a=%d), io %s depth %d (fixed_f=%d fixed_b=%d)\n", s.n_layers,
            s.n_slots * s.slot_bytes / UG_GB, (long long) s.n_slots, (long long) s.slot_bytes, s.down_mxfp4 ? "mxfp4-8k" : "fp8",
            s.m, s.m_demand, (int) s.w_demand, s.m_min, s.rank, (int) s.proj_dp4a, s.uring_ok ? "io_uring" : "pread threads",
            s.uring_ok ? s.io_depth : s.io_threads, (int) s.uring_fixed_files, (int) s.uring_fixed_bufs);
    s.ok = true;
}

template <class T> static T * ug_grow(T *& p, size_t & cap, size_t n) {
    if (n > cap) { if (p) CUDA_CHECK(cudaFree(p)); CUDA_CHECK(cudaMallocManaged(&p, n * sizeof(T))); cap = n; }
    return p;
}

// R842: miss のスロット割り当て・SSD 読み込み・slot_of 公開を行う共通処理（oneshot と bg_worker の双方から呼ぶ）。
// 呼び出し前提：ev_lookup 完了済みで、pass 0 が読むスロットには ref >= 1 が立っている。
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
        std::unordered_map<int64_t, int64_t> assigned;
        assigned.reserve((size_t) n_miss);
        for (int i = 0; i < n_miss; ++i) {
            const int e = s.miss_e[i], u = s.miss_u[i];
            const int64_t key = ((int64_t) il * UG_EXPERTS + e) * UG_FF + u;
            auto it = assigned.find(key);
            int64_t slot;
            const int32_t cur = s.slot_of[key];
            if (it == assigned.end() && cur != -1) {
                slot = cur >= 0 ? cur : UG_INFLIGHT_BASE - cur;
                s.ref[slot] = std::max<uint8_t>(s.ref[slot], 1);
                if (cur < 0) wait_pf = true;
                assigned.emplace(key, slot);
            } else if (it == assigned.end()) {
                slot = ug_take_slot(s);
                s.slot_key[slot] = key;
                s.ref[slot] = 1;
                assigned.emplace(key, slot);
                want.push_back({ il, e, u, slot });
            } else {
                slot = it->second;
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

// R842: phase=1（begin）からキックされ、GPU が pass 0 + ffn_shexp を実行する裏で ev_lookup 待ちと SSD 読み込みを行う常駐スレッド。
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
    ug_gate_up_miss<<<(n_miss + UG_GU_WARPS - 1) / UG_GU_WARPS, UG_GU_WARPS * UG_WARP, 0, st>>>(s.arena, s.slot_bytes, s.xq, s.xdq, k, m,
                                                                                               s.miss, s.miss_slot, n_miss, limit, s.act_miss);
    CUDA_CHECK(cudaMemsetAsync(s.job_slot, UG_MEMSET_MINUS_ONE, (size_t) n_jobs * sizeof(int32_t), st));   // stream order: after pass 0
    ug_scatter_miss<<<(n_miss + UG_LOOKUP_THREADS - 1) / UG_LOOKUP_THREADS, UG_LOOKUP_THREADS, 0, st>>>(s.miss, s.miss_slot, s.act_miss, n_miss,
                                                                                                     s.job_slot, s.act);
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
        fprintf(stderr, "R822: calls %lld, units %lld, read %lld (hit rate %.3f, skipped %lld), reads %lld, GPU wait %.2f s, I/O %.2f s (assign %.2f, read %.2f, clock steps %lld), wall %.2f s\n",
                s.calls, s.jobs, s.misses, 1.0 - (double) (s.misses + s.skipped) / std::max<long long>(1, s.jobs), s.skipped, s.reads, s.wait_s, s.io_s, s.assign_s, s.read_s,
                s.clock_steps, wall);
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

    // R842 phase=2（end）：バックグラウンド I/O の完了を待ち、begin 出力（pass 0）へ pass 1 を合流する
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
        // begin_out と dst は別バッファとして確保されるため、pass 0 結果を D2D コピー（約 120 KB）してから pass 1 を加算する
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
    if (s.pf_k > 0 && !s.pf_nowait) {   // R826: this layer's guessed units must be in the table before the lookup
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
    // R828: write this decode step's input and experts (il, k, ids[k], x[EMBD]) to study the unit predictor offline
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
    // per-call scratch (pairs and jobs scale with the batch)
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
    // R841 / R845: 既定では decode (T == 1) のみ m_demand（および重み比例配分）を適用、prefill は m 全数
    const int eff_m_demand = (T == 1 || s.m_demand_prefill) ? s.m_demand : m;
    const ggml_tensor * w_tensor = dst->src[2];
    const float * wd = (w_tensor != nullptr && w_tensor->type == GGML_TYPE_F32) ? (const float *) w_tensor->data : nullptr;
    const bool use_weighted = s.w_demand && (T == 1 || s.m_demand_prefill) && wd != nullptr && eff_m_demand < m;
    ug_calc_pair_demand<<<T, UG_WARP, 0, st>>>(wd, k, T, m, eff_m_demand, s.m_min, use_weighted, s.pair_demand);
    // R845: ug_quantize_x を先に実行しておき、dp4a 版 ug_project と pass 0 gate/up の双方で共有する
    ug_quantize_x<<<T, UG_NBLK, 0, st>>>(xd, s.xq, s.xdq);
    // 1-2: predict and look up on the GPU
    if (s.proj_dp4a) {
        ug_project_dp4a<<<dim3(n_pairs, 2, s.rank), UG_WARP, 0, st>>>(sk.vh[0], sk.vh[1], sk.vh_s[0], sk.vh_s[1], s.rank, s.xq, s.xdq, idd, k, s.h);
    } else {
        ug_project<<<dim3(n_pairs, 2, s.rank), UG_WARP, 0, st>>>(sk.vh[0], sk.vh[1], sk.vh_s[0], sk.vh_s[1], s.rank, xd, idd, k, s.h);
    }
    static size_t cap_sc = 0;
    ug_grow(s.score, cap_sc, (size_t) n_pairs * UG_FF);
    ug_score<<<dim3(n_pairs, (UG_FF + UG_SCORE_THREADS - 1) / UG_SCORE_THREADS), UG_SCORE_THREADS, 0, st>>>(sk.us[0], sk.us[1], sk.us_s[0], sk.us_s[1],
                                                                                                          s.rank, s.h, idd, s.score);
    ug_topk<<<n_pairs, UG_SCORE_THREADS, 0, st>>>(s.score, idd, m, s.pair_demand, s.units);
    CUDA_CHECK(cudaMemsetAsync(s.n_miss, 0, sizeof(int32_t), st));
    CUDA_CHECK(cudaMemsetAsync(s.n_skip, 0, sizeof(int32_t), st));
    ug_lookup<<<(n_jobs + UG_LOOKUP_THREADS - 1) / UG_LOOKUP_THREADS, UG_LOOKUP_THREADS, 0, st>>>(s.slot_of, il, idd, m, s.pair_demand, n_jobs, s.units,
                                                                                                s.job_slot, s.ref, s.ref_max,
                                                                                                s.miss, s.miss_e, s.miss_u, s.n_miss, s.n_skip);
    CUDA_CHECK(cudaEventRecord(s.ev_lookup, st));
    // 4a (pass 0): compute the hits now; it runs while the CPU reads the misses (job_slot of a miss stays -1 and is skipped)
    ug_gate_up<<<(n_jobs + UG_GU_WARPS - 1) / UG_GU_WARPS, UG_GU_WARPS * UG_WARP, 0, st>>>(s.arena, s.slot_bytes, s.xq, s.xdq, k, m,
                                                                                          s.job_slot, n_jobs, limit, s.act);
    CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), st));
    ug_launch_down(s, st, n_pairs, m, dst->data);

    // R842 phase=1（begin）：ここで I/O ワーカースレッドを起動して即リターンし、メインスレッドに ffn_shexp を投入させる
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
    CUDA_CHECK(cudaEventSynchronize(s.ev_lookup));   // only the lookup: pass 0 keeps running
    const auto t1 = std::chrono::steady_clock::now();
    const int n_miss = ug_process_misses_cpu(s, il, T, m, n_pairs);
    if (n_miss > 0) {
        ug_launch_pass1(s, st, k, m, n_pairs, n_jobs, n_miss, limit, dst->data);
    }
    const auto t2 = std::chrono::steady_clock::now();
    // R826b: guess the units of the layers up to pf_depth ahead from this layer's input; the worker reads their misses in the background.
    // At layer 0 the layers 1..depth are queued; afterwards each call adds the one layer that came into range.
    if (s.pf_k > 0) {
        if (il == 0) ++s.step;
        const int first = il == 0 ? 1 : il + s.pf_depth, last = il + s.pf_depth;
        for (int t = first; t <= last && t < s.n_layers; ++t) {
            if (!s.router[t]) continue;
            const int si = t % (int) s.pf_sets.size();
            auto & ps = s.pf_sets[si];
            {
                std::unique_lock<std::mutex> lk(s.mu_pf);   // the set must not be in the worker's queue any more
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
            ug_pf_lookup<<<(p_jobs + UG_LOOKUP_THREADS - 1) / UG_LOOKUP_THREADS, UG_LOOKUP_THREADS, 0, st>>>(s.slot_of, t, ps.ids, m, p_jobs,
                                                                                                           ps.units, s.ref, s.ref_max, ps.miss, ps.n_miss);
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
