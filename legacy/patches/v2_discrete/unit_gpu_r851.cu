// ============================================================================
// KISNnoichigeki v2 (R851) — Discrete-GPU 3-Tier NVMe Streaming Engine (CUDA)
// ============================================================================
// 責務（Responsibilities）:
//   - ディスクリート GPU（RTX 3090 x1〜2, SM_86, 非 UMA PCIe Gen4 x16）上で
//     公式 DeepSeek-V4.1-Flash-1017 の GGML_OP_UNIT_MOE を 3 階層キャッシュで実行する。
//       Tier-1: GPU VRAM ホットユニットキャッシュ（10,576 B 密詰め、936 GB/s、追い出しなし）
//       Tier-2: Pinned Host DRAM アリーナ（12,288 B 4KBx3 整列、cudaHostRegisterMapped、GCLOCK）
//       Tier-3: 2x NVMe RAID0（マルチリング O_DIRECT + io_uring ゼロコピー DMA）
//   - SM_86（Ampere）向けに FP8 E4M3 256 エントリ共有メモリ LUT を備え、
//     ソフトエミュレーションを排して無劣化 FP8-down を高速計算する。
//   - 対称 int4 SVD スケッチ（LLAMA_UNIT_GPU_INT4_SKETCH=1、__vsub4 + __dp4a）により
//     スケッチ VRAM を半減し、より多くのホットユニットを Tier-1 VRAM へ常駐させる。
//   - GPU 単位（ctx.device）にスケッチ・VRAM アリーナ・スクラッチを分離し、
//     1x RTX 3090 と 2x RTX 3090（層分割）の両方で同一バイナリが動作する。
//
// ここでは扱わないこと（Out of Scope）:
//   - Engram テーブルの O_DIRECT 読込（apply_engram_direct_r841.py）および
//     区間 CUDA Graph（apply_segment_graph_r843.py）は既存パッチに委譲する。
//
// 所有権と同期不変条件（Ownership & Synchronization Invariants）:
//   - s.arena（Tier-2 DRAM）は必ず事前 memset で 2 MB 物理ページを確定した後に
//     cudaHostRegister(Mapped | Portable) する（未確定ページの COW による GPU 零読込を防止）。
//   - slot_of[key] のビット 30（UG_SLOT_VRAM_BIT）が 1 なら Tier-1 VRAM（常駐・不変）、
//     0 かつ非負なら Tier-2 DRAM（GCLOCK 管理）、-1 なら未キャッシュ（Tier-3 ミス）。
//   - phase=1（BEGIN）の ev_lookup 記録後、BG I/O スレッドが ev_lookup を待ってから
//     miss リストを読み、全 io_uring 完了・slot_of 公開後に UG_BG_DONE を通知する。
//   - phase=2（END）は UG_BG_DONE 確認後にのみ Pass 1 カーネルを投入する。
//   - Tier-1 VRAM ヒットは ref[] を更新しないため、VRAM ヒット時の PCIe 書込はゼロ。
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
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// ---------------------------------------------------------------- 定数（単位付き）
// モデル固有定数（DeepSeek-V4.1-Flash-1017）
static constexpr int UG_EMBD = 5120;
static constexpr int UG_FF = 2304;
static constexpr int UG_EXPERTS = 384;
static constexpr int UG_LAYERS = 64;
static constexpr int UG_MAX_DEVICES = 8;

// 量子化・レコード配置定数（バイト）
static constexpr int UG_BLOCK = 32;
static constexpr int UG_BLOCK_BYTES = 17;
static constexpr int UG_NBLK = UG_EMBD / UG_BLOCK;                   // 160
static constexpr int UG_ROW_BYTES = UG_NBLK * UG_BLOCK_BYTES;        // 2,720 B
static constexpr int UG_DOWN_OFF = 2 * UG_ROW_BYTES;                 // 5,440 B
static constexpr int UG_DOWN_SCALE_OFF = UG_DOWN_OFF + UG_EMBD;      // 10,560 B
static constexpr int UG_RECORD_FP8 = UG_DOWN_SCALE_OFF + 16;         // 10,576 B（VRAM 密詰め / R819）
static constexpr int UG_RECORD_FP8_12K = 12288;                      // 12,288 B（R851: 4 KB x 3 整列 FP8-down）
static constexpr int UG_RECORD_8K = 8192;                            // 8,192 B（R844: 4 KB x 2 整列 MXFP4-down）
static constexpr int64_t UG_ALIGN_BYTES = 4096;

// スロット種別エンコーディング（slot_of / job_slot 共通）
// Bit 30 = 1: 当該層が属する GPU の Tier-1 VRAM スロット（下位 30 bit が vslot 番号）
// Bit 30 = 0 かつ >= 0: 共有 Tier-2 Pinned DRAM スロット
// < 0: 未キャッシュ（-1）
static constexpr int32_t UG_SLOT_VRAM_BIT = 0x40000000;
static constexpr int32_t UG_SLOT_INDEX_MASK = 0x3FFFFFFF;

// カーネル構成定数
static constexpr int UG_SKETCH_FILE_RANK = 128;
static constexpr int UG_WARP = 32;
static constexpr int UG_GU_WARPS = 8;
static constexpr int UG_DOWN_THREADS = 256;
static constexpr int UG_DOWN_PER_THREAD = 4;
static constexpr int UG_DOWN_SPLIT = 8;
static constexpr int UG_DOWN_FP4_THREADS = 128;
static constexpr int UG_DOWN_FP4_BLOCKS_PER_CTA = 32;
static constexpr int UG_SCORE_THREADS = 256;
static constexpr int UG_LOOKUP_THREADS = 256;
static constexpr int UG_MEMSET_MINUS_ONE = 0xFF;
static constexpr int UG_SCORE_BITS = 31;
static constexpr int UG_FP8_LUT_ENTRIES = 256;

// MXFP4 値テーブル（ggml kvalues_mxfp4 の 2 倍値を int8 パック）
static constexpr uint32_t UG_KV0 = 0x03020100u;
static constexpr uint32_t UG_KV1 = 0x0C080604u;
static constexpr uint32_t UG_KV2 = 0xFDFEFF00u;
static constexpr uint32_t UG_KV3 = 0xF4F8FAFCu;
static constexpr float UG_KV_HALF = 0.5f;
static constexpr float UG_INT8_MAX = 127.0f;
static constexpr float UG_INT4_MAX = 7.0f;
static constexpr int UG_INT4_BIAS = 8;
static constexpr uint32_t UG_INT4_BIAS_X4 = 0x08080808u;
static constexpr uint32_t UG_NIBBLE_MASK_X4 = 0x0F0F0F0Fu;

// 実行時既定値（環境変数で上書き可能）
static constexpr int UG_DEFAULT_M = 768;
static constexpr int UG_DEFAULT_M_DEMAND = 0;                        // 0 = M と同じ
static constexpr int UG_DEFAULT_M_MIN = 64;
static constexpr float UG_WEIGHT_SUM_EPS = 1e-6f;
static constexpr int UG_DEFAULT_RANK = 64;
static constexpr int UG_DEFAULT_INT4_SKETCH = 0;                     // opt-in: 1 で int4 対称スケッチ
static constexpr double UG_DEFAULT_CACHE_GB = 48.0;                  // Tier-2 DRAM キャッシュ既定（GB）
static constexpr double UG_DEFAULT_VRAM_GB = 0.0;                    // opt-in: Tier-1 VRAM キャッシュ既定（GB/GPU）
static constexpr int UG_DEFAULT_VRAM_DYNAMIC = 0;                    // opt-in: 1 で Tier-1 VRAM 動的 GCLOCK 昇格
static constexpr double UG_DEFAULT_VRAM_CORE_FRAC = 0.40;            // 動的モード時、VRAM の何割を core.bin 固定に充てるか
static constexpr int UG_DEFAULT_VRAM_PROMO_MAX = 64;                 // 1 層あたり Tier-1 VRAM へ昇格する上限ユニット数（過昇格によるスラッシング防止）
static constexpr int UG_DEFAULT_VRAM_PROMO_MIN_REF = 2;              // DRAM ヒット時の昇格最小 ref（2 = 3 回目アクセスで熱いユニットのみ昇格）
static constexpr int UG_VRAM_PROMO_CAP = 512;                        // 昇格ステージングバッファのハード上限（ユニット数）
static constexpr int UG_SCATTER_PROMO_THREADS = 256;
static constexpr int UG_DEFAULT_IO_THREADS = 32;
static constexpr int UG_DEFAULT_IO_DEPTH = 128;
static constexpr int UG_DEFAULT_IO_RINGS = 1;                        // RAID0 では 4 推奨
static constexpr int64_t UG_DEFAULT_GAP_RECORDS = 0;
static constexpr int UG_DEFAULT_REF_MAX = 4;
static constexpr int UG_DEFAULT_URING_FIXED = 1;
static constexpr int64_t UG_MAX_SPAN_BYTES = 2 << 20;
static constexpr int64_t UG_URING_SPAN_BYTES = 256 << 10;
static constexpr int UG_MAX_FAST_PAIRS = 16;
static constexpr int UG_PREFAULT_THREADS = 8;
static constexpr int64_t UG_REPORT_EVERY = 4000;
static constexpr uint8_t UG_PIN_CORE = 1;
static constexpr double UG_BYTES_PER_GB = 1e9;

// 2-phase オーバーラップ状態
static constexpr int UG_PHASE_ONESHOT = 0;
static constexpr int UG_PHASE_BEGIN = 1;
static constexpr int UG_PHASE_END = 2;
static constexpr int UG_BG_IDLE = 0;
static constexpr int UG_BG_PENDING = 1;
static constexpr int UG_BG_DONE = 2;

// ---------------------------------------------------------------- FP8 E4M3 LUT（SM_86 高速デコード用）
// Ampere（SM_86）にはネイティブ FP8 変換命令がないため、256 エントリの正確な
// IEEE/NV FP8 E4M3fn テーブルを定数メモリ→共有メモリ（1 KB）へ展開し、1 サイクルで復号する。
__constant__ float UG_FP8_E4M3_CONST_LUT[UG_FP8_LUT_ENTRIES];

static void ug_build_fp8_e4m3_lut(float lut[UG_FP8_LUT_ENTRIES]) {
    for (int code = 0; code < UG_FP8_LUT_ENTRIES; ++code) {
        const int sign = (code >> 7) & 1;
        const int exp = (code >> 3) & 0x0F;
        const int mant = code & 0x07;
        float val = 0.0f;
        if (exp == 0x0F && mant == 0x07) {
            val = 0.0f;  // E4M3fn NaN は安全側で 0.0f（通常重みには出現しない）
        } else if (exp == 0) {
            // Subnormal: (-1)^s * (mant / 8) * 2^(-6) = mant * 2^(-9)
            val = ldexpf((float) mant, -9);
        } else {
            // Normal: (-1)^s * (1 + mant / 8) * 2^(exp - 7)
            val = ldexpf(1.0f + (float) mant * 0.125f, exp - 7);
        }
        lut[code] = sign ? -val : val;
    }
}

// ---------------------------------------------------------------- デバイス補助関数
__device__ __forceinline__ float ug_e8m0(uint8_t e) {
    return __uint_as_float((uint32_t) e << 23);
}

__device__ __forceinline__ const uint8_t * ug_slot_ptr(
    int32_t s,
    const uint8_t * vram_arena,
    int64_t vram_slot_bytes,
    const uint8_t * dram_arena,
    int64_t dram_slot_bytes
) {
    // s == -1（0xFFFFFFFF）は bit 30 も 1 になるため、必ず s >= 0 と組み合わせて判定する。
    if (s >= 0 && (s & UG_SLOT_VRAM_BIT) != 0) {
        return vram_arena + (int64_t) (s & UG_SLOT_INDEX_MASK) * vram_slot_bytes;
    }
    return dram_arena + (int64_t) s * dram_slot_bytes;
}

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
    return make_int2(
        (int) __byte_perm(tmp[0], tmp[1], 0x6420),
        (int) __byte_perm(tmp[0], tmp[1], 0x7531)
    );
}

__device__ __forceinline__ float2 ug_mxfp4_dot2(
    const uint8_t * rec, const int8_t * xq, const float * xd, int lane
) {
    float ag = 0.0f;
    float au = 0.0f;
    const uint8_t * up = rec + UG_ROW_BYTES;
    for (int b = lane; b < UG_NBLK; b += UG_WARP) {
        const uint4 qg = *(const uint4 *) (rec + UG_NBLK + b * (UG_BLOCK / 2));
        const uint4 qu = *(const uint4 *) (up + UG_NBLK + b * (UG_BLOCK / 2));
        const uint32_t wg[4] = { qg.x, qg.y, qg.z, qg.w };
        const uint32_t wu[4] = { qu.x, qu.y, qu.z, qu.w };
        const int * xb = (const int *) (xq + b * UG_BLOCK);
        int sg = 0;
        int su = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int2 vg = ug_fp4_lookup(wg[i]);
            const int2 vu = ug_fp4_lookup(wu[i]);
            const int x0 = xb[i];
            const int x1 = xb[i + UG_BLOCK / 8];
            sg = __dp4a(vg.x, x0, sg);
            sg = __dp4a(vg.y, x1, sg);
            su = __dp4a(vu.x, x0, su);
            su = __dp4a(vu.y, x1, su);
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

// ---------------------------------------------------------------- CUDA カーネル
__global__ void ug_quantize_x(const float * x, int8_t * xq, float * xd) {
    const int t = blockIdx.x;
    const int b = threadIdx.x;
    if (b >= UG_NBLK) return;
    const float * v = x + (int64_t) t * UG_EMBD + b * UG_BLOCK;
    float amax = 0.0f;
    for (int i = 0; i < UG_BLOCK; ++i) {
        amax = fmaxf(amax, fabsf(v[i]));
    }
    const float d = amax / UG_INT8_MAX;
    const float id = d > 0.0f ? 1.0f / d : 0.0f;
    for (int i = 0; i < UG_BLOCK; ++i) {
        xq[(int64_t) t * UG_EMBD + b * UG_BLOCK + i] = (int8_t) lrintf(v[i] * id);
    }
    xd[t * UG_NBLK + b] = d;
}

__global__ void ug_project_int8(
    const int8_t * vh0, const int8_t * vh1, const float * vs0, const float * vs1,
    int r, const float * x, const int32_t * ids, int k, float * h
) {
    const int p = blockIdx.x;
    const int w = blockIdx.y;
    const int ri = blockIdx.z;
    const int lane = threadIdx.x;
    const int64_t e = ids[p];
    if (e < 0) return;
    const int8_t * row = (w ? vh1 : vh0) + (e * r + ri) * UG_EMBD;
    const float * xt = x + (int64_t) (p / k) * UG_EMBD;
    float acc = 0.0f;
    for (int i = lane * 4; i < UG_EMBD; i += UG_WARP * 4) {
        const int q = *(const int *) (row + i);
        acc += xt[i] * (float) (int8_t) q
             + xt[i + 1] * (float) (int8_t) (q >> 8)
             + xt[i + 2] * (float) (int8_t) (q >> 16)
             + xt[i + 3] * (float) (int8_t) (q >> 24);
    }
    for (int o = UG_WARP / 2; o > 0; o /= 2) {
        acc += __shfl_xor_sync(0xffffffff, acc, o);
    }
    if (lane == 0) {
        h[((int64_t) p * 2 + w) * r + ri] = acc * (w ? vs1 : vs0)[e * r + ri];
    }
}

__global__ void ug_project_int8_dp4a(
    const int8_t * vh0, const int8_t * vh1, const float * vs0, const float * vs1,
    int r, const int8_t * xq, const float * xd, const int32_t * ids, int k, float * h
) {
    const int p = blockIdx.x;
    const int w = blockIdx.y;
    const int ri = blockIdx.z;
    const int lane = threadIdx.x;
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
        for (int i = 0; i < UG_BLOCK / 4; ++i) {
            s = __dp4a(wb[i], xb[i], s);
        }
        acc += (float) s * xdt[b];
    }
    for (int o = UG_WARP / 2; o > 0; o /= 2) {
        acc += __shfl_xor_sync(0xffffffff, acc, o);
    }
    if (lane == 0) {
        h[((int64_t) p * 2 + w) * r + ri] = acc * (w ? vs1 : vs0)[e * r + ri];
    }
}

// R851: 対称 int4 SVD スケッチの射影カーネル（__vsub4 + __dp4a）。
// 各 uint32_t は 8 要素を格納：下位ニブルに要素 0..3、上位ニブルに要素 4..7（バイアス +8）。
__global__ void ug_project_int4_dp4a(
    const uint32_t * vh0, const uint32_t * vh1, const float * vs0, const float * vs1,
    int r, const int8_t * xq, const float * xd, const int32_t * ids, int k, float * h
) {
    const int p = blockIdx.x;
    const int w = blockIdx.y;
    const int ri = blockIdx.z;
    const int lane = threadIdx.x;
    const int64_t e = ids[p];
    if (e < 0) return;
    const int t = p / k;
    const uint32_t * row = (w ? vh1 : vh0) + (e * r + ri) * (UG_EMBD / 8);
    const int8_t * xqt = xq + (int64_t) t * UG_EMBD;
    const float * xdt = xd + t * UG_NBLK;
    float acc = 0.0f;
    for (int b = lane; b < UG_NBLK; b += UG_WARP) {
        const uint32_t * wb = row + b * (UG_BLOCK / 8);
        const int * xb = (const int *) (xqt + b * UG_BLOCK);
        int s = 0;
#pragma unroll
        for (int g = 0; g < UG_BLOCK / 8; ++g) {
            const uint32_t packed = wb[g];
            const int lo = (int) __vsub4(packed & UG_NIBBLE_MASK_X4, UG_INT4_BIAS_X4);
            const int hi = (int) __vsub4((packed >> 4) & UG_NIBBLE_MASK_X4, UG_INT4_BIAS_X4);
            s = __dp4a(lo, xb[2 * g], s);
            s = __dp4a(hi, xb[2 * g + 1], s);
        }
        acc += (float) s * xdt[b];
    }
    for (int o = UG_WARP / 2; o > 0; o /= 2) {
        acc += __shfl_xor_sync(0xffffffff, acc, o);
    }
    if (lane == 0) {
        h[((int64_t) p * 2 + w) * r + ri] = acc * (w ? vs1 : vs0)[e * r + ri];
    }
}

__global__ void ug_calc_pair_demand(
    const float * weights, int k, int T, int m, int m_demand, int m_min,
    bool use_weighted, int32_t * pair_demand
) {
    const int t = blockIdx.x;
    if (t >= T || threadIdx.x >= k) return;
    const int e = threadIdx.x;
    const int p = t * k + e;
    if (!use_weighted || weights == nullptr || m_demand >= m) {
        pair_demand[p] = m_demand;
        return;
    }
    float wsum = 0.0f;
    for (int j = 0; j < k; ++j) {
        wsum += fmaxf(0.0f, weights[t * k + j]);
    }
    const float w = fmaxf(0.0f, weights[p]);
    int d = (wsum > UG_WEIGHT_SUM_EPS)
        ? (int) lrintf((float) (k * m_demand) * (w / wsum))
        : m_demand;
    if (d < m_min) d = m_min;
    if (d > m) d = m;
    pair_demand[p] = d;
}

__global__ void ug_score_int8(
    const int8_t * us0, const int8_t * us1, const float * ss0, const float * ss1,
    int r, const float * h, const int32_t * ids, float * score
) {
    __shared__ float hs[2][UG_SKETCH_FILE_RANK];
    const int p = blockIdx.x;
    const int u = blockIdx.y * blockDim.x + threadIdx.x;
    const int64_t e = ids[p];
    if (e < 0) return;
    for (int i = threadIdx.x; i < 2 * r; i += blockDim.x) {
        hs[i / r][i % r] = h[(int64_t) p * 2 * r + i];
    }
    __syncthreads();
    if (u >= UG_FF) return;
    float gv[2];
    for (int w = 0; w < 2; ++w) {
        const int8_t * row = (w ? us1 : us0) + (e * UG_FF + u) * r;
        float acc = 0.0f;
        for (int q = 0; q < r; q += 4) {
            const int v = *(const int *) (row + q);
            acc += hs[w][q] * (float) (int8_t) v
                 + hs[w][q + 1] * (float) (int8_t) (v >> 8)
                 + hs[w][q + 2] * (float) (int8_t) (v >> 16)
                 + hs[w][q + 3] * (float) (int8_t) (v >> 24);
        }
        gv[w] = acc * (w ? ss1 : ss0)[e * UG_FF + u];
    }
    score[(int64_t) p * UG_FF + u] = fabsf(gv[0] / (1.0f + __expf(-gv[0])) * gv[1]);
}

// R851: 対称 int4 SVD スケッチのスコア推定カーネル（r は 8 の倍数前提）。
__global__ void ug_score_int4(
    const uint32_t * us0, const uint32_t * us1, const float * ss0, const float * ss1,
    int r, const float * h, const int32_t * ids, float * score
) {
    __shared__ float hs[2][UG_SKETCH_FILE_RANK];
    const int p = blockIdx.x;
    const int u = blockIdx.y * blockDim.x + threadIdx.x;
    const int64_t e = ids[p];
    if (e < 0) return;
    for (int i = threadIdx.x; i < 2 * r; i += blockDim.x) {
        hs[i / r][i % r] = h[(int64_t) p * 2 * r + i];
    }
    __syncthreads();
    if (u >= UG_FF) return;
    const int words = r / 8;
    float gv[2];
    for (int w = 0; w < 2; ++w) {
        const uint32_t * row = (w ? us1 : us0) + (e * UG_FF + u) * words;
        float acc = 0.0f;
        for (int g = 0; g < words; ++g) {
            const uint32_t packed = row[g];
            const int lo = (int) __vsub4(packed & UG_NIBBLE_MASK_X4, UG_INT4_BIAS_X4);
            const int hi = (int) __vsub4((packed >> 4) & UG_NIBBLE_MASK_X4, UG_INT4_BIAS_X4);
            const int q = g * 8;
            acc += hs[w][q + 0] * (float) (int8_t) lo
                 + hs[w][q + 1] * (float) (int8_t) (lo >> 8)
                 + hs[w][q + 2] * (float) (int8_t) (lo >> 16)
                 + hs[w][q + 3] * (float) (int8_t) (lo >> 24)
                 + hs[w][q + 4] * (float) (int8_t) hi
                 + hs[w][q + 5] * (float) (int8_t) (hi >> 8)
                 + hs[w][q + 6] * (float) (int8_t) (hi >> 16)
                 + hs[w][q + 7] * (float) (int8_t) (hi >> 24);
        }
        gv[w] = acc * (w ? ss1 : ss0)[e * UG_FF + u];
    }
    score[(int64_t) p * UG_FF + u] = fabsf(gv[0] / (1.0f + __expf(-gv[0])) * gv[1]);
}

__global__ void ug_topk(
    const float * score, const int32_t * ids, int m, const int32_t * pair_demand, int32_t * units
) {
    __shared__ uint32_t sb[UG_FF];
    __shared__ int count, pos;
    const int p = blockIdx.x;
    const int tid = threadIdx.x;
    if (ids[p] < 0) {
        for (int i = tid; i < m; i += blockDim.x) units[(int64_t) p * m + i] = -1;
        return;
    }
    const int m_demand = pair_demand[p];
    for (int u = tid; u < UG_FF; u += blockDim.x) {
        sb[u] = __float_as_uint(score[(int64_t) p * UG_FF + u]);
    }
    __syncthreads();
    uint32_t thr = 0;
    for (int b = UG_SCORE_BITS - 1; b >= 0; --b) {
        const uint32_t cand = thr | (1u << b);
        if (tid == 0) count = 0;
        __syncthreads();
        int mine = 0;
        for (int u = tid; u < UG_FF; u += blockDim.x) mine += (sb[u] >= cand);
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
            for (int u = tid; u < UG_FF; u += blockDim.x) mine += (sb[u] >= cand);
            atomicAdd(&count, mine);
            __syncthreads();
            if (count >= m_demand) thr_d = cand;
            __syncthreads();
        }
    }
    if (tid == 0) pos = 0;
    __syncthreads();
    for (int u = tid; u < UG_FF; u += blockDim.x) {
        if (sb[u] > thr_d) {
            const int i = atomicAdd(&pos, 1);
            if (i < m) units[(int64_t) p * m + i] = u;
        }
    }
    __syncthreads();
    for (int u = tid; u < UG_FF; u += blockDim.x) {
        if (sb[u] == thr_d) {
            const int i = atomicAdd(&pos, 1);
            if (i < m) units[(int64_t) p * m + i] = u;
        }
    }
    if (thr_d > thr) {
        __syncthreads();
        for (int u = tid; u < UG_FF; u += blockDim.x) {
            if (sb[u] > thr && sb[u] < thr_d) {
                const int i = atomicAdd(&pos, 1);
                if (i < m) units[(int64_t) p * m + i] = u;
            }
        }
        __syncthreads();
        for (int u = tid; u < UG_FF; u += blockDim.x) {
            if (sb[u] == thr) {
                const int i = atomicAdd(&pos, 1);
                if (i < m) units[(int64_t) p * m + i] = u;
            }
        }
    }
}

// 3 階層ルックアップ：
//   - Tier-1 VRAM ヒット（s >= 0 かつ UG_SLOT_VRAM_BIT == 1）：
//     動的 VRAM モード時は vram_ref[vslot] < ref_max のときだけ ref_max へ更新（定常時 PCIe 書込ゼロ）。
//   - Tier-2 DRAM ヒット（s >= 0 かつ bit 30 == 0）：GCLOCK ref[s] を更新し、
//     動的 VRAM モードかつ prev_ref >= promo_min_ref なら昇格候補リストへ追加。
//   - Tier-3 ミス（s < 0）：pair_demand[p] 未満のみ SSD 読込リストへ積む。
__global__ void ug_lookup_3tier(
    const int32_t * slot_of, int il, const int32_t * ids, int m,
    const int32_t * pair_demand, int n_jobs, const int32_t * units,
    int32_t * job_slot, uint8_t * ref, uint8_t * vram_ref, int ref_max,
    int32_t * miss, int32_t * miss_e, int32_t * miss_u,
    int32_t * n_miss, int32_t * n_skip, int32_t * n_vram_hit,
    int promo_max, int promo_min_ref,
    int32_t * promo_e, int32_t * promo_u, int32_t * promo_dslot, int32_t * n_promo
) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_jobs) return;
    const int p = j / m;
    const int e = ids[p];
    const int u = units[j];
    if (e < 0 || u < 0) {
        job_slot[j] = -1;
        return;
    }
    const int32_t s = slot_of[((int64_t) il * UG_EXPERTS + e) * UG_FF + u];
    job_slot[j] = s;
    // 注意：未キャッシュ s == -1（0xFFFFFFFF）はビット 30 も 1 のため、必ず s >= 0 を先に確認する。
    if (s >= 0 && (s & UG_SLOT_VRAM_BIT) != 0) {
        atomicAdd(n_vram_hit, 1);
        if (vram_ref != nullptr) {
            const int32_t vs = s & UG_SLOT_INDEX_MASK;
            if (vram_ref[vs] < (uint8_t) ref_max) {
                vram_ref[vs] = (uint8_t) ref_max;
            }
        }
    } else if (s >= 0) {
        const uint8_t prev_ref = ref[s];
        if (prev_ref < (uint8_t) ref_max) {
            ref[s] = prev_ref + 1;
        }
        if (promo_max > 0 && prev_ref >= (uint8_t) promo_min_ref) {
            const int pi = atomicAdd(n_promo, 1);
            if (pi < promo_max) {
                promo_e[pi] = e;
                promo_u[pi] = u;
                promo_dslot[pi] = s;
            }
        }
    } else if ((j % m) < pair_demand[p]) {
        const int mi = atomicAdd(n_miss, 1);
        miss[mi] = j;
        miss_e[mi] = e;
        miss_u[mi] = u;
    } else {
        atomicAdd(n_skip, 1);
    }
}

// R851b: 一括 H2D 転送した昇格ユニット群（promo_stage_d）を Tier-1 VRAM の各 victim スロットへ
// 16 バイト（uint4）単位で高速配置するスキャッタカーネル。
// 呼び出し不変条件：同ストリーム上の Pass 0 完了後に起動するため、既存スロット読み取りと競合しない。
__global__ void ug_scatter_vram_promo(
    const uint8_t * promo_stage_d,
    const int32_t * promo_vslots_d,
    int n_promo,
    int64_t compact_record_bytes,
    uint8_t * vram_arena
) {
    const int idx = blockIdx.x;
    if (idx >= n_promo) return;
    const int32_t vslot = promo_vslots_d[idx];
    const uint4 * src = (const uint4 *) (promo_stage_d + (int64_t) idx * compact_record_bytes);
    uint4 * dst = (uint4 *) (vram_arena + (int64_t) vslot * compact_record_bytes);
    const int n_vec = (int) (compact_record_bytes / (int64_t) sizeof(uint4));
    for (int i = threadIdx.x; i < n_vec; i += blockDim.x) {
        dst[i] = src[i];
    }
}

__global__ void ug_gate_up_3tier(
    const uint8_t * vram_arena, int64_t vram_slot_bytes,
    const uint8_t * dram_arena, int64_t dram_slot_bytes,
    const int8_t * xq, const float * xd, int k, int m,
    const int32_t * job_slot, int n_jobs, float limit, float * act
) {
    __shared__ int8_t xqs[UG_EMBD];
    __shared__ float xds[UG_NBLK];
    const int j0 = blockIdx.x * UG_GU_WARPS;
    const int j = j0 + threadIdx.x / UG_WARP;
    const int lane = threadIdx.x % UG_WARP;
    if (j0 >= n_jobs) return;
    const int t0 = j0 / m / k;
    for (int i = threadIdx.x; i < UG_EMBD / 4; i += blockDim.x) {
        ((int *) xqs)[i] = ((const int *) (xq + (int64_t) t0 * UG_EMBD))[i];
    }
    for (int i = threadIdx.x; i < UG_NBLK; i += blockDim.x) {
        xds[i] = xd[t0 * UG_NBLK + i];
    }
    __syncthreads();
    if (j >= n_jobs) return;
    const int32_t s = job_slot[j];
    if (s < 0) {
        if (lane == 0) act[j] = 0.0f;
        return;
    }
    const int t = j / m / k;
    const int8_t * xt = (t == t0) ? xqs : (xq + (int64_t) t * UG_EMBD);
    const float * dt = (t == t0) ? xds : (xd + t * UG_NBLK);
    const uint8_t * rec = ug_slot_ptr(s, vram_arena, vram_slot_bytes, dram_arena, dram_slot_bytes);
    const float2 gu = ug_mxfp4_dot2(rec, xt, dt, lane);
    if (lane == 0) {
        const float gg = fminf(gu.x, limit);
        const float uu = fmaxf(-limit, fminf(gu.y, limit));
        act[j] = gg / (1.0f + __expf(-gg)) * uu;
    }
}

// R851: SM_86 高速共有メモリ LUT 版 FP8-down 積和カーネル（Tier-1 VRAM + Tier-2 DRAM 両対応）。
__global__ void ug_down_fp8_lut_3tier(
    const uint8_t * vram_arena, int64_t vram_slot_bytes,
    const uint8_t * dram_arena, int64_t dram_slot_bytes,
    int m, const int32_t * job_slot, const float * act, float * out
) {
    __shared__ float s_lut[UG_FP8_LUT_ENTRIES];
    s_lut[threadIdx.x] = UG_FP8_E4M3_CONST_LUT[threadIdx.x];
    __syncthreads();

    const int p = blockIdx.x;
    const int r0 = (blockIdx.y * UG_DOWN_THREADS + threadIdx.x) * UG_DOWN_PER_THREAD;
    const int per = (m + UG_DOWN_SPLIT - 1) / UG_DOWN_SPLIT;
    const int i0 = blockIdx.z * per;
    const int i1 = min(m, i0 + per);
    float acc[UG_DOWN_PER_THREAD] = {};
    for (int j = p * m + i0; j < p * m + i1; ++j) {
        const int32_t s = job_slot[j];
        if (s < 0) continue;
        const uint8_t * rec = ug_slot_ptr(s, vram_arena, vram_slot_bytes, dram_arena, dram_slot_bytes);
        const float a = act[j] * ug_e8m0(rec[UG_DOWN_SCALE_OFF]);
        const uint32_t w4 = *(const uint32_t *) (rec + UG_DOWN_OFF + r0);
        acc[0] += a * s_lut[w4 & 0xFFu];
        acc[1] += a * s_lut[(w4 >> 8) & 0xFFu];
        acc[2] += a * s_lut[(w4 >> 16) & 0xFFu];
        acc[3] += a * s_lut[(w4 >> 24) & 0xFFu];
    }
#pragma unroll
    for (int q = 0; q < UG_DOWN_PER_THREAD; ++q) {
        atomicAdd(&out[(int64_t) p * UG_EMBD + r0 + q], acc[q]);
    }
}

__global__ void ug_down_mxfp4_3tier(
    const uint8_t * vram_arena, int64_t vram_slot_bytes,
    const uint8_t * dram_arena, int64_t dram_slot_bytes,
    int m, const int32_t * job_slot, const float * act, float * out
) {
    const int p = blockIdx.x;
    const int b = blockIdx.y * UG_DOWN_FP4_BLOCKS_PER_CTA + (threadIdx.x >> 2);
    const int g = threadIdx.x & 3;
    const int per = (m + UG_DOWN_SPLIT - 1) / UG_DOWN_SPLIT;
    const int i0 = blockIdx.z * per;
    const int i1 = min(m, i0 + per);
    float acc_lo[4] = {};
    float acc_hi[4] = {};
    const int q_off = UG_DOWN_OFF + UG_NBLK + b * (UG_BLOCK / 2) + g * 4;
    for (int j = p * m + i0; j < p * m + i1; ++j) {
        const int32_t s = job_slot[j];
        if (s < 0) continue;
        const uint8_t * rec = ug_slot_ptr(s, vram_arena, vram_slot_bytes, dram_arena, dram_slot_bytes);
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

__global__ void ug_gate_up_miss(
    const uint8_t * dram_arena, int64_t dram_slot_bytes,
    const int8_t * xq, const float * xd, int k, int m,
    const int32_t * miss, const int32_t * miss_slot, int n_miss,
    float limit, float * act_miss
) {
    const int i = blockIdx.x * UG_GU_WARPS + threadIdx.x / UG_WARP;
    const int lane = threadIdx.x % UG_WARP;
    if (i >= n_miss) return;
    const int t = miss[i] / m / k;
    const float2 gu = ug_mxfp4_dot2(
        dram_arena + (int64_t) miss_slot[i] * dram_slot_bytes,
        xq + (int64_t) t * UG_EMBD,
        xd + t * UG_NBLK,
        lane
    );
    if (lane == 0) {
        const float gg = fminf(gu.x, limit);
        const float uu = fmaxf(-limit, fminf(gu.y, limit));
        act_miss[i] = gg / (1.0f + __expf(-gg)) * uu;
    }
}

__global__ void ug_scatter_miss(
    const int32_t * miss, const int32_t * miss_slot, const float * act_miss,
    int n_miss, int32_t * job_slot, float * act
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_miss) return;
    job_slot[miss[i]] = miss_slot[i];
    act[miss[i]] = act_miss[i];
}

// ---------------------------------------------------------------- ホスト側状態管理
struct ug_sketch {
    int r = 0;
    bool is_int4 = false;
    int8_t * vh8[2] = {};
    uint32_t * vh4[2] = {};
    float * vh_s[2] = {};
    int8_t * us8[2] = {};
    uint32_t * us4[2] = {};
    float * us_s[2] = {};
};

struct ug_dev_state {
    bool ready = false;
    int dev_id = -1;
    // Tier-1 VRAM ホットユニットキャッシュ（10,576 B 密詰め、936 GB/s）
    // 領域分離不変条件（R851b fix）：
    //   - [0 .. vram_core_cap - 1]: 静的 core.bin 領域（ug_ensure_layer_bound のみ書込）
    //   - [vram_core_cap .. n_vram_slots - 1]: 動的 GCLOCK 領域（ug_take_vram_slot のみ書込）
    //   2 領域を完全に分離することで、遅延層バインド時のスロット上書き競合を構造的に根絶する。
    uint8_t * vram_arena = nullptr;
    int64_t n_vram_slots = 0;
    int64_t vram_core_cap = 0;
    int64_t vram_used = 0;
    int64_t vram_per_layer_budget = 0;
    // R851b: Tier-1 VRAM 動的 GCLOCK 状態（ホスト側管理 + Mapped ref + 降格用 dslot 記憶）
    uint8_t * vram_ref_h = nullptr;
    uint8_t * vram_ref_d = nullptr;
    std::vector<int64_t> vram_slot_key;
    std::vector<int32_t> vram_backing_dslot;
    std::vector<uint8_t> vram_pinned;
    int64_t vram_hand = 0;
    int32_t * promo_e_h = nullptr, * promo_e_d = nullptr;
    int32_t * promo_u_h = nullptr, * promo_u_d = nullptr;
    int32_t * promo_dslot_h = nullptr, * promo_dslot_d = nullptr;
    int32_t * n_promo_h = nullptr, * n_promo_d = nullptr;
    uint8_t * promo_stage_h = nullptr;
    uint8_t * promo_stage_d = nullptr;
    int32_t * promo_vslots_h = nullptr;
    int32_t * promo_vslots_d = nullptr;
    std::vector<int64_t> pending_promo_keys;
    int pending_promo_count = 0;
    // GPU 専用スクラッチ（純 cudaMalloc、UVM ページフォールトなし）
    int8_t * xq = nullptr;
    float * xdq = nullptr;
    float * h = nullptr;
    float * score = nullptr;
    int32_t * units = nullptr;
    int32_t * job_slot = nullptr;
    float * act = nullptr;
    float * act_miss = nullptr;
    int32_t * pair_demand = nullptr;
    size_t cap_xq = 0, cap_xd = 0, cap_h = 0, cap_sc = 0;
    size_t cap_u = 0, cap_j = 0, cap_a = 0, cap_am = 0, cap_pd = 0;
    // CPU<->GPU 共有ゼロコピー交換バッファ（cudaHostAllocMapped | Portable）
    int32_t * miss_h = nullptr, * miss_d = nullptr;
    int32_t * miss_e_h = nullptr, * miss_e_d = nullptr;
    int32_t * miss_u_h = nullptr, * miss_u_d = nullptr;
    int32_t * miss_slot_h = nullptr, * miss_slot_d = nullptr;
    int32_t * n_miss_h = nullptr, * n_miss_d = nullptr;
    int32_t * n_skip_h = nullptr, * n_skip_d = nullptr;
    int32_t * n_vram_hit_h = nullptr, * n_vram_hit_d = nullptr;
    size_t cap_miss_buf = 0;
    cudaEvent_t ev_lookup = nullptr;
};

struct ug_state {
    bool ok = false;
    bool down_mxfp4 = false;
    bool int4_sketch = false;
    bool direct_arena_ok = false;
    int n_layers = 0;
    int n_cuda_devs = 1;
    int m = UG_DEFAULT_M;
    int m_demand = UG_DEFAULT_M;
    int m_min = UG_DEFAULT_M_MIN;
    int rank = UG_DEFAULT_RANK;
    int io_threads = UG_DEFAULT_IO_THREADS;
    int io_depth = UG_DEFAULT_IO_DEPTH;
    int io_rings = UG_DEFAULT_IO_RINGS;
    int64_t gap_records = UG_DEFAULT_GAP_RECORDS;
    int ref_max = UG_DEFAULT_REF_MAX;
    bool m_demand_prefill = false;
    bool w_demand = false;
    bool proj_dp4a = false;
    double vram_gb_per_gpu = UG_DEFAULT_VRAM_GB;
    bool vram_dynamic = false;
    double vram_core_frac = UG_DEFAULT_VRAM_CORE_FRAC;
    int vram_promo_max = UG_DEFAULT_VRAM_PROMO_MAX;
    int vram_promo_min_ref = UG_DEFAULT_VRAM_PROMO_MIN_REF;
    int layers_per_gpu_override = 0;
    std::string sketch_dir;

    // io_uring マルチリング（RAID0 の複数キューを並列駆動）
    bool uring_ok = false;
    bool uring_fixed_files = false;
    bool uring_fixed_bufs = false;
    struct io_uring ring;
    std::vector<void *> ring_buf;
    std::vector<struct io_uring> xring;
    std::vector<std::vector<void *>> xbuf;
    std::vector<bool> xring_fixed_files;
    // R851c: 毎層の pthread_create/join オーバーヘッドを排除する常駐マルチリングワーカープール。
    // 所有権：ug_read_units_to_buf の呼び出し元のみが fn を設定し、done 確認後にローカル変数を破棄する。
    struct xring_worker {
        std::mutex mu;
        std::condition_variable cv;
        std::function<long long()> fn;
        long long res = 0;
        bool has_job = false;
        bool done = true;
    };
    std::vector<xring_worker *> xworkers;

    // レコード・スロット管理
    int64_t record = 0;
    int64_t compact_record = 0;
    int64_t slot_bytes = 0;
    int64_t n_slots = 0;
    int64_t hand = 0;
    uint8_t * arena_h = nullptr;          // Tier-2 Pinned DRAM（CPU 側ポインタ）
    uint8_t * arena_d = nullptr;          // Tier-2 Pinned DRAM（GPU 側ゼロコピーポインタ）
    int32_t * slot_of_h = nullptr;        // [layers][experts][ff]（Mapped Host）
    int32_t * slot_of_d = nullptr;
    uint8_t * ref_h = nullptr;            // [n_slots]（Mapped Host）
    uint8_t * ref_d = nullptr;
    std::vector<int64_t> slot_key;
    std::vector<uint8_t> pinned;
    std::vector<std::vector<uint16_t>> rank_of;
    std::vector<int> pack_fd;
    std::vector<std::vector<uint32_t>> core_by_layer;

    // デバイス別・層別状態（マルチ RTX 3090 対応）
    int layer_dev[UG_LAYERS];
    ug_sketch sk[UG_LAYERS];
    ug_dev_state devs[UG_MAX_DEVICES];

    // 2-phase バックグラウンド I/O ワーカー
    struct bg_io_req {
        int dev_id = 0;
        int il = -1;
        int T = 0;
        int k = 0;
        int m = 0;
        int n_pairs = 0;
        int n_jobs = 0;
        float limit = 0.0f;
    };
    std::mutex mu_bg;
    std::condition_variable cv_bg;
    bool bg_started = false;
    int bg_state = UG_BG_IDLE;
    bg_io_req bg_req;
    int bg_n_miss = 0;
    double bg_wait_s = 0.0;
    double bg_io_s = 0.0;

    // 統計
    long long calls = 0;
    long long jobs = 0;
    long long vram_hits = 0;
    long long vram_promos = 0;
    long long misses = 0;
    long long skipped = 0;
    long long reads = 0;
    long long clock_steps = 0;
    double io_s = 0.0;
    double wait_s = 0.0;
    double assign_s = 0.0;
    double read_s = 0.0;
    std::chrono::steady_clock::time_point t_start = std::chrono::steady_clock::now();

    ug_state() {
        for (int i = 0; i < UG_LAYERS; ++i) layer_dev[i] = -1;
    }
};

static ug_state & ug() {
    static ug_state & s = *new ug_state;
    return s;
}

static bool ug_read_all(int fd, void * dst, size_t n, off_t off) {
    size_t got = 0;
    while (got < n) {
        const ssize_t r = pread(fd, (char *) dst + got, n - got, off + got);
        if (r <= 0) return false;
        got += (size_t) r;
    }
    return true;
}

// ---------------------------------------------------------------- int4 対称量子化ヘルパー
// 各行（cols 要素、8 の倍数）を対称 int4（[-7, +7] -> バイアス +8 で [1, 15]）へ量子化し、
// 8 要素を 1 個の uint32_t（下位ニブル 0..3、上位ニブル 4..7）へ詰める。
static void ug_quantize_rows_int4(
    const int8_t * src_i8, const float * src_scale,
    size_t n_rows, size_t cols,
    std::vector<uint32_t> & dst_q4, std::vector<float> & dst_scale
) {
    GGML_ASSERT((cols % 8) == 0);
    const size_t words_per_row = cols / 8;
    dst_q4.resize(n_rows * words_per_row);
    dst_scale.resize(n_rows);
    for (size_t row = 0; row < n_rows; ++row) {
        const int8_t * r = src_i8 + row * cols;
        int amax = 0;
        for (size_t c = 0; c < cols; ++c) {
            const int v = std::abs((int) r[c]);
            if (v > amax) amax = v;
        }
        const float step = (amax > 0) ? ((float) amax / UG_INT4_MAX) : 1.0f;
        const float inv_step = (amax > 0) ? (UG_INT4_MAX / (float) amax) : 0.0f;
        dst_scale[row] = src_scale[row] * step;
        uint32_t * out_w = dst_q4.data() + row * words_per_row;
        for (size_t g = 0; g < words_per_row; ++g) {
            uint32_t packed = 0;
            for (int b = 0; b < 4; ++b) {
                int q_lo = (int) lrintf((float) r[g * 8 + b] * inv_step);
                int q_hi = (int) lrintf((float) r[g * 8 + 4 + b] * inv_step);
                q_lo = std::max(-7, std::min(7, q_lo)) + UG_INT4_BIAS;
                q_hi = std::max(-7, std::min(7, q_hi)) + UG_INT4_BIAS;
                const uint32_t byte_val = (uint32_t) ((q_lo & 0x0F) | ((q_hi & 0x0F) << 4));
                packed |= (byte_val << (8 * b));
            }
            out_w[g] = packed;
        }
    }
}

// ---------------------------------------------------------------- I/O エンジン（マルチリング 12 KB ゼロコピー）
struct ug_unit_read {
    int il;
    int e;
    int u;
    int64_t slot;
};

static void ug_read_units_to_buf(
    ug_state & s,
    std::vector<ug_unit_read> & want,
    uint8_t * dst_base,
    int64_t dst_stride,
    bool allow_direct_dst,
    struct io_uring * ring,
    std::vector<void *> & rbuf
) {
    if (want.empty()) return;
    std::sort(want.begin(), want.end(), [&](const ug_unit_read & a, const ug_unit_read & b) {
        if (a.il != b.il) return a.il < b.il;
        if (a.e != b.e) return a.e < b.e;
        return s.rank_of[a.il][a.e * UG_FF + a.u] < s.rank_of[b.il][b.e * UG_FF + b.u];
    });
    struct span { size_t first; size_t last; };
    std::vector<span> spans;
    spans.reserve(want.size());
    for (size_t i = 0; i < want.size(); ++i) {
        const auto & w = want[i];
        const int64_t rk = s.rank_of[w.il][w.e * UG_FF + w.u];
        if (!spans.empty()) {
            const auto & pw = want[spans.back().last];
            const int64_t prk = s.rank_of[pw.il][pw.e * UG_FF + pw.u];
            const int64_t frk = s.rank_of[want[spans.back().first].il][
                want[spans.back().first].e * UG_FF + want[spans.back().first].u
            ];
            if (pw.il == w.il && pw.e == w.e
                && rk - prk <= s.gap_records
                && (rk - frk + 1) * s.record <= UG_MAX_SPAN_BYTES) {
                spans.back().last = i;
                continue;
            }
        }
        spans.push_back({ i, i });
    }
    std::vector<span> reads;
    reads.reserve(spans.size());
    for (const auto & sp : spans) {
        size_t a = sp.first;
        while (a <= sp.last) {
            size_t b = a;
            const auto rk = [&](size_t idx) {
                return (int64_t) s.rank_of[want[idx].il][want[idx].e * UG_FF + want[idx].u];
            };
            while (b + 1 <= sp.last
                   && (rk(b + 1) - rk(a) + 1) * s.record + 2 * UG_ALIGN_BYTES <= UG_URING_SPAN_BYTES) {
                ++b;
            }
            reads.push_back({ a, b });
            a = b + 1;
        }
    }
    auto bounds = [&](const span & r, int64_t & abegin, int64_t & aend) {
        const auto & a = want[r.first];
        const auto & b = want[r.last];
        const int64_t r0 = s.rank_of[a.il][a.e * UG_FF + a.u];
        const int64_t r1 = s.rank_of[b.il][b.e * UG_FF + b.u];
        const int64_t begin = ((int64_t) a.e * UG_FF + r0) * s.record;
        const int64_t end = ((int64_t) a.e * UG_FF + r1 + 1) * s.record;
        abegin = (begin / UG_ALIGN_BYTES) * UG_ALIGN_BYTES;
        aend = ((end + UG_ALIGN_BYTES - 1) / UG_ALIGN_BYTES) * UG_ALIGN_BYTES;
    };
    const size_t copy_bytes = (size_t) std::min<int64_t>(s.record, dst_stride);
    auto scatter = [&](const span & r, const char * buf, int64_t abegin) {
        for (size_t i = r.first; i <= r.last; ++i) {
            const auto & w = want[i];
            const int64_t off = ((int64_t) w.e * UG_FF + s.rank_of[w.il][w.e * UG_FF + w.u]) * s.record - abegin;
            memcpy(dst_base + w.slot * dst_stride, buf + off, copy_bytes);
        }
    };
    const bool direct_dst = allow_direct_dst
        && s.direct_arena_ok
        && (dst_stride == s.record)
        && (((uintptr_t) dst_base % (uintptr_t) UG_ALIGN_BYTES) == 0);

    auto uring_range = [&](struct io_uring * rg, std::vector<void *> & rb, bool fixed_f, bool fixed_b, size_t r_begin, size_t r_end) -> long long {
        long long fails = 0;
        std::vector<int> free_buf;
        free_buf.reserve(rb.size());
        for (int i = 0; i < (int) rb.size(); ++i) free_buf.push_back(i);
        struct inflight_read { size_t ri; int64_t ab; int expected; bool is_direct; };
        std::vector<inflight_read> inflight(rb.size());
        size_t next = r_begin;
        size_t done = r_begin;
        while (done < r_end) {
            int queued = 0;
            while (next < r_end && !free_buf.empty()) {
                const int bi = free_buf.back();
                free_buf.pop_back();
                struct io_uring_sqe * sqe = io_uring_get_sqe(rg);
                const int il_r = want[reads[next].first].il;
                const int fd_or_idx = fixed_f ? il_r : s.pack_fd[il_r];
                if (direct_dst && reads[next].first == reads[next].last) {
                    const auto & w = want[reads[next].first];
                    const int64_t off = ((int64_t) w.e * UG_FF + s.rank_of[w.il][w.e * UG_FF + w.u]) * s.record;
                    io_uring_prep_read(sqe, fd_or_idx, dst_base + w.slot * dst_stride, (unsigned) s.record, off);
                    inflight[bi] = { next, off, (int) s.record, true };
                } else {
                    int64_t ab = 0;
                    int64_t ae = 0;
                    bounds(reads[next], ab, ae);
                    if (fixed_b) {
                        io_uring_prep_read_fixed(sqe, fd_or_idx, rb[bi], (unsigned) (ae - ab), ab, bi);
                    } else {
                        io_uring_prep_read(sqe, fd_or_idx, rb[bi], (unsigned) (ae - ab), ab);
                    }
                    inflight[bi] = { next, ab, (int) (ae - ab), false };
                }
                if (fixed_f) {
                    sqe->flags |= IOSQE_FIXED_FILE;
                }
                io_uring_sqe_set_data64(sqe, (uint64_t) bi);
                ++next;
                ++queued;
            }
            if (queued > 0) io_uring_submit(rg);
            struct io_uring_cqe * cqe = nullptr;
            if (io_uring_wait_cqe(rg, &cqe) < 0) {
                ++fails;
                break;
            }
            unsigned head = 0;
            unsigned n_done = 0;
            io_uring_for_each_cqe(rg, head, cqe) {
                const int bi = (int) io_uring_cqe_get_data64(cqe);
                const auto ent = inflight[bi];
                if (cqe->res != ent.expected) {
                    ++fails;
                } else if (!ent.is_direct) {
                    scatter(reads[ent.ri], (const char *) rb[bi], ent.ab);
                }
                free_buf.push_back(bi);
                ++done;
                ++n_done;
            }
            io_uring_cq_advance(rg, n_done);
        }
        return fails;
    };

    long long fails = 0;
    if (s.uring_ok) {
        const bool split = (ring == &s.ring) && (s.io_rings > 1) && (reads.size() >= (size_t) s.io_rings);
        if (!split) {
            fails = uring_range(ring, rbuf, s.uring_fixed_files, s.uring_fixed_bufs, 0, reads.size());
        } else {
            const size_t n = reads.size();
            const size_t per = (n + (size_t) s.io_rings - 1) / (size_t) s.io_rings;
            int active_workers = 0;
            for (int i = 1; i < s.io_rings; ++i) {
                const size_t b = std::min(n, (size_t) i * per);
                const size_t e = std::min(n, (size_t) (i + 1) * per);
                if (b >= e) continue;
                auto * w = s.xworkers[i - 1];
                {
                    std::lock_guard<std::mutex> lk(w->mu);
                    w->fn = [&, i, b, e]() -> long long {
                        return uring_range(&s.xring[i - 1], s.xbuf[i - 1], s.xring_fixed_files[i - 1], false, b, e);
                    };
                    w->done = false;
                    w->has_job = true;
                }
                w->cv.notify_one();
                ++active_workers;
            }
            fails += uring_range(ring, rbuf, s.uring_fixed_files, s.uring_fixed_bufs, 0, std::min(n, per));
            for (int i = 1; i <= active_workers; ++i) {
                auto * w = s.xworkers[i - 1];
                std::unique_lock<std::mutex> lk(w->mu);
                w->cv.wait(lk, [w] { return w->done; });
                fails += w->res;
            }
        }
    } else {
        std::atomic<size_t> next{0};
        std::atomic<long long> afails{0};
        auto worker = [&]() {
            void * buf = nullptr;
            if (posix_memalign(&buf, UG_ALIGN_BYTES, UG_URING_SPAN_BYTES) != 0) {
                ++afails;
                return;
            }
            for (size_t idx; (idx = next.fetch_add(1)) < reads.size();) {
                int64_t ab = 0;
                int64_t ae = 0;
                bounds(reads[idx], ab, ae);
                if (!ug_read_all(s.pack_fd[want[reads[idx].first].il], buf, (size_t) (ae - ab), ab)) {
                    ++afails;
                    continue;
                }
                scatter(reads[idx], (const char *) buf, ab);
            }
            free(buf);
        };
        std::vector<std::thread> pool;
        const int n_thr = std::min<int>(s.io_threads, (int) std::max<size_t>(1, reads.size()));
        for (int i = 0; i < n_thr; ++i) pool.emplace_back(worker);
        for (auto & t : pool) t.join();
        fails = afails;
    }
    s.reads += (long long) reads.size();
    GGML_ASSERT(fails == 0 && "R851: pack O_DIRECT read failed");
}

static int64_t ug_take_slot(ug_state & s) {
    for (;;) {
        ++s.clock_steps;
        const int64_t i = s.hand;
        s.hand = (s.hand + 1) % s.n_slots;
        if (s.pinned[i]) continue;
        if (s.ref_h[i] > 0) {
            --s.ref_h[i];
            continue;
        }
        if (s.slot_key[i] >= 0) {
            s.slot_of_h[s.slot_key[i]] = -1;
        }
        s.slot_key[i] = -1;
        return i;
    }
}

// R851b: Tier-1 VRAM 動的 GCLOCK の victim スロット選択。
// 所有権・安全性不変条件：
//   - 探索範囲は [d.vram_core_cap .. d.n_vram_slots - 1] のみに厳密限定し、静的 core 領域へ絶対触れない。
//   - 追い出し時、対応する Tier-2 DRAM スロット（vram_backing_dslot[i]）が同じ key を保持していれば
//     slot_of_h[old_key] = old_dslot へ無コピー降格し、SSD 再読込を防ぐ。
static int64_t ug_take_vram_slot(ug_state & s, ug_dev_state & d) {
    const int64_t dyn_begin = d.vram_core_cap;
    const int64_t dyn_len = d.n_vram_slots - dyn_begin;
    GGML_ASSERT(dyn_len > 0 && "R851b: empty dynamic VRAM region");
    for (;;) {
        const int64_t i = dyn_begin + ((d.vram_hand - dyn_begin) % dyn_len);
        d.vram_hand = dyn_begin + (((i - dyn_begin) + 1) % dyn_len);
        if (d.vram_pinned[i]) continue;
        if (d.vram_ref_h[i] > 0) {
            --d.vram_ref_h[i];
            continue;
        }
        const int64_t old_key = d.vram_slot_key[i];
        if (old_key >= 0) {
            const int32_t old_dslot = d.vram_backing_dslot[i];
            if (old_dslot >= 0 && old_dslot < s.n_slots && s.slot_key[old_dslot] == old_key) {
                s.slot_of_h[old_key] = old_dslot;
            } else {
                s.slot_of_h[old_key] = -1;
            }
        }
        d.vram_slot_key[i] = -1;
        d.vram_backing_dslot[i] = -1;
        return i;
    }
}

// ---------------------------------------------------------------- デバイス・層初期化
static void ug_ensure_device_ready(ug_state & s, int dev_id) {
    GGML_ASSERT(dev_id >= 0 && dev_id < UG_MAX_DEVICES);
    ug_dev_state & d = s.devs[dev_id];
    if (d.ready) return;

    CUDA_CHECK(cudaSetDevice(dev_id));
    // 各デバイスの定数メモリへ FP8 E4M3 LUT をアップロードする。
    float lut_host[UG_FP8_LUT_ENTRIES];
    ug_build_fp8_e4m3_lut(lut_host);
    CUDA_CHECK(cudaMemcpyToSymbol(UG_FP8_E4M3_CONST_LUT, lut_host, sizeof(lut_host)));

    d.dev_id = dev_id;
    CUDA_CHECK(cudaEventCreateWithFlags(&d.ev_lookup, cudaEventDisableTiming));
    CUDA_CHECK(cudaHostAlloc(&d.n_miss_h, sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable));
    CUDA_CHECK(cudaHostGetDevicePointer(&d.n_miss_d, d.n_miss_h, 0));
    CUDA_CHECK(cudaHostAlloc(&d.n_skip_h, sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable));
    CUDA_CHECK(cudaHostGetDevicePointer(&d.n_skip_d, d.n_skip_h, 0));
    CUDA_CHECK(cudaHostAlloc(&d.n_vram_hit_h, sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable));
    CUDA_CHECK(cudaHostGetDevicePointer(&d.n_vram_hit_d, d.n_vram_hit_h, 0));

    if (s.vram_gb_per_gpu > 0.0) {
        size_t free_b = 0;
        size_t total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        const int64_t want_bytes = (int64_t) (s.vram_gb_per_gpu * UG_BYTES_PER_GB);
        // 安全余裕 1.2 GB を残して自動クランプする（OOM 防止）。
        const int64_t safe_margin_bytes = (int64_t) (1.2 * UG_BYTES_PER_GB);
        const int64_t max_usable = ((int64_t) free_b > safe_margin_bytes)
            ? ((int64_t) free_b - safe_margin_bytes)
            : 0;
        const int64_t alloc_bytes = std::min(want_bytes, max_usable);
        d.n_vram_slots = alloc_bytes / s.compact_record;
        if (d.n_vram_slots > 0) {
            CUDA_CHECK(cudaMalloc(&d.vram_arena, (size_t) d.n_vram_slots * (size_t) s.compact_record));
        }
        const int layers_on_dev = (s.layers_per_gpu_override > 0)
            ? s.layers_per_gpu_override
            : ((s.n_cuda_devs <= 1) ? s.n_layers : ((s.n_layers / s.n_cuda_devs) + 1));
        const int64_t core_cap_slots = s.vram_dynamic
            ? (int64_t) ((double) d.n_vram_slots * s.vram_core_frac)
            : d.n_vram_slots;
        d.vram_core_cap = core_cap_slots;
        d.vram_hand = core_cap_slots;
        d.vram_per_layer_budget = core_cap_slots / std::max(1, layers_on_dev);
        if (s.vram_dynamic && d.n_vram_slots > 0) {
            CUDA_CHECK(cudaHostAlloc(&d.vram_ref_h, (size_t) d.n_vram_slots, cudaHostAllocMapped | cudaHostAllocPortable));
            CUDA_CHECK(cudaHostGetDevicePointer(&d.vram_ref_d, d.vram_ref_h, 0));
            memset(d.vram_ref_h, 0, (size_t) d.n_vram_slots);
            d.vram_slot_key.assign((size_t) d.n_vram_slots, -1);
            d.vram_backing_dslot.assign((size_t) d.n_vram_slots, -1);
            d.vram_pinned.assign((size_t) d.n_vram_slots, 0);
            const size_t cap = (size_t) UG_VRAM_PROMO_CAP;
            CUDA_CHECK(cudaHostAlloc(&d.promo_e_h, cap * sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable));
            CUDA_CHECK(cudaHostGetDevicePointer(&d.promo_e_d, d.promo_e_h, 0));
            CUDA_CHECK(cudaHostAlloc(&d.promo_u_h, cap * sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable));
            CUDA_CHECK(cudaHostGetDevicePointer(&d.promo_u_d, d.promo_u_h, 0));
            CUDA_CHECK(cudaHostAlloc(&d.promo_dslot_h, cap * sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable));
            CUDA_CHECK(cudaHostGetDevicePointer(&d.promo_dslot_d, d.promo_dslot_h, 0));
            CUDA_CHECK(cudaHostAlloc(&d.n_promo_h, sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable));
            CUDA_CHECK(cudaHostGetDevicePointer(&d.n_promo_d, d.n_promo_h, 0));
            CUDA_CHECK(cudaHostAlloc(&d.promo_stage_h, cap * (size_t) s.compact_record, cudaHostAllocDefault));
            CUDA_CHECK(cudaMalloc(&d.promo_stage_d, cap * (size_t) s.compact_record));
            CUDA_CHECK(cudaHostAlloc(&d.promo_vslots_h, cap * sizeof(int32_t), cudaHostAllocDefault));
            CUDA_CHECK(cudaMalloc(&d.promo_vslots_d, cap * sizeof(int32_t)));
            d.pending_promo_keys.reserve(cap);
        }
        fprintf(
            stderr,
            "R851: dev %d Tier-1 VRAM hot cache %.2f GB (%lld compact slots of %lld B, core %lld/layer, dynamic=%d, free_before=%.2f GB)\n",
            dev_id,
            (double) d.n_vram_slots * (double) s.compact_record / UG_BYTES_PER_GB,
            (long long) d.n_vram_slots,
            (long long) s.compact_record,
            (long long) d.vram_per_layer_budget,
            (int) s.vram_dynamic,
            (double) free_b / UG_BYTES_PER_GB
        );
    }
    d.ready = true;
}

static void ug_load_sketch_on_dev(ug_state & s, int il, int dev_id) {
    CUDA_CHECK(cudaSetDevice(dev_id));
    const size_t E = UG_EXPERTS;
    const size_t R = UG_SKETCH_FILE_RANK;
    const size_t r = (size_t) s.rank;
    const size_t vh_b = E * R * UG_EMBD;
    const size_t vhs_b = E * R * sizeof(float);
    const size_t us_b = E * UG_FF * R;
    const size_t uss_b = E * UG_FF * sizeof(float);
    const size_t part = vh_b + vhs_b + us_b + uss_b;

    char path[1024];
    snprintf(path, sizeof(path), "%s/sketch-%02d.bin", s.sketch_dir.c_str(), il);
    const int fd = open(path, O_RDONLY);
    GGML_ASSERT(fd >= 0 && "R851: sketch file missing");
    std::vector<char> buf(2 * part);
    GGML_ASSERT(ug_read_all(fd, buf.data(), buf.size(), 0));
    close(fd);

    ug_sketch & k = s.sk[il];
    k.r = (int) r;
    k.is_int4 = s.int4_sketch;

    std::vector<int8_t> vh_i8(E * r * UG_EMBD);
    std::vector<int8_t> us_i8(E * UG_FF * r);
    std::vector<float> vh_s(E * r);
    std::vector<float> us_s(E * UG_FF);

    for (int w = 0; w < 2; ++w) {
        const char * b = buf.data() + w * part;
        const float * raw_vhs = (const float *) (b + vh_b);
        const float * raw_uss = (const float *) (b + vh_b + vhs_b + us_b);
        if (r == R) {
            memcpy(vh_i8.data(), b, vh_b);
            memcpy(vh_s.data(), raw_vhs, vhs_b);
            memcpy(us_i8.data(), b + vh_b + vhs_b, us_b);
        } else {
            for (size_t e = 0; e < E; ++e) {
                memcpy(&vh_i8[e * r * UG_EMBD], b + e * R * UG_EMBD, r * UG_EMBD);
                memcpy(&vh_s[e * r], raw_vhs + e * R, r * sizeof(float));
                for (int u = 0; u < UG_FF; ++u) {
                    memcpy(&us_i8[(e * UG_FF + u) * r], b + vh_b + vhs_b + (e * UG_FF + u) * R, r);
                }
            }
        }
        memcpy(us_s.data(), raw_uss, uss_b);

        if (s.int4_sketch) {
            std::vector<uint32_t> vh_q4, us_q4;
            std::vector<float> vh_s4, us_s4;
            ug_quantize_rows_int4(vh_i8.data(), vh_s.data(), E * r, UG_EMBD, vh_q4, vh_s4);
            ug_quantize_rows_int4(us_i8.data(), us_s.data(), E * UG_FF, r, us_q4, us_s4);
            CUDA_CHECK(cudaMalloc(&k.vh4[w], vh_q4.size() * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemcpy(k.vh4[w], vh_q4.data(), vh_q4.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&k.vh_s[w], vh_s4.size() * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(k.vh_s[w], vh_s4.data(), vh_s4.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&k.us4[w], us_q4.size() * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemcpy(k.us4[w], us_q4.data(), us_q4.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&k.us_s[w], us_s4.size() * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(k.us_s[w], us_s4.data(), us_s4.size() * sizeof(float), cudaMemcpyHostToDevice));
        } else {
            CUDA_CHECK(cudaMalloc(&k.vh8[w], vh_i8.size()));
            CUDA_CHECK(cudaMemcpy(k.vh8[w], vh_i8.data(), vh_i8.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&k.vh_s[w], vh_s.size() * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(k.vh_s[w], vh_s.data(), vh_s.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&k.us8[w], us_i8.size()));
            CUDA_CHECK(cudaMemcpy(k.us8[w], us_i8.data(), us_i8.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&k.us_s[w], us_s.size() * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(k.us_s[w], us_s.data(), us_s.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
    }
}

// 層 il の初回実行時：所有 GPU dev_id へスケッチを載せ、core.bin（＋余剰があれば高頻度ユニット）を
// Tier-1 VRAM（密詰め 10,576 B）へ昇格する。VRAM に入り切らない core は Tier-2 DRAM へピン留めする。
static void ug_ensure_layer_bound(ug_state & s, int il, int dev_id) {
    if (s.layer_dev[il] >= 0) {
        GGML_ASSERT(s.layer_dev[il] == dev_id && "R851: layer moved across GPUs");
        return;
    }
    ug_ensure_device_ready(s, dev_id);
    ug_load_sketch_on_dev(s, il, dev_id);
    s.layer_dev[il] = dev_id;

    ug_dev_state & d = s.devs[dev_id];
    const auto & core_keys = s.core_by_layer[il];
    const int64_t vram_avail = std::min(d.vram_per_layer_budget, d.vram_core_cap - d.vram_used);

    // 1. Tier-1 VRAM 候補を選定（core.bin 優先、空きがあれば頻度順上位 rank 0, 1, ... で埋める）
    std::vector<ug_unit_read> vram_want;
    std::vector<ug_unit_read> dram_core_want;
    std::unordered_set<uint32_t> chosen;
    chosen.reserve((size_t) std::max<int64_t>(vram_avail, (int64_t) core_keys.size()) + 16);

    for (uint32_t key : core_keys) {
        const int e = (int) ((key >> 12) & 0xFFF);
        const int u = (int) (key & 0xFFF);
        const uint32_t eu = (uint32_t) (e * UG_FF + u);
        if (!chosen.insert(eu).second) continue;
        if ((int64_t) vram_want.size() < vram_avail) {
            vram_want.push_back({ il, e, u, (int64_t) vram_want.size() });
        } else if (s.hand < s.n_slots / 2) {
            const int64_t dslot = s.hand++;
            dram_core_want.push_back({ il, e, u, dslot });
            const int64_t gkey = ((int64_t) il * UG_EXPERTS + e) * UG_FF + u;
            s.slot_key[dslot] = gkey;
            s.slot_of_h[gkey] = (int32_t) dslot;
            s.pinned[dslot] = UG_PIN_CORE;
        }
    }

    // Tier-1 VRAM にまだ余裕がある場合、全 expert から均等に頻度順上位（rank 0, 1, ...）を追加常駐する。
    if ((int64_t) vram_want.size() < vram_avail) {
        // rank_of[il][e * FF + u] -> r の逆引きを作る
        std::vector<uint16_t> order((size_t) UG_EXPERTS * UG_FF, 0);
        for (int e = 0; e < UG_EXPERTS; ++e) {
            for (int u = 0; u < UG_FF; ++u) {
                const uint16_t rk = s.rank_of[il][(size_t) e * UG_FF + u];
                order[(size_t) e * UG_FF + rk] = (uint16_t) u;
            }
        }
        for (int rk = 0; rk < UG_FF && (int64_t) vram_want.size() < vram_avail; ++rk) {
            for (int e = 0; e < UG_EXPERTS && (int64_t) vram_want.size() < vram_avail; ++e) {
                const int u = (int) order[(size_t) e * UG_FF + rk];
                const uint32_t eu = (uint32_t) (e * UG_FF + u);
                if (!chosen.insert(eu).second) continue;
                vram_want.push_back({ il, e, u, (int64_t) vram_want.size() });
            }
        }
    }

    // 2. Tier-1 VRAM 用レコードを SSD からステージング読込し、密詰め 10,576 B で GPU へ一括転送する。
    if (!vram_want.empty()) {
        const size_t n_v = vram_want.size();
        const size_t stage_bytes = n_v * (size_t) s.compact_record;
        std::vector<uint8_t> stage(stage_bytes);
        ug_read_units_to_buf(s, vram_want, stage.data(), s.compact_record, false, &s.ring, s.ring_buf);
        CUDA_CHECK(cudaSetDevice(dev_id));
        const int64_t vram_base_slot = d.vram_used;
        CUDA_CHECK(cudaMemcpy(
            d.vram_arena + vram_base_slot * s.compact_record,
            stage.data(),
            stage_bytes,
            cudaMemcpyHostToDevice
        ));
        for (const auto & w : vram_want) {
            const int64_t gkey = ((int64_t) il * UG_EXPERTS + w.e) * UG_FF + w.u;
            const int32_t vslot = (int32_t) (vram_base_slot + w.slot);
            s.slot_of_h[gkey] = UG_SLOT_VRAM_BIT | vslot;
            if (s.vram_dynamic) {
                d.vram_slot_key[vslot] = gkey;
                d.vram_pinned[vslot] = UG_PIN_CORE;
                d.vram_ref_h[vslot] = (uint8_t) s.ref_max;
            }
        }
        d.vram_used += (int64_t) n_v;
    }

    // 3. Tier-1 に入り切らなかった core.bin ユニットは Tier-2 DRAM へゼロコピー DMA で常駐させる。
    if (!dram_core_want.empty()) {
        ug_read_units_to_buf(s, dram_core_want, s.arena_h, s.slot_bytes, true, &s.ring, s.ring_buf);
    }

    if (il == 0 || il == s.n_layers - 1) {
        fprintf(
            stderr,
            "R851: layer %02d bound to dev %d (Tier-1 VRAM +%zu units, total %lld/%lld; Tier-2 core +%zu)\n",
            il, dev_id, vram_want.size(), (long long) d.vram_used, (long long) d.n_vram_slots,
            dram_core_want.size()
        );
    }
}

static int ug_meta_int_any(const std::string & text, const char * key1, const char * key2 = nullptr) {
    size_t p = text.find(std::string("\"") + key1 + "\"");
    if (p == std::string::npos && key2 != nullptr) {
        p = text.find(std::string("\"") + key2 + "\"");
    }
    GGML_ASSERT(p != std::string::npos && "R851: meta.json key missing");
    return atoi(text.c_str() + text.find(':', p) + 1);
}

static void ug_init(ug_state & s) {
    const char * pack = getenv("LLAMA_UNIT_GPU_PACK");
    const char * sketch = getenv("LLAMA_UNIT_GPU_SKETCH");
    GGML_ASSERT(pack && sketch && "R851: LLAMA_UNIT_GPU_PACK and LLAMA_UNIT_GPU_SKETCH are required");
    s.sketch_dir = sketch;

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
    s.int4_sketch = (getenv("LLAMA_UNIT_GPU_INT4_SKETCH") ? atoi(getenv("LLAMA_UNIT_GPU_INT4_SKETCH")) : UG_DEFAULT_INT4_SKETCH) != 0;
    if (const char * v = getenv("LLAMA_UNIT_GPU_IO_THREADS")) s.io_threads = atoi(v);
    if (const char * v = getenv("LLAMA_UNIT_GPU_IO_DEPTH")) s.io_depth = atoi(v);
    if (const char * v = getenv("LLAMA_UNIT_GPU_GAP")) s.gap_records = atoll(v);
    if (const char * v = getenv("LLAMA_UNIT_GPU_REF_MAX")) s.ref_max = std::max(1, std::min(UINT8_MAX, atoi(v)));
    if (const char * v = getenv("LLAMA_UNIT_GPU_VRAM_GB")) s.vram_gb_per_gpu = std::max(0.0, atof(v));
    s.vram_dynamic = (getenv("LLAMA_UNIT_GPU_VRAM_DYNAMIC") ? atoi(getenv("LLAMA_UNIT_GPU_VRAM_DYNAMIC")) : UG_DEFAULT_VRAM_DYNAMIC) != 0;
    if (const char * v = getenv("LLAMA_UNIT_GPU_VRAM_CORE_FRAC")) {
        s.vram_core_frac = std::max(0.05, std::min(0.90, atof(v)));
    }
    if (const char * v = getenv("LLAMA_UNIT_GPU_VRAM_PROMO_MAX")) {
        s.vram_promo_max = std::max(0, std::min(UG_VRAM_PROMO_CAP, atoi(v)));
    }
    if (const char * v = getenv("LLAMA_UNIT_GPU_VRAM_PROMO_MIN_REF")) {
        s.vram_promo_min_ref = std::max(0, std::min(UINT8_MAX, atoi(v)));
    }
    if (const char * v = getenv("LLAMA_UNIT_GPU_LAYERS_PER_GPU")) s.layers_per_gpu_override = std::max(0, atoi(v));

    GGML_ASSERT(s.rank > 0 && s.rank <= UG_SKETCH_FILE_RANK && s.rank % (s.int4_sketch ? 8 : 4) == 0);
    GGML_ASSERT(s.m > 0 && s.m <= UG_FF);

    CUDA_CHECK(cudaGetDeviceCount(&s.n_cuda_devs));
    GGML_ASSERT(s.n_cuda_devs > 0 && s.n_cuda_devs <= UG_MAX_DEVICES);

    const double cache_gb = getenv("LLAMA_UNIT_GPU_CACHE_GB")
        ? atof(getenv("LLAMA_UNIT_GPU_CACHE_GB"))
        : UG_DEFAULT_CACHE_GB;

    std::string meta;
    {
        FILE * f = fopen((std::string(pack) + "/meta.json").c_str(), "r");
        GGML_ASSERT(f && "R851: meta.json missing");
        char b[4096];
        const size_t n = fread(b, 1, sizeof(b) - 1, f);
        b[n] = 0;
        meta = b;
        fclose(f);
    }
    s.record = ug_meta_int_any(meta, "record");
    GGML_ASSERT(
        (s.record == UG_RECORD_FP8 || s.record == UG_RECORD_FP8_12K || s.record == UG_RECORD_8K)
        && ug_meta_int_any(meta, "h", "n_ff") == UG_FF
        && ug_meta_int_any(meta, "experts") == UG_EXPERTS
    );
    s.down_mxfp4 = (s.record == UG_RECORD_8K);
    s.compact_record = s.down_mxfp4 ? UG_RECORD_8K : UG_RECORD_FP8;
    s.slot_bytes = s.record;
    s.direct_arena_ok = ((s.record % UG_ALIGN_BYTES) == 0) && ((s.slot_bytes % UG_ALIGN_BYTES) == 0);

    for (int il = 0; il < UG_LAYERS; ++il) {
        char p[1024];
        snprintf(p, sizeof(p), "%s/hot-%02d.bin", pack, il);
        const int fd = open(p, O_RDONLY | O_DIRECT);
        if (fd < 0) break;
        s.pack_fd.push_back(fd);
        snprintf(p, sizeof(p), "%s/hot-units-%02d.u16", pack, il);
        std::vector<uint16_t> order((size_t) UG_EXPERTS * UG_FF);
        std::vector<uint16_t> rank((size_t) UG_EXPERTS * UG_FF);
        const int uf = open(p, O_RDONLY);
        GGML_ASSERT(uf >= 0 && ug_read_all(uf, order.data(), order.size() * 2, 0));
        close(uf);
        for (int e = 0; e < UG_EXPERTS; ++e) {
            for (int rk = 0; rk < UG_FF; ++rk) {
                rank[(size_t) e * UG_FF + order[(size_t) e * UG_FF + rk]] = (uint16_t) rk;
            }
        }
        s.rank_of.push_back(std::move(rank));
    }
    s.n_layers = (int) s.pack_fd.size();
    GGML_ASSERT(s.n_layers > 0);

    // io_uring マルチリング初期化（全リングで fixed files を登録してカーネル費用を削減）
    if (s.io_depth > 0 && io_uring_queue_init((unsigned) s.io_depth, &s.ring, 0) == 0) {
        s.ring_buf.resize((size_t) s.io_depth);
        for (auto & b : s.ring_buf) {
            GGML_ASSERT(posix_memalign(&b, UG_ALIGN_BYTES, UG_URING_SPAN_BYTES) == 0);
        }
        s.uring_ok = true;
        const int want_fixed = getenv("LLAMA_UNIT_GPU_URING_FIXED")
            ? atoi(getenv("LLAMA_UNIT_GPU_URING_FIXED"))
            : UG_DEFAULT_URING_FIXED;
        if (want_fixed != 0) {
            if (io_uring_register_files(&s.ring, s.pack_fd.data(), (unsigned) s.pack_fd.size()) == 0) {
                s.uring_fixed_files = true;
            }
            std::vector<struct iovec> iovs(s.ring_buf.size());
            for (size_t i = 0; i < s.ring_buf.size(); ++i) {
                iovs[i].iov_base = s.ring_buf[i];
                iovs[i].iov_len = UG_URING_SPAN_BYTES;
            }
            if (io_uring_register_buffers(&s.ring, iovs.data(), (unsigned) iovs.size()) == 0) {
                s.uring_fixed_bufs = true;
            }
        }
        if (const char * v = getenv("LLAMA_UNIT_GPU_IO_RINGS")) {
            s.io_rings = std::max(1, atoi(v));
        }
        s.xring.resize((size_t) (s.io_rings - 1));
        s.xbuf.resize((size_t) (s.io_rings - 1));
        s.xring_fixed_files.assign((size_t) (s.io_rings - 1), false);
        for (int i = 0; i + 1 < s.io_rings; ++i) {
            GGML_ASSERT(io_uring_queue_init((unsigned) s.io_depth, &s.xring[i], 0) == 0);
            s.xbuf[i].resize((size_t) s.io_depth);
            for (auto & b : s.xbuf[i]) {
                GGML_ASSERT(posix_memalign(&b, UG_ALIGN_BYTES, UG_URING_SPAN_BYTES) == 0);
            }
            if (want_fixed != 0
                && io_uring_register_files(&s.xring[i], s.pack_fd.data(), (unsigned) s.pack_fd.size()) == 0) {
                s.xring_fixed_files[i] = true;
            }
            auto * w = new ug_state::xring_worker();
            s.xworkers.push_back(w);
            std::thread([w]() {
                for (;;) {
                    std::function<long long()> job;
                    {
                        std::unique_lock<std::mutex> lk(w->mu);
                        w->cv.wait(lk, [w] { return w->has_job; });
                        job = std::move(w->fn);
                        w->has_job = false;
                    }
                    const long long r = job();
                    {
                        std::lock_guard<std::mutex> lk(w->mu);
                        w->res = r;
                        w->done = true;
                    }
                    w->cv.notify_one();
                }
            }).detach();
        }
    }

    // Tier-2 Pinned Host DRAM アリーナ確保：
    // 2 MB 巨大ページ + 並列事前ゼロ埋め（COW 防止）+ cudaHostRegister(Mapped | Portable)。
    s.n_slots = (int64_t) (cache_gb * UG_BYTES_PER_GB / (double) s.slot_bytes);
    const size_t arena_bytes = (size_t) s.n_slots * (size_t) s.slot_bytes;
    const auto t_arena0 = std::chrono::steady_clock::now();
    void * a = mmap(nullptr, arena_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    GGML_ASSERT(a != MAP_FAILED && "R851: Tier-2 DRAM mmap failed");
    madvise(a, arena_bytes, MADV_HUGEPAGE);
    {
        // 8 スレッド並列で物理ページを確定し、起動時間を 1 秒未満に抑える。
        std::vector<std::thread> pf_pool;
        const size_t chunk = (arena_bytes + UG_PREFAULT_THREADS - 1) / UG_PREFAULT_THREADS;
        for (int t = 0; t < UG_PREFAULT_THREADS; ++t) {
            const size_t b = std::min(arena_bytes, (size_t) t * chunk);
            const size_t e = std::min(arena_bytes, (size_t) (t + 1) * chunk);
            if (b < e) {
                pf_pool.emplace_back([a, b, e] { memset((uint8_t *) a + b, 0, e - b); });
            }
        }
        for (auto & th : pf_pool) th.join();
    }
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaHostRegister(a, arena_bytes, cudaHostRegisterMapped | cudaHostRegisterPortable));
    void * a_dev = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&a_dev, a, 0));
    s.arena_h = (uint8_t *) a;
    s.arena_d = (uint8_t *) a_dev;
    const double arena_dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_arena0).count();

    // slot_of / ref はゼロコピー Mapped Host（GPU<->CPU 間の UVM ページフォールトを完全排除）
    const size_t table = (size_t) s.n_layers * UG_EXPERTS * UG_FF;
    CUDA_CHECK(cudaHostAlloc(&s.slot_of_h, table * sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable));
    CUDA_CHECK(cudaHostGetDevicePointer(&s.slot_of_d, s.slot_of_h, 0));
    std::fill(s.slot_of_h, s.slot_of_h + table, -1);

    CUDA_CHECK(cudaHostAlloc(&s.ref_h, (size_t) s.n_slots, cudaHostAllocMapped | cudaHostAllocPortable));
    CUDA_CHECK(cudaHostGetDevicePointer(&s.ref_d, s.ref_h, 0));
    memset(s.ref_h, 0, (size_t) s.n_slots);

    s.slot_key.assign((size_t) s.n_slots, -1);
    s.pinned.assign((size_t) s.n_slots, 0);

    // core.bin を層別に振り分け（実際の読込は各層の所有 GPU 確定時に Tier-1/Tier-2 へ直接配置）
    s.core_by_layer.resize((size_t) s.n_layers);
    size_t core_total = 0;
    if (const char * core = getenv("LLAMA_UNIT_GPU_CORE")) {
        const int cf = open(core, O_RDONLY);
        GGML_ASSERT(cf >= 0 && "R851: core.bin open failed");
        const off_t n = lseek(cf, 0, SEEK_END);
        std::vector<uint32_t> keys((size_t) (n / 4));
        GGML_ASSERT(ug_read_all(cf, keys.data(), (size_t) n, 0));
        close(cf);
        for (uint32_t key : keys) {
            const int il = (int) (key >> 24);
            if (il >= 0 && il < s.n_layers) {
                s.core_by_layer[il].push_back(key);
                ++core_total;
            }
        }
    }

    fprintf(
        stderr,
        "R851: %d layers across %d GPU(s), Tier-2 DRAM %.1f GB (%lld slots of %lld B, pin %.1fs, direct_dma=%d), "
        "Tier-1 target %.1f GB/GPU (compact %lld B), core %zu units, M %d (demand %d, w_demand=%d min=%d), "
        "sketch rank %d (%s, dp4a=%d), io_uring depth %d x %d rings (fixed_f=%d fixed_b=%d)\n",
        s.n_layers, s.n_cuda_devs,
        (double) arena_bytes / UG_BYTES_PER_GB, (long long) s.n_slots, (long long) s.slot_bytes,
        arena_dt, (int) s.direct_arena_ok,
        s.vram_gb_per_gpu, (long long) s.compact_record, core_total,
        s.m, s.m_demand, (int) s.w_demand, s.m_min,
        s.rank, s.int4_sketch ? "int4" : "int8", (int) s.proj_dp4a,
        s.io_depth, s.io_rings, (int) s.uring_fixed_files, (int) s.uring_fixed_bufs
    );
    s.ok = true;
}

template <class T>
static void ug_grow_dev(T *& p, size_t & cap, size_t n) {
    if (n > cap) {
        if (p) CUDA_CHECK(cudaFree(p));
        CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
        cap = n;
    }
}

static void ug_grow_mapped_miss(ug_dev_state & d, size_t n_jobs) {
    if (n_jobs <= d.cap_miss_buf) return;
    auto realloc_pair = [](int32_t *& h, int32_t *& dev, size_t n) {
        if (h) CUDA_CHECK(cudaFreeHost(h));
        CUDA_CHECK(cudaHostAlloc(&h, n * sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable));
        CUDA_CHECK(cudaHostGetDevicePointer(&dev, h, 0));
    };
    realloc_pair(d.miss_h, d.miss_d, n_jobs);
    realloc_pair(d.miss_e_h, d.miss_e_d, n_jobs);
    realloc_pair(d.miss_u_h, d.miss_u_d, n_jobs);
    realloc_pair(d.miss_slot_h, d.miss_slot_d, n_jobs);
    d.cap_miss_buf = n_jobs;
}

// CPU 側 miss 処理：GCLOCK で Tier-2 DRAM スロットを確保し、ゼロコピー DMA で読込・slot_of 公開。
static int ug_process_misses_cpu(ug_state & s, int dev_id, int il, int T, int m, int n_pairs) {
    ug_dev_state & d = s.devs[dev_id];
    const int n_miss = *d.n_miss_h;
    s.skipped += (long long) (*d.n_skip_h);
    s.vram_hits += (long long) (*d.n_vram_hit_h);
    d.pending_promo_count = 0;
    d.pending_promo_keys.clear();

    if (n_miss > 0) {
        const auto ta = std::chrono::steady_clock::now();
        std::vector<ug_unit_read> want;
        want.reserve((size_t) n_miss);

        bool all_distinct = (T == 1 && n_pairs <= UG_MAX_FAST_PAIRS);
        if (all_distinct) {
            int32_t pair_e[UG_MAX_FAST_PAIRS];
            for (int p = 0; p < n_pairs; ++p) pair_e[p] = -1;
            for (int i = 0; i < n_miss; ++i) {
                const int p = d.miss_h[i] / m;
                const int e = d.miss_e_h[i];
                if (pair_e[p] == -1) {
                    for (int q = 0; q < n_pairs; ++q) {
                        if (q != p && pair_e[q] == e) {
                            all_distinct = false;
                            break;
                        }
                    }
                    if (!all_distinct) break;
                    pair_e[p] = e;
                }
            }
        }

        if (all_distinct) {
            for (int i = 0; i < n_miss; ++i) {
                const int e = d.miss_e_h[i];
                const int u = d.miss_u_h[i];
                const int64_t key = ((int64_t) il * UG_EXPERTS + e) * UG_FF + u;
                const int64_t slot = ug_take_slot(s);
                s.slot_key[slot] = key;
                s.ref_h[slot] = 1;
                want.push_back({ il, e, u, slot });
                d.miss_slot_h[i] = (int32_t) slot;
            }
        } else {
            std::unordered_map<int64_t, int64_t> assigned;
            assigned.reserve((size_t) n_miss);
            for (int i = 0; i < n_miss; ++i) {
                const int e = d.miss_e_h[i];
                const int u = d.miss_u_h[i];
                const int64_t key = ((int64_t) il * UG_EXPERTS + e) * UG_FF + u;
                auto it = assigned.find(key);
                int64_t slot = 0;
                const int32_t cur = s.slot_of_h[key];
                if (it == assigned.end() && cur >= 0 && (cur & UG_SLOT_VRAM_BIT) == 0) {
                    slot = cur;
                    s.ref_h[slot] = std::max<uint8_t>(s.ref_h[slot], 1);
                    assigned.emplace(key, slot);
                } else if (it == assigned.end()) {
                    slot = ug_take_slot(s);
                    s.slot_key[slot] = key;
                    s.ref_h[slot] = 1;
                    assigned.emplace(key, slot);
                    want.push_back({ il, e, u, slot });
                } else {
                    slot = it->second;
                }
                d.miss_slot_h[i] = (int32_t) slot;
            }
        }

        const auto tb = std::chrono::steady_clock::now();
        ug_read_units_to_buf(s, want, s.arena_h, s.slot_bytes, true, &s.ring, s.ring_buf);
        s.assign_s += std::chrono::duration<double>(tb - ta).count();
        s.read_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tb).count();
        for (const auto & w : want) {
            s.slot_of_h[((int64_t) w.il * UG_EXPERTS + w.e) * UG_FF + w.u] = (int32_t) w.slot;
        }
        s.misses += (long long) want.size();
    }

    // R851b: Tier-2 DRAM ヒットのうち熱いユニットを Tier-1 VRAM 昇格ステージングへ集約（RAM->RAM コピー）。
    // 実際の H2D 転送と slot_of 公開は END 側の計算ストリーム st 上で行い、Pass 0 読取との競合を完全に防ぐ。
    if (s.vram_dynamic && d.n_vram_slots > 0 && s.vram_promo_max > 0) {
        const int raw_n = *d.n_promo_h;
        const int n_cand = std::min(raw_n, s.vram_promo_max);
        if (n_cand > 0) {
            std::unordered_set<int64_t> seen_keys;
            seen_keys.reserve((size_t) n_cand * 2);
            for (int i = 0; i < n_cand; ++i) {
                const int e = d.promo_e_h[i];
                const int u = d.promo_u_h[i];
                const int32_t dslot = d.promo_dslot_h[i];
                if (dslot < 0 || dslot >= s.n_slots) continue;
                const int64_t key = ((int64_t) il * UG_EXPERTS + e) * UG_FF + u;
                if (!seen_keys.insert(key).second) continue;
                const int32_t cur = s.slot_of_h[key];
                if (cur >= 0 && (cur & UG_SLOT_VRAM_BIT) != 0) continue;
                if (s.slot_key[dslot] != key) continue;
                const int64_t vslot = ug_take_vram_slot(s, d);
                d.vram_slot_key[vslot] = key;
                d.vram_backing_dslot[vslot] = dslot;
                d.vram_ref_h[vslot] = (uint8_t) s.ref_max;
                const int out_idx = d.pending_promo_count++;
                memcpy(
                    d.promo_stage_h + (int64_t) out_idx * s.compact_record,
                    s.arena_h + (int64_t) dslot * s.slot_bytes,
                    (size_t) s.compact_record
                );
                d.promo_vslots_h[out_idx] = (int32_t) vslot;
                d.pending_promo_keys.push_back(key);
            }
            s.vram_promos += (long long) d.pending_promo_count;
        }
    }
    return n_miss;
}

// R851b: ステージング済み昇格ユニットを 1 回の非同期 H2D + 1 回のスキャッタカーネルで Tier-1 VRAM へ反映する。
// 同期不変条件：
//   - 同一計算ストリーム st 上で Pass 0 の後に投入するため、Pass 0 読取と競合しない。
//   - 次層の BG スレッドは次層の ev_lookup（st 上で本転送より後）を待つため、
//     d.promo_stage_h が上書きされる時点で本 cudaMemcpyAsync は必ず完了している。
static void ug_flush_vram_promos(ug_state & s, ug_dev_state & d, cudaStream_t st) {
    const int n_prom = d.pending_promo_count;
    if (n_prom <= 0) return;
    CUDA_CHECK(cudaMemcpyAsync(
        d.promo_stage_d, d.promo_stage_h,
        (size_t) n_prom * (size_t) s.compact_record,
        cudaMemcpyHostToDevice, st
    ));
    CUDA_CHECK(cudaMemcpyAsync(
        d.promo_vslots_d, d.promo_vslots_h,
        (size_t) n_prom * sizeof(int32_t),
        cudaMemcpyHostToDevice, st
    ));
    ug_scatter_vram_promo<<<n_prom, UG_SCATTER_PROMO_THREADS, 0, st>>>(
        d.promo_stage_d, d.promo_vslots_d, n_prom, s.compact_record, d.vram_arena
    );
    for (int i = 0; i < n_prom; ++i) {
        s.slot_of_h[d.pending_promo_keys[i]] = UG_SLOT_VRAM_BIT | d.promo_vslots_h[i];
    }
    d.pending_promo_count = 0;
}

static void ug_bg_io_loop(ug_state * sp) {
    ug_state & s = *sp;
    for (;;) {
        ug_state::bg_io_req req;
        {
            std::unique_lock<std::mutex> lk(s.mu_bg);
            s.cv_bg.wait(lk, [&] { return s.bg_state == UG_BG_PENDING; });
            req = s.bg_req;
        }
        CUDA_CHECK(cudaSetDevice(req.dev_id));
        const auto t0 = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaEventSynchronize(s.devs[req.dev_id].ev_lookup));
        const auto t1 = std::chrono::steady_clock::now();
        const int n_miss = ug_process_misses_cpu(s, req.dev_id, req.il, req.T, req.m, req.n_pairs);
        const auto t2 = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lk(s.mu_bg);
            s.bg_n_miss = n_miss;
            s.bg_wait_s = std::chrono::duration<double>(t1 - t0).count();
            s.bg_io_s = std::chrono::duration<double>(t2 - t1).count();
            s.bg_state = UG_BG_DONE;
        }
        s.cv_bg.notify_one();
    }
}

static void ug_launch_down(ug_state & s, ug_dev_state & d, cudaStream_t st, int n_pairs, int m, void * dst_data) {
    if (s.down_mxfp4) {
        ug_down_mxfp4_3tier<<<dim3(n_pairs, UG_NBLK / UG_DOWN_FP4_BLOCKS_PER_CTA, UG_DOWN_SPLIT), UG_DOWN_FP4_THREADS, 0, st>>>(
            d.vram_arena, s.compact_record, s.arena_d, s.slot_bytes, m, d.job_slot, d.act, (float *) dst_data
        );
    } else {
        ug_down_fp8_lut_3tier<<<dim3(n_pairs, UG_EMBD / (UG_DOWN_THREADS * UG_DOWN_PER_THREAD), UG_DOWN_SPLIT), UG_DOWN_THREADS, 0, st>>>(
            d.vram_arena, s.compact_record, s.arena_d, s.slot_bytes, m, d.job_slot, d.act, (float *) dst_data
        );
    }
}

static void ug_launch_pass1(
    ug_state & s, ug_dev_state & d, cudaStream_t st,
    int k, int m, int n_pairs, int n_jobs, int n_miss, float limit, void * dst_data
) {
    ug_gate_up_miss<<<(n_miss + UG_GU_WARPS - 1) / UG_GU_WARPS, UG_GU_WARPS * UG_WARP, 0, st>>>(
        s.arena_d, s.slot_bytes, d.xq, d.xdq, k, m,
        d.miss_d, d.miss_slot_d, n_miss, limit, d.act_miss
    );
    CUDA_CHECK(cudaMemsetAsync(d.job_slot, UG_MEMSET_MINUS_ONE, (size_t) n_jobs * sizeof(int32_t), st));
    ug_scatter_miss<<<(n_miss + UG_LOOKUP_THREADS - 1) / UG_LOOKUP_THREADS, UG_LOOKUP_THREADS, 0, st>>>(
        d.miss_d, d.miss_slot_d, d.act_miss, n_miss, d.job_slot, d.act
    );
    ug_launch_down(s, d, st, n_pairs, m, dst_data);
}

static void ug_report_stats(ug_state & s, int n_jobs, double wait_dt, double io_dt) {
    ++s.calls;
    s.jobs += n_jobs;
    s.wait_s += wait_dt;
    s.io_s += io_dt;
    static const long long report_every = getenv("LLAMA_UNIT_GPU_REPORT")
        ? atoll(getenv("LLAMA_UNIT_GPU_REPORT"))
        : UG_REPORT_EVERY;
    if (s.calls % report_every == 0) {
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - s.t_start).count();
        const double total_hit = 1.0 - (double) (s.misses + s.skipped) / (double) std::max<long long>(1, s.jobs);
        const double vram_hit = (double) s.vram_hits / (double) std::max<long long>(1, s.jobs);
        fprintf(
            stderr,
            "R851: calls %lld, units %lld, vram_hit %.3f (promo %lld), total_hit %.3f, ssd_read %lld (skipped %lld), "
            "io_ops %lld, GPU wait %.2fs, I/O %.2fs (assign %.2f, read %.2f, clock %lld), wall %.2fs\n",
            s.calls, s.jobs, vram_hit, s.vram_promos, total_hit, s.misses, s.skipped,
            s.reads, s.wait_s, s.io_s, s.assign_s, s.read_s, s.clock_steps, wall
        );
    }
}

void ggml_cuda_unit_moe(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ug_state & s = ug();
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    if (!s.ok) ug_init(s);

    const int dev_id = ctx.device;
    const int il = ggml_get_op_params_i32(dst, 0);
    float limit = 0.0f;
    memcpy(&limit, (const int32_t *) dst->op_params + 1, sizeof(float));
    const int phase = ggml_get_op_params_i32(dst, 2);
    cudaStream_t st = ctx.stream();

    ug_ensure_layer_bound(s, il, dev_id);
    ug_dev_state & d = s.devs[dev_id];

    // phase=2（END）：バックグラウンド I/O の完了を待ち、Pass 0 出力へ Pass 1 を合流する。
    if (phase == UG_PHASE_END) {
        ug_state::bg_io_req req;
        int n_miss = 0;
        double wait_dt = 0.0;
        double io_dt = 0.0;
        {
            std::unique_lock<std::mutex> lk(s.mu_bg);
            s.cv_bg.wait(lk, [&] { return s.bg_state == UG_BG_DONE; });
            req = s.bg_req;
            n_miss = s.bg_n_miss;
            wait_dt = s.bg_wait_s;
            io_dt = s.bg_io_s;
            s.bg_state = UG_BG_IDLE;
        }
        GGML_ASSERT(req.il == il && req.dev_id == dev_id && "R851: unit_moe phase=2 mismatch");
        const ggml_tensor * begin_out = dst->src[0];
        GGML_ASSERT(begin_out != nullptr && ggml_nbytes(begin_out) == ggml_nbytes(dst));
        if (dst->data != begin_out->data) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, begin_out->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, st));
        }
        if (n_miss > 0) {
            ug_launch_pass1(s, d, st, req.k, req.m, req.n_pairs, req.n_jobs, n_miss, req.limit, dst->data);
        }
        ug_flush_vram_promos(s, d, st);
        CUDA_CHECK(cudaGetLastError());
        ug_report_stats(s, req.n_jobs, wait_dt, io_dt);
        return;
    }

    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * ids = dst->src[1];
    GGML_ASSERT(il < s.n_layers && x->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 && x->ne[0] == UG_EMBD);
    const int k = (int) ids->ne[0];
    const int T = (int) ids->ne[1];
    const int n_pairs = k * T;
    const int m = s.m;
    const int n_jobs = n_pairs * m;

    // デバイス別スクラッチ確保
    ug_grow_dev(d.xq, d.cap_xq, (size_t) T * UG_EMBD);
    ug_grow_dev(d.xdq, d.cap_xd, (size_t) T * UG_NBLK);
    ug_grow_dev(d.h, d.cap_h, (size_t) n_pairs * 2 * (size_t) s.rank);
    ug_grow_dev(d.score, d.cap_sc, (size_t) n_pairs * UG_FF);
    ug_grow_dev(d.units, d.cap_u, (size_t) n_jobs);
    ug_grow_dev(d.job_slot, d.cap_j, (size_t) n_jobs);
    ug_grow_dev(d.act, d.cap_a, (size_t) n_jobs);
    ug_grow_dev(d.act_miss, d.cap_am, (size_t) n_jobs);
    ug_grow_dev(d.pair_demand, d.cap_pd, (size_t) n_pairs);
    ug_grow_mapped_miss(d, (size_t) n_jobs);

    const float * xd = (const float *) x->data;
    const int32_t * idd = (const int32_t *) ids->data;
    const ug_sketch & sk = s.sk[il];

    const int eff_m_demand = (T == 1 || s.m_demand_prefill) ? s.m_demand : m;
    const ggml_tensor * w_tensor = dst->src[2];
    const float * wd = (w_tensor != nullptr && w_tensor->type == GGML_TYPE_F32)
        ? (const float *) w_tensor->data
        : nullptr;
    const bool use_weighted = s.w_demand && (T == 1 || s.m_demand_prefill) && wd != nullptr && eff_m_demand < m;

    ug_calc_pair_demand<<<T, UG_WARP, 0, st>>>(wd, k, T, m, eff_m_demand, s.m_min, use_weighted, d.pair_demand);
    ug_quantize_x<<<T, UG_NBLK, 0, st>>>(xd, d.xq, d.xdq);

    if (sk.is_int4) {
        ug_project_int4_dp4a<<<dim3(n_pairs, 2, s.rank), UG_WARP, 0, st>>>(
            sk.vh4[0], sk.vh4[1], sk.vh_s[0], sk.vh_s[1], s.rank, d.xq, d.xdq, idd, k, d.h
        );
        ug_score_int4<<<dim3(n_pairs, (UG_FF + UG_SCORE_THREADS - 1) / UG_SCORE_THREADS), UG_SCORE_THREADS, 0, st>>>(
            sk.us4[0], sk.us4[1], sk.us_s[0], sk.us_s[1], s.rank, d.h, idd, d.score
        );
    } else {
        if (s.proj_dp4a) {
            ug_project_int8_dp4a<<<dim3(n_pairs, 2, s.rank), UG_WARP, 0, st>>>(
                sk.vh8[0], sk.vh8[1], sk.vh_s[0], sk.vh_s[1], s.rank, d.xq, d.xdq, idd, k, d.h
            );
        } else {
            ug_project_int8<<<dim3(n_pairs, 2, s.rank), UG_WARP, 0, st>>>(
                sk.vh8[0], sk.vh8[1], sk.vh_s[0], sk.vh_s[1], s.rank, xd, idd, k, d.h
            );
        }
        ug_score_int8<<<dim3(n_pairs, (UG_FF + UG_SCORE_THREADS - 1) / UG_SCORE_THREADS), UG_SCORE_THREADS, 0, st>>>(
            sk.us8[0], sk.us8[1], sk.us_s[0], sk.us_s[1], s.rank, d.h, idd, d.score
        );
    }

    ug_topk<<<n_pairs, UG_SCORE_THREADS, 0, st>>>(d.score, idd, m, d.pair_demand, d.units);
    CUDA_CHECK(cudaMemsetAsync(d.n_miss_d, 0, sizeof(int32_t), st));
    CUDA_CHECK(cudaMemsetAsync(d.n_skip_d, 0, sizeof(int32_t), st));
    CUDA_CHECK(cudaMemsetAsync(d.n_vram_hit_d, 0, sizeof(int32_t), st));
    const bool do_promo = s.vram_dynamic && d.n_vram_slots > 0 && s.vram_promo_max > 0;
    if (do_promo) {
        CUDA_CHECK(cudaMemsetAsync(d.n_promo_d, 0, sizeof(int32_t), st));
    }
    ug_lookup_3tier<<<(n_jobs + UG_LOOKUP_THREADS - 1) / UG_LOOKUP_THREADS, UG_LOOKUP_THREADS, 0, st>>>(
        s.slot_of_d, il, idd, m, d.pair_demand, n_jobs, d.units,
        d.job_slot, s.ref_d, do_promo ? d.vram_ref_d : nullptr, s.ref_max,
        d.miss_d, d.miss_e_d, d.miss_u_d, d.n_miss_d, d.n_skip_d, d.n_vram_hit_d,
        do_promo ? s.vram_promo_max : 0, s.vram_promo_min_ref,
        do_promo ? d.promo_e_d : nullptr, do_promo ? d.promo_u_d : nullptr,
        do_promo ? d.promo_dslot_d : nullptr, do_promo ? d.n_promo_d : nullptr
    );
    CUDA_CHECK(cudaEventRecord(d.ev_lookup, st));

    // Pass 0：Tier-1 VRAM（936 GB/s）＋ Tier-2 DRAM（24 GB/s）ヒット分を即時計算
    ug_gate_up_3tier<<<(n_jobs + UG_GU_WARPS - 1) / UG_GU_WARPS, UG_GU_WARPS * UG_WARP, 0, st>>>(
        d.vram_arena, s.compact_record, s.arena_d, s.slot_bytes,
        d.xq, d.xdq, k, m, d.job_slot, n_jobs, limit, d.act
    );
    CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), st));
    ug_launch_down(s, d, st, n_pairs, m, dst->data);

    // phase=1（BEGIN）：BG I/O ワーカーをキックして即リターン（裏で ffn_shexp と並列実行）
    if (phase == UG_PHASE_BEGIN) {
        if (!s.bg_started) {
            std::thread(ug_bg_io_loop, &s).detach();
            s.bg_started = true;
        }
        {
            std::lock_guard<std::mutex> lk(s.mu_bg);
            GGML_ASSERT(s.bg_state == UG_BG_IDLE && "R851: nested unit_moe begin without end");
            s.bg_req = { dev_id, il, T, k, m, n_pairs, n_jobs, limit };
            s.bg_state = UG_BG_PENDING;
        }
        s.cv_bg.notify_one();
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // phase=0（ONESHOT）
    const auto t0 = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaEventSynchronize(d.ev_lookup));
    const auto t1 = std::chrono::steady_clock::now();
    const int n_miss = ug_process_misses_cpu(s, dev_id, il, T, m, n_pairs);
    if (n_miss > 0) {
        ug_launch_pass1(s, d, st, k, m, n_pairs, n_jobs, n_miss, limit, dst->data);
    }
    ug_flush_vram_promos(s, d, st);
    const auto t2 = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaGetLastError());
    ug_report_stats(
        s, n_jobs,
        std::chrono::duration<double>(t1 - t0).count(),
        std::chrono::duration<double>(t2 - t1).count()
    );
}
