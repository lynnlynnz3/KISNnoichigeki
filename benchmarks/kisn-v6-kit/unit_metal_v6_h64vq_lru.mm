// ============================================================================
// KISNnoichigeki V6.1 — Apple Silicon Metal H64-VQ (1.5b / 2.0b) + CLOCK-LRU Engine
// ============================================================================
// 責務 (Responsibility):
//   - Apple Silicon (M1/M2/M3/M4 Pro/Max/Ultra) の統合メモリ (MTLResourceStorageModeShared)
//     上で、CUDA 版 `unit_gpu_v6_h64vq_lru.cu` と完全バイナリ互換の `KISNH64V` パック
//     (DeepSeek-V4.1 552B mode=15/20, LingSante-3.1-flash 560B mode=20 等) を
//     ゼロコピー実行する Metal H64-VQ + Expert-On-Demand CLOCK-LRU エンジンを提供する。
//   - `ggml-metal` 内へリンクされた場合は `ggml_metal_unit_moe()` を公開し、
//     `GGML_OP_UNIT_MOE` グラフノードから全モデル E2E 推論（prefill T>=1 & decode T=1）を駆動する。
//   - `-DKISN_V6_METAL_STANDALONE_TEST` 定義時は単体バイナリとして CPU 厳密参照比較・
//     CLOCK-LRU 強制退去 bit-exact 再読込テスト・実機 Metal GPU / F_NOCACHE NVMe 計測を実行する。
//
// 所有権と同期 (Ownership & Synchronization):
//   - `MetalExpertPool` の各スロットは計算中の退去を防ぐため `pinned[sl] = 1` で保護する。
//   - `ggml_metal_unit_moe()` は直前チャンクの `last_cb` 完了後に旧ピンを解放してから
//     CLOCK-LRU 退去と `pread` / TCP 受信を行うため、GPU 読取中の上書き競合が発生しない。
//   - 最終チャンクは `ggml-metal` と同一の直列 `MTLCommandQueue` へ非同期コミットして返るため、
//     次層の Attention / SharedExpert と GPU 上で切れ目なく連続実行される。
//
// ここでは扱わないこと (Out of Scope):
//   - オフライン H64-VQ パック変換（`convert_h64vq_v6.py` の責務）。
//   - 投機検証ループや HTTP サーバ層（`llama-server` / `kisn_v6_self_crossword.cpp` の責務）。
// ============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#ifndef KISN_V6_METAL_STANDALONE_TEST
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml-metal-device.h"
#endif

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace kisn_v6_metal {

// ---- 名前付き定数（単位付き）: CUDA 版 unit_gpu_v6_h64vq_lru.cu と完全一致 ----
static constexpr int kMaxLayersSupported = 128;
static constexpr int kMaxExpertsSupported = 1024;
static constexpr int kHadamardBlockSize = 64;
static constexpr int kVecDim = 4;
static constexpr int kSimdWidth = 32;
static constexpr int kSimdGroupsPerTg = 8;
static constexpr int kThreadsPerTg = kSimdWidth * kSimdGroupsPerTg;  // 256 threads
static constexpr int kRowsPerSimd = 2;

static constexpr uint32_t kMode1p50Bit = 15;
static constexpr uint32_t kMode2p00Bit = 20;
static constexpr char kExpectedMagic[8] = {'K', 'I', 'S', 'N', 'H', '6', '4', 'V'};
static constexpr uint32_t kOpMetaFlag = 0x10000u;
static constexpr uint32_t kOpExpertFlag = 0x20000u;

static constexpr int kMaxChunkTokens = 32;
static constexpr int kMaxTopK = 16;
static constexpr int kMaxChunkPairs = kMaxChunkTokens * kMaxTopK;
static constexpr int kMetalFetchThreads = 8;
static constexpr int kTcpSockBufBytes = 16 * 1024 * 1024;
static constexpr double kDefaultMetalRamBudgetGib = 24.0;
static constexpr float kFiniteClampFallback = 1.0e30f;  // MTLMathModeFast での INF clamp 異常を防止
static constexpr int kPhaseEnd = 2;

#ifdef KISN_V6_METAL_STANDALONE_TEST
static constexpr int kBenchWarmupIters = 10;
static constexpr int kBenchMeasureIters = 50;
static constexpr double kMinRefCosine = 0.9999;
#endif

static inline size_t align64(size_t n) { return (n + 63u) & ~63u; }

struct __attribute__((packed)) PackHeader {
    char magic[8];
    uint32_t version;
    uint32_t layer_idx;
    uint32_t mode;
    uint32_t n_experts;
    uint32_t n_ff;
    uint32_t n_embd;
    uint32_t group_size;
    uint64_t meta_bytes;
    uint64_t payload_bytes;
    uint8_t reserved[12];
};
static_assert(sizeof(PackHeader) == 64, "PackHeader must be 64 bytes");

// Metal カーネルへ渡す定数パラメータ（ホスト・GPU 共有 ABI）
struct KernelParams {
    int32_t n_experts;
    int32_t top_k;
    int32_t n_rows;
    int32_t n_cols;
    int32_t group_size;
    int32_t fused_gate_up;
    float clamp_limit;
    uint32_t pad0;
    uint64_t exp_bytes;
    uint64_t g_off0;     // mode20: gate/down codes, mode15: gate/down lo4
    uint64_t g_off1;     // mode20: unused,           mode15: gate/down hi2
    uint64_t g_sc_off;   // gate/down scales
    uint64_t u_off0;     // up codes or up lo4
    uint64_t u_off1;     // up hi2 (mode15)
    uint64_t u_sc_off;   // up scales
};

struct H64Params {
    int32_t dim;
    int32_t n_rows;
};

struct ExpertLayout20 {
    size_t gate_c_off = 0, gate_sc_off = 0;
    size_t up_c_off = 0, up_sc_off = 0;
    size_t down_c_off = 0, down_sc_off = 0;
    size_t exp_bytes = 0;
};

struct ExpertLayout15 {
    size_t gate_lo_off = 0, gate_hi_off = 0, gate_sc_off = 0;
    size_t up_lo_off = 0, up_hi_off = 0, up_sc_off = 0;
    size_t down_lo_off = 0, down_hi_off = 0, down_sc_off = 0;
    size_t exp_bytes = 0;
};

static ExpertLayout20 compute_layout20(int n_ff, int n_embd, int group_size) {
    ExpertLayout20 l{};
    const size_t gu_c = static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd / 4);
    const size_t gu_s = static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd / group_size) * 2u;
    const size_t dn_c = static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff / 4);
    const size_t dn_s = static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff / group_size) * 2u;
    size_t off = 0;
    l.gate_c_off = off;  off += gu_c;
    l.gate_sc_off = off; off += gu_s;
    l.up_c_off = off;    off += gu_c;
    l.up_sc_off = off;   off += gu_s;
    l.down_c_off = off;  off += dn_c;
    l.down_sc_off = off; off += dn_s;
    l.exp_bytes = off;
    return l;
}

static ExpertLayout15 compute_layout15(int n_ff, int n_embd, int group_size) {
    ExpertLayout15 l{};
    const size_t gu_lo = static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd / 8);
    const size_t gu_hi = static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd / 32) * 2u;
    const size_t gu_s  = static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd / group_size) * 2u;
    const size_t dn_lo = static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff / 8);
    const size_t dn_hi = static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff / 32) * 2u;
    const size_t dn_s  = static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff / group_size) * 2u;
    size_t off = 0;
    l.gate_lo_off = off; off += gu_lo;
    l.gate_hi_off = off; off += gu_hi;
    l.gate_sc_off = off; off += gu_s;
    l.up_lo_off = off;   off += gu_lo;
    l.up_hi_off = off;   off += gu_hi;
    l.up_sc_off = off;   off += gu_s;
    l.down_lo_off = off; off += dn_lo;
    l.down_hi_off = off; off += dn_hi;
    l.down_sc_off = off; off += dn_s;
    l.exp_bytes = off;
    return l;
}

// ============================================================================
// 埋め込み Metal Shading Language (MSL) カーネルソース
// ============================================================================
static const char* kMetalKernelSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct KernelParams {
    int n_experts;
    int top_k;
    int n_rows;
    int n_cols;
    int group_size;
    int fused_gate_up;
    float clamp_limit;
    uint pad0;
    ulong exp_bytes;
    ulong g_off0;
    ulong g_off1;
    ulong g_sc_off;
    ulong u_off0;
    ulong u_off1;
    ulong u_sc_off;
};

struct H64Params {
    int dim;
    int n_rows;
};

// 64 要素 Walsh-Hadamard 変換 (32-lane SIMDgroup バタフライ + signs 乗算)
kernel void kernel_h64_f32_to_f16(
    device const float* x_in   [[buffer(0)]],
    device const char*  signs  [[buffer(1)]],
    device half*        x_out  [[buffer(2)]],
    constant H64Params& p      [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  lane                 [[thread_index_in_simdgroup]]) {
    const int blk = int(tgid.x);
    const int row = int(tgid.y);
    if (row >= p.n_rows) return;
    const int base = row * p.dim + blk * 64;
    const int sbase = blk * 64;
    float a = x_in[base + int(lane)] * float(signs[sbase + int(lane)]);
    float b = x_in[base + int(lane) + 32] * float(signs[sbase + int(lane) + 32]);
    float t0 = a + b;
    float t1 = a - b;
    a = t0;
    b = t1;
    for (ushort d = 16; d >= 1; d >>= 1) {
        float oa = simd_shuffle_xor(a, d);
        float ob = simd_shuffle_xor(b, d);
        float s = ((lane & d) != 0) ? -1.0f : 1.0f;
        a = oa + s * a;
        b = ob + s * b;
    }
    x_out[base + int(lane)] = half(a * 0.125f);
    x_out[base + int(lane) + 32] = half(b * 0.125f);
}

kernel void kernel_h64_f16_to_f16(
    device const half*  x_in   [[buffer(0)]],
    device const char*  signs  [[buffer(1)]],
    device half*        x_out  [[buffer(2)]],
    constant H64Params& p      [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  lane                 [[thread_index_in_simdgroup]]) {
    const int blk = int(tgid.x);
    const int row = int(tgid.y);
    if (row >= p.n_rows) return;
    const int base = row * p.dim + blk * 64;
    const int sbase = blk * 64;
    float a = float(x_in[base + int(lane)]) * float(signs[sbase + int(lane)]);
    float b = float(x_in[base + int(lane) + 32]) * float(signs[sbase + int(lane) + 32]);
    float t0 = a + b;
    float t1 = a - b;
    a = t0;
    b = t1;
    for (ushort d = 16; d >= 1; d >>= 1) {
        float oa = simd_shuffle_xor(a, d);
        float ob = simd_shuffle_xor(b, d);
        float s = ((lane & d) != 0) ? -1.0f : 1.0f;
        a = oa + s * a;
        b = ob + s * b;
    }
    x_out[base + int(lane)] = half(a * 0.125f);
    x_out[base + int(lane) + 32] = half(b * 0.125f);
}

// 1.50-bit H64-VQ (d=4, K=64, lo4 + hi2 ビットプレーン) — Apple Silicon ゼロコピー UMA
kernel void kernel_h64vq_1p50_lru_single(
    device const half4*  x_rot        [[buffer(0)]],
    device const uchar*  pool_base    [[buffer(1)]],
    device const int*    layer_slots  [[buffer(2)]],
    device const half4*  lut_g        [[buffer(3)]],
    device const half4*  lut_u        [[buffer(4)]],
    device const int*    ids          [[buffer(5)]],
    device uchar*        y_out_raw    [[buffer(6)]],
    constant KernelParams& kp         [[buffer(7)]],
    threadgroup half4*   smem_x       [[threadgroup(0)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint  tid                         [[thread_index_in_threadgroup]],
    uint  simd_id                     [[simdgroup_index_in_threadgroup]],
    uint  lane                        [[thread_index_in_simdgroup]]) {
    const int pair_idx = int(tgid.y);
    const int e_id = ids[pair_idx];
    const int sl = (e_id >= 0 && e_id < kp.n_experts) ? layer_slots[e_id] : -1;
    const int n_h4_cols = kp.n_cols / 4;

    const int x_row = (kp.fused_gate_up != 0) ? (pair_idx / kp.top_k) : pair_idx;
    device const half4* x_src = x_rot + ulong(x_row) * ulong(n_h4_cols);
    for (int i = int(tid); i < n_h4_cols; i += 256) {
        smem_x[i] = x_src[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int row_base = (int(tgid.x) * 8 + int(simd_id)) * 2;
    threadgroup half4 s_lut_g[64];
    threadgroup half4 s_lut_u[64];
    if (tid < 64) {
        s_lut_g[tid] = lut_g[tid];
        if (kp.fused_gate_up != 0) s_lut_u[tid] = lut_u[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sl < 0) {
        for (int r = 0; r < 2; ++r) {
            const int row = row_base + r;
            if (lane == 0 && row < kp.n_rows) {
                if (kp.fused_gate_up != 0) {
                    (reinterpret_cast<device half*>(y_out_raw))[ulong(pair_idx) * ulong(kp.n_rows) + ulong(row)] = half(0.0f);
                } else {
                    (reinterpret_cast<device float*>(y_out_raw))[ulong(pair_idx) * ulong(kp.n_rows) + ulong(row)] = 0.0f;
                }
            }
        }
        return;
    }

    device const uchar* exp_base = pool_base + ulong(sl) * kp.exp_bytes;
    device const uint*   lg_exp = reinterpret_cast<device const uint*>(exp_base + kp.g_off0);
    device const ushort* hg_exp = reinterpret_cast<device const ushort*>(exp_base + kp.g_off1);
    device const half*   sg_exp = reinterpret_cast<device const half*>(exp_base + kp.g_sc_off);
    device const uint*   lu_exp = reinterpret_cast<device const uint*>(exp_base + kp.u_off0);
    device const ushort* hu_exp = reinterpret_cast<device const ushort*>(exp_base + kp.u_off1);
    device const half*   su_exp = reinterpret_cast<device const half*>(exp_base + kp.u_sc_off);

    const int n_u32_cols = kp.n_cols / 32;
    const int n_groups = kp.n_cols / kp.group_size;
    const int u32_per_group = kp.group_size / 32;

    for (int r = 0; r < 2; ++r) {
        const int row = row_base + r;
        if (row >= kp.n_rows) continue;
        device const uint*   lg_row = lg_exp + ulong(row) * ulong(n_u32_cols);
        device const ushort* hg_row = hg_exp + ulong(row) * ulong(n_u32_cols);
        device const half*   sg_row = sg_exp + ulong(row) * ulong(n_groups);
        device const uint*   lu_row = lu_exp + ulong(row) * ulong(n_u32_cols);
        device const ushort* hu_row = hu_exp + ulong(row) * ulong(n_u32_cols);
        device const half*   su_row = su_exp + ulong(row) * ulong(n_groups);

        float acc_g = 0.0f;
        float acc_u = 0.0f;
        for (int u = int(lane); u < n_u32_cols; u += 32) {
            threadgroup const half4* xb = smem_x + u * 8;
            const int g_idx = u / u32_per_group;
            {
                const uint lo = lg_row[u];
                const uint hi = uint(hg_row[u]);
                half4 gh = half4(0.0h);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint code = ((lo >> (4 * j)) & 0xFu) | (((hi >> (2 * j)) & 0x3u) << 4);
                    gh = fma(s_lut_g[code], xb[j], gh);
                }
                const float sum4 = float(gh.x) + float(gh.y) + float(gh.z) + float(gh.w);
                acc_g = fma(sum4, float(sg_row[g_idx]), acc_g);
            }
            if (kp.fused_gate_up != 0) {
                const uint lo = lu_row[u];
                const uint hi = uint(hu_row[u]);
                half4 uh = half4(0.0h);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint code = ((lo >> (4 * j)) & 0xFu) | (((hi >> (2 * j)) & 0x3u) << 4);
                    uh = fma(s_lut_u[code], xb[j], uh);
                }
                const float sum4 = float(uh.x) + float(uh.y) + float(uh.z) + float(uh.w);
                acc_u = fma(sum4, float(su_row[g_idx]), acc_u);
            }
        }
        acc_g = simd_sum(acc_g);
        if (kp.fused_gate_up != 0) {
            acc_u = simd_sum(acc_u);
            if (lane == 0) {
                const float gg = min(acc_g, kp.clamp_limit);
                const float uu = clamp(acc_u, -kp.clamp_limit, kp.clamp_limit);
                (reinterpret_cast<device half*>(y_out_raw))[ulong(pair_idx) * ulong(kp.n_rows) + ulong(row)] =
                    half((gg / (1.0f + exp(-gg))) * uu);
            }
        } else if (lane == 0) {
            (reinterpret_cast<device float*>(y_out_raw))[ulong(pair_idx) * ulong(kp.n_rows) + ulong(row)] = acc_g;
        }
    }
}

// 2.00-bit H64-VQ (d=4, K=256, 1 byte/vec4) — Apple Silicon ゼロコピー UMA
kernel void kernel_h64vq_2p00_lru_single(
    device const half4*  x_rot        [[buffer(0)]],
    device const uchar*  pool_base    [[buffer(1)]],
    device const int*    layer_slots  [[buffer(2)]],
    device const half4*  lut_g        [[buffer(3)]],
    device const half4*  lut_u        [[buffer(4)]],
    device const int*    ids          [[buffer(5)]],
    device uchar*        y_out_raw    [[buffer(6)]],
    constant KernelParams& kp         [[buffer(7)]],
    threadgroup half4*   smem_x       [[threadgroup(0)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint  tid                         [[thread_index_in_threadgroup]],
    uint  simd_id                     [[simdgroup_index_in_threadgroup]],
    uint  lane                        [[thread_index_in_simdgroup]]) {
    const int pair_idx = int(tgid.y);
    const int e_id = ids[pair_idx];
    const int sl = (e_id >= 0 && e_id < kp.n_experts) ? layer_slots[e_id] : -1;
    const int n_h4_cols = kp.n_cols / 4;

    const int x_row = (kp.fused_gate_up != 0) ? (pair_idx / kp.top_k) : pair_idx;
    device const half4* x_src = x_rot + ulong(x_row) * ulong(n_h4_cols);
    for (int i = int(tid); i < n_h4_cols; i += 256) {
        smem_x[i] = x_src[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int row_base = (int(tgid.x) * 8 + int(simd_id)) * 2;
    threadgroup half4 s_lut_g[256];
    threadgroup half4 s_lut_u[256];
    s_lut_g[tid] = lut_g[tid];
    if (kp.fused_gate_up != 0) s_lut_u[tid] = lut_u[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sl < 0) {
        for (int r = 0; r < 2; ++r) {
            const int row = row_base + r;
            if (lane == 0 && row < kp.n_rows) {
                if (kp.fused_gate_up != 0) {
                    (reinterpret_cast<device half*>(y_out_raw))[ulong(pair_idx) * ulong(kp.n_rows) + ulong(row)] = half(0.0f);
                } else {
                    (reinterpret_cast<device float*>(y_out_raw))[ulong(pair_idx) * ulong(kp.n_rows) + ulong(row)] = 0.0f;
                }
            }
        }
        return;
    }

    device const uchar* exp_base = pool_base + ulong(sl) * kp.exp_bytes;
    device const uint* cg_exp = reinterpret_cast<device const uint*>(exp_base + kp.g_off0);
    device const half* sg_exp = reinterpret_cast<device const half*>(exp_base + kp.g_sc_off);
    device const uint* cu_exp = reinterpret_cast<device const uint*>(exp_base + kp.u_off0);
    device const half* su_exp = reinterpret_cast<device const half*>(exp_base + kp.u_sc_off);

    const int n_u32_cols = kp.n_cols / 16;
    const int n_groups = kp.n_cols / kp.group_size;
    const int u32_per_group = kp.group_size / 16;

    for (int r = 0; r < 2; ++r) {
        const int row = row_base + r;
        if (row >= kp.n_rows) continue;
        device const uint* cg_row = cg_exp + ulong(row) * ulong(n_u32_cols);
        device const half* sg_row = sg_exp + ulong(row) * ulong(n_groups);
        device const uint* cu_row = cu_exp + ulong(row) * ulong(n_u32_cols);
        device const half* su_row = su_exp + ulong(row) * ulong(n_groups);

        float acc_g = 0.0f;
        float acc_u = 0.0f;
        for (int u = int(lane); u < n_u32_cols; u += 32) {
            threadgroup const half4* xb = smem_x + u * 4;
            const int g_idx = u / u32_per_group;
            {
                const uint c4 = cg_row[u];
                half4 gh = half4(0.0h);
                gh = fma(s_lut_g[c4 & 0xFFu], xb[0], gh);
                gh = fma(s_lut_g[(c4 >> 8) & 0xFFu], xb[1], gh);
                gh = fma(s_lut_g[(c4 >> 16) & 0xFFu], xb[2], gh);
                gh = fma(s_lut_g[(c4 >> 24) & 0xFFu], xb[3], gh);
                const float sum4 = float(gh.x) + float(gh.y) + float(gh.z) + float(gh.w);
                acc_g = fma(sum4, float(sg_row[g_idx]), acc_g);
            }
            if (kp.fused_gate_up != 0) {
                const uint c4 = cu_row[u];
                half4 uh = half4(0.0h);
                uh = fma(s_lut_u[c4 & 0xFFu], xb[0], uh);
                uh = fma(s_lut_u[(c4 >> 8) & 0xFFu], xb[1], uh);
                uh = fma(s_lut_u[(c4 >> 16) & 0xFFu], xb[2], uh);
                uh = fma(s_lut_u[(c4 >> 24) & 0xFFu], xb[3], uh);
                const float sum4 = float(uh.x) + float(uh.y) + float(uh.z) + float(uh.w);
                acc_u = fma(sum4, float(su_row[g_idx]), acc_u);
            }
        }
        acc_g = simd_sum(acc_g);
        if (kp.fused_gate_up != 0) {
            acc_u = simd_sum(acc_u);
            if (lane == 0) {
                const float gg = min(acc_g, kp.clamp_limit);
                const float uu = clamp(acc_u, -kp.clamp_limit, kp.clamp_limit);
                (reinterpret_cast<device half*>(y_out_raw))[ulong(pair_idx) * ulong(kp.n_rows) + ulong(row)] =
                    half((gg / (1.0f + exp(-gg))) * uu);
            }
        } else if (lane == 0) {
            (reinterpret_cast<device float*>(y_out_raw))[ulong(pair_idx) * ulong(kp.n_rows) + ulong(row)] = acc_g;
        }
    }
}
)MSL";

// ---- Apple Silicon 統合メモリ CLOCK-LRU プール（多層共有キー: (il << 12) | e） ----
struct MetalExpertPool {
    size_t slot_bytes = 0;
    int32_t n_slots = 0;
    int32_t used_slots = 0;
    int32_t clock_hand = 0;
    id<MTLBuffer> buf = nil;
    uint8_t* base = nullptr;   // MTLResourceStorageModeShared: CPU/GPU 同一物理メモリ
    std::vector<int32_t> owner_key;
    std::vector<uint8_t> ref_bit;
    std::vector<uint8_t> pinned;

    void init(id<MTLDevice> dev, size_t bytes_per_slot, int32_t num_slots) {
        slot_bytes = bytes_per_slot;
        n_slots = num_slots;
        used_slots = 0;
        clock_hand = 0;
        if (n_slots <= 0) return;
        const size_t max_buf = static_cast<size_t>([dev maxBufferLength]);
        if (static_cast<size_t>(n_slots) * slot_bytes > max_buf) {
            n_slots = static_cast<int32_t>(max_buf / slot_bytes);
        }
        const size_t total = static_cast<size_t>(n_slots) * slot_bytes;
        buf = [dev newBufferWithLength:total options:MTLResourceStorageModeShared];
        if (!buf) {
            std::fprintf(stderr, "[KISN_V6_METAL] FATAL: failed to allocate %.2f GiB MTLBuffer\n",
                         static_cast<double>(total) / (1024.0 * 1024.0 * 1024.0));
            std::abort();
        }
        base = static_cast<uint8_t*>([buf contents]);
        owner_key.assign(static_cast<size_t>(n_slots), -1);
        ref_bit.assign(static_cast<size_t>(n_slots), 0);
        pinned.assign(static_cast<size_t>(n_slots), 0);
    }

    // 多層対応 CLOCK-LRU 割当。退去時は古い (old_il, old_e) の slot_of エントリを -1 に戻す。
    int32_t allocate_or_evict_multilayer(int32_t new_key, int32_t* slot_of_table, int n_experts, bool& did_evict) {
        if (used_slots < n_slots) {
            int32_t sl = used_slots++;
            owner_key[sl] = new_key;
            ref_bit[sl] = 1;
            did_evict = false;
            return sl;
        }
        for (int pass = 0; pass < 4 * n_slots; ++pass) {
            int32_t sl = clock_hand;
            clock_hand = (clock_hand + 1) % n_slots;
            if (pinned[sl]) continue;
            if (ref_bit[sl] != 0) { ref_bit[sl] = 0; continue; }
            int32_t old_key = owner_key[sl];
            if (old_key >= 0) {
                int old_il = old_key >> 12;
                int old_e = old_key & 0xFFF;
                slot_of_table[old_il * n_experts + old_e] = -1;
            }
            owner_key[sl] = new_key;
            ref_bit[sl] = 1;
            did_evict = true;
            return sl;
        }
        std::fprintf(stderr, "[KISN_V6_METAL] FATAL: all %d LRU slots pinned\n", n_slots);
        std::abort();
    }

#ifdef KISN_V6_METAL_STANDALONE_TEST
    int32_t allocate_or_evict(int32_t new_key, int32_t* slot_of, bool& did_evict) {
        return allocate_or_evict_multilayer(new_key, slot_of, 1, did_evict);
    }
#endif
};

// ============================================================================
// ggml-metal 全モデル E2E 統合エンジン（#ifndef KISN_V6_METAL_STANDALONE_TEST）
// ============================================================================
#ifndef KISN_V6_METAL_STANDALONE_TEST

#if __has_feature(objc_arc)
#define KISN_BRIDGE_MTL_BUF(p)   ((__bridge id<MTLBuffer>)(p))
#define KISN_BRIDGE_MTL_DEV(p)   ((__bridge id<MTLDevice>)(p))
#define KISN_BRIDGE_MTL_QUEUE(p) ((__bridge id<MTLCommandQueue>)(p))
#define KISN_RETAIN_TO_VOID(obj) ((__bridge_retained void*)(obj))
#define KISN_MRC_RETAIN(obj) (obj)
#define KISN_MRC_RELEASE(obj) ((void)(obj))
#else
#define KISN_BRIDGE_MTL_BUF(p)   ((id<MTLBuffer>)(p))
#define KISN_BRIDGE_MTL_DEV(p)   ((id<MTLDevice>)(p))
#define KISN_BRIDGE_MTL_QUEUE(p) ((id<MTLCommandQueue>)(p))
#define KISN_RETAIN_TO_VOID(obj) ((void*)[(obj) retain])
#define KISN_MRC_RETAIN(obj) ([(obj) retain])
#define KISN_MRC_RELEASE(obj) ([(obj) release])
#endif

struct MetalLayerMeta {
    bool valid = false;
    uint32_t mode = 0;
    id<MTLBuffer> buf_meta = nil;
    size_t signs_in_off = 0;
    size_t signs_mid_off = 0;
    size_t lut_g_off = 0;
    size_t lut_u_off = 0;
    size_t lut_d_off = 0;
    int local_fd = -1;
    std::vector<std::pair<size_t, size_t>> local_slices;
};

struct MetalEngineState {
    std::mutex mu;
    bool initialized = false;
    bool use_tcp = false;
    std::string host;
    int port = 19896;
    std::string local_dir;

    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;
    id<MTLComputePipelineState> pso_h64_f32 = nil;
    id<MTLComputePipelineState> pso_h64_f16 = nil;
    id<MTLComputePipelineState> pso_vq15 = nil;
    id<MTLComputePipelineState> pso_vq20 = nil;

    int n_layers_span = 0;
    int first_moe_layer = 0;
    int n_moe_layers = 0;
    int n_experts = 0;
    int n_ff = 0;
    int n_embd = 0;
    int group_size = 256;

    ExpertLayout20 lay20{};
    ExpertLayout15 lay15{};
    MetalLayerMeta layers[kMaxLayersSupported];
    MetalExpertPool pool20;
    MetalExpertPool pool15;

    id<MTLBuffer> buf_slot_of = nil;
    int32_t* h_slot_of = nullptr;

    id<MTLBuffer> buf_ids = nil;
    id<MTLBuffer> buf_x_rot = nil;
    id<MTLBuffer> buf_act = nil;
    id<MTLBuffer> buf_act_rot = nil;

    // 非同期完了追跡（直前の UNIT_MOE が読み終わってから旧ピンを解放する）
    id<MTLCommandBuffer> last_cb = nil;
    std::vector<int32_t> prev_pinned_20;
    std::vector<int32_t> prev_pinned_15;

    int fg_socks[kMetalFetchThreads] = {-1, -1, -1, -1, -1, -1, -1, -1};

    // 診断カウンタ
    uint64_t stat_calls = 0;
    uint64_t stat_hits = 0;
    uint64_t stat_misses = 0;
    uint64_t stat_evictions = 0;
    double stat_miss_io_s = 0.0;
};

static MetalEngineState& metal_engine_state() {
    // プロセス終了時の破棄順問題を避けるためリーク意図でヒープ確保
    static MetalEngineState* s = new MetalEngineState();
    return *s;
}

static bool recv_all_tcp(int fd, void* dst, size_t n) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::recv(fd, p + got, n - got, 0);
        if (r <= 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
}

static int open_tcp_conn_metal(const std::string& host, int port) {
    int sock = ::socket(AF_INET, SOCK_STREAM, 0);
    if (sock < 0) { std::perror("[KISN_V6_METAL] socket"); std::abort(); }
    int one = 1, rcv = kTcpSockBufBytes;
    ::setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    ::setsockopt(sock, SOL_SOCKET, SO_RCVBUF, &rcv, sizeof(rcv));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1 ||
        ::connect(sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::perror("[KISN_V6_METAL] connect H64-VQ server failed");
        std::abort();
    }
    return sock;
}

static std::string find_local_layer_file_metal(const std::string& dir, int il) {
    const char* pfx_env = std::getenv("LLAMA_UNIT_GPU_H64_PREFIX");
    const char* prefixes[] = {
        (pfx_env && pfx_env[0] != '\0') ? pfx_env : nullptr,
        "ds41_h64vq_L",
        "lingsante_h64vq_L",
        "h64vq_L",
    };
    char path[1024];
    for (const char* pfx : prefixes) {
        if (!pfx) continue;
        std::snprintf(path, sizeof(path), "%s/%s%02d.bin", dir.c_str(), pfx, il);
        if (::access(path, R_OK) == 0) return std::string(path);
    }
    return "";
}

static bool try_init_metal_layer_meta(MetalEngineState& s, int il, int sock) {
    MetalLayerMeta& lm = s.layers[il];
    std::vector<uint8_t> meta_buf;
    if (s.use_tcp) {
        uint32_t req = kOpMetaFlag | static_cast<uint32_t>(il);
        if (::send(sock, &req, 4, 0) != 4) { std::perror("[KISN_V6_METAL] send meta"); std::abort(); }
        uint64_t msz = 0;
        if (!recv_all_tcp(sock, &msz, 8)) std::abort();
        if (msz == 0) return false;
        if (msz < sizeof(PackHeader)) std::abort();
        meta_buf.resize(static_cast<size_t>(msz));
        if (!recv_all_tcp(sock, meta_buf.data(), meta_buf.size())) std::abort();
    } else {
        std::string path = find_local_layer_file_metal(s.local_dir, il);
        if (path.empty()) return false;
        lm.local_fd = ::open(path.c_str(), O_RDONLY);
        if (lm.local_fd < 0) return false;
        // macOS UBC（Unified Buffer Cache）による RAM 圧迫を防ぐため F_NOCACHE を有効化する
        ::fcntl(lm.local_fd, F_NOCACHE, 1);
        PackHeader h0{};
        if (::pread(lm.local_fd, &h0, sizeof(h0), 0) != sizeof(h0)) std::abort();
        meta_buf.resize(sizeof(PackHeader) + static_cast<size_t>(h0.meta_bytes));
        if (::pread(lm.local_fd, meta_buf.data(), meta_buf.size(), 0) != static_cast<ssize_t>(meta_buf.size())) {
            std::abort();
        }
    }

    PackHeader hdr{};
    std::memcpy(&hdr, meta_buf.data(), sizeof(PackHeader));
    if (std::memcmp(hdr.magic, kExpectedMagic, 8) != 0 || hdr.version != 1) {
        std::fprintf(stderr, "[KISN_V6_METAL] Invalid KISNH64V header at L%d\n", il);
        std::abort();
    }
    if (s.n_experts == 0) {
        s.n_experts = static_cast<int>(hdr.n_experts);
        s.n_ff = static_cast<int>(hdr.n_ff);
        s.n_embd = static_cast<int>(hdr.n_embd);
        s.group_size = static_cast<int>(hdr.group_size);
        s.first_moe_layer = il;
        if (s.n_experts <= 0 || s.n_experts > kMaxExpertsSupported ||
            (s.n_ff % kHadamardBlockSize) != 0 || (s.n_embd % kHadamardBlockSize) != 0) {
            std::fprintf(stderr, "[KISN_V6_METAL] Unsupported model shape E=%d FF=%d D=%d\n",
                         s.n_experts, s.n_ff, s.n_embd);
            std::abort();
        }
        s.lay20 = compute_layout20(s.n_ff, s.n_embd, s.group_size);
        s.lay15 = compute_layout15(s.n_ff, s.n_embd, s.group_size);
    } else if (static_cast<int>(hdr.n_experts) != s.n_experts ||
               static_cast<int>(hdr.n_ff) != s.n_ff ||
               static_cast<int>(hdr.n_embd) != s.n_embd) {
        std::fprintf(stderr, "[KISN_V6_METAL] Mismatched layer shape at L%d\n", il);
        std::abort();
    }

    lm.mode = hdr.mode;
    lm.buf_meta = [s.dev newBufferWithBytes:meta_buf.data()
                                     length:meta_buf.size()
                                    options:MTLResourceStorageModeShared];
    if (!lm.buf_meta) std::abort();

    const size_t n_codes = (hdr.mode == kMode2p00Bit) ? 256u : 64u;
    const size_t lut_bytes = n_codes * kVecDim * sizeof(uint16_t);
    size_t moff = sizeof(PackHeader);
    lm.signs_in_off = moff;  moff += static_cast<size_t>(s.n_embd);
    lm.signs_mid_off = moff; moff += static_cast<size_t>(s.n_ff);
    lm.lut_g_off = moff;     moff += lut_bytes;
    lm.lut_u_off = moff;     moff += lut_bytes;
    lm.lut_d_off = moff;

    if (!s.use_tcp) {
        size_t off = sizeof(PackHeader) + static_cast<size_t>(hdr.meta_bytes);
        auto add_slice = [&](size_t eb) {
            lm.local_slices.push_back({off, eb});
            off += align64(static_cast<size_t>(s.n_experts) * eb);
        };
        if (hdr.mode == kMode2p00Bit) {
            size_t gu_c = static_cast<size_t>(s.n_ff) * static_cast<size_t>(s.n_embd / 4);
            size_t gu_s = static_cast<size_t>(s.n_ff) * static_cast<size_t>(s.n_embd / s.group_size) * 2u;
            size_t dn_c = static_cast<size_t>(s.n_embd) * static_cast<size_t>(s.n_ff / 4);
            size_t dn_s = static_cast<size_t>(s.n_embd) * static_cast<size_t>(s.n_ff / s.group_size) * 2u;
            add_slice(gu_c); add_slice(gu_s); add_slice(gu_c); add_slice(gu_s); add_slice(dn_c); add_slice(dn_s);
        } else {
            size_t gu_lo = static_cast<size_t>(s.n_ff) * static_cast<size_t>(s.n_embd / 8);
            size_t gu_hi = static_cast<size_t>(s.n_ff) * static_cast<size_t>(s.n_embd / 32) * 2u;
            size_t gu_s  = static_cast<size_t>(s.n_ff) * static_cast<size_t>(s.n_embd / s.group_size) * 2u;
            size_t dn_lo = static_cast<size_t>(s.n_embd) * static_cast<size_t>(s.n_ff / 8);
            size_t dn_hi = static_cast<size_t>(s.n_embd) * static_cast<size_t>(s.n_ff / 32) * 2u;
            size_t dn_s  = static_cast<size_t>(s.n_embd) * static_cast<size_t>(s.n_ff / s.group_size) * 2u;
            add_slice(gu_lo); add_slice(gu_hi); add_slice(gu_s);
            add_slice(gu_lo); add_slice(gu_hi); add_slice(gu_s);
            add_slice(dn_lo); add_slice(dn_hi); add_slice(dn_s);
        }
    }
    lm.valid = true;
    s.n_layers_span = std::max(s.n_layers_span, il + 1);
    ++s.n_moe_layers;
    return true;
}

static void fetch_expert_into_metal_pool(
    MetalEngineState& s, int worker_idx, int il, int e_id, uint8_t* dst, size_t expected_bytes) {
    if (s.use_tcp) {
        int sock = s.fg_socks[worker_idx % kMetalFetchThreads];
        uint32_t req[2] = {kOpExpertFlag | static_cast<uint32_t>(il), static_cast<uint32_t>(e_id)};
        if (::send(sock, req, 8, 0) != 8) { std::perror("[KISN_V6_METAL] send expert req"); std::abort(); }
        uint64_t sz = 0;
        if (!recv_all_tcp(sock, &sz, 8) || sz != expected_bytes) {
            std::fprintf(stderr, "[KISN_V6_METAL] Bad expert size L%d E%d: got %llu want %zu\n",
                         il, e_id, static_cast<unsigned long long>(sz), expected_bytes);
            std::abort();
        }
        if (!recv_all_tcp(sock, dst, expected_bytes)) {
            std::fprintf(stderr, "[KISN_V6_METAL] Truncated expert TCP L%d E%d\n", il, e_id);
            std::abort();
        }
    } else {
        const MetalLayerMeta& lm = s.layers[il];
        size_t out_off = 0;
        for (const auto& sl : lm.local_slices) {
            off_t foff = static_cast<off_t>(sl.first + static_cast<size_t>(e_id) * sl.second);
            size_t got = 0;
            while (got < sl.second) {
                ssize_t r = ::pread(lm.local_fd, dst + out_off + got, sl.second - got, foff + static_cast<off_t>(got));
                if (r <= 0) {
                    std::fprintf(stderr, "[KISN_V6_METAL] Short local pread L%d E%d\n", il, e_id);
                    std::abort();
                }
                got += static_cast<size_t>(r);
            }
            out_off += sl.second;
        }
    }
}

static void ensure_metal_initialized_locked(MetalEngineState& s, ggml_metal_device_t dev_ctx) {
    if (s.initialized) return;

    s.dev = KISN_BRIDGE_MTL_DEV(ggml_metal_device_get_obj(dev_ctx));
    s.queue = KISN_BRIDGE_MTL_QUEUE(ggml_metal_device_get_queue(dev_ctx));
    if (!s.dev || !s.queue) {
        std::fprintf(stderr, "[KISN_V6_METAL] FATAL: null MTLDevice or MTLCommandQueue\n");
        std::abort();
    }

    const char* dir_env = std::getenv("LLAMA_UNIT_GPU_H64_VQ_DIR");
    const char* host_env = std::getenv("LLAMA_UNIT_GPU_H64_VQ_HOST");
    if (dir_env && dir_env[0] != '\0') {
        s.use_tcp = false;
        s.local_dir = dir_env;
    } else if (host_env && host_env[0] != '\0') {
        s.use_tcp = true;
        std::string hs(host_env);
        auto colon = hs.rfind(':');
        if (colon != std::string::npos) {
            s.host = hs.substr(0, colon);
            s.port = std::atoi(hs.substr(colon + 1).c_str());
        } else {
            s.host = hs;
            s.port = 19896;
        }
        for (int i = 0; i < kMetalFetchThreads; ++i) {
            s.fg_socks[i] = open_tcp_conn_metal(s.host, s.port);
        }
    } else {
        std::fprintf(stderr,
                     "[KISN_V6_METAL] FATAL: set LLAMA_UNIT_GPU_H64_VQ_DIR or LLAMA_UNIT_GPU_H64_VQ_HOST!\n");
        std::abort();
    }

    // MSL パイプラインを初回のみコンパイル
    @autoreleasepool {
        NSError* err = nil;
        NSString* src = [NSString stringWithUTF8String:kMetalKernelSource];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
        }
        s.lib = [s.dev newLibraryWithSource:src options:opts error:&err];
        if (!s.lib) {
            std::fprintf(stderr, "[KISN_V6_METAL] FATAL MSL compile error: %s\n",
                         [[err localizedDescription] UTF8String]);
            std::abort();
        }
        auto make_pso = [&](NSString* fn) -> id<MTLComputePipelineState> {
            id<MTLFunction> f = [s.lib newFunctionWithName:fn];
            if (!f) { std::fprintf(stderr, "[KISN_V6_METAL] Missing kernel %s\n", [fn UTF8String]); std::abort(); }
            NSError* pe = nil;
            id<MTLComputePipelineState> pso = [s.dev newComputePipelineStateWithFunction:f error:&pe];
            if (!pso) {
                std::fprintf(stderr, "[KISN_V6_METAL] PSO error %s: %s\n",
                             [fn UTF8String], [[pe localizedDescription] UTF8String]);
                std::abort();
            }
            return pso;
        };
        s.pso_h64_f32 = make_pso(@"kernel_h64_f32_to_f16");
        s.pso_h64_f16 = make_pso(@"kernel_h64_f16_to_f16");
        s.pso_vq15 = make_pso(@"kernel_h64vq_1p50_lru_single");
        s.pso_vq20 = make_pso(@"kernel_h64vq_2p00_lru_single");
    }

    int n_layers_20 = 0, n_layers_15 = 0;
    for (int il = 0; il < kMaxLayersSupported; ++il) {
        if (try_init_metal_layer_meta(s, il, s.use_tcp ? s.fg_socks[0] : -1)) {
            if (s.layers[il].mode == kMode2p00Bit) ++n_layers_20;
            else ++n_layers_15;
        }
    }
    if (s.n_moe_layers == 0) {
        std::fprintf(stderr, "[KISN_V6_METAL] FATAL: found 0 KISNH64V layers in %s\n",
                     s.use_tcp ? s.host.c_str() : s.local_dir.c_str());
        std::abort();
    }

    double ram_gb = kDefaultMetalRamBudgetGib;
    if (const char* rg = std::getenv("LLAMA_UNIT_GPU_H64_RAM_GB")) {
        ram_gb = std::max(1.0, std::atof(rg));
    }
    const size_t budget_bytes = static_cast<size_t>(ram_gb * 1024.0 * 1024.0 * 1024.0);
    const size_t full20_bytes = static_cast<size_t>(n_layers_20) * static_cast<size_t>(s.n_experts) * s.lay20.exp_bytes;
    const size_t full15_bytes = static_cast<size_t>(n_layers_15) * static_cast<size_t>(s.n_experts) * s.lay15.exp_bytes;
    const size_t full_total = std::max<size_t>(1, full20_bytes + full15_bytes);

    size_t b20 = 0, b15 = 0;
    if (n_layers_20 > 0 && n_layers_15 > 0) {
        b20 = std::min(full20_bytes, static_cast<size_t>(
            static_cast<double>(budget_bytes) * (static_cast<double>(full20_bytes) / static_cast<double>(full_total))));
        // 最低でも 1 チャンク分（kMaxChunkPairs スロット以上）は確保する
        const size_t min20 = static_cast<size_t>(std::min(n_layers_20 * s.n_experts, 64)) * s.lay20.exp_bytes;
        b20 = std::min(full20_bytes, std::max(b20, min20));
        b15 = (budget_bytes > b20) ? std::min(full15_bytes, budget_bytes - b20) : 0;
    } else if (n_layers_20 > 0) {
        b20 = std::min(full20_bytes, budget_bytes);
    } else {
        b15 = std::min(full15_bytes, budget_bytes);
    }

    if (n_layers_20 > 0) {
        int32_t slots20 = std::max<int32_t>(32, static_cast<int32_t>(b20 / s.lay20.exp_bytes));
        slots20 = std::min<int32_t>(slots20, n_layers_20 * s.n_experts);
        s.pool20.init(s.dev, s.lay20.exp_bytes, slots20);
    }
    if (n_layers_15 > 0) {
        int32_t slots15 = std::max<int32_t>(64, static_cast<int32_t>(b15 / s.lay15.exp_bytes));
        slots15 = std::min<int32_t>(slots15, n_layers_15 * s.n_experts);
        s.pool15.init(s.dev, s.lay15.exp_bytes, slots15);
    }

    const size_t slot_table_elems = static_cast<size_t>(s.n_layers_span) * static_cast<size_t>(s.n_experts);
    s.buf_slot_of = [s.dev newBufferWithLength:slot_table_elems * sizeof(int32_t)
                                       options:MTLResourceStorageModeShared];
    s.h_slot_of = static_cast<int32_t*>([s.buf_slot_of contents]);
    std::fill(s.h_slot_of, s.h_slot_of + slot_table_elems, -1);

    s.buf_ids = [s.dev newBufferWithLength:static_cast<size_t>(kMaxChunkPairs) * sizeof(int32_t)
                                   options:MTLResourceStorageModeShared];
    s.buf_x_rot = [s.dev newBufferWithLength:static_cast<size_t>(kMaxChunkTokens) * static_cast<size_t>(s.n_embd) * 2u
                                     options:MTLResourceStorageModeShared];
    s.buf_act = [s.dev newBufferWithLength:static_cast<size_t>(kMaxChunkPairs) * static_cast<size_t>(s.n_ff) * 2u
                                   options:MTLResourceStorageModeShared];
    s.buf_act_rot = [s.dev newBufferWithLength:static_cast<size_t>(kMaxChunkPairs) * static_cast<size_t>(s.n_ff) * 2u
                                       options:MTLResourceStorageModeShared];

    const double p20_gib = (static_cast<double>(s.pool20.n_slots) * s.pool20.slot_bytes) / (1024.0 * 1024.0 * 1024.0);
    const double p15_gib = (static_cast<double>(s.pool15.n_slots) * s.pool15.slot_bytes) / (1024.0 * 1024.0 * 1024.0);
    std::fprintf(
        stderr,
        "[KISN_V6_METAL] Initialized on %s (maxWS=%.2f GiB, maxBuf=%.2f GiB)\n"
        "  Model shape : %d MoE layers (L%02d..L%02d) | E=%d FF=%d D=%d g=%d | mode20=%dL mode15=%dL\n"
        "  Source      : %s (%s)\n"
        "  CLOCK-LRU   : pool20=%d slots (%.2f GiB) + pool15=%d slots (%.2f GiB) = %.2f GiB UMA (F_NOCACHE=1)\n",
        [[s.dev name] UTF8String],
        static_cast<double>([s.dev recommendedMaxWorkingSetSize]) / (1024.0 * 1024.0 * 1024.0),
        static_cast<double>([s.dev maxBufferLength]) / (1024.0 * 1024.0 * 1024.0),
        s.n_moe_layers, s.first_moe_layer, s.n_layers_span - 1,
        s.n_experts, s.n_ff, s.n_embd, s.group_size, n_layers_20, n_layers_15,
        s.use_tcp ? "TCP" : "Local NVMe",
        s.use_tcp ? s.host.c_str() : s.local_dir.c_str(),
        s.pool20.n_slots, p20_gib, s.pool15.n_slots, p15_gib, p20_gib + p15_gib);

    s.initialized = true;
}

static ggml_metal_buffer_id metal_tensor_buf_id(const ggml_tensor* t) {
    if (!t) return {nullptr, 0};
    ggml_backend_buffer_t buffer = t->view_src ? t->view_src->buffer : t->buffer;
    ggml_metal_buffer_t bctx = static_cast<ggml_metal_buffer_t>(buffer->context);
    return ggml_metal_buffer_get_id(bctx, t);
}

static void release_prev_pins_locked(MetalEngineState& s) {
    if (s.last_cb) {
        [s.last_cb waitUntilCompleted];
        KISN_MRC_RELEASE(s.last_cb);
        s.last_cb = nil;
    }
    for (int32_t sl : s.prev_pinned_20) s.pool20.pinned[sl] = 0;
    for (int32_t sl : s.prev_pinned_15) s.pool15.pinned[sl] = 0;
    s.prev_pinned_20.clear();
    s.prev_pinned_15.clear();
}

#endif  // !KISN_V6_METAL_STANDALONE_TEST

#ifdef KISN_V6_METAL_STANDALONE_TEST
// ---- ホスト側 FP16 変換ヘルパー (IEEE 754 binary16) ----
static uint16_t f32_to_f16_bits(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

static float f16_bits_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            float v = std::ldexp(static_cast<float>(mant), -24);
            return (h & 0x8000u) ? -v : v;
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

// ---- CPU 厳密参照実装（Metal 出力の数学的正しさを検証するため） ----
static void cpu_h64_rotate(const std::vector<float>& x, const std::vector<int8_t>& signs, std::vector<float>& out) {
    const int dim = static_cast<int>(x.size());
    out.resize(static_cast<size_t>(dim));
    for (int blk = 0; blk < dim; blk += 64) {
        float buf[64];
        for (int i = 0; i < 64; ++i) buf[i] = x[blk + i] * static_cast<float>(signs[blk + i]);
        for (int step = 32; step >= 1; step >>= 1) {
            for (int base = 0; base < 64; base += step * 2) {
                for (int i = 0; i < step; ++i) {
                    float a = buf[base + i], b = buf[base + i + step];
                    buf[base + i] = a + b;
                    buf[base + i + step] = a - b;
                }
            }
        }
        for (int i = 0; i < 64; ++i) out[blk + i] = f16_bits_to_f32(f32_to_f16_bits(buf[i] * 0.125f));
    }
}

static std::vector<float> cpu_ref_expert(
    const std::vector<float>& x,
    const std::vector<int8_t>& signs_in,
    const std::vector<int8_t>& signs_mid,
    const std::vector<uint16_t>& lut_g,
    const std::vector<uint16_t>& lut_u,
    const std::vector<uint16_t>& lut_d,
    const uint8_t* exp_blob,
    uint32_t mode,
    int n_ff,
    int n_embd,
    int group_size,
    float clamp_limit) {
    std::vector<float> x_rot;
    cpu_h64_rotate(x, signs_in, x_rot);

    auto matvec = [&](const std::vector<float>& vec, const std::vector<uint16_t>& lut,
                      const uint8_t* p0, const uint8_t* p1, const uint16_t* sc, int rows, int cols) {
        std::vector<float> y(static_cast<size_t>(rows), 0.0f);
        const int n_groups = cols / group_size;
        if (mode == kMode2p00Bit) {
            const int cols4 = cols / 4;
            for (int r = 0; r < rows; ++r) {
                double acc = 0.0;
                for (int c4 = 0; c4 < cols4; ++c4) {
                    uint8_t code = p0[static_cast<size_t>(r) * cols4 + c4];
                    int g_idx = (c4 * 4) / group_size;
                    double s = f16_bits_to_f32(sc[static_cast<size_t>(r) * n_groups + g_idx]);
                    double d4 = 0.0;
                    for (int k = 0; k < 4; ++k) d4 += f16_bits_to_f32(lut[code * 4 + k]) * vec[c4 * 4 + k];
                    acc += d4 * s;
                }
                y[r] = static_cast<float>(acc);
            }
        } else {
            const int u32_cols = cols / 32;
            const auto* lo_p = reinterpret_cast<const uint32_t*>(p0);
            const auto* hi_p = reinterpret_cast<const uint16_t*>(p1);
            for (int r = 0; r < rows; ++r) {
                double acc = 0.0;
                for (int u = 0; u < u32_cols; ++u) {
                    uint32_t lo = lo_p[static_cast<size_t>(r) * u32_cols + u];
                    uint32_t hi = hi_p[static_cast<size_t>(r) * u32_cols + u];
                    int g_idx = (u * 32) / group_size;
                    double s = f16_bits_to_f32(sc[static_cast<size_t>(r) * n_groups + g_idx]);
                    double d32 = 0.0;
                    for (int j = 0; j < 8; ++j) {
                        uint32_t code = ((lo >> (4 * j)) & 0xFu) | (((hi >> (2 * j)) & 0x3u) << 4);
                        for (int k = 0; k < 4; ++k) {
                            d32 += f16_bits_to_f32(lut[code * 4 + k]) * vec[u * 32 + j * 4 + k];
                        }
                    }
                    acc += d32 * s;
                }
                y[r] = static_cast<float>(acc);
            }
        }
        return y;
    };

    std::vector<float> g_out, u_out, d_out;
    if (mode == kMode2p00Bit) {
        auto lay = compute_layout20(n_ff, n_embd, group_size);
        g_out = matvec(x_rot, lut_g, exp_blob + lay.gate_c_off, nullptr,
                       reinterpret_cast<const uint16_t*>(exp_blob + lay.gate_sc_off), n_ff, n_embd);
        u_out = matvec(x_rot, lut_u, exp_blob + lay.up_c_off, nullptr,
                       reinterpret_cast<const uint16_t*>(exp_blob + lay.up_sc_off), n_ff, n_embd);
        std::vector<float> act(static_cast<size_t>(n_ff));
        for (int i = 0; i < n_ff; ++i) {
            float gg = std::min(g_out[i], clamp_limit);
            float uu = std::max(-clamp_limit, std::min(u_out[i], clamp_limit));
            act[i] = f16_bits_to_f32(f32_to_f16_bits((gg / (1.0f + std::exp(-gg))) * uu));
        }
        std::vector<float> act_rot;
        cpu_h64_rotate(act, signs_mid, act_rot);
        d_out = matvec(act_rot, lut_d, exp_blob + lay.down_c_off, nullptr,
                       reinterpret_cast<const uint16_t*>(exp_blob + lay.down_sc_off), n_embd, n_ff);
    } else {
        auto lay = compute_layout15(n_ff, n_embd, group_size);
        g_out = matvec(x_rot, lut_g, exp_blob + lay.gate_lo_off, exp_blob + lay.gate_hi_off,
                       reinterpret_cast<const uint16_t*>(exp_blob + lay.gate_sc_off), n_ff, n_embd);
        u_out = matvec(x_rot, lut_u, exp_blob + lay.up_lo_off, exp_blob + lay.up_hi_off,
                       reinterpret_cast<const uint16_t*>(exp_blob + lay.up_sc_off), n_ff, n_embd);
        std::vector<float> act(static_cast<size_t>(n_ff));
        for (int i = 0; i < n_ff; ++i) {
            float gg = std::min(g_out[i], clamp_limit);
            float uu = std::max(-clamp_limit, std::min(u_out[i], clamp_limit));
            act[i] = f16_bits_to_f32(f32_to_f16_bits((gg / (1.0f + std::exp(-gg))) * uu));
        }
        std::vector<float> act_rot;
        cpu_h64_rotate(act, signs_mid, act_rot);
        d_out = matvec(act_rot, lut_d, exp_blob + lay.down_lo_off, exp_blob + lay.down_hi_off,
                       reinterpret_cast<const uint16_t*>(exp_blob + lay.down_sc_off), n_embd, n_ff);
    }
    return d_out;
}

struct MetalBenchRecord {
    std::string model_tag;
    uint32_t mode = 0;
    int n_layers_model = 0;
    int n_ff = 0;
    int n_embd = 0;
    int top_k = 0;
    double exp_mib = 0.0;
    double ref_cos = 0.0;
    double max_ref_err = 0.0;
    uint64_t evictions = 0;
    double max_reload_diff = 0.0;
    double cold_8exp_ms = 0.0;
    double nocache_1exp_ssd_ms = 0.0;
    double nocache_ssd_gbs = 0.0;
    double warm_1l_sync_ms = 0.0;
    double warm_full_wall_ms = 0.0;
    double warm_full_gpu_ms = 0.0;
    double warm_eff_gbs = 0.0;
    double warm_ffn_tps = 0.0;
    double lru95_full_ms = 0.0;
    double lru95_ffn_tps = 0.0;
    bool pass = false;
};

static bool run_metal_model_verification(
    id<MTLDevice> dev,
    id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> pso_h64_f32,
    id<MTLComputePipelineState> pso_h64_f16,
    id<MTLComputePipelineState> pso_vq15,
    id<MTLComputePipelineState> pso_vq20,
    const char* model_tag,
    uint32_t mode,
    int n_experts_test,
    int n_layers_model,
    int n_ff,
    int n_embd,
    int group_size,
    int top_k,
    MetalBenchRecord& rec_out) {
    const size_t exp_bytes = (mode == kMode2p00Bit)
                                 ? compute_layout20(n_ff, n_embd, group_size).exp_bytes
                                 : compute_layout15(n_ff, n_embd, group_size).exp_bytes;

    const char* tmp_dir = std::getenv("KISN_V6_TMP_DIR");
    if (!tmp_dir || tmp_dir[0] == '\0') tmp_dir = "/tmp";
    char pack_path[512];
    std::snprintf(pack_path, sizeof(pack_path), "%s/kisn_v6_metal_test_%s_m%u.bin", tmp_dir, model_tag, mode);
    int fd = ::open(pack_path, O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (fd < 0) { std::perror("open tmp pack"); return false; }
    ::fcntl(fd, F_NOCACHE, 1);

    uint32_t rng = 0x13579BDFu ^ mode;
    auto next_u32 = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };

    const int n_codes = (mode == kMode2p00Bit) ? 256 : 64;
    std::vector<int8_t> signs_in(static_cast<size_t>(n_embd));
    std::vector<int8_t> signs_mid(static_cast<size_t>(n_ff));
    for (int i = 0; i < n_embd; ++i) signs_in[i] = (next_u32() & 1u) ? 1 : -1;
    for (int i = 0; i < n_ff; ++i) signs_mid[i] = (next_u32() & 1u) ? 1 : -1;

    std::vector<uint16_t> lut_g(static_cast<size_t>(n_codes) * 4u);
    std::vector<uint16_t> lut_u(static_cast<size_t>(n_codes) * 4u);
    std::vector<uint16_t> lut_d(static_cast<size_t>(n_codes) * 4u);
    for (size_t i = 0; i < lut_g.size(); ++i) {
        lut_g[i] = f32_to_f16_bits(((next_u32() & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f);
        lut_u[i] = f32_to_f16_bits(((next_u32() & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f);
        lut_d[i] = f32_to_f16_bits(((next_u32() & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f);
    }

    std::vector<uint8_t> exp_tmp(exp_bytes);
    for (int e = 0; e < n_experts_test; ++e) {
        for (size_t b = 0; b < exp_bytes; ++b) exp_tmp[b] = static_cast<uint8_t>(next_u32() & 0xFFu);
        auto fill_scales = [&](size_t sc_off, size_t sc_bytes) {
            auto* sp = reinterpret_cast<uint16_t*>(exp_tmp.data() + sc_off);
            for (size_t i = 0; i < sc_bytes / 2u; ++i) {
                sp[i] = f32_to_f16_bits(0.02f + (next_u32() & 0xFFu) * 0.0002f);
            }
        };
        if (mode == kMode2p00Bit) {
            auto lay = compute_layout20(n_ff, n_embd, group_size);
            fill_scales(lay.gate_sc_off, static_cast<size_t>(n_ff) * (n_embd / group_size) * 2u);
            fill_scales(lay.up_sc_off, static_cast<size_t>(n_ff) * (n_embd / group_size) * 2u);
            fill_scales(lay.down_sc_off, static_cast<size_t>(n_embd) * (n_ff / group_size) * 2u);
        } else {
            auto lay = compute_layout15(n_ff, n_embd, group_size);
            fill_scales(lay.gate_sc_off, static_cast<size_t>(n_ff) * (n_embd / group_size) * 2u);
            fill_scales(lay.up_sc_off, static_cast<size_t>(n_ff) * (n_embd / group_size) * 2u);
            fill_scales(lay.down_sc_off, static_cast<size_t>(n_embd) * (n_ff / group_size) * 2u);
        }
        if (::pwrite(fd, exp_tmp.data(), exp_bytes, static_cast<off_t>(e) * static_cast<off_t>(exp_bytes)) !=
            static_cast<ssize_t>(exp_bytes)) {
            std::perror("pwrite test pack");
            ::close(fd);
            return false;
        }
    }

    const int32_t lru_slots = 16;
    MetalExpertPool pool;
    pool.init(dev, exp_bytes, lru_slots);

    id<MTLBuffer> buf_slots = [dev newBufferWithLength:static_cast<size_t>(n_experts_test) * sizeof(int32_t) options:MTLResourceStorageModeShared];
    int32_t* h_slots = static_cast<int32_t*>([buf_slots contents]);
    std::fill(h_slots, h_slots + n_experts_test, -1);

    id<MTLBuffer> buf_signs_in = [dev newBufferWithBytes:signs_in.data() length:signs_in.size() options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_signs_mid = [dev newBufferWithBytes:signs_mid.data() length:signs_mid.size() options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_lut_g = [dev newBufferWithBytes:lut_g.data() length:lut_g.size() * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_lut_u = [dev newBufferWithBytes:lut_u.data() length:lut_u.size() * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_lut_d = [dev newBufferWithBytes:lut_d.data() length:lut_d.size() * 2u options:MTLResourceStorageModeShared];

    std::vector<float> h_x(static_cast<size_t>(n_embd));
    for (int i = 0; i < n_embd; ++i) h_x[i] = ((next_u32() & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;

    id<MTLBuffer> buf_x = [dev newBufferWithBytes:h_x.data() length:h_x.size() * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_x_rot = [dev newBufferWithLength:static_cast<size_t>(n_embd) * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_act = [dev newBufferWithLength:static_cast<size_t>(top_k) * static_cast<size_t>(n_ff) * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_act_rot = [dev newBufferWithLength:static_cast<size_t>(top_k) * static_cast<size_t>(n_ff) * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_out = [dev newBufferWithLength:static_cast<size_t>(top_k) * static_cast<size_t>(n_embd) * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_ids = [dev newBufferWithLength:static_cast<size_t>(top_k) * sizeof(int32_t) options:MTLResourceStorageModeShared];

    auto encode_layer_ops = [&](id<MTLComputeCommandEncoder> enc) {
        H64Params hp_in{n_embd, 1};
        [enc setComputePipelineState:pso_h64_f32];
        [enc setBuffer:buf_x offset:0 atIndex:0];
        [enc setBuffer:buf_signs_in offset:0 atIndex:1];
        [enc setBuffer:buf_x_rot offset:0 atIndex:2];
        [enc setBytes:&hp_in length:sizeof(hp_in) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_embd / 64), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        KernelParams kp_gu{};
        kp_gu.n_experts = n_experts_test;
        kp_gu.top_k = top_k;
        kp_gu.n_rows = n_ff;
        kp_gu.n_cols = n_embd;
        kp_gu.group_size = group_size;
        kp_gu.fused_gate_up = 1;
        kp_gu.clamp_limit = kFiniteClampFallback;
        kp_gu.exp_bytes = exp_bytes;
        if (mode == kMode2p00Bit) {
            auto lay = compute_layout20(n_ff, n_embd, group_size);
            kp_gu.g_off0 = lay.gate_c_off; kp_gu.g_sc_off = lay.gate_sc_off;
            kp_gu.u_off0 = lay.up_c_off;   kp_gu.u_sc_off = lay.up_sc_off;
        } else {
            auto lay = compute_layout15(n_ff, n_embd, group_size);
            kp_gu.g_off0 = lay.gate_lo_off; kp_gu.g_off1 = lay.gate_hi_off; kp_gu.g_sc_off = lay.gate_sc_off;
            kp_gu.u_off0 = lay.up_lo_off;   kp_gu.u_off1 = lay.up_hi_off;   kp_gu.u_sc_off = lay.up_sc_off;
        }
        const NSUInteger gx_gu = static_cast<NSUInteger>((n_ff + kSimdGroupsPerTg * kRowsPerSimd - 1) / (kSimdGroupsPerTg * kRowsPerSimd));
        [enc setComputePipelineState:(mode == kMode2p00Bit ? pso_vq20 : pso_vq15)];
        [enc setBuffer:buf_x_rot offset:0 atIndex:0];
        [enc setBuffer:pool.buf offset:0 atIndex:1];
        [enc setBuffer:buf_slots offset:0 atIndex:2];
        [enc setBuffer:buf_lut_g offset:0 atIndex:3];
        [enc setBuffer:buf_lut_u offset:0 atIndex:4];
        [enc setBuffer:buf_ids offset:0 atIndex:5];
        [enc setBuffer:buf_act offset:0 atIndex:6];
        [enc setBytes:&kp_gu length:sizeof(kp_gu) atIndex:7];
        [enc setThreadgroupMemoryLength:static_cast<NSUInteger>(n_embd) * 2u atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(gx_gu, static_cast<NSUInteger>(top_k), 1)
            threadsPerThreadgroup:MTLSizeMake(kThreadsPerTg, 1, 1)];

        H64Params hp_mid{n_ff, top_k};
        [enc setComputePipelineState:pso_h64_f16];
        [enc setBuffer:buf_act offset:0 atIndex:0];
        [enc setBuffer:buf_signs_mid offset:0 atIndex:1];
        [enc setBuffer:buf_act_rot offset:0 atIndex:2];
        [enc setBytes:&hp_mid length:sizeof(hp_mid) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_ff / 64), static_cast<NSUInteger>(top_k), 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        KernelParams kp_dn = kp_gu;
        kp_dn.n_rows = n_embd;
        kp_dn.n_cols = n_ff;
        kp_dn.fused_gate_up = 0;
        if (mode == kMode2p00Bit) {
            auto lay = compute_layout20(n_ff, n_embd, group_size);
            kp_dn.g_off0 = lay.down_c_off; kp_dn.g_sc_off = lay.down_sc_off;
        } else {
            auto lay = compute_layout15(n_ff, n_embd, group_size);
            kp_dn.g_off0 = lay.down_lo_off; kp_dn.g_off1 = lay.down_hi_off; kp_dn.g_sc_off = lay.down_sc_off;
        }
        const NSUInteger gx_dn = static_cast<NSUInteger>((n_embd + kSimdGroupsPerTg * kRowsPerSimd - 1) / (kSimdGroupsPerTg * kRowsPerSimd));
        [enc setComputePipelineState:(mode == kMode2p00Bit ? pso_vq20 : pso_vq15)];
        [enc setBuffer:buf_act_rot offset:0 atIndex:0];
        [enc setBuffer:pool.buf offset:0 atIndex:1];
        [enc setBuffer:buf_slots offset:0 atIndex:2];
        [enc setBuffer:buf_lut_d offset:0 atIndex:3];
        [enc setBuffer:buf_lut_d offset:0 atIndex:4];
        [enc setBuffer:buf_ids offset:0 atIndex:5];
        [enc setBuffer:buf_out offset:0 atIndex:6];
        [enc setBytes:&kp_dn length:sizeof(kp_dn) atIndex:7];
        [enc setThreadgroupMemoryLength:static_cast<NSUInteger>(n_ff) * 2u atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(gx_dn, static_cast<NSUInteger>(top_k), 1)
            threadsPerThreadgroup:MTLSizeMake(kThreadsPerTg, 1, 1)];
    };

    uint64_t evictions = 0;
    auto run_layer_step = [&](const std::vector<int32_t>& e_ids) {
        std::memcpy([buf_ids contents], e_ids.data(), static_cast<size_t>(top_k) * sizeof(int32_t));
        std::vector<int32_t> pinned_now;
        for (int e : e_ids) {
            if (h_slots[e] >= 0) {
                pool.pinned[h_slots[e]] = 1;
                pool.ref_bit[h_slots[e]] = 1;
                pinned_now.push_back(h_slots[e]);
            }
        }
        for (int e : e_ids) {
            if (h_slots[e] >= 0) continue;
            bool ev = false;
            int32_t sl = pool.allocate_or_evict(e, h_slots, ev);
            if (ev) ++evictions;
            pool.pinned[sl] = 1;
            pinned_now.push_back(sl);
            ssize_t r = ::pread(fd, pool.base + static_cast<size_t>(sl) * exp_bytes, exp_bytes,
                                static_cast<off_t>(e) * static_cast<off_t>(exp_bytes));
            if (r != static_cast<ssize_t>(exp_bytes)) std::abort();
            h_slots[e] = sl;
        }

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_layer_ops(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        for (int32_t sl : pinned_now) pool.pinned[sl] = 0;
    };

    std::vector<int32_t> ids0(static_cast<size_t>(top_k));
    for (int i = 0; i < top_k; ++i) ids0[i] = i;
    auto tc0 = std::chrono::steady_clock::now();
    run_layer_step(ids0);
    double ms_cold = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();

    std::vector<float> y_cold(static_cast<size_t>(top_k) * static_cast<size_t>(n_embd));
    std::memcpy(y_cold.data(), [buf_out contents], y_cold.size() * sizeof(float));

    std::vector<uint8_t> e0_blob(exp_bytes);
    if (::pread(fd, e0_blob.data(), exp_bytes, 0) != static_cast<ssize_t>(exp_bytes)) std::abort();
    auto ref_e0 = cpu_ref_expert(h_x, signs_in, signs_mid, lut_g, lut_u, lut_d, e0_blob.data(), mode, n_ff, n_embd, group_size, kFiniteClampFallback);
    double dot = 0.0, na = 0.0, nb = 0.0, max_ref_err = 0.0;
    for (int i = 0; i < n_embd; ++i) {
        double a = y_cold[i], b = ref_e0[i];
        dot += a * b; na += a * a; nb += b * b;
        max_ref_err = std::max(max_ref_err, std::fabs(a - b));
    }
    double ref_cos = dot / std::sqrt(std::max(1e-30, na * nb));

    for (int base = top_k; base + top_k <= n_experts_test; base += top_k) {
        std::vector<int32_t> idsb(static_cast<size_t>(top_k));
        for (int i = 0; i < top_k; ++i) idsb[i] = base + i;
        run_layer_step(idsb);
    }
    run_layer_step(ids0);
    std::vector<float> y_reload(y_cold.size());
    std::memcpy(y_reload.data(), [buf_out contents], y_reload.size() * sizeof(float));
    double max_reload_diff = 0.0;
    for (size_t i = 0; i < y_cold.size(); ++i) {
        max_reload_diff = std::max<double>(max_reload_diff, std::fabs(y_cold[i] - y_reload[i]));
    }

    for (int i = 0; i < kBenchWarmupIters; ++i) run_layer_step(ids0);
    auto tw0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kBenchMeasureIters; ++i) run_layer_step(ids0);
    double ms_warm_1l_sync =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count() / kBenchMeasureIters;

    constexpr int kFullModelWarmupIters = 3;
    constexpr int kFullModelMeasureIters = 10;
    auto run_full_model_single_cb = [&](double& gpu_ms_out) -> double {
        auto t0 = std::chrono::steady_clock::now();
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int l = 0; l < n_layers_model; ++l) {
                encode_layer_ops(enc);
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            double g0 = [cb GPUStartTime];
            double g1 = [cb GPUEndTime];
            gpu_ms_out = (g1 > g0) ? ((g1 - g0) * 1000.0) : 0.0;
        }
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    double dummy_gpu = 0.0;
    for (int i = 0; i < kFullModelWarmupIters; ++i) run_full_model_single_cb(dummy_gpu);
    double sum_full_wall_ms = 0.0;
    double sum_full_gpu_ms = 0.0;
    for (int i = 0; i < kFullModelMeasureIters; ++i) {
        double gms = 0.0;
        sum_full_wall_ms += run_full_model_single_cb(gms);
        sum_full_gpu_ms += gms;
    }
    const double ms_full_wall = sum_full_wall_ms / kFullModelMeasureIters;
    const double ms_full_gpu = sum_full_gpu_ms / kFullModelMeasureIters;

    double nocache_1exp_ms = 0.0;
    double nocache_ssd_gbs = 0.0;
    {
        int fd_nc = ::open(pack_path, O_RDONLY);
        if (fd_nc >= 0) {
            ::fcntl(fd_nc, F_NOCACHE, 1);
            constexpr int kNocacheReads = 16;
            auto ts0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kNocacheReads; ++i) {
                int e = i % n_experts_test;
                ssize_t r = ::pread(fd_nc, pool.base, exp_bytes,
                                    static_cast<off_t>(e) * static_cast<off_t>(exp_bytes));
                if (r != static_cast<ssize_t>(exp_bytes)) std::abort();
            }
            double total_nc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            nocache_1exp_ms = total_nc_ms / kNocacheReads;
            nocache_ssd_gbs = (static_cast<double>(exp_bytes) / 1e9) / (nocache_1exp_ms / 1e3);
            ::close(fd_nc);
        }
    }

    const double bytes_read_per_token =
        static_cast<double>(n_layers_model) * static_cast<double>(top_k) * static_cast<double>(exp_bytes);
    const double eff_gbs = (bytes_read_per_token / 1e9) / (ms_full_wall / 1e3);
    const double ffn_only_tps = 1000.0 / ms_full_wall;
    const double miss_experts_95 = 0.05 * static_cast<double>(n_layers_model) * static_cast<double>(top_k);
    const double lru95_full_ms = ms_full_wall + miss_experts_95 * nocache_1exp_ms;
    const double lru95_ffn_tps = 1000.0 / lru95_full_ms;

    bool pass = (ref_cos >= kMinRefCosine && max_reload_diff == 0.0 && evictions > 0);
    rec_out.model_tag = model_tag;
    rec_out.mode = mode;
    rec_out.n_layers_model = n_layers_model;
    rec_out.n_ff = n_ff;
    rec_out.n_embd = n_embd;
    rec_out.top_k = top_k;
    rec_out.exp_mib = exp_bytes / (1024.0 * 1024.0);
    rec_out.ref_cos = ref_cos;
    rec_out.max_ref_err = max_ref_err;
    rec_out.evictions = evictions;
    rec_out.max_reload_diff = max_reload_diff;
    rec_out.cold_8exp_ms = ms_cold;
    rec_out.nocache_1exp_ssd_ms = nocache_1exp_ms;
    rec_out.nocache_ssd_gbs = nocache_ssd_gbs;
    rec_out.warm_1l_sync_ms = ms_warm_1l_sync;
    rec_out.warm_full_wall_ms = ms_full_wall;
    rec_out.warm_full_gpu_ms = ms_full_gpu;
    rec_out.warm_eff_gbs = eff_gbs;
    rec_out.warm_ffn_tps = ffn_only_tps;
    rec_out.lru95_full_ms = lru95_full_ms;
    rec_out.lru95_ffn_tps = lru95_ffn_tps;
    rec_out.pass = pass;

    std::printf(
        "[KISN_V6_METAL %s mode=%u FF=%d D=%d k=%d | %.2f MiB/exp]\n"
        "  ref_cos=%.6f (max_err=%.2e) | evictions=%llu | reload_diff=%.2e -> %s\n"
        "  1L_sync=%.3f ms | %dL_singleCB wall=%.1f ms (GPU=%.1f ms, %.1f GB/s eff, FFN ceiling=%.1f tok/s)\n"
        "  F_NOCACHE SSD: %.2f ms/exp (%.2f GB/s) | 95%%-hit LRU %dL=%.1f ms (%.1f tok/s FFN)\n",
        model_tag, mode, n_ff, n_embd, top_k, rec_out.exp_mib,
        ref_cos, max_ref_err, static_cast<unsigned long long>(evictions), max_reload_diff, pass ? "PASS" : "FAIL",
        ms_warm_1l_sync, n_layers_model, ms_full_wall, ms_full_gpu, eff_gbs, ffn_only_tps,
        nocache_1exp_ms, nocache_ssd_gbs, n_layers_model, lru95_full_ms, lru95_ffn_tps);

    ::close(fd);
    ::unlink(pack_path);
    return pass;
}
#endif  // KISN_V6_METAL_STANDALONE_TEST

}  // namespace kisn_v6_metal

// ============================================================================
// ggml-metal 公開エントリポイント: GGML_OP_UNIT_MOE 実行
// ============================================================================
#ifndef KISN_V6_METAL_STANDALONE_TEST
extern "C" void* ggml_metal_unit_moe(ggml_metal_device_t dev_ctx, struct ggml_tensor* dst) {
    using namespace kisn_v6_metal;
    MetalEngineState& s = metal_engine_state();
    std::lock_guard<std::mutex> lk(s.mu);
    ensure_metal_initialized_locked(s, dev_ctx);

    const int32_t il = dst->op_params[0];
    float clamp_limit = 0.0f;
    std::memcpy(&clamp_limit, &dst->op_params[1], sizeof(float));
    if (!std::isfinite(clamp_limit) || clamp_limit <= 0.0f) {
        clamp_limit = kFiniteClampFallback;
    }
    const int32_t phase = dst->op_params[2];

    // phase == 2 (BEGIN/END overlap の END 側): src[0] の結果を dst へ Blit 転送する
    if (phase == kPhaseEnd) {
        const ggml_tensor* src0 = dst->src[0];
        ggml_metal_buffer_id s_bid = metal_tensor_buf_id(src0);
        ggml_metal_buffer_id d_bid = metal_tensor_buf_id(dst);
        const size_t nbytes = ggml_nbytes(dst);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [s.queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:KISN_BRIDGE_MTL_BUF(s_bid.metal)
                    sourceOffset:s_bid.offs
                        toBuffer:KISN_BRIDGE_MTL_BUF(d_bid.metal)
               destinationOffset:d_bid.offs
                            size:nbytes];
            [blit endEncoding];
            [cb commit];
            return KISN_RETAIN_TO_VOID(cb);
        }
    }

    if (il < 0 || il >= s.n_layers_span || !s.layers[il].valid) {
        std::fprintf(stderr, "[KISN_V6_METAL] FATAL: invalid layer il=%d\n", il);
        std::abort();
    }

    const ggml_tensor* x_t = dst->src[0];
    const ggml_tensor* ids_t = dst->src[1];
    const int n_embd = static_cast<int>(x_t->ne[0]);
    const int n_tok = static_cast<int>(x_t->ne[1]);
    const int top_k = static_cast<int>(ids_t->ne[0]);
    if (n_embd != s.n_embd || top_k <= 0 || top_k > kMaxTopK || static_cast<int>(ids_t->ne[1]) != n_tok) {
        std::fprintf(stderr, "[KISN_V6_METAL] FATAL shape mismatch: x=[%d,%d] ids=[%d,%d] expected D=%d\n",
                     n_embd, n_tok, top_k, static_cast<int>(ids_t->ne[1]), s.n_embd);
        std::abort();
    }

    ggml_metal_buffer_id x_bid = metal_tensor_buf_id(x_t);
    ggml_metal_buffer_id ids_bid = metal_tensor_buf_id(ids_t);
    ggml_metal_buffer_id dst_bid = metal_tensor_buf_id(dst);

    id<MTLBuffer> x_mtl = KISN_BRIDGE_MTL_BUF(x_bid.metal);
    id<MTLBuffer> ids_mtl = KISN_BRIDGE_MTL_BUF(ids_bid.metal);
    id<MTLBuffer> dst_mtl = KISN_BRIDGE_MTL_BUF(dst_bid.metal);

    // 呼び出し元 ggml_metal_graph_compute が直前の CommandBuffer を wait 済み。
    // Shared バッファならゼロコピー直読み、Private バッファなら ggml_metal_buffer_get_tensor で読出す。
    const size_t total_pairs = static_cast<size_t>(n_tok) * static_cast<size_t>(top_k);
    std::vector<int32_t> host_ids(total_pairs);
    void* ids_ptr = [ids_mtl contents];
    if (ids_ptr != nullptr) {
        std::memcpy(host_ids.data(),
                    static_cast<const uint8_t*>(ids_ptr) + ids_bid.offs,
                    total_pairs * sizeof(int32_t));
    } else {
        ggml_backend_buffer_t ibuf = ids_t->view_src ? ids_t->view_src->buffer : ids_t->buffer;
        ggml_metal_buffer_get_tensor(static_cast<ggml_metal_buffer_t>(ibuf->context),
                                     ids_t, host_ids.data(), 0, total_pairs * sizeof(int32_t));
    }

    const MetalLayerMeta& lm = s.layers[il];
    const bool is_mode20 = (lm.mode == kMode2p00Bit);
    MetalExpertPool& pool = is_mode20 ? s.pool20 : s.pool15;
    std::vector<int32_t>& prev_pins = is_mode20 ? s.prev_pinned_20 : s.prev_pinned_15;
    const size_t exp_bytes = pool.slot_bytes;
    int32_t* layer_slots = s.h_slot_of + static_cast<size_t>(il) * static_cast<size_t>(s.n_experts);
    const size_t layer_slots_byte_off = static_cast<size_t>(il) * static_cast<size_t>(s.n_experts) * sizeof(int32_t);

    // 1 チャンクで必要なユニーク Expert 数がプール容量の半分を超えないようトークン数を制限
    const int safe_chunk_tok = std::max(1, std::min(kMaxChunkTokens, std::max(1, pool.n_slots / (2 * top_k))));

    id<MTLCommandBuffer> final_cb = nil;
    for (int t0 = 0; t0 < n_tok; t0 += safe_chunk_tok) {
        const int tc = std::min(safe_chunk_tok, n_tok - t0);
        const int n_pairs = tc * top_k;
        const int pair_start = t0 * top_k;

        // 先行コマンドバッファの完了を確認し、旧ピンを解除してから新チャンクをピン留め・退去する
        release_prev_pins_locked(s);

        std::vector<int32_t> uniq_exps;
        uniq_exps.reserve(static_cast<size_t>(n_pairs));
        for (int p = 0; p < n_pairs; ++p) {
            int32_t e = host_ids[static_cast<size_t>(pair_start + p)];
            if (e >= 0 && e < s.n_experts) uniq_exps.push_back(e);
        }
        std::sort(uniq_exps.begin(), uniq_exps.end());
        uniq_exps.erase(std::unique(uniq_exps.begin(), uniq_exps.end()), uniq_exps.end());

        // 1) すでに常駐済みの Expert を先にピン留め（同一チャンク内での誤退去を防ぐ）
        std::vector<std::pair<int32_t, int32_t>> misses;  // (e_id, dst_slot)
        for (int32_t e : uniq_exps) {
            int32_t sl = layer_slots[e];
            if (sl >= 0) {
                pool.pinned[sl] = 1;
                pool.ref_bit[sl] = 1;
                prev_pins.push_back(sl);
                ++s.stat_hits;
            }
        }
        // 2) 未常駐 Expert に CLOCK-LRU スロットを割当て、並列 pread / TCP 受信する
        for (int32_t e : uniq_exps) {
            if (layer_slots[e] >= 0) continue;
            bool ev = false;
            const int32_t key = (il << 12) | e;
            int32_t sl = pool.allocate_or_evict_multilayer(key, s.h_slot_of, s.n_experts, ev);
            if (ev) ++s.stat_evictions;
            pool.pinned[sl] = 1;
            prev_pins.push_back(sl);
            misses.push_back({e, sl});
            ++s.stat_misses;
        }

        if (!misses.empty()) {
            const auto tm0 = std::chrono::steady_clock::now();
            if (misses.size() == 1) {
                fetch_expert_into_metal_pool(
                    s, 0, il, misses[0].first,
                    pool.base + static_cast<size_t>(misses[0].second) * exp_bytes, exp_bytes);
            } else {
                const int nt = std::min<int>(kMetalFetchThreads, static_cast<int>(misses.size()));
                std::atomic<size_t> next_idx{0};
                std::vector<std::thread> workers;
                workers.reserve(static_cast<size_t>(nt));
                for (int w = 0; w < nt; ++w) {
                    workers.emplace_back([&, w]() {
                        while (true) {
                            size_t idx = next_idx.fetch_add(1);
                            if (idx >= misses.size()) break;
                            fetch_expert_into_metal_pool(
                                s, w, il, misses[idx].first,
                                pool.base + static_cast<size_t>(misses[idx].second) * exp_bytes, exp_bytes);
                        }
                    });
                }
                for (auto& th : workers) th.join();
            }
            for (const auto& m : misses) {
                layer_slots[m.first] = m.second;
            }
            s.stat_miss_io_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tm0).count();
        }

        // チャンク用 ids を Shared バッファへコピー
        std::memcpy([s.buf_ids contents],
                    host_ids.data() + pair_start,
                    static_cast<size_t>(n_pairs) * sizeof(int32_t));

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [s.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // 1) H64(x * signs_in) : [tc, n_embd] F32 -> F16
            H64Params hp_in{s.n_embd, tc};
            [enc setComputePipelineState:s.pso_h64_f32];
            [enc setBuffer:x_mtl offset:(x_bid.offs + static_cast<size_t>(t0) * static_cast<size_t>(s.n_embd) * sizeof(float)) atIndex:0];
            [enc setBuffer:lm.buf_meta offset:lm.signs_in_off atIndex:1];
            [enc setBuffer:s.buf_x_rot offset:0 atIndex:2];
            [enc setBytes:&hp_in length:sizeof(hp_in) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(s.n_embd / kHadamardBlockSize),
                                                  static_cast<NSUInteger>(tc), 1)
                threadsPerThreadgroup:MTLSizeMake(kSimdWidth, 1, 1)];

            // 2) Gate + Up Fused H64-VQ + SiLU/Clamp -> buf_act [n_pairs, n_ff] F16
            KernelParams kp_gu{};
            kp_gu.n_experts = s.n_experts;
            kp_gu.top_k = top_k;
            kp_gu.n_rows = s.n_ff;
            kp_gu.n_cols = s.n_embd;
            kp_gu.group_size = s.group_size;
            kp_gu.fused_gate_up = 1;
            kp_gu.clamp_limit = clamp_limit;
            kp_gu.exp_bytes = exp_bytes;
            if (is_mode20) {
                kp_gu.g_off0 = s.lay20.gate_c_off; kp_gu.g_sc_off = s.lay20.gate_sc_off;
                kp_gu.u_off0 = s.lay20.up_c_off;   kp_gu.u_sc_off = s.lay20.up_sc_off;
            } else {
                kp_gu.g_off0 = s.lay15.gate_lo_off; kp_gu.g_off1 = s.lay15.gate_hi_off; kp_gu.g_sc_off = s.lay15.gate_sc_off;
                kp_gu.u_off0 = s.lay15.up_lo_off;   kp_gu.u_off1 = s.lay15.up_hi_off;   kp_gu.u_sc_off = s.lay15.up_sc_off;
            }
            const NSUInteger gx_gu = static_cast<NSUInteger>(
                (s.n_ff + kSimdGroupsPerTg * kRowsPerSimd - 1) / (kSimdGroupsPerTg * kRowsPerSimd));
            [enc setComputePipelineState:(is_mode20 ? s.pso_vq20 : s.pso_vq15)];
            [enc setBuffer:s.buf_x_rot offset:0 atIndex:0];
            [enc setBuffer:pool.buf offset:0 atIndex:1];
            [enc setBuffer:s.buf_slot_of offset:layer_slots_byte_off atIndex:2];
            [enc setBuffer:lm.buf_meta offset:lm.lut_g_off atIndex:3];
            [enc setBuffer:lm.buf_meta offset:lm.lut_u_off atIndex:4];
            [enc setBuffer:s.buf_ids offset:0 atIndex:5];
            [enc setBuffer:s.buf_act offset:0 atIndex:6];
            [enc setBytes:&kp_gu length:sizeof(kp_gu) atIndex:7];
            [enc setThreadgroupMemoryLength:static_cast<NSUInteger>(s.n_embd) * 2u atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(gx_gu, static_cast<NSUInteger>(n_pairs), 1)
                threadsPerThreadgroup:MTLSizeMake(kThreadsPerTg, 1, 1)];

            // 3) H64(act * signs_mid) : [n_pairs, n_ff] F16 -> F16
            H64Params hp_mid{s.n_ff, n_pairs};
            [enc setComputePipelineState:s.pso_h64_f16];
            [enc setBuffer:s.buf_act offset:0 atIndex:0];
            [enc setBuffer:lm.buf_meta offset:lm.signs_mid_off atIndex:1];
            [enc setBuffer:s.buf_act_rot offset:0 atIndex:2];
            [enc setBytes:&hp_mid length:sizeof(hp_mid) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(s.n_ff / kHadamardBlockSize),
                                                  static_cast<NSUInteger>(n_pairs), 1)
                threadsPerThreadgroup:MTLSizeMake(kSimdWidth, 1, 1)];

            // 4) Down H64-VQ -> dst [n_pairs, n_embd] F32
            KernelParams kp_dn = kp_gu;
            kp_dn.n_rows = s.n_embd;
            kp_dn.n_cols = s.n_ff;
            kp_dn.fused_gate_up = 0;
            if (is_mode20) {
                kp_dn.g_off0 = s.lay20.down_c_off; kp_dn.g_sc_off = s.lay20.down_sc_off;
            } else {
                kp_dn.g_off0 = s.lay15.down_lo_off; kp_dn.g_off1 = s.lay15.down_hi_off; kp_dn.g_sc_off = s.lay15.down_sc_off;
            }
            const NSUInteger gx_dn = static_cast<NSUInteger>(
                (s.n_embd + kSimdGroupsPerTg * kRowsPerSimd - 1) / (kSimdGroupsPerTg * kRowsPerSimd));
            [enc setComputePipelineState:(is_mode20 ? s.pso_vq20 : s.pso_vq15)];
            [enc setBuffer:s.buf_act_rot offset:0 atIndex:0];
            [enc setBuffer:pool.buf offset:0 atIndex:1];
            [enc setBuffer:s.buf_slot_of offset:layer_slots_byte_off atIndex:2];
            [enc setBuffer:lm.buf_meta offset:lm.lut_d_off atIndex:3];
            [enc setBuffer:lm.buf_meta offset:lm.lut_d_off atIndex:4];
            [enc setBuffer:s.buf_ids offset:0 atIndex:5];
            [enc setBuffer:dst_mtl
                    offset:(dst_bid.offs + static_cast<size_t>(pair_start) * static_cast<size_t>(s.n_embd) * sizeof(float))
                   atIndex:6];
            [enc setBytes:&kp_dn length:sizeof(kp_dn) atIndex:7];
            [enc setThreadgroupMemoryLength:static_cast<NSUInteger>(s.n_ff) * 2u atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(gx_dn, static_cast<NSUInteger>(n_pairs), 1)
                threadsPerThreadgroup:MTLSizeMake(kThreadsPerTg, 1, 1)];

            [enc endEncoding];
            [cb commit];
            s.last_cb = KISN_MRC_RETAIN(cb);
            final_cb = cb;
        }
    }

    ++s.stat_calls;
    static const uint64_t report_every = []() -> uint64_t {
        const char* v = std::getenv("LLAMA_UNIT_GPU_H64_REPORT");
        return (v && std::atoll(v) > 0) ? static_cast<uint64_t>(std::atoll(v)) : 400ULL;
    }();
    if (s.stat_calls % report_every == 0) {
        const uint64_t tot = s.stat_hits + s.stat_misses;
        const double hit_pct = (tot > 0) ? (100.0 * static_cast<double>(s.stat_hits) / static_cast<double>(tot)) : 0.0;
        std::fprintf(
            stderr,
            "[KISN_V6_METAL] calls=%llu hits=%llu misses=%llu (hit=%.2f%%) ev=%llu miss_io=%.2fs (p20=%d/%d p15=%d/%d)\n",
            static_cast<unsigned long long>(s.stat_calls),
            static_cast<unsigned long long>(s.stat_hits),
            static_cast<unsigned long long>(s.stat_misses),
            hit_pct,
            static_cast<unsigned long long>(s.stat_evictions),
            s.stat_miss_io_s,
            s.pool20.used_slots, s.pool20.n_slots,
            s.pool15.used_slots, s.pool15.n_slots);
    }

    return final_cb ? KISN_RETAIN_TO_VOID(final_cb) : nullptr;
}
#endif  // !KISN_V6_METAL_STANDALONE_TEST

#ifdef KISN_V6_METAL_STANDALONE_TEST
int main(int argc, char** argv) {
    using namespace kisn_v6_metal;
    std::string json_out_path;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--json") == 0) {
            json_out_path = argv[i + 1];
        }
    }
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            std::fprintf(stderr, "[KISN_V6_METAL] No Metal GPU device found.\n");
            return 2;
        }
        const double max_ws_gib = static_cast<double>([dev recommendedMaxWorkingSetSize]) / (1024.0 * 1024.0 * 1024.0);
        const double max_buf_gib = static_cast<double>([dev maxBufferLength]) / (1024.0 * 1024.0 * 1024.0);
        std::printf(
            "=== KISNnoichigeki V6 Metal Engine Self-Test ===\n"
            "  Device : %s | unified=%d | maxWorkingSet=%.2f GiB | maxBuf=%.2f GiB\n",
            [[dev name] UTF8String],
            [dev hasUnifiedMemory] ? 1 : 0,
            max_ws_gib,
            max_buf_gib);

        NSError* err = nil;
        NSString* src = [NSString stringWithUTF8String:kMetalKernelSource];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
        }
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            std::fprintf(stderr, "[KISN_V6_METAL] MSL compile error: %s\n", [[err localizedDescription] UTF8String]);
            return 3;
        }

        auto make_pso = [&](NSString* fn) -> id<MTLComputePipelineState> {
            id<MTLFunction> f = [lib newFunctionWithName:fn];
            if (!f) { std::fprintf(stderr, "Missing Metal kernel %s\n", [fn UTF8String]); std::abort(); }
            NSError* pe = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:f error:&pe];
            if (!pso) { std::fprintf(stderr, "PSO error %s: %s\n", [fn UTF8String], [[pe localizedDescription] UTF8String]); std::abort(); }
            return pso;
        };

        id<MTLCommandQueue> queue = [dev newCommandQueue];
        auto pso_h64_f32 = make_pso(@"kernel_h64_f32_to_f16");
        auto pso_h64_f16 = make_pso(@"kernel_h64_f16_to_f16");
        auto pso_vq15 = make_pso(@"kernel_h64vq_1p50_lru_single");
        auto pso_vq20 = make_pso(@"kernel_h64vq_2p00_lru_single");

        std::vector<MetalBenchRecord> recs(3);
        bool ok1 = run_metal_model_verification(
            dev, queue, pso_h64_f32, pso_h64_f16, pso_vq15, pso_vq20,
            "DeepSeek-V4.1-552B", kMode1p50Bit, 40, 40, 2304, 5120, 256, 8, recs[0]);
        bool ok2 = run_metal_model_verification(
            dev, queue, pso_h64_f32, pso_h64_f16, pso_vq15, pso_vq20,
            "DeepSeek-V4.1-552B", kMode2p00Bit, 40, 40, 2304, 5120, 256, 8, recs[1]);
        bool ok3 = run_metal_model_verification(
            dev, queue, pso_h64_f32, pso_h64_f16, pso_vq15, pso_vq20,
            "LingSante-3.1-560B", kMode2p00Bit, 40, 68, 1280, 4096, 256, 8, recs[2]);

        if (!json_out_path.empty()) {
            FILE* fp = std::fopen(json_out_path.c_str(), "w");
            if (fp) {
                std::fprintf(fp, "{\n  \"device\": \"%s\",\n  \"unified_memory\": %s,\n  \"max_working_set_gib\": %.3f,\n  \"max_buffer_gib\": %.3f,\n  \"results\": [\n",
                             [[dev name] UTF8String], [dev hasUnifiedMemory] ? "true" : "false", max_ws_gib, max_buf_gib);
                for (size_t i = 0; i < recs.size(); ++i) {
                    const auto& r = recs[i];
                    std::fprintf(
                        fp,
                        "    {\"model\": \"%s\", \"mode\": %u, \"n_layers\": %d, \"n_ff\": %d, \"n_embd\": %d, \"top_k\": %d, "
                        "\"exp_mib\": %.3f, \"ref_cos\": %.6f, \"max_ref_err\": %.6e, \"evictions\": %llu, \"reload_diff\": %.6e, "
                        "\"warm_1l_sync_ms\": %.4f, \"warm_full_wall_ms\": %.3f, \"warm_full_gpu_ms\": %.3f, \"warm_eff_gbs\": %.2f, "
                        "\"warm_ffn_tps\": %.2f, \"nocache_1exp_ssd_ms\": %.3f, \"nocache_ssd_gbs\": %.3f, "
                        "\"lru95_full_ms\": %.3f, \"lru95_ffn_tps\": %.2f, \"pass\": %s}%s\n",
                        r.model_tag.c_str(), r.mode, r.n_layers_model, r.n_ff, r.n_embd, r.top_k,
                        r.exp_mib, r.ref_cos, r.max_ref_err, static_cast<unsigned long long>(r.evictions), r.max_reload_diff,
                        r.warm_1l_sync_ms, r.warm_full_wall_ms, r.warm_full_gpu_ms, r.warm_eff_gbs,
                        r.warm_ffn_tps, r.nocache_1exp_ssd_ms, r.nocache_ssd_gbs,
                        r.lru95_full_ms, r.lru95_ffn_tps, r.pass ? "true" : "false",
                        (i + 1 < recs.size()) ? "," : "");
                }
                std::fprintf(fp, "  ]\n}\n");
                std::fclose(fp);
                std::printf("  Saved JSON -> %s\n", json_out_path.c_str());
            }
        }

        std::printf("=== ALL 3 METAL V6 TESTS: %s ===\n", (ok1 && ok2 && ok3) ? "PASS" : "FAIL");
        return (ok1 && ok2 && ok3) ? 0 : 1;
    }
}
#endif  // KISN_V6_METAL_STANDALONE_TEST
