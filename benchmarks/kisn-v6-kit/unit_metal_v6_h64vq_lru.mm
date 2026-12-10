// ============================================================================
// KISNnoichigeki V6 — Apple Silicon Metal H64-VQ (1.5b / 2.0b) + CLOCK-LRU Engine
// ============================================================================
// 責務 (Responsibility):
//   - Apple Silicon (M1/M2/M3/M4 Pro/Max/Ultra) の統合メモリ (MTLResourceStorageModeShared)
//     上で、CUDA 版 `unit_gpu_v6_h64vq_lru.cu` と完全バイナリ互換の `KISNH64V` パック
//     (DeepSeek-V4.1 552B mode=15/20, LingSante-3.1-flash 560B mode=20 等) を
//     ゼロコピー実行する Metal H64-VQ + Expert-On-Demand CLOCK-LRU エンジンを提供する。
//   - 64 GB Mac（M1 Max 400 GB/s 等）で 40 GiB LRU + 内蔵 NVMe により
//     552B 本人の 1.5-bit 自己ドラフターを外部ドラフターノードとして動作させる中核カーネル。
//   - 単体ビルド時に CPU 厳密参照比較・CLOCK-LRU 強制退去 bit-exact 再読込テスト・
//     実機 Apple Silicon Metal GPU 速度計測（DeepSeek 552B / LingSante 560B 両形状）を実行する。
//
// ここでは扱わないこと (Out of Scope):
//   - llama.cpp ggml-metal グラフ全体へのフック結合や HTTP サーバ層（次段の統合責務）。
//   - オフライン H64-VQ パック変換（`convert_h64vq_v6.py` の責務）。
// ============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace kisn_v6_metal {

// ---- 名前付き定数（単位付き）: CUDA 版 unit_gpu_v6_h64vq_lru.cu と完全一致 ----
static constexpr int kSimdWidth = 32;
static constexpr int kSimdGroupsPerTg = 8;
static constexpr int kThreadsPerTg = kSimdWidth * kSimdGroupsPerTg;  // 256 threads
static constexpr int kRowsPerSimd = 2;

static constexpr uint32_t kMode1p50Bit = 15;
static constexpr uint32_t kMode2p00Bit = 20;

static constexpr int kBenchWarmupIters = 10;
static constexpr int kBenchMeasureIters = 50;
static constexpr double kMinRefCosine = 0.9999;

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

// ---- Apple Silicon 統合メモリ CLOCK-LRU プール ----
struct MetalExpertPool {
    size_t slot_bytes = 0;
    int32_t n_slots = 0;
    int32_t used_slots = 0;
    int32_t clock_hand = 0;
    id<MTLBuffer> buf = nil;
    uint8_t* base = nullptr;   // MTLResourceStorageModeShared: CPU/GPU 同一物理メモリ!
    std::vector<int32_t> owner_key;
    std::vector<uint8_t> ref_bit;
    std::vector<uint8_t> pinned;

    void init(id<MTLDevice> dev, size_t bytes_per_slot, int32_t num_slots) {
        slot_bytes = bytes_per_slot;
        n_slots = num_slots;
        used_slots = 0;
        clock_hand = 0;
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

    int32_t allocate_or_evict(int32_t new_key, int32_t* slot_of, bool& did_evict) {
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
            int32_t old_e = owner_key[sl];
            if (old_e >= 0) slot_of[old_e] = -1;
            owner_key[sl] = new_key;
            ref_bit[sl] = 1;
            did_evict = true;
            return sl;
        }
        std::fprintf(stderr, "[KISN_V6_METAL] FATAL: all %d LRU slots pinned\n", n_slots);
        std::abort();
    }
};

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

// ---- 単体自己テスト＆実機ベンチマーク実行（任意モデル形状: DS41 552B / LingSante 560B） ----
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

    // 疑似 KISNH64V ディスクファイルを生成（実運用と同じ pread オンデマンド経路を検証）
    // macOS UBC（Unified Buffer Cache）への事前居座りを防ぐため、書込側から F_NOCACHE を有効化する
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

    // テスト用 Expert (n_experts_test 個) を連続ブロブでディスク書き出し
    std::vector<uint8_t> exp_tmp(exp_bytes);
    for (int e = 0; e < n_experts_test; ++e) {
        for (size_t b = 0; b < exp_bytes; ++b) exp_tmp[b] = static_cast<uint8_t>(next_u32() & 0xFFu);
        // FP16 スケール領域だけ非 NaN/非 Inf の妥当な小スケール値で上書きする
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

    // 意図的に狭い CLOCK-LRU (16 slots < n_experts_test=40) を確保して強制退去＆再読込を検証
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

    // 4段カーネルを既存の ComputeCommandEncoder にエンコードする共通ヘルパー
    // (実推論では全層を1つの CommandBuffer にまとめて投入し、層ごとの sync バブルを消す)
    auto encode_layer_ops = [&](id<MTLComputeCommandEncoder> enc) {
        // 1) H64(x * signs_in)
        H64Params hp_in{n_embd, 1};
        [enc setComputePipelineState:pso_h64_f32];
        [enc setBuffer:buf_x offset:0 atIndex:0];
        [enc setBuffer:buf_signs_in offset:0 atIndex:1];
        [enc setBuffer:buf_x_rot offset:0 atIndex:2];
        [enc setBytes:&hp_in length:sizeof(hp_in) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_embd / 64), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        // 2) Gate+Up Fused H64-VQ
        KernelParams kp_gu{};
        kp_gu.n_experts = n_experts_test;
        kp_gu.top_k = top_k;
        kp_gu.n_rows = n_ff;
        kp_gu.n_cols = n_embd;
        kp_gu.group_size = group_size;
        kp_gu.fused_gate_up = 1;
        kp_gu.clamp_limit = 1e30f;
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

        // 3) H64(act * signs_mid)
        H64Params hp_mid{n_ff, top_k};
        [enc setComputePipelineState:pso_h64_f16];
        [enc setBuffer:buf_act offset:0 atIndex:0];
        [enc setBuffer:buf_signs_mid offset:0 atIndex:1];
        [enc setBuffer:buf_act_rot offset:0 atIndex:2];
        [enc setBytes:&hp_mid length:sizeof(hp_mid) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_ff / 64), static_cast<NSUInteger>(top_k), 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        // 4) Down H64-VQ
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

    // Stage 1: Cold load experts 0..7 + CPU 厳密参照比較
    std::vector<int32_t> ids0(static_cast<size_t>(top_k));
    for (int i = 0; i < top_k; ++i) ids0[i] = i;
    auto tc0 = std::chrono::steady_clock::now();
    run_layer_step(ids0);
    double ms_cold = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();

    std::vector<float> y_cold(static_cast<size_t>(top_k) * static_cast<size_t>(n_embd));
    std::memcpy(y_cold.data(), [buf_out contents], y_cold.size() * sizeof(float));

    // Expert 0 を CPU 厳密参照で検算
    std::vector<uint8_t> e0_blob(exp_bytes);
    if (::pread(fd, e0_blob.data(), exp_bytes, 0) != static_cast<ssize_t>(exp_bytes)) std::abort();
    auto ref_e0 = cpu_ref_expert(h_x, signs_in, signs_mid, lut_g, lut_u, lut_d, e0_blob.data(), mode, n_ff, n_embd, group_size, 1e30f);
    double dot = 0.0, na = 0.0, nb = 0.0, max_ref_err = 0.0;
    for (int i = 0; i < n_embd; ++i) {
        double a = y_cold[i], b = ref_e0[i];
        dot += a * b; na += a * a; nb += b * b;
        max_ref_err = std::max(max_ref_err, std::fabs(a - b));
    }
    double ref_cos = dot / std::sqrt(std::max(1e-30, na * nb));

    // Stage 2: 強制 CLOCK-LRU 退去 (experts 8..39 を走査) -> experts 0..7 を再読込して bit-exact 一致検査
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

    // Stage 3a: ウォーム状態 (100% UMA ヒット) の1層単独同期ベンチマーク
    for (int i = 0; i < kBenchWarmupIters; ++i) run_layer_step(ids0);
    auto tw0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kBenchMeasureIters; ++i) run_layer_step(ids0);
    double ms_warm_1l_sync =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count() / kBenchMeasureIters;

    // Stage 3b: 実推論同等（全 n_layers_model 層を 1 つの CommandBuffer に投入・同期1回）
    //           これにより層ごとの waitUntilCompleted バブルを除いた真の Metal GPU 帯域と速度を実測する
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

    // Stage 4: macOS F_NOCACHE 直接 NVMe 読込（OS ページキャッシュを無効化した実 SSD オンデマンド実測）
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
    // 64 GB Mac 40 GiB LRU の代表的 95% ヒット率（5% ミスを F_NOCACHE 実 SSD 読込）を加味した FFN 実効時間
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

}  // namespace kisn_v6_metal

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
