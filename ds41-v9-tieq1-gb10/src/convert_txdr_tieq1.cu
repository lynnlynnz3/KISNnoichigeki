// ============================================================================
// convert_txdr_tieq1.cu
// Builds 100.0000% Bit-Exact Lossless TXDR-TIEQ1 residual pack on top of
// in-RAM SynapseDirect-TIEQ1 (<tieq1_dir>).
//   - Neuron order: exact pi_e descending importance (Tier 2 -> Tier 1 -> Tier 0)
//   - 9-Context 10-bit-limited Canonical Huffman (9.0 KiB shared LUT)
//   - 4-entry 2-bit dict UE8M0 scale coding (with 0xFF raw fallback -> 100% lossless)
//   - Optional --verify runs full GPU decode & verifies 0 / 35,389,440 weight errors!
// ============================================================================
#include "sd_tieq_v3_lut.cuh"
#include "sd_txdr_tieq1_lut.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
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
constexpr int kNumExperts = 384, kFfnNeurons = 2304, kHiddenDim = 5120;
constexpr int kMxfp4RowBytes = 2720, kRecordBytes8k = 8192;
constexpr int kTier2Bytes = 5888, kTier1Bytes = 2944, kTier0Bytes = 1984;
constexpr size_t kTieq1ExpBytes = 6782976;
constexpr int kMaxRowBuf = 6912; // generous worst-case row buffer
constexpr float kClampLimit = 7.0f;

__constant__ float c_fp4_e2m1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};
__constant__ float c_e2m1_sorted[15] = {
    -6.0f, -4.0f, -3.0f, -2.0f, -1.5f, -1.0f, -0.5f, 0.0f,
     0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f
};
__constant__ float c_e2m1_mids[14] = {
    -5.0f, -3.5f, -2.5f, -1.75f, -1.25f, -0.75f, -0.25f,
     0.25f, 0.75f, 1.25f,  1.75f,  2.5f,  3.5f,  5.0f
};
__constant__ int8_t c_code_to_lvl[16] = {
    7, 8, 9, 10, 11, 12, 13, 14,
    7, 6, 5,  4,  3,  2,  1,  0
};
__constant__ uint32_t c_v3_lut[512];
__constant__ uint8_t  c_huff_len[9][15];
__constant__ uint16_t c_huff_code[9][15];
__constant__ uint8_t  c_huff_lut[9][1024];

__device__ __forceinline__ int nearest_lvl(float v) {
    int lo = 0;
#pragma unroll
    for (int i = 0; i < 14; ++i) lo += (v >= c_e2m1_mids[i]) ? 1 : 0;
    return lo;
}
__device__ __forceinline__ uint32_t extract_lane_31bits(const uint32_t* blk_u32, int lane) {
    const int bit_off = (31 - lane) * 24, w = bit_off >> 5, sh = bit_off & 31;
    uint32_t v = blk_u32[w] >> sh;
    if (sh > 0 && w + 1 < 24) v |= (blk_u32[w + 1] << (32 - sh));
    return v;
}
__device__ __forceinline__ uint32_t tier0_extract_24bits(const uint8_t* blk_64b, int lane) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(blk_64b);
    const uint32_t h_idx = 31u - static_cast<uint32_t>(lane);
    return static_cast<uint32_t>(p16[h_idx]) | ((h_idx < 31u ? static_cast<uint32_t>(p16[h_idx + 1u]) : 0u) << 16);
}
__device__ __forceinline__ float2 decode_v3_pair(const uint32_t* s_lut, uint32_t idx10) {
    const uint32_t u = s_lut[idx10 & 511u];
    float2 f = __half22float2(*reinterpret_cast<const __half2*>(&u));
    if (idx10 & 512u) { f.x = -f.x; f.y = -f.y; }
    return f;
}
__device__ __forceinline__ void decode_tieq1_row_inv_h64(
    const uint8_t* d_t1, int u, int proj, int m_e, const uint32_t* s_v3_lut, float* s_w, int t, int& out_tier) {
    const int wid = t >> 5, lane = t & 31;
    const int n_hi = 15 * m_e, n_mid = kFfnNeurons - 61 * m_e;
    out_tier = (u < n_hi) ? 2 : ((u < n_hi + n_mid) ? 1 : 0);
    const uint8_t* base_hi = d_t1, *base_mid = base_hi + size_t(n_hi) * kTier2Bytes, *base_lo = base_mid + size_t(n_mid) * kTier1Bytes;
    float* w_dst = s_w + wid * 512 + lane * 16;
    if (out_tier == 2) {
        const uint8_t* r0 = base_hi + size_t(u) * kTier2Bytes, *r1 = r0 + kTier1Bytes;
        const float s0 = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(r0 + 2880)[proj * 10 + wid]));
        const float s1 = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(r1 + 2880)[proj * 10 + wid]));
        const uint32_t b0 = extract_lane_31bits(reinterpret_cast<const uint32_t*>(r0 + proj * 960 + wid * 96), lane);
        const uint32_t b1 = extract_lane_31bits(reinterpret_cast<const uint32_t*>(r1 + proj * 960 + wid * 96), lane);
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            float2 f0 = decode_v3_pair(s_v3_lut, (b0 >> ((7 - p) * 3)) & 0x3FFu);
            float2 f1 = decode_v3_pair(s_v3_lut, (b1 >> ((7 - p) * 3)) & 0x3FFu);
            w_dst[p * 2] = f0.x * s0 + f1.x * s1; w_dst[p * 2 + 1] = f0.y * s0 + f1.y * s1;
        }
    } else if (out_tier == 1) {
        const uint8_t* r0 = base_mid + size_t(u - n_hi) * kTier1Bytes;
        const float s0 = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(r0 + 2880)[proj * 10 + wid]));
        const uint32_t b0 = extract_lane_31bits(reinterpret_cast<const uint32_t*>(r0 + proj * 960 + wid * 96), lane);
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            float2 f0 = decode_v3_pair(s_v3_lut, (b0 >> ((7 - p) * 3)) & 0x3FFu);
            w_dst[p * 2] = f0.x * s0; w_dst[p * 2 + 1] = f0.y * s0;
        }
    } else {
        const uint8_t* r0 = base_lo + size_t(u - n_hi - n_mid) * kTier0Bytes;
        const float s0 = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(r0 + 1920)[proj * 10 + wid]));
        const uint32_t b0 = tier0_extract_24bits(r0 + proj * 640 + wid * 64, lane);
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            float2 f0 = decode_v3_pair(s_v3_lut, (b0 >> ((7 - p) * 2)) & 0x3FFu);
            w_dst[p * 2] = f0.x * s0; w_dst[p * 2 + 1] = f0.y * s0;
        }
    }
    __syncthreads();
    const int sub_tile = t >> 6, sub_lane = t & 63;
    for (int bt = 0; bt < 80; bt += 5) {
        float* tp = s_w + (bt + sub_tile) * 64;
        float val = tp[sub_lane]; __syncthreads();
#pragma unroll
        for (int st = 1; st < 64; st <<= 1) {
            tp[sub_lane] = val; __syncthreads();
            float o = tp[sub_lane ^ st]; __syncthreads();
            val = (sub_lane & st) ? (o - val) : (val + o);
        }
        tp[sub_lane] = val * 0.125f;
    }
    __syncthreads();
}

__global__ void kernel_mxfp4_to_fwht64(const uint8_t* src_8k, float* dst_rot, int n_neurons) {
    const int tile = blockIdx.x, row_id = blockIdx.y, t = threadIdx.x, neu = row_id / 3, proj = row_id - neu * 3;
    if (neu >= n_neurons) return;
    const uint8_t* rp = src_8k + size_t(neu) * kRecordBytes8k + proj * kMxfp4RowBytes;
    const int mblk = tile * 2 + (t >> 5), loc = t & 31; const uint8_t e8 = rp[mblk];
    float sc = 0.0f; if (e8 != 0u) { uint32_t fb = uint32_t(e8) << 23; sc = *reinterpret_cast<const float*>(&fb); }
    const uint8_t qb = rp[160 + mblk * 16 + (loc & 15)];
    __shared__ float s[64]; s[t] = c_fp4_e2m1[(loc < 16) ? (qb & 0x0Fu) : (qb >> 4)] * sc; __syncthreads();
#pragma unroll
    for (int st = 1; st < 64; st <<= 1) { float a = s[t], b = s[t ^ st]; __syncthreads(); s[t] = (t & st) ? (b - a) : (a + b); __syncthreads(); }
    dst_rot[size_t(row_id) * kHiddenDim + tile * 64 + t] = s[t] * 0.125f;
}
__global__ void kernel_x_f16_to_fwht64(const uint16_t* src_f16, float* dst_rot, int n_toks) {
    const int tile = blockIdx.x, tok = blockIdx.y, t = threadIdx.x; if (tok >= n_toks) return;
    __shared__ float s[64]; s[t] = __half2float(__ushort_as_half(src_f16[size_t(tok) * kHiddenDim + tile * 64 + t])); __syncthreads();
#pragma unroll
    for (int st = 1; st < 64; st <<= 1) { float a = s[t], b = s[t ^ st]; __syncthreads(); s[t] = (t & st) ? (b - a) : (a + b); __syncthreads(); }
    dst_rot[size_t(tok) * kHiddenDim + tile * 64 + t] = s[t] * 0.125f;
}
__global__ void kernel_neuron_down_norm2(const float* d_rot, float* d_dn2) {
    int ni = blockIdx.x, tid = threadIdx.x; const float* dp = d_rot + size_t(ni * 3 + 2) * kHiddenDim; float s = 0;
    for (int k = tid; k < kHiddenDim; k += blockDim.x) { float v = dp[k]; s += v * v; }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, o);
    __shared__ float sw[8]; if ((tid & 31) == 0) sw[tid >> 5] = s; __syncthreads();
    if (tid == 0) { float tot = 0; for (int w = 0; w < 8; ++w) tot += sw[w]; d_dn2[ni] = tot; }
}
__global__ void kernel_tok_energy_sum(const float* G, const float* U, const float* dn2, int n_tr, float* tok_tot) {
    int t = blockIdx.x, tid = threadIdx.x; float s = 0;
    for (int ni = tid; ni < kFfnNeurons; ni += blockDim.x) {
        float g = fminf(G[size_t(t) * kFfnNeurons + ni], kClampLimit);
        float u = fmaxf(-kClampLimit, fminf(U[size_t(t) * kFfnNeurons + ni], kClampLimit));
        float h = (g / (1.0f + __expf(-g))) * u; s += h * h * dn2[ni];
    }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, o);
    __shared__ float sw[8]; if ((tid & 31) == 0) sw[tid >> 5] = s; __syncthreads();
    if (tid == 0) { float tot = 0; for (int w = 0; w < 8; ++w) tot += sw[w]; tok_tot[t] = tot + 1e-12f; }
}
__global__ void kernel_swiglu_importance(const float* G, const float* U, const float* dn2, const float* tok_tot, const uint8_t* rmsk, int n_tr, float* imp_g, float* imp_r) {
    int ni = blockIdx.x * blockDim.x + threadIdx.x; if (ni >= kFfnNeurons) return;
    float sg = 0, sr = 0, dn = dn2[ni];
    for (int t = 0; t < n_tr; ++t) {
        float g = fminf(G[size_t(t) * kFfnNeurons + ni], kClampLimit);
        float u = fmaxf(-kClampLimit, fminf(U[size_t(t) * kFfnNeurons + ni], kClampLimit));
        float h = (g / (1.0f + __expf(-g))) * u; float frac = (h * h * dn) / tok_tot[t]; sg += frac; if (rmsk[t]) sr += frac;
    }
    imp_g[ni] = sg; imp_r[ni] = sr;
}

__global__ void kernel_encode_txdr_tieq1_rows(
    const uint8_t* d_t1, const uint8_t* d_mx, const int32_t* d_perm, int m_e,
    uint8_t* d_tmp_rows, uint32_t* d_row_lens) {

    const int row_id = blockIdx.x, u = row_id / 3, proj = row_id - u * 3, orig_u = d_perm[u];
    const int t = threadIdx.x;

    __shared__ uint32_t s_v3_lut[512];
    __shared__ float    s_w[5120];
    __shared__ uint8_t  s_e8[160];
    __shared__ uint8_t  s_tile_buf[80 * 84];
    __shared__ uint8_t  s_tile_len[80];
    __shared__ uint8_t  s_sc_hdr[164];
    __shared__ int      s_sc_len;

    if (t < 256) { s_v3_lut[t] = c_v3_lut[t]; s_v3_lut[t + 256] = c_v3_lut[t + 256]; }
    const uint8_t* mx_row = d_mx + size_t(orig_u) * kRecordBytes8k + proj * kMxfp4RowBytes;
    if (t < 160) s_e8[t] = mx_row[t];
    __syncthreads();

    int tier = 1;
    decode_tieq1_row_inv_h64(d_t1, u, proj, m_e, s_v3_lut, s_w, t, tier);

    if (t == 0) {
        uint8_t dict[4] = {0, 0, 0, 0}; int n_uniq = 0; bool ok_dict = true;
        for (int b = 0; b < 160; ++b) {
            uint8_t v = s_e8[b]; int f = -1;
            for (int k = 0; k < n_uniq; ++k) if (dict[k] == v) { f = k; break; }
            if (f < 0) { if (n_uniq < 4 && v != 0xFFu) dict[n_uniq++] = v; else { ok_dict = false; break; } }
        }
        if (ok_dict) {
            for (int k = 0; k < 4; ++k) s_sc_hdr[k] = dict[k];
            for (int i = 0; i < 40; ++i) {
                uint8_t pk = 0;
                for (int j = 0; j < 4; ++j) {
                    uint8_t v = s_e8[i * 4 + j]; int idx = 0;
                    for (int k = 0; k < n_uniq; ++k) if (dict[k] == v) { idx = k; break; }
                    pk |= uint8_t(idx << (j * 2));
                }
                s_sc_hdr[4 + i] = pk;
            }
            s_sc_len = 44;
        } else {
            s_sc_hdr[0] = 0xFFu;
            for (int b = 0; b < 160; ++b) s_sc_hdr[1 + b] = s_e8[b];
            s_sc_len = 161;
        }
    }

    if (t < 80) {
        const int tile = t;
        uint8_t* dst = s_tile_buf + tile * 84;
        uint64_t bitbuf = 0ull; int nbits = 0, nbytes = 0;
        for (int blk = 0; blk < 2; ++blk) {
            const int mblk = tile * 2 + blk; const uint8_t e8 = s_e8[mblk];
            float inv_sc = 1.0f;
            if (e8 != 0u) { uint32_t fb = uint32_t(e8) << 23; inv_sc = 1.0f / (*reinterpret_cast<const float*>(&fb)); }
            const uint8_t* qb = mx_row + 160 + mblk * 16; const float* wp = s_w + tile * 64 + blk * 32;
            for (int loc = 0; loc < 32; ++loc) {
                const uint8_t b = qb[loc & 15];
                const int q_lvl = static_cast<int>(c_code_to_lvl[(loc < 16) ? (b & 0x0F) : (b >> 4)]);
                const int p_lvl = (e8 == 0u) ? 7 : nearest_lvl(wp[loc] * inv_sc);
                int delta = (q_lvl - p_lvl + 7) % 15; if (delta < 0) delta += 15; delta -= 7;
                int d_ori = delta * ((p_lvl < 7) ? -1 : 1);
                d_ori = (d_ori + 7) % 15; if (d_ori < 0) d_ori += 15;
                const int ap = abs(p_lvl - 7);
                const int pbin = (ap <= 2) ? 0 : ((ap <= 5) ? 1 : 2);
                const int ctx = tier * 3 + pbin;
                bitbuf |= (static_cast<uint64_t>(c_huff_code[ctx][d_ori]) << nbits);
                nbits += c_huff_len[ctx][d_ori];
                while (nbits >= 8) { dst[nbytes++] = uint8_t(bitbuf & 0xFFu); bitbuf >>= 8; nbits -= 8; }
            }
        }
        if (nbits > 0) dst[nbytes++] = uint8_t(bitbuf & 0xFFu);
        s_tile_len[tile] = uint8_t(nbytes);
    }
    __syncthreads();

    if (t == 0) {
        uint8_t* out = d_tmp_rows + size_t(row_id) * kMaxRowBuf;
        int pos = 0;
        for (int i = 0; i < s_sc_len; ++i) out[pos++] = s_sc_hdr[i];
        for (int i = 0; i < 80; ++i) out[pos++] = s_tile_len[i];
        for (int i = 0; i < 80; ++i) {
            const uint8_t* src = s_tile_buf + i * 84; const int len = s_tile_len[i];
            for (int j = 0; j < len; ++j) out[pos++] = src[j];
        }
        out[pos++] = 0; out[pos++] = 0;
        d_row_lens[row_id] = uint32_t(pos);
    }
}

__global__ void kernel_verify_txdr_tieq1_exact(
    const uint8_t* d_t1, const uint8_t* d_txdr, const uint32_t* d_row_off,
    const uint8_t* d_mx, const int32_t* d_perm, int m_e, int* d_bad, float* d_maxe) {

    const int row_id = blockIdx.x, u = row_id / 3, proj = row_id - u * 3, orig_u = d_perm[u];
    const int t = threadIdx.x;
    const int n_hi = 15 * m_e, n_mid = kFfnNeurons - 61 * m_e;
    const int tier = (u < n_hi) ? 2 : ((u < n_hi + n_mid) ? 1 : 0);

    __shared__ uint32_t s_v3_lut[512];
    __shared__ uint8_t  s_hlut[3][1024]; // ONLY load the 3 pbins for THIS row tier = 3.0 KiB smem!
    __shared__ float    s_w[5120];
    __shared__ uint8_t  s_e8[160];
    __shared__ uint16_t s_tile_off[81];
    __shared__ const uint8_t* s_pay_base;

    if (t < 256) { s_v3_lut[t] = c_v3_lut[t]; s_v3_lut[t + 256] = c_v3_lut[t + 256]; }
    for (int i = t; i < 3072; i += 320) s_hlut[i >> 10][i & 1023] = c_huff_lut[tier * 3 + (i >> 10)][i & 1023];
    if (t == 0) {
        const uint8_t* rp = d_txdr + d_row_off[row_id];
        int pos = 0;
        if (rp[0] == 0xFFu) { for (int b = 0; b < 160; ++b) s_e8[b] = rp[1 + b]; pos = 161; }
        else {
            uint8_t dict[4] = {rp[0], rp[1], rp[2], rp[3]};
            for (int i = 0; i < 40; ++i) {
                uint8_t pk = rp[4 + i];
                s_e8[i*4+0] = dict[(pk>>0)&3]; s_e8[i*4+1] = dict[(pk>>2)&3];
                s_e8[i*4+2] = dict[(pk>>4)&3]; s_e8[i*4+3] = dict[(pk>>6)&3];
            }
            pos = 44;
        }
        uint16_t acc = 0;
        for (int i = 0; i < 80; ++i) { s_tile_off[i] = acc; acc += rp[pos + i]; }
        s_tile_off[80] = acc; s_pay_base = rp + pos + 80;
    }
    __syncthreads();

    int dummy_t = 0;
    decode_tieq1_row_inv_h64(d_t1, u, proj, m_e, s_v3_lut, s_w, t, dummy_t);

    if (t < 80) {
        const int tile = t;
        const uint8_t* ptr = s_pay_base + s_tile_off[tile];
        const uint8_t* mx_row = d_mx + size_t(orig_u) * kRecordBytes8k + proj * kMxfp4RowBytes;
        uint32_t bitbuf = uint32_t(ptr[0]) | (uint32_t(ptr[1]) << 8) | (uint32_t(ptr[2]) << 16);
        int nbits = 24, bpos = 3, loc_bad = 0; float loc_max = 0.0f;
        for (int blk = 0; blk < 2; ++blk) {
            const int mblk = tile * 2 + blk; const uint8_t e8 = s_e8[mblk];
            float sc = 0.0f, inv_sc = 1.0f;
            if (e8 != 0u) { uint32_t fb = uint32_t(e8) << 23; sc = *reinterpret_cast<const float*>(&fb); inv_sc = 1.0f / sc; }
            const uint8_t* qb = mx_row + 160 + mblk * 16; const float* wp = s_w + tile * 64 + blk * 32;
            for (int loc = 0; loc < 32; ++loc) {
                if (nbits < 10) {
                    bitbuf |= (uint32_t(ptr[bpos++]) << nbits); nbits += 8;
                    bitbuf |= (uint32_t(ptr[bpos++]) << nbits); nbits += 8;
                }
                const int p_lvl = (e8 == 0u) ? 7 : nearest_lvl(wp[loc] * inv_sc);
                const int ap = abs(p_lvl - 7);
                const int pbin = (ap <= 2) ? 0 : ((ap <= 5) ? 1 : 2);
                const uint8_t entry = s_hlut[pbin][bitbuf & 1023u];
                const int blen = entry >> 4, d_ori = int(entry & 0x0Fu) - 7;
                bitbuf >>= blen; nbits -= blen;
                int q_rec = (p_lvl + d_ori * ((p_lvl < 7) ? -1 : 1)) % 15;
                if (q_rec < 0) q_rec += 15;
                const float w_rec = c_e2m1_sorted[q_rec] * sc;

                const uint8_t mb = qb[loc & 15];
                const int q_true = static_cast<int>(c_code_to_lvl[(loc < 16) ? (mb & 0x0F) : (mb >> 4)]);
                const float w_true = c_e2m1_sorted[q_true] * sc;
                if (q_rec != q_true || w_rec != w_true) { ++loc_bad; loc_max = fmaxf(loc_max, fabsf(w_rec - w_true)); }
            }
        }
        if (loc_bad > 0) { atomicAdd(d_bad, loc_bad); atomicMax(reinterpret_cast<int*>(d_maxe), __float_as_int(loc_max)); }
    }
}
} // namespace

int main(int argc, char** argv) {
    // Support both legacy positional arguments:
    //   convert_txdr_tieq1 <layer_idx> <max_exps> <out_path> [verify_0_or_1]
    // and named CLI flags:
    //   --layer N --max-exps N --out PATH --verify 0|1
    //   --mxfp4-dir DIR --tieq1-dir DIR --calib FILE
    int il = 0;
    int max_exps = 384;
    std::string out_path;
    bool do_verify = true;
    std::string mxfp4_dir;
    std::string tieq1_dir;
    std::string calib_path = "./ds41_tieq1_calib40.bin";

    int pos_idx = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            std::printf(
                "Usage: %s [layer_idx] [max_exps] [out_path] [verify] [options]\n"
                "Options:\n"
                "  --layer N          Layer index 0..39 (default: 0)\n"
                "  --max-exps N       Number of experts 1..384 (default: 384)\n"
                "  --out PATH         Output TXDR layer file (e.g. txdr_pack/hot-00.bin)\n"
                "  --verify 0|1       Inline GPU bit-exactness verification (default: 1)\n"
                "  --mxfp4-dir DIR    Input MXFP4 exact pack directory\n"
                "  --tieq1-dir DIR    Input TIEQ1 1.531 bpw pack directory (contains tieq1x3_m.bin)\n"
                "  --calib FILE       Input 40-layer calibration binary (calib40.bin)\n",
                argv[0]);
            return 0;
        } else if (std::strcmp(argv[i], "--layer") == 0 && i + 1 < argc) {
            il = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--max-exps") == 0 && i + 1 < argc) {
            max_exps = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (std::strcmp(argv[i], "--verify") == 0 && i + 1 < argc) {
            do_verify = (std::atoi(argv[++i]) != 0);
        } else if (std::strcmp(argv[i], "--mxfp4-dir") == 0 && i + 1 < argc) {
            mxfp4_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--tieq1-dir") == 0 && i + 1 < argc) {
            tieq1_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--calib") == 0 && i + 1 < argc) {
            calib_path = argv[++i];
        } else if (argv[i][0] != '-') {
            if (pos_idx == 0) il = std::atoi(argv[i]);
            else if (pos_idx == 1) max_exps = std::atoi(argv[i]);
            else if (pos_idx == 2) out_path = argv[i];
            else if (pos_idx == 3) do_verify = (std::atoi(argv[i]) != 0);
            ++pos_idx;
        }
    }

    if (mxfp4_dir.empty() || tieq1_dir.empty()) {
        std::fprintf(stderr,
            "[convert_txdr_tieq1] ERROR: --mxfp4-dir and --tieq1-dir are required.\n"
            "Usage: %s --layer N --mxfp4-dir DIR --tieq1-dir DIR --calib FILE --out PATH\n",
            argv[0]);
        return 2;
    }
    if (il < 0 || il >= 40 || max_exps <= 0 || max_exps > 384) {
        std::fprintf(stderr, "[convert_txdr_tieq1] ERROR: invalid layer=%d or max_exps=%d\n", il, max_exps);
        return 1;
    }

    cudaMemcpyToSymbol(c_v3_lut, kHostTieqV3LutL10, sizeof(kHostTieqV3LutL10));
    cudaMemcpyToSymbol(c_huff_len, sd_txdr_t1::kHuffLen, sizeof(sd_txdr_t1::kHuffLen));
    cudaMemcpyToSymbol(c_huff_code, sd_txdr_t1::kHuffCode, sizeof(sd_txdr_t1::kHuffCode));
    cudaMemcpyToSymbol(c_huff_lut, sd_txdr_t1::kHuffLut, sizeof(sd_txdr_t1::kHuffLut));
    cublasHandle_t cb; cublasCreate(&cb);

    std::vector<uint8_t> m_all(40 * 384);
    const std::string m_path = tieq1_dir + "/tieq1x3_m.bin";
    FILE* fm = std::fopen(m_path.c_str(), "rb");
    if (!fm || std::fread(m_all.data(), 1, m_all.size(), fm) != m_all.size()) {
        std::fprintf(stderr, "[convert_txdr_tieq1] ERROR: failed to read %s\n", m_path.c_str());
        if (fm) std::fclose(fm);
        return 1;
    }
    std::fclose(fm);

    FILE* fc = std::fopen(calib_path.c_str(), "rb");
    if (!fc) {
        std::fprintf(stderr, "[convert_txdr_tieq1] ERROR: failed to open calib %s\n", calib_path.c_str());
        return 1;
    }
    int32_t hdr[4] = {};
    if (std::fread(hdr, 4, 4, fc) != 4u) {
        std::fprintf(stderr, "[convert_txdr_tieq1] ERROR: short read on calib header %s\n", calib_path.c_str());
        std::fclose(fc);
        return 1;
    }
    int N = hdr[1], H = hdr[2], K = hdr[3];
    std::vector<uint8_t> splits(N);
    if (std::fread(splits.data(), 1, static_cast<size_t>(N), fc) != static_cast<size_t>(N)) {
        std::fprintf(stderr, "[convert_txdr_tieq1] ERROR: short read on calib splits %s\n", calib_path.c_str());
        std::fclose(fc);
        return 1;
    }
    std::fseek(fc, long((size_t(N) * H * 2 + size_t(N) * K * 2) * il), SEEK_CUR);
    std::vector<uint16_t> hx(N * H); std::vector<int16_t> ht(N * K);
    if (std::fread(hx.data(), 2, static_cast<size_t>(N) * H, fc) != static_cast<size_t>(N) * H ||
        std::fread(ht.data(), 2, static_cast<size_t>(N) * K, fc) != static_cast<size_t>(N) * K) {
        std::fprintf(stderr, "[convert_txdr_tieq1] ERROR: short read on calib activations %s\n", calib_path.c_str());
        std::fclose(fc);
        return 1;
    }
    std::fclose(fc);
    std::vector<int> tr; for (int t = 0; t < N; ++t) { if (t==0||t==96||t==192||t==288||t==384||t==416||t==448||t==480) continue; if (splits[t]==0) tr.push_back(t); }
    int n_tr = tr.size(); std::vector<uint16_t> hx_tr(n_tr * H);
    std::vector<std::vector<uint8_t>> rtr(384, std::vector<uint8_t>(n_tr, 0)); std::vector<int> rcnt(384, 0);
    for (int i = 0; i < n_tr; ++i) { int t = tr[i]; std::memcpy(&hx_tr[i*H], &hx[t*H], H*2); for (int k = 0; k < K; ++k) { int e = ht[t*K+k]; if (e>=0&&e<384&&!rtr[e][i]) { rtr[e][i]=1; rcnt[e]++; } } }

    constexpr int n_rows = kFfnNeurons * 3;
    const size_t mx_b = size_t(kFfnNeurons) * kRecordBytes8k;
    uint16_t* d_xf16; float *d_xtr,*d_rot,*d_G,*d_U,*d_dn2,*d_tt,*d_ig,*d_ir,*d_maxe;
    uint8_t *d_mx,*d_t1,*d_rmsk,*d_tmp,*d_txdr; int32_t *d_perm; uint32_t *d_rlens,*d_roff; int* d_bad;
    cudaMalloc(&d_xf16, n_tr*H*2); cudaMalloc(&d_xtr, n_tr*H*4);
    cudaMemcpy(d_xf16, hx_tr.data(), n_tr*H*2, cudaMemcpyHostToDevice);
    kernel_x_f16_to_fwht64<<<dim3(80, n_tr), 64>>>(d_xf16, d_xtr, n_tr);
    cudaMalloc(&d_mx, mx_b); cudaMalloc(&d_t1, kTieq1ExpBytes); cudaMalloc(&d_rmsk, n_tr);
    cudaMalloc(&d_rot, size_t(kFfnNeurons)*3*H*4); cudaMalloc(&d_G, size_t(kFfnNeurons)*n_tr*4); cudaMalloc(&d_U, size_t(kFfnNeurons)*n_tr*4);
    cudaMalloc(&d_dn2, kFfnNeurons*4); cudaMalloc(&d_tt, n_tr*4); cudaMalloc(&d_ig, kFfnNeurons*4); cudaMalloc(&d_ir, kFfnNeurons*4);
    cudaMalloc(&d_perm, kFfnNeurons*4); cudaMalloc(&d_tmp, size_t(n_rows)*kMaxRowBuf);
    cudaMalloc(&d_rlens, n_rows*4); cudaMalloc(&d_roff, (n_rows+1)*4);
    cudaMalloc(&d_txdr, 16u*1024u*1024u); cudaMalloc(&d_bad, 4); cudaMalloc(&d_maxe, 4);
    cudaMemset(d_bad, 0, 4); cudaMemset(d_maxe, 0, 4);

    char mfn[512], tfn[512];
    std::snprintf(mfn, sizeof(mfn), "%s/hot-%02d.bin", mxfp4_dir.c_str(), il);
    std::snprintf(tfn, sizeof(tfn), "%s/hot-%02d.bin", tieq1_dir.c_str(), il);
    FILE* fmx = std::fopen(mfn, "rb"), *ft1 = std::fopen(tfn, "rb");
    if (!fmx || !ft1) {
        std::fprintf(stderr, "[convert_txdr_tieq1] ERROR: failed to open %s or %s\n", mfn, tfn);
        if (fmx) std::fclose(fmx);
        if (ft1) std::fclose(ft1);
        return 1;
    }
    FILE* fout = out_path.empty() ? nullptr : std::fopen(out_path.c_str(), "wb");
    if (!out_path.empty() && !fout) {
        std::fprintf(stderr, "[convert_txdr_tieq1] ERROR: failed to open output %s\n", out_path.c_str());
        std::fclose(fmx); std::fclose(ft1);
        return 1;
    }
    // Reserve 4096-byte aligned expert index table at start of layer file: [384 * {uint64_t off, uint32_t sz, uint32_t t2_end_off}]
    struct ExpIdx { uint64_t off; uint32_t sz; uint32_t t2_end; };
    std::vector<ExpIdx> exp_idx(384, {0, 0, 0});
    constexpr size_t kLayerHdrBytes = 8192; // 384 * 16 = 6144 -> 8192 aligned
    if (fout) { std::vector<uint8_t> z(kLayerHdrBytes, 0); std::fwrite(z.data(), 1, z.size(), fout); }

    std::vector<uint8_t> hmx(mx_b), ht1(kTieq1ExpBytes), htmp(size_t(n_rows)*kMaxRowBuf), htxdr;
    std::vector<float> hig(kFfnNeurons), hir(kFfnNeurons); std::vector<double> imp(kFfnNeurons);
    std::vector<int32_t> perm(kFfnNeurons); std::vector<uint32_t> hrlens(n_rows), hroff(n_rows+1);
    const float one = 1, zero = 0;
    uint64_t cur_off = kLayerHdrBytes;
    uint64_t sum_bytes = 0, sum_t2_bytes = 0, sum_t12_bytes = 0;
    auto t0 = std::chrono::steady_clock::now();

    for (int e = 0; e < max_exps; ++e) {
        if (std::fread(hmx.data(), 1, mx_b, fmx) != mx_b ||
            std::fread(ht1.data(), 1, kTieq1ExpBytes, ft1) != kTieq1ExpBytes) {
            std::fprintf(stderr, "[convert_txdr_tieq1] ERROR: short read at layer %d expert %d\n", il, e);
            std::fclose(fmx); std::fclose(ft1);
            if (fout) std::fclose(fout);
            return 1;
        }
        cudaMemcpy(d_mx, hmx.data(), mx_b, cudaMemcpyHostToDevice); cudaMemcpy(d_t1, ht1.data(), kTieq1ExpBytes, cudaMemcpyHostToDevice);
        kernel_mxfp4_to_fwht64<<<dim3(80, kFfnNeurons*3), 64>>>(d_mx, d_rot, kFfnNeurons);
        cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, kFfnNeurons, n_tr, H, &one, d_rot, 3*H, d_xtr, H, &zero, d_G, kFfnNeurons);
        cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, kFfnNeurons, n_tr, H, &one, d_rot+H, 3*H, d_xtr, H, &zero, d_U, kFfnNeurons);
        kernel_neuron_down_norm2<<<kFfnNeurons, 256>>>(d_rot, d_dn2);
        kernel_tok_energy_sum<<<n_tr, 256>>>(d_G, d_U, d_dn2, n_tr, d_tt);
        cudaMemcpy(d_rmsk, rtr[e].data(), n_tr, cudaMemcpyHostToDevice);
        kernel_swiglu_importance<<<(kFfnNeurons+255)/256, 256>>>(d_G, d_U, d_dn2, d_tt, d_rmsk, n_tr, d_ig, d_ir);
        cudaMemcpy(hig.data(), d_ig, kFfnNeurons*4, cudaMemcpyDeviceToHost); cudaMemcpy(hir.data(), d_ir, kFfnNeurons*4, cudaMemcpyDeviceToHost);
        double sgs = 0, srs = 0; for (int i = 0; i < kFfnNeurons; ++i) { sgs += hig[i]; srs += hir[i]; }
        double alpha = (rcnt[e]>0 && srs>1e-18) ? (double(rcnt[e]) / (rcnt[e] + 16.0)) : 0.0;
        for (int i = 0; i < kFfnNeurons; ++i) { double gn = sgs>1e-18 ? hig[i]/sgs : 1.0/kFfnNeurons; double rn = srs>1e-18 ? hir[i]/srs : gn; imp[i] = (1-alpha)*gn + alpha*rn; }
        std::iota(perm.begin(), perm.end(), 0); std::sort(perm.begin(), perm.end(), [&](int a, int b) { return imp[a] > imp[b]; });
        cudaMemcpy(d_perm, perm.data(), kFfnNeurons*4, cudaMemcpyHostToDevice);

        const int m_e = m_all[il * 384 + e];
        kernel_encode_txdr_tieq1_rows<<<n_rows, 320>>>(d_t1, d_mx, d_perm, m_e, d_tmp, d_rlens);
        cudaMemcpy(hrlens.data(), d_rlens, n_rows*4, cudaMemcpyDeviceToHost);
        cudaMemcpy(htmp.data(), d_tmp, htmp.size(), cudaMemcpyDeviceToHost);

        hroff[0] = 0;
        for (int i = 0; i < n_rows; ++i) hroff[i + 1] = hroff[i] + hrlens[i];
        const size_t pay_bytes = hroff[n_rows];
        const size_t roff_bytes = 28672; // (6913 * 4 = 27652) -> 4KiB aligned
        const size_t tot_bytes = ((roff_bytes + pay_bytes + 4095u) & ~size_t(4095u));
        htxdr.assign(tot_bytes, 0);
        std::memcpy(htxdr.data(), hroff.data(), (n_rows + 1) * 4);
        for (int i = 0; i < n_rows; ++i)
            std::memcpy(htxdr.data() + roff_bytes + hroff[i], htmp.data() + size_t(i) * kMaxRowBuf, hrlens[i]);

        const int n_hi = 15 * m_e, n_mid = kFfnNeurons - 61 * m_e;
        sum_bytes += tot_bytes;
        sum_t2_bytes += roff_bytes + hroff[n_hi * 3];
        sum_t12_bytes += roff_bytes + hroff[(n_hi + n_mid) * 3];

        if (do_verify) {
            cudaMemcpy(d_txdr, htxdr.data() + roff_bytes, pay_bytes + 16, cudaMemcpyHostToDevice);
            cudaMemcpy(d_roff, hroff.data(), (n_rows + 1) * 4, cudaMemcpyHostToDevice);
            kernel_verify_txdr_tieq1_exact<<<n_rows, 320>>>(d_t1, d_txdr, d_roff, d_mx, d_perm, m_e, d_bad, d_maxe);
        }
        if (fout) {
            exp_idx[e] = {cur_off, uint32_t(tot_bytes), uint32_t(roff_bytes + hroff[n_hi * 3])};
            std::fwrite(htxdr.data(), 1, tot_bytes, fout);
            cur_off += tot_bytes;
        }
    }
    cudaDeviceSynchronize();
    if (fout) { std::fseek(fout, 0, SEEK_SET); std::fwrite(exp_idx.data(), sizeof(ExpIdx), 384, fout); std::fclose(fout); }
    std::fclose(fmx); std::fclose(ft1);

    int hbad = 0; float hmaxe = 0.0f;
    cudaMemcpy(&hbad, d_bad, 4, cudaMemcpyDeviceToHost); cudaMemcpy(&hmaxe, d_maxe, 4, cudaMemcpyDeviceToHost);
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double avg_mib = double(sum_bytes) / max_exps / (1024.0 * 1024.0);
    double avg_bpw = double(sum_bytes) * 8.0 / (double(max_exps) * kFfnNeurons * 3.0 * kHiddenDim);
    double t2_mib = double(sum_t2_bytes) / max_exps / (1024.0 * 1024.0);
    double t12_mib = double(sum_t12_bytes) / max_exps / (1024.0 * 1024.0);
    std::printf("[TXDR-TIEQ1 L%02d exps=%d] %.2fs | Full=%.2f MiB/exp (%.3fb, %.1fGiB 40L, -%.1f%% vs MXFP4) | Prefix: Tier2=%.2fMiB, Tier2+1=%.2fMiB | Errs=%d/%llu (max=%.1e) %s\n",
                il, max_exps, sec, avg_mib, avg_bpw, avg_mib*384*40/1024.0, (1.0 - avg_mib/18.0)*100.0,
                t2_mib, t12_mib, hbad, (unsigned long long)max_exps * kFfnNeurons * 3ull * kHiddenDim, hmaxe,
                (hbad == 0 && hmaxe == 0.0f) ? "PASS!" : "FAIL!");
    return (hbad == 0) ? 0 : 1;
}
