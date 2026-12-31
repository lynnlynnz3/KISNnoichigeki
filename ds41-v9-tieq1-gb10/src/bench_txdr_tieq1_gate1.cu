// Gate-1 Analysis & Verification of Exact Lossless Residual on top of SynapseDirect-TIEQ1
// (<tieq1_dir>: Tier 2 3.06b / Tier 1 1.53b / Tier 0 1.03b)
#include "sd_tieq_v3_lut.cuh"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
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
constexpr float kClampLimit = 7.0f;

__constant__ float c_fp4_e2m1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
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
    const uint32_t lo16 = static_cast<uint32_t>(p16[h_idx]);
    const uint32_t hi16 = (h_idx < 31u) ? static_cast<uint32_t>(p16[h_idx + 1u]) : 0u;
    return lo16 | (hi16 << 16);
}
__device__ __forceinline__ float2 decode_v3_pair(const uint32_t* s_lut, uint32_t idx10) {
    const uint32_t u = s_lut[idx10 & 511u];
    float2 f = __half22float2(*reinterpret_cast<const __half2*>(&u));
    if (idx10 & 512u) { f.x = -f.x; f.y = -f.y; }
    return f;
}
__global__ void kernel_mxfp4_to_fwht64(const uint8_t* src_8k, float* dst_rot, int n_neurons) {
    const int tile = blockIdx.x, row_id = blockIdx.y, t = threadIdx.x;
    const int neu = row_id / 3, proj = row_id - neu * 3;
    if (neu >= n_neurons) return;
    const uint8_t* rp = src_8k + static_cast<size_t>(neu) * kRecordBytes8k + proj * kMxfp4RowBytes;
    const int mblk = tile * 2 + (t >> 5), loc = t & 31;
    const uint8_t e8 = rp[mblk];
    float sc = 0.0f;
    if (e8 != 0u) { uint32_t fb = static_cast<uint32_t>(e8) << 23; sc = *reinterpret_cast<const float*>(&fb); }
    const uint8_t qb = rp[160 + mblk * 16 + (loc & 15)];
    const uint32_t code = (loc < 16) ? (qb & 0x0Fu) : (qb >> 4);
    __shared__ float s[64];
    s[t] = c_fp4_e2m1[code] * sc; __syncthreads();
#pragma unroll
    for (int st = 1; st < 64; st <<= 1) { float a = s[t], b = s[t ^ st]; __syncthreads(); s[t] = (t & st) ? (b - a) : (a + b); __syncthreads(); }
    dst_rot[static_cast<size_t>(row_id) * kHiddenDim + tile * 64 + t] = s[t] * 0.125f;
}
__global__ void kernel_x_f16_to_fwht64(const uint16_t* src_f16, float* dst_rot, int n_toks) {
    const int tile = blockIdx.x, tok = blockIdx.y, t = threadIdx.x;
    if (tok >= n_toks) return;
    __shared__ float s[64];
    s[t] = __half2float(__ushort_as_half(src_f16[static_cast<size_t>(tok) * kHiddenDim + tile * 64 + t])); __syncthreads();
#pragma unroll
    for (int st = 1; st < 64; st <<= 1) { float a = s[t], b = s[t ^ st]; __syncthreads(); s[t] = (t & st) ? (b - a) : (a + b); __syncthreads(); }
    dst_rot[static_cast<size_t>(tok) * kHiddenDim + tile * 64 + t] = s[t] * 0.125f;
}
__global__ void kernel_neuron_down_norm2(const float* d_rot, float* d_dn2) {
    int ni = blockIdx.x, tid = threadIdx.x;
    const float* dp = d_rot + static_cast<size_t>(ni * 3 + 2) * kHiddenDim;
    float s = 0.0f; for (int k = tid; k < kHiddenDim; k += blockDim.x) { float v = dp[k]; s += v * v; }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, o);
    __shared__ float sw[8]; if ((tid & 31) == 0) sw[tid >> 5] = s; __syncthreads();
    if (tid == 0) { float tot = 0.0f; for (int w = 0; w < 8; ++w) tot += sw[w]; d_dn2[ni] = tot; }
}
__global__ void kernel_tok_energy_sum(const float* G, const float* U, const float* dn2, int n_tr, float* tok_tot) {
    int t = blockIdx.x, tid = threadIdx.x; float s = 0.0f;
    for (int ni = tid; ni < kFfnNeurons; ni += blockDim.x) {
        float g = fminf(G[static_cast<size_t>(t) * kFfnNeurons + ni], kClampLimit);
        float u = fmaxf(-kClampLimit, fminf(U[static_cast<size_t>(t) * kFfnNeurons + ni], kClampLimit));
        float h = (g / (1.0f + __expf(-g))) * u; s += h * h * dn2[ni];
    }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, o);
    __shared__ float sw[8]; if ((tid & 31) == 0) sw[tid >> 5] = s; __syncthreads();
    if (tid == 0) { float tot = 0.0f; for (int w = 0; w < 8; ++w) tot += sw[w]; tok_tot[t] = tot + 1e-12f; }
}
__global__ void kernel_swiglu_importance(const float* G, const float* U, const float* dn2, const float* tok_tot, const uint8_t* rmsk, int n_tr, float* imp_g, float* imp_r) {
    int ni = blockIdx.x * blockDim.x + threadIdx.x; if (ni >= kFfnNeurons) return;
    float sg = 0.0f, sr = 0.0f, dn = dn2[ni];
    for (int t = 0; t < n_tr; ++t) {
        float g = fminf(G[static_cast<size_t>(t) * kFfnNeurons + ni], kClampLimit);
        float u = fmaxf(-kClampLimit, fminf(U[static_cast<size_t>(t) * kFfnNeurons + ni], kClampLimit));
        float h = (g / (1.0f + __expf(-g))) * u; float frac = (h * h * dn) / tok_tot[t];
        sg += frac; if (rmsk[t]) sr += frac;
    }
    imp_g[ni] = sg; imp_r[ni] = sr;
}

// Decode TIEQ1x3 (all 3 tiers) -> inv-H64 -> accumulate exact per-(tier, p_lvl, delta) histogram!
// tier_id: 2 = Tier2 (3.06b), 1 = Tier1 (1.53b), 0 = Tier0 (1.03b)
__global__ void kernel_tieq1_residual_stats(
    const uint8_t* __restrict__ d_t1,
    const uint8_t* __restrict__ d_mx,
    const int32_t* __restrict__ d_perm,
    int m_e,
    unsigned long long* __restrict__ d_hist, // [3 tiers][15 p_lvl][15 delta]
    double* __restrict__ d_sig_err) {        // [3 tiers][2: sig, err]

    const int row_id = blockIdx.x; // 0..6911 (permuted neuron u, proj)
    const int u = row_id / 3, proj = row_id - u * 3;
    const int orig_u = d_perm[u];
    const int t = threadIdx.x, wid = t >> 5, lane = t & 31;
    const int n_hi = 15 * m_e, n_mid = kFfnNeurons - 61 * m_e;
    const int tier = (u < n_hi) ? 2 : ((u < n_hi + n_mid) ? 1 : 0);

    __shared__ uint32_t s_v3_lut[512];
    __shared__ float s_w[5120];
    if (t < 256) { s_v3_lut[t] = c_v3_lut[t]; s_v3_lut[t + 256] = c_v3_lut[t + 256]; }
    __syncthreads();

    const uint8_t* base_hi  = d_t1;
    const uint8_t* base_mid = base_hi  + static_cast<size_t>(n_hi)  * kTier2Bytes;
    const uint8_t* base_lo  = base_mid + static_cast<size_t>(n_mid) * kTier1Bytes;
    float* w_dst = s_w + wid * 512 + lane * 16;

    if (tier == 2) {
        const uint8_t* r0 = base_hi + static_cast<size_t>(u) * kTier2Bytes;
        const uint8_t* r1 = r0 + kTier1Bytes;
        const float s0 = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(r0 + 2880)[proj * 10 + wid]));
        const float s1 = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(r1 + 2880)[proj * 10 + wid]));
        const uint32_t b0 = extract_lane_31bits(reinterpret_cast<const uint32_t*>(r0 + proj * 960 + wid * 96), lane);
        const uint32_t b1 = extract_lane_31bits(reinterpret_cast<const uint32_t*>(r1 + proj * 960 + wid * 96), lane);
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float2 f0 = decode_v3_pair(s_v3_lut, (b0 >> ((7 - p) * 3)) & 0x3FFu);
            const float2 f1 = decode_v3_pair(s_v3_lut, (b1 >> ((7 - p) * 3)) & 0x3FFu);
            w_dst[p * 2 + 0] = f0.x * s0 + f1.x * s1;
            w_dst[p * 2 + 1] = f0.y * s0 + f1.y * s1;
        }
    } else if (tier == 1) {
        const uint8_t* r0 = base_mid + static_cast<size_t>(u - n_hi) * kTier1Bytes;
        const float s0 = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(r0 + 2880)[proj * 10 + wid]));
        const uint32_t b0 = extract_lane_31bits(reinterpret_cast<const uint32_t*>(r0 + proj * 960 + wid * 96), lane);
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float2 f0 = decode_v3_pair(s_v3_lut, (b0 >> ((7 - p) * 3)) & 0x3FFu);
            w_dst[p * 2 + 0] = f0.x * s0;
            w_dst[p * 2 + 1] = f0.y * s0;
        }
    } else {
        const uint8_t* r0 = base_lo + static_cast<size_t>(u - n_hi - n_mid) * kTier0Bytes;
        const float s0 = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(r0 + 1920)[proj * 10 + wid]));
        const uint32_t b0 = tier0_extract_24bits(r0 + proj * 640 + wid * 64, lane);
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float2 f0 = decode_v3_pair(s_v3_lut, (b0 >> ((7 - p) * 2)) & 0x3FFu);
            w_dst[p * 2 + 0] = f0.x * s0;
            w_dst[p * 2 + 1] = f0.y * s0;
        }
    }
    __syncthreads();

    // Inverse H64 FWHT
    const int sub_tile = t >> 6, sub_lane = t & 63;
    for (int base_tile = 0; base_tile < 80; base_tile += 5) {
        const int tile = base_tile + sub_tile;
        float* tp = s_w + tile * 64;
        float val = tp[sub_lane];
        __syncthreads();
#pragma unroll
        for (int st = 1; st < 64; st <<= 1) {
            tp[sub_lane] = val; __syncthreads();
            float other = tp[sub_lane ^ st]; __syncthreads();
            val = (sub_lane & st) ? (other - val) : (val + other);
        }
        tp[sub_lane] = val * 0.125f;
    }
    __syncthreads();

    // Compare against perm[u] row of Official MXFP4!
    if (t < 160) {
        const int mblk = t;
        const uint8_t* mx_row = d_mx + static_cast<size_t>(orig_u) * kRecordBytes8k + proj * kMxfp4RowBytes;
        const uint8_t e8 = mx_row[mblk];
        float sc = 0.0f, inv_sc = 1.0f;
        if (e8 != 0u) { uint32_t fb = static_cast<uint32_t>(e8) << 23; sc = *reinterpret_cast<const float*>(&fb); inv_sc = 1.0f / sc; }
        const uint8_t* qb = mx_row + 160 + mblk * 16;
        const float* wp = s_w + mblk * 32;
        double ls = 0.0, le = 0.0;
        for (int loc = 0; loc < 32; ++loc) {
            const uint8_t b = qb[loc & 15];
            const int code = (loc < 16) ? (b & 0x0F) : (b >> 4);
            const int q_lvl = static_cast<int>(c_code_to_lvl[code]);
            const float w_true = c_fp4_e2m1[code] * sc;
            const float w_pred = wp[loc];
            ls += double(w_true) * double(w_true);
            le += double(w_true - w_pred) * double(w_true - w_pred);
            const int p_lvl = (e8 == 0u) ? 7 : nearest_lvl(w_pred * inv_sc);
            int delta = (q_lvl - p_lvl + 7) % 15;
            if (delta < 0) delta += 15;
            // delta_sym in 0..14 (delta = sym - 7)
            atomicAdd(&d_hist[(tier * 15 + p_lvl) * 15 + delta], 1ull);
        }
        atomicAdd(&d_sig_err[tier * 2 + 0], ls);
        atomicAdd(&d_sig_err[tier * 2 + 1], le);
    }
}
} // namespace

int main(int argc, char** argv) {
    std::string mxfp4_dir;
    std::string tieq1_dir;
    std::string calib_path = "./ds41_tieq1_calib40.bin";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            std::printf("Usage: %s --mxfp4-dir DIR --tieq1-dir DIR [--calib FILE]\n", argv[0]);
            return 0;
        } else if (std::strcmp(argv[i], "--mxfp4-dir") == 0 && i + 1 < argc) mxfp4_dir = argv[++i];
        else if (std::strcmp(argv[i], "--tieq1-dir") == 0 && i + 1 < argc) tieq1_dir = argv[++i];
        else if (std::strcmp(argv[i], "--calib") == 0 && i + 1 < argc) calib_path = argv[++i];
    }
    if (mxfp4_dir.empty() || tieq1_dir.empty()) {
        std::fprintf(stderr, "Usage: %s --mxfp4-dir DIR --tieq1-dir DIR [--calib FILE]\n", argv[0]);
        return 2;
    }

    cudaMemcpyToSymbol(c_v3_lut, kHostTieqV3LutL10, sizeof(kHostTieqV3LutL10));
    cublasHandle_t cb; cublasCreate(&cb);

    std::vector<uint8_t> m_all(40 * 384);
    const std::string m_path = tieq1_dir + "/tieq1x3_m.bin";
    FILE* fm = std::fopen(m_path.c_str(), "rb");
    if (!fm || std::fread(m_all.data(), 1, m_all.size(), fm) != m_all.size()) {
        std::fprintf(stderr, "[bench_txdr_tieq1_gate1] ERROR: failed to read %s\n", m_path.c_str());
        if (fm) std::fclose(fm);
        return 1;
    }
    std::fclose(fm);

    for (int il : {0, 20, 39}) {
        FILE* fc = std::fopen(calib_path.c_str(), "rb");
        if (!fc) {
            std::fprintf(stderr, "[bench_txdr_tieq1_gate1] ERROR: failed to open %s\n", calib_path.c_str());
            return 1;
        }
        int32_t hdr[4]; std::fread(hdr, 4, 4, fc); int N = hdr[1], H = hdr[2], K = hdr[3];
        std::vector<uint8_t> splits(N); std::fread(splits.data(), 1, N, fc);
        std::fseek(fc, static_cast<long>((static_cast<size_t>(N)*H*2 + static_cast<size_t>(N)*K*2)*il), SEEK_CUR);
        std::vector<uint16_t> hx(N*H); std::vector<int16_t> ht(N*K);
        std::fread(hx.data(), 2, N*H, fc); std::fread(ht.data(), 2, N*K, fc); std::fclose(fc);

        std::vector<int> tr;
        for (int t = 0; t < N; ++t) {
            if (t==0||t==96||t==192||t==288||t==384||t==416||t==448||t==480) continue;
            if (splits[t]==0) tr.push_back(t);
        }
        int n_tr = tr.size();
        std::vector<uint16_t> hx_tr(n_tr*H);
        std::vector<std::vector<uint8_t>> rtr(384, std::vector<uint8_t>(n_tr, 0));
        std::vector<int> rcnt(384, 0);
        for (int i=0;i<n_tr;++i){ int t=tr[i]; std::memcpy(&hx_tr[i*H],&hx[t*H],H*2); for(int k=0;k<K;++k){int e=ht[t*K+k]; if(e>=0&&e<384&&!rtr[e][i]){rtr[e][i]=1;rcnt[e]++;}}}

        uint16_t* d_xf16; float *d_xtr, *d_rot, *d_G, *d_U, *d_dn2, *d_tt, *d_ig, *d_ir;
        uint8_t *d_mx, *d_t1, *d_rmsk; int32_t* d_perm;
        unsigned long long* d_hist; double* d_se;
        const size_t mx_b = static_cast<size_t>(kFfnNeurons) * kRecordBytes8k;
        cudaMalloc(&d_xf16, n_tr*H*2); cudaMalloc(&d_xtr, n_tr*H*4);
        cudaMemcpy(d_xf16, hx_tr.data(), n_tr*H*2, cudaMemcpyHostToDevice);
        kernel_x_f16_to_fwht64<<<dim3(80, n_tr), 64>>>(d_xf16, d_xtr, n_tr);
        cudaMalloc(&d_mx, mx_b); cudaMalloc(&d_t1, kTieq1ExpBytes); cudaMalloc(&d_rmsk, n_tr);
        cudaMalloc(&d_rot, static_cast<size_t>(kFfnNeurons)*3*H*4);
        cudaMalloc(&d_G, static_cast<size_t>(kFfnNeurons)*n_tr*4); cudaMalloc(&d_U, static_cast<size_t>(kFfnNeurons)*n_tr*4);
        cudaMalloc(&d_dn2, kFfnNeurons*4); cudaMalloc(&d_tt, n_tr*4);
        cudaMalloc(&d_ig, kFfnNeurons*4); cudaMalloc(&d_ir, kFfnNeurons*4); cudaMalloc(&d_perm, kFfnNeurons*4);
        cudaMalloc(&d_hist, 3*15*15*8); cudaMalloc(&d_se, 6*8);
        cudaMemset(d_hist, 0, 3*15*15*8); cudaMemset(d_se, 0, 6*8);

        char mfn[512], tfn[512];
        std::snprintf(mfn, sizeof(mfn), "%s/hot-%02d.bin", mxfp4_dir.c_str(), il);
        std::snprintf(tfn, sizeof(tfn), "%s/hot-%02d.bin", tieq1_dir.c_str(), il);
        FILE* fmx = std::fopen(mfn, "rb"); FILE* ft1 = std::fopen(tfn, "rb");
        if (!fmx || !ft1) {
            std::fprintf(stderr, "[bench_txdr_tieq1_gate1] ERROR: failed to open %s or %s\n", mfn, tfn);
            if (fmx) std::fclose(fmx);
            if (ft1) std::fclose(ft1);
            return 1;
        }
        std::vector<uint8_t> hmx(mx_b), ht1(kTieq1ExpBytes);
        std::vector<float> hig(kFfnNeurons), hir(kFfnNeurons);
        std::vector<double> imp(kFfnNeurons); std::vector<int32_t> perm(kFfnNeurons);
        const float one = 1.0f, zero = 0.0f;

        const int n_exps = 8;
        for (int e = 0; e < n_exps; ++e) {
            std::fread(hmx.data(), 1, mx_b, fmx); std::fread(ht1.data(), 1, kTieq1ExpBytes, ft1);
            cudaMemcpy(d_mx, hmx.data(), mx_b, cudaMemcpyHostToDevice);
            cudaMemcpy(d_t1, ht1.data(), kTieq1ExpBytes, cudaMemcpyHostToDevice);
            kernel_mxfp4_to_fwht64<<<dim3(80, kFfnNeurons*3), 64>>>(d_mx, d_rot, kFfnNeurons);
            cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, kFfnNeurons, n_tr, H, &one, d_rot, 3*H, d_xtr, H, &zero, d_G, kFfnNeurons);
            cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, kFfnNeurons, n_tr, H, &one, d_rot+H, 3*H, d_xtr, H, &zero, d_U, kFfnNeurons);
            kernel_neuron_down_norm2<<<kFfnNeurons, 256>>>(d_rot, d_dn2);
            kernel_tok_energy_sum<<<n_tr, 256>>>(d_G, d_U, d_dn2, n_tr, d_tt);
            cudaMemcpy(d_rmsk, rtr[e].data(), n_tr, cudaMemcpyHostToDevice);
            kernel_swiglu_importance<<<(kFfnNeurons+255)/256, 256>>>(d_G, d_U, d_dn2, d_tt, d_rmsk, n_tr, d_ig, d_ir);
            cudaMemcpy(hig.data(), d_ig, kFfnNeurons*4, cudaMemcpyDeviceToHost);
            cudaMemcpy(hir.data(), d_ir, kFfnNeurons*4, cudaMemcpyDeviceToHost);
            double sgs=0, srs=0; for(int i=0;i<kFfnNeurons;++i){sgs+=hig[i];srs+=hir[i];}
            double alpha = (rcnt[e]>0&&srs>1e-18)?(double(rcnt[e])/(rcnt[e]+16.0)):0.0;
            for(int i=0;i<kFfnNeurons;++i){ double gn=sgs>1e-18?hig[i]/sgs:1.0/kFfnNeurons; double rn=srs>1e-18?hir[i]/srs:gn; imp[i]=(1-alpha)*gn+alpha*rn; }
            std::iota(perm.begin(), perm.end(), 0);
            std::sort(perm.begin(), perm.end(), [&](int a, int b){ return imp[a] > imp[b]; });
            cudaMemcpy(d_perm, perm.data(), kFfnNeurons*4, cudaMemcpyHostToDevice);
            kernel_tieq1_residual_stats<<<kFfnNeurons*3, 320>>>(d_t1, d_mx, d_perm, m_all[il*384 + e], d_hist, d_se);
        }
        cudaDeviceSynchronize();
        std::fclose(fmx); std::fclose(ft1);

        std::vector<unsigned long long> hh(3*15*15); std::vector<double> hse(6);
        cudaMemcpy(hh.data(), d_hist, hh.size()*8, cudaMemcpyDeviceToHost);
        cudaMemcpy(hse.data(), d_se, hse.size()*8, cudaMemcpyDeviceToHost);
        std::printf("\n=== LAYER L%02d (SynapseDirect-TIEQ1 3-Tier Residual Stats, %d experts) ===\n", il, n_exps);
        double tot_n = 0, tot_h_uncond = 0, tot_h_cond = 0;
        const char* tnames[3] = {"Tier0(1.03b)", "Tier1(1.53b)", "Tier2(3.06b)"};
        for (int ti = 2; ti >= 0; --ti) {
            double tn = 0, c_d[15] = {};
            double h_cond = 0;
            for (int pl = 0; pl < 15; ++pl) {
                double pn = 0;
                for (int d = 0; d < 15; ++d) { double v = hh[(ti*15+pl)*15+d]; pn += v; c_d[d] += v; }
                tn += pn;
                if (pn > 0) {
                    double hp = 0;
                    for (int d = 0; d < 15; ++d) { double v = hh[(ti*15+pl)*15+d]; if (v > 0) { double p = v / pn; hp -= p * std::log2(p); } }
                    h_cond += pn * hp;
                }
            }
            if (tn == 0) continue;
            double hu = 0;
            for (int d = 0; d < 15; ++d) if (c_d[d] > 0) { double p = c_d[d] / tn; hu -= p * std::log2(p); }
            double p0 = c_d[7] / tn, p1 = (c_d[6] + c_d[7] + c_d[8]) / tn;
            double sqnr = 10.0 * std::log10(hse[ti*2+0] / std::max(hse[ti*2+1], 1e-18));
            tot_n += tn; tot_h_uncond += tn * hu; tot_h_cond += h_cond;
            std::printf("  %s (share=%5.1f%%): W_SQNR=%5.2fdB | P(d=0)=%4.1f%% P(|d|<=1)=%4.1f%% | H(d)=%.3fb | H(d|p)=%.3fb\n",
                        tnames[ti], tn / (n_exps * 2304.0 * 3 * 5120) * 100.0, sqnr, p0*100, p1*100, hu, h_cond / tn);
        }
        double h_all = tot_h_cond / tot_n + 0.028;
        std::printf("  >>> L%02d OVERALL TIEQ1 Exact Lossless Residual: H(d|p,tier)+H(sc) = %.3f bpw (%.2f MiB/exp, %.1f GiB 40L)\n",
                    il, h_all, h_all * 18.0 / 4.25, h_all * 270.0 / 4.25);

        cudaFree(d_xf16); cudaFree(d_xtr); cudaFree(d_mx); cudaFree(d_t1); cudaFree(d_rmsk);
        cudaFree(d_rot); cudaFree(d_G); cudaFree(d_U); cudaFree(d_dn2); cudaFree(d_tt);
        cudaFree(d_ig); cudaFree(d_ir); cudaFree(d_perm); cudaFree(d_hist); cudaFree(d_se);
    }
    return 0;
}
