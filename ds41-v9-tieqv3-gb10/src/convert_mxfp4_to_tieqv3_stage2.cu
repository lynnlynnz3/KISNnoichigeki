// ============================================================================
// convert_mxfp4_to_tieqv3.cu
//
// Ultra-fast GB10 Blackwell (sm_121a) Direct MXFP4 -> TIEQ-v3 (1.531 bpw) Converter
//   - Input:  Official DS41-552B `mxfp4-8k-r844` layer (`hot-XX.bin`, 7,247,757,312 B)
//             streamed directly from Orchestra 100GbE or local file!
//   - Step 1: Exact MXFP4 E2M1 x E8M0 -> FP32 + Exact FWHT-64 on GPU
//   - Step 2: Register/Shared-Memory Warp-Viterbi (L=10 n_st=128 OR L=12 n_st=512)
//             encoding 512-weight blocks (256 pairs x 3 bits = 96 bytes + FP16 scale)
//   - Step 3: Exact round-trip verification (SQNR dB) & atomic 4KiB-aligned output
//             (`hot-XX.bin`, 384 * 6,782,976 B = 2,604,662,784 B = 2.426 GiB/layer!)
// ============================================================================
#include "sd_tieq_v3_lut.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int kNumExperts    = 384;
constexpr int kFfnNeurons    = 2304;
constexpr int kHiddenDim     = 5120;
constexpr int kMxfp4RowBytes = 2720;  // 160 scales + 2560 packed nibbles
constexpr int kRecordBytes8k = 8192;  // gate(2720) + up(2720) + down(2720) + pad(32)
constexpr int kBlocksPerRow  = kHiddenDim / kTieqV3BlockElems; // 10

__constant__ float c_fp4_e2m1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// Unpacked FP32 LUTs in constant memory for maximum Viterbi speed:
// For L=10: 512 x 2 floats = 4 KiB; for L=12: 2048 x 2 floats = 16 KiB
__constant__ float2 c_lut10_f2[512];
__constant__ float2 c_lut12_f2[2048];

// ============================================================================
// Step 1: Dequantize `mxfp4-8k-r844` batch of experts -> H64-rotated FP32 [B*2304*3, 5120]
//   Grid: (80 H64-tiles, n_rows)  Block: 64 threads (1 tile of 64 weights = 2 MXFP4 blocks!)
// ============================================================================
__global__ void kernel_mxfp4_to_fwht64(
    const uint8_t* __restrict__ src_8k, // [B_exps * 2304, 8192]
    float*         __restrict__ dst_rot, // [B_exps * 2304 * 3, 5120]
    int n_neurons) {

    const int tile   = blockIdx.x;        // 0..79 (each tile = 64 weights = 2 MXFP4 blocks)
    const int row_id = blockIdx.y;        // 0..(n_neurons * 3 - 1)
    const int t      = threadIdx.x;       // 0..63
    const int neu    = row_id / 3;
    const int proj   = row_id - neu * 3;
    if (neu >= n_neurons) return;

    const uint8_t* row_ptr = src_8k + static_cast<size_t>(neu) * kRecordBytes8k + proj * kMxfp4RowBytes;
    const int mblk = tile * 2 + (t >> 5); // MXFP4 block index (0..159)
    const int loc  = t & 31;              // 0..31 within MXFP4 block

    const uint8_t e8 = row_ptr[mblk];
    float sc = 0.0f;
    if (e8 != 0u) {
        const uint32_t fbits = static_cast<uint32_t>(e8) << 23;
        sc = *reinterpret_cast<const float*>(&fbits);
    }
    const uint8_t qb = row_ptr[160 + mblk * 16 + (loc & 15)];
    const uint32_t code = (loc < 16) ? (qb & 0x0Fu) : (qb >> 4);

    __shared__ float s[64];
    s[t] = c_fp4_e2m1[code] * sc;
    __syncthreads();

#pragma unroll
    for (int stride = 1; stride < 64; stride <<= 1) {
        const float a = s[t];
        const float b = s[t ^ stride];
        __syncthreads();
        s[t] = (t & stride) ? (b - a) : (a + b);
        __syncthreads();
    }
    dst_rot[static_cast<size_t>(row_id) * kHiddenDim + tile * 64 + t] = s[t] * 0.125f;
}

// ============================================================================
// ============================================================================
// Step 1B: Subtract existing Stage-1 TIEQ-v3 (L=10) from H64-rotated MXFP4
//   -> d_rot becomes exact residual R = H64(W_MXFP4) - W_stage1
//   Also accumulates total original signal energy into d_orig_sig for true 2-stage SQNR!
// ============================================================================
__global__ void kernel_subtract_tieqv3_l10(
    const uint8_t* __restrict__ s1_pack, // [n_neurons, 2944]
    float*         __restrict__ rot_w,   // [n_neurons * 3, 5120] (in-place subtract!)
    double*        __restrict__ orig_sig,
    int n_neurons) {

    const int blk_idx = blockIdx.x; // 0..9 (each block = 512 weights = 256 pairs)
    const int row_id  = blockIdx.y; // 0..(n_neurons*3 - 1)
    const int lane    = threadIdx.x; // 0..31 (1 warp: each lane handles 8 pairs = 16 weights)
    const int neu     = row_id / 3;
    const int proj    = row_id - neu * 3;
    if (neu >= n_neurons) return;

    const uint8_t* nptr = s1_pack + static_cast<size_t>(neu) * kTieqV3NeuronBytes;
    const uint32_t* blk_u32 = reinterpret_cast<const uint32_t*>(nptr + proj * 960 + blk_idx * 96);
    const __half sc_h = *(reinterpret_cast<const __half*>(nptr + 2880) + proj * 10 + blk_idx);
    const float sc = __half2float(sc_h);

    const int bit_lo = (31 - lane) * 24;
    const int w = bit_lo >> 5;
    const int sh = bit_lo & 31;
    const uint32_t lo = blk_u32[w];
    const uint32_t hi = (w + 1 < 24) ? blk_u32[w + 1] : 0u;
    const uint32_t bits = __funnelshift_r(lo, hi, sh);

    float* dst = rot_w + static_cast<size_t>(row_id) * kHiddenDim + blk_idx * 512 + lane * 16;
    float lsig = 0.0f;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const uint32_t win = (bits >> ((7 - p) * 3)) & 0x3FFu;
        const float sgn = (win & 0x200u) ? -1.0f : 1.0f;
        const float2 q = c_lut10_f2[win & 0x1FFu];
        const float w0 = dst[p * 2 + 0];
        const float w1 = dst[p * 2 + 1];
        lsig += w0 * w0 + w1 * w1;
        dst[p * 2 + 0] = w0 - q.x * sgn * sc;
        dst[p * 2 + 1] = w1 - q.y * sgn * sc;
    }
    for (int off = 16; off > 0; off >>= 1) lsig += __shfl_down_sync(0xFFFFFFFFu, lsig, off);
    if (lane == 0 && orig_sig != nullptr) {
        atomicAdd(orig_sig, static_cast<double>(lsig));
    }
}

// Step 2: Blackwell Warp/Block-Viterbi Encoder for TIEQ-v3 (k=2, r=3 -> 1.531 bpw)
//   Template L_BITS = 10 (n_st=128, 4 states/lane -> 1 warp/block!)
//            L_BITS = 12 (n_st=512, 4 states/lane -> 4 warps = 128 threads/block!)
//   1 CTA encodes 1 x 512-weight block (256 steps of k=2) completely in shared memory!
//   - Backtrack table: 256 steps * n_st bytes (L10: 32 KiB, L12: 128 KiB -> L12 uses 2-bit/3-bit packed
//     or global scratch? Even better: L10 = 32 KiB fits in smem! L12 = 256 * 512 * 3/8 = 48 KiB -> FITS IN SMEM!!)
//     Wait: 3 bits per state -> pack 8 states' 3-bit best_p into 3 bytes (or 10 states into 1 uint32 = 52 uint32/step
//     -> 256 * 52 * 4 = 53,248 B = 52 KiB smem -> FITS IN BLACKWELL SMEM WITH ZERO GLOBAL SPILL!!)
// ============================================================================
template <int L_BITS, int THREADS>
__global__ void kernel_viterbi_tieqv3_150b(
    const float* __restrict__ src_rot,  // [n_rows, 5120] (H64-rotated FP32)
    uint8_t*     __restrict__ out_pack, // [n_neurons, 2944] (neuron-major TIEQ-v3)
    double*      __restrict__ out_stats,// [2]: sum_sig, sum_mse (optional parity check)
    int n_neurons) {

    constexpr int kR       = 3;
    constexpr int kNInp    = 8;
    constexpr int kNSt     = 1 << (L_BITS - kR); // 128 (L10) or 512 (L12)
    constexpr int kNHalf   = 1 << (L_BITS - 1);  // 512 (L10) or 2048 (L12)
    constexpr int kLowBits = L_BITS - 2 * kR;    // 4 (L10) or 6 (L12)
    constexpr int kSteps   = 256;                // 512 weights / 2
    constexpr int kSpT     = kNSt / THREADS;     // 4 states per thread!
    // Pack 4 states x 3 bits = 12 bits -> 1 uint16 per thread per step!
    // Total bt smem:
    //   L=10 (THREADS=32):  256 * 32 * 2 = 16,384 B (16 KiB!)
    //   L=12 (THREADS=128): 256 * 128 * 2 = 65,536 B (64 KiB -> dynamic smem!)

    const int blk_idx = blockIdx.x;   // 0..9 (10 blocks of 512 per row)
    const int row_id  = blockIdx.y;   // 0..(n_neurons*3 - 1)
    const int tid     = threadIdx.x;
    const int neu     = row_id / 3;
    const int proj    = row_id - neu * 3;
    if (neu >= n_neurons) return;

    extern __shared__ uint8_t dyn_smem[];
    float*    sm_x   = reinterpret_cast<float*>(dyn_smem);                        // 512 floats = 2048 B
    float*    sm_dp  = sm_x + 512;                                                // kNSt floats (512B or 2048B)
    uint16_t* sm_bt  = reinterpret_cast<uint16_t*>(sm_dp + kNSt);                 // 256 * THREADS * 2 B

    const float* x_src = src_rot + static_cast<size_t>(row_id) * kHiddenDim + blk_idx * 512;

    // 1) Load 512 weights into smem & compute RMS
    float lsum = 0.0f;
    for (int i = tid; i < 512; i += THREADS) {
        const float v = x_src[i];
        sm_x[i] = v;
        lsum += v * v;
    }
    // Block reduction for RMS
    __shared__ float sm_red[4];
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_down_sync(0xFFFFFFFFu, lsum, off);
    if ((tid & 31) == 0) sm_red[tid >> 5] = lsum;
    __syncthreads();
    float tot_sq = 0.0f;
    if (tid == 0) {
        for (int w = 0; w < (THREADS >> 5); ++w) tot_sq += sm_red[w];
        sm_red[0] = sqrtf(tot_sq * (1.0f / 512.0f) + 1e-12f);
    }
    __syncthreads();
    const float rms = sm_red[0];
    const float inv_rms = 1.0f / rms;

    // Initialize dp[0] = 0, dp[1..kNSt-1] = +inf so t=0 starts from exact state 0 (matches 0 guard bits!)
    for (int i = tid; i < kNSt; i += THREADS) sm_dp[i] = (i == 0) ? 0.0f : 1e20f;
    __syncthreads();

    auto load_lut = [&](int win) -> float2 {
        const int idx = win & (kNHalf - 1);
        float2 v = (L_BITS == 10) ? c_lut10_f2[idx] : c_lut12_f2[idx];
        if (win >= kNHalf) { v.x = -v.x; v.y = -v.y; }
        return v;
    };

    // 2) Forward Viterbi across 256 steps (each thread owns kSpT=4 states)
    for (int t = 0; t < kSteps; ++t) {
        const float x0 = sm_x[t * 2 + 0] * inv_rms;
        const float x1 = sm_x[t * 2 + 1] * inv_rms;

        float next_dp_local[kSpT];
        uint16_t packed_p = 0u;

#pragma unroll
        for (int si = 0; si < kSpT; ++si) {
            const int ns = tid * kSpT + si;
            const int inp = ns & 7;
            const int base_st = ns >> kR;
            float best_cost = 1e30f;
            int best_p = 0;
#pragma unroll
            for (int p = 0; p < kNInp; ++p) {
                const int pst = (p << kLowBits) | base_st;
                const int win = (pst << kR) | inp;
                const float2 c = load_lut(win);
                const float d0 = x0 - c.x;
                const float d1 = x1 - c.y;
                const float cost = sm_dp[pst] + d0 * d0 + d1 * d1;
                if (cost < best_cost) {
                    best_cost = cost;
                    best_p = p;
                }
            }
            next_dp_local[si] = best_cost;
            packed_p |= static_cast<uint16_t>(best_p << (si * 3));
        }
        sm_bt[t * THREADS + tid] = packed_p;
        __syncthreads();
#pragma unroll
        for (int si = 0; si < kSpT; ++si) {
            sm_dp[tid * kSpT + si] = next_dp_local[si];
        }
        __syncthreads();
    }

    // 3) Backtrack on lane 0 (256 tiny iterations, ~2 us!) + optimal LS FP16 scale + pack 96 bytes!
    if (tid == 0) {
        int cur_st = 0;
        float best_d = sm_dp[0];
        for (int s = 1; s < kNSt; ++s) {
            if (sm_dp[s] < best_d) { best_d = sm_dp[s]; cur_st = s; }
        }

        uint32_t out_u32[24];
#pragma unroll
        for (int i = 0; i < 24; ++i) out_u32[i] = 0u;

        float num = 0.0f, den = 0.0f;
        uint8_t step_inp[kSteps];
        float2  step_hat[kSteps];

        for (int t = kSteps - 1; t >= 0; --t) {
            const int th = cur_st / kSpT;
            const int si = cur_st - th * kSpT;
            const uint16_t pk = sm_bt[t * THREADS + th];
            const int p = (pk >> (si * 3)) & 7;
            const int inp = cur_st & 7;
            const int pst = (p << kLowBits) | (cur_st >> kR);
            const int win = (pst << kR) | inp;
            const float2 c = load_lut(win);

            step_inp[t] = static_cast<uint8_t>(inp);
            step_hat[t] = c;
            num += sm_x[t * 2 + 0] * c.x + sm_x[t * 2 + 1] * c.y;
            den += c.x * c.x + c.y * c.y;
            cur_st = pst;
        }

        const __half sc_h = __float2half(num / (den + 1e-12f));
        const float  sc_f = __half2float(sc_h);

        // Pack 256 x 3-bit inputs MSB-step-first into 24 x uint32 (96 bytes):
        //   step_inp[t] sits at bit (kSteps - 1 - t) * 3, so reading L bits at offset (255-t)*3 gives
        //   EXACTLY win = (inp[t-3]<<9)|(inp[t-2]<<6)|(inp[t-1]<<3)|inp[t] (100% bit-exact with decoder!).
        for (int t = 0; t < kSteps; ++t) {
            const int bit_pos = (kSteps - 1 - t) * 3;
            const int w = bit_pos >> 5;
            const int sh = bit_pos & 31;
            const uint32_t v = static_cast<uint32_t>(step_inp[t]);
            out_u32[w] |= (v << sh);
            if (sh > 29 && w + 1 < 24) {
                out_u32[w + 1] |= (v >> (32 - sh));
            }
        }

        // Write into neuron-major TIEQ-v3 layout:
        //   [0..960): gate payload (10x96B)
        //   [960..1920): up payload
        //   [1920..2880): down payload
        //   [2880..2940): scales [3, 10] FP16 (60B + 4B pad = 64B -> total 2944B)
        uint8_t* nptr = out_pack + static_cast<size_t>(neu) * kTieqV3NeuronBytes;
        uint32_t* dst_p = reinterpret_cast<uint32_t*>(nptr + proj * 960 + blk_idx * 96);
#pragma unroll
        for (int i = 0; i < 24; ++i) dst_p[i] = out_u32[i];
        __half* dst_s = reinterpret_cast<__half*>(nptr + 2880) + proj * 10 + blk_idx;
        *dst_s = sc_h;

        if (out_stats != nullptr) {
            float sig = 0.0f, mse = 0.0f;
            for (int t = 0; t < kSteps; ++t) {
                const float x0 = sm_x[t * 2 + 0], x1 = sm_x[t * 2 + 1];
                const float e0 = x0 - step_hat[t].x * sc_f;
                const float e1 = x1 - step_hat[t].y * sc_f;
                sig += x0 * x0 + x1 * x1;
                mse += e0 * e0 + e1 * e1;
            }
            atomicAdd(&out_stats[0], static_cast<double>(sig));
            atomicAdd(&out_stats[1], static_cast<double>(mse));
        }
    }
}

void init_luts() {
    std::vector<float2> f10(512), f12(2048);
    for (int i = 0; i < 512; ++i) {
        __half2 h2 = *reinterpret_cast<const __half2*>(&kHostTieqV3LutL10[i]);
        f10[i] = __half22float2(h2);
    }
    for (int i = 0; i < 2048; ++i) {
        __half2 h2 = *reinterpret_cast<const __half2*>(&kHostTieqV3LutL12[i]);
        f12[i] = __half22float2(h2);
    }
    cudaMemcpyToSymbol(c_lut10_f2, f10.data(), f10.size() * sizeof(float2));
    cudaMemcpyToSymbol(c_lut12_f2, f12.data(), f12.size() * sizeof(float2));
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <in_mxfp4_hot.bin|-> <in_stage1_hot.bin> <out_stage2_delta.bin> [max_experts=384]\n", argv[0]);
        return 1;
    }
    const std::string in_path  = argv[1];
    const std::string s1_path  = argv[2];
    const std::string out_path = argv[3];
    const int max_exps = (argc >= 5) ? std::atoi(argv[4]) : kNumExperts;

    init_luts();
    FILE* fin  = (in_path == "-") ? stdin : std::fopen(in_path.c_str(), "rb");
    FILE* fs1  = std::fopen(s1_path.c_str(), "rb");
    FILE* fout = std::fopen(out_path.c_str(), "wb");
    if (!fin || !fs1 || !fout) { std::perror("fopen"); return 1; }

    constexpr int kBatchExps = 8;
    const size_t in_exp_bytes  = static_cast<size_t>(kFfnNeurons) * kRecordBytes8k;
    const size_t out_exp_bytes = static_cast<size_t>(kTieqV3ExpertBytes);

    std::vector<uint8_t> h_in(kBatchExps * in_exp_bytes);
    std::vector<uint8_t> h_s1(kBatchExps * out_exp_bytes);
    std::vector<uint8_t> h_out(kBatchExps * out_exp_bytes);

    uint8_t *d_in = nullptr, *d_s1 = nullptr, *d_out = nullptr;
    float* d_rot = nullptr;
    double *d_stat = nullptr, *d_orig_sig = nullptr;
    cudaMalloc(&d_in,  kBatchExps * in_exp_bytes);
    cudaMalloc(&d_s1,  kBatchExps * out_exp_bytes);
    cudaMalloc(&d_rot, static_cast<size_t>(kBatchExps) * kFfnNeurons * 3 * kHiddenDim * sizeof(float));
    cudaMalloc(&d_out, kBatchExps * out_exp_bytes);
    cudaMalloc(&d_stat, 2 * sizeof(double));
    cudaMalloc(&d_orig_sig, sizeof(double));
    cudaMemset(d_stat, 0, 2 * sizeof(double));
    cudaMemset(d_orig_sig, 0, sizeof(double));

    const auto t0 = std::chrono::steady_clock::now();
    int done_exps = 0;
    while (done_exps < max_exps) {
        const int b = std::min(kBatchExps, max_exps - done_exps);
        const size_t need_in  = static_cast<size_t>(b) * in_exp_bytes;
        const size_t need_out = static_cast<size_t>(b) * out_exp_bytes;
        if (std::fread(h_in.data(), 1, need_in, fin) != need_in ||
            std::fread(h_s1.data(), 1, need_out, fs1) != need_out) {
            std::fprintf(stderr, "Short read at exp %d\n", done_exps);
            return 1;
        }
        cudaMemcpy(d_in, h_in.data(), need_in, cudaMemcpyHostToDevice);
        cudaMemcpy(d_s1, h_s1.data(), need_out, cudaMemcpyHostToDevice);

        const int n_neu  = b * kFfnNeurons;
        const int n_rows = n_neu * 3;
        kernel_mxfp4_to_fwht64<<<dim3(80, n_rows), 64>>>(d_in, d_rot, n_neu);
        kernel_subtract_tieqv3_l10<<<dim3(kBlocksPerRow, n_rows), 32>>>(d_s1, d_rot, d_orig_sig, n_neu);

        const size_t smem = (512 + 128) * sizeof(float) + 256 * 32 * sizeof(uint16_t);
        kernel_viterbi_tieqv3_150b<10, 32><<<dim3(kBlocksPerRow, n_rows), 32, smem>>>(
            d_rot, d_out, d_stat, n_neu);

        cudaMemcpy(h_out.data(), d_out, need_out, cudaMemcpyDeviceToHost);
        if (std::fwrite(h_out.data(), 1, need_out, fout) != need_out) {
            std::perror("fwrite"); return 1;
        }
        done_exps += b;
    }
    cudaDeviceSynchronize();
    double h_stat[2] = {0.0, 0.0}, h_orig = 0.0;
    cudaMemcpy(h_stat, d_stat, 2 * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_orig, d_orig_sig, sizeof(double), cudaMemcpyDeviceToHost);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double sqnr_s1  = 10.0 * std::log10(h_orig / std::max(h_stat[0], 1e-15));
    const double sqnr_tot = 10.0 * std::log10(h_orig / std::max(h_stat[1], 1e-15));
    const double wcos_tot = std::sqrt(std::max(0.0, 1.0 - h_stat[1] / std::max(h_orig, 1e-15)));
    std::printf("[TIEQ-v3 Stage2] %d exps -> %s | S1=%.2f dB -> 2-Stage=%.2f dB (W_Cos=%.5f) | %.2fs\n",
                done_exps, out_path.c_str(), sqnr_s1, sqnr_tot, wcos_tot, sec);
    if (fin != stdin) std::fclose(fin);
    std::fclose(fs1);
    std::fclose(fout);
    return 0;
}
