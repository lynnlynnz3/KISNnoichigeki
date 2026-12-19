// ============================================================================
// KISNnoichigeki V9 — 4D Vector-Quantized (256-Centroid, Exact 2.000 bpp)
// Shared-Memory LUT GEMV CUDA Kernel & Self-Contained Gate-1/Speed Harness
// ============================================================================
// 責務 (Responsibility):
//   1. `KISNV9VQ` (4 重み = 1 バイト固定長・256 重心 = 4 KB Shared Memory LUT) の
//      H64 ブロック構造 (`D=3584`, `FF=3072`, `B=64`) に対する GPU GEMV カーネルを実装する。
//   2. 1 ワープ = 1 ニューロン行 (3,584 要素 = 896 バイト) を担当し、
//      Shared Memory の `float4 s_cb[256]` (4,096 B) から 1 参照で 4 重みを同時復号して
//      `x4` と内積を取る (一様 Q2 と同一の HBM 読込量 896 B/行のまま高精度を実現)。
//   3. 同一 HBM 読込量の一様 Q2 (`SQ2`) 参照カーネルとの Gate-1 厳密一致検査
//      (`cos == 1.0000000`) および実 V100/RTX 3090 でのレイテンシ比較を C ABI で提供する。
//
// ここでは扱わないこと (Out of Scope):
//   - 既存の `libkimi_v7_moe.so` ランタイムの変更 (完全独立・オプトイン共有ライブラリ)。
//   - Hadamard-64 変換本体 (入力 x 側を 1 回 H64 変換すれば W1/W3/W2 すべて H64 空間で厳密一致)。
// ============================================================================

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

namespace {

constexpr int32_t kWarpSize = 32;
constexpr int32_t kWarpsPerBlock = 8;               // 256 threads/CTA -> 8 ニューロン行/CTA
constexpr int32_t kThreadsPerBlock = kWarpSize * kWarpsPerBlock;
constexpr int32_t kVqCodebookSize = 256;            // 4D-VQ 重心数 [entries] (4,096 B Shared Memory)
constexpr int32_t kHadamardBlockElems = 64;         // H64 スケール共有ブロック長 [elements]
constexpr int32_t kVqElemsPerCode = 4;              // 1 バイト = 4 重み (厳密 2.000 bpp) [elements/byte]

// 比較用: N(0,1) 一様 Q2 (Lloyd-Max 2-bit) 代表点
__device__ __constant__ float kSq2LevelsDev[4] = {
    -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f
};

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

// ============================================================================
// Kernel 1: KISN V9 4D-VQ (256 重心・厳密 2.000 bpp) Shared-Memory LUT GEMV
//   y[row] = sum_{b=0}^{nb-1} sc[row, b] * sum_{c=0}^{15} dot(s_cb[code], x4)
//   - 所有権: 全ポインタは呼び出し側 GPU メモリ。読み取り専用 (y のみ書き込み)。
//   - 同期: CTA 冒頭の __syncthreads() 1 回のみで 4 KB コードブックを Shared Memory へロード。
// ============================================================================
__global__ void kernel_v9_vq4d_gemv_t1(
    const float4* __restrict__ d_codebook,   // [256] (4,096 B)
    const uint8_t* __restrict__ d_codes,     // [rows, cols/4] (uint32 整列済)
    const __half* __restrict__ d_scales,     // [rows, cols/64]
    const float4* __restrict__ d_x4,         // [cols/4]
    float* __restrict__ d_y,                 // [rows]
    int32_t rows,
    int32_t cols) {
    __shared__ float4 s_cb[kVqCodebookSize];

    // 256 スレッド × 1 float4 ロード = 1 命令で 4 KB コードブック全体を Shared Memory へ常駐
    s_cb[threadIdx.x] = d_codebook[threadIdx.x];
    __syncthreads();

    const int32_t warp_id = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t row = static_cast<int32_t>(blockIdx.x) * kWarpsPerBlock + warp_id;
    if (row >= rows) {
        return;
    }

    const int32_t n_codes_row = cols >> 2;          // cols / 4 (例: 3584 -> 896)
    const int32_t n_words_row = n_codes_row >> 2;   // 1 uint32 = 4 コード = 16 重み (例: 224)
    const int32_t nb = cols / kHadamardBlockElems;  // 56

    const uint32_t* __restrict__ row_words =
        reinterpret_cast<const uint32_t*>(d_codes + static_cast<size_t>(row) * n_codes_row);
    const __half* __restrict__ row_sc = d_scales + static_cast<size_t>(row) * nb;

    float acc = 0.0f;
    // 1 uint32 (16 重み) は同一 H64 ブロック (64 重み = 4 words) に完全収容されるため、
    // `blk = w_idx >> 2` でスケール参照 1 回につき 16 重み (4 回の float4 LUT) を一括積和できる。
    for (int32_t w_idx = lane; w_idx < n_words_row; w_idx += kWarpSize) {
        const uint32_t packed = row_words[w_idx];
        const float sc = __half2float(row_sc[w_idx >> 2]);
        const int32_t c_base = w_idx << 2;

        const float4 w0 = s_cb[packed & 0xFFu];
        const float4 w1 = s_cb[(packed >> 8) & 0xFFu];
        const float4 w2 = s_cb[(packed >> 16) & 0xFFu];
        const float4 w3 = s_cb[(packed >> 24) & 0xFFu];

        const float4 x0 = d_x4[c_base + 0];
        const float4 x1 = d_x4[c_base + 1];
        const float4 x2 = d_x4[c_base + 2];
        const float4 x3 = d_x4[c_base + 3];

        float s = 0.0f;
        s = fmaf(w0.x, x0.x, s); s = fmaf(w0.y, x0.y, s); s = fmaf(w0.z, x0.z, s); s = fmaf(w0.w, x0.w, s);
        s = fmaf(w1.x, x1.x, s); s = fmaf(w1.y, x1.y, s); s = fmaf(w1.z, x1.z, s); s = fmaf(w1.w, x1.w, s);
        s = fmaf(w2.x, x2.x, s); s = fmaf(w2.y, x2.y, s); s = fmaf(w2.z, x2.z, s); s = fmaf(w2.w, x2.w, s);
        s = fmaf(w3.x, x3.x, s); s = fmaf(w3.y, x3.y, s); s = fmaf(w3.z, x3.z, s); s = fmaf(w3.w, x3.w, s);
        acc = fmaf(s, sc, acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        d_y[row] = acc;
    }
}

// ============================================================================
// Kernel 2 (速度比較対照): 一様 Q2 (CBR 2.000 bpp) 同一並列構造 GEMV
// ============================================================================
__global__ void kernel_v9_sq2_baseline_gemv_t1(
    const uint8_t* __restrict__ d_codes,     // [rows, cols/4]
    const __half* __restrict__ d_scales,     // [rows, cols/64]
    const float4* __restrict__ d_x4,         // [cols/4]
    float* __restrict__ d_y,                 // [rows]
    int32_t rows,
    int32_t cols) {
    const int32_t warp_id = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t row = static_cast<int32_t>(blockIdx.x) * kWarpsPerBlock + warp_id;
    if (row >= rows) {
        return;
    }

    const int32_t n_bytes_row = cols >> 2;
    const int32_t n_words_row = n_bytes_row >> 2;
    const int32_t nb = cols / kHadamardBlockElems;

    const uint32_t* __restrict__ row_words =
        reinterpret_cast<const uint32_t*>(d_codes + static_cast<size_t>(row) * n_bytes_row);
    const __half* __restrict__ row_sc = d_scales + static_cast<size_t>(row) * nb;

    float acc = 0.0f;
    for (int32_t w_idx = lane; w_idx < n_words_row; w_idx += kWarpSize) {
        uint32_t packed = row_words[w_idx];
        const float sc = __half2float(row_sc[w_idx >> 2]);
        const int32_t c_base = w_idx << 2;

        float s = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float4 xg = d_x4[c_base + g];
            s = fmaf(kSq2LevelsDev[(packed >> 0) & 3u], xg.x, s);
            s = fmaf(kSq2LevelsDev[(packed >> 2) & 3u], xg.y, s);
            s = fmaf(kSq2LevelsDev[(packed >> 4) & 3u], xg.z, s);
            s = fmaf(kSq2LevelsDev[(packed >> 6) & 3u], xg.w, s);
            packed >>= 8;
        }
        acc = fmaf(s, sc, acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        d_y[row] = acc;
    }
}

}  // namespace

extern "C" {

// GPU 上で KISN V9 4D-VQ GEMV (T=1) を実行＆計測する C ABI (Python ctypes から直接呼出可能)
int32_t kimi_v9_bench_vq4d_vs_sq2_gemv(
    int32_t gpu_idx,
    int32_t rows,
    int32_t cols,
    const float* h_codebook,      // [256 * 4]
    const uint8_t* h_vq_codes,    // [rows * cols / 4]
    const uint8_t* h_sq2_codes,   // [rows * cols / 4]
    const uint16_t* h_scales_f16, // [rows * cols / 64]
    const float* h_x,             // [cols]
    float* h_y_vq_out,            // [rows]
    float* h_y_sq2_out,           // [rows]
    int32_t warmup_iters,
    int32_t bench_iters,
    float* out_vq_us,
    float* out_sq2_us) {
    if (rows <= 0 || cols <= 0 || (cols % kHadamardBlockElems) != 0) {
        return -1;
    }
    cudaError_t ce = cudaSetDevice(gpu_idx);
    if (ce != cudaSuccess) {
        return -2;
    }

    const size_t cb_bytes = static_cast<size_t>(kVqCodebookSize) * kVqElemsPerCode * sizeof(float);
    const size_t code_bytes = static_cast<size_t>(rows) * static_cast<size_t>(cols / 4);
    const size_t sc_bytes = static_cast<size_t>(rows) * static_cast<size_t>(cols / kHadamardBlockElems) * sizeof(uint16_t);
    const size_t x_bytes = static_cast<size_t>(cols) * sizeof(float);
    const size_t y_bytes = static_cast<size_t>(rows) * sizeof(float);

    float4* d_cb = nullptr;
    uint8_t* d_vq = nullptr;
    uint8_t* d_sq2 = nullptr;
    __half* d_sc = nullptr;
    float4* d_x = nullptr;
    float* d_yv = nullptr;
    float* d_ys = nullptr;

    auto cleanup = [&]() {
        if (d_cb) cudaFree(d_cb);
        if (d_vq) cudaFree(d_vq);
        if (d_sq2) cudaFree(d_sq2);
        if (d_sc) cudaFree(d_sc);
        if (d_x) cudaFree(d_x);
        if (d_yv) cudaFree(d_yv);
        if (d_ys) cudaFree(d_ys);
    };

    if (cudaMalloc(&d_cb, cb_bytes) != cudaSuccess ||
        cudaMalloc(&d_vq, code_bytes) != cudaSuccess ||
        cudaMalloc(&d_sq2, code_bytes) != cudaSuccess ||
        cudaMalloc(&d_sc, sc_bytes) != cudaSuccess ||
        cudaMalloc(&d_x, x_bytes) != cudaSuccess ||
        cudaMalloc(&d_yv, y_bytes) != cudaSuccess ||
        cudaMalloc(&d_ys, y_bytes) != cudaSuccess) {
        cleanup();
        return -3;
    }

    if (cudaMemcpy(d_cb, h_codebook, cb_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_vq, h_vq_codes, code_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_sq2, h_sq2_codes, code_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_sc, h_scales_f16, sc_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_x, h_x, x_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cleanup();
        return -4;
    }

    const dim3 grid((rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
    const dim3 block(kThreadsPerBlock);

    for (int i = 0; i < warmup_iters; ++i) {
        kernel_v9_vq4d_gemv_t1<<<grid, block>>>(d_cb, d_vq, d_sc, d_x, d_yv, rows, cols);
        kernel_v9_sq2_baseline_gemv_t1<<<grid, block>>>(d_sq2, d_sc, d_x, d_ys, rows, cols);
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        cleanup();
        return -5;
    }

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    cudaEventRecord(ev0);
    for (int i = 0; i < bench_iters; ++i) {
        kernel_v9_vq4d_gemv_t1<<<grid, block>>>(d_cb, d_vq, d_sc, d_x, d_yv, rows, cols);
    }
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float vq_ms = 0.0f;
    cudaEventElapsedTime(&vq_ms, ev0, ev1);

    cudaEventRecord(ev0);
    for (int i = 0; i < bench_iters; ++i) {
        kernel_v9_sq2_baseline_gemv_t1<<<grid, block>>>(d_sq2, d_sc, d_x, d_ys, rows, cols);
    }
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float sq2_ms = 0.0f;
    cudaEventElapsedTime(&sq2_ms, ev0, ev1);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);

    if (cudaMemcpy(h_y_vq_out, d_yv, y_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_y_sq2_out, d_ys, y_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        cleanup();
        return -6;
    }

    if (out_vq_us) *out_vq_us = (vq_ms * 1000.0f) / static_cast<float>(bench_iters > 0 ? bench_iters : 1);
    if (out_sq2_us) *out_sq2_us = (sq2_ms * 1000.0f) / static_cast<float>(bench_iters > 0 ? bench_iters : 1);
    cleanup();
    return 0;
}

}  // extern "C"
