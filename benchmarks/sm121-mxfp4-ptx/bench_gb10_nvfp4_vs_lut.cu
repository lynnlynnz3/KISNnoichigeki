// GB10 (Blackwell SM_121a, CUDA 13.0) NVFP4 / MXFP4 Tensor Core 実測ベンチマーク
//
// 責務 (Responsibility):
//   1. Blackwell SM_121a のハードウェア NVFP4 (VEC16_UE4M3) / MXFP4 (VEC32_UE8M0) Tensor Core と、
//      BF16 Tensor Core、および現行 unit_gpu 相当の FP4-LUT 展開カーネルを同一形状で実測比較する。
//   2. 510B DS41 (D=5120, H=2304) と 560B LingSante-3.1 (D=4096, H=1280) の Crossword バッチ形状
//      (M = 1, 16, 32, 64, 128, 256, 512) と大型密行列 (4096^3) の実効 TFLOPS / 遅延 (ms) を計測する。
//   3. 生 PTX `mma.sync.aligned.m16n8k64` (NVFP4 block-scaled) による GB10 シリコン演算上限も測る。

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr int kWarmupIters = 10;
constexpr int kTimedIters = 40;
constexpr size_t kCublasWorkspaceBytes = 64ULL * 1024ULL * 1024ULL;
constexpr int kPtxMmaRepeats = 4096;
constexpr int kPtxBlocksPerSm = 8;
constexpr int kPtxThreadsPerBlock = 256;

#define CUDA_CHECK(call)                                                                     \
    do {                                                                                     \
        cudaError_t err__ = (call);                                                          \
        if (err__ != cudaSuccess) {                                                          \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,               \
                         cudaGetErrorString(err__));                                         \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

#define CUBLAS_CHECK(call)                                                                   \
    do {                                                                                     \
        cublasStatus_t st__ = (call);                                                        \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                                 \
            std::fprintf(stderr, "cuBLASLt error %s:%d: status=%d\n", __FILE__, __LINE__,    \
                         static_cast<int>(st__));                                            \
            return -1.0;                                                                     \
        }                                                                                    \
    } while (0)

static size_t round_up_size(size_t x, size_t align) {
    return ((x + align - 1) / align) * align;
}

// =========================================================================
// 1. 生 PTX SM_121a NVFP4 Tensor Core シリコン上限計測カーネル
//    (レジスタ内完結: メモリ帯域の影響を除いた純粋な SM_121a FP4 TFLOPS 上限)
// =========================================================================
__global__ void ptx_nvfp4_mma_peak_kernel(float * out_sink) {
    uint32_t a0 = 0x22222222u, a1 = 0x22222222u, a2 = 0x22222222u, a3 = 0x22222222u;
    uint32_t b0 = 0x22222222u, b1 = 0x22222222u;
    uint32_t sfa = 0x38383838u;  // UE4M3 = 1.0
    uint32_t sfb = 0x38383838u;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    // 1 命令 = 16 * 8 * 64 * 2 = 16,384 FLOPs / warp
    #pragma unroll 4
    for (int i = 0; i < kPtxMmaRepeats; ++i) {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        out_sink[0] = d0 + d1 + d2 + d3;
    }
}

// =========================================================================
// 2. 現行 unit_gpu 相当の FP4-LUT 展開 + FMA カーネル
//    (重み B[N, K/2] を 4-bit で読み込み、16値 LUT で FP32 展開して X[M, K] と積和)
// =========================================================================
__device__ __constant__ float kE2M1Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

__global__ void fp4_lut_dequant_gemm_kernel(
    const __nv_bfloat16 * __restrict__ x_bf16,   // [M, K]
    const uint8_t * __restrict__ w_fp4_packed,   // [N, K/2]
    const uint8_t * __restrict__ w_scale_u8,     // [N, K/32]
    float * __restrict__ y_f32,                  // [M, N]
    int M, int N, int K) {
    // 1 warp が 1 出力行 n (1列の重み) x 最大 4 行の M を処理する素朴な LUT 展開パス
    const int n = blockIdx.x * blockDim.y + threadIdx.y;
    const int m = blockIdx.y;
    if (n >= N || m >= M) {
        return;
    }
    const int lane = threadIdx.x;
    const __nv_bfloat16 * x_row = x_bf16 + static_cast<size_t>(m) * K;
    const uint8_t * w_row = w_fp4_packed + static_cast<size_t>(n) * (K / 2);
    const uint8_t * s_row = w_scale_u8 + static_cast<size_t>(n) * (K / 32);

    float acc = 0.0f;
    for (int k_blk = lane; k_blk < K / 32; k_blk += 32) {
        const float sc = ldexpf(1.0f, static_cast<int>(s_row[k_blk]) - 127);
        const int k_base = k_blk * 32;
        const uint8_t * wp = w_row + k_blk * 16;
        float blk_acc = 0.0f;
        #pragma unroll
        for (int b = 0; b < 16; ++b) {
            const uint8_t byte_val = wp[b];
            const float w0 = kE2M1Lut[byte_val & 0x0F];
            const float w1 = kE2M1Lut[byte_val >> 4];
            blk_acc = fmaf(__bfloat162float(x_row[k_base + 2 * b]), w0, blk_acc);
            blk_acc = fmaf(__bfloat162float(x_row[k_base + 2 * b + 1]), w1, blk_acc);
        }
        acc = fmaf(blk_acc, sc, acc);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0) {
        y_f32[static_cast<size_t>(m) * N + n] = acc;
    }
}

static double bench_cublaslt_bf16(
    cublasLtHandle_t lt,
    void * workspace,
    int M, int N, int K,
    const __nv_bfloat16 * dA,  // [K, M] col-major -> opT -> [M, K]
    const __nv_bfloat16 * dB,  // [K, N] col-major -> opN -> [K, N]
    __nv_bfloat16 * dD) {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, d_desc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    CUBLAS_CHECK(cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t op_t = CUBLAS_OP_T;
    cublasOperation_t op_n = CUBLAS_OP_N;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));

    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_16BF, K, M, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_16BF, K, N, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&d_desc, CUDA_R_16BF, M, N, M));

    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &kCublasWorkspaceBytes, sizeof(kCublasWorkspaceBytes)));

    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
        lt, op_desc, a_desc, b_desc, d_desc, d_desc, pref, 1, &heur, &returned));
    if (returned == 0) {
        return -1.0;
    }

    float alpha = 1.0f, beta = 0.0f;
    for (int i = 0; i < kWarmupIters; ++i) {
        CUBLAS_CHECK(cublasLtMatmul(
            lt, op_desc, &alpha, dA, a_desc, dB, b_desc, &beta, dD, d_desc, dD, d_desc,
            &heur.algo, workspace, kCublasWorkspaceBytes, 0));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < kTimedIters; ++i) {
        CUBLAS_CHECK(cublasLtMatmul(
            lt, op_desc, &alpha, dA, a_desc, dB, b_desc, &beta, dD, d_desc, dD, d_desc,
            &heur.algo, workspace, kCublasWorkspaceBytes, 0));
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(a_desc);
    cublasLtMatrixLayoutDestroy(b_desc);
    cublasLtMatrixLayoutDestroy(d_desc);
    cublasLtMatmulDescDestroy(op_desc);
    return static_cast<double>(ms) / kTimedIters;
}

static double bench_cublaslt_fp4(
    cublasLtHandle_t lt,
    void * workspace,
    int M, int N, int K,
    cublasLtMatmulMatrixScale_t scale_mode,
    const uint8_t * dA_fp4,
    const uint8_t * dB_fp4,
    const uint8_t * dA_scale,
    const uint8_t * dB_scale,
    __nv_bfloat16 * dD) {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, d_desc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    CUBLAS_CHECK(cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t op_t = CUBLAS_OP_T;
    cublasOperation_t op_n = CUBLAS_OP_N;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dA_scale, sizeof(dA_scale)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dB_scale, sizeof(dB_scale)));

    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_4F_E2M1, K, M, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_4F_E2M1, K, N, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&d_desc, CUDA_R_16BF, M, N, M));

    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &kCublasWorkspaceBytes, sizeof(kCublasWorkspaceBytes)));

    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
        lt, op_desc, a_desc, b_desc, d_desc, d_desc, pref, 1, &heur, &returned);
    if (hs != CUBLAS_STATUS_SUCCESS || returned == 0) {
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(a_desc);
        cublasLtMatrixLayoutDestroy(b_desc);
        cublasLtMatrixLayoutDestroy(d_desc);
        cublasLtMatmulDescDestroy(op_desc);
        return -1.0;
    }

    float alpha = 1.0f, beta = 0.0f;
    for (int i = 0; i < kWarmupIters; ++i) {
        CUBLAS_CHECK(cublasLtMatmul(
            lt, op_desc, &alpha, dA_fp4, a_desc, dB_fp4, b_desc, &beta, dD, d_desc, dD, d_desc,
            &heur.algo, workspace, kCublasWorkspaceBytes, 0));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < kTimedIters; ++i) {
        CUBLAS_CHECK(cublasLtMatmul(
            lt, op_desc, &alpha, dA_fp4, a_desc, dB_fp4, b_desc, &beta, dD, d_desc, dD, d_desc,
            &heur.algo, workspace, kCublasWorkspaceBytes, 0));
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(a_desc);
    cublasLtMatrixLayoutDestroy(b_desc);
    cublasLtMatrixLayoutDestroy(d_desc);
    cublasLtMatmulDescDestroy(op_desc);
    return static_cast<double>(ms) / kTimedIters;
}

static double bench_fp4_lut_kernel(
    int M, int N, int K,
    const __nv_bfloat16 * dX,
    const uint8_t * dW_fp4,
    const uint8_t * dW_scale,
    float * dY) {
    dim3 block(32, 4);
    dim3 grid((N + 3) / 4, M);
    for (int i = 0; i < 5; ++i) {
        fp4_lut_dequant_gemm_kernel<<<grid, block>>>(dX, dW_fp4, dW_scale, dY, M, N, K);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < 20; ++i) {
        fp4_lut_dequant_gemm_kernel<<<grid, block>>>(dX, dW_fp4, dW_scale, dY, M, N, K);
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return static_cast<double>(ms) / 20.0;
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== GB10 SM_%d%d NVFP4 / MXFP4 Tensor Core Benchmark ===\n", prop.major, prop.minor);
    std::printf("Device: %s | SMs: %d | Mem: %.1f GiB\n\n",
                prop.name, prop.multiProcessorCount, prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    // 1. Raw PTX NVFP4 silicon peak
    float * d_sink = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sink, sizeof(float)));
    const int ptx_blocks = prop.multiProcessorCount * kPtxBlocksPerSm;
    const int ptx_warps = ptx_blocks * (kPtxThreadsPerBlock / 32);
    ptx_nvfp4_mma_peak_kernel<<<ptx_blocks, kPtxThreadsPerBlock>>>(d_sink);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0));
    ptx_nvfp4_mma_peak_kernel<<<ptx_blocks, kPtxThreadsPerBlock>>>(d_sink);
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ptx_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ptx_ms, e0, e1));
    const double ptx_flops = static_cast<double>(ptx_warps) * kPtxMmaRepeats * 16384.0;
    const double ptx_tflops = (ptx_flops / (ptx_ms * 1e-3)) / 1e12;
    std::printf("[1] Raw PTX SM_121a NVFP4 mma.m16n8k64 Silicon Ceiling: %.1f TFLOPS (%.3f ms)\n\n",
                ptx_tflops, ptx_ms);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_sink);

    // 2. Allocate max buffers for GEMM sweep (up to 4096x4096x4096 / DS41 5120x2304 / LingSante 4096x1280)
    const size_t max_m = 4096, max_n = 5120, max_k = 5120;
    __nv_bfloat16 * dA_bf16 = nullptr;
    __nv_bfloat16 * dB_bf16 = nullptr;
    __nv_bfloat16 * dD_bf16 = nullptr;
    float * dY_f32 = nullptr;
    uint8_t * dA_fp4 = nullptr;
    uint8_t * dB_fp4 = nullptr;
    uint8_t * dA_sc = nullptr;
    uint8_t * dB_sc = nullptr;
    void * workspace = nullptr;

    CUDA_CHECK(cudaMalloc(&dA_bf16, max_m * max_k * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&dB_bf16, max_n * max_k * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&dD_bf16, max_m * max_n * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&dY_f32, max_m * max_n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dA_fp4, max_m * max_k / 2));
    CUDA_CHECK(cudaMalloc(&dB_fp4, max_n * max_k / 2));
    CUDA_CHECK(cudaMalloc(&dA_sc, round_up_size(max_m, 128) * round_up_size(max_k / 16, 4)));
    CUDA_CHECK(cudaMalloc(&dB_sc, round_up_size(max_n, 128) * round_up_size(max_k / 16, 4)));
    CUDA_CHECK(cudaMalloc(&workspace, kCublasWorkspaceBytes));

    // 非ゼロ値で初期化 (ゼロ短縮やNaNを防止)
    CUDA_CHECK(cudaMemset(dA_bf16, 0x3C, max_m * max_k * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(dB_bf16, 0x3C, max_n * max_k * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(dA_fp4, 0x22, max_m * max_k / 2));
    CUDA_CHECK(cudaMemset(dB_fp4, 0x22, max_n * max_k / 2));
    CUDA_CHECK(cudaMemset(dA_sc, 0x7F, round_up_size(max_m, 128) * round_up_size(max_k / 16, 4)));
    CUDA_CHECK(cudaMemset(dB_sc, 0x7F, round_up_size(max_n, 128) * round_up_size(max_k / 16, 4)));

    cublasLtHandle_t lt = nullptr;
    cublasLtCreate(&lt);

    struct Shape {
        const char * label;
        int M;
        int N;
        int K;
    };
    const Shape shapes[] = {
        {"Dense_4096_Peak",   4096, 4096, 4096},
        {"DS41_up_B16",         16, 2304, 5120},
        {"DS41_up_B32",         32, 2304, 5120},
        {"DS41_up_B64",         64, 2304, 5120},
        {"DS41_up_B128",       128, 2304, 5120},
        {"DS41_up_B256",       256, 2304, 5120},
        {"DS41_up_B512",       512, 2304, 5120},
        {"DS41_down_B128",     128, 5120, 2304},
        {"DS41_down_B512",     512, 5120, 2304},
        {"Ling_up_B128",       128, 1280, 4096},
        {"Ling_up_B512",       512, 1280, 4096},
        {"Ling_down_B128",     128, 4096, 1280},
        {"Ling_down_B512",     512, 4096, 1280},
    };

    std::printf("%-18s %5s %5s %5s | %15s | %15s | %15s | %15s | %8s\n",
                "Shape", "M", "N", "K",
                "NVFP4(ms/TF)", "MXFP4(ms/TF)", "BF16(ms/TF)", "LUT-FMA(ms/TF)", "NV4/LUT");
    std::printf("--------------------------------------------------------------------------------------------------------------------\n");

    for (const auto & s : shapes) {
        const double flops = 2.0 * static_cast<double>(s.M) * s.N * s.K;
        const double nv4_ms = bench_cublaslt_fp4(
            lt, workspace, s.M, s.N, s.K, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3,
            dA_fp4, dB_fp4, dA_sc, dB_sc, dD_bf16);
        const double mx4_ms = bench_cublaslt_fp4(
            lt, workspace, s.M, s.N, s.K, CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0,
            dA_fp4, dB_fp4, dA_sc, dB_sc, dD_bf16);
        const double bf16_ms = bench_cublaslt_bf16(
            lt, workspace, s.M, s.N, s.K, dA_bf16, dB_bf16, dD_bf16);
        const double lut_ms = (s.M <= 512)
            ? bench_fp4_lut_kernel(s.M, s.N, s.K, dA_bf16, dB_fp4, dB_sc, dY_f32)
            : -1.0;

        auto fmt_tf = [&](double ms) -> double {
            return (ms > 0.0) ? (flops / (ms * 1e-3)) / 1e12 : 0.0;
        };
        const double nv4_tf = fmt_tf(nv4_ms);
        const double mx4_tf = fmt_tf(mx4_ms);
        const double bf16_tf = fmt_tf(bf16_ms);
        const double lut_tf = fmt_tf(lut_ms);
        const double speedup = (nv4_ms > 0.0 && lut_ms > 0.0) ? (lut_ms / nv4_ms) : 0.0;

        std::printf("%-18s %5d %5d %5d | %6.3f / %6.1f | %6.3f / %6.1f | %6.3f / %6.1f | %6.3f / %6.2f | %7.1fx\n",
                    s.label, s.M, s.N, s.K,
                    nv4_ms, nv4_tf, mx4_ms, mx4_tf, bf16_ms, bf16_tf, lut_ms, lut_tf, speedup);
    }

    cublasLtDestroy(lt);
    cudaFree(workspace);
    cudaFree(dA_bf16);
    cudaFree(dB_bf16);
    cudaFree(dD_bf16);
    cudaFree(dY_f32);
    cudaFree(dA_fp4);
    cudaFree(dB_fp4);
    cudaFree(dA_sc);
    cudaFree(dB_sc);
    return 0;
}
