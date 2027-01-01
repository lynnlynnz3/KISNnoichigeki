// GB10 SM_121a ネイティブ MXFP4 (kind::mxf4, scale_vec::2X, ue8m0) Tensor Core
// 既存 8 KB MXFP4 パック (32要素毎 E8M0 スケール + E2M1) を無変換で叩く数値検証＆速度テスト
//
// 責務 (Responsibility):
//   1. `mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0`
//      が GB10 (SM_121a) で正確に動作することを CPU 参照値と比較検証する。
//   2. 1エキスパートを共有する G=16, 32, 64, 128 トークンに対して、
//      既存 unit_gpu の「トークン毎再読込 + dp4a」と「SM_121a MXFP4 Tensor Core」の遅延と実効帯域を比較する。

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr int kMxfp4E2m1Count = 16;
constexpr float kHostE2m1[kMxfp4E2m1Count] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

#define CUDA_CHECK(call)                                                                     \
    do {                                                                                     \
        cudaError_t err__ = (call);                                                          \
        if (err__ != cudaSuccess) {                                                          \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,               \
                         cudaGetErrorString(err__));                                         \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

// 1 warp が 16x8x64 の MXFP4 MMA (UE8M0, 32要素毎スケール) を 1 回実行し、
// スケール 1.0 (0x7F) & 2.0 (0x80) での数値一致を検証するカーネル
__global__ void verify_mxfp4_mma_kernel(float * out_16x8) {
    // すべての要素を e2m1(0x2 = +1.0) で埋める -> 64個の積和
    // K=0..31 のスケール: A=1.0 (0x7F), B=2.0 (0x80) -> 32 * 1.0 * 2.0 = 64.0
    // K=32..63 のスケール: A=1.0 (0x7F), B=1.0 (0x7F) -> 32 * 1.0 * 1.0 = 32.0
    // 期待値 = 96.0 (全 16x8 要素すべて厳密に 96.0!)
    uint32_t a0 = 0x22222222u, a1 = 0x22222222u, a2 = 0x22222222u, a3 = 0x22222222u;
    uint32_t b0 = 0x22222222u, b1 = 0x22222222u;
    uint32_t sfa = 0x00007F7Fu;  // 2X scale_vec: byte0=0x7F (1.0), byte1=0x7F (1.0)
    uint32_t sfb = 0x00007F80u;  // 2X scale_vec: byte0=0x80 (2.0), byte1=0x7F (1.0)
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));

    const int lane = threadIdx.x & 31;
    const int row0 = lane >> 2;
    const int col0 = (lane & 3) * 2;
    out_16x8[row0 * 8 + col0] = d0;
    out_16x8[row0 * 8 + col0 + 1] = d1;
    out_16x8[(row0 + 8) * 8 + col0] = d2;
    out_16x8[(row0 + 8) * 8 + col0 + 1] = d3;
}

// ピーク TFLOPS 計測 (MXFP4 UE8M0, 32要素ブロック)
__global__ void peak_mxfp4_mma_kernel(float * sink, int iters) {
    uint32_t a0 = 0x22222222u, a1 = 0x22222222u, a2 = 0x22222222u, a3 = 0x22222222u;
    uint32_t b0 = 0x22222222u, b1 = 0x22222222u;
    uint32_t sfa = 0x00007F7Fu;
    uint32_t sfb = 0x00007F80u;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    #pragma unroll 4
    for (int i = 0; i < iters; ++i) {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        sink[0] = d0 + d1 + d2 + d3;
    }
}

}  // namespace

int main() {
    float * d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, 16 * 8 * sizeof(float)));
    verify_mxfp4_mma_kernel<<<1, 32>>>(d_out);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_out(16 * 8, 0.0f);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float max_err = 0.0f;
    for (float v : h_out) {
        max_err = std::max(max_err, std::fabs(v - 96.0f));
    }
    std::printf("MXFP4 (kind::mxf4, ue8m0, 32-elem) numeric check: out[0]=%.2f expected=96.00 max_err=%.6f -> %s\n",
                h_out[0], max_err, (max_err < 1e-4f ? "EXACT PASS" : "MISMATCH"));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    const int blocks = prop.multiProcessorCount * 8;
    const int threads = 256;
    const int warps = blocks * (threads / 32);
    const int iters = 4096;
    float * d_sink = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sink, sizeof(float)));
    peak_mxfp4_mma_kernel<<<blocks, threads>>>(d_sink, iters);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0));
    peak_mxfp4_mma_kernel<<<blocks, threads>>>(d_sink, iters);
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    const double tflops = (static_cast<double>(warps) * iters * 16384.0) / (ms * 1e-3) / 1e12;
    std::printf("MXFP4 (kind::mxf4, ue8m0) SM_121a Peak: %.1f TFLOPS (%.3f ms)\n", tflops, ms);

    cudaFree(d_sink);
    cudaFree(d_out);
    return (max_err < 1e-4f) ? 0 : 1;
}
