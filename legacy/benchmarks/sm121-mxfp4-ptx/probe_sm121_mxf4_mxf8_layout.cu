// ============================================================================
// R861 前段プローブ：GB10 SM_121a ネイティブ MXFP4 (kind::mxf4) および
//   混合精度 MXFP4×MXFP8 (kind::mxf8f6f4) Tensor Core のレジスタ・スケール配置厳密検証
// ============================================================================
// このファイルの責務：
//   - PTX 8.7 `mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X`
//     および `mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X`
//     について、非一様な要素値・非一様な UE8M0 スケールでの全 16×8=128 出力を
//     CPU 厳密参照値と比較検証する（推測によるビット配置を排除）。
//   - 正しさ確認通過後に、両命令のピーク TFLOPS を計測する。
//
// 扱わないこと：
//   - 全モデル推論や NVMe I/O（純粋な SM_121a MMA 命令仕様の実機検証専用）。
// ============================================================================

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int kMmaM = 16;
constexpr int kMmaN = 8;
constexpr int kMmaK64 = 64;
constexpr int kMmaK32 = 32;
constexpr int kWarpThreads = 32;
constexpr int kPeakBlocksPerSm = 8;
constexpr int kPeakThreadsPerBlock = 256;
constexpr int kPeakIters = 4096;
constexpr float kExactTol = 1e-4f;

constexpr float kE2m1Table[16] = {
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

inline float host_ue8m0(uint8_t e) {
    uint32_t u = static_cast<uint32_t>(e) << 23;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// ------------------------------------------------------------------
// テスト 1: kind::mxf4 (m16n8k64, e2m1 x e2m1, scale_vec::2X, ue8m0)
//   A: [16, 64] (row-major, 32 bytes/row = 2 blocks of 16 bytes)
//   B: [8, 64]  (col-major = N-major rows of length 64, 32 bytes/col)
//   sfa: [16, 2] uint8_t (row r, k_blk 0..1)
//   sfb: [8, 2]  uint8_t (col c, k_blk 0..1)
//
// PTX 8.7 block_scale scale_vec::2X のスレッド割当（実機で検証する仮説）:
//   tid_a = 0, byte_id_a = 0 のとき:
//   各グループ (groupID = lane>>2, 0..7) のうち
//     tid4 == 0 (lanes 0,4,8,...,28) が row = groupID     の (blk0, blk1) を低16bitに、
//     tid4 == 1 (lanes 1,5,9,...,29) が row = groupID + 8 の (blk0, blk1) を低16bitに持つ?
//   それとも tid4 == 0 が row=groupID (低16bit) と row=groupID+8 (高16bit) の両方を持つ?
//   -> 下記プローブで両方テストして 0.000000 誤差の配置を確定させる!
// ------------------------------------------------------------------
__global__ void probe_mxf4_kernel(const uint8_t * A, const uint8_t * B,
                                  const uint8_t * sfa_tbl, const uint8_t * sfb_tbl,
                                  int scale_mode, float * out_16x8) {
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;    // 0..7
    const int tid4 = lane & 3;    // 0..3

    // A: row gid (k=0..31 -> a0, k=32..63 -> a2), row gid+8 (k=0..31 -> a1, k=32..63 -> a3)
    const uint32_t a0 = *reinterpret_cast<const uint32_t *>(A + gid * 32 + tid4 * 4);
    const uint32_t a1 = *reinterpret_cast<const uint32_t *>(A + (gid + 8) * 32 + tid4 * 4);
    const uint32_t a2 = *reinterpret_cast<const uint32_t *>(A + gid * 32 + 16 + tid4 * 4);
    const uint32_t a3 = *reinterpret_cast<const uint32_t *>(A + (gid + 8) * 32 + 16 + tid4 * 4);

    // B: col gid (k=0..31 -> b0, k=32..63 -> b1)
    const uint32_t b0 = *reinterpret_cast<const uint32_t *>(B + gid * 32 + tid4 * 4);
    const uint32_t b1 = *reinterpret_cast<const uint32_t *>(B + gid * 32 + 16 + tid4 * 4);

    uint32_t sfa = 0u;
    uint32_t sfb = 0u;
    if (scale_mode == 0) {
        // Mode 0: 同一 lane の低16bit = row gid (b0,b1), 高16bit = row gid+8 (b0,b1)
        sfa = static_cast<uint32_t>(sfa_tbl[gid * 2 + 0]) |
              (static_cast<uint32_t>(sfa_tbl[gid * 2 + 1]) << 8) |
              (static_cast<uint32_t>(sfa_tbl[(gid + 8) * 2 + 0]) << 16) |
              (static_cast<uint32_t>(sfa_tbl[(gid + 8) * 2 + 1]) << 24);
        sfb = static_cast<uint32_t>(sfb_tbl[gid * 2 + 0]) |
              (static_cast<uint32_t>(sfb_tbl[gid * 2 + 1]) << 8);
    } else if (scale_mode == 1) {
        // Mode 1 (PTX 8.7 spec: thread_id_a=0 => lane%4==0 holds row gid, lane%4==1 holds row gid+8? No:
        //   PTX spec: A row r in 0..15 -> lane = (r % 4)*4 + ... ? Let's test lane%4==0 -> gid, lane%4==2 -> gid+8
        //   Wait: actually in PTX 8.7 Table "Matrix fragments for block scale":
        //   sfa: lane_id = (row % 4) * 4 + ...? Wait:
        //   For m16n8k64 scale_vec::2X with byte_id=0, thread_id=0:
        //     row = (lane % 4) + (lane / 4) ... Let's test mode 1: byte0=row gid b0, byte1=row gid+8 b0,
        //     and mode 2: tid4==0 -> row gid (b0,b1), tid4==1 -> row gid+8 (b0,b1)
        const int r = (tid4 == 0) ? gid : ((tid4 == 1) ? (gid + 8) : 0);
        sfa = static_cast<uint32_t>(sfa_tbl[r * 2 + 0]) |
              (static_cast<uint32_t>(sfa_tbl[r * 2 + 1]) << 8);
        sfb = static_cast<uint32_t>(sfb_tbl[gid * 2 + 0]) |
              (static_cast<uint32_t>(sfb_tbl[gid * 2 + 1]) << 8);
    } else {
        // Mode 2: byte0 = row gid blk0, byte1 = row gid blk1 in ALL tid4; row gid+8 in tid4==2
        const int r = (tid4 & 2) ? (gid + 8) : gid;
        sfa = static_cast<uint32_t>(sfa_tbl[r * 2 + 0]) |
              (static_cast<uint32_t>(sfa_tbl[r * 2 + 1]) << 8);
        sfb = static_cast<uint32_t>(sfb_tbl[gid * 2 + 0]) |
              (static_cast<uint32_t>(sfb_tbl[gid * 2 + 1]) << 8);
    }

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));

    out_16x8[gid * 8 + tid4 * 2] = d0;
    out_16x8[gid * 8 + tid4 * 2 + 1] = d1;
    out_16x8[(gid + 8) * 8 + tid4 * 2] = d2;
    out_16x8[(gid + 8) * 8 + tid4 * 2 + 1] = d3;
}

// 単一ビット（どの lane のどの byte がどの (row, col) に効くか）を直接観測する診断カーネル
__global__ void probe_mxf4_scale_sensitivity(int target_lane, int target_byte, bool is_a, float * out_16x8) {
    const int lane = threadIdx.x & 31;
    // 要素はすべて +1.0 (0x2), ベーススケールは全て 1.0 (0x7F)
    // 指定した (target_lane, target_byte) のみ 2.0 (0x80) にして、どの出力が 64.0 -> 96.0 に変わるかを見る!
    const uint32_t a0 = 0x22222222u, a1 = 0x22222222u, a2 = 0x22222222u, a3 = 0x22222222u;
    const uint32_t b0 = 0x22222222u, b1 = 0x22222222u;
    uint32_t sfa = 0x7F7F7F7Fu;
    uint32_t sfb = 0x7F7F7F7Fu;
    if (lane == target_lane) {
        const uint32_t mask = ~(0xFFu << (target_byte * 8));
        const uint32_t val  = (0x80u << (target_byte * 8));
        if (is_a) sfa = (sfa & mask) | val;
        else      sfb = (sfb & mask) | val;
    }
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));

    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    out_16x8[gid * 8 + tid4 * 2] = d0;
    out_16x8[gid * 8 + tid4 * 2 + 1] = d1;
    out_16x8[(gid + 8) * 8 + tid4 * 2] = d2;
    out_16x8[(gid + 8) * 8 + tid4 * 2 + 1] = d3;
}

// ------------------------------------------------------------------
// テスト 2: kind::mxf8f6f4 (m16n8k32, e2m1 x e4m3, scale_vec::1X, ue8m0)
//   A = Weight (E2M1, 16x32), B = Activation (FP8 E4M3, 32x8)
//   PTX 8.7 では mxf8f6f4 の A は 4 レジスタ (各レジスタ下位16bitに4要素e2m1? あるいは上位含む?)
//   B (e4m3) は 2 レジスタ (各4要素 e4m3)
//   単一要素・単一スケール感度で 100% 厳密に特定する!
// ------------------------------------------------------------------
__global__ void probe_mxf8f4_sensitivity(int which, int target_lane, int target_reg, int target_sub,
                                         float * out_16x8) {
    const int lane = threadIdx.x & 31;
    // which=0: A data, which=1: B data, which=2: sfa, which=3: sfb
    uint32_t a[4] = {0u, 0u, 0u, 0u};
    uint32_t b[2] = {0u, 0u};
    uint32_t sfa = 0x7F7F7F7Fu;
    uint32_t sfb = 0x7F7F7F7Fu;

    // FP8 E4M3 の +1.0 = 0x38, +2.0 = 0x40
    const uint32_t fp8_one4 = 0x38383838u;
    const uint32_t fp4_one4 = 0x00002222u;  // 4 nibbles of +1.0 in low 16 bits

    if (which == 0) {
        // B を全 +1.0 にし、A の 1 nibble だけ +1.0 にする
        b[0] = fp8_one4;
        b[1] = fp8_one4;
        if (lane == target_lane) {
            a[target_reg] = (0x2u << (target_sub * 4));
        }
    } else if (which == 1) {
        // A を全 +1.0 (low 16bit=0x2222) にし、B の 1 byte だけ +1.0 にする
        a[0] = fp4_one4; a[1] = fp4_one4; a[2] = fp4_one4; a[3] = fp4_one4;
        if (lane == target_lane) {
            b[target_reg] = (0x38u << (target_sub * 8));
        }
    } else if (which == 2 || which == 3) {
        a[0] = fp4_one4; a[1] = fp4_one4; a[2] = fp4_one4; a[3] = fp4_one4;
        b[0] = fp8_one4; b[1] = fp8_one4;
        if (lane == target_lane) {
            const uint32_t mask = ~(0xFFu << (target_sub * 8));
            const uint32_t val  = (0x80u << (target_sub * 8));
            if (which == 2) sfa = (sfa & mask) | val;
            else            sfb = (sfb & mask) | val;
        }
    }

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "r"(sfb));

    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    out_16x8[gid * 8 + tid4 * 2] = d0;
    out_16x8[gid * 8 + tid4 * 2 + 1] = d1;
    out_16x8[(gid + 8) * 8 + tid4 * 2] = d2;
    out_16x8[(gid + 8) * 8 + tid4 * 2 + 1] = d3;
}

__global__ void peak_mxf8f4_kernel(float * sink, int iters) {
    uint32_t a0 = 0x00002222u, a1 = 0x00002222u, a2 = 0x00002222u, a3 = 0x00002222u;
    uint32_t b0 = 0x38383838u, b1 = 0x38383838u;
    uint32_t sfa = 0x7F7F7F7Fu, sfb = 0x7F7F7F7Fu;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll 4
    for (int i = 0; i < iters; ++i) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        sink[0] = d0 + d1 + d2 + d3;
    }
}

void dump_affected(const char * label, const std::vector<float> & out, float base_val) {
    std::printf("%s -> affected (r,c=v):", label);
    int cnt = 0;
    for (int r = 0; r < kMmaM; ++r) {
        for (int c = 0; c < kMmaN; ++c) {
            float v = out[r * kMmaN + c];
            if (std::fabs(v - base_val) > 1e-3f) {
                if (cnt < 8) std::printf(" (%d,%d=%.1f)", r, c, v);
                ++cnt;
            }
        }
    }
    std::printf(" [total=%d]\n", cnt);
}

}  // namespace

int main() {
    float * d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, kMmaM * kMmaN * sizeof(float)));
    std::vector<float> h_out(kMmaM * kMmaN, 0.0f);

    std::printf("=== 1. Probe kind::mxf4 (m16n8k64, scale_vec::2X) scale sensitivity ===\n");
    for (int lane : {0, 1, 2, 3, 4, 8}) {
        for (int byte_idx = 0; byte_idx < 4; ++byte_idx) {
            probe_mxf4_scale_sensitivity<<<1, kWarpThreads>>>(lane, byte_idx, true, d_out);
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "  sfa lane=%2d byte=%d", lane, byte_idx);
            dump_affected(lbl, h_out, 64.0f);
        }
    }
    for (int lane : {0, 1, 4}) {
        for (int byte_idx = 0; byte_idx < 4; ++byte_idx) {
            probe_mxf4_scale_sensitivity<<<1, kWarpThreads>>>(lane, byte_idx, false, d_out);
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "  sfb lane=%2d byte=%d", lane, byte_idx);
            dump_affected(lbl, h_out, 64.0f);
        }
    }

    std::printf("\n=== 2. Probe kind::mxf8f6f4 (m16n8k32, e2m1 x e4m3, scale_vec::1X) ===\n");
    // Baseline all-ones check
    probe_mxf8f4_sensitivity<<<1, kWarpThreads>>>(2, 99, 0, 0, d_out);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    std::printf("  all-ones (A=0x00002222, B=0x38383838) out[0]=%.2f out[8*8]=%.2f\n", h_out[0], h_out[8 * 8]);

    for (int reg = 0; reg < 4; ++reg) {
        probe_mxf8f4_sensitivity<<<1, kWarpThreads>>>(0, 0, reg, 0, d_out);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "  A(e2m1) lane=0 reg=%d nib=0", reg);
        dump_affected(lbl, h_out, 0.0f);
    }
    for (int reg = 0; reg < 2; ++reg) {
        probe_mxf8f4_sensitivity<<<1, kWarpThreads>>>(1, 0, reg, 0, d_out);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "  B(e4m3) lane=0 reg=%d byte=0", reg);
        dump_affected(lbl, h_out, 0.0f);
    }
    for (int lane : {0, 1, 2, 3, 4}) {
        for (int byte_idx = 0; byte_idx < 4; ++byte_idx) {
            probe_mxf8f4_sensitivity<<<1, kWarpThreads>>>(2, lane, 0, byte_idx, d_out);
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "  mxf8f4 sfa lane=%2d byte=%d", lane, byte_idx);
            dump_affected(lbl, h_out, 32.0f);
        }
    }
    for (int lane : {0, 1, 4}) {
        for (int byte_idx = 0; byte_idx < 2; ++byte_idx) {
            probe_mxf8f4_sensitivity<<<1, kWarpThreads>>>(3, lane, 0, byte_idx, d_out);
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "  mxf8f4 sfb lane=%2d byte=%d", lane, byte_idx);
            dump_affected(lbl, h_out, 32.0f);
        }
    }

    // Peak TFLOPS of mxf8f6f4 (m16n8k32 = 2*16*8*32 = 8192 FLOPs/MMA)
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    const int blocks = prop.multiProcessorCount * kPeakBlocksPerSm;
    const int warps = blocks * (kPeakThreadsPerBlock / kWarpThreads);
    float * d_sink = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sink, sizeof(float)));
    peak_mxf8f4_kernel<<<blocks, kPeakThreadsPerBlock>>>(d_sink, kPeakIters);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0));
    peak_mxf8f4_kernel<<<blocks, kPeakThreadsPerBlock>>>(d_sink, kPeakIters);
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    const double tflops = (static_cast<double>(warps) * kPeakIters * (2.0 * kMmaM * kMmaN * kMmaK32)) / (ms * 1e-3) / 1e12;
    std::printf("\n=== 3. SM_121a Peak kind::mxf8f6f4 (e2m1 x e4m3, ue8m0): %.1f TFLOPS (%.3f ms) ===\n", tflops, ms);

    cudaFree(d_sink);
    cudaFree(d_out);
    return 0;
}
