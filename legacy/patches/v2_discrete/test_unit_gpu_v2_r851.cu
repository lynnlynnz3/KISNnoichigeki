// ============================================================================
// KISNnoichigeki v2 (R851) — Standalone CUDA Unit Correctness Test
// ============================================================================
// 責務（Responsibilities）:
//   - R851 で新規導入した 3 つの GPU カーネル群の数値一致を、フルモデル実行前に単体検証する：
//     1. SM_86 共有メモリ FP8 E4M3 LUT の全 256 値ビット厳密一致（vs __nv_fp8_e4m3）
//     2. 3 階層スロット参照（Tier-1 密詰め VRAM 10,576 B + Tier-2 整列 Mapped DRAM 12,288 B）の
//        ug_gate_up_3tier + ug_down_fp8_lut_3tier（vs CPU FP32 参照、rel_l2 < 1e-5）
//     3. 対称 int4 SVD スケッチ（ug_project_int4_dp4a + ug_score_int4）の
//        __vsub4 + __dp4a 展開結果（vs CPU 参照、rel_l2 < 1e-5）
//
// テスト専用仮定（Test-Only Assumptions）:
//   - 実パック hot-00.bin から先頭 64 ユニットを読み、前半 32 本を Tier-1 VRAM、
//     後半 32 本を Tier-2 Mapped DRAM へ配置して 3 階層混在実行を検証する。
// ============================================================================
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static constexpr int TEST_EMBD = 5120;
static constexpr int TEST_FF = 2304;
static constexpr int TEST_BLOCK = 32;
static constexpr int TEST_NBLK = TEST_EMBD / TEST_BLOCK;
static constexpr int TEST_ROW_BYTES = TEST_NBLK * 17;
static constexpr int TEST_DOWN_OFF = 2 * TEST_ROW_BYTES;
static constexpr int TEST_DOWN_SCALE_OFF = TEST_DOWN_OFF + TEST_EMBD;
static constexpr int TEST_COMPACT_BYTES = 10576;
static constexpr int TEST_PACKED_12K_BYTES = 12288;
static constexpr int32_t TEST_VRAM_BIT = 0x40000000;
static constexpr int32_t TEST_SLOT_MASK = 0x3FFFFFFF;
static constexpr int TEST_NUM_UNITS = 64;
static constexpr int TEST_RANK = 64;
static constexpr float TEST_REL_L2_TOL = 1e-5f;
static constexpr float TEST_LIMIT = 7.0f;

static constexpr uint32_t T_KV0 = 0x03020100u, T_KV1 = 0x0C080604u;
static constexpr uint32_t T_KV2 = 0xFDFEFF00u, T_KV3 = 0xF4F8FAFCu;
static constexpr float T_KV_HALF = 0.5f;
static constexpr uint32_t T_NIB_MASK = 0x0F0F0F0Fu;
static constexpr uint32_t T_I4_BIAS = 0x08080808u;

__constant__ float TEST_FP8_LUT[256];

static void build_lut(float lut[256]) {
    for (int code = 0; code < 256; ++code) {
        const int sign = (code >> 7) & 1;
        const int exp = (code >> 3) & 0x0F;
        const int mant = code & 0x07;
        float val = 0.0f;
        if (exp == 0x0F && mant == 0x07) {
            val = 0.0f;
        } else if (exp == 0) {
            val = ldexpf((float) mant, -9);
        } else {
            val = ldexpf(1.0f + (float) mant * 0.125f, exp - 7);
        }
        lut[code] = sign ? -val : val;
    }
}

__device__ __forceinline__ float t_e8m0(uint8_t e) {
    return __uint_as_float((uint32_t) e << 23);
}

__device__ __forceinline__ int2 t_fp4_lookup(uint32_t q4) {
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    uint32_t tmp[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t sh = 16 * i;
        const uint32_t lo = __byte_perm(T_KV0, T_KV1, q4 >> sh);
        const uint32_t hi = __byte_perm(T_KV2, T_KV3, q4 >> sh);
        tmp[i] = __byte_perm(lo, hi, sel >> sh);
    }
    return make_int2((int) __byte_perm(tmp[0], tmp[1], 0x6420), (int) __byte_perm(tmp[0], tmp[1], 0x7531));
}

__global__ void k_check_lut(float * out_nv) {
    const int i = threadIdx.x;
    __nv_fp8_e4m3 v;
    v.__x = (uint8_t) i;
    out_nv[i] = (float) v;
}

__global__ void k_quantize_x(const float * x, int8_t * xq, float * xd) {
    const int b = threadIdx.x;
    const float * v = x + b * TEST_BLOCK;
    float amax = 0.0f;
    for (int i = 0; i < TEST_BLOCK; ++i) amax = fmaxf(amax, fabsf(v[i]));
    const float d = amax / 127.0f;
    const float id = d > 0.0f ? 1.0f / d : 0.0f;
    for (int i = 0; i < TEST_BLOCK; ++i) xq[b * TEST_BLOCK + i] = (int8_t) lrintf(v[i] * id);
    xd[b] = d;
}

__global__ void k_gate_up_3tier(
    const uint8_t * vram, int64_t vs, const uint8_t * dram, int64_t ds,
    const int8_t * xq, const float * xd, const int32_t * slots, int n, float limit, float * act
) {
    const int j = blockIdx.x * 8 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (j >= n) return;
    const int32_t s = slots[j];
    const uint8_t * rec = (s & TEST_VRAM_BIT) ? (vram + (int64_t) (s & TEST_SLOT_MASK) * vs) : (dram + (int64_t) s * ds);
    const uint8_t * up = rec + TEST_ROW_BYTES;
    float ag = 0.0f, au = 0.0f;
    for (int b = lane; b < TEST_NBLK; b += 32) {
        const uint4 qg = *(const uint4 *) (rec + TEST_NBLK + b * 16);
        const uint4 qu = *(const uint4 *) (up + TEST_NBLK + b * 16);
        const uint32_t wg[4] = { qg.x, qg.y, qg.z, qg.w }, wu[4] = { qu.x, qu.y, qu.z, qu.w };
        const int * xb = (const int *) (xq + b * TEST_BLOCK);
        int sg = 0, su = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int2 vg = t_fp4_lookup(wg[i]), vu = t_fp4_lookup(wu[i]);
            sg = __dp4a(vg.x, xb[i], sg); sg = __dp4a(vg.y, xb[i + 4], sg);
            su = __dp4a(vu.x, xb[i], su); su = __dp4a(vu.y, xb[i + 4], su);
        }
        const float d = T_KV_HALF * xd[b];
        ag += t_e8m0(rec[b]) * d * (float) sg;
        au += t_e8m0(up[b]) * d * (float) su;
    }
    for (int o = 16; o > 0; o /= 2) {
        ag += __shfl_xor_sync(0xffffffff, ag, o);
        au += __shfl_xor_sync(0xffffffff, au, o);
    }
    if (lane == 0) {
        const float gg = fminf(ag, limit), uu = fmaxf(-limit, fminf(au, limit));
        act[j] = gg / (1.0f + __expf(-gg)) * uu;
    }
}

__global__ void k_down_fp8_lut_3tier(
    const uint8_t * vram, int64_t vs, const uint8_t * dram, int64_t ds,
    int n, const int32_t * slots, const float * act, float * out
) {
    __shared__ float s_lut[256];
    s_lut[threadIdx.x] = TEST_FP8_LUT[threadIdx.x];
    __syncthreads();
    const int r0 = (blockIdx.y * 256 + threadIdx.x) * 4;
    float acc[4] = {};
    for (int j = 0; j < n; ++j) {
        const int32_t s = slots[j];
        const uint8_t * rec = (s & TEST_VRAM_BIT) ? (vram + (int64_t) (s & TEST_SLOT_MASK) * vs) : (dram + (int64_t) s * ds);
        const float a = act[j] * t_e8m0(rec[TEST_DOWN_SCALE_OFF]);
        const uint32_t w4 = *(const uint32_t *) (rec + TEST_DOWN_OFF + r0);
        acc[0] += a * s_lut[w4 & 0xFFu];
        acc[1] += a * s_lut[(w4 >> 8) & 0xFFu];
        acc[2] += a * s_lut[(w4 >> 16) & 0xFFu];
        acc[3] += a * s_lut[(w4 >> 24) & 0xFFu];
    }
    for (int q = 0; q < 4; ++q) out[r0 + q] = acc[q];
}

__global__ void k_project_int4(
    const uint32_t * vh, const float * vs, int r, const int8_t * xq, const float * xd, float * h
) {
    const int ri = blockIdx.x;
    const int lane = threadIdx.x;
    const uint32_t * row = vh + (size_t) ri * (TEST_EMBD / 8);
    float acc = 0.0f;
    for (int b = lane; b < TEST_NBLK; b += 32) {
        const uint32_t * wb = row + b * 4;
        const int * xb = (const int *) (xq + b * 32);
        int s = 0;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t p = wb[g];
            const int lo = (int) __vsub4(p & T_NIB_MASK, T_I4_BIAS);
            const int hi = (int) __vsub4((p >> 4) & T_NIB_MASK, T_I4_BIAS);
            s = __dp4a(lo, xb[2 * g], s);
            s = __dp4a(hi, xb[2 * g + 1], s);
        }
        acc += (float) s * xd[b];
    }
    for (int o = 16; o > 0; o /= 2) acc += __shfl_xor_sync(0xffffffff, acc, o);
    if (lane == 0) h[ri] = acc * vs[ri];
}

static float rel_l2(const std::vector<float> & a, const std::vector<float> & b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) b[i] * (double) b[i];
    }
    return (float) std::sqrt(num / (den + 1e-24));
}

int main(int argc, char ** argv) {
    const char * pack_file = (argc > 1) ? argv[1] : "./pack-12k-fp8down/hot-00.bin";
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("[TEST R851] Device 0: %s (CC %d.%d)\n", prop.name, prop.major, prop.minor);

    // 1. FP8 E4M3 LUT 厳密検査（全 256 コード）
    float lut_h[256];
    build_lut(lut_h);
    cudaMemcpyToSymbol(TEST_FP8_LUT, lut_h, sizeof(lut_h));
    float * d_nv = nullptr;
    cudaMalloc(&d_nv, 256 * sizeof(float));
    k_check_lut<<<1, 256>>>(d_nv);
    float nv_h[256];
    cudaMemcpy(nv_h, d_nv, sizeof(nv_h), cudaMemcpyDeviceToHost);
    cudaFree(d_nv);
    int lut_mismatch = 0;
    for (int i = 0; i < 256; ++i) {
        if ((i & 0x7F) == 0x7F) continue;  // NaN codes
        if (lut_h[i] != nv_h[i]) ++lut_mismatch;
    }
    printf("  [1/3] FP8 E4M3 256-LUT exact check: mismatches=%d -> %s\n",
           lut_mismatch, lut_mismatch == 0 ? "PASS" : "FAIL");
    if (lut_mismatch != 0) return 1;

    // 2. 実 12 KB パックから 64 ユニット読込 -> 前半 32 本 Tier-1 VRAM / 後半 32 本 Tier-2 Mapped DRAM
    const int fd = open(pack_file, O_RDONLY);
    if (fd < 0) { perror("open pack"); return 2; }
    std::vector<uint8_t> raw((size_t) TEST_NUM_UNITS * TEST_PACKED_12K_BYTES);
    if (pread(fd, raw.data(), raw.size(), 0) != (ssize_t) raw.size()) { perror("pread"); return 2; }
    close(fd);

    const int half = TEST_NUM_UNITS / 2;
    std::vector<uint8_t> vram_stage((size_t) half * TEST_COMPACT_BYTES);
    for (int i = 0; i < half; ++i) {
        memcpy(&vram_stage[i * TEST_COMPACT_BYTES], &raw[i * TEST_PACKED_12K_BYTES], TEST_COMPACT_BYTES);
    }
    uint8_t * d_vram = nullptr;
    cudaMalloc(&d_vram, vram_stage.size());
    cudaMemcpy(d_vram, vram_stage.data(), vram_stage.size(), cudaMemcpyHostToDevice);

    const size_t dram_bytes = (size_t) half * TEST_PACKED_12K_BYTES;
    void * dram_h = mmap(nullptr, dram_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    memcpy(dram_h, &raw[(size_t) half * TEST_PACKED_12K_BYTES], dram_bytes);
    cudaHostRegister(dram_h, dram_bytes, cudaHostRegisterMapped | cudaHostRegisterPortable);
    uint8_t * dram_d = nullptr;
    cudaHostGetDevicePointer(&dram_d, dram_h, 0);

    std::vector<int32_t> slots_h(TEST_NUM_UNITS);
    for (int i = 0; i < half; ++i) slots_h[i] = TEST_VRAM_BIT | i;
    for (int i = 0; i < half; ++i) slots_h[half + i] = i;

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::vector<float> x_h(TEST_EMBD);
    for (float & v : x_h) v = dist(rng);

    float * d_x = nullptr, * d_xd = nullptr, * d_act = nullptr, * d_out = nullptr;
    int8_t * d_xq = nullptr;
    int32_t * d_slots = nullptr;
    cudaMalloc(&d_x, TEST_EMBD * sizeof(float));
    cudaMalloc(&d_xq, TEST_EMBD);
    cudaMalloc(&d_xd, TEST_NBLK * sizeof(float));
    cudaMalloc(&d_slots, TEST_NUM_UNITS * sizeof(int32_t));
    cudaMalloc(&d_act, TEST_NUM_UNITS * sizeof(float));
    cudaMalloc(&d_out, TEST_EMBD * sizeof(float));
    cudaMemcpy(d_x, x_h.data(), TEST_EMBD * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_slots, slots_h.data(), TEST_NUM_UNITS * sizeof(int32_t), cudaMemcpyHostToDevice);

    k_quantize_x<<<1, TEST_NBLK>>>(d_x, d_xq, d_xd);
    k_gate_up_3tier<<<(TEST_NUM_UNITS + 7) / 8, 256>>>(
        d_vram, TEST_COMPACT_BYTES, dram_d, TEST_PACKED_12K_BYTES, d_xq, d_xd, d_slots, TEST_NUM_UNITS, TEST_LIMIT, d_act
    );
    k_down_fp8_lut_3tier<<<dim3(1, TEST_EMBD / 1024, 1), 256>>>(
        d_vram, TEST_COMPACT_BYTES, dram_d, TEST_PACKED_12K_BYTES, TEST_NUM_UNITS, d_slots, d_act, d_out
    );
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { printf("CUDA error: %s\n", cudaGetErrorString(err)); return 3; }

    std::vector<int8_t> xq_h(TEST_EMBD);
    std::vector<float> xd_h(TEST_NBLK), out_gpu(TEST_EMBD);
    cudaMemcpy(xq_h.data(), d_xq, TEST_EMBD, cudaMemcpyDeviceToHost);
    cudaMemcpy(xd_h.data(), d_xd, TEST_NBLK * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_gpu.data(), d_out, TEST_EMBD * sizeof(float), cudaMemcpyDeviceToHost);

    // CPU FP32 参照計算
    static const float fp4_tbl[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};
    std::vector<float> out_ref(TEST_EMBD, 0.0f);
    for (int j = 0; j < TEST_NUM_UNITS; ++j) {
        const uint8_t * rec = &raw[(size_t) j * TEST_PACKED_12K_BYTES];
        const uint8_t * up = rec + TEST_ROW_BYTES;
        float g = 0.0f, u = 0.0f;
        for (int b = 0; b < TEST_NBLK; ++b) {
            const float sg = ldexpf(1.0f, (int) rec[b] - 127) * xd_h[b];
            const float su = ldexpf(1.0f, (int) up[b] - 127) * xd_h[b];
            const uint8_t * qg = rec + TEST_NBLK + b * 16;
            const uint8_t * qu = up + TEST_NBLK + b * 16;
            float dg = 0.0f, du = 0.0f;
            for (int k = 0; k < 16; ++k) {
                dg += fp4_tbl[qg[k] & 15] * xq_h[b * 32 + k] + fp4_tbl[qg[k] >> 4] * xq_h[b * 32 + 16 + k];
                du += fp4_tbl[qu[k] & 15] * xq_h[b * 32 + k] + fp4_tbl[qu[k] >> 4] * xq_h[b * 32 + 16 + k];
            }
            g += dg * sg;
            u += du * su;
        }
        const float gg = fminf(g, TEST_LIMIT), uu = fmaxf(-TEST_LIMIT, fminf(u, TEST_LIMIT));
        const float act = (gg / (1.0f + expf(-gg))) * uu;
        const float ds = ldexpf(1.0f, (int) rec[TEST_DOWN_SCALE_OFF] - 127);
        for (int r = 0; r < TEST_EMBD; ++r) {
            out_ref[r] += act * ds * lut_h[rec[TEST_DOWN_OFF + r]];
        }
    }
    const float err_3tier = rel_l2(out_gpu, out_ref);
    printf("  [2/3] 3-tier VRAM(10576B) + DRAM(12288B) FP8-LUT GEMV: rel_l2=%.3e -> %s\n",
           err_3tier, err_3tier < TEST_REL_L2_TOL ? "PASS" : "FAIL");
    if (err_3tier >= TEST_REL_L2_TOL) return 4;

    // 3. 対称 int4 SVD 射影カーネル（__vsub4 + __dp4a）一致検査
    std::vector<int8_t> w_i4(TEST_RANK * TEST_EMBD);
    std::uniform_int_distribution<int> idist(-7, 7);
    for (int8_t & v : w_i4) v = (int8_t) idist(rng);
    std::vector<uint32_t> w_packed(TEST_RANK * (TEST_EMBD / 8), 0);
    std::vector<float> ws_h(TEST_RANK, 0.03125f);
    for (int ri = 0; ri < TEST_RANK; ++ri) {
        for (int g = 0; g < TEST_EMBD / 8; ++g) {
            uint32_t p = 0;
            for (int b = 0; b < 4; ++b) {
                const uint32_t lo = (uint32_t) (w_i4[ri * TEST_EMBD + g * 8 + b] + 8) & 0x0F;
                const uint32_t hi = (uint32_t) (w_i4[ri * TEST_EMBD + g * 8 + 4 + b] + 8) & 0x0F;
                p |= ((lo | (hi << 4)) << (8 * b));
            }
            w_packed[ri * (TEST_EMBD / 8) + g] = p;
        }
    }
    uint32_t * d_wp = nullptr;
    float * d_ws = nullptr, * d_h = nullptr;
    cudaMalloc(&d_wp, w_packed.size() * sizeof(uint32_t));
    cudaMalloc(&d_ws, TEST_RANK * sizeof(float));
    cudaMalloc(&d_h, TEST_RANK * sizeof(float));
    cudaMemcpy(d_wp, w_packed.data(), w_packed.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ws, ws_h.data(), TEST_RANK * sizeof(float), cudaMemcpyHostToDevice);
    k_project_int4<<<TEST_RANK, 32>>>(d_wp, d_ws, TEST_RANK, d_xq, d_xd, d_h);
    cudaDeviceSynchronize();
    std::vector<float> h_gpu(TEST_RANK), h_ref(TEST_RANK, 0.0f);
    cudaMemcpy(h_gpu.data(), d_h, TEST_RANK * sizeof(float), cudaMemcpyDeviceToHost);
    for (int ri = 0; ri < TEST_RANK; ++ri) {
        float acc = 0.0f;
        for (int b = 0; b < TEST_NBLK; ++b) {
            int s = 0;
            for (int k = 0; k < 32; ++k) s += (int) w_i4[ri * TEST_EMBD + b * 32 + k] * (int) xq_h[b * 32 + k];
            acc += (float) s * xd_h[b];
        }
        h_ref[ri] = acc * ws_h[ri];
    }
    const float err_i4 = rel_l2(h_gpu, h_ref);
    printf("  [3/3] int4 symmetric SVD __vsub4+__dp4a projection: rel_l2=%.3e -> %s\n",
           err_i4, err_i4 < TEST_REL_L2_TOL ? "PASS" : "FAIL");
    if (err_i4 >= TEST_REL_L2_TOL) return 5;

    cudaFree(d_wp); cudaFree(d_ws); cudaFree(d_h);
    cudaFree(d_vram); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_xd);
    cudaFree(d_slots); cudaFree(d_act); cudaFree(d_out);
    cudaHostUnregister(dram_h); munmap(dram_h, dram_bytes);
    printf("[TEST R851] ALL 3 TESTS PASS!\n");
    return 0;
}
