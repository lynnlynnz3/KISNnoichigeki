// R844 単体テスト：ug_down_mxfp4 カーネルの数値正確性を CPU 参照実装と厳密比較する。
// 責務：
//   - MXFP4 形式の down 列（scales[160] | ggml qs[160][16]、1 レコード 8,192 B）に対する
//     ug_down_mxfp4 カーネルの出力が、CPU の素直な FP4 復号＋積和と相対 L2 誤差 < 1e-5 で一致することを検証する。
//   - 0・負値・最大値 6.0・不均等な act・欠損スロット (job_slot == -1) をすべて含む。
// ビルド＆実行（GB10）：
//   /usr/local/cuda-13.0/bin/nvcc -O2 -arch=sm_121a test_down_mxfp4_r844.cu -o test_down_mxfp4_r844 && ./test_down_mxfp4_r844
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static constexpr int UG_EMBD = 5120;
static constexpr int UG_BLOCK = 32;
static constexpr int UG_NBLK = UG_EMBD / UG_BLOCK;            // 160
static constexpr int UG_ROW_BYTES = UG_NBLK * 17;             // 2720
static constexpr int UG_DOWN_OFF = 2 * UG_ROW_BYTES;          // 5440
static constexpr int UG_RECORD_8K = 8192;
static constexpr int UG_DOWN_SPLIT = 8;
static constexpr int UG_DOWN_FP4_THREADS = 128;
static constexpr int UG_DOWN_FP4_BLOCKS_PER_CTA = 32;
static constexpr uint32_t UG_KV0 = 0x03020100u, UG_KV1 = 0x0C080604u, UG_KV2 = 0xFDFEFF00u, UG_KV3 = 0xF4F8FAFCu;
static constexpr float UG_KV_HALF = 0.5f;
static constexpr float kMaxRelL2Err = 1e-5f;

__device__ __forceinline__ float ug_e8m0(uint8_t e) { return __uint_as_float((uint32_t) e << 23); }

__device__ __forceinline__ int2 ug_fp4_lookup(uint32_t q4) {
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    uint32_t tmp[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t sh = 16 * i;
        const uint32_t lo = __byte_perm(UG_KV0, UG_KV1, q4 >> sh);
        const uint32_t hi = __byte_perm(UG_KV2, UG_KV3, q4 >> sh);
        tmp[i] = __byte_perm(lo, hi, sel >> sh);
    }
    return make_int2((int) __byte_perm(tmp[0], tmp[1], 0x6420), (int) __byte_perm(tmp[0], tmp[1], 0x7531));
}

__global__ void ug_down_mxfp4(const uint8_t * arena, int64_t slot_bytes, int m, const int32_t * job_slot, const float * act, float * out) {
    const int p = blockIdx.x;
    const int b = blockIdx.y * UG_DOWN_FP4_BLOCKS_PER_CTA + (threadIdx.x >> 2);
    const int g = threadIdx.x & 3;
    const int per = (m + UG_DOWN_SPLIT - 1) / UG_DOWN_SPLIT, i0 = blockIdx.z * per, i1 = min(m, i0 + per);
    float acc_lo[4] = {};
    float acc_hi[4] = {};
    const int q_off = UG_DOWN_OFF + UG_NBLK + b * (UG_BLOCK / 2) + g * 4;
    for (int j = p * m + i0; j < p * m + i1; ++j) {
        const int32_t s = job_slot[j];
        if (s < 0) continue;
        const uint8_t * rec = arena + (int64_t) s * slot_bytes;
        const float a = act[j] * UG_KV_HALF * ug_e8m0(rec[UG_DOWN_OFF + b]);
        const uint32_t q4 = *(const uint32_t *) (rec + q_off);
        const int2 v = ug_fp4_lookup(q4);
        acc_lo[0] += a * (float) (int8_t) (v.x);
        acc_lo[1] += a * (float) (int8_t) (v.x >> 8);
        acc_lo[2] += a * (float) (int8_t) (v.x >> 16);
        acc_lo[3] += a * (float) (int8_t) (v.x >> 24);
        acc_hi[0] += a * (float) (int8_t) (v.y);
        acc_hi[1] += a * (float) (int8_t) (v.y >> 8);
        acc_hi[2] += a * (float) (int8_t) (v.y >> 16);
        acc_hi[3] += a * (float) (int8_t) (v.y >> 24);
    }
    const int64_t base_lo = (int64_t) p * UG_EMBD + b * UG_BLOCK + g * 4;
    const int64_t base_hi = base_lo + (UG_BLOCK / 2);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        atomicAdd(&out[base_lo + q], acc_lo[q]);
        atomicAdd(&out[base_hi + q], acc_hi[q]);
    }
}

int main() {
    static const float FP4_TABLE[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    const int n_pairs = 6;
    const int m = 128;
    const int n_slots = 64;
    const int n_jobs = n_pairs * m;

    std::vector<uint8_t> h_arena((size_t) n_slots * UG_RECORD_8K, 0);
    std::vector<int32_t> h_slot(n_jobs);
    std::vector<float> h_act(n_jobs);
    std::vector<float> h_ref((size_t) n_pairs * UG_EMBD, 0.0f);
    std::vector<float> h_gpu((size_t) n_pairs * UG_EMBD, 0.0f);

    uint64_t rng = 84420261207ULL;
    auto next_u32 = [&]() -> uint32_t {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return (uint32_t) (rng >> 32);
    };

    for (int s = 0; s < n_slots; ++s) {
        uint8_t * rec = h_arena.data() + (size_t) s * UG_RECORD_8K;
        for (int b = 0; b < UG_NBLK; ++b) {
            rec[UG_DOWN_OFF + b] = (uint8_t) (120 + (next_u32() % 14));   // 2^-7 .. 2^+6
            for (int j = 0; j < 16; ++j) {
                rec[UG_DOWN_OFF + UG_NBLK + b * 16 + j] = (uint8_t) (next_u32() & 0xFF);
            }
        }
    }
    for (int j = 0; j < n_jobs; ++j) {
        h_slot[j] = (next_u32() % 7 == 0) ? -1 : (int32_t) (next_u32() % n_slots);
        h_act[j] = ((float) (int32_t) (next_u32() % 2001) - 1000.0f) * 0.003f;
    }

    // CPU 参照計算
    for (int p = 0; p < n_pairs; ++p) {
        for (int i = 0; i < m; ++i) {
            const int j = p * m + i;
            const int s = h_slot[j];
            if (s < 0) continue;
            const uint8_t * rec = h_arena.data() + (size_t) s * UG_RECORD_8K;
            for (int b = 0; b < UG_NBLK; ++b) {
                const float sc = ldexpf(1.0f, (int) rec[UG_DOWN_OFF + b] - 127);
                const float a = h_act[j] * sc;
                for (int k = 0; k < 16; ++k) {
                    const uint8_t byte = rec[UG_DOWN_OFF + UG_NBLK + b * 16 + k];
                    h_ref[(size_t) p * UG_EMBD + b * 32 + k]      += a * FP4_TABLE[byte & 15];
                    h_ref[(size_t) p * UG_EMBD + b * 32 + 16 + k] += a * FP4_TABLE[byte >> 4];
                }
            }
        }
    }

    uint8_t * d_arena = nullptr;
    int32_t * d_slot = nullptr;
    float * d_act = nullptr, * d_out = nullptr;
    cudaMalloc(&d_arena, h_arena.size());
    cudaMalloc(&d_slot, h_slot.size() * sizeof(int32_t));
    cudaMalloc(&d_act, h_act.size() * sizeof(float));
    cudaMalloc(&d_out, h_gpu.size() * sizeof(float));
    cudaMemcpy(d_arena, h_arena.data(), h_arena.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_slot, h_slot.data(), h_slot.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_act, h_act.data(), h_act.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_out, 0, h_gpu.size() * sizeof(float));

    ug_down_mxfp4<<<dim3(n_pairs, UG_NBLK / UG_DOWN_FP4_BLOCKS_PER_CTA, UG_DOWN_SPLIT), UG_DOWN_FP4_THREADS>>>(
        d_arena, UG_RECORD_8K, m, d_slot, d_act, d_out);
    cudaDeviceSynchronize();
    cudaMemcpy(h_gpu.data(), d_out, h_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);

    double diff2 = 0.0, ref2 = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        const double d = (double) h_gpu[i] - (double) h_ref[i];
        diff2 += d * d;
        ref2 += (double) h_ref[i] * (double) h_ref[i];
        if (std::fabs(d) > max_abs) max_abs = std::fabs(d);
    }
    const double rel_l2 = std::sqrt(diff2 / std::max(1e-30, ref2));
    printf("test_down_mxfp4_r844: rel_l2=%.3e max_abs=%.3e\n", rel_l2, max_abs);
    if (rel_l2 >= kMaxRelL2Err) {
        fprintf(stderr, "FAIL: rel_l2 %.3e >= %.3e\n", rel_l2, (double) kMaxRelL2Err);
        return 1;
    }
    printf("PASS\n");
    return 0;
}
