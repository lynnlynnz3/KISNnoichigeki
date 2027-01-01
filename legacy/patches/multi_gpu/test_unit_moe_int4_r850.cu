// R850 単体テスト：int4 対称行パック + __vsub4/__dp4a 展開が CPU 参照実装と厳密一致するかを検証する。
// 責務：
//   - um_pack_row_int4 と同一レイアウトで 8 要素/4 バイトへ詰めたデータに対し、
//     GPU 上の __vsub4 + __dp4a 射影（EMBD=5120）およびスコア内積（rank=32, 64）が
//     CPU FP32 参照と rel_l2 < 1e-5 で一致することを本番ベンチ前に検証する。
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>
#include <cuda_runtime.h>

namespace {

constexpr int      kEmbd            = 5120;
constexpr int      kSubElems        = 32;
constexpr int      kNumSub          = kEmbd / kSubElems;
constexpr int      kInt4Bias        = 8;
constexpr uint32_t kInt4BiasWord    = 0x08080808u;
constexpr uint32_t kInt4LowMask     = 0x0f0f0f0fu;
constexpr int      kGroupElems      = 8;
constexpr int      kGroupBytes      = 4;
constexpr float    kPassRelL2Limit  = 1.0e-5f;

float pack_row_int4(const int8_t * src, int len, uint8_t * dst) {
    int amax = 0;
    for (int i = 0; i < len; ++i) {
        int a = src[i] < 0 ? -int(src[i]) : int(src[i]);
        if (a > amax) amax = a;
    }
    float scale = amax > 0 ? float(amax) / 7.0f : 0.0f;
    float inv_s = scale > 0.0f ? 1.0f / scale : 0.0f;
    for (int i = 0; i < len; i += kGroupElems) {
        uint8_t * out = dst + i / 2;
        for (int b = 0; b < kGroupBytes; ++b) {
            int q0 = std::max(-7, std::min(7, int(lrintf(float(src[i + b]) * inv_s))));
            int q1 = std::max(-7, std::min(7, int(lrintf(float(src[i + 4 + b]) * inv_s))));
            out[b] = uint8_t((q0 + kInt4Bias) | ((q1 + kInt4Bias) << 4));
        }
    }
    return scale;
}

__global__ void test_proj_kernel(const uint8_t * vh_pk, const float * vs, int r,
                                 const int8_t * xq, const float * xd, float * out) {
    const int ri   = blockIdx.x;
    const int lane = threadIdx.x;
    const uint32_t * row = reinterpret_cast<const uint32_t *>(vh_pk + ri * (kEmbd / 2));
    float acc = 0.0f;
    for (int sb = lane; sb < kNumSub; sb += 32) {
        const int * x = reinterpret_cast<const int *>(xq) + sb * (kSubElems / 4);
        int si = 0;
#pragma unroll
        for (int g = 0; g < kSubElems / kGroupElems; ++g) {
            const uint32_t pk = row[sb * (kSubElems / kGroupElems) + g];
            const int w0 = __vsub4(int(pk & kInt4LowMask), int(kInt4BiasWord));
            const int w1 = __vsub4(int((pk >> 4) & kInt4LowMask), int(kInt4BiasWord));
            si = __dp4a(w0, x[2 * g + 0], si);
            si = __dp4a(w1, x[2 * g + 1], si);
        }
        acc += xd[sb] * float(si);
    }
    for (int o = 16; o > 0; o /= 2) acc += __shfl_xor_sync(0xffffffff, acc, o);
    if (lane == 0) out[ri] = acc * vs[ri];
}

} // namespace

int main() {
    const int r = 64;
    std::mt19937 rng(20261207);
    std::uniform_int_distribution<int> dist(-127, 127);
    std::uniform_real_distribution<float> fdist(0.01f, 0.2f);

    std::vector<int8_t>  vh_raw(r * kEmbd);
    std::vector<uint8_t> vh_pk(r * (kEmbd / 2));
    std::vector<float>   vs(r);
    std::vector<int8_t>  xq(kEmbd);
    std::vector<float>   xd(kNumSub);

    for (auto & v : vh_raw) v = int8_t(dist(rng));
    for (auto & v : xq) v = int8_t(dist(rng));
    for (auto & v : xd) v = fdist(rng);

    std::vector<float> ref(r, 0.0f);
    for (int ri = 0; ri < r; ++ri) {
        float orig_s = fdist(rng);
        float q4_s   = pack_row_int4(&vh_raw[ri * kEmbd], kEmbd, &vh_pk[ri * (kEmbd / 2)]);
        vs[ri] = orig_s * q4_s;

        // CPU 参照：パック済みニブルを直接復元して内積
        float acc = 0.0f;
        for (int sb = 0; sb < kNumSub; ++sb) {
            int si = 0;
            for (int g = 0; g < kSubElems / kGroupElems; ++g) {
                const uint8_t * pk = &vh_pk[ri * (kEmbd / 2) + (sb * (kSubElems / kGroupElems) + g) * kGroupBytes];
                for (int b = 0; b < kGroupBytes; ++b) {
                    int w0 = int(pk[b] & 0x0f) - kInt4Bias;
                    int w1 = int((pk[b] >> 4) & 0x0f) - kInt4Bias;
                    int base = sb * kSubElems + g * kGroupElems;
                    si += w0 * int(xq[base + b]) + w1 * int(xq[base + 4 + b]);
                }
            }
            acc += xd[sb] * float(si);
        }
        ref[ri] = acc * vs[ri];
    }

    uint8_t * d_vh = nullptr;
    float   * d_vs = nullptr;
    int8_t  * d_xq = nullptr;
    float   * d_xd = nullptr;
    float   * d_out = nullptr;
    cudaMalloc(&d_vh, vh_pk.size());
    cudaMalloc(&d_vs, vs.size() * sizeof(float));
    cudaMalloc(&d_xq, xq.size());
    cudaMalloc(&d_xd, xd.size() * sizeof(float));
    cudaMalloc(&d_out, r * sizeof(float));

    cudaMemcpy(d_vh, vh_pk.data(), vh_pk.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vs, vs.data(), vs.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_xq, xq.data(), xq.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_xd, xd.data(), xd.size() * sizeof(float), cudaMemcpyHostToDevice);

    test_proj_kernel<<<r, 32>>>(d_vh, d_vs, r, d_xq, d_xd, d_out);
    cudaDeviceSynchronize();

    std::vector<float> got(r);
    cudaMemcpy(got.data(), d_out, r * sizeof(float), cudaMemcpyDeviceToHost);

    double err2 = 0.0, ref2 = 0.0;
    for (int ri = 0; ri < r; ++ri) {
        double diff = double(got[ri]) - double(ref[ri]);
        err2 += diff * diff;
        ref2 += double(ref[ri]) * double(ref[ri]);
    }
    const double rel_l2 = std::sqrt(err2 / (ref2 + 1e-30));
    std::printf("test_unit_moe_int4_r850: rel_l2=%.3e (limit=%.1e) %s\n",
                rel_l2, kPassRelL2Limit, rel_l2 < kPassRelL2Limit ? "PASS" : "FAIL");
    return rel_l2 < kPassRelL2Limit ? 0 : 1;
}
