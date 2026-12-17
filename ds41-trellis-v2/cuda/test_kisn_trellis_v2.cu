// SPDX-License-Identifier: MIT
// ============================================================================
// Unified v=2 Bitshift Trellis Gate-1 Verification & PRNG Microbenchmark
// (Tesla V100 sm_70 / NVIDIA GB10 sm_121a)
//
// このファイルの責務 (Responsibility):
//   1. FWHT1024 / FWHT256 の厳密自己逆変換一致 (max_abs_err < 1e-5) を検証する。
//   2. 全 4 レート (1.00b/1.50b/2.00b/2.50b, すべて統一 v=2 2D VQ) かつ実モデル形状
//      (W1/W3: 2304x5120, W2: 5120x2304) で単体カーネルと Top-6 混合バッチカーネルの両方が
//      CPU 倍精度参照行列積と rel_l2 < 1e-5 で一致することを証明する (Gate-1)。
//   3. 実 GPU 上でフルエントロピー PRNG バイト列による Top-6 並列起動 (40 層 x 6 = 240 exp/tok)
//      の実効帯域 [GB/s] と 1 トークンあたり MoE レイテンシ [ms/tok] を実測する。
// ============================================================================

#include "kisn_trellis_v2_l10.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK_CUDA(call)                                                                          \
    do {                                                                                          \
        cudaError_t err__ = (call);                                                               \
        if (err__ != cudaSuccess) {                                                               \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err__), __FILE__, \
                         __LINE__);                                                               \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

namespace {

constexpr int kDs41HiddenDim = 5120;
constexpr int kDs41FfnDim = 2304;
constexpr int kDs41NumLayers = 40;
constexpr int kDs41TopK = 6;
constexpr int kBenchWarmupIters = 10;
constexpr int kBenchTimedIters = 40;
constexpr double kGate1MaxFwhtErr = 1e-5;
constexpr double kGate1MaxGemvRelL2 = 1e-5;

// ベンチマークリングを定数 0x5A ではなく全ビット独立な擬似乱数 (SplitMix64) で埋める。
// これにより全 32 レーンが異なる state を引き、実重みと同等の Shared Memory LUT バンク競合を再現する。
__global__ void kernel_fill_random_u32(uint32_t* __restrict__ dst, size_t n_words, uint64_t seed) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_words) return;
    uint64_t x = seed + static_cast<uint64_t>(idx) * 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    dst[idx] = static_cast<uint32_t>(x ^ (x >> 32));
}

void fill_random_bytes_gpu(uint8_t* d_ptr, size_t n_bytes, uint64_t seed) {
    const size_t n_words = n_bytes / sizeof(uint32_t);
    constexpr int kThreads = 256;
    const size_t blocks = (n_words + kThreads - 1) / kThreads;
    kernel_fill_random_u32<<<static_cast<unsigned int>(blocks), kThreads>>>(
        reinterpret_cast<uint32_t*>(d_ptr), n_words, seed);
    CHECK_CUDA(cudaGetLastError());
}

// ランダム u シンボル列を統一 v=2 Warp-SOA パックしつつ CPU 倍精度参照積 y_ref を計算
void pack_random_soa_and_ref(
    const kisn_trellis::TrellisMatrixLayout& lay,
    const std::vector<__half>& lut_f16,
    const std::vector<float>& x_rot,
    std::vector<uint8_t>& out_buf,
    std::vector<double>& y_ref,
    uint32_t seed) {
    out_buf.assign(lay.total_bytes, 0u);
    y_ref.assign(static_cast<size_t>(lay.out_dim), 0.0);

    __half* scales_all = reinterpret_cast<__half*>(out_buf.data());
    uint32_t* words_all = reinterpret_cast<uint32_t*>(out_buf.data() + lay.words_offset);

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist_sc(0.01f, 0.08f);
    const uint32_t u_mask = (1u << lay.k_bits) - 1u;

    for (int s_row = 0; s_row < lay.n_row_strips; ++s_row) {
        for (int cg = 0; cg < lay.n_col_warps; ++cg) {
            const size_t sw_idx = static_cast<size_t>(s_row) * static_cast<size_t>(lay.n_col_warps) + static_cast<size_t>(cg);
            uint32_t* w_base = words_all + sw_idx * static_cast<size_t>(lay.words_per_strip) * kisn_trellis::kWarpSize;
            for (int lane = 0; lane < kisn_trellis::kWarpSize; ++lane) {
                const __half sc_h = __float2half(dist_sc(rng));
                scales_all[sw_idx * kisn_trellis::kWarpSize + lane] = sc_h;
                const double sc = static_cast<double>(__half2float(sc_h));

                uint64_t bitbuf = 0ULL;
                int bits_filled = 0;
                int out_word = 0;
                uint32_t state = 0u;

                for (int t = 0; t < lay.strip_rows; ++t) {
                    const uint32_t u = rng() & u_mask;
                    bitbuf |= (static_cast<uint64_t>(u) << bits_filled);
                    bits_filled += lay.k_bits;
                    while (bits_filled >= 32) {
                        w_base[static_cast<size_t>(out_word) * kisn_trellis::kWarpSize + lane] =
                            static_cast<uint32_t>(bitbuf & 0xFFFFFFFFULL);
                        bitbuf >>= 32;
                        bits_filled -= 32;
                        ++out_word;
                    }
                    state = ((state << lay.k_bits) | u) & kisn_trellis::kStateMask;
                    const int row = s_row * lay.strip_rows + t;
                    const int col0 = (cg * kisn_trellis::kWarpSize + lane) * 2;
                    const double w0 = static_cast<double>(__half2float(lut_f16[state * 2 + 0])) * sc;
                    const double w1 = static_cast<double>(__half2float(lut_f16[state * 2 + 1])) * sc;
                    y_ref[row] += w0 * static_cast<double>(x_rot[col0]) + w1 * static_cast<double>(x_rot[col0 + 1]);
                }
                if (bits_filled > 0) {
                    w_base[static_cast<size_t>(out_word) * kisn_trellis::kWarpSize + lane] =
                        static_cast<uint32_t>(bitbuf & 0xFFFFFFFFULL);
                }
            }
        }
    }
}

double compute_rel_l2(const std::vector<float>& got, const std::vector<double>& ref) {
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        err2 += d * d;
        ref2 += ref[i] * ref[i];
    }
    return std::sqrt(err2 / (ref2 + 1e-18));
}

void test_fwht_roundtrip() {
    std::mt19937 rng(20261217);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int sz : {256, 1024}) {
        const int n_cols = (sz == 1024) ? kDs41HiddenDim : kDs41FfnDim;
        std::vector<float> h_x(n_cols), h_back(n_cols);
        for (float& v : h_x) v = nd(rng);
        float *d_x = nullptr, *d_mid = nullptr, *d_back = nullptr;
        CHECK_CUDA(cudaMalloc(&d_x, n_cols * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_mid, n_cols * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_back, n_cols * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), n_cols * sizeof(float), cudaMemcpyHostToDevice));
        const int blocks = n_cols / sz;
        if (sz == 1024) {
            kisn_trellis::kernel_fwht_f32<1024><<<blocks, 512>>>(d_x, d_mid, n_cols);
            kisn_trellis::kernel_fwht_f32<1024><<<blocks, 512>>>(d_mid, d_back, n_cols);
        } else {
            kisn_trellis::kernel_fwht_f32<256><<<blocks, 128>>>(d_x, d_mid, n_cols);
            kisn_trellis::kernel_fwht_f32<256><<<blocks, 128>>>(d_mid, d_back, n_cols);
        }
        CHECK_CUDA(cudaMemcpy(h_back.data(), d_back, n_cols * sizeof(float), cudaMemcpyDeviceToHost));
        double max_err = 0.0;
        for (int i = 0; i < n_cols; ++i) {
            max_err = std::max(max_err, std::fabs(static_cast<double>(h_x[i] - h_back[i])));
        }
        CHECK_CUDA(cudaFree(d_x));
        CHECK_CUDA(cudaFree(d_mid));
        CHECK_CUDA(cudaFree(d_back));
        if (max_err > kGate1MaxFwhtErr) {
            std::fprintf(stderr, "[FAIL] FWHT%d roundtrip max_err=%.3e\n", sz, max_err);
            std::exit(1);
        }
        std::printf("  [FWHT%d OK] roundtrip max_abs_err=%.2e\n", sz, max_err);
    }
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== KISN Unified v=2 Bitshift Trellis L=10 Gate-1 & Top-6 Bench (%s, cc=%d.%d) ===\n",
                prop.name, prop.major, prop.minor);

    test_fwht_roundtrip();

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_x5120(kDs41HiddenDim), h_x2304(kDs41FfnDim);
    for (float& v : h_x5120) v = nd(rng);
    for (float& v : h_x2304) v = nd(rng);

    float *d_x5120 = nullptr, *d_x2304 = nullptr;
    float *d_y2304_batch = nullptr, *d_y5120_batch = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x5120, kDs41HiddenDim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_x2304, kDs41FfnDim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y2304_batch, 2 * kDs41TopK * kDs41FfnDim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y5120_batch, kDs41TopK * kDs41HiddenDim * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_x5120, h_x5120.data(), kDs41HiddenDim * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x2304, h_x2304.data(), kDs41FfnDim * sizeof(float), cudaMemcpyHostToDevice));

    const uint8_t all_modes[4] = {
        kisn_trellis::kMode1p00Bit,
        kisn_trellis::kMode1p50Bit,
        kisn_trellis::kMode2p00Bit,
        kisn_trellis::kMode2p50Bit,
    };
    const char* mode_names[4] = {
        "1.00b (k2v2=1.0625bpw)",
        "1.50b (k3v2=1.5625bpw)",
        "2.00b (k4v2=2.0625bpw)",
        "2.50b (k5v2=2.5625bpw)",
    };

    kisn_trellis::TrellisLutTable lut_tbl{};
    std::vector<std::vector<__half>> h_luts(4);
    for (int m = 0; m < 4; ++m) {
        h_luts[m] = kisn_trellis::build_gaussian_codebook_f16(2, kisn_trellis::mode_to_rate_bits(all_modes[m]));
        CHECK_CUDA(cudaMalloc(&lut_tbl.d_luts[m], h_luts[m].size() * sizeof(__half)));
        CHECK_CUDA(cudaMemcpy(lut_tbl.d_luts[m], h_luts[m].data(), h_luts[m].size() * sizeof(__half), cudaMemcpyHostToDevice));
    }

    // 1. 全 4 レート単体 Gate-1 検証 + 単一レート Top-6 バッチ実測ベンチ
    for (int m = 0; m < 4; ++m) {
        const uint8_t mode = all_modes[m];
        auto lay_gu = kisn_trellis::make_matrix_layout(kDs41FfnDim, kDs41HiddenDim, mode);
        auto lay_dn = kisn_trellis::make_matrix_layout(kDs41HiddenDim, kDs41FfnDim, mode);

        for (int kind = 0; kind < 2; ++kind) {
            const auto& lay = (kind == 0) ? lay_gu : lay_dn;
            const auto& h_x = (kind == 0) ? h_x5120 : h_x2304;
            float* d_x = (kind == 0) ? d_x5120 : d_x2304;
            float* d_y = (kind == 0) ? d_y2304_batch : d_y5120_batch;

            std::vector<uint8_t> h_buf;
            std::vector<double> y_ref;
            pack_random_soa_and_ref(lay, h_luts[m], h_x, h_buf, y_ref, 1000u + mode * 10u + kind);

            uint8_t* d_buf = nullptr;
            CHECK_CUDA(cudaMalloc(&d_buf, lay.total_bytes));
            CHECK_CUDA(cudaMemcpy(d_buf, h_buf.data(), lay.total_bytes, cudaMemcpyHostToDevice));

            kisn_trellis::launch_trellis_gemv_soa(
                d_x, d_buf, reinterpret_cast<const __half*>(lut_tbl.d_luts[m]), d_y, lay, 1, 0);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<float> h_y(lay.out_dim);
            CHECK_CUDA(cudaMemcpy(h_y.data(), d_y, lay.out_dim * sizeof(float), cudaMemcpyDeviceToHost));
            const double rel_l2 = compute_rel_l2(h_y, y_ref);
            if (rel_l2 > kGate1MaxGemvRelL2) {
                std::fprintf(stderr, "[FAIL] %s kind=%d rel_l2=%.3e\n", mode_names[m], kind, rel_l2);
                std::exit(1);
            }
            CHECK_CUDA(cudaFree(d_buf));
        }

        // L2 キャッシュ超過リング (4 層 x Top-6 = 24 エキスパート = 108〜260 MiB) を
        // 全ビット独立な擬似乱数 (SplitMix64) で埋めて実重み同等のバンク競合下でベンチマークする
        constexpr int kRingLayers = 4;
        const size_t exp_bytes = lay_gu.total_bytes * 2 + lay_dn.total_bytes;
        const size_t total_ring_bytes = exp_bytes * kDs41TopK * kRingLayers;
        uint8_t* d_ring = nullptr;
        CHECK_CUDA(cudaMalloc(&d_ring, total_ring_bytes));
        fill_random_bytes_gpu(d_ring, total_ring_bytes, 0xCAFEBABE00000001ULL + static_cast<uint64_t>(m));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<kisn_trellis::TrellisBatchItem> h_gu_items(kRingLayers * 2 * kDs41TopK);
        std::vector<kisn_trellis::TrellisBatchItem> h_dn_items(kRingLayers * kDs41TopK);
        for (int lr = 0; lr < kRingLayers; ++lr) {
            for (int k = 0; k < kDs41TopK; ++k) {
                const uint8_t* ebase = d_ring + static_cast<size_t>(lr * kDs41TopK + k) * exp_bytes;
                h_gu_items[lr * 2 * kDs41TopK + k * 2 + 0] = {
                    d_x5120, ebase, d_y2304_batch + (k * 2 + 0) * kDs41FfnDim,
                    static_cast<uint32_t>(lay_gu.words_offset), mode, static_cast<uint8_t>(lay_gu.words_per_strip)};
                h_gu_items[lr * 2 * kDs41TopK + k * 2 + 1] = {
                    d_x5120, ebase + lay_gu.total_bytes, d_y2304_batch + (k * 2 + 1) * kDs41FfnDim,
                    static_cast<uint32_t>(lay_gu.words_offset), mode, static_cast<uint8_t>(lay_gu.words_per_strip)};
                h_dn_items[lr * kDs41TopK + k] = {
                    d_x2304, ebase + 2 * lay_gu.total_bytes, d_y5120_batch + k * kDs41HiddenDim,
                    static_cast<uint32_t>(lay_dn.words_offset), mode, static_cast<uint8_t>(lay_dn.words_per_strip)};
            }
        }

        kisn_trellis::TrellisBatchItem *d_gu_items = nullptr, *d_dn_items = nullptr;
        CHECK_CUDA(cudaMalloc(&d_gu_items, h_gu_items.size() * sizeof(kisn_trellis::TrellisBatchItem)));
        CHECK_CUDA(cudaMalloc(&d_dn_items, h_dn_items.size() * sizeof(kisn_trellis::TrellisBatchItem)));
        CHECK_CUDA(cudaMemcpy(d_gu_items, h_gu_items.data(), h_gu_items.size() * sizeof(kisn_trellis::TrellisBatchItem), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_dn_items, h_dn_items.data(), h_dn_items.size() * sizeof(kisn_trellis::TrellisBatchItem), cudaMemcpyHostToDevice));

        auto run_ring = [&]() {
            for (int lr = 0; lr < kRingLayers; ++lr) {
                kisn_trellis::launch_trellis_batched_mixed_v2(
                    d_gu_items + lr * 2 * kDs41TopK, 2 * kDs41TopK, lut_tbl, kDs41FfnDim, kDs41HiddenDim, 0);
                kisn_trellis::launch_trellis_batched_mixed_v2(
                    d_dn_items + lr * kDs41TopK, kDs41TopK, lut_tbl, kDs41HiddenDim, kDs41FfnDim, 0);
            }
        };
        for (int i = 0; i < kBenchWarmupIters; ++i) run_ring();
        CHECK_CUDA(cudaDeviceSynchronize());

        cudaEvent_t ev0, ev1;
        CHECK_CUDA(cudaEventCreate(&ev0));
        CHECK_CUDA(cudaEventCreate(&ev1));
        CHECK_CUDA(cudaEventRecord(ev0));
        for (int i = 0; i < kBenchTimedIters; ++i) run_ring();
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float total_ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&total_ms, ev0, ev1));
        CHECK_CUDA(cudaEventDestroy(ev0));
        CHECK_CUDA(cudaEventDestroy(ev1));

        const double ms_per_layer = static_cast<double>(total_ms) / (kBenchTimedIters * kRingLayers);
        const double ms_per_exp = ms_per_layer / kDs41TopK;
        const double bw_gbs = (static_cast<double>(exp_bytes * kDs41TopK) / 1e9) / (ms_per_layer / 1e3);
        const double moe_ms_per_tok = ms_per_layer * kDs41NumLayers;
        const double full_40l_gib = (static_cast<double>(exp_bytes) * 15360.0) / (1024.0 * 1024.0 * 1024.0);
        std::printf(
            "  [PASS] %-24s | exp=%.2f MiB (40L=%.2f GiB) | %.4f ms/exp | BW=%5.1f GB/s | Top6-40L=%5.2f ms/tok\n",
            mode_names[m], exp_bytes / (1024.0 * 1024.0), full_40l_gib, ms_per_exp, bw_gbs, moe_ms_per_tok);

        CHECK_CUDA(cudaFree(d_gu_items));
        CHECK_CUDA(cudaFree(d_dn_items));
        CHECK_CUDA(cudaFree(d_ring));
    }

    // 2. 異種レート混在 Top-6 (1.0b + 1.5b x2 + 2.0b x2 + 2.5b = 6 同時) の Gate-1 正確性検証
    {
        const uint8_t mix_modes[kDs41TopK] = {
            kisn_trellis::kMode1p00Bit, kisn_trellis::kMode1p50Bit, kisn_trellis::kMode1p50Bit,
            kisn_trellis::kMode2p00Bit, kisn_trellis::kMode2p00Bit, kisn_trellis::kMode2p50Bit,
        };
        std::vector<uint8_t*> d_bufs(kDs41TopK, nullptr);
        std::vector<std::vector<double>> refs(kDs41TopK);
        std::vector<kisn_trellis::TrellisBatchItem> h_items(kDs41TopK);
        for (int k = 0; k < kDs41TopK; ++k) {
            const uint8_t md = mix_modes[k];
            const int ridx = kisn_trellis::mode_to_rate_idx(md);
            auto lay = kisn_trellis::make_matrix_layout(kDs41HiddenDim, kDs41FfnDim, md);
            std::vector<uint8_t> h_buf;
            pack_random_soa_and_ref(lay, h_luts[ridx], h_x2304, h_buf, refs[k], 9000u + k);
            CHECK_CUDA(cudaMalloc(&d_bufs[k], lay.total_bytes));
            CHECK_CUDA(cudaMemcpy(d_bufs[k], h_buf.data(), lay.total_bytes, cudaMemcpyHostToDevice));
            h_items[k] = {
                d_x2304, d_bufs[k], d_y5120_batch + k * kDs41HiddenDim,
                static_cast<uint32_t>(lay.words_offset), md, static_cast<uint8_t>(lay.words_per_strip)};
        }
        kisn_trellis::TrellisBatchItem* d_items = nullptr;
        CHECK_CUDA(cudaMalloc(&d_items, kDs41TopK * sizeof(kisn_trellis::TrellisBatchItem)));
        CHECK_CUDA(cudaMemcpy(d_items, h_items.data(), kDs41TopK * sizeof(kisn_trellis::TrellisBatchItem), cudaMemcpyHostToDevice));
        kisn_trellis::launch_trellis_batched_mixed_v2(d_items, kDs41TopK, lut_tbl, kDs41HiddenDim, kDs41FfnDim, 0);
        CHECK_CUDA(cudaDeviceSynchronize());

        double worst_rel = 0.0;
        for (int k = 0; k < kDs41TopK; ++k) {
            std::vector<float> h_y(kDs41HiddenDim);
            CHECK_CUDA(cudaMemcpy(h_y.data(), d_y5120_batch + k * kDs41HiddenDim, kDs41HiddenDim * sizeof(float), cudaMemcpyDeviceToHost));
            worst_rel = std::max(worst_rel, compute_rel_l2(h_y, refs[k]));
            CHECK_CUDA(cudaFree(d_bufs[k]));
        }
        CHECK_CUDA(cudaFree(d_items));
        if (worst_rel > kGate1MaxGemvRelL2) {
            std::fprintf(stderr, "[FAIL] Mixed Top-6 Gate-1 worst_rel=%.3e\n", worst_rel);
            std::exit(1);
        }
        std::printf("  [MIXED TOP-6 GATE-1 PASS] 6 heterogeneous rates in 1 launch worst_rel_l2=%.2e\n", worst_rel);
    }

    // 3. 異種レート混在 Top-6 (実ルーティング想定: 1.5b x3 + 2.0b x2 + 2.5b x1) 全乱数ベンチ
    {
        constexpr int kRingLayers = 4;
        const uint8_t hot_mix_modes[kDs41TopK] = {
            kisn_trellis::kMode1p50Bit, kisn_trellis::kMode1p50Bit, kisn_trellis::kMode1p50Bit,
            kisn_trellis::kMode2p00Bit, kisn_trellis::kMode2p00Bit, kisn_trellis::kMode2p50Bit,
        };
        size_t layer_bytes = 0;
        std::vector<size_t> exp_offsets(kDs41TopK + 1, 0);
        std::vector<kisn_trellis::TrellisMatrixLayout> gu_lays(kDs41TopK), dn_lays(kDs41TopK);
        for (int k = 0; k < kDs41TopK; ++k) {
            gu_lays[k] = kisn_trellis::make_matrix_layout(kDs41FfnDim, kDs41HiddenDim, hot_mix_modes[k]);
            dn_lays[k] = kisn_trellis::make_matrix_layout(kDs41HiddenDim, kDs41FfnDim, hot_mix_modes[k]);
            exp_offsets[k] = layer_bytes;
            layer_bytes += gu_lays[k].total_bytes * 2 + dn_lays[k].total_bytes;
        }
        exp_offsets[kDs41TopK] = layer_bytes;

        const size_t total_ring_bytes = layer_bytes * kRingLayers;
        uint8_t* d_ring = nullptr;
        CHECK_CUDA(cudaMalloc(&d_ring, total_ring_bytes));
        fill_random_bytes_gpu(d_ring, total_ring_bytes, 0xDEADBEEF20261217ULL);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<kisn_trellis::TrellisBatchItem> h_gu(kRingLayers * 2 * kDs41TopK);
        std::vector<kisn_trellis::TrellisBatchItem> h_dn(kRingLayers * kDs41TopK);
        for (int lr = 0; lr < kRingLayers; ++lr) {
            for (int k = 0; k < kDs41TopK; ++k) {
                const uint8_t* ebase = d_ring + static_cast<size_t>(lr) * layer_bytes + exp_offsets[k];
                h_gu[lr * 2 * kDs41TopK + k * 2 + 0] = {
                    d_x5120, ebase, d_y2304_batch + (k * 2 + 0) * kDs41FfnDim,
                    static_cast<uint32_t>(gu_lays[k].words_offset), hot_mix_modes[k], static_cast<uint8_t>(gu_lays[k].words_per_strip)};
                h_gu[lr * 2 * kDs41TopK + k * 2 + 1] = {
                    d_x5120, ebase + gu_lays[k].total_bytes, d_y2304_batch + (k * 2 + 1) * kDs41FfnDim,
                    static_cast<uint32_t>(gu_lays[k].words_offset), hot_mix_modes[k], static_cast<uint8_t>(gu_lays[k].words_per_strip)};
                h_dn[lr * kDs41TopK + k] = {
                    d_x2304, ebase + 2 * gu_lays[k].total_bytes, d_y5120_batch + k * kDs41HiddenDim,
                    static_cast<uint32_t>(dn_lays[k].words_offset), hot_mix_modes[k], static_cast<uint8_t>(dn_lays[k].words_per_strip)};
            }
        }
        kisn_trellis::TrellisBatchItem *d_gu = nullptr, *d_dn = nullptr;
        CHECK_CUDA(cudaMalloc(&d_gu, h_gu.size() * sizeof(kisn_trellis::TrellisBatchItem)));
        CHECK_CUDA(cudaMalloc(&d_dn, h_dn.size() * sizeof(kisn_trellis::TrellisBatchItem)));
        CHECK_CUDA(cudaMemcpy(d_gu, h_gu.data(), h_gu.size() * sizeof(kisn_trellis::TrellisBatchItem), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_dn, h_dn.data(), h_dn.size() * sizeof(kisn_trellis::TrellisBatchItem), cudaMemcpyHostToDevice));

        auto run_mix = [&]() {
            for (int lr = 0; lr < kRingLayers; ++lr) {
                kisn_trellis::launch_trellis_batched_mixed_v2(
                    d_gu + lr * 2 * kDs41TopK, 2 * kDs41TopK, lut_tbl, kDs41FfnDim, kDs41HiddenDim, 0);
                kisn_trellis::launch_trellis_batched_mixed_v2(
                    d_dn + lr * kDs41TopK, kDs41TopK, lut_tbl, kDs41HiddenDim, kDs41FfnDim, 0);
            }
        };
        for (int i = 0; i < kBenchWarmupIters; ++i) run_mix();
        CHECK_CUDA(cudaDeviceSynchronize());
        cudaEvent_t ev0, ev1;
        CHECK_CUDA(cudaEventCreate(&ev0));
        CHECK_CUDA(cudaEventCreate(&ev1));
        CHECK_CUDA(cudaEventRecord(ev0));
        for (int i = 0; i < kBenchTimedIters; ++i) run_mix();
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float total_ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&total_ms, ev0, ev1));
        CHECK_CUDA(cudaEventDestroy(ev0));
        CHECK_CUDA(cudaEventDestroy(ev1));

        const double ms_per_layer = static_cast<double>(total_ms) / (kBenchTimedIters * kRingLayers);
        const double bw_gbs = (static_cast<double>(layer_bytes) / 1e9) / (ms_per_layer / 1e3);
        const double moe_ms_per_tok = ms_per_layer * kDs41NumLayers;
        std::printf(
            "  [HONEST MIX TOP-6 PRNG] 3x1.5b+2x2.0b+1x2.5b | %.2f MiB/layer | BW=%5.1f GB/s | Top6-40L=%5.2f ms/tok\n",
            layer_bytes / (1024.0 * 1024.0), bw_gbs, moe_ms_per_tok);

        CHECK_CUDA(cudaFree(d_gu));
        CHECK_CUDA(cudaFree(d_dn));
        CHECK_CUDA(cudaFree(d_ring));
    }

    for (int m = 0; m < 4; ++m) CHECK_CUDA(cudaFree(lut_tbl.d_luts[m]));
    CHECK_CUDA(cudaFree(d_x5120));
    CHECK_CUDA(cudaFree(d_x2304));
    CHECK_CUDA(cudaFree(d_y2304_batch));
    CHECK_CUDA(cudaFree(d_y5120_batch));
    std::printf("[ALL GATE-1 PASS] Unified v=2 Trellis L=10 verified on %s!\n", prop.name);
    return 0;
}
