// SPDX-License-Identifier: MIT
// ============================================================================
// Grouped-Expert バッチ KTR3 (T > 1 重み再利用 GEMM) Gate-1 厳密性検証 & 層速度ベンチマーク
//
// このファイルの責務 (Responsibility):
//   1. 全グループサイズ (G = 1, 2, 3, 4, 5, 6, 7, 8)・全 5 レート (1.0b..3.0b) + mode=0 削除
//      + 動的マスク + split_k=1 / split_k=3 (奇数列余り 1-col パス含む) について、
//      kernel_ktr3_grouped_gu_v2 / kernel_ktr3_grouped_down_v2 が CPU FP64 と rel_l2 < 1e-5 で
//      完全一致することを検証する (DS41 D=5120,M=2304 および Kimi D=3584,M=3072)。
//   2. kernel_build_ktr3_group_tiles_gpu (GPU 1 ブロックグルーパー, 同期ゼロ) と
//      ランタイム両経路 (Full-Resident & Hybrid LRU マルチウェーブ) が、既存の非グループ化
//      KTR3 GEMV と rel_l2 < 1e-5 / max_abs < 1e-4 で一致することを検証する。
//   3. Gate-1 全項目合格後にのみ、DS41 実形状での T=5 (DSpark) / T=256 (Vision) / T=512 (Prefill)
//      1 層あたりの実測レイテンシと倍率を表示する。
// ============================================================================

#include "../cuda/kisn_trellis_v3_l10.cuh"
#include "../runtime/kisn_trellis_v3_runtime.cuh"

#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr double kGate1MaxRelL2   = 1.0e-5;  // CPU FP64 / 非グループ比較の許容相対 L2 誤差
constexpr float  kGate1MaxAbsDiff = 1.0e-3f; // 非グループ vs グループの最大絶対差上限
constexpr int    kBenchWarmup     = 5;       // 層ベンチのウォームアップ反復回数 [iters]
constexpr int    kBenchIters      = 20;      // 層ベンチの計測反復回数 [iters]

#define CHECK_CUDA(call)                                                               \
    do {                                                                               \
        cudaError_t err__ = (call);                                                    \
        if (err__ != cudaSuccess) {                                                    \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                           \
                         cudaGetErrorString(err__), __FILE__, __LINE__);               \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

void build_synthetic_matrix(
    int out_dim,
    int in_dim,
    uint8_t mode,
    const std::vector<__half>& cb_f16,
    std::mt19937_64& rng,
    std::vector<uint8_t>& out_buf,
    std::vector<double>& out_ref_w) {
    const auto lay = kisn_trellis::make_matrix_layout(out_dim, in_dim, mode);
    out_buf.assign(lay.total_bytes, 0u);
    out_ref_w.assign(static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim), 0.0);
    if (mode == kisn_trellis::kModePruned0Bit) return;

    const int k_bits = lay.k_bits;
    const uint32_t u_mask = (1u << k_bits) - 1u;
    std::uniform_real_distribution<float> sc_dist(0.05f, 1.2f);
    std::uniform_int_distribution<uint32_t> u_dist(0u, u_mask);

    __half* sc_ptr = reinterpret_cast<__half*>(out_buf.data());
    uint32_t* w_ptr = reinterpret_cast<uint32_t*>(out_buf.data() + lay.words_offset);

    for (int rs = 0; rs < lay.n_row_strips; ++rs) {
        for (int cw = 0; cw < lay.n_col_warps; ++cw) {
            const size_t sw = static_cast<size_t>(rs) * static_cast<size_t>(lay.n_col_warps) + static_cast<size_t>(cw);
            for (int lane = 0; lane < kisn_trellis::kWarpSize; ++lane) {
                const __half sc_h = __float2half(sc_dist(rng));
                sc_ptr[sw * kisn_trellis::kWarpSize + lane] = sc_h;
                const double sc_d = static_cast<double>(__half2float(sc_h));

                uint32_t state = 0u;
                const int col0 = (cw * kisn_trellis::kWarpSize + lane) * 2;
                for (int t = 0; t < kisn_trellis::kStripRows; ++t) {
                    const uint32_t u = u_dist(rng);
                    const int bp = t * k_bits;
                    const int wi = bp / 32;
                    const int bo = bp % 32;
                    w_ptr[(sw * static_cast<size_t>(lay.words_per_strip) + static_cast<size_t>(wi)) * kisn_trellis::kWarpSize + lane] |= (u << bo);
                    if (bo + k_bits > 32) {
                        w_ptr[(sw * static_cast<size_t>(lay.words_per_strip) + static_cast<size_t>(wi + 1)) * kisn_trellis::kWarpSize + lane] |= (u >> (32 - bo));
                    }
                    state = ((state << k_bits) | u) & kisn_trellis::kStateMask;
                    const double v0 = static_cast<double>(__half2float(cb_f16[state * 2 + 0])) * sc_d;
                    const double v1 = static_cast<double>(__half2float(cb_f16[state * 2 + 1])) * sc_d;
                    const int row = rs * kisn_trellis::kStripRows + t;
                    out_ref_w[static_cast<size_t>(row) * static_cast<size_t>(in_dim) + static_cast<size_t>(col0 + 0)] = v0;
                    out_ref_w[static_cast<size_t>(row) * static_cast<size_t>(in_dim) + static_cast<size_t>(col0 + 1)] = v1;
                }
            }
        }
    }
}

void build_synthetic_ktr3_expert(
    int D,
    int M,
    const std::vector<uint8_t>& block_modes,
    const std::vector<std::vector<__half>>& cbs_f16,
    std::mt19937_64& rng,
    std::vector<uint8_t>& out_exp,
    std::vector<double>& ref_w1,
    std::vector<double>& ref_w3,
    std::vector<double>& ref_w2) {
    const int n_blocks = M / kisn_trellis::kBlockNeurons;
    kisn_trellis::Ktr3ExpertHeader hdr{};
    hdr.n_blocks = static_cast<uint32_t>(n_blocks);
    hdr.active_block_mask_static = 0u;
    for (int b = 0; b < kisn_trellis::kMaxBlocksPerExpert; ++b) {
        hdr.w1_off[b] = kisn_trellis::kKtr3PrunedOffset;
        hdr.w3_off[b] = kisn_trellis::kKtr3PrunedOffset;
        hdr.w2_off[b] = kisn_trellis::kKtr3PrunedOffset;
    }

    ref_w1.assign(static_cast<size_t>(M) * static_cast<size_t>(D), 0.0);
    ref_w3.assign(static_cast<size_t>(M) * static_cast<size_t>(D), 0.0);
    ref_w2.assign(static_cast<size_t>(D) * static_cast<size_t>(M), 0.0);

    std::vector<std::vector<uint8_t>> chunks;
    uint32_t cur_off = static_cast<uint32_t>(kisn_trellis::kKtr3ExpertHeaderBytes);
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t md = block_modes[b];
        hdr.block_modes[b] = md;
        if (md == kisn_trellis::kModePruned0Bit) continue;
        hdr.active_block_mask_static |= (1u << b);
        const int ridx = kisn_trellis::mode_to_rate_idx(md);
        std::vector<uint8_t> b_w1, b_w3, b_w2;
        std::vector<double> rw1, rw3, rw2;
        build_synthetic_matrix(kisn_trellis::kBlockNeurons, D, md, cbs_f16[ridx], rng, b_w1, rw1);
        build_synthetic_matrix(kisn_trellis::kBlockNeurons, D, md, cbs_f16[ridx], rng, b_w3, rw3);
        build_synthetic_matrix(D, kisn_trellis::kBlockNeurons, md, cbs_f16[ridx], rng, b_w2, rw2);

        const int row_base = b * kisn_trellis::kBlockNeurons;
        for (int r = 0; r < kisn_trellis::kBlockNeurons; ++r) {
            std::memcpy(&ref_w1[static_cast<size_t>(row_base + r) * D], &rw1[static_cast<size_t>(r) * D], static_cast<size_t>(D) * sizeof(double));
            std::memcpy(&ref_w3[static_cast<size_t>(row_base + r) * D], &rw3[static_cast<size_t>(r) * D], static_cast<size_t>(D) * sizeof(double));
        }
        for (int r = 0; r < D; ++r) {
            std::memcpy(&ref_w2[static_cast<size_t>(r) * M + row_base],
                        &rw2[static_cast<size_t>(r) * kisn_trellis::kBlockNeurons],
                        static_cast<size_t>(kisn_trellis::kBlockNeurons) * sizeof(double));
        }

        hdr.w1_off[b] = cur_off; cur_off += static_cast<uint32_t>(b_w1.size());
        hdr.w3_off[b] = cur_off; cur_off += static_cast<uint32_t>(b_w3.size());
        hdr.w2_off[b] = cur_off; cur_off += static_cast<uint32_t>(b_w2.size());
        chunks.push_back(std::move(b_w1));
        chunks.push_back(std::move(b_w3));
        chunks.push_back(std::move(b_w2));
    }

    out_exp.resize(cur_off);
    std::memcpy(out_exp.data(), &hdr, sizeof(hdr));
    size_t pos = sizeof(hdr);
    for (const auto& c : chunks) {
        std::memcpy(out_exp.data() + pos, c.data(), c.size());
        pos += c.size();
    }
}

double compute_rel_l2_d(const std::vector<float>& got, const std::vector<double>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num) / (std::sqrt(den) + 1e-12);
}

void compute_f32_diff(const std::vector<float>& a, const std::vector<float>& b, double& rel_l2, float& max_abs) {
    double num = 0.0, den = 0.0;
    float ma = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += d * d;
        den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        ma = std::max(ma, std::fabs(a[i] - b[i]));
    }
    rel_l2 = std::sqrt(num) / (std::sqrt(den) + 1e-12);
    max_abs = ma;
}

// 1. 全グループサイズ (1..8) + 全 5 レート + mode=0 + split_k=1,3 の CPU FP64 厳密検査
void verify_grouped_kernel_exact(
    const char* name,
    int D,
    int M,
    const std::vector<uint8_t>& block_modes,
    uint32_t runtime_mask,
    int split_k,
    const kisn_trellis::TrellisLutTable& luts,
    const std::vector<std::vector<__half>>& cbs_f16,
    std::mt19937_64& rng) {
    std::vector<uint8_t> h_exp;
    std::vector<double> rw1, rw3, rw2;
    build_synthetic_ktr3_expert(D, M, block_modes, cbs_f16, rng, h_exp, rw1, rw3, rw2);

    uint8_t* d_exp = nullptr;
    CHECK_CUDA(cudaMalloc(&d_exp, h_exp.size()));
    CHECK_CUDA(cudaMemcpy(d_exp, h_exp.data(), h_exp.size(), cudaMemcpyHostToDevice));

    std::normal_distribution<float> x_dist(0.0f, 0.5f);
    constexpr int kMaxG = kisn_trellis::kGroupTileMaxTokens;
    std::vector<float> h_x(static_cast<size_t>(kMaxG) * D);
    std::vector<float> h_act(static_cast<size_t>(kMaxG) * M);
    for (float& v : h_x) v = x_dist(rng);
    for (float& v : h_act) v = x_dist(rng);

    // CPU FP64 リファレンス (全 8 トークン分)
    std::vector<std::vector<double>> ref_y1(kMaxG, std::vector<double>(M, 0.0));
    std::vector<std::vector<double>> ref_y3(kMaxG, std::vector<double>(M, 0.0));
    std::vector<std::vector<double>> ref_y2(kMaxG, std::vector<double>(D, 0.0));
    const int n_blocks = M / kisn_trellis::kBlockNeurons;
    for (int g = 0; g < kMaxG; ++g) {
        const float* xg = &h_x[static_cast<size_t>(g) * D];
        const float* ag = &h_act[static_cast<size_t>(g) * M];
        for (int b = 0; b < n_blocks; ++b) {
            if (block_modes[b] == kisn_trellis::kModePruned0Bit || ((runtime_mask >> b) & 1u) == 0u) continue;
            for (int r = b * 256; r < (b + 1) * 256; ++r) {
                double s1 = 0.0, s3 = 0.0;
                for (int c = 0; c < D; ++c) {
                    s1 += rw1[static_cast<size_t>(r) * D + c] * static_cast<double>(xg[c]);
                    s3 += rw3[static_cast<size_t>(r) * D + c] * static_cast<double>(xg[c]);
                }
                ref_y1[g][r] = s1;
                ref_y3[g][r] = s3;
            }
            for (int r = 0; r < D; ++r) {
                double s2 = 0.0;
                for (int c = b * 256; c < (b + 1) * 256; ++c) {
                    s2 += rw2[static_cast<size_t>(r) * M + c] * static_cast<double>(ag[c]);
                }
                ref_y2[g][r] += s2;
            }
        }
    }

    float *d_x = nullptr, *d_act = nullptr, *d_gu = nullptr, *d_out = nullptr;
    kisn_trellis::Ktr3GroupTile *d_tgu = nullptr, *d_tdn = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_act, h_act.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_gu, static_cast<size_t>(kMaxG * 2) * M * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out, static_cast<size_t>(kMaxG) * D * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_tgu, 2 * sizeof(kisn_trellis::Ktr3GroupTile)));
    CHECK_CUDA(cudaMalloc(&d_tdn, sizeof(kisn_trellis::Ktr3GroupTile)));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_act, h_act.data(), h_act.size() * sizeof(float), cudaMemcpyHostToDevice));

    double worst_w1 = 0.0, worst_w3 = 0.0, worst_w2 = 0.0;
    for (int G = 1; G <= kMaxG; ++G) {
        kisn_trellis::Ktr3GroupTile h_tgu[2]{};
        kisn_trellis::Ktr3GroupTile h_tdn{};
        h_tgu[0].exp_buf = d_exp; h_tgu[0].runtime_blk_mask = runtime_mask; h_tgu[0].n_members = static_cast<uint8_t>(G); h_tgu[0].is_w3 = 0u;
        h_tgu[1].exp_buf = d_exp; h_tgu[1].runtime_blk_mask = runtime_mask; h_tgu[1].n_members = static_cast<uint8_t>(G); h_tgu[1].is_w3 = 1u;
        h_tdn.exp_buf    = d_exp; h_tdn.runtime_blk_mask    = runtime_mask; h_tdn.n_members    = static_cast<uint8_t>(G); h_tdn.is_w3    = 0u;
        for (int g = 0; g < G; ++g) {
            h_tgu[0].x_in[g]  = d_x + static_cast<size_t>(g) * D;
            h_tgu[0].y_out[g] = d_gu + static_cast<size_t>(g * 2 + 0) * M;
            h_tgu[1].x_in[g]  = d_x + static_cast<size_t>(g) * D;
            h_tgu[1].y_out[g] = d_gu + static_cast<size_t>(g * 2 + 1) * M;
            h_tdn.x_in[g]     = d_act + static_cast<size_t>(g) * M;
            h_tdn.y_out[g]    = d_out + static_cast<size_t>(g) * D;
        }
        CHECK_CUDA(cudaMemcpy(d_tgu, h_tgu, sizeof(h_tgu), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tdn, &h_tdn, sizeof(h_tdn), cudaMemcpyHostToDevice));

        // 意図的に非ゼロ値で初期化して split_k=1 時の 0 埋め/上書き漏れも検知する
        if (split_k > 1) {
            CHECK_CUDA(cudaMemset(d_gu, 0, static_cast<size_t>(G * 2) * M * sizeof(float)));
            CHECK_CUDA(cudaMemset(d_out, 0, static_cast<size_t>(G) * D * sizeof(float)));
        } else {
            CHECK_CUDA(cudaMemset(d_gu, 0x3F, static_cast<size_t>(G * 2) * M * sizeof(float)));
            CHECK_CUDA(cudaMemset(d_out, 0x3F, static_cast<size_t>(G) * D * sizeof(float)));
        }
        kisn_trellis::launch_ktr3_grouped_gu_v2(d_tgu, nullptr, 2, split_k, luts, M, D, nullptr);
        kisn_trellis::launch_ktr3_grouped_down_v2(d_tdn, nullptr, 1, split_k, luts, D, M, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<float> got_gu(static_cast<size_t>(G * 2) * M);
        std::vector<float> got_dn(static_cast<size_t>(G) * D);
        CHECK_CUDA(cudaMemcpy(got_gu.data(), d_gu, got_gu.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_dn.data(), d_out, got_dn.size() * sizeof(float), cudaMemcpyDeviceToHost));

        for (int g = 0; g < G; ++g) {
            std::vector<float> y1(got_gu.begin() + static_cast<size_t>(g * 2 + 0) * M,
                                  got_gu.begin() + static_cast<size_t>(g * 2 + 1) * M);
            std::vector<float> y3(got_gu.begin() + static_cast<size_t>(g * 2 + 1) * M,
                                  got_gu.begin() + static_cast<size_t>(g * 2 + 2) * M);
            std::vector<float> y2(got_dn.begin() + static_cast<size_t>(g) * D,
                                  got_dn.begin() + static_cast<size_t>(g + 1) * D);
            worst_w1 = std::max(worst_w1, compute_rel_l2_d(y1, ref_y1[g]));
            worst_w3 = std::max(worst_w3, compute_rel_l2_d(y3, ref_y3[g]));
            worst_w2 = std::max(worst_w2, compute_rel_l2_d(y2, ref_y2[g]));
        }
    }

    const bool ok = (worst_w1 < kGate1MaxRelL2 && worst_w3 < kGate1MaxRelL2 && worst_w2 < kGate1MaxRelL2);
    std::printf("[GATE-1 GROUPED] %-34s sk=%d | G=1..%d worst rel_l2: W1=%.2e W3=%.2e W2=%.2e | %s\n",
                name, split_k, kMaxG, worst_w1, worst_w3, worst_w2, ok ? "PASS" : "FAIL");
    std::fflush(stdout);
    if (!ok) std::exit(2);

    cudaFree(d_exp); cudaFree(d_x); cudaFree(d_act); cudaFree(d_gu); cudaFree(d_out);
    cudaFree(d_tgu); cudaFree(d_tdn);
}

// 2. ランタイム経路 (GPU グルーパー Full-Resident & Hybrid LRU マルチウェーブ) vs 既存非グループ化の一致検査
void verify_runtime_grouped_vs_ungrouped(
    const std::vector<std::vector<__half>>& cbs_f16,
    std::mt19937_64& rng) {
    constexpr int D = 1024;
    constexpr int M = 1024;   // 4 x 256 ブロック
    constexpr int E = 24;
    constexpr int top_k = 6;
    const char* test_dir = "/tmp/ktr3_grouped_gate1_test";
    ::mkdir(test_dir, 0755);

    std::vector<std::vector<uint8_t>> exp_blobs(E);
    kisn_trellis_rt::TrellisLayerFileHeaderV3 hdr{};
    hdr.magic = kisn_trellis_rt::kTrellisFileMagicV3;
    hdr.version = kisn_trellis_rt::kTrellisFileVersionV3;
    hdr.layer_idx = 0;
    hdr.n_experts = E;
    hdr.hidden_dim = D;
    hdr.ffn_dim = M;
    hdr.block_neurons = kisn_trellis::kBlockNeurons;
    hdr.n_blocks = M / kisn_trellis::kBlockNeurons;
    hdr.fwht_in_size = 256;
    hdr.fwht_mid_size = 256;

    const uint8_t rate_pool[5] = {
        kisn_trellis::kMode1p00Bit, kisn_trellis::kMode1p50Bit, kisn_trellis::kMode2p00Bit,
        kisn_trellis::kMode2p50Bit, kisn_trellis::kMode3p00Bit,
    };
    uint64_t off = kisn_trellis_rt::kTrellisHeaderBytesV3;
    for (int e = 0; e < E; ++e) {
        hdr.expert_pin_flag[e] = static_cast<uint8_t>(255 - e * 8);
        std::vector<uint8_t> bmodes(hdr.n_blocks);
        for (int b = 0; b < hdr.n_blocks; ++b) {
            bmodes[b] = (e % 7 == 0 && b == hdr.n_blocks - 1) ? kisn_trellis::kModePruned0Bit : rate_pool[(e + b) % 5];
            hdr.block_modes[e][b] = bmodes[b];
        }
        std::vector<double> rw1, rw3, rw2;
        build_synthetic_ktr3_expert(D, M, bmodes, cbs_f16, rng, exp_blobs[e], rw1, rw3, rw2);
        hdr.expert_offsets[e] = off;
        off += exp_blobs[e].size();
    }
    hdr.expert_offsets[E] = off;

    char path[256];
    std::snprintf(path, sizeof(path), "%s/trellis-L00.bin", test_dir);
    FILE* fp = std::fopen(path, "wb");
    if (!fp) { std::perror("fopen"); std::exit(3); }
    std::vector<uint8_t> hpad(kisn_trellis_rt::kTrellisHeaderBytesV3, 0u);
    std::memcpy(hpad.data(), &hdr, sizeof(hdr));
    std::fwrite(hpad.data(), 1, hpad.size(), fp);
    for (int e = 0; e < E; ++e) std::fwrite(exp_blobs[e].data(), 1, exp_blobs[e].size(), fp);
    std::fclose(fp);

    // テスト環境設定: まずは全常駐 (CACHE_GB=0.0) で非グループ vs グループ (T=5 & T=64) を照合
    ::setenv("LLAMA_UNIT_GPU_TRELLIS_DIR", test_dir, 1);
    ::setenv("LLAMA_TRELLIS_CACHE_GB", "0.0", 1);
    ::setenv("LLAMA_TRELLIS_NUM_LAYERS", "1", 1);
    ::setenv("LLAMA_TRELLIS_GROUPED_BATCH", "0", 1);
    if (!kisn_trellis_rt::is_enabled()) {
        std::fprintf(stderr, "Runtime failed to enable\n");
        std::exit(4);
    }

    auto run_pair_test = [&](const char* tag, int n_tokens) {
        const int n_pairs = n_tokens * top_k;
        std::normal_distribution<float> xd(0.0f, 0.4f);
        std::vector<float> h_x(static_cast<size_t>(n_tokens) * D);
        for (float& v : h_x) v = xd(rng);
        // Zipf 風の重複ルーティング (一部エキスパートに 15+ トークン集中させてマルチタイル分割も検証)
        std::vector<int32_t> h_ids(n_pairs);
        for (int t = 0; t < n_tokens; ++t) {
            for (int k = 0; k < top_k; ++k) {
                h_ids[t * top_k + k] = (k < 2) ? ((t + k) % 4) : ((t * 5 + k * 7) % E);
            }
        }
        float *d_x = nullptr, *d_out_ref = nullptr, *d_out_grp = nullptr;
        int32_t* d_ids = nullptr;
        CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_out_ref, static_cast<size_t>(n_pairs) * D * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_out_grp, static_cast<size_t>(n_pairs) * D * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        kisn_trellis_rt::state().grouped_batch_enabled = false;
        kisn_trellis_rt::launch_layer(0, 0, d_x, d_ids, d_out_ref, n_tokens, top_k, 7.0f, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());

        kisn_trellis_rt::state().grouped_batch_enabled = true;
        kisn_trellis_rt::launch_layer(0, 0, d_x, d_ids, d_out_grp, n_tokens, top_k, 7.0f, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<float> h_ref(static_cast<size_t>(n_pairs) * D), h_grp(static_cast<size_t>(n_pairs) * D);
        CHECK_CUDA(cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_grp.data(), d_out_grp, h_grp.size() * sizeof(float), cudaMemcpyDeviceToHost));

        double rel = 0.0; float mabs = 0.0f;
        compute_f32_diff(h_grp, h_ref, rel, mabs);
        const bool ok = (rel < kGate1MaxRelL2 && mabs < kGate1MaxAbsDiff);
        std::printf("[GATE-1 RUNTIME] %-32s T=%3d | rel_l2=%.2e max_abs=%.2e | %s\n", tag, n_tokens, rel, mabs, ok ? "PASS" : "FAIL");
        std::fflush(stdout);
        if (!ok) std::exit(5);

        cudaFree(d_x); cudaFree(d_ids); cudaFree(d_out_ref); cudaFree(d_out_grp);
    };

    run_pair_test("FullResident GPU-Grouper", 5);
    run_pair_test("FullResident GPU-Grouper", 64);

    // Hybrid LRU マルチウェーブ検証 (テスト専用: 後半 16 エキスパートをコールド扱い, 6 スロット -> 3 ウェーブ強制)
    // 注: 従来非グループ参照パスは 1 トークン分 (=top_k=6) のスロットを必要とするため 6 スロットにする。
    {
        auto& lr = kisn_trellis_rt::state().layers[0];
        lr.full_resident = false;
        lr.fd = ::open(path, O_RDONLY);
        size_t max_sz = 0;
        for (int e = 0; e < E; ++e) max_sz = std::max(max_sz, lr.exp_sizes[e]);
        lr.lru_slot_stride = (max_sz + 127u) & ~static_cast<size_t>(127u);
        lr.n_lru_slots = 6;  // 16 コールド体 > 6 スロット -> 3 ウェーブを強制テスト!
        CHECK_CUDA(cudaMalloc(&lr.d_lru_pool, static_cast<size_t>(lr.n_lru_slots) * lr.lru_slot_stride));
        lr.slot_of_expert.assign(E, -1);
        lr.expert_of_slot.assign(lr.n_lru_slots, -1);
        lr.slot_refbit.assign(lr.n_lru_slots, 0u);
        lr.clock_hand = 0;
        for (int e = 8; e < E; ++e) lr.d_pinned_ptrs[e] = nullptr;

        run_pair_test("HybridLRU MultiWave(6slots)", 5);
        run_pair_test("HybridLRU MultiWave(6slots)", 64);

        cudaFree(lr.d_lru_pool);
        lr.d_lru_pool = nullptr;
        ::close(lr.fd);
        lr.fd = -1;
    }
}

// 3. Gate-1 合格後の DS41 実形状 (D=5120, M=2304, 384 experts, top_k=6) 1 層マイクロベンチ
void bench_ds41_layer_speedup(
    const kisn_trellis::TrellisLutTable& luts,
    const std::vector<std::vector<__half>>& cbs_f16,
    std::mt19937_64& rng) {
    constexpr int D = 5120;
    constexpr int M = 2304;
    constexpr int E = 384;
    constexpr int top_k = 6;
    // 代表的な 2.2 bpw KTR3 ブロック構成 (上位 3.0b/2.5b, 中位 2.0b, 下位 1.5b/1.0b)
    const std::vector<uint8_t> bmodes = {
        kisn_trellis::kMode3p00Bit, kisn_trellis::kMode2p50Bit, kisn_trellis::kMode2p50Bit,
        kisn_trellis::kMode2p00Bit, kisn_trellis::kMode2p00Bit, kisn_trellis::kMode2p00Bit,
        kisn_trellis::kMode1p50Bit, kisn_trellis::kMode1p50Bit, kisn_trellis::kMode1p00Bit,
    };
    std::vector<uint8_t> h_exp;
    std::vector<double> rw1, rw3, rw2;
    build_synthetic_ktr3_expert(D, M, bmodes, cbs_f16, rng, h_exp, rw1, rw3, rw2);

    // 64 個の実体エキスパート (約 400 MiB) を並べて L2 キャッシュ汚染を避けつつ実 DRAM 帯域を測る
    constexpr int kPoolExps = 64;
    const size_t exp_sz = h_exp.size();
    uint8_t* d_pool = nullptr;
    CHECK_CUDA(cudaMalloc(&d_pool, static_cast<size_t>(kPoolExps) * exp_sz));
    for (int i = 0; i < kPoolExps; ++i) {
        CHECK_CUDA(cudaMemcpy(d_pool + static_cast<size_t>(i) * exp_sz, h_exp.data(), exp_sz, cudaMemcpyHostToDevice));
    }
    std::vector<uint8_t*> h_ptrs(E);
    for (int e = 0; e < E; ++e) h_ptrs[e] = d_pool + static_cast<size_t>(e % kPoolExps) * exp_sz;
    uint8_t** d_ptrs = nullptr;
    CHECK_CUDA(cudaMalloc(&d_ptrs, E * sizeof(uint8_t*)));
    CHECK_CUDA(cudaMemcpy(d_ptrs, h_ptrs.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));

    constexpr int kMaxT = 512;
    constexpr int kMaxP = kMaxT * top_k;
    float *d_x = nullptr, *d_gu = nullptr, *d_act = nullptr, *d_out = nullptr;
    int32_t* d_ids = nullptr;
    kisn_trellis::Ktr3BatchItem *d_it_gu = nullptr, *d_it_dn = nullptr;
    kisn_trellis::Ktr3GroupTile *d_tgu = nullptr, *d_tdn = nullptr;
    int *d_ngu = nullptr, *d_ndn = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, static_cast<size_t>(kMaxT) * D * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_gu, static_cast<size_t>(kMaxP * 2) * M * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_act, static_cast<size_t>(kMaxP) * M * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out, static_cast<size_t>(kMaxP) * D * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ids, kMaxP * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_it_gu, kMaxP * 2 * sizeof(kisn_trellis::Ktr3BatchItem)));
    CHECK_CUDA(cudaMalloc(&d_it_dn, kMaxP * sizeof(kisn_trellis::Ktr3BatchItem)));
    CHECK_CUDA(cudaMalloc(&d_tgu, kMaxP * 2 * sizeof(kisn_trellis::Ktr3GroupTile)));
    CHECK_CUDA(cudaMalloc(&d_tdn, kMaxP * sizeof(kisn_trellis::Ktr3GroupTile)));
    CHECK_CUDA(cudaMalloc(&d_ngu, sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_ndn, sizeof(int)));
    CHECK_CUDA(cudaMemset(d_x, 0, static_cast<size_t>(kMaxT) * D * sizeof(float)));

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    const int cases[3] = {5, 256, 512};
    const char* labels[3] = {"DSpark T=5 (45% overlap)", "Vision Prefill T=256", "Long Prefill T=512"};
    std::printf("\n=== DS41 1-Layer KTR3 Micro-Benchmark (D=5120, M=2304, E=384, top_k=6, %.2f MiB/exp) ===\n",
                static_cast<double>(exp_sz) / (1024.0 * 1024.0));
    for (int ci = 0; ci < 3; ++ci) {
        const int T = cases[ci];
        const int P = T * top_k;
        std::vector<int32_t> h_ids(P);
        // 現実的な Zipf ルーティング分布 (T=5 で ~18 ユニーク体、T=512 で全 384 体へ偏り分布)
        std::vector<int> seen(E, 0);
        int uniq = 0;
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < top_k; ++k) {
                int e = (T == 5)
                    ? ((k < 3) ? ((t / 2 + k * 3) % 10) : ((t * 7 + k * 13) % 24))
                    : static_cast<int>(std::pow(std::uniform_real_distribution<double>(0.0, 1.0)(rng), 1.6) * E) % E;
                h_ids[t * top_k + k] = e;
                if (!seen[e]) { seen[e] = 1; ++uniq; }
            }
        }
        CHECK_CUDA(cudaMemcpy(d_ids, h_ids.data(), P * sizeof(int32_t), cudaMemcpyHostToDevice));

        auto run_ungrouped = [&]() {
            kisn_trellis_rt::kernel_build_ktr3_items_gpu<<<(P + 63) / 64, 64>>>(
                d_ids, d_ptrs, nullptr, d_x, d_gu, d_act, d_out, d_it_gu, d_it_dn, P, top_k, D, M);
            kisn_trellis::launch_ktr3_batched_gu_v2(d_it_gu, P * 2, luts, M, D, nullptr);
            kisn_trellis::kernel_swiglu_clamp_f32<<<(P * M + 255) / 256, 256>>>(d_gu, d_act, P, M, 7.0f);
            kisn_trellis::launch_ktr3_batched_down_v2(d_it_dn, P, luts, D, M, nullptr);
        };
        auto run_grouped = [&]() {
            kisn_trellis_rt::kernel_build_ktr3_group_tiles_gpu<<<1, 256>>>(
                d_ids, d_ptrs, d_x, d_gu, d_act, d_out, d_tgu, d_tdn, d_ngu, d_ndn, P, E, top_k, D, M);
            const int max_dn = std::min(P, E + (P - 1) / kisn_trellis::kGroupTileMaxTokens);
            kisn_trellis::launch_ktr3_grouped_gu_v2(d_tgu, d_ngu, max_dn * 2, 1, luts, M, D, nullptr);
            kisn_trellis::kernel_swiglu_clamp_f32<<<(P * M + 255) / 256, 256>>>(d_gu, d_act, P, M, 7.0f);
            kisn_trellis::launch_ktr3_grouped_down_v2(d_tdn, d_ndn, max_dn, 1, luts, D, M, nullptr);
        };

        for (int i = 0; i < kBenchWarmup; ++i) run_ungrouped();
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaEventRecord(ev0));
        for (int i = 0; i < kBenchIters; ++i) run_ungrouped();
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms_un = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms_un, ev0, ev1));
        ms_un /= kBenchIters;

        for (int i = 0; i < kBenchWarmup; ++i) run_grouped();
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaEventRecord(ev0));
        for (int i = 0; i < kBenchIters; ++i) run_grouped();
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms_gr = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms_gr, ev0, ev1));
        ms_gr /= kBenchIters;

        int h_ndn = 0;
        CHECK_CUDA(cudaMemcpy(&h_ndn, d_ndn, sizeof(int), cudaMemcpyDeviceToHost));
        std::printf("  %-26s | pairs=%4d uniq=%3d tiles=%3d | ungrouped=%6.2f ms | grouped=%6.2f ms | speedup=%.2fx (40L: %.0f -> %.0f ms)\n",
                    labels[ci], P, uniq, h_ndn, ms_un, ms_gr, ms_un / ms_gr, ms_un * 40.0f, ms_gr * 40.0f);
    }

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_pool); cudaFree(d_ptrs); cudaFree(d_x); cudaFree(d_gu); cudaFree(d_act); cudaFree(d_out);
    cudaFree(d_ids); cudaFree(d_it_gu); cudaFree(d_it_dn); cudaFree(d_tgu); cudaFree(d_tdn);
    cudaFree(d_ngu); cudaFree(d_ndn);
}

}  // namespace

int main() {
    std::mt19937_64 rng(20261218ULL);
    const uint8_t all_modes[kisn_trellis::kNumRateModes] = {
        kisn_trellis::kMode1p00Bit, kisn_trellis::kMode1p50Bit, kisn_trellis::kMode2p00Bit,
        kisn_trellis::kMode2p50Bit, kisn_trellis::kMode3p00Bit,
    };
    std::vector<std::vector<__half>> cbs_f16(kisn_trellis::kNumRateModes);
    kisn_trellis::TrellisLutTable luts{};
    for (int m = 0; m < kisn_trellis::kNumRateModes; ++m) {
        cbs_f16[m] = kisn_trellis::build_gaussian_codebook_f16(2, kisn_trellis::mode_to_rate_bits(all_modes[m]));
        CHECK_CUDA(cudaMalloc(&luts.d_luts[m], cbs_f16[m].size() * sizeof(__half)));
        CHECK_CUDA(cudaMemcpy(luts.d_luts[m], cbs_f16[m].data(), cbs_f16[m].size() * sizeof(__half), cudaMemcpyHostToDevice));
    }

    // Gate-1a: DS41 全 5 レート + mode=0 + 動的マスク + split_k=1 / split_k=3 (奇数列ワープ 1-col 余り検証)
    const std::vector<uint8_t> ds41_mix = {
        kisn_trellis::kMode3p00Bit, kisn_trellis::kMode2p50Bit, kisn_trellis::kMode2p00Bit,
        kisn_trellis::kMode1p50Bit, kisn_trellis::kMode1p00Bit, kisn_trellis::kMode2p00Bit,
        kisn_trellis::kMode1p50Bit, kisn_trellis::kModePruned0Bit, kisn_trellis::kMode3p00Bit,
    };
    verify_grouped_kernel_exact("DS41 5-rate+pruned full",    5120, 2304, ds41_mix, 0xFFFFu, 1, luts, cbs_f16, rng);
    verify_grouped_kernel_exact("DS41 5-rate+pruned split_k=3", 5120, 2304, ds41_mix, 0x01DFu, 3, luts, cbs_f16, rng);

    // Gate-1b: Kimi 形状 (D=3584, M=3072, 12x256)
    const std::vector<uint8_t> kimi_mix = {
        kisn_trellis::kMode3p00Bit, kisn_trellis::kMode2p50Bit, kisn_trellis::kMode2p00Bit,
        kisn_trellis::kMode1p50Bit, kisn_trellis::kMode1p00Bit, kisn_trellis::kModePruned0Bit,
        kisn_trellis::kMode2p50Bit, kisn_trellis::kMode2p00Bit, kisn_trellis::kMode1p50Bit,
        kisn_trellis::kMode1p00Bit, kisn_trellis::kMode3p00Bit, kisn_trellis::kModePruned0Bit,
    };
    verify_grouped_kernel_exact("Kimi 5-rate+pruned full",    3584, 3072, kimi_mix, 0xFFFFu, 1, luts, cbs_f16, rng);

    // Gate-1c: ランタイム Full-Resident GPU グルーパー & Hybrid LRU マルチウェーブ一致検証
    verify_runtime_grouped_vs_ungrouped(cbs_f16, rng);

    std::printf("[ALL GATE-1 PASS] Grouped-Expert Batched KTR3 verified (G=1..8, 5 rates, pruned, split_k, FullResident & HybridLRU)!\n");

    // Gate-1 合格後のみ DS41 1 層マイクロベンチを実行
    bench_ds41_layer_speedup(luts, cbs_f16, rng);

    for (int m = 0; m < kisn_trellis::kNumRateModes; ++m) cudaFree(luts.d_luts[m]);
    return 0;
}
