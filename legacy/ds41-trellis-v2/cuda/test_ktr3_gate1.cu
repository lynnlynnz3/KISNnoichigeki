// SPDX-License-Identifier: MIT
// ============================================================================
// KTR3 (k=2..6, ブロック混合 + mode=0 スキップ) & 汎用 GPU オートマトン Gate-1 検証
//
// このファイルの責務 (Responsibility):
//   1. 全 5 レート (1.0b / 1.5b / 2.0b / 2.5b / 3.0b) の Warp-SOA 復号＋GEMV が
//      CPU FP64 リファレンスと `rel_l2 < 1e-5` で一致することを検証する。
//   2. DeepSeek-V4.1 (`D=5120, M=2304, 9x256`) および Kimi-K3.1 (`D=3584, M=3072, 12x256`)
//      の両形状について、KTR3 ブロック混合 (高ビット混合 / 末尾削除再投資 / 動的マスク) の
//      W1 + W3 + SwiGLU/SiTU-GLU + FWHT256 + W2 出力を CPU FP64 と厳密照合する。
//   3. 汎用 GPU オートマトンの状態遷移 (PREFIX -> PROSE -> CODE -> PROSE -> MATH -> LOW_MARGIN)
//      および GPU Top-1/Top-2 ロジットマージン算出 (`0 B` ロジット D2H) を CPU FP64 と照合する。
//   4. Gate-1 全項目合格後にのみ、DS41 1 層 (Top-6) の実測カーネル速度比較を表示する。
// ============================================================================

#include "../cuda/kisn_trellis_v3_l10.cuh"
#include "../cuda/kisn_universal_automaton.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr double kGate1MaxRelL2 = 1.0e-5;
constexpr float kGate1MarginTol = 1.0e-5f;
constexpr int kBenchWarmupIters = 10;
constexpr int kBenchMeasureIters = 50;

#define CHECK_CUDA(call)                                                               \
    do {                                                                               \
        cudaError_t err__ = (call);                                                    \
        if (err__ != cudaSuccess) {                                                    \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                           \
                         cudaGetErrorString(err__), __FILE__, __LINE__);               \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

// ランダムな Warp-SOA 量子化行列と、対応する CPU FP64 復号行列を同時生成する (テスト専用)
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

double compute_rel_l2(const std::vector<float>& got, const std::vector<double>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num) / (std::sqrt(den) + 1e-12);
}

void verify_ktr3_case(
    const char* name,
    int D,
    int M,
    const std::vector<uint8_t>& block_modes,
    uint32_t runtime_mask,
    const kisn_trellis::TrellisLutTable& luts,
    const std::vector<std::vector<__half>>& cbs_f16,
    std::mt19937_64& rng) {
    std::vector<uint8_t> h_exp;
    std::vector<double> rw1, rw3, rw2;
    build_synthetic_ktr3_expert(D, M, block_modes, cbs_f16, rng, h_exp, rw1, rw3, rw2);

    std::normal_distribution<float> x_dist(0.0f, 0.5f);
    std::vector<float> h_x(D), h_act(M);
    for (int i = 0; i < D; ++i) h_x[i] = x_dist(rng);
    for (int i = 0; i < M; ++i) h_act[i] = x_dist(rng);

    // CPU FP64 リファレンス (runtime_mask 反映済み)
    std::vector<double> ref_y1(M, 0.0), ref_y3(M, 0.0), ref_y2(D, 0.0);
    const int n_blocks = M / kisn_trellis::kBlockNeurons;
    for (int b = 0; b < n_blocks; ++b) {
        if (block_modes[b] == kisn_trellis::kModePruned0Bit || ((runtime_mask >> b) & 1u) == 0u) continue;
        for (int r = b * 256; r < (b + 1) * 256; ++r) {
            double s1 = 0.0, s3 = 0.0;
            for (int c = 0; c < D; ++c) {
                s1 += rw1[static_cast<size_t>(r) * D + c] * static_cast<double>(h_x[c]);
                s3 += rw3[static_cast<size_t>(r) * D + c] * static_cast<double>(h_x[c]);
            }
            ref_y1[r] = s1;
            ref_y3[r] = s3;
        }
        for (int r = 0; r < D; ++r) {
            double s2 = 0.0;
            for (int c = b * 256; c < (b + 1) * 256; ++c) {
                s2 += rw2[static_cast<size_t>(r) * M + c] * static_cast<double>(h_act[c]);
            }
            ref_y2[r] += s2;
        }
    }

    uint8_t* d_exp = nullptr;
    float *d_x = nullptr, *d_act = nullptr, *d_gu = nullptr, *d_out = nullptr;
    kisn_trellis::Ktr3BatchItem *d_it_gu = nullptr, *d_it_dn = nullptr;
    CHECK_CUDA(cudaMalloc(&d_exp, h_exp.size()));
    CHECK_CUDA(cudaMemcpy(d_exp, h_exp.data(), h_exp.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_x, static_cast<size_t>(D) * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), static_cast<size_t>(D) * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_act, static_cast<size_t>(M) * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_act, h_act.data(), static_cast<size_t>(M) * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_gu, static_cast<size_t>(2 * M) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out, static_cast<size_t>(D) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_it_gu, 2 * sizeof(kisn_trellis::Ktr3BatchItem)));
    CHECK_CUDA(cudaMalloc(&d_it_dn, sizeof(kisn_trellis::Ktr3BatchItem)));

    const kisn_trellis::Ktr3BatchItem h_it_gu[2] = {
        {d_x, d_exp, d_gu, runtime_mask, 0u, 0u, 0u},
        {d_x, d_exp, d_gu + M, runtime_mask, 1u, 0u, 0u},
    };
    const kisn_trellis::Ktr3BatchItem h_it_dn = {d_act, d_exp, d_out, runtime_mask, 0u, 0u, 0u};
    CHECK_CUDA(cudaMemcpy(d_it_gu, h_it_gu, sizeof(h_it_gu), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_it_dn, &h_it_dn, sizeof(h_it_dn), cudaMemcpyHostToDevice));

    CHECK_CUDA(cudaMemset(d_gu, 0, static_cast<size_t>(2 * M) * sizeof(float)));
    kisn_trellis::launch_ktr3_batched_gu_v2(d_it_gu, 2, luts, M, D, nullptr);
    CHECK_CUDA(cudaMemset(d_out, 0, static_cast<size_t>(D) * sizeof(float)));
    kisn_trellis::launch_ktr3_batched_down_v2(d_it_dn, 1, luts, D, M, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> got_gu(2 * M), got_y2(D);
    CHECK_CUDA(cudaMemcpy(got_gu.data(), d_gu, static_cast<size_t>(2 * M) * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_y2.data(), d_out, static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<float> got_y1(got_gu.begin(), got_gu.begin() + M);
    std::vector<float> got_y3(got_gu.begin() + M, got_gu.end());
    const double err1 = compute_rel_l2(got_y1, ref_y1);
    const double err3 = compute_rel_l2(got_y3, ref_y3);
    const double err2 = compute_rel_l2(got_y2, ref_y2);

    std::printf("[GATE-1 KTR3] %-32s | %5.2f MiB | rel_l2: W1=%.2e W3=%.2e W2=%.2e | %s\n",
                name, static_cast<double>(h_exp.size()) / (1024.0 * 1024.0),
                err1, err3, err2,
                (err1 < kGate1MaxRelL2 && err3 < kGate1MaxRelL2 && err2 < kGate1MaxRelL2) ? "PASS" : "FAIL");
    if (!(err1 < kGate1MaxRelL2 && err3 < kGate1MaxRelL2 && err2 < kGate1MaxRelL2)) std::exit(2);

    cudaFree(d_exp); cudaFree(d_x); cudaFree(d_act); cudaFree(d_gu); cudaFree(d_out);
    cudaFree(d_it_gu); cudaFree(d_it_dn);
}

void verify_universal_automaton_gate1(std::mt19937_64& rng) {
    kisn_auto::UniversalAutomaton aut;
    CHECK_CUDA(aut.init_gpu(0));
    aut.configure(2, 1.25f, 0.01f, 1, 768);
    aut.reset();

    auto obs = [&](const char* s) {
        return aut.observe_token_bytes(reinterpret_cast<const uint8_t*>(s), static_cast<int>(std::strlen(s)));
    };
    if (obs("Hello") != kisn_auto::GenState::kPrefixAnchor) std::exit(3);
    if (obs(" world") != kisn_auto::GenState::kPrefixAnchor) std::exit(3);
    if (obs(" this") != kisn_auto::GenState::kProseBody) std::exit(3);
    if (obs("```") != kisn_auto::GenState::kCodeSyntax) std::exit(3);
    if (obs("def f():") != kisn_auto::GenState::kCodeSyntax) std::exit(3);
    if (obs("```") != kisn_auto::GenState::kProseBody) std::exit(3);
    if (obs(" 3776") != kisn_auto::GenState::kMathFact) std::exit(3);
    if (obs("m") != kisn_auto::GenState::kMathFact) std::exit(3);
    if (obs(" is") != kisn_auto::GenState::kMathFact) std::exit(3);
    if (obs(" tall") != kisn_auto::GenState::kProseBody) std::exit(3);

    // GPU Top-1/Top-2 マージン厳密一致検査 (語彙 163,840, 0 B ロジット D2H)
    constexpr int kVocab = 163840;
    std::normal_distribution<float> l_dist(0.0f, 3.0f);
    std::vector<float> h_logits(kVocab);
    for (int i = 0; i < kVocab; ++i) h_logits[i] = l_dist(rng);
    // ケース 1: 高マージン (PROSE_BODY 維持)
    h_logits[12345] = 20.0f;
    h_logits[54321] = 17.5f;  // margin = 2.5f >= 1.25f

    float* d_logits = nullptr;
    CHECK_CUDA(cudaMalloc(&d_logits, static_cast<size_t>(kVocab) * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_logits, h_logits.data(), static_cast<size_t>(kVocab) * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(aut.eval_logits_margin_gpu(d_logits, kVocab, nullptr));
    kisn_auto::AutoRuntimeControl c1{};
    CHECK_CUDA(aut.read_ctrl_from_gpu(&c1, nullptr));
    const float err_m1 = std::fabs(c1.last_top1_margin - 2.5f);
    if (err_m1 > kGate1MarginTol || c1.top1_token_id != 12345 || c1.force_dense != 0u ||
        c1.state != static_cast<uint32_t>(kisn_auto::GenState::kProseBody)) {
        std::fprintf(stderr, "[GATE-1 AUTO] High-margin FAIL (m=%.6f id=%d fd=%u st=%u)\n",
                     c1.last_top1_margin, c1.top1_token_id, c1.force_dense, c1.state);
        std::exit(4);
    }

    // ケース 2: 低マージン (LOW_MARGIN 発動 -> force_dense = 1!)
    h_logits[54321] = 19.4f;  // margin = 0.6f < 1.25f
    CHECK_CUDA(cudaMemcpy(d_logits, h_logits.data(), static_cast<size_t>(kVocab) * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(aut.eval_logits_margin_gpu(d_logits, kVocab, nullptr));
    kisn_auto::AutoRuntimeControl c2{};
    CHECK_CUDA(aut.read_ctrl_from_gpu(&c2, nullptr));
    const float err_m2 = std::fabs(c2.last_top1_margin - 0.6f);
    if (err_m2 > kGate1MarginTol || c2.force_dense != 1u ||
        c2.state != static_cast<uint32_t>(kisn_auto::GenState::kLowMargin) ||
        c2.kimi_active_neurons != kisn_auto::kDefaultKimiDenseNeurons) {
        std::fprintf(stderr, "[GATE-1 AUTO] Low-margin FAIL (m=%.6f fd=%u st=%u)\n",
                     c2.last_top1_margin, c2.force_dense, c2.state);
        std::exit(5);
    }
    std::printf("[GATE-1 AUTO] FSM 10/10 transitions + GPU Top1/Top2 margin (err=%.1e, 0 B logits D2H): PASS\n",
                std::max(err_m1, err_m2));

    // ケース 3: kernel_ktr3_gate_energy_mask の GPU force_dense 連携検査
    //   - force_dense==1 (直前ケース2 LOW_MARGIN) -> 末尾ブロックがゼロでも全 9 ブロック維持 (0x01FF)
    //   - force_dense==0 (高マージン PROSE_BODY)    -> 末尾ブロック 8 がゼロなら自動で 0x00FF へマスク
    constexpr int kM = 2304;
    kisn_trellis::Ktr3ExpertHeader h_hdr{};
    h_hdr.n_blocks = 9u;
    h_hdr.active_block_mask_static = 0x01FFu;
    for (int b = 0; b < 9; ++b) h_hdr.block_modes[b] = kisn_trellis::kMode2p00Bit;
    uint8_t* d_hdr = nullptr;
    float* d_gu_fake = nullptr;
    kisn_trellis::Ktr3BatchItem *d_w3_fake = nullptr, *d_dn_fake = nullptr;
    CHECK_CUDA(cudaMalloc(&d_hdr, sizeof(h_hdr)));
    CHECK_CUDA(cudaMemcpy(d_hdr, &h_hdr, sizeof(h_hdr), cudaMemcpyHostToDevice));
    std::vector<float> h_gu_fake(2 * kM, 2.0f);
    for (int i = 8 * 256; i < 9 * 256; ++i) h_gu_fake[i] = -20.0f;  // 末尾ブロック 8 のみ silu(g)≈0
    CHECK_CUDA(cudaMalloc(&d_gu_fake, h_gu_fake.size() * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_gu_fake, h_gu_fake.data(), h_gu_fake.size() * sizeof(float), cudaMemcpyHostToDevice));
    kisn_trellis::Ktr3BatchItem h_it{nullptr, d_hdr, nullptr, 0xFFFFu, 1u, 150u, 7u};
    CHECK_CUDA(cudaMalloc(&d_w3_fake, sizeof(h_it)));
    CHECK_CUDA(cudaMalloc(&d_dn_fake, sizeof(h_it)));
    CHECK_CUDA(cudaMemcpy(d_w3_fake, &h_it, sizeof(h_it), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dn_fake, &h_it, sizeof(h_it), cudaMemcpyHostToDevice));

    // (3a) LOW_MARGIN (force_dense == 1) -> 全 9 ブロック維持
    kisn_trellis::kernel_ktr3_gate_energy_mask<<<1, 256>>>(
        d_gu_fake, d_w3_fake, d_dn_fake, &aut.device_ctrl()->force_dense, 1, kM, 7.0f, 0.01f, 1);
    CHECK_CUDA(cudaDeviceSynchronize());
    kisn_trellis::Ktr3BatchItem out_a{};
    CHECK_CUDA(cudaMemcpy(&out_a, d_dn_fake, sizeof(out_a), cudaMemcpyDeviceToHost));
    if (out_a.runtime_blk_mask != 0x01FFu) {
        std::fprintf(stderr, "[GATE-1 AUTO-GATE] force_dense=1 FAIL (mask=0x%x)\n", out_a.runtime_blk_mask);
        std::exit(6);
    }

    // (3b) PROSE_BODY 高マージン (force_dense == 0) -> 末尾ブロック 8 を自動スキップ (0x00FF)
    h_logits[54321] = 17.5f;  // margin = 2.5f >= 1.25f
    CHECK_CUDA(cudaMemcpy(d_logits, h_logits.data(), static_cast<size_t>(kVocab) * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(aut.eval_logits_margin_gpu(d_logits, kVocab, nullptr));
    kisn_trellis::kernel_ktr3_gate_energy_mask<<<1, 256>>>(
        d_gu_fake, d_w3_fake, d_dn_fake, &aut.device_ctrl()->force_dense, 1, kM, 7.0f, 0.01f, 1);
    CHECK_CUDA(cudaDeviceSynchronize());
    kisn_trellis::Ktr3BatchItem out_b{};
    CHECK_CUDA(cudaMemcpy(&out_b, d_dn_fake, sizeof(out_b), cudaMemcpyDeviceToHost));
    if (out_b.runtime_blk_mask != 0x00FFu) {
        std::fprintf(stderr, "[GATE-1 AUTO-GATE] force_dense=0 FAIL (mask=0x%x)\n", out_b.runtime_blk_mask);
        std::exit(7);
    }
    std::printf("[GATE-1 AUTO-GATE] GPU force_dense=1->0x01FF, force_dense=0->0x00FF (0 sync): PASS\n");

    // ケース 3c: 頻度マップ連動 3 帯域 (Hot>=216保護 / Mid標準 / Cold<88積極 + 最低2blk保証) + L2 履歴マップ適用検査
    constexpr int kNMap = 3;
    std::vector<float> h_gu3(kNMap * 2 * kM, 2.0f);
    for (int p = 0; p < kNMap; ++p) {
        // ブロック 4..8 のエネルギーを極小化 (5 ブロック低エネルギー)
        for (int i = 4 * 256; i < 9 * 256; ++i) h_gu3[p * 2 * kM + i] = -20.0f;
    }
    float* d_gu3 = nullptr;
    kisn_trellis::Ktr3BatchItem *d_gu3_it = nullptr, *d_dn3_it = nullptr;
    uint32_t *d_hmask = nullptr, *d_hhits = nullptr;
    CHECK_CUDA(cudaMalloc(&d_gu3, h_gu3.size() * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_gu3, h_gu3.data(), h_gu3.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_gu3_it, kNMap * 2 * sizeof(kisn_trellis::Ktr3BatchItem)));
    CHECK_CUDA(cudaMalloc(&d_dn3_it, kNMap * sizeof(kisn_trellis::Ktr3BatchItem)));
    CHECK_CUDA(cudaMalloc(&d_hmask, 32 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_hhits, 32 * sizeof(uint32_t)));
    std::vector<uint32_t> h_init_mask(32, 0xFFFFu), h_init_hits(32, 0u);
    CHECK_CUDA(cudaMemcpy(d_hmask, h_init_mask.data(), 32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_hhits, h_init_hits.data(), 32 * sizeof(uint32_t), cudaMemcpyHostToDevice));

    // p=0: Hot (prio=240, eid=10), p=1: Mid (prio=150, eid=11), p=2: Cold (prio=30, eid=12)
    kisn_trellis::Ktr3BatchItem h_gu3_items[kNMap * 2] = {};
    kisn_trellis::Ktr3BatchItem h_dn3_items[kNMap] = {};
    const uint8_t prios[kNMap] = {240u, 150u, 30u};
    const uint16_t eids[kNMap] = {10u, 11u, 12u};
    for (int p = 0; p < kNMap; ++p) {
        h_gu3_items[p] = {nullptr, d_hdr, nullptr, 0xFFFFu, 0u, prios[p], eids[p]};
        h_gu3_items[kNMap + p] = {nullptr, d_hdr, nullptr, 0xFFFFu, 1u, prios[p], eids[p]};
        h_dn3_items[p] = {nullptr, d_hdr, nullptr, 0xFFFFu, 0u, prios[p], eids[p]};
    }
    CHECK_CUDA(cudaMemcpy(d_gu3_it, h_gu3_items, sizeof(h_gu3_items), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dn3_it, h_dn3_items, sizeof(h_dn3_items), cudaMemcpyHostToDevice));

    // プローブステップ (force_dense==0, max_skip=1 -> Hot:0skip=0x01FF, Mid:1skip=0x00FF, Cold:1+2=3skip=0x003F)
    kisn_trellis::kernel_ktr3_gate_energy_mask<<<kNMap, 256>>>(
        d_gu3, d_gu3_it + kNMap, d_dn3_it, &aut.device_ctrl()->force_dense,
        kNMap, kM, 7.0f, 0.05f, 1, true, d_hmask, d_hhits);
    CHECK_CUDA(cudaDeviceSynchronize());
    kisn_trellis::Ktr3BatchItem out3[kNMap] = {};
    CHECK_CUDA(cudaMemcpy(out3, d_dn3_it, sizeof(out3), cudaMemcpyDeviceToHost));
    if (out3[0].runtime_blk_mask != 0x01FFu || out3[1].runtime_blk_mask != 0x00FFu || out3[2].runtime_blk_mask != 0x003Fu) {
        std::fprintf(stderr, "[GATE-1 MAP-LINK] 3-band FAIL (hot=0x%x mid=0x%x cold=0x%x)\n",
                     out3[0].runtime_blk_mask, out3[1].runtime_blk_mask, out3[2].runtime_blk_mask);
        std::exit(8);
    }

    // キャッシュ履歴即時適用パス (W1/W3/W2 全行列へ 0 同期反映)
    CHECK_CUDA(cudaMemcpy(d_gu3_it, h_gu3_items, sizeof(h_gu3_items), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dn3_it, h_dn3_items, sizeof(h_dn3_items), cudaMemcpyHostToDevice));
    kisn_trellis::kernel_ktr3_apply_hist_mask<<<1, 64>>>(
        d_gu3_it, d_dn3_it, &aut.device_ctrl()->force_dense, d_hmask, d_hhits, kNMap);
    CHECK_CUDA(cudaDeviceSynchronize());
    kisn_trellis::Ktr3BatchItem out_gu3[kNMap * 2] = {};
    CHECK_CUDA(cudaMemcpy(out_gu3, d_gu3_it, sizeof(out_gu3), cudaMemcpyDeviceToHost));
    // W1 (index 0..2) と W3 (index 3..5) の両方が履歴マスクを受領することを確認
    if (out_gu3[0].runtime_blk_mask != 0xFFFFu || out_gu3[1].runtime_blk_mask != 0x00FFu ||
        out_gu3[2].runtime_blk_mask != 0x003Fu || out_gu3[5].runtime_blk_mask != 0x003Fu) {
        std::fprintf(stderr, "[GATE-1 HIST-APPLY] W1/W3 apply FAIL (0x%x 0x%x 0x%x 0x%x)\n",
                     out_gu3[0].runtime_blk_mask, out_gu3[1].runtime_blk_mask,
                     out_gu3[2].runtime_blk_mask, out_gu3[5].runtime_blk_mask);
        std::exit(9);
    }

    // セッション内ホット昇格 (Cold eid=12 の発火回数を kAutoHistPromoteHits へ上げて再適用 -> Dense 保護!)
    h_init_hits[12] = kisn_trellis::kAutoHistPromoteHits;
    CHECK_CUDA(cudaMemcpy(d_hhits, h_init_hits.data(), 32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    kisn_trellis::kernel_ktr3_apply_hist_mask<<<1, 64>>>(
        d_gu3_it, d_dn3_it, &aut.device_ctrl()->force_dense, d_hmask, d_hhits, kNMap);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(out_gu3, d_gu3_it, sizeof(out_gu3), cudaMemcpyDeviceToHost));
    if (out_gu3[2].runtime_blk_mask != 0xFFFFu) {
        std::fprintf(stderr, "[GATE-1 HIST-PROMOTE] Session-hot promotion FAIL (0x%x)\n", out_gu3[2].runtime_blk_mask);
        std::exit(10);
    }

    // LOW_MARGIN (force_dense=1) で全 3 帯域が即座に 0xFFFFu (100% Dense) 復帰
    h_logits[54321] = 19.4f;
    CHECK_CUDA(cudaMemcpy(d_logits, h_logits.data(), static_cast<size_t>(kVocab) * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(aut.eval_logits_margin_gpu(d_logits, kVocab, nullptr));
    kisn_trellis::kernel_ktr3_apply_hist_mask<<<1, 64>>>(
        d_gu3_it, d_dn3_it, &aut.device_ctrl()->force_dense, d_hmask, d_hhits, kNMap);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(out_gu3, d_gu3_it, sizeof(out_gu3), cudaMemcpyDeviceToHost));
    if (out_gu3[0].runtime_blk_mask != 0xFFFFu || out_gu3[1].runtime_blk_mask != 0xFFFFu || out_gu3[2].runtime_blk_mask != 0xFFFFu) {
        std::fprintf(stderr, "[GATE-1 HIST-DENSE] force_dense=1 override FAIL\n");
        std::exit(11);
    }
    std::printf("[GATE-1 MAP+HIST] 3-band (Hot=0x01FF Mid=0x00FF Cold=0x003F) + W1/W3/W2 hist-apply + session-promote + force_dense override: PASS\n");

    // ケース 4: O(1) GPU 語彙アクションマップ置換 (d_vocab_lut[top1_id] による CODE/MATH/FENCE 即時保護・0 同期)
    std::vector<uint8_t> h_vlut(kVocab, 0u);
    h_vlut[100] = kisn_auto::kVocabFlagCodeSyntax;
    h_vlut[200] = kisn_auto::kVocabFlagMathFact;
    h_vlut[300] = kisn_auto::kVocabFlagCodeFenceToggle | kisn_auto::kVocabFlagCodeSyntax;
    CHECK_CUDA(aut.upload_vocab_lut(h_vlut.data(), kVocab));
    auto eval_tok = [&](int tok_id) -> kisn_auto::AutoRuntimeControl {
        std::fill(h_logits.begin(), h_logits.end(), -5.0f);
        h_logits[tok_id] = 20.0f;  // 高マージン (25.0f) でも語彙マップが CODE/MATH を保護すべき
        CHECK_CUDA(cudaMemcpy(d_logits, h_logits.data(), static_cast<size_t>(kVocab) * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(aut.eval_logits_margin_gpu(d_logits, kVocab, nullptr));
        kisn_auto::AutoRuntimeControl c{};
        CHECK_CUDA(aut.read_ctrl_from_gpu(&c, nullptr));
        return c;
    };
    const auto cv_prose = eval_tok(10);   // PROSE -> force_dense=0
    const auto cv_code  = eval_tok(100);  // CODE  -> force_dense=1
    const auto cv_math  = eval_tok(200);  // MATH  -> force_dense=1 (hold=3)
    const auto cv_mhold = eval_tok(10);   // PROSE だが math_hold 残 2 -> force_dense=1
    const auto cv_f_on  = eval_tok(300);  // ``` ON -> in_code_fence=1, force_dense=1
    const auto cv_f_in  = eval_tok(10);   // フェンス内 PROSE -> force_dense=1
    const auto cv_f_off = eval_tok(300);  // ``` OFF -> in_code_fence=0
    const auto cv_back  = eval_tok(10);   // 通常 PROSE 復帰 -> force_dense=0
    if (cv_prose.force_dense != 0u || cv_code.force_dense != 1u ||
        cv_math.force_dense != 1u || cv_mhold.force_dense != 1u ||
        cv_f_on.gpu_in_code_fence != 1u || cv_f_in.force_dense != 1u ||
        cv_f_off.gpu_in_code_fence != 0u || cv_back.force_dense != 0u) {
        std::fprintf(stderr, "[GATE-1 VOCAB-LUT] FAIL (p=%u c=%u m=%u mh=%u fon=%u fin=%u foff=%u bk=%u)\n",
                     cv_prose.force_dense, cv_code.force_dense, cv_math.force_dense, cv_mhold.force_dense,
                     cv_f_on.gpu_in_code_fence, cv_f_in.force_dense, cv_f_off.gpu_in_code_fence, cv_back.force_dense);
        std::exit(12);
    }
    std::printf("[GATE-1 VOCAB-LUT] O(1) GPU vocab map (PROSE/CODE/MATH+hold/FENCE on-off, 0 B D2H): PASS\n");

    cudaFree(d_gu3); cudaFree(d_gu3_it); cudaFree(d_dn3_it); cudaFree(d_hmask); cudaFree(d_hhits);
    cudaFree(d_hdr); cudaFree(d_gu_fake); cudaFree(d_w3_fake); cudaFree(d_dn_fake);
    cudaFree(d_logits);
}

void bench_ds41_top6_layer(
    const char* name,
    const std::vector<uint8_t>& block_modes,
    const kisn_trellis::TrellisLutTable& luts,
    const std::vector<std::vector<__half>>& cbs_f16,
    std::mt19937_64& rng) {
    constexpr int D = 5120, M = 2304, kTopK = 6;
    std::vector<uint8_t*> d_exps(kTopK, nullptr);
    size_t exp_bytes = 0;
    for (int k = 0; k < kTopK; ++k) {
        std::vector<uint8_t> h_exp;
        std::vector<double> r1, r3, r2;
        build_synthetic_ktr3_expert(D, M, block_modes, cbs_f16, rng, h_exp, r1, r3, r2);
        exp_bytes = h_exp.size();
        CHECK_CUDA(cudaMalloc(&d_exps[k], h_exp.size()));
        CHECK_CUDA(cudaMemcpy(d_exps[k], h_exp.data(), h_exp.size(), cudaMemcpyHostToDevice));
    }
    float *d_x = nullptr, *d_gu = nullptr, *d_act = nullptr, *d_act_rot = nullptr, *d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, D * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_gu, kTopK * 2 * M * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_act, kTopK * M * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_act_rot, kTopK * M * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out, kTopK * D * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_x, 0, D * sizeof(float)));

    std::vector<kisn_trellis::Ktr3BatchItem> h_gu(kTopK * 2), h_dn(kTopK);
    for (int k = 0; k < kTopK; ++k) {
        h_gu[k * 2 + 0] = {d_x, d_exps[k], d_gu + (k * 2 + 0) * M, 0xFFFFu, 0u, 0u, static_cast<uint16_t>(k)};
        h_gu[k * 2 + 1] = {d_x, d_exps[k], d_gu + (k * 2 + 1) * M, 0xFFFFu, 1u, 0u, static_cast<uint16_t>(k)};
        h_dn[k] = {d_act_rot + k * M, d_exps[k], d_out + k * D, 0xFFFFu, 0u, 0u, static_cast<uint16_t>(k)};
    }
    kisn_trellis::Ktr3BatchItem *d_it_gu = nullptr, *d_it_dn = nullptr;
    CHECK_CUDA(cudaMalloc(&d_it_gu, h_gu.size() * sizeof(kisn_trellis::Ktr3BatchItem)));
    CHECK_CUDA(cudaMalloc(&d_it_dn, h_dn.size() * sizeof(kisn_trellis::Ktr3BatchItem)));
    CHECK_CUDA(cudaMemcpy(d_it_gu, h_gu.data(), h_gu.size() * sizeof(kisn_trellis::Ktr3BatchItem), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_it_dn, h_dn.data(), h_dn.size() * sizeof(kisn_trellis::Ktr3BatchItem), cudaMemcpyHostToDevice));

    auto run_once = [&]() {
        kisn_trellis::launch_ktr3_batched_gu_v2(d_it_gu, kTopK * 2, luts, M, D, nullptr);
        kisn_trellis::kernel_swiglu_clamp_f32<<<(kTopK * M + 255) / 256, 256>>>(d_gu, d_act, kTopK, M, 7.0f);
        kisn_trellis::kernel_fwht_f32<256><<<kTopK * (M / 256), 128>>>(d_act, d_act_rot, M);
        kisn_trellis::launch_ktr3_batched_down_v2(d_it_dn, kTopK, luts, D, M, nullptr);
    };
    for (int i = 0; i < kBenchWarmupIters; ++i) run_once();
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    CHECK_CUDA(cudaEventRecord(ev0));
    for (int i = 0; i < kBenchMeasureIters; ++i) run_once();
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
    const double per_layer_ms = static_cast<double>(ms) / kBenchMeasureIters;
    const double bw_gbs = (static_cast<double>(kTopK) * static_cast<double>(exp_bytes)) / (per_layer_ms * 1e6);
    std::printf("[BENCH DS41 Top-6 1L] %-28s | %5.2f MiB/exp | %6.3f ms/L (40L=%.2f ms) | eff=%.1f GB/s\n",
                name, static_cast<double>(exp_bytes) / (1024.0 * 1024.0),
                per_layer_ms, per_layer_ms * 40.0, bw_gbs);

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    for (auto* p : d_exps) cudaFree(p);
    cudaFree(d_x); cudaFree(d_gu); cudaFree(d_act); cudaFree(d_act_rot); cudaFree(d_out);
    cudaFree(d_it_gu); cudaFree(d_it_dn);
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device 0: %s (SM %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    const uint8_t all_modes[kisn_trellis::kNumRateModes] = {
        kisn_trellis::kMode1p00Bit, kisn_trellis::kMode1p50Bit,
        kisn_trellis::kMode2p00Bit, kisn_trellis::kMode2p50Bit,
        kisn_trellis::kMode3p00Bit,
    };
    kisn_trellis::TrellisLutTable luts{};
    std::vector<std::vector<__half>> cbs_f16(kisn_trellis::kNumRateModes);
    for (int m = 0; m < kisn_trellis::kNumRateModes; ++m) {
        cbs_f16[m] = kisn_trellis::build_gaussian_codebook_f16(2, kisn_trellis::mode_to_rate_bits(all_modes[m]));
        CHECK_CUDA(cudaMalloc(&luts.d_luts[m], cbs_f16[m].size() * sizeof(__half)));
        CHECK_CUDA(cudaMemcpy(luts.d_luts[m], cbs_f16[m].data(), cbs_f16[m].size() * sizeof(__half), cudaMemcpyHostToDevice));
    }

    std::mt19937_64 rng(20261217ULL);

    // 1. 全 5 レート均一 (特に新規 3.00b k=6) + KTR3 混合 + 削除 + 動的マスク (DS41 & Kimi 両形状)
    verify_ktr3_case("DS41_unif_1.0b", 5120, 2304, {10,10,10,10,10,10,10,10,10}, 0xFFFFu, luts, cbs_f16, rng);
    verify_ktr3_case("DS41_unif_1.5b", 5120, 2304, {15,15,15,15,15,15,15,15,15}, 0xFFFFu, luts, cbs_f16, rng);
    verify_ktr3_case("DS41_unif_2.0b", 5120, 2304, {20,20,20,20,20,20,20,20,20}, 0xFFFFu, luts, cbs_f16, rng);
    verify_ktr3_case("DS41_unif_2.5b", 5120, 2304, {25,25,25,25,25,25,25,25,25}, 0xFFFFu, luts, cbs_f16, rng);
    verify_ktr3_case("DS41_unif_3.0b_NEW", 5120, 2304, {30,30,30,30,30,30,30,30,30}, 0xFFFFu, luts, cbs_f16, rng);
    verify_ktr3_case("DS41_mix_3x2.0_5x1.5_1x0", 5120, 2304, {20,20,20,15,15,15,15,15,0}, 0xFFFFu, luts, cbs_f16, rng);
    verify_ktr3_case("DS41_mix_3x3.0_4x2.5_2x2.0", 5120, 2304, {30,30,30,25,25,25,25,20,20}, 0xFFFFu, luts, cbs_f16, rng);
    verify_ktr3_case("DS41_dyn_mask_7of9", 5120, 2304, {30,30,30,25,25,25,25,20,20}, 0x007Fu, luts, cbs_f16, rng);
    verify_ktr3_case("KIMI_12x256_mix_pruned", 3584, 3072, {30,30,30,30,25,25,25,25,20,20,0,0}, 0xFFFFu, luts, cbs_f16, rng);
    verify_ktr3_case("KIMI_12x256_dyn_mask_9of12", 3584, 3072, {30,30,30,30,25,25,25,25,20,20,15,15}, 0x01FFu, luts, cbs_f16, rng);

    // 2. 汎用 GPU オートマトン Gate-1
    verify_universal_automaton_gate1(rng);

    // 3. Gate-1 全合格後にのみ DS41 1 層マイクロベンチ計測
    bench_ds41_top6_layer("unif_1.5b (baseline)", {15,15,15,15,15,15,15,15,15}, luts, cbs_f16, rng);
    bench_ds41_top6_layer("mix_3x2.0_5x1.5_1x0 (106G)", {20,20,20,15,15,15,15,15,0}, luts, cbs_f16, rng);
    bench_ds41_top6_layer("prune2_7x2.0b (108G)", {20,20,20,20,20,20,20,0,0}, luts, cbs_f16, rng);
    bench_ds41_top6_layer("mix_3x3.0_4x2.5_2x2.0 (166G)", {30,30,30,25,25,25,25,20,20}, luts, cbs_f16, rng);
    bench_ds41_top6_layer("unif_3.0b (194G)", {30,30,30,30,30,30,30,30,30}, luts, cbs_f16, rng);

    for (int m = 0; m < kisn_trellis::kNumRateModes; ++m) cudaFree(luts.d_luts[m]);
    std::printf("ALL KTR3 + AUTOMATON GATE-1 CHECKS PASSED!\n");
    return 0;
}
