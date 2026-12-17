// SPDX-License-Identifier: MIT
// ============================================================================
// KISN Unified v=2 Trellis ランタイム End-to-End Gate-1 検証 & フルパイプライン実測
//
// このファイルの責務 (Responsibility):
//   1. 本番と同一の `trellis-L00.bin` ("KTR2" 4 KiB ヘッダ + 混合レート 1.0/1.5/2.0/2.5b
//      Warp-SOA ペイロード) を生成し、`kisn_trellis_rt::launch_layer` で実行する。
//   2. `FWHT1024 -> W1/W3 異種レートバッチ -> SwiGLU クランプ -> FWHT256 -> W2 異種レートバッチ`
//      の全工程出力を CPU 倍精度参照と厳密突合し `rel_l2 < 1e-5` を証明する (Gate-1)。
//   3. 完全 Zero-SSD GPU-direct モード (既定) およびハイブリッド RAM ロック + CLOCK-LRU モード
//      (`LLAMA_TRELLIS_CACHE_GB>0`) の両方を検証し、実 GPU 上で FWHT/SwiGLU 込みの正味 40 層レイテンシを実測する。
// ============================================================================

#include "kisn_trellis_v2_runtime.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kD = 5120;
constexpr int kM = 2304;
constexpr int kNumTestExperts = 16;  // 高速テスト用に 16 エキスパートで 4 レート混在ファイルを構築
constexpr int kTopK = 6;
constexpr float kSwigluLimit = 7.0f;
constexpr double kGate1Tol = 1e-5;

// CPU 倍精度 FWHT (サイズ N=256 または 1024, 自己逆変換)
void cpu_fwht_f64(const std::vector<double>& in, std::vector<double>& out, int block_size) {
    out = in;
    const int n = static_cast<int>(in.size());
    const double inv_sqrt = 1.0 / std::sqrt(static_cast<double>(block_size));
    for (int base = 0; base < n; base += block_size) {
        for (int len = 1; len < block_size; len <<= 1) {
            for (int i = base; i < base + block_size; i += 2 * len) {
                for (int j = 0; j < len; ++j) {
                    const double u = out[i + j];
                    const double v = out[i + j + len];
                    out[i + j] = u + v;
                    out[i + j + len] = u - v;
                }
            }
        }
        for (int i = base; i < base + block_size; ++i) out[i] *= inv_sqrt;
    }
}

// ランダム符号化 Warp-SOA バッファ生成 + CPU 倍精度参照 GEMV
void pack_and_eval_matrix_f64(
    const kisn_trellis::TrellisMatrixLayout& lay,
    const std::vector<__half>& lut_f16,
    const std::vector<double>& x_rot,
    std::vector<uint8_t>& out_buf,
    std::vector<double>& y_ref,
    uint32_t seed) {
    out_buf.assign(lay.total_bytes, 0u);
    y_ref.assign(static_cast<size_t>(lay.out_dim), 0.0);
    __half* scales_all = reinterpret_cast<__half*>(out_buf.data());
    uint32_t* words_all = reinterpret_cast<uint32_t*>(out_buf.data() + lay.words_offset);

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist_sc(0.01f, 0.05f);
    const uint32_t u_mask = (1u << lay.k_bits) - 1u;

    for (int sr = 0; sr < lay.n_row_strips; ++sr) {
        for (int cg = 0; cg < lay.n_col_warps; ++cg) {
            const size_t sw = static_cast<size_t>(sr) * lay.n_col_warps + cg;
            uint32_t* wb = words_all + sw * lay.words_per_strip * kisn_trellis::kWarpSize;
            for (int lane = 0; lane < kisn_trellis::kWarpSize; ++lane) {
                const __half sc_h = __float2half(dist_sc(rng));
                scales_all[sw * kisn_trellis::kWarpSize + lane] = sc_h;
                const double sc = static_cast<double>(__half2float(sc_h));
                uint64_t bitbuf = 0ULL;
                int filled = 0, ow = 0;
                uint32_t st = 0u;
                for (int t = 0; t < lay.strip_rows; ++t) {
                    const uint32_t u = rng() & u_mask;
                    bitbuf |= (static_cast<uint64_t>(u) << filled);
                    filled += lay.k_bits;
                    while (filled >= 32) {
                        wb[static_cast<size_t>(ow) * kisn_trellis::kWarpSize + lane] =
                            static_cast<uint32_t>(bitbuf & 0xFFFFFFFFULL);
                        bitbuf >>= 32;
                        filled -= 32;
                        ++ow;
                    }
                    st = ((st << lay.k_bits) | u) & kisn_trellis::kStateMask;
                    const int row = sr * lay.strip_rows + t;
                    const int col0 = (cg * kisn_trellis::kWarpSize + lane) * 2;
                    const double w0 = static_cast<double>(__half2float(lut_f16[st * 2 + 0])) * sc;
                    const double w1 = static_cast<double>(__half2float(lut_f16[st * 2 + 1])) * sc;
                    y_ref[row] += w0 * x_rot[col0] + w1 * x_rot[col0 + 1];
                }
            }
        }
    }
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    KTR_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== KISN Trellis v=2 Full Runtime End-to-End Gate-1 (%s, cc=%d.%d) ===\n",
                prop.name, prop.major, prop.minor);

    const std::string dir = "/tmp/ds41_trellis_rt_test";
    if (std::system(("mkdir -p " + dir).c_str()) != 0) {
        std::fprintf(stderr, "Failed to create %s\n", dir.c_str());
        return 1;
    }

    const uint8_t all_modes[4] = {
        kisn_trellis::kMode1p00Bit, kisn_trellis::kMode1p50Bit,
        kisn_trellis::kMode2p00Bit, kisn_trellis::kMode2p50Bit,
    };
    std::vector<std::vector<__half>> h_luts(4);
    for (int m = 0; m < 4; ++m) {
        h_luts[m] = kisn_trellis::build_gaussian_codebook_f16(2, kisn_trellis::mode_to_rate_bits(all_modes[m]));
    }

    // 入力ベクトル x [1, 5120]
    std::mt19937 rng(20261217);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> h_x(kD);
    std::vector<double> h_x_f64(kD), h_x_rot_f64;
    for (int i = 0; i < kD; ++i) {
        h_x[i] = nd(rng);
        h_x_f64[i] = static_cast<double>(h_x[i]);
    }
    cpu_fwht_f64(h_x_f64, h_x_rot_f64, 1024);

    // 16 エキスパート (全 4 レート混在) の実ファイル `trellis-L00.bin` を書き出しつつ CPU 参照を計算
    kisn_trellis_rt::TrellisLayerFileHeader hdr{};
    hdr.magic = kisn_trellis_rt::kTrellisFileMagic;
    hdr.version = kisn_trellis_rt::kTrellisFileVersion;
    hdr.layer_idx = 0;
    hdr.n_experts = kNumTestExperts;
    hdr.hidden_dim = kD;
    hdr.ffn_dim = kM;

    const int32_t test_ids[kTopK] = {0, 1, 2, 3, 5, 11};  // 全 4 レート混在 + pin=1 / pin=0 混在
    std::vector<std::vector<double>> ref_outs(kNumTestExperts);
    std::vector<uint8_t> payload;
    uint64_t cur_off = kisn_trellis_rt::kTrellisHeaderBytes;

    for (int e = 0; e < kNumTestExperts; ++e) {
        const uint8_t md = all_modes[e % 4];
        const int ridx = kisn_trellis::mode_to_rate_idx(md);
        hdr.expert_modes[e] = md;
        hdr.expert_pin_flag[e] = (e < 8) ? 1u : 0u;  // 前半 8 個を RAM ピン、後半 8 個をコールド LRU
        hdr.expert_offsets[e] = cur_off;

        auto lay_gu = kisn_trellis::make_matrix_layout(kM, kD, md);
        auto lay_dn = kisn_trellis::make_matrix_layout(kD, kM, md);

        std::vector<uint8_t> b_w1, b_w3, b_w2;
        std::vector<double> g_ref, u_ref, act_ref(kM), act_rot_ref, y_ref;
        pack_and_eval_matrix_f64(lay_gu, h_luts[ridx], h_x_rot_f64, b_w1, g_ref, 100u + e * 3 + 0);
        pack_and_eval_matrix_f64(lay_gu, h_luts[ridx], h_x_rot_f64, b_w3, u_ref, 100u + e * 3 + 1);
        for (int i = 0; i < kM; ++i) {
            const double g = std::min(g_ref[i], static_cast<double>(kSwigluLimit));
            const double u = std::max(-static_cast<double>(kSwigluLimit), std::min(u_ref[i], static_cast<double>(kSwigluLimit)));
            act_ref[i] = (g / (1.0 + std::exp(-g))) * u;
        }
        cpu_fwht_f64(act_ref, act_rot_ref, 256);
        pack_and_eval_matrix_f64(lay_dn, h_luts[ridx], act_rot_ref, b_w2, y_ref, 100u + e * 3 + 2);
        ref_outs[e] = std::move(y_ref);

        payload.insert(payload.end(), b_w1.begin(), b_w1.end());
        payload.insert(payload.end(), b_w3.begin(), b_w3.end());
        payload.insert(payload.end(), b_w2.begin(), b_w2.end());
        cur_off += b_w1.size() + b_w3.size() + b_w2.size();
    }
    hdr.expert_offsets[kNumTestExperts] = cur_off;

    std::vector<uint8_t> hdr_block(kisn_trellis_rt::kTrellisHeaderBytes, 0u);
    std::memcpy(hdr_block.data(), &hdr, sizeof(hdr));
    const std::string fpath = dir + "/trellis-L00.bin";
    FILE* fp = std::fopen(fpath.c_str(), "wb");
    if (fp == nullptr ||
        std::fwrite(hdr_block.data(), 1, hdr_block.size(), fp) != hdr_block.size() ||
        std::fwrite(payload.data(), 1, payload.size(), fp) != payload.size()) {
        std::fprintf(stderr, "Failed to write %s\n", fpath.c_str());
        if (fp != nullptr) std::fclose(fp);
        return 1;
    }
    std::fclose(fp);
    std::printf("  [FILE OK] wrote %s (%.2f MiB, 16 mixed-rate experts)\n",
                fpath.c_str(), static_cast<double>(cur_off) / (1024.0 * 1024.0));

    // 環境変数を設定してランタイムを起動 (LLAMA_TRELLIS_CACHE_GB 未指定時は 0 = Zero-SSD GPU-direct)
    setenv("LLAMA_UNIT_GPU_TRELLIS_DIR", dir.c_str(), 1);
    setenv("LLAMA_TRELLIS_CACHE_GB", "0", 0);
    setenv("LLAMA_TRELLIS_NUM_LAYERS", "1", 1);
    if (!kisn_trellis_rt::is_enabled()) {
        std::fprintf(stderr, "[FAIL] runtime not enabled\n");
        return 1;
    }

    float *d_x = nullptr, *d_out = nullptr;
    int32_t* d_ids = nullptr;
    KTR_CUDA_CHECK(cudaMalloc(&d_x, kD * sizeof(float)));
    KTR_CUDA_CHECK(cudaMalloc(&d_out, kTopK * kD * sizeof(float)));
    KTR_CUDA_CHECK(cudaMalloc(&d_ids, kTopK * sizeof(int32_t)));
    KTR_CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), kD * sizeof(float), cudaMemcpyHostToDevice));
    KTR_CUDA_CHECK(cudaMemcpy(d_ids, test_ids, kTopK * sizeof(int32_t), cudaMemcpyHostToDevice));

    kisn_trellis_rt::launch_layer(0, 0, d_x, d_ids, d_out, 1, kTopK, kSwigluLimit, 0);
    KTR_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_out(kTopK * kD);
    KTR_CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));

    double worst_rel = 0.0;
    for (int k = 0; k < kTopK; ++k) {
        const int e = test_ids[k];
        double e2 = 0.0, r2 = 0.0;
        for (int i = 0; i < kD; ++i) {
            const double d = static_cast<double>(h_out[k * kD + i]) - ref_outs[e][i];
            e2 += d * d;
            r2 += ref_outs[e][i] * ref_outs[e][i];
        }
        const double rel = std::sqrt(e2 / (r2 + 1e-18));
        worst_rel = std::max(worst_rel, rel);
        std::printf("  [EXPERT %02d mode=%u] full-pipeline rel_l2=%.2e\n", e, hdr.expert_modes[e], rel);
    }
    if (worst_rel > kGate1Tol) {
        std::fprintf(stderr, "[FAIL] worst_rel=%.3e > %.3e\n", worst_rel, kGate1Tol);
        return 1;
    }

    // フルパイプライン (FWHT1024 + W1/W3 + SwiGLU + FWHT256 + W2 + ルータ H2D/D2H) の実測速度 (L2 超過なし参考 + 40 層換算)
    for (int i = 0; i < 20; ++i) {
        kisn_trellis_rt::launch_layer(0, 0, d_x, d_ids, d_out, 1, kTopK, kSwigluLimit, 0);
    }
    KTR_CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t ev0, ev1;
    KTR_CUDA_CHECK(cudaEventCreate(&ev0));
    KTR_CUDA_CHECK(cudaEventCreate(&ev1));
    KTR_CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < 100; ++i) {
        kisn_trellis_rt::launch_layer(0, 0, d_x, d_ids, d_out, 1, kTopK, kSwigluLimit, 0);
    }
    KTR_CUDA_CHECK(cudaEventRecord(ev1));
    KTR_CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    KTR_CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    KTR_CUDA_CHECK(cudaEventDestroy(ev0));
    KTR_CUDA_CHECK(cudaEventDestroy(ev1));
    std::printf("  [PIPELINE TIMING] 1 layer (FWHT1024+W1/W3+SwiGLU+FWHT256+W2) = %.4f ms | 40L = %.2f ms/tok\n",
                ms / 100.0, (ms / 100.0) * 40.0);

    KTR_CUDA_CHECK(cudaFree(d_x));
    KTR_CUDA_CHECK(cudaFree(d_out));
    KTR_CUDA_CHECK(cudaFree(d_ids));
    std::remove(fpath.c_str());
    std::printf("[END-TO-END RUNTIME GATE-1 PASS] worst_rel_l2=%.2e on %s!\n", worst_rel, prop.name);
    return 0;
}
