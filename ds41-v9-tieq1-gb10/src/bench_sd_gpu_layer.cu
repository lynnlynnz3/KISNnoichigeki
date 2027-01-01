// ============================================================================
// bench_sd_gpu_layer.cu
//
// 責務 (Responsibility):
//   - Phase 1 Gate-1 数値一致検証（実 DS41 GGUF テンソル blk.0 [Q8_0] と
//     blk.2 [Q4_K] に対する CPU FP64 厳密参照との cos_sim / max_abs / 決定性検証）。
//   - 合格後にのみ、GB10 実機上での全 40 層 Dense + mHC + Router + GPU HitTable の
//     実効帯域・推定 40 層 `intra` 時間（tc=6）を計測する。
//
// ここでは扱わないこと (Out of Scope):
//   - Attention KV 状態管理や HTTP サーバ（Phase 2 / Phase 3 の責務）。
// ============================================================================
#include "sd_dense_kernels.cuh"
#include "sd_gguf.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

// CPU 厳密参照: Q4_K × Q8_1（FP64 累積）
double ref_dot_q4_k_q8_1(const uint8_t* w_row, const sd_gpu::BlockQ8_1* y_row, int K) {
    const int nb_k = K / 256;
    double acc = 0.0;
    for (int b = 0; b < nb_k; ++b) {
        const uint8_t* bp = w_row + b * 144;
        uint16_t db = 0, dmb = 0;
        std::memcpy(&db, bp, 2);
        std::memcpy(&dmb, bp + 2, 2);
        const double d    = static_cast<double>(__half2float(*reinterpret_cast<const half*>(&db)));
        const double dmin = static_cast<double>(__half2float(*reinterpret_cast<const half*>(&dmb)));
        const uint8_t* sc = bp + 4;
        const uint8_t* qs = bp + 16;
        for (int sb = 0; sb < 8; ++sb) {
            uint32_t s = 0, m = 0;
            if (sb < 4) { s = sc[sb] & 63u; m = sc[sb + 4] & 63u; }
            else {
                s = (sc[sb + 4] & 0x0Fu) | ((sc[sb - 4] >> 6) << 4);
                m = (sc[sb + 4] >> 4)    | ((sc[sb] >> 6) << 4);
            }
            const int chunk = sb >> 1;
            const int hi = sb & 1;
            const sd_gpu::BlockQ8_1& yb = y_row[b * 8 + sb];
            const float2 yds = __half22float2(yb.ds);
            int sumi = 0;
            for (int l = 0; l < 32; ++l) {
                const int q4 = hi ? ((qs[chunk * 32 + l] >> 4) & 0x0F) : (qs[chunk * 32 + l] & 0x0F);
                sumi += q4 * static_cast<int>(yb.qs[l]);
            }
            acc += (d * s) * static_cast<double>(yds.x) * static_cast<double>(sumi)
                 - (dmin * m) * static_cast<double>(yds.y);
        }
    }
    return acc;
}

// CPU 厳密参照: Q8_0 × Q8_1（FP64 累積）
double ref_dot_q8_0_q8_1(const uint8_t* w_row, const sd_gpu::BlockQ8_1* y_row, int K) {
    const int nb = K / 32;
    double acc = 0.0;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = w_row + b * 34;
        uint16_t db = 0;
        std::memcpy(&db, bp, 2);
        const double dw = static_cast<double>(__half2float(*reinterpret_cast<const half*>(&db)));
        const int8_t* wq = reinterpret_cast<const int8_t*>(bp + 2);
        const sd_gpu::BlockQ8_1& yb = y_row[b];
        const double dy = static_cast<double>(__low2float(yb.ds));
        int sumi = 0;
        for (int l = 0; l < 32; ++l) sumi += static_cast<int>(wq[l]) * static_cast<int>(yb.qs[l]);
        acc += dw * dy * static_cast<double>(sumi);
    }
    return acc;
}

// CPU 厳密参照: Q6_K × Q8_1（FP64 累積）
double ref_dot_q6_k_q8_1(const uint8_t* w_row, const sd_gpu::BlockQ8_1* y_row, int K) {
    const int nb_k = K / 256;
    double acc = 0.0;
    for (int b = 0; b < nb_k; ++b) {
        const uint8_t* bp = w_row + b * 210;
        uint16_t db = 0;
        std::memcpy(&db, bp + 208, 2);
        const double d = static_cast<double>(__half2float(*reinterpret_cast<const half*>(&db)));
        const int8_t* sc = reinterpret_cast<const int8_t*>(bp + 192);
        for (int sb = 0; sb < 16; ++sb) {
            const int h128 = sb >> 3;
            const int sub8 = sb & 7;
            const int quad = sub8 >> 1;
            const int l0   = (sub8 & 1) * 16;
            const uint8_t* ql = bp + h128 * 64 + ((quad & 1) ? 32 : 0) + l0;
            const uint8_t* qh = bp + 128 + h128 * 32 + l0;
            const int ql_sh = (quad >= 2) ? 4 : 0;
            const int qh_sh = quad * 2;
            const sd_gpu::BlockQ8_1& yb = y_row[b * 8 + (sb >> 1)];
            const double dy = static_cast<double>(__low2float(yb.ds));
            int sumi = 0;
            for (int l = 0; l < 16; ++l) {
                const int lo4 = (ql[l] >> ql_sh) & 0x0F;
                const int hi2 = (qh[l] >> qh_sh) & 0x03;
                const int q6  = (lo4 | (hi2 << 4)) - 32;
                sumi += q6 * static_cast<int>(yb.qs[(sb & 1) * 16 + l]);
            }
            acc += (d * static_cast<double>(sc[sb])) * dy * static_cast<double>(sumi);
        }
    }
    return acc;
}

bool check_parity(const char* label, const std::vector<float>& gpu_out,
                  const std::vector<double>& ref_out, int stride_n, int check_rows, int M) {
    double dot = 0.0, n1 = 0.0, n2 = 0.0, max_abs = 0.0;
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < check_rows; ++r) {
            const double gv = static_cast<double>(gpu_out[static_cast<size_t>(m) * stride_n + r]);
            const double rv = ref_out[static_cast<size_t>(m) * check_rows + r];
            dot += gv * rv;
            n1  += gv * gv;
            n2  += rv * rv;
            max_abs = std::fmax(max_abs, std::fabs(gv - rv));
        }
    }
    const double cos_sim = dot / (std::sqrt(n1) * std::sqrt(n2) + 1e-30);
    const bool ok = (cos_sim >= 0.999999);
    std::printf("[GATE-1] %-24s cos=%.9f  max_abs=%.3e  %s\n",
                label, cos_sim, max_abs, ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2 || std::strcmp(argv[1], "-h") == 0 || std::strcmp(argv[1], "--help") == 0) {
        std::fprintf(stderr, "Usage: %s <gguf_dir>\n", argv[0]);
        return (argc < 2) ? 2 : 0;
    }
    const std::string gguf_dir = argv[1];

    sd_gpu::GgufGpuStore store;
    if (!store.index_directory(gguf_dir)) return 1;
    const auto& cfg = store.config();
    std::printf("[INIT] Model=%s  L=%d  H=%d  E=%d  top_k=%d  ff=%d  vocab=%d\n",
                cfg.model_name.c_str(), cfg.n_layers, cfg.n_embd, cfg.n_experts,
                cfg.n_experts_used, cfg.n_ff_exp, cfg.n_vocab);

    // Phase 1 安全ロード: blk.0 (Q8_0) + blk.1 (Engram) + blk.2 (Q4_K) + output (Q6_K) だけ GPU に載せる (< 950 MiB!)
    // ※ ライブサーバが動いていても Swap=0 B を壊さない安全サイズ（max_layers_to_load=3、engram_embd/token_embd 除外）
    if (!store.load_dense_to_gpu({"_exps.", "engram_embd", "per_layer_token_embd", "token_embd", "engram_wkv", "engram_kv"}, /*max_layers_to_load=*/3)) {
        return 1;
    }
    std::printf("[INIT] Loaded %zu tensors (%.1f MiB) into 256B-aligned GPU arena\n",
                store.loaded_tensor_count(), static_cast<double>(store.total_gpu_bytes()) / (1024.0 * 1024.0));

    constexpr int kM = 6;  // DSpark 投機検証バッチ（tc=6）
    const int H = cfg.n_embd;
    const int max_k = 8192;
    const int max_n = cfg.n_vocab;

    float* d_x_hc = nullptr;
    float* d_x_norm = nullptr;
    float* d_dst = nullptr;
    float* d_dst2 = nullptr;
    float* d_pre = nullptr;
    float* d_post = nullptr;
    float* d_comb = nullptr;
    float* d_x_hc_out = nullptr;
    sd_gpu::BlockQ8_1* d_y = nullptr;
    int32_t* d_top_ids = nullptr;
    float* d_top_w = nullptr;
    int32_t* d_slot_table = nullptr;
    sd_gpu::GpuFusedExpertJob* d_hit_jobs = nullptr;
    sd_gpu::GpuMissDoorbell* m_doorbell = nullptr;

    cudaMalloc(&d_x_hc,     static_cast<size_t>(kM) * 4 * H * sizeof(float));
    cudaMalloc(&d_x_hc_out, static_cast<size_t>(kM) * 4 * H * sizeof(float));
    cudaMalloc(&d_x_norm,   static_cast<size_t>(kM) * max_k * sizeof(float));
    cudaMalloc(&d_dst,      static_cast<size_t>(kM) * max_n * sizeof(float));
    cudaMalloc(&d_dst2,     static_cast<size_t>(kM) * max_n * sizeof(float));
    cudaMalloc(&d_pre,      static_cast<size_t>(kM) * 4 * sizeof(float));
    cudaMalloc(&d_post,     static_cast<size_t>(kM) * 4 * sizeof(float));
    cudaMalloc(&d_comb,     static_cast<size_t>(kM) * 16 * sizeof(float));
    cudaMalloc(&d_y,        static_cast<size_t>(kM) * (max_k / 32) * sizeof(sd_gpu::BlockQ8_1));
    cudaMalloc(&d_top_ids,  static_cast<size_t>(kM) * cfg.n_experts_used * sizeof(int32_t));
    cudaMalloc(&d_top_w,    static_cast<size_t>(kM) * cfg.n_experts_used * sizeof(float));
    cudaMalloc(&d_slot_table, static_cast<size_t>(cfg.n_experts) * sizeof(int32_t));
    cudaMalloc(&d_hit_jobs, 64 * sizeof(sd_gpu::GpuFusedExpertJob));
    cudaMallocManaged(&m_doorbell, sizeof(sd_gpu::GpuMissDoorbell));

    // Deterministic synthetic activations
    std::vector<float> h_x(static_cast<size_t>(kM) * max_k);
    std::srand(12345);
    for (auto& v : h_x) v = 0.05f * (static_cast<float>(std::rand() % 2001 - 1000) / 1000.0f);
    cudaMemcpy(d_x_norm, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
    std::vector<float> h_xhc(static_cast<size_t>(kM) * 4 * H);
    for (auto& v : h_xhc) v = 0.05f * (static_cast<float>(std::rand() % 2001 - 1000) / 1000.0f);
    cudaMemcpy(d_x_hc, h_xhc.data(), h_xhc.size() * sizeof(float), cudaMemcpyHostToDevice);

    // Populate GPU hit table (simulate 98% hot residency)
    std::vector<int32_t> h_slots(cfg.n_experts, -1);
    for (int e = 0; e < cfg.n_experts; ++e) h_slots[e] = (e < 376) ? e : -1;
    cudaMemcpy(d_slot_table, h_slots.data(), h_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    bool all_ok = true;
    constexpr int kCheckRows = 256;

    // --- GATE-1 PARITY TESTS ON REAL DS41 GGUF WEIGHTS ---
    auto verify_weight = [&](const char* tensor_name, const char* label) {
        const auto* tv = store.find_gpu(tensor_name);
        if (!tv) { std::printf("[SKIP] missing %s\n", tensor_name); return; }
        const int K = static_cast<int>(tv->ne[0]);
        const int N = static_cast<int>(tv->ne[1]);
        sd_gpu::launch_quantize_q8_1(d_x_norm, d_y, kM, K, 0);
        sd_gpu::launch_dense_gemv_multi(tv->d_ptr, tv->type, d_y, d_dst, kM, N, K, 0);
        sd_gpu::launch_dense_gemv_multi(tv->d_ptr, tv->type, d_y, d_dst2, kM, N, K, 0);
        cudaDeviceSynchronize();

        std::vector<float> h_out(static_cast<size_t>(kM) * N), h_out2(static_cast<size_t>(kM) * N);
        cudaMemcpy(h_out.data(), d_dst, h_out.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_out2.data(), d_dst2, h_out2.size() * 4, cudaMemcpyDeviceToHost);
        int det_diffs = 0;
        for (size_t i = 0; i < h_out.size(); ++i) if (h_out[i] != h_out2[i]) ++det_diffs;

        const size_t row_b = sd_gpu::ggml_row_bytes(tv->type, K);
        std::vector<uint8_t> h_w(static_cast<size_t>(kCheckRows) * row_b);
        cudaMemcpy(h_w.data(), tv->d_ptr, h_w.size(), cudaMemcpyDeviceToHost);
        std::vector<sd_gpu::BlockQ8_1> h_y(static_cast<size_t>(kM) * (K / 32));
        cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(sd_gpu::BlockQ8_1), cudaMemcpyDeviceToHost);

        std::vector<double> ref(static_cast<size_t>(kM) * kCheckRows);
        for (int m = 0; m < kM; ++m) {
            const sd_gpu::BlockQ8_1* ym = h_y.data() + static_cast<size_t>(m) * (K / 32);
            for (int r = 0; r < kCheckRows; ++r) {
                const uint8_t* wr = h_w.data() + static_cast<size_t>(r) * row_b;
                if (tv->type == sd_gpu::GgmlType::kQ4_K)      ref[m * kCheckRows + r] = ref_dot_q4_k_q8_1(wr, ym, K);
                else if (tv->type == sd_gpu::GgmlType::kQ8_0) ref[m * kCheckRows + r] = ref_dot_q8_0_q8_1(wr, ym, K);
                else if (tv->type == sd_gpu::GgmlType::kQ6_K) ref[m * kCheckRows + r] = ref_dot_q6_k_q8_1(wr, ym, K);
            }
        }
        bool ok = check_parity(label, h_out, ref, N, kCheckRows, kM);
        if (det_diffs != 0) {
            std::printf("  [FAIL] det_diffs=%d\n", det_diffs);
            ok = false;
        }
        all_ok = all_ok && ok;
    };

    verify_weight("blk.2.attn_q_b.weight",      "blk.2 Q4_K attn_q_b");
    verify_weight("blk.2.attn_output_b.weight", "blk.2 Q4_K attn_o_b");
    verify_weight("blk.2.ffn_down_shexp.weight","blk.2 Q4_K shexp_dn");
    verify_weight("blk.0.attn_q_b.weight",      "blk.0 Q8_0 attn_q_b");
    verify_weight("blk.0.attn_output_b.weight", "blk.0 Q8_0 attn_o_b");
    verify_weight("output.weight",              "output Q6_K lm_head");

    // Verify Fused Shared Expert Q4_K (gate + up + clamped SwiGLU)
    {
        const auto* wg = store.find_gpu("blk.2.ffn_gate_shexp.weight");
        const auto* wu = store.find_gpu("blk.2.ffn_up_shexp.weight");
        if (wg && wu) {
            const int K = static_cast<int>(wg->ne[0]);
            const int N = static_cast<int>(wg->ne[1]);
            sd_gpu::launch_quantize_q8_1(d_x_norm, d_y, kM, K, 0);
            sd_gpu::launch_fused_shexp_glu(wg->d_ptr, wu->d_ptr, wg->type, d_y, d_dst, kM, N, K, 10.0f, 0);
            cudaDeviceSynchronize();
            std::vector<float> h_out(static_cast<size_t>(kM) * N);
            cudaMemcpy(h_out.data(), d_dst, h_out.size() * 4, cudaMemcpyDeviceToHost);

            const size_t row_b = sd_gpu::ggml_row_bytes(wg->type, K);
            std::vector<uint8_t> h_wg(static_cast<size_t>(kCheckRows) * row_b);
            std::vector<uint8_t> h_wu(static_cast<size_t>(kCheckRows) * row_b);
            cudaMemcpy(h_wg.data(), wg->d_ptr, h_wg.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_wu.data(), wu->d_ptr, h_wu.size(), cudaMemcpyDeviceToHost);
            std::vector<sd_gpu::BlockQ8_1> h_y(static_cast<size_t>(kM) * (K / 32));
            cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(sd_gpu::BlockQ8_1), cudaMemcpyDeviceToHost);

            std::vector<double> ref(static_cast<size_t>(kM) * kCheckRows);
            for (int m = 0; m < kM; ++m) {
                const sd_gpu::BlockQ8_1* ym = h_y.data() + static_cast<size_t>(m) * (K / 32);
                for (int r = 0; r < kCheckRows; ++r) {
                    const double gv = std::fmin(ref_dot_q4_k_q8_1(h_wg.data() + r * row_b, ym, K), 10.0);
                    const double uv = std::fmin(std::fmax(ref_dot_q4_k_q8_1(h_wu.data() + r * row_b, ym, K), -10.0), 10.0);
                    ref[m * kCheckRows + r] = (gv / (1.0 + std::exp(-gv))) * uv;
                }
            }
            all_ok = all_ok && check_parity("blk.2 Q4_K shexp_glu", h_out, ref, N, kCheckRows, kM);
        }
    }

    if (!all_ok) {
        std::fprintf(stderr, "[GATE-1] FAILED — aborting timing benchmark!\n");
        return 1;
    }
    std::printf("[GATE-1] ALL PASSED! Proceeding to GB10 sm_121a timing benchmark (tc=%d)...\n\n", kM);

    // --- BENCHMARK FULL LAYER DENSE + mHC + ROUTER + GPU HIT-TABLE ---
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    const int iters = 40;

    auto time_layer = [&](int il, const char* tag) -> float {
        char buf[128];
        auto get = [&](const char* suffix) {
            std::snprintf(buf, sizeof(buf), "blk.%d.%s", il, suffix);
            return store.find_gpu(buf);
        };
        const auto* hc_a_fn = get("hc_attn_fn.weight");
        const auto* hc_a_sc = get("hc_attn_scale.weight");
        const auto* hc_a_bs = get("hc_attn_base.weight");
        const auto* a_norm  = get("attn_norm.weight");
        const auto* wq_a    = get("attn_q_a.weight");
        const auto* wq_b    = get("attn_q_b.weight");
        const auto* wkv     = get("attn_kv.weight");
        const auto* wo_a    = get("attn_output_a.weight");
        const auto* wo_b    = get("attn_output_b.weight");
        const auto* hc_f_fn = get("hc_ffn_fn.weight");
        const auto* hc_f_sc = get("hc_ffn_scale.weight");
        const auto* hc_f_bs = get("hc_ffn_base.weight");
        const auto* f_norm  = get("ffn_norm.weight");
        const auto* sh_g    = get("ffn_gate_shexp.weight");
        const auto* sh_u    = get("ffn_up_shexp.weight");
        const auto* sh_d    = get("ffn_down_shexp.weight");
        const auto* gate_w  = get("ffn_gate_inp.weight");
        const auto* exp_b   = get("exp_probs_b.bias");

        auto run_once = [&]() {
            sd_gpu::launch_hc_mix_sinkhorn(d_x_hc, (const float*)hc_a_fn->d_ptr, (const float*)hc_a_sc->d_ptr,
                                           (const float*)hc_a_bs->d_ptr, d_pre, d_post, d_comb,
                                           kM, H, cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters, 0);
            sd_gpu::launch_hc_pre_rmsnorm_q8_1(d_x_hc, d_pre, (const float*)a_norm->d_ptr, d_x_norm, d_y, kM, H, cfg.rms_norm_eps, 0);
            sd_gpu::launch_dense_gemv_multi(wq_a->d_ptr, wq_a->type, d_y, d_dst, kM, (int)wq_a->ne[1], (int)wq_a->ne[0], 0);
            sd_gpu::launch_dense_gemv_multi(wkv->d_ptr,  wkv->type,  d_y, d_dst, kM, (int)wkv->ne[1],  (int)wkv->ne[0],  0);
            sd_gpu::launch_quantize_q8_1(d_dst, d_y, kM, (int)wq_b->ne[0], 0);
            sd_gpu::launch_dense_gemv_multi(wq_b->d_ptr, wq_b->type, d_y, d_dst, kM, (int)wq_b->ne[1], (int)wq_b->ne[0], 0);
            sd_gpu::launch_grouped_wo_a(wo_a->d_ptr, wo_a->type, d_y, d_dst, kM, cfg.o_group_count, cfg.o_lora_rank, (int)wo_a->ne[0], 0);
            sd_gpu::launch_quantize_q8_1(d_dst, d_y, kM, (int)wo_b->ne[0], 0);
            sd_gpu::launch_dense_gemv_multi(wo_b->d_ptr, wo_b->type, d_y, d_dst, kM, (int)wo_b->ne[1], (int)wo_b->ne[0], 0);
            sd_gpu::launch_hc_post(d_dst, d_x_hc, d_post, d_comb, d_x_hc_out, kM, H, 0);

            sd_gpu::launch_hc_mix_sinkhorn(d_x_hc_out, (const float*)hc_f_fn->d_ptr, (const float*)hc_f_sc->d_ptr,
                                           (const float*)hc_f_bs->d_ptr, d_pre, d_post, d_comb,
                                           kM, H, cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters, 0);
            sd_gpu::launch_hc_pre_rmsnorm_q8_1(d_x_hc_out, d_pre, (const float*)f_norm->d_ptr, d_x_norm, d_y, kM, H, cfg.rms_norm_eps, 0);
            sd_gpu::launch_gpu_router_topk(d_x_norm, (const __nv_bfloat16*)gate_w->d_ptr, (const float*)exp_b->d_ptr,
                                           d_top_ids, d_top_w, kM, cfg.n_experts, H, cfg.n_experts_used,
                                           cfg.expert_weights_norm, cfg.expert_weights_scale, 0);
            sd_gpu::launch_gpu_group_hits_misses(d_top_ids, d_slot_table, d_hit_jobs, m_doorbell,
                                                 kM, cfg.n_experts_used, cfg.n_experts, 0);
            sd_gpu::launch_fused_shexp_glu(sh_g->d_ptr, sh_u->d_ptr, sh_g->type, d_y, d_dst, kM, (int)sh_g->ne[1], (int)sh_g->ne[0], 10.0f, 0);
            sd_gpu::launch_quantize_q8_1(d_dst, d_y, kM, (int)sh_d->ne[0], 0);
            sd_gpu::launch_dense_gemv_multi(sh_d->d_ptr, sh_d->type, d_y, d_dst, kM, (int)sh_d->ne[1], (int)sh_d->ne[0], 0);
            sd_gpu::launch_hc_post(d_dst, d_x_hc_out, d_post, d_comb, d_x_hc, kM, H, 0);
        };

        for (int i = 0; i < 5; ++i) run_once();
        cudaDeviceSynchronize();
        cudaEventRecord(e0);
        for (int i = 0; i < iters; ++i) run_once();
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        ms /= iters;
        const size_t layer_w_bytes = wq_a->n_bytes + wkv->n_bytes + wq_b->n_bytes + wo_a->n_bytes +
                                     wo_b->n_bytes + sh_g->n_bytes + sh_u->n_bytes + sh_d->n_bytes;
        const double bw = (static_cast<double>(layer_w_bytes) / 1e9) / (ms * 1e-3);
        std::printf("[PERF] %-22s: %6.3f ms/layer  (weights=%.1f MB, eff_BW=%.1f GB/s) | hit_jobs=%d miss=%d\n",
                    tag, ms, static_cast<double>(layer_w_bytes) / 1048576.0, bw,
                    m_doorbell->n_hit_jobs, m_doorbell->n_miss_exps);
        return ms;
    };

    const float ms_q8_layer = time_layer(0, "blk.0 (Q8_0 dense)");
    const float ms_q4_layer = time_layer(2, "blk.2 (Q4_K dense)");

    // Time output.weight (Q6_K LM Head)
    float ms_lmh = 0.0f;
    if (const auto* lmh = store.find_gpu("output.weight")) {
        sd_gpu::launch_quantize_q8_1(d_x_norm, d_y, kM, (int)lmh->ne[0], 0);
        for (int i = 0; i < 5; ++i) sd_gpu::launch_dense_gemv_multi(lmh->d_ptr, lmh->type, d_y, d_dst, kM, (int)lmh->ne[1], (int)lmh->ne[0], 0);
        cudaDeviceSynchronize();
        cudaEventRecord(e0);
        for (int i = 0; i < iters; ++i) sd_gpu::launch_dense_gemv_multi(lmh->d_ptr, lmh->type, d_y, d_dst, kM, (int)lmh->ne[1], (int)lmh->ne[0], 0);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        cudaEventElapsedTime(&ms_lmh, e0, e1);
        ms_lmh /= iters;
        std::printf("[PERF] %-22s: %6.3f ms         (weights=%.1f MB, eff_BW=%.1f GB/s)\n",
                    "output (Q6_K LM head)", ms_lmh, static_cast<double>(lmh->n_bytes) / 1048576.0,
                    (static_cast<double>(lmh->n_bytes) / 1e9) / (ms_lmh * 1e-3));
    }

    const float proj_40L_dense = 4.0f * ms_q8_layer + 36.0f * ms_q4_layer;
    std::printf("\n[SUMMARY] Projected 40-layer Dense+mHC+Router+HitTable (tc=%d): %.2f ms  (vs llama.cpp intra ~80 ms!)\n",
                kM, proj_40L_dense);
    std::printf("[SUMMARY] Plus Q6_K LM Head (%.2f ms) -> Total non-MoE/non-Attn: %.2f ms\n",
                ms_lmh, proj_40L_dense + ms_lmh);

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_x_hc); cudaFree(d_x_hc_out); cudaFree(d_x_norm); cudaFree(d_dst); cudaFree(d_dst2);
    cudaFree(d_pre); cudaFree(d_post); cudaFree(d_comb); cudaFree(d_y);
    cudaFree(d_top_ids); cudaFree(d_top_w); cudaFree(d_slot_table); cudaFree(d_hit_jobs); cudaFree(m_doorbell);
    return 0;
}
