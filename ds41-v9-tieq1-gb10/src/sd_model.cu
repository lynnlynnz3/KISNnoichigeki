// ============================================================================
// sd_model.cu
//
// 責務 (Responsibility):
//   - DeepSeek-V4.1-Flash-1214 の全 40 層 GPU 常駐フォワードパスを実装する。
//   - Layer 0..39 の 1 サブレイヤ遅延 mHC、Engram、CSA2/HCA 圧縮 KV、
//     Lightning Indexer、MQA Attention + DeRoPE、Grouped wo_a、Shared Expert、
//     および GPU 主導 TIEQ-v2 SVQ8 MoE を 1 本の CUDA ストリーム上で連続実行する。
//
// ここでは扱わないこと (Out of Scope):
//   - BPE トークナイズ・HTTP サーバ（Phase 3）。
// ============================================================================
#include "sd_model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

namespace sd_gpu {
namespace {

__global__ void kernel_hc_mean_extract(
    const float* __restrict__ x_hc, float* __restrict__ dst_mean, int M, int H) {
    const int m = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || i >= H) return;
    const float* base = x_hc + static_cast<size_t>(m) * 4 * H;
    dst_mean[static_cast<size_t>(m) * H + i] =
        0.25f * (base[0 * H + i] + base[1 * H + i] + base[2 * H + i] + base[3 * H + i]);
}

__global__ void kernel_argmax_f32(
    const float* __restrict__ logits, int32_t* __restrict__ out_idx, int n) {
    const int tid = threadIdx.x;  // 256 threads
    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (int i = tid; i < n; i += 256) {
        const float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { sm_v[warp] = best_v; sm_i[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float bv = (lane < 8) ? sm_v[lane] : -INFINITY;
        int32_t bi = (lane < 8) ? sm_i[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv) { bv = ov; bi = oi; }
        }
        if (lane == 0) *out_idx = bi;
    }
}


// Semantic HARQ 1-pass surprisal deficit kernel (1 block/token, 256 threads, 0B spill):
// Computes argmax y*, exact LLR delta = z_max - z_draft >= 0, and exact softmax prob p*(draft).
__global__ void kernel_surprisal_deficit_batch(
    const float* __restrict__ logits,       // [M, V]
    const int32_t* __restrict__ target_ids, // [M]
    int32_t* __restrict__ out_argmax,       // [M]
    float* __restrict__ out_delta,          // [M]
    float* __restrict__ out_prob,           // [M]
    int M, int V) {

    const int m = blockIdx.x;
    if (m >= M) return;
    const float* row = logits + static_cast<size_t>(m) * V;
    const int tid = threadIdx.x;

    // Pass 1: find max logit & argmax
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = tid; i < V; i += blockDim.x) {
        const float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];
    if ((tid & 31) == 0) { s_v[tid >> 5] = best_v; s_i[tid >> 5] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float bv = s_v[0]; int32_t bi = s_i[0];
        for (int w = 1; w < 8; ++w) {
            if (s_v[w] > bv) { bv = s_v[w]; bi = s_i[w]; }
        }
        s_v[0] = bv;
        s_i[0] = bi;
    }
    __syncthreads();
    const float z_max = s_v[0];
    const int32_t argm = s_i[0];

    // Pass 2: sum_v exp(z_v - z_max) for exact probability p*(draft)
    float lsum = 0.0f;
    for (int i = tid; i < V; i += blockDim.x) {
        lsum += __expf(row[i] - z_max);
    }
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_down_sync(0xFFFFFFFFu, lsum, off);
    }
    if ((tid & 31) == 0) s_v[tid >> 5] = lsum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_v[w];
        const int32_t tgt = target_ids[m];
        const float z_tgt = (tgt >= 0 && tgt < V) ? row[tgt] : -1e30f;
        const float delta = fmaxf(0.0f, z_max - z_tgt);
        out_argmax[m] = argm;
        out_delta[m]  = delta;
        out_prob[m]   = __expf(-delta) / fmaxf(tot, 1e-30f);
    }
}

}  // namespace


__global__ void kernel_pair_logits_kl(
    const float* __restrict__ lg_a,
    const float* __restrict__ lg_b,
    float* __restrict__ out_kl,
    int32_t* __restrict__ out_top1_b,
    int M, int V) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const float* a = lg_a + static_cast<size_t>(m) * V;
    const float* b = lg_b + static_cast<size_t>(m) * V;
    __shared__ float sm_a[256], sm_b[256];
    __shared__ int32_t sm_ib[256];

    float mxa = -1e30f, mxb = -1e30f;
    int32_t best_b = 0;
    for (int i = tid; i < V; i += 256) {
        mxa = fmaxf(mxa, a[i]);
        float vb = b[i];
        if (vb > mxb) { mxb = vb; best_b = i; }
    }
    sm_a[tid] = mxa; sm_b[tid] = mxb; sm_ib[tid] = best_b; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            sm_a[tid] = fmaxf(sm_a[tid], sm_a[tid + s]);
            if (sm_b[tid + s] > sm_b[tid]) { sm_b[tid] = sm_b[tid + s]; sm_ib[tid] = sm_ib[tid + s]; }
        }
        __syncthreads();
    }
    mxa = sm_a[0]; mxb = sm_b[0];
    if (tid == 0 && out_top1_b != nullptr) out_top1_b[m] = sm_ib[0];
    __syncthreads();

    float za = 0.0f, zb = 0.0f;
    for (int i = tid; i < V; i += 256) {
        float da = a[i] - mxa, db = b[i] - mxb;
        if (da > -30.0f) za += __expf(da);
        if (db > -30.0f) zb += __expf(db);
    }
    sm_a[tid] = za; sm_b[tid] = zb; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) { sm_a[tid] += sm_a[tid + s]; sm_b[tid] += sm_b[tid + s]; }
        __syncthreads();
    }
    const float lza = logf(sm_a[0] + 1e-20f), lzb = logf(sm_b[0] + 1e-20f);
    __syncthreads();

    float kl = 0.0f;
    for (int i = tid; i < V; i += 256) {
        float lpa = (a[i] - mxa) - lza;
        if (lpa > -20.0f) {
            float pa = __expf(lpa);
            float lpb = (b[i] - mxb) - lzb;
            kl += pa * (lpa - lpb);
        }
    }
    sm_a[tid] = kl; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sm_a[tid] += sm_a[tid + s];
        __syncthreads();
    }
    if (tid == 0) out_kl[m] = fmaxf(0.0f, sm_a[0]);
}

Ds41GpuModel::~Ds41GpuModel() {
    for (int s = 0; s < kTieqMaxOooSlots; ++s) {
        for (float* p : d_extracted_slots_[s]) {
            if (p != nullptr) cudaFree(p);
        }
    }
    for (float* p : d_async_ext_) {
        if (p != nullptr) cudaFree(p);
    }
    auto sf = [](auto*& p) { if (p != nullptr) { cudaFree(p); p = nullptr; } };
    for (int s = 0; s < kTieqMaxOooSlots; ++s) {
        sf(d_ooo_tok_ids_[s]); sf(d_ooo_pos_[s]);
        sf(d_ooo_x_a_[s]); sf(d_ooo_x_b_[s]);
        sf(d_ooo_pre_[s]); sf(d_ooo_attn_pre_[s]);
        sf(d_ooo_post_[s]); sf(d_ooo_comb_[s]);
        sf(d_ooo_shexp_out_[s]); sf(d_ooo_logits_[s]);
    }
    sf(d_tok_ids_);
    sf(d_pos_);
    sf(d_x_hc_a_);
    sf(d_x_hc_b_);
    sf(d_pre_mix_);
    sf(d_attn_pre_);
    sf(d_post_);
    sf(d_comb_);
    sf(d_cur_f32_);
    sf(d_cur_q8_1_);
    sf(d_qr_f32_);
    sf(d_qr_q8_1_);
    sf(d_q_f32_);
    sf(d_kv_f32_);
    sf(d_kv_f16_);
    sf(d_comp_kv_tmp_);
    sf(d_comp_sc_tmp_);
    sf(d_idx_q_f32_);
    sf(d_idx_w_f32_);
    sf(d_attn_out_q8_1_);
    sf(d_wo_a_f32_);
    sf(d_wo_a_q8_1_);
    sf(d_attn_out_f32_);
    sf(d_shexp_mid_f32_);
    sf(d_shexp_mid_q8_1_);
    sf(d_shexp_out_f32_);
    sf(d_moe_out_f32_);
    sf(d_ffn_out_f32_);
    sf(d_logits_);
    sf(d_batched_logits_);
    sf(d_argmax_out_);
    sf(d_spec_x_a_);
    sf(d_spec_x_b_);
    sf(d_spec_attn_pre_);
    sf(d_spec_post_);
    sf(d_spec_comb_);
    sf(d_spec_raw_kv_);
    sf(d_spec_topk_idx_);
    sf(d_spec_topk_cnt_);
    sf(d_tail_x_hc_); sf(d_tail_pre_mix_); sf(d_tail_logits_); sf(d_tail_kl_); sf(d_tail_top1_);
    sf(d_async_x_a_); sf(d_async_x_b_); sf(d_async_pre_mix_);
    sf(d_async_raw_kv_); sf(d_async_comp_kv_); sf(d_async_comp_sc_);
    sf(d_snap_raw_kv_);
    sf(d_snap_comp_kv_);
    sf(d_snap_comp_score_);
    if (ev_shexp_go_   != nullptr) cudaEventDestroy(ev_shexp_go_);
    if (ev_shexp_done_ != nullptr) cudaEventDestroy(ev_shexp_done_);
    if (stream_shexp_  != nullptr) cudaStreamDestroy(stream_shexp_);
    if (stream_        != nullptr) cudaStreamDestroy(stream_);
}

bool Ds41GpuModel::init(const Ds41EngineOptions& opts) {
    opts_ = opts;
    if (cudaStreamCreate(&stream_) != cudaSuccess ||
        cudaStreamCreateWithFlags(&stream_shexp_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_shexp_go_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_shexp_done_, cudaEventDisableTiming) != cudaSuccess) {
        std::fprintf(stderr, "[sd_model] ERROR: cudaStreamCreate failed\n");
        return false;
    }

    // 1. GGUF インデックス解析＆全 40 層密テンソル（_exps, engram_embd / per_layer_token_embd 除外）を GPU ロード
    if (!store_.index_directory(opts_.gguf_dir)) return false;
    if (!store_.load_dense_to_gpu({"_exps", "engram_embd", "per_layer_token_embd", "nextn."}, -1)) return false;

    const ModelConfig& cfg = store_.config();
    const int L = cfg.n_layers;
    const int H = cfg.n_embd;

    tok_embd_    = store_.find_gpu("token_embd.weight");
    output_norm_ = store_.find_gpu("output_norm.weight");
    output_w_    = store_.find_gpu("output.weight");
    if (tok_embd_ == nullptr || output_norm_ == nullptr || output_w_ == nullptr) {
        std::fprintf(stderr, "[sd_model] ERROR: missing token_embd/output_norm/output\n");
        return false;
    }

    layers_.resize(static_cast<size_t>(L));
    bool has_comp_wkv[kMaxLayersSupported] = {};
    bool has_idx_k[kMaxLayersSupported]    = {};
    bool has_idx_qb[kMaxLayersSupported]   = {};

    for (int il = 0; il < L; ++il) {
        auto& lw = layers_[static_cast<size_t>(il)];
        const std::string p = "blk." + std::to_string(il) + ".";
        auto req = [&](const std::string& suf) -> const GpuTensorView* {
            const GpuTensorView* v = store_.find_gpu(p + suf);
            if (v == nullptr) {
                std::fprintf(stderr, "[sd_model] ERROR: missing required tensor %s%s\n", p.c_str(), suf.c_str());
            }
            return v;
        };
        lw.attn_norm     = req("attn_norm.weight");
        lw.attn_sinks    = req("attn_sinks.weight");
        lw.wq_a          = req("attn_q_a.weight");
        lw.attn_q_a_norm = req("attn_q_a_norm.weight");
        lw.wq_b          = req("attn_q_b.weight");
        lw.wkv           = req("attn_kv.weight");
        lw.attn_kv_norm  = req("attn_kv_a_norm.weight");
        lw.wo_a          = req("attn_output_a.weight");
        lw.wo_b          = req("attn_output_b.weight");

        lw.hc_attn_fn    = req("hc_attn_fn.weight");
        lw.hc_attn_scale = req("hc_attn_scale.weight");
        lw.hc_attn_base  = req("hc_attn_base.weight");
        lw.hc_ffn_fn     = req("hc_ffn_fn.weight");
        lw.hc_ffn_scale  = req("hc_ffn_scale.weight");
        lw.hc_ffn_base   = req("hc_ffn_base.weight");

        lw.comp_wkv      = store_.find_gpu(p + "attn_compressor_kv.weight");
        lw.comp_wgate    = store_.find_gpu(p + "attn_compressor_gate.weight");
        lw.comp_norm     = store_.find_gpu(p + "attn_compressor_norm.weight");
        lw.idx_k         = store_.find_gpu(p + "indexer.attn_k.weight");
        lw.idx_k_norm    = store_.find_gpu(p + "indexer.k_norm.weight");
        lw.idx_q_b       = store_.find_gpu(p + "indexer.attn_q_b.weight");
        lw.idx_proj      = store_.find_gpu(p + "indexer.proj.weight");

        lw.ffn_norm      = req("ffn_norm.weight");
        lw.ffn_gate_inp  = req("ffn_gate_inp.weight");
        lw.exp_probs_b   = req("exp_probs_b.bias");
        lw.shexp_gate    = req("ffn_gate_shexp.weight");
        lw.shexp_up      = req("ffn_up_shexp.weight");
        lw.shexp_down    = req("ffn_down_shexp.weight");

        if (!lw.attn_norm || !lw.wq_a || !lw.wq_b || !lw.wo_a || !lw.wo_b ||
            !lw.ffn_norm || !lw.ffn_gate_inp || !lw.shexp_gate || !lw.shexp_up || !lw.shexp_down) {
            return false;
        }
        has_comp_wkv[il] = (lw.comp_wkv != nullptr);
        has_idx_k[il]    = (lw.idx_k != nullptr);
        has_idx_qb[il]   = (lw.idx_q_b != nullptr);
    }

    rope_raw_  = make_rope_params(cfg, cfg.head_dim_k, false);
    rope_comp_ = make_rope_params(cfg, cfg.head_dim_k, true);
    rope_idx_  = make_rope_params(cfg, cfg.indexer_head_dim, true);

    // 2. KV Cache 確保 (opts_.max_parallel 分のみ確保し、Swap=0 B を厳格維持！)
    n_kv_slots_ = std::max(1, std::min(kTieqMaxOooSlots, opts_.max_parallel));
    for (int s = 0; s < n_kv_slots_; ++s) {
        if (!kv_caches_[s].allocate(cfg, has_comp_wkv, has_idx_k, has_idx_qb, opts_.max_ctx, opts_.max_batch)) {
            return false;
        }
    }

    // 3. Engram 初期化 (table 既定 / off / vecfn)
    if (!engram_.init(store_, opts_.engram_mode, opts_.max_batch, opts_.engram_cache_mb_per_layer)) {
        return false;
    }

    // 4. GPU 作業バッファ確保
    const int MB = opts_.max_batch;
    const int oa_dim = cfg.o_group_count * cfg.o_lora_rank;
    auto alloc = [](auto** p, size_t count) -> bool {
        return cudaMalloc(p, count * sizeof(**p)) == cudaSuccess;
    };
    if (!alloc(&d_tok_ids_, static_cast<size_t>(MB)) ||
        !alloc(&d_pos_, static_cast<size_t>(MB)) ||
        !alloc(&d_x_hc_a_, static_cast<size_t>(MB) * kHcStreamCount * H) ||
        !alloc(&d_x_hc_b_, static_cast<size_t>(MB) * kHcStreamCount * H) ||
        !alloc(&d_pre_mix_, static_cast<size_t>(MB) * kHcStreamCount) ||
        !alloc(&d_attn_pre_, static_cast<size_t>(MB) * kHcStreamCount) ||
        !alloc(&d_post_, static_cast<size_t>(MB) * kHcStreamCount) ||
        !alloc(&d_comb_, static_cast<size_t>(MB) * 16) ||
        !alloc(&d_cur_f32_, static_cast<size_t>(MB) * H) ||
        !alloc(&d_cur_q8_1_, static_cast<size_t>(MB) * (H >> 5)) ||
        !alloc(&d_qr_f32_, static_cast<size_t>(MB) * cfg.q_lora_rank) ||
        !alloc(&d_qr_q8_1_, static_cast<size_t>(MB) * (cfg.q_lora_rank >> 5)) ||
        !alloc(&d_q_f32_, static_cast<size_t>(MB) * cfg.n_heads * cfg.head_dim_k) ||
        !alloc(&d_kv_f32_, static_cast<size_t>(MB) * cfg.head_dim_k) ||
        !alloc(&d_kv_f16_, static_cast<size_t>(MB) * cfg.head_dim_k) ||
        !alloc(&d_comp_kv_tmp_, static_cast<size_t>(MB) * cfg.head_dim_k) ||
        !alloc(&d_comp_sc_tmp_, static_cast<size_t>(MB) * cfg.head_dim_k) ||
        !alloc(&d_idx_q_f32_, static_cast<size_t>(MB) * cfg.indexer_heads * cfg.indexer_head_dim) ||
        !alloc(&d_idx_w_f32_, static_cast<size_t>(MB) * cfg.indexer_heads) ||
        !alloc(&d_attn_out_q8_1_, static_cast<size_t>(MB) * cfg.n_heads * (cfg.head_dim_k >> 5)) ||
        !alloc(&d_wo_a_f32_, static_cast<size_t>(MB) * oa_dim) ||
        !alloc(&d_wo_a_q8_1_, static_cast<size_t>(MB) * (oa_dim >> 5)) ||
        !alloc(&d_attn_out_f32_, static_cast<size_t>(MB) * H) ||
        !alloc(&d_shexp_mid_f32_, static_cast<size_t>(MB) * cfg.n_ff_exp) ||
        !alloc(&d_shexp_mid_q8_1_, static_cast<size_t>(MB) * (cfg.n_ff_exp >> 5)) ||
        !alloc(&d_shexp_out_f32_, static_cast<size_t>(MB) * H) ||
        !alloc(&d_moe_out_f32_, static_cast<size_t>(MB) * H) ||
        !alloc(&d_ffn_out_f32_, static_cast<size_t>(MB) * H) ||
        !alloc(&d_logits_, static_cast<size_t>(std::min(MB, kMaxSpecVerifyTokens)) * cfg.n_vocab) ||
        !alloc(&d_argmax_out_, 1) ||
        !alloc(&d_spec_x_a_, static_cast<size_t>(kGpuFusedMaxM) * kHcStreamCount * H) ||
        !alloc(&d_spec_x_b_, static_cast<size_t>(kGpuFusedMaxM) * kHcStreamCount * H) ||
        !alloc(&d_spec_attn_pre_, static_cast<size_t>(kGpuFusedMaxM) * kHcStreamCount) ||
        !alloc(&d_spec_post_, static_cast<size_t>(kGpuFusedMaxM) * kHcStreamCount) ||
        !alloc(&d_spec_comb_, static_cast<size_t>(kGpuFusedMaxM) * 16) ||
        !alloc(&d_spec_raw_kv_, static_cast<size_t>(kRawKvRingSlots) * cfg.head_dim_k) ||
        !alloc(&d_spec_topk_idx_, static_cast<size_t>(kGpuFusedMaxM) * kMaxIndexerTopK) ||
        !alloc(&d_spec_topk_cnt_, static_cast<size_t>(kGpuFusedMaxM)) ||
        !alloc(&d_tail_x_hc_, static_cast<size_t>(kMaxSpecVerifyTokens) * kHcStreamCount * H) ||
        !alloc(&d_tail_pre_mix_, static_cast<size_t>(kMaxSpecVerifyTokens) * kHcStreamCount) ||
        !alloc(&d_tail_logits_, static_cast<size_t>(kMaxSpecVerifyTokens) * cfg.n_vocab) ||
        !alloc(&d_tail_kl_, static_cast<size_t>(kMaxSpecVerifyTokens)) ||
        !alloc(&d_tail_top1_, static_cast<size_t>(kMaxSpecVerifyTokens)) ||
        !alloc(&d_async_x_a_, static_cast<size_t>(kHcStreamCount) * H) ||
        !alloc(&d_async_x_b_, static_cast<size_t>(kHcStreamCount) * H) ||
        !alloc(&d_async_pre_mix_, static_cast<size_t>(kHcStreamCount)) ||
        !alloc(&d_async_raw_kv_, static_cast<size_t>(L) * cfg.head_dim_k) ||
        !alloc(&d_async_comp_kv_, static_cast<size_t>(kMaxKvSources) * cfg.head_dim_k) ||
        !alloc(&d_async_comp_sc_, static_cast<size_t>(kMaxKvSources) * cfg.head_dim_k)) {
        std::fprintf(stderr, "[sd_model] ERROR: scratch GPU allocation failed\n");
        return false;
    }
    for (int s = 0; s < n_kv_slots_; ++s) {
        if (!alloc(&d_ooo_tok_ids_[s], static_cast<size_t>(kGpuFusedMaxM)) ||
            !alloc(&d_ooo_pos_[s], static_cast<size_t>(kGpuFusedMaxM)) ||
            !alloc(&d_ooo_x_a_[s], static_cast<size_t>(kGpuFusedMaxM) * kHcStreamCount * H) ||
            !alloc(&d_ooo_x_b_[s], static_cast<size_t>(kGpuFusedMaxM) * kHcStreamCount * H) ||
            !alloc(&d_ooo_pre_[s], static_cast<size_t>(kGpuFusedMaxM) * kHcStreamCount) ||
            !alloc(&d_ooo_attn_pre_[s], static_cast<size_t>(kGpuFusedMaxM) * kHcStreamCount) ||
            !alloc(&d_ooo_post_[s], static_cast<size_t>(kGpuFusedMaxM) * kHcStreamCount) ||
            !alloc(&d_ooo_comb_[s], static_cast<size_t>(kGpuFusedMaxM) * 16) ||
            !alloc(&d_ooo_shexp_out_[s], static_cast<size_t>(kGpuFusedMaxM) * H) ||
            !alloc(&d_ooo_logits_[s], static_cast<size_t>(kMaxSpecVerifyTokens) * cfg.n_vocab)) {
            std::fprintf(stderr, "[sd_model] ERROR: OOO slot %d allocation failed\n", s);
            return false;
        }
    }
    if (n_kv_slots_ >= 2) {
        batched_logits_cap_ = std::min(MB, n_kv_slots_ * kMaxSpecVerifyTokens);
        if (!alloc(&d_batched_logits_, static_cast<size_t>(batched_logits_cap_) * cfg.n_vocab)) {
            std::fprintf(stderr, "[sd_model] ERROR: batched logits buffer allocation failed\n");
            return false;
        }
    }

    // 5. TIEQ-v2 SVQ8 MoE プール初期化（96 GiB 常駐＋ホットマニフェスト並列先読み）
    const std::string paired_dir = opts_.two_stage_paired ? opts_.tieq_delta_dir : "";
    if (!moe_.init(cfg, opts_.tieq_pack_dir, opts_.hot_manifest_path,
                   opts_.tieq_cache_gib, opts_.max_batch, opts_.svq8_ctas_per_exp, paired_dir)) {
        return false;
    }
    if (!opts_.tieq_delta_dir.empty() && !opts_.two_stage_paired) {
        if (!moe_.init_delta(opts_.tieq_delta_dir, opts_.hot_manifest_path, opts_.tieq_delta_cache_gib, opts_.tieq_delta_layer_mask)) {
            return false;
        }
        if (opts_.tieq_delta_always_on) moe_.set_use_delta_pass(true);
    }

    std::printf("[sd_model] READY: Dense=%.2f GiB | KV=%.1f MiB | %s=%d/%d experts | Engram=%s\n",
                static_cast<double>(store_.total_gpu_bytes()) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(kv_caches_[0].total_vram_bytes()) / (1024.0 * 1024.0),
                (moe_.pack_format() == MoePackFormat::kMxfp4Lossless) ? "Pure-MXFP4" : (moe_.pack_format() == MoePackFormat::kTieqV3TwoStage ? "TIEQ-2Stage" : (moe_.pack_format() == MoePackFormat::kTieq2StageSingle ? "SynapseDirect-TIEQ-2S" : (moe_.pack_format() == MoePackFormat::kTieq1x3Ql ? "Full-TIEQ-Q" : (moe_.pack_format() == MoePackFormat::kTieq1x3Adaptive ? "SynapseDirect-TIEQ1" : (moe_.is_tieq_v3() ? "TIEQ-v3" : "TIEQ-v2"))))), moe_.resident_slots(), moe_.total_experts(),
                (opts_.engram_mode == EngramMode::kTable) ? "table"
                    : (opts_.engram_mode == EngramMode::kOff ? "off" : "vecfn"));
    return true;
}

void Ds41GpuModel::reset_sequence() {
    active_hist().clear();
}

void Ds41GpuModel::reset_sequence_slot(int slot_id) {
    slot_hist(slot_id).clear();
}

void Ds41GpuModel::invalidate_prefix_snapshot() {
    snap_tokens_.clear();
}

void Ds41GpuModel::save_prefix_snapshot(const std::vector<int32_t>& prefix_tokens) {
    if (prefix_tokens.empty() || (prefix_tokens.size() & 1u) != 0u) {
        snap_tokens_.clear();
        return;
    }
    const size_t raw_bytes = static_cast<size_t>(kv_caches_[0].n_layers) * kRawKvRingSlots * kv_caches_[0].head_dim * sizeof(half);
    const size_t st_bytes  = static_cast<size_t>(kv_caches_[0].n_kv_sources) * kCompStateRingSlots * kv_caches_[0].head_dim * sizeof(float);
    if (d_snap_raw_kv_ == nullptr && raw_bytes > 0) {
        if (cudaMalloc(&d_snap_raw_kv_, raw_bytes) != cudaSuccess) return;
    }
    if (d_snap_comp_kv_ == nullptr && st_bytes > 0) {
        if (cudaMalloc(&d_snap_comp_kv_, st_bytes) != cudaSuccess ||
            cudaMalloc(&d_snap_comp_score_, st_bytes) != cudaSuccess) return;
    }
    if (raw_bytes > 0) {
        cudaMemcpyAsync(d_snap_raw_kv_, kv_caches_[0].d_raw_kv, raw_bytes, cudaMemcpyDeviceToDevice, stream_);
    }
    if (st_bytes > 0) {
        cudaMemcpyAsync(d_snap_comp_kv_, kv_caches_[0].d_comp_state_kv, st_bytes, cudaMemcpyDeviceToDevice, stream_);
        cudaMemcpyAsync(d_snap_comp_score_, kv_caches_[0].d_comp_state_score, st_bytes, cudaMemcpyDeviceToDevice, stream_);
    }
    cudaStreamSynchronize(stream_);
    snap_tokens_ = prefix_tokens;
}

bool Ds41GpuModel::restore_prefix_snapshot(const std::vector<int32_t>& new_prompt_ids, int& out_reused_len) {
    out_reused_len = 0;
    if (snap_tokens_.empty() || new_prompt_ids.size() <= snap_tokens_.size()) return false;
    if (!std::equal(snap_tokens_.begin(), snap_tokens_.end(), new_prompt_ids.begin())) return false;
    const size_t raw_bytes = static_cast<size_t>(kv_caches_[0].n_layers) * kRawKvRingSlots * kv_caches_[0].head_dim * sizeof(half);
    const size_t st_bytes  = static_cast<size_t>(kv_caches_[0].n_kv_sources) * kCompStateRingSlots * kv_caches_[0].head_dim * sizeof(float);
    if (raw_bytes > 0 && d_snap_raw_kv_ != nullptr) {
        cudaMemcpyAsync(kv_caches_[0].d_raw_kv, d_snap_raw_kv_, raw_bytes, cudaMemcpyDeviceToDevice, stream_);
    }
    if (st_bytes > 0 && d_snap_comp_kv_ != nullptr && d_snap_comp_score_ != nullptr) {
        cudaMemcpyAsync(kv_caches_[0].d_comp_state_kv, d_snap_comp_kv_, st_bytes, cudaMemcpyDeviceToDevice, stream_);
        cudaMemcpyAsync(kv_caches_[0].d_comp_state_score, d_snap_comp_score_, st_bytes, cudaMemcpyDeviceToDevice, stream_);
    }
    token_histories_[0] = snap_tokens_;
    out_reused_len = static_cast<int>(snap_tokens_.size());
    return true;
}

void Ds41GpuModel::truncate_history(int new_len) {
    auto& h = active_hist();
    if (new_len >= 0 && static_cast<size_t>(new_len) < h.size()) {
        h.resize(static_cast<size_t>(new_len));
    }
}

void Ds41GpuModel::truncate_history_slot(int slot_id, int new_len) {
    auto& h = slot_hist(slot_id);
    if (new_len >= 0 && static_cast<size_t>(new_len) < h.size()) {
        h.resize(static_cast<size_t>(new_len));
    }
}

void Ds41GpuModel::set_dspark_extract_layers(const std::vector<int>& layer_ids) {
    for (int s = 0; s < kTieqMaxOooSlots; ++s) {
        for (float* p : d_extracted_slots_[s]) {
            if (p != nullptr) cudaFree(p);
        }
        d_extracted_slots_[s].clear();
    }
    for (float* p : d_async_ext_) {
        if (p != nullptr) cudaFree(p);
    }
    d_async_ext_.clear();
    extract_layers_ = layer_ids;
    const size_t bytes_full = static_cast<size_t>(opts_.max_batch) * config().n_embd * sizeof(float);
    const size_t bytes_slot = static_cast<size_t>(std::min(opts_.max_batch, 512)) * config().n_embd * sizeof(float);
    const size_t bytes_one  = static_cast<size_t>(config().n_embd) * sizeof(float);
    for (size_t i = 0; i < extract_layers_.size(); ++i) {
        for (int s = 0; s < n_kv_slots_; ++s) {
            float* ps = nullptr;
            cudaMalloc(&ps, (s == 0) ? bytes_full : bytes_slot);
            d_extracted_slots_[s].push_back(ps);
        }
        float* pa = nullptr;
        cudaMalloc(&pa, bytes_one);
        d_async_ext_.push_back(pa);
    }
}

const float* Ds41GpuModel::d_extracted_hidden(int slot_idx) const {
    const auto& vec = d_extracted_slots_[active_slot_];
    if (slot_idx < 0 || static_cast<size_t>(slot_idx) >= vec.size()) return nullptr;
    return vec[static_cast<size_t>(slot_idx)];
}

bool Ds41GpuModel::forward_tokens(
    const std::vector<int32_t>& token_ids,
    int start_pos,
    bool compute_all_logits,
    ForwardTimingStats* out_timing,
    const std::vector<float>* draft_confs,
    int* out_effective_m,
    float* custom_logits_out,
    int custom_logits_cap) {

    int M = static_cast<int>(token_ids.size());
    if (M <= 0 || M > opts_.max_batch) {
        std::fprintf(stderr, "[sd_model] ERROR: invalid batch M=%d (max=%d)\n", M, opts_.max_batch);
        return false;
    }

    const ModelConfig& cfg = store_.config();
    const int L = cfg.n_layers;
    const int H = cfg.n_embd;
    const int oa_dim = cfg.o_group_count * cfg.o_lora_rank;
    const int group_K = (cfg.n_heads / cfg.o_group_count) * cfg.head_dim_k;
    Ds41KvCache& kv = active_kv();
    auto& hist = active_hist();
    auto& ext_vec = d_extracted_slots_[active_slot_];

    // Update token history for Engram n-gram hash
    if (static_cast<size_t>(start_pos + M) > hist.size()) {
        hist.resize(static_cast<size_t>(start_pos + M), -1);
    }
    std::vector<int32_t> h_pos(static_cast<size_t>(M));
    for (int m = 0; m < M; ++m) {
        hist[static_cast<size_t>(start_pos + m)] = token_ids[static_cast<size_t>(m)];
        h_pos[static_cast<size_t>(m)] = start_pos + m;
    }

    // Layer 0 開始前に blk.1 / blk.14 両層の Engram ミス行を 16 並列バックグラウンド先読み開始！
    engram_.prefetch_for_forward(hist, h_pos);

    const auto t_start = std::chrono::steady_clock::now();
    auto ms_since = [](std::chrono::steady_clock::time_point t0) -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    const bool do_prof = (out_timing != nullptr);
    if (do_prof) *out_timing = ForwardTimingStats{};

    cudaMemcpyAsync(d_tok_ids_, token_ids.data(), static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_pos_, h_pos.data(), static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

    // 1. Embedding -> x_hc [M, 4, H] + pre_mix = [1, 0, 0, 0]
    float* d_x_cur = d_x_hc_a_;
    float* d_x_alt = d_x_hc_b_;
    launch_embed_q8_0_to_hc(tok_embd_->d_ptr, d_tok_ids_, d_x_cur, d_pre_mix_, M, H, stream_);
    if (do_prof) {
        cudaStreamSynchronize(stream_);
        out_timing->embed_ms += ms_since(t_start);
    }

    // Mid-Flight Speculative Trim: pass DSpark per-token confidences into MoE automaton (B=1 decode only)
    if (draft_confs != nullptr && !draft_confs->empty() && M > 2 && M <= kGpuFusedMaxM) {
        moe_.set_mid_trim_context(draft_confs->data(), static_cast<int>(draft_confs->size()));
    } else {
        moe_.set_mid_trim_context(nullptr, 0);
    }

    const float idx_w_scale = 1.0f / std::sqrt(static_cast<float>(cfg.indexer_head_dim * cfg.indexer_heads));

    // 2. 全 40 層ループ
    for (int il = 0; il < L; ++il) {
        const int max_pos_in_batch = start_pos + M - 1;
        const Ds41LayerWeights& lw = layers_[static_cast<size_t>(il)];
        if (tail_capture_layer_ >= 0 && il == tail_capture_layer_ && compute_all_logits && M <= kMaxSpecVerifyTokens) {
            cudaMemcpyAsync(d_tail_x_hc_, d_x_cur, static_cast<size_t>(M) * kHcStreamCount * H * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
            cudaMemcpyAsync(d_tail_pre_mix_, d_pre_mix_, static_cast<size_t>(M) * kHcStreamCount * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
            tail_last_m_ = M;
            tail_last_start_pos_ = start_pos;
        }

        // Optional DSpark target layer extraction (GPU-only, 0 host copies)
        for (size_t ei = 0; ei < extract_layers_.size(); ++ei) {
            if (extract_layers_[ei] == il) {
                const dim3 egrid((H + 255) / 256, M, 1);
                kernel_hc_mean_extract<<<egrid, 256, 0, stream_>>>(d_x_cur, ext_vec[ei], M, H);
            }
        }

        // Step A: Engram (blk.1 / blk.14)
        const int eg_idx = engram_.engram_index(il);
        if (eg_idx >= 0) {
            const auto te = std::chrono::steady_clock::now();
            if (!engram_.apply_layer(eg_idx, store_, hist, h_pos, d_x_cur, tok_embd_->d_ptr, stream_)) {
                return false;
            }
            if (do_prof) {
                cudaStreamSynchronize(stream_);
                out_timing->engram_ms += ms_since(te);
            }
        }

        // Step B: Attention mHC mix (computes attn_pre for FFN, post, comb) + pre_mix collapse + RMSNorm + Q8_1
        const auto ta = std::chrono::steady_clock::now();
        launch_hc_mix_sinkhorn(
            d_x_cur,
            reinterpret_cast<const float*>(lw.hc_attn_fn->d_ptr),
            reinterpret_cast<const float*>(lw.hc_attn_scale->d_ptr),
            reinterpret_cast<const float*>(lw.hc_attn_base->d_ptr),
            d_attn_pre_, d_post_, d_comb_,
            M, H, cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters, stream_);

        launch_hc_pre_rmsnorm_q8_1(
            d_x_cur, d_pre_mix_, reinterpret_cast<const float*>(lw.attn_norm->d_ptr),
            d_cur_f32_, d_cur_q8_1_, M, H, cfg.rms_norm_eps, stream_);

        // Step C: Attention (Q LoRA -> RoPE, KV -> RoPE -> Raw ring, Compressor, Indexer, MQA + DeRoPE + Q8_1, wo_a -> wo_b)
        const int ratio = kv.compress_ratio[il];
        const RopeParams& rp = (ratio == 0) ? rope_raw_ : rope_comp_;

        launch_dense_gemv_multi(lw.wq_a->d_ptr, lw.wq_a->type, d_cur_q8_1_, d_qr_f32_, M, cfg.q_lora_rank, H, stream_);
        launch_rmsnorm_q8_1(d_qr_f32_, reinterpret_cast<const float*>(lw.attn_q_a_norm->d_ptr),
                            d_qr_f32_, d_qr_q8_1_, M, cfg.q_lora_rank, cfg.rms_norm_eps, stream_);
        launch_dense_gemv_multi(lw.wq_b->d_ptr, lw.wq_b->type, d_qr_q8_1_, d_q_f32_,
                                M, cfg.n_heads * cfg.head_dim_k, cfg.q_lora_rank, stream_);
        launch_rope_inplace(d_q_f32_, d_pos_, M, cfg.n_heads, cfg.head_dim_k, rp, true, stream_);

        launch_dense_gemv_multi(lw.wkv->d_ptr, lw.wkv->type, d_cur_q8_1_, d_kv_f32_, M, cfg.head_dim_k, H, stream_);
        launch_rmsnorm_q8_1(d_kv_f32_, reinterpret_cast<const float*>(lw.attn_kv_norm->d_ptr),
                            d_kv_f32_, nullptr, M, cfg.head_dim_k, cfg.rms_norm_eps, stream_);
        launch_rope_inplace(d_kv_f32_, d_pos_, M, 1, cfg.head_dim_k, rp, true, stream_);

        half* raw_kv_layer = kv.d_raw_kv + static_cast<size_t>(il) * kRawKvRingSlots * cfg.head_dim_k;
        // M > kRawKvRingSlots - sliding_window (例: プリフィル M=1024) では raw_kv_layer を先に上書きすると
        // 同チャンク内の前方トークンが未来のキーを読んで破綻するため、Attention 後に末尾 256 件だけ保存する！
        const bool use_direct_cur_kv = (M > kRawKvRingSlots - cfg.sliding_window);
        if (use_direct_cur_kv) {
            launch_f32_to_f16(d_kv_f32_, d_kv_f16_, M * cfg.head_dim_k, stream_);
        } else {
            launch_store_raw_kv(d_kv_f32_, d_pos_, raw_kv_layer, M, cfg.head_dim_k, stream_);
        }

        half* comp_kv_cache = nullptr;
        if (ratio > 0) {
            const int src_id = kv.kv_source_id[il];
            comp_kv_cache = kv.d_comp_kv + kv.comp_src_offset[src_id];
            half* idx_k_cache = kv.d_idx_k + kv.idx_src_offset[src_id];

            if (kv.is_kv_source_layer[il]) {
                launch_bf16_gemv(reinterpret_cast<const __nv_bfloat16*>(lw.comp_wkv->d_ptr),
                                 d_cur_f32_, d_comp_kv_tmp_, M, cfg.head_dim_k, H, 1.0f, stream_);
                const float* d_score_in = d_comp_kv_tmp_;
                if (lw.comp_wgate != nullptr && ratio > 1) {
                    launch_bf16_gemv(reinterpret_cast<const __nv_bfloat16*>(lw.comp_wgate->d_ptr),
                                     d_cur_f32_, d_comp_sc_tmp_, M, cfg.head_dim_k, H, 1.0f, stream_);
                    d_score_in = d_comp_sc_tmp_;
                }
                float* ring_kv = kv.d_comp_state_kv + static_cast<size_t>(src_id) * kCompStateRingSlots * cfg.head_dim_k;
                float* ring_sc = kv.d_comp_state_score + static_cast<size_t>(src_id) * kCompStateRingSlots * cfg.head_dim_k;
                launch_comp_kv_update(
                    d_comp_kv_tmp_, d_score_in, d_pos_,
                    reinterpret_cast<const float*>(lw.comp_norm->d_ptr),
                    lw.idx_k ? reinterpret_cast<const __nv_bfloat16*>(lw.idx_k->d_ptr) : nullptr,
                    lw.idx_k_norm ? reinterpret_cast<const float*>(lw.idx_k_norm->d_ptr) : nullptr,
                    ring_kv, ring_sc, comp_kv_cache, lw.idx_k ? idx_k_cache : nullptr,
                    M, ratio, cfg.head_dim_k, cfg.indexer_head_dim,
                    cfg.rms_norm_eps, rope_comp_, rope_idx_, stream_);
            }

            if (kv.is_idx_src_layer[il]) {
                const int max_vis = (max_pos_in_batch + 1) / ratio;
                if (max_vis > cfg.indexer_top_k) {
                    launch_dense_gemv_multi(lw.idx_q_b->d_ptr, lw.idx_q_b->type, d_qr_q8_1_, d_idx_q_f32_,
                                            M, cfg.indexer_heads * cfg.indexer_head_dim, cfg.q_lora_rank, stream_);
                    launch_rope_inplace(d_idx_q_f32_, d_pos_, M, cfg.indexer_heads, cfg.indexer_head_dim, rope_idx_, true, stream_);
                    launch_bf16_gemv(reinterpret_cast<const __nv_bfloat16*>(lw.idx_proj->d_ptr),
                                     d_cur_f32_, d_idx_w_f32_, M, cfg.indexer_heads, H, idx_w_scale, stream_);
                }
                launch_indexer_topk(d_idx_q_f32_, d_idx_w_f32_, idx_k_cache, d_pos_,
                                    kv.d_topk_idx, kv.d_topk_count,
                                    M, ratio, cfg.indexer_heads, cfg.indexer_head_dim,
                                    cfg.indexer_top_k, max_pos_in_batch, stream_);
            }
        }

        // Fused MQA Attention + DeRoPE + Direct Q8_1 -> grouped wo_a -> wo_b
        launch_dsv41_mqa_attn_derope_q8_1(
            d_q_f32_, raw_kv_layer, comp_kv_cache,
            (ratio > 0) ? kv.d_topk_idx : nullptr,
            (ratio > 0) ? kv.d_topk_count : nullptr,
            reinterpret_cast<const float*>(lw.attn_sinks->d_ptr),
            d_pos_, nullptr, d_attn_out_q8_1_,
            M, cfg.n_heads, cfg.sliding_window, ratio, rp, stream_,
            use_direct_cur_kv ? d_kv_f16_ : nullptr, start_pos);
        if (use_direct_cur_kv) {
            launch_store_raw_kv(d_kv_f32_, d_pos_, raw_kv_layer, M, cfg.head_dim_k, stream_);
        }

        launch_grouped_wo_a(lw.wo_a->d_ptr, lw.wo_a->type, d_attn_out_q8_1_, d_wo_a_f32_,
                            M, cfg.o_group_count, cfg.o_lora_rank, group_K, stream_);
        launch_quantize_q8_1(d_wo_a_f32_, d_wo_a_q8_1_, M, oa_dim, stream_);
        launch_dense_gemv_multi(lw.wo_b->d_ptr, lw.wo_b->type, d_wo_a_q8_1_, d_attn_out_f32_, M, H, oa_dim, stream_);

        // Attention mHC post -> swap(d_x_cur, d_x_alt)
        launch_hc_post(d_attn_out_f32_, d_x_cur, d_post_, d_comb_, d_x_alt, M, H, stream_);
        std::swap(d_x_cur, d_x_alt);
        if (do_prof) {
            cudaStreamSynchronize(stream_);
            out_timing->attn_ms += ms_since(ta);
        }

        // Step D: FFN mHC mix (updates d_pre_mix_ for NEXT layer!) + attn_pre collapse + RMSNorm + Q8_1
        const auto tf = std::chrono::steady_clock::now();
        launch_hc_mix_sinkhorn(
            d_x_cur,
            reinterpret_cast<const float*>(lw.hc_ffn_fn->d_ptr),
            reinterpret_cast<const float*>(lw.hc_ffn_scale->d_ptr),
            reinterpret_cast<const float*>(lw.hc_ffn_base->d_ptr),
            d_pre_mix_, d_post_, d_comb_,
            M, H, cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters, stream_);

        launch_hc_pre_rmsnorm_q8_1(
            d_x_cur, d_attn_pre_, reinterpret_cast<const float*>(lw.ffn_norm->d_ptr),
            d_cur_f32_, d_cur_q8_1_, M, H, cfg.rms_norm_eps, stream_);

        // Step E: GPU-Driven TIEQ-v2 MoE overlapped with Shared Expert!
        // Decode (M <= kGpuFusedMaxM) 時は独立ストリーム stream_shexp_ で Router + Hit MoE と真に並列実行！
        const float clamp_exp = (il < static_cast<int>(cfg.swiglu_clamp_exp.size())) ? cfg.swiglu_clamp_exp[il] : 10.0f;
        const float clamp_sh  = (il < static_cast<int>(cfg.swiglu_clamp_shexp.size())) ? cfg.swiglu_clamp_shexp[il] : 10.0f;
        const bool use_parallel_shexp = (M <= kGpuFusedMaxM && !do_prof);

        auto run_shexp = [&]() {
            cudaStream_t sh_st = use_parallel_shexp ? stream_shexp_ : stream_;
            if (use_parallel_shexp) {
                cudaEventRecord(ev_shexp_go_, stream_);
                cudaStreamWaitEvent(stream_shexp_, ev_shexp_go_, 0);
            }
            launch_fused_shexp_glu(lw.shexp_gate->d_ptr, lw.shexp_up->d_ptr, lw.shexp_up->type,
                                   d_cur_q8_1_, d_shexp_mid_f32_, M, cfg.n_ff_exp, H, clamp_sh, sh_st);
            launch_quantize_q8_1(d_shexp_mid_f32_, d_shexp_mid_q8_1_, M, cfg.n_ff_exp, sh_st);
            launch_dense_gemv_multi(lw.shexp_down->d_ptr, lw.shexp_down->type,
                                    d_shexp_mid_q8_1_, d_shexp_out_f32_, M, H, cfg.n_ff_exp, sh_st);
            if (use_parallel_shexp) {
                cudaEventRecord(ev_shexp_done_, stream_shexp_);
            }
        };

        // M2 暫定残差・投機的次層 Attention 先読み (95.4% 再現率 / 94.9% 適合率・学習ゼロ・100% ロスレス!)
        // 現層 il の NVMe ミス待ち GPU アイドル時間中 (0.56 ms) にのみ呼ばれるため、GPU 実効オーバーヘッド 0！
        auto run_spec_la = [&](const float* d_hit_moe_f32, int next_il) -> bool {
            const int eff_M = (moe_.last_effective_m() > 0 && moe_.last_effective_m() < M) ? moe_.last_effective_m() : M;
            const int M = eff_M;
            const int max_pos_in_batch = start_pos + M - 1;
            if (next_il <= 0 || next_il >= L || M > kGpuFusedMaxM) return false;
            if (use_parallel_shexp) {
                cudaStreamWaitEvent(stream_, ev_shexp_done_, 0);
            }
            const Ds41LayerWeights& lw1 = layers_[static_cast<size_t>(next_il)];
            const int ratio1 = kv.compress_ratio[next_il];
            const RopeParams& rp1 = (ratio1 == 0) ? rope_raw_ : rope_comp_;

            // 暫定残差 d_spec_x_a_ = hc_post(hit_moe + shexp, d_x_cur) (d_x_cur/d_pre_mix_/d_post_/d_comb_ は完全保護)
            launch_vec_add(d_hit_moe_f32, d_shexp_out_f32_, d_ffn_out_f32_, M * H, stream_);
            launch_hc_post(d_ffn_out_f32_, d_x_cur, d_post_, d_comb_, d_spec_x_a_, M, H, stream_);

            // 次層 raw_kv を 256 KiB スクラッチへ非破壊コピーして投機 Attention 実行
            const half* raw_kv_next = kv.d_raw_kv + static_cast<size_t>(next_il) * kRawKvRingSlots * cfg.head_dim_k;
            cudaMemcpyAsync(d_spec_raw_kv_, raw_kv_next,
                            static_cast<size_t>(kRawKvRingSlots) * cfg.head_dim_k * sizeof(half),
                            cudaMemcpyDeviceToDevice, stream_);
            launch_hc_mix_sinkhorn(d_spec_x_a_,
                reinterpret_cast<const float*>(lw1.hc_attn_fn->d_ptr),
                reinterpret_cast<const float*>(lw1.hc_attn_scale->d_ptr),
                reinterpret_cast<const float*>(lw1.hc_attn_base->d_ptr),
                d_spec_attn_pre_, d_spec_post_, d_spec_comb_, M, H, cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters, stream_);
            launch_hc_pre_rmsnorm_q8_1(d_spec_x_a_, d_pre_mix_, reinterpret_cast<const float*>(lw1.attn_norm->d_ptr),
                d_cur_f32_, d_cur_q8_1_, M, H, cfg.rms_norm_eps, stream_);

            launch_dense_gemv_multi(lw1.wq_a->d_ptr, lw1.wq_a->type, d_cur_q8_1_, d_qr_f32_, M, cfg.q_lora_rank, H, stream_);
            launch_rmsnorm_q8_1(d_qr_f32_, reinterpret_cast<const float*>(lw1.attn_q_a_norm->d_ptr),
                d_qr_f32_, d_qr_q8_1_, M, cfg.q_lora_rank, cfg.rms_norm_eps, stream_);
            launch_dense_gemv_multi(lw1.wq_b->d_ptr, lw1.wq_b->type, d_qr_q8_1_, d_q_f32_,
                M, cfg.n_heads * cfg.head_dim_k, cfg.q_lora_rank, stream_);
            launch_rope_inplace(d_q_f32_, d_pos_, M, cfg.n_heads, cfg.head_dim_k, rp1, true, stream_);

            launch_dense_gemv_multi(lw1.wkv->d_ptr, lw1.wkv->type, d_cur_q8_1_, d_kv_f32_, M, cfg.head_dim_k, H, stream_);
            launch_rmsnorm_q8_1(d_kv_f32_, reinterpret_cast<const float*>(lw1.attn_kv_norm->d_ptr),
                d_kv_f32_, nullptr, M, cfg.head_dim_k, cfg.rms_norm_eps, stream_);
            launch_rope_inplace(d_kv_f32_, d_pos_, M, 1, cfg.head_dim_k, rp1, true, stream_);
            launch_store_raw_kv(d_kv_f32_, d_pos_, d_spec_raw_kv_, M, cfg.head_dim_k, stream_);

            half* comp_kv_next = nullptr;
            const int32_t* spec_tk_idx = nullptr;
            const int32_t* spec_tk_cnt = nullptr;
            if (ratio1 > 0) {
                const int src1 = kv.kv_source_id[next_il];
                comp_kv_next = kv.d_comp_kv + kv.comp_src_offset[src1];
                const int max_vis1 = (max_pos_in_batch + 1) / ratio1;
                if (max_vis1 <= cfg.indexer_top_k) {
                    launch_indexer_topk(nullptr, nullptr, nullptr, d_pos_,
                        d_spec_topk_idx_, d_spec_topk_cnt_, M, ratio1,
                        cfg.indexer_heads, cfg.indexer_head_dim, cfg.indexer_top_k, max_pos_in_batch, stream_);
                    spec_tk_idx = d_spec_topk_idx_;
                    spec_tk_cnt = d_spec_topk_cnt_;
                } else if (kv.is_idx_src_layer[next_il]) {
                    half* idx_k1 = kv.d_idx_k + kv.idx_src_offset[src1];
                    launch_dense_gemv_multi(lw1.idx_q_b->d_ptr, lw1.idx_q_b->type, d_qr_q8_1_, d_idx_q_f32_,
                        M, cfg.indexer_heads * cfg.indexer_head_dim, cfg.q_lora_rank, stream_);
                    launch_rope_inplace(d_idx_q_f32_, d_pos_, M, cfg.indexer_heads, cfg.indexer_head_dim, rope_idx_, true, stream_);
                    launch_bf16_gemv(reinterpret_cast<const __nv_bfloat16*>(lw1.idx_proj->d_ptr),
                        d_cur_f32_, d_idx_w_f32_, M, cfg.indexer_heads, H, idx_w_scale, stream_);
                    launch_indexer_topk(d_idx_q_f32_, d_idx_w_f32_, idx_k1, d_pos_,
                        d_spec_topk_idx_, d_spec_topk_cnt_, M, ratio1,
                        cfg.indexer_heads, cfg.indexer_head_dim, cfg.indexer_top_k, max_pos_in_batch, stream_);
                    spec_tk_idx = d_spec_topk_idx_;
                    spec_tk_cnt = d_spec_topk_cnt_;
                } else {
                    spec_tk_idx = kv.d_topk_idx;
                    spec_tk_cnt = kv.d_topk_count;
                }
            }
            launch_dsv41_mqa_attn_derope_q8_1(d_q_f32_, d_spec_raw_kv_, comp_kv_next,
                spec_tk_idx, spec_tk_cnt,
                reinterpret_cast<const float*>(lw1.attn_sinks->d_ptr), d_pos_, nullptr, d_attn_out_q8_1_,
                M, cfg.n_heads, cfg.sliding_window, ratio1, rp1, stream_);
            launch_grouped_wo_a(lw1.wo_a->d_ptr, lw1.wo_a->type, d_attn_out_q8_1_, d_wo_a_f32_,
                M, cfg.o_group_count, cfg.o_lora_rank, group_K, stream_);
            launch_quantize_q8_1(d_wo_a_f32_, d_wo_a_q8_1_, M, oa_dim, stream_);
            launch_dense_gemv_multi(lw1.wo_b->d_ptr, lw1.wo_b->type, d_wo_a_q8_1_, d_attn_out_f32_, M, H, oa_dim, stream_);
            launch_hc_post(d_attn_out_f32_, d_spec_x_a_, d_spec_post_, d_spec_comb_, d_spec_x_b_, M, H, stream_);
            launch_hc_pre_rmsnorm_q8_1(d_spec_x_b_, d_spec_attn_pre_, reinterpret_cast<const float*>(lw1.ffn_norm->d_ptr),
                d_cur_f32_, d_cur_q8_1_, M, H, cfg.rms_norm_eps, stream_);

            moe_.launch_spec_collect_la_misses(
                next_il, d_cur_f32_,
                reinterpret_cast<const __nv_bfloat16*>(lw1.ffn_gate_inp->d_ptr),
                reinterpret_cast<const float*>(lw1.exp_probs_b->d_ptr),
                M, stream_);
            return true;
        };

        if (trace_pre_moe_) {
            trace_pre_moe_(il, M, d_cur_f32_, stream_);
        }
        if (!moe_.forward_layer_with_overlap_and_spec(
                il,
                reinterpret_cast<const __nv_bfloat16*>(lw.ffn_gate_inp->d_ptr),
                reinterpret_cast<const float*>(lw.exp_probs_b->d_ptr),
                d_cur_f32_, d_moe_out_f32_, M, clamp_exp, stream_, run_shexp, run_spec_la)) {
            moe_.set_mid_trim_context(nullptr, 0);
            return false;
        }
        if (trace_post_moe_) {
            trace_post_moe_(il, M, moe_.dev_top_ids(), stream_);
        }
        // Apply Mid-Flight Speculative Trim for subsequent layers and post-MoE residual
        if (moe_.last_effective_m() > 0 && moe_.last_effective_m() < M) {
            M = moe_.last_effective_m();
            h_pos.resize(static_cast<size_t>(M));
        }

        if (use_parallel_shexp) {
            cudaStreamWaitEvent(stream_, ev_shexp_done_, 0);
        }
        launch_vec_add(d_moe_out_f32_, d_shexp_out_f32_, d_ffn_out_f32_, M * H, stream_);
        launch_hc_post(d_ffn_out_f32_, d_x_cur, d_post_, d_comb_, d_x_alt, M, H, stream_);
        std::swap(d_x_cur, d_x_alt);
        if (do_prof) {
            cudaStreamSynchronize(stream_);
            out_timing->ffn_moe_ms += ms_since(tf);
        }
    }

    // Optional post-final-layer extraction (layer_id == L)
    for (size_t ei = 0; ei < extract_layers_.size(); ++ei) {
        if (extract_layers_[ei] == L) {
            const dim3 egrid((H + 255) / 256, M, 1);
            kernel_hc_mean_extract<<<egrid, 256, 0, stream_>>>(d_x_cur, ext_vec[ei], M, H);
        }
    }

    // 3. 最終出力: Layer 39 FFN の d_pre_mix_ で hc_out -> output_norm -> Q6_K LM Head
    const auto tl = std::chrono::steady_clock::now();
    const int max_out_cap = (custom_logits_out != nullptr && custom_logits_cap > 0)
                          ? custom_logits_cap : kMaxSpecVerifyTokens;
    float* dst_logits = (custom_logits_out != nullptr && custom_logits_cap > 0)
                      ? custom_logits_out : d_logits_;
    const int n_out = compute_all_logits ? std::min(M, max_out_cap) : 1;
    const int src_tok0 = compute_all_logits ? 0 : (M - 1);

    launch_hc_pre_rmsnorm_q8_1(
        d_x_cur + static_cast<size_t>(src_tok0) * kHcStreamCount * H,
        d_pre_mix_ + static_cast<size_t>(src_tok0) * kHcStreamCount,
        reinterpret_cast<const float*>(output_norm_->d_ptr),
        d_cur_f32_, d_cur_q8_1_, n_out, H, cfg.rms_norm_eps, stream_);

    launch_dense_gemv_multi(output_w_->d_ptr, output_w_->type,
                            d_cur_q8_1_, dst_logits, n_out, cfg.n_vocab, H, stream_);

    cudaStreamSynchronize(stream_);
    moe_.set_mid_trim_context(nullptr, 0);
    if (out_effective_m != nullptr) {
        *out_effective_m = M;
    }
    if (do_prof) {
        out_timing->lm_head_ms += ms_since(tl);
        out_timing->total_ms = ms_since(t_start);
    }
    return true;
}


bool Ds41GpuModel::verify_sequence_surprisal(
    const std::vector<int32_t>& prompt_ids,
    const std::vector<int32_t>& draft_ids,
    SurprisalVerifyResult& out) {

    out = SurprisalVerifyResult{};
    const int n_p = static_cast<int>(prompt_ids.size());
    const int n_d = static_cast<int>(draft_ids.size());
    if (n_p <= 0 || n_d <= 0) return false;

    const ModelConfig& cfg = store_.config();
    const int V = cfg.n_vocab;
    set_active_slot(0);
    reset_sequence_slot(0);

    out.argmax_ids.resize(static_cast<size_t>(n_d), 0);
    out.delta.resize(static_cast<size_t>(n_d), 0.0f);
    out.prob.resize(static_cast<size_t>(n_d), 0.0f);

    const int chunk_cap = (d_batched_logits_ != nullptr && batched_logits_cap_ > 0)
                        ? batched_logits_cap_ : kMaxSpecVerifyTokens;
    float* logit_buf = (d_batched_logits_ != nullptr && batched_logits_cap_ > 0)
                     ? d_batched_logits_ : d_logits_;

    int32_t* d_tgt = nullptr;
    int32_t* d_arg = nullptr;
    float*   d_del = nullptr;
    float*   d_prb = nullptr;
    if (cudaMalloc(&d_tgt, static_cast<size_t>(chunk_cap) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_arg, static_cast<size_t>(chunk_cap) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_del, static_cast<size_t>(chunk_cap) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_prb, static_cast<size_t>(chunk_cap) * sizeof(float)) != cudaSuccess) {
        if (d_tgt) cudaFree(d_tgt);
        if (d_arg) cudaFree(d_arg);
        if (d_del) cudaFree(d_del);
        if (d_prb) cudaFree(d_prb);
        return false;
    }

    auto eval_logits = [&](const float* d_lg, const int32_t* h_tgts, int cnt, int out_off) {
        cudaMemcpyAsync(d_tgt, h_tgts, static_cast<size_t>(cnt) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        kernel_surprisal_deficit_batch<<<cnt, 256, 0, stream_>>>(d_lg, d_tgt, d_arg, d_del, d_prb, cnt, V);
        cudaMemcpyAsync(out.argmax_ids.data() + out_off, d_arg, static_cast<size_t>(cnt) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        cudaMemcpyAsync(out.delta.data() + out_off,      d_del, static_cast<size_t>(cnt) * sizeof(float),   cudaMemcpyDeviceToHost, stream_);
        cudaMemcpyAsync(out.prob.data() + out_off,       d_prb, static_cast<size_t>(cnt) * sizeof(float),   cudaMemcpyDeviceToHost, stream_);
        cudaStreamSynchronize(stream_);
    };

    // 1) Prefill prompt -> row 0 logits predict draft_ids[0]
    const auto tp0 = std::chrono::steady_clock::now();
    if (!forward_tokens(prompt_ids, 0, false, nullptr)) {
        cudaFree(d_tgt); cudaFree(d_arg); cudaFree(d_del); cudaFree(d_prb);
        return false;
    }
    eval_logits(d_logits_, &draft_ids[0], 1, 0);
    out.prompt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

    // 2) Verify draft_ids[0 .. n_d-2] in high-M chunks -> row j predicts draft_ids[j+1]!
    const auto td0 = std::chrono::steady_clock::now();
    int off = 0;
    while (off < n_d - 1) {
        const int cnt = std::min(chunk_cap, (n_d - 1) - off);
        std::vector<int32_t> sub(draft_ids.begin() + off, draft_ids.begin() + off + cnt);
        if (!forward_tokens(sub, n_p + off, true, nullptr, nullptr, nullptr, logit_buf, chunk_cap)) {
            cudaFree(d_tgt); cudaFree(d_arg); cudaFree(d_del); cudaFree(d_prb);
            return false;
        }
        eval_logits(logit_buf, draft_ids.data() + off + 1, cnt, off + 1);
        off += cnt;
    }
    out.draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();

    cudaFree(d_tgt); cudaFree(d_arg); cudaFree(d_del); cudaFree(d_prb);
    return true;
}

int32_t Ds41GpuModel::argmax_logit_slot(int slot_id, int tok_idx) {
    const int V = store_.config().n_vocab;
    const int sid = (slot_id >= 0 && slot_id < kTieqMaxOooSlots) ? slot_id : 0;
    const float* lg = d_ooo_logits_[sid];
    kernel_argmax_f32<<<1, 256, 0, stream_>>>(lg + static_cast<size_t>(tok_idx) * V, d_argmax_out_, V);
    int32_t best = 0;
    cudaMemcpyAsync(&best, d_argmax_out_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);
    return best;
}

bool Ds41GpuModel::copy_logits_to_host_slot(int slot_id, int tok_idx, std::vector<float>& out_logits) {
    const int V = store_.config().n_vocab;
    const int sid = (slot_id >= 0 && slot_id < kTieqMaxOooSlots) ? slot_id : 0;
    const float* lg = d_ooo_logits_[sid];
    out_logits.resize(static_cast<size_t>(V));
    return cudaMemcpy(out_logits.data(), lg + static_cast<size_t>(tok_idx) * V,
                      static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}


bool Ds41GpuModel::forward_tokens_batched_nslot(
    const int* active_slots,
    int n_active,
    const OooSlotInput* inputs) {

    if (n_active <= 0 || n_active > n_kv_slots_) return false;
    engram_.drain_prefetch();

    const ModelConfig& cfg = store_.config();
    const int L = cfg.n_layers;
    const int H = cfg.n_embd;
    const int oa_dim = cfg.o_group_count * cfg.o_lora_rank;
    const int group_K = (cfg.n_heads / cfg.o_group_count) * cfg.head_dim_k;
    const float idx_w_scale = 1.0f / std::sqrt(static_cast<float>(cfg.indexer_head_dim * cfg.indexer_heads));

    int tok_off[kTieqMaxOooSlots] = {};
    int slot_m[kTieqMaxOooSlots]  = {};
    int max_pos[kTieqMaxOooSlots] = {};
    std::vector<int32_t> slot_pos[kTieqMaxOooSlots];
    std::vector<int32_t> flat_toks;
    std::vector<int32_t> flat_pos;

    int M_tot = 0;
    for (int i = 0; i < n_active; ++i) {
        const int s = active_slots[i];
        if (s < 0 || s >= n_kv_slots_) return false;
        const int Mi = static_cast<int>(inputs[i].token_ids.size());
        if (Mi <= 0 || Mi > kMaxSpecVerifyTokens) return false;
        tok_off[i] = M_tot;
        slot_m[i]  = Mi;
        max_pos[i] = inputs[i].start_pos + Mi - 1;
        M_tot += Mi;

        auto& hist = token_histories_[s];
        if (static_cast<size_t>(inputs[i].start_pos + Mi) > hist.size()) {
            hist.resize(static_cast<size_t>(inputs[i].start_pos + Mi), -1);
        }
        slot_pos[i].resize(static_cast<size_t>(Mi));
        for (int m = 0; m < Mi; ++m) {
            const int32_t tid = inputs[i].token_ids[static_cast<size_t>(m)];
            const int32_t pos = inputs[i].start_pos + m;
            hist[static_cast<size_t>(pos)] = tid;
            slot_pos[i][static_cast<size_t>(m)] = pos;
            flat_toks.push_back(tid);
            flat_pos.push_back(pos);
        }
        // Engram applied per-slot cleanly at layers 1 & 14 (no shared pf_active_ collision!)
    }
    if (M_tot <= 0 || M_tot > opts_.max_batch) return false;

    cudaMemcpyAsync(d_tok_ids_, flat_toks.data(), static_cast<size_t>(M_tot) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_pos_, flat_pos.data(), static_cast<size_t>(M_tot) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

    float* d_x_cur = d_x_hc_a_;
    float* d_x_alt = d_x_hc_b_;
    launch_embed_q8_0_to_hc(tok_embd_->d_ptr, d_tok_ids_, d_x_cur, d_pre_mix_, M_tot, H, stream_);

    moe_.set_mid_trim_context(nullptr, 0);

    // 40 層一括バッチ実行（密行列・Shared Expert・TIEQ-v3 MoE を全 B リクエストで 1 回だけ読込！）
    for (int il = 0; il < L; ++il) {
        const Ds41LayerWeights& lw = layers_[static_cast<size_t>(il)];

        // DSpark 抽出層 (37, 38, 39): 各スロットのスライスを d_extracted_slots_[s] へ分離抽出
        for (size_t ei = 0; ei < extract_layers_.size(); ++ei) {
            if (extract_layers_[ei] == il) {
                for (int i = 0; i < n_active; ++i) {
                    const int s = active_slots[i];
                    const int Mi = slot_m[i];
                    const dim3 egrid((H + 255) / 256, Mi, 1);
                    kernel_hc_mean_extract<<<egrid, 256, 0, stream_>>>(
                        d_x_cur + static_cast<size_t>(tok_off[i]) * kHcStreamCount * H,
                        d_extracted_slots_[s][ei], Mi, H);
                }
            }
        }

        // Engram (blk.1 / blk.14): スロットごとのトークン履歴に対して適用
        const int eg_idx = engram_.engram_index(il);
        if (eg_idx >= 0) {
            for (int i = 0; i < n_active; ++i) {
                const int s = active_slots[i];
                if (!engram_.apply_layer(
                        eg_idx, store_, token_histories_[s], slot_pos[i],
                        d_x_cur + static_cast<size_t>(tok_off[i]) * kHcStreamCount * H,
                        tok_embd_->d_ptr, stream_)) {
                    return false;
                }
                cudaStreamSynchronize(stream_);
            }
        }

        // Attention 前処理 + Q/KV 密射影（全 M_tot トークン一括 GEMM！）
        launch_hc_mix_sinkhorn(
            d_x_cur,
            reinterpret_cast<const float*>(lw.hc_attn_fn->d_ptr),
            reinterpret_cast<const float*>(lw.hc_attn_scale->d_ptr),
            reinterpret_cast<const float*>(lw.hc_attn_base->d_ptr),
            d_attn_pre_, d_post_, d_comb_,
            M_tot, H, cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters, stream_);

        launch_hc_pre_rmsnorm_q8_1(
            d_x_cur, d_pre_mix_, reinterpret_cast<const float*>(lw.attn_norm->d_ptr),
            d_cur_f32_, d_cur_q8_1_, M_tot, H, cfg.rms_norm_eps, stream_);

        const int ratio = kv_caches_[active_slots[0]].compress_ratio[il];
        const RopeParams& rp = (ratio == 0) ? rope_raw_ : rope_comp_;

        launch_dense_gemv_multi(lw.wq_a->d_ptr, lw.wq_a->type, d_cur_q8_1_, d_qr_f32_, M_tot, cfg.q_lora_rank, H, stream_);
        launch_rmsnorm_q8_1(d_qr_f32_, reinterpret_cast<const float*>(lw.attn_q_a_norm->d_ptr),
                            d_qr_f32_, d_qr_q8_1_, M_tot, cfg.q_lora_rank, cfg.rms_norm_eps, stream_);
        launch_dense_gemv_multi(lw.wq_b->d_ptr, lw.wq_b->type, d_qr_q8_1_, d_q_f32_,
                                M_tot, cfg.n_heads * cfg.head_dim_k, cfg.q_lora_rank, stream_);
        launch_rope_inplace(d_q_f32_, d_pos_, M_tot, cfg.n_heads, cfg.head_dim_k, rp, true, stream_);

        launch_dense_gemv_multi(lw.wkv->d_ptr, lw.wkv->type, d_cur_q8_1_, d_kv_f32_, M_tot, cfg.head_dim_k, H, stream_);
        launch_rmsnorm_q8_1(d_kv_f32_, reinterpret_cast<const float*>(lw.attn_kv_norm->d_ptr),
                            d_kv_f32_, nullptr, M_tot, cfg.head_dim_k, cfg.rms_norm_eps, stream_);
        launch_rope_inplace(d_kv_f32_, d_pos_, M_tot, 1, cfg.head_dim_k, rp, true, stream_);

        // Compressor / Indexer の密射影も全 M_tot 一括で 1 回だけ実行！
        const bool is_kv_src  = (ratio > 0) && kv_caches_[active_slots[0]].is_kv_source_layer[il];
        const bool is_idx_src = (ratio > 0) && kv_caches_[active_slots[0]].is_idx_src_layer[il];
        if (is_kv_src) {
            launch_bf16_gemv(reinterpret_cast<const __nv_bfloat16*>(lw.comp_wkv->d_ptr),
                             d_cur_f32_, d_comp_kv_tmp_, M_tot, cfg.head_dim_k, H, 1.0f, stream_);
            if (lw.comp_wgate != nullptr && ratio > 1) {
                launch_bf16_gemv(reinterpret_cast<const __nv_bfloat16*>(lw.comp_wgate->d_ptr),
                                 d_cur_f32_, d_comp_sc_tmp_, M_tot, cfg.head_dim_k, H, 1.0f, stream_);
            }
        }
        bool any_idx_q = false;
        if (is_idx_src) {
            for (int i = 0; i < n_active; ++i) {
                if ((max_pos[i] + 1) / ratio > cfg.indexer_top_k) { any_idx_q = true; break; }
            }
            if (any_idx_q) {
                launch_dense_gemv_multi(lw.idx_q_b->d_ptr, lw.idx_q_b->type, d_qr_q8_1_, d_idx_q_f32_,
                                        M_tot, cfg.indexer_heads * cfg.indexer_head_dim, cfg.q_lora_rank, stream_);
                launch_rope_inplace(d_idx_q_f32_, d_pos_, M_tot, cfg.indexer_heads, cfg.indexer_head_dim, rope_idx_, true, stream_);
                launch_bf16_gemv(reinterpret_cast<const __nv_bfloat16*>(lw.idx_proj->d_ptr),
                                 d_cur_f32_, d_idx_w_f32_, M_tot, cfg.indexer_heads, H, idx_w_scale, stream_);
            }
        }

        // KV 保存・圧縮更新・Indexer・MQA Attention のみ各スロットの KV キャッシュに対して個別実行
        for (int i = 0; i < n_active; ++i) {
            const int s   = active_slots[i];
            const int off = tok_off[i];
            const int Mi  = slot_m[i];
            Ds41KvCache& kv = kv_caches_[s];

            half* raw_kv_layer = kv.d_raw_kv + static_cast<size_t>(il) * kRawKvRingSlots * cfg.head_dim_k;
            launch_store_raw_kv(d_kv_f32_ + static_cast<size_t>(off) * cfg.head_dim_k,
                                d_pos_ + off, raw_kv_layer, Mi, cfg.head_dim_k, stream_);

            half* comp_kv_cache = nullptr;
            if (ratio > 0) {
                const int src_id = kv.kv_source_id[il];
                comp_kv_cache = kv.d_comp_kv + kv.comp_src_offset[src_id];
                half* idx_k_cache = kv.d_idx_k + kv.idx_src_offset[src_id];

                if (is_kv_src) {
                    const float* d_kv_in = d_comp_kv_tmp_ + static_cast<size_t>(off) * cfg.head_dim_k;
                    const float* d_sc_in = (lw.comp_wgate != nullptr && ratio > 1)
                                         ? (d_comp_sc_tmp_ + static_cast<size_t>(off) * cfg.head_dim_k)
                                         : d_kv_in;
                    float* ring_kv = kv.d_comp_state_kv + static_cast<size_t>(src_id) * kCompStateRingSlots * cfg.head_dim_k;
                    float* ring_sc = kv.d_comp_state_score + static_cast<size_t>(src_id) * kCompStateRingSlots * cfg.head_dim_k;
                    launch_comp_kv_update(
                        d_kv_in, d_sc_in, d_pos_ + off,
                        reinterpret_cast<const float*>(lw.comp_norm->d_ptr),
                        lw.idx_k ? reinterpret_cast<const __nv_bfloat16*>(lw.idx_k->d_ptr) : nullptr,
                        lw.idx_k_norm ? reinterpret_cast<const float*>(lw.idx_k_norm->d_ptr) : nullptr,
                        ring_kv, ring_sc, comp_kv_cache, lw.idx_k ? idx_k_cache : nullptr,
                        Mi, ratio, cfg.head_dim_k, cfg.indexer_head_dim,
                        cfg.rms_norm_eps, rope_comp_, rope_idx_, stream_);
                }
                if (is_idx_src) {
                    launch_indexer_topk(
                        d_idx_q_f32_ + static_cast<size_t>(off) * cfg.indexer_heads * cfg.indexer_head_dim,
                        d_idx_w_f32_ + static_cast<size_t>(off) * cfg.indexer_heads,
                        idx_k_cache, d_pos_ + off,
                        kv.d_topk_idx, kv.d_topk_count,
                        Mi, ratio, cfg.indexer_heads, cfg.indexer_head_dim,
                        cfg.indexer_top_k, max_pos[i], stream_);
                }
            }

            launch_dsv41_mqa_attn_derope_q8_1(
                d_q_f32_ + static_cast<size_t>(off) * cfg.n_heads * cfg.head_dim_k,
                raw_kv_layer, comp_kv_cache,
                (ratio > 0) ? kv.d_topk_idx : nullptr,
                (ratio > 0) ? kv.d_topk_count : nullptr,
                reinterpret_cast<const float*>(lw.attn_sinks->d_ptr),
                d_pos_ + off, nullptr,
                d_attn_out_q8_1_ + static_cast<size_t>(off) * cfg.n_heads * (cfg.head_dim_k >> 5),
                Mi, cfg.n_heads, cfg.sliding_window, ratio, rp, stream_);
        }

        // O-proj + Attention Post + FFN Mix + FFN Norm（全 M_tot 一括 GEMM！）
        launch_grouped_wo_a(lw.wo_a->d_ptr, lw.wo_a->type, d_attn_out_q8_1_, d_wo_a_f32_,
                            M_tot, cfg.o_group_count, cfg.o_lora_rank, group_K, stream_);
        launch_quantize_q8_1(d_wo_a_f32_, d_wo_a_q8_1_, M_tot, oa_dim, stream_);
        launch_dense_gemv_multi(lw.wo_b->d_ptr, lw.wo_b->type, d_wo_a_q8_1_, d_attn_out_f32_, M_tot, H, oa_dim, stream_);

        launch_hc_post(d_attn_out_f32_, d_x_cur, d_post_, d_comb_, d_x_alt, M_tot, H, stream_);
        std::swap(d_x_cur, d_x_alt);

        launch_hc_mix_sinkhorn(
            d_x_cur,
            reinterpret_cast<const float*>(lw.hc_ffn_fn->d_ptr),
            reinterpret_cast<const float*>(lw.hc_ffn_scale->d_ptr),
            reinterpret_cast<const float*>(lw.hc_ffn_base->d_ptr),
            d_pre_mix_, d_post_, d_comb_,
            M_tot, H, cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters, stream_);

        launch_hc_pre_rmsnorm_q8_1(
            d_x_cur, d_attn_pre_, reinterpret_cast<const float*>(lw.ffn_norm->d_ptr),
            d_cur_f32_, d_cur_q8_1_, M_tot, H, cfg.rms_norm_eps, stream_);

        // Shared Expert + Routed TIEQ-v3 MoE（全 M_tot 一括バケット融合実行！）
        const float clamp_exp = (il < static_cast<int>(cfg.swiglu_clamp_exp.size())) ? cfg.swiglu_clamp_exp[il] : 10.0f;
        const float clamp_sh  = (il < static_cast<int>(cfg.swiglu_clamp_shexp.size())) ? cfg.swiglu_clamp_shexp[il] : 10.0f;
        auto run_shexp = [&]() {
            launch_fused_shexp_glu(lw.shexp_gate->d_ptr, lw.shexp_up->d_ptr, lw.shexp_up->type,
                                   d_cur_q8_1_, d_shexp_mid_f32_, M_tot, cfg.n_ff_exp, H, clamp_sh, stream_);
            launch_quantize_q8_1(d_shexp_mid_f32_, d_shexp_mid_q8_1_, M_tot, cfg.n_ff_exp, stream_);
            launch_dense_gemv_multi(lw.shexp_down->d_ptr, lw.shexp_down->type,
                                    d_shexp_mid_q8_1_, d_shexp_out_f32_, M_tot, H, cfg.n_ff_exp, stream_);
        };
        if (!moe_.forward_layer_with_overlap(
                il,
                reinterpret_cast<const __nv_bfloat16*>(lw.ffn_gate_inp->d_ptr),
                reinterpret_cast<const float*>(lw.exp_probs_b->d_ptr),
                d_cur_f32_, d_moe_out_f32_, M_tot, clamp_exp, stream_, run_shexp)) {
            return false;
        }

        launch_vec_add(d_moe_out_f32_, d_shexp_out_f32_, d_ffn_out_f32_, M_tot * H, stream_);
        launch_hc_post(d_ffn_out_f32_, d_x_cur, d_post_, d_comb_, d_x_alt, M_tot, H, stream_);
        std::swap(d_x_cur, d_x_alt);
    }

    // Optional post-final-layer extraction (layer_id == L)
    for (size_t ei = 0; ei < extract_layers_.size(); ++ei) {
        if (extract_layers_[ei] == L) {
            for (int i = 0; i < n_active; ++i) {
                const int s = active_slots[i];
                const int Mi = slot_m[i];
                const dim3 egrid((H + 255) / 256, Mi, 1);
                kernel_hc_mean_extract<<<egrid, 256, 0, stream_>>>(
                    d_x_cur + static_cast<size_t>(tok_off[i]) * kHcStreamCount * H,
                    d_extracted_slots_[s][ei], Mi, H);
            }
        }
    }

    // 最終出力: 全 M_tot 一括 output_norm + Q6_K LM Head (1.3 GiB を全リクエストで 1 回だけ読込！)
    launch_hc_pre_rmsnorm_q8_1(
        d_x_cur, d_pre_mix_, reinterpret_cast<const float*>(output_norm_->d_ptr),
        d_cur_f32_, d_cur_q8_1_, M_tot, H, cfg.rms_norm_eps, stream_);

    if (d_batched_logits_ != nullptr && M_tot <= batched_logits_cap_) {
        launch_dense_gemv_multi(output_w_->d_ptr, output_w_->type,
                                d_cur_q8_1_, d_batched_logits_, M_tot, cfg.n_vocab, H, stream_);
        for (int i = 0; i < n_active; ++i) {
            const int s = active_slots[i];
            cudaMemcpyAsync(d_ooo_logits_[s],
                            d_batched_logits_ + static_cast<size_t>(tok_off[i]) * cfg.n_vocab,
                            static_cast<size_t>(slot_m[i]) * cfg.n_vocab * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream_);
        }
    } else {
        for (int i = 0; i < n_active; ++i) {
            const int s = active_slots[i];
            launch_dense_gemv_multi(output_w_->d_ptr, output_w_->type,
                                    d_cur_q8_1_ + static_cast<size_t>(tok_off[i]) * (H >> 5),
                                    d_ooo_logits_[s], slot_m[i], cfg.n_vocab, H, stream_);
        }
    }
    cudaStreamSynchronize(stream_);
    return true;
}

bool Ds41GpuModel::forward_tokens_interleaved_2slot(
    const OooSlotInput inputs[2],
    OooRunStats* out_stats) {
    const int ids[2] = {0, 1};
    return forward_tokens_interleaved_nslot(ids, 2, inputs, out_stats);
}

bool Ds41GpuModel::forward_tokens_interleaved_nslot(
    const int* active_slots,
    int n_active,
    const OooSlotInput* inputs,
    OooRunStats* out_stats,
    const OooContinuousCallbacks* cont) {

    if (n_active <= 0 || n_active > kTieqMaxOooSlots) return false;

    const ModelConfig& cfg = store_.config();
    const int L = cfg.n_layers;
    const int H = cfg.n_embd;
    const int oa_dim = cfg.o_group_count * cfg.o_lora_rank;
    const int group_K = (cfg.n_heads / cfg.o_group_count) * cfg.head_dim_k;
    const float idx_w_scale = 1.0f / std::sqrt(static_cast<float>(cfg.indexer_head_dim * cfg.indexer_heads));

    const auto t0 = std::chrono::steady_clock::now();
    if (out_stats != nullptr) *out_stats = OooRunStats{};

    engram_.drain_prefetch();
    moe_.drain_lookahead();

    int M[kTieqMaxOooSlots] = {};
    int max_pos[kTieqMaxOooSlots] = {};
    std::vector<int32_t> slot_tok_ids[kTieqMaxOooSlots];
    std::vector<int32_t> h_pos[kTieqMaxOooSlots];
    float* d_cur[kTieqMaxOooSlots] = {};
    float* d_alt[kTieqMaxOooSlots] = {};
    int cur_il[kTieqMaxOooSlots] = {};
    std::chrono::steady_clock::time_point slot_round_t0[kTieqMaxOooSlots];
    enum class SlotPhase { kNeedInitialDraft, kReady, kWaitingIo, kNeedLmHead, kNeedVerifyDraft, kDone };
    SlotPhase phase[kTieqMaxOooSlots];
    for (int s = 0; s < kTieqMaxOooSlots; ++s) {
        d_cur[s] = d_ooo_x_a_[s];
        d_alt[s] = d_ooo_x_b_[s];
        phase[s] = SlotPhase::kDone;
        slot_round_t0[s] = t0;
    }
    TieqOooMissState miss_st[kTieqMaxOooSlots];

    auto prepare_slot_round = [&](int s, const OooSlotInput& inp) -> bool {
        const int m_new = static_cast<int>(inp.token_ids.size());
        if (m_new <= 0 || m_new > kGpuFusedMaxM) return false;
        M[s] = m_new;
        cur_il[s] = 0;
        d_cur[s] = d_ooo_x_a_[s];
        d_alt[s] = d_ooo_x_b_[s];
        miss_st[s] = TieqOooMissState{};
        slot_tok_ids[s] = inp.token_ids;
        auto& hist = slot_hist(s);
        if (static_cast<size_t>(inp.start_pos + m_new) > hist.size()) {
            hist.resize(static_cast<size_t>(inp.start_pos + m_new), -1);
        }
        h_pos[s].resize(static_cast<size_t>(m_new));
        for (int m = 0; m < m_new; ++m) {
            hist[static_cast<size_t>(inp.start_pos + m)] = slot_tok_ids[s][static_cast<size_t>(m)];
            h_pos[s][static_cast<size_t>(m)] = inp.start_pos + m;
        }
        max_pos[s] = inp.start_pos + m_new - 1;
        cudaMemcpyAsync(d_ooo_tok_ids_[s], slot_tok_ids[s].data(), static_cast<size_t>(m_new) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_ooo_pos_[s], h_pos[s].data(), static_cast<size_t>(m_new) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        launch_embed_q8_0_to_hc(tok_embd_->d_ptr, d_ooo_tok_ids_[s], d_cur[s], d_ooo_pre_[s], m_new, H, stream_);
        slot_round_t0[s] = std::chrono::steady_clock::now();
        phase[s] = SlotPhase::kReady;
        return true;
    };

    if (cont != nullptr) {
        for (int i = 0; i < n_active; ++i) {
            const int s = active_slots[i];
            if (s < 0 || s >= kTieqMaxOooSlots) return false;
            phase[s] = SlotPhase::kNeedInitialDraft;
        }
    } else {
        if (inputs == nullptr) return false;
        for (int i = 0; i < n_active; ++i) {
            const int s = active_slots[i];
            if (s < 0 || s >= kTieqMaxOooSlots) return false;
            if (!prepare_slot_round(s, inputs[i])) return false;
        }
    }

    int last_advanced_idx = n_active - 1;
    int ooo_switches      = 0;
    double all_wait_ms    = 0.0;
    int all_wait_events   = 0;
    int draft_overlaps    = 0;
    int draft_total       = 0;

    auto any_not_done = [&]() -> bool {
        for (int i = 0; i < n_active; ++i) {
            if (phase[active_slots[i]] != SlotPhase::kDone) return true;
        }
        return false;
    };

    while (any_not_done()) {
        int ready_io_s = -1;
        int ready_io_i = -1;
        for (int k = 1; k <= n_active; ++k) {
            const int i = (last_advanced_idx + k) % n_active;
            const int s = active_slots[i];
            if (phase[s] == SlotPhase::kWaitingIo && moe_.ooo_is_io_ready(s, miss_st[s])) {
                ready_io_s = s;
                ready_io_i = i;
                break;
            }
        }
        if (ready_io_s >= 0) {
            const int s = ready_io_s;
            const int il = cur_il[s];
            const float clamp_exp = (il < static_cast<int>(cfg.swiglu_clamp_exp.size())) ? cfg.swiglu_clamp_exp[il] : 10.0f;
            moe_.ooo_layer_finish_after_io(s, il, d_moe_out_f32_, M[s], clamp_exp, stream_, miss_st[s]);
            launch_vec_add(d_moe_out_f32_, d_ooo_shexp_out_[s], d_ffn_out_f32_, M[s] * H, stream_);
            launch_hc_post(d_ffn_out_f32_, d_cur[s], d_ooo_post_[s], d_ooo_comb_[s], d_alt[s], M[s], H, stream_);
            std::swap(d_cur[s], d_alt[s]);
            ++cur_il[s];
            phase[s] = (cur_il[s] >= L) ? SlotPhase::kNeedLmHead : SlotPhase::kReady;
            last_advanced_idx = ready_io_i;
            continue;
        }

        int pick_s = -1;
        int pick_i = -1;
        for (int k = 1; k <= n_active; ++k) {
            const int i = (last_advanced_idx + k) % n_active;
            const int s = active_slots[i];
            if (phase[s] == SlotPhase::kReady) {
                pick_s = s;
                pick_i = i;
                break;
            }
        }

        if (pick_s >= 0) {
            const int s  = pick_s;
            const int il = cur_il[s];
            const Ds41LayerWeights& lw = layers_[static_cast<size_t>(il)];
            Ds41KvCache& kv = slot_kv(s);
            auto& hist = slot_hist(s);
            auto& ext_vec = d_extracted_slots_[s];

            for (size_t ei = 0; ei < extract_layers_.size(); ++ei) {
                if (extract_layers_[ei] == il) {
                    const dim3 egrid((H + 255) / 256, M[s], 1);
                    kernel_hc_mean_extract<<<egrid, 256, 0, stream_>>>(d_cur[s], ext_vec[ei], M[s], H);
                }
            }

            const int eg_idx = engram_.engram_index(il);
            if (eg_idx >= 0) {
                if (!engram_.apply_layer(eg_idx, store_, hist, h_pos[s], d_cur[s], tok_embd_->d_ptr, stream_)) {
                    return false;
                }
            }

            launch_hc_mix_sinkhorn(d_cur[s],
                reinterpret_cast<const float*>(lw.hc_attn_fn->d_ptr),
                reinterpret_cast<const float*>(lw.hc_attn_scale->d_ptr),
                reinterpret_cast<const float*>(lw.hc_attn_base->d_ptr),
                d_ooo_attn_pre_[s], d_ooo_post_[s], d_ooo_comb_[s],
                M[s], H, cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters, stream_);
            launch_hc_pre_rmsnorm_q8_1(d_cur[s], d_ooo_pre_[s], reinterpret_cast<const float*>(lw.attn_norm->d_ptr),
                d_cur_f32_, d_cur_q8_1_, M[s], H, cfg.rms_norm_eps, stream_);

            const int ratio = kv.compress_ratio[il];
            const RopeParams& rp = (ratio == 0) ? rope_raw_ : rope_comp_;
            launch_dense_gemv_multi(lw.wq_a->d_ptr, lw.wq_a->type, d_cur_q8_1_, d_qr_f32_, M[s], cfg.q_lora_rank, H, stream_);
            launch_rmsnorm_q8_1(d_qr_f32_, reinterpret_cast<const float*>(lw.attn_q_a_norm->d_ptr),
                d_qr_f32_, d_qr_q8_1_, M[s], cfg.q_lora_rank, cfg.rms_norm_eps, stream_);
            launch_dense_gemv_multi(lw.wq_b->d_ptr, lw.wq_b->type, d_qr_q8_1_, d_q_f32_,
                M[s], cfg.n_heads * cfg.head_dim_k, cfg.q_lora_rank, stream_);
            launch_rope_inplace(d_q_f32_, d_ooo_pos_[s], M[s], cfg.n_heads, cfg.head_dim_k, rp, true, stream_);

            launch_dense_gemv_multi(lw.wkv->d_ptr, lw.wkv->type, d_cur_q8_1_, d_kv_f32_, M[s], cfg.head_dim_k, H, stream_);
            launch_rmsnorm_q8_1(d_kv_f32_, reinterpret_cast<const float*>(lw.attn_kv_norm->d_ptr),
                d_kv_f32_, nullptr, M[s], cfg.head_dim_k, cfg.rms_norm_eps, stream_);
            launch_rope_inplace(d_kv_f32_, d_ooo_pos_[s], M[s], 1, cfg.head_dim_k, rp, true, stream_);

            half* raw_kv_layer = kv.d_raw_kv + static_cast<size_t>(il) * kRawKvRingSlots * cfg.head_dim_k;
            launch_store_raw_kv(d_kv_f32_, d_ooo_pos_[s], raw_kv_layer, M[s], cfg.head_dim_k, stream_);

            half* comp_kv_cache = nullptr;
            if (ratio > 0) {
                const int src_id = kv.kv_source_id[il];
                comp_kv_cache = kv.d_comp_kv + kv.comp_src_offset[src_id];
                half* idx_k_cache = kv.d_idx_k + kv.idx_src_offset[src_id];
                if (kv.is_kv_source_layer[il]) {
                    launch_bf16_gemv(reinterpret_cast<const __nv_bfloat16*>(lw.comp_wkv->d_ptr),
                        d_cur_f32_, d_comp_kv_tmp_, M[s], cfg.head_dim_k, H, 1.0f, stream_);
                    const float* d_score_in = d_comp_kv_tmp_;
                    if (lw.comp_wgate != nullptr && ratio > 1) {
                        launch_bf16_gemv(reinterpret_cast<const __nv_bfloat16*>(lw.comp_wgate->d_ptr),
                            d_cur_f32_, d_comp_sc_tmp_, M[s], cfg.head_dim_k, H, 1.0f, stream_);
                        d_score_in = d_comp_sc_tmp_;
                    }
                    float* ring_kv = kv.d_comp_state_kv + static_cast<size_t>(src_id) * kCompStateRingSlots * cfg.head_dim_k;
                    float* ring_sc = kv.d_comp_state_score + static_cast<size_t>(src_id) * kCompStateRingSlots * cfg.head_dim_k;
                    launch_comp_kv_update(d_comp_kv_tmp_, d_score_in, d_ooo_pos_[s],
                        reinterpret_cast<const float*>(lw.comp_norm->d_ptr),
                        lw.idx_k ? reinterpret_cast<const __nv_bfloat16*>(lw.idx_k->d_ptr) : nullptr,
                        lw.idx_k_norm ? reinterpret_cast<const float*>(lw.idx_k_norm->d_ptr) : nullptr,
                        ring_kv, ring_sc, comp_kv_cache, lw.idx_k ? idx_k_cache : nullptr,
                        M[s], ratio, cfg.head_dim_k, cfg.indexer_head_dim, cfg.rms_norm_eps, rope_comp_, rope_idx_, stream_);
                }
                if (kv.is_idx_src_layer[il]) {
                    const int max_vis = (max_pos[s] + 1) / ratio;
                    if (max_vis > cfg.indexer_top_k) {
                        launch_dense_gemv_multi(lw.idx_q_b->d_ptr, lw.idx_q_b->type, d_qr_q8_1_, d_idx_q_f32_,
                            M[s], cfg.indexer_heads * cfg.indexer_head_dim, cfg.q_lora_rank, stream_);
                        launch_rope_inplace(d_idx_q_f32_, d_ooo_pos_[s], M[s], cfg.indexer_heads, cfg.indexer_head_dim, rope_idx_, true, stream_);
                        launch_bf16_gemv(reinterpret_cast<const __nv_bfloat16*>(lw.idx_proj->d_ptr),
                            d_cur_f32_, d_idx_w_f32_, M[s], cfg.indexer_heads, H, idx_w_scale, stream_);
                    }
                    launch_indexer_topk(d_idx_q_f32_, d_idx_w_f32_, idx_k_cache, d_ooo_pos_[s],
                        kv.d_topk_idx, kv.d_topk_count, M[s], ratio, cfg.indexer_heads, cfg.indexer_head_dim,
                        cfg.indexer_top_k, max_pos[s], stream_);
                }
            }

            launch_dsv41_mqa_attn_derope_q8_1(d_q_f32_, raw_kv_layer, comp_kv_cache,
                (ratio > 0) ? kv.d_topk_idx : nullptr, (ratio > 0) ? kv.d_topk_count : nullptr,
                reinterpret_cast<const float*>(lw.attn_sinks->d_ptr), d_ooo_pos_[s], nullptr, d_attn_out_q8_1_,
                M[s], cfg.n_heads, cfg.sliding_window, ratio, rp, stream_);
            launch_grouped_wo_a(lw.wo_a->d_ptr, lw.wo_a->type, d_attn_out_q8_1_, d_wo_a_f32_,
                M[s], cfg.o_group_count, cfg.o_lora_rank, group_K, stream_);
            launch_quantize_q8_1(d_wo_a_f32_, d_wo_a_q8_1_, M[s], oa_dim, stream_);
            launch_dense_gemv_multi(lw.wo_b->d_ptr, lw.wo_b->type, d_wo_a_q8_1_, d_attn_out_f32_, M[s], H, oa_dim, stream_);
            launch_hc_post(d_attn_out_f32_, d_cur[s], d_ooo_post_[s], d_ooo_comb_[s], d_alt[s], M[s], H, stream_);
            std::swap(d_cur[s], d_alt[s]);

            // FFN mHC + Shared Expert (per-slot output!) + 非ブロッキング MoE Hit 起動
            launch_hc_mix_sinkhorn(d_cur[s],
                reinterpret_cast<const float*>(lw.hc_ffn_fn->d_ptr),
                reinterpret_cast<const float*>(lw.hc_ffn_scale->d_ptr),
                reinterpret_cast<const float*>(lw.hc_ffn_base->d_ptr),
                d_ooo_pre_[s], d_ooo_post_[s], d_ooo_comb_[s],
                M[s], H, cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters, stream_);
            launch_hc_pre_rmsnorm_q8_1(d_cur[s], d_ooo_attn_pre_[s], reinterpret_cast<const float*>(lw.ffn_norm->d_ptr),
                d_cur_f32_, d_cur_q8_1_, M[s], H, cfg.rms_norm_eps, stream_);

            const float clamp_exp = (il < static_cast<int>(cfg.swiglu_clamp_exp.size())) ? cfg.swiglu_clamp_exp[il] : 10.0f;
            const float clamp_sh  = (il < static_cast<int>(cfg.swiglu_clamp_shexp.size())) ? cfg.swiglu_clamp_shexp[il] : 10.0f;
            launch_fused_shexp_glu(lw.shexp_gate->d_ptr, lw.shexp_up->d_ptr, lw.shexp_up->type,
                d_cur_q8_1_, d_shexp_mid_f32_, M[s], cfg.n_ff_exp, H, clamp_sh, stream_);
            launch_quantize_q8_1(d_shexp_mid_f32_, d_shexp_mid_q8_1_, M[s], cfg.n_ff_exp, stream_);
            launch_dense_gemv_multi(lw.shexp_down->d_ptr, lw.shexp_down->type,
                d_shexp_mid_q8_1_, d_ooo_shexp_out_[s], M[s], H, cfg.n_ff_exp, stream_);

            moe_.ooo_layer_begin_and_launch_hits(
                s, il,
                reinterpret_cast<const __nv_bfloat16*>(lw.ffn_gate_inp->d_ptr),
                reinterpret_cast<const float*>(lw.exp_probs_b->d_ptr),
                d_cur_f32_, d_moe_out_f32_, M[s], clamp_exp, stream_, miss_st[s]);

            if (!miss_st[s].waiting_io) {
                launch_vec_add(d_moe_out_f32_, d_ooo_shexp_out_[s], d_ffn_out_f32_, M[s] * H, stream_);
                launch_hc_post(d_ffn_out_f32_, d_cur[s], d_ooo_post_[s], d_ooo_comb_[s], d_alt[s], M[s], H, stream_);
                std::swap(d_cur[s], d_alt[s]);
                ++cur_il[s];
                phase[s] = (cur_il[s] >= L) ? SlotPhase::kNeedLmHead : SlotPhase::kReady;
            } else {
                phase[s] = SlotPhase::kWaitingIo;
                ++ooo_switches;
            }
            last_advanced_idx = pick_i;
            continue;
        }

        int lm_s = -1;
        for (int i = 0; i < n_active; ++i) {
            const int s = active_slots[i];
            if (phase[s] == SlotPhase::kNeedLmHead) { lm_s = s; break; }
        }
        if (lm_s >= 0) {
            const int s = lm_s;
            auto& ext_vec = d_extracted_slots_[s];
            for (size_t ei = 0; ei < extract_layers_.size(); ++ei) {
                if (extract_layers_[ei] == L) {
                    const dim3 egrid((H + 255) / 256, M[s], 1);
                    kernel_hc_mean_extract<<<egrid, 256, 0, stream_>>>(d_cur[s], ext_vec[ei], M[s], H);
                }
            }
            launch_hc_pre_rmsnorm_q8_1(d_cur[s], d_ooo_pre_[s], reinterpret_cast<const float*>(output_norm_->d_ptr),
                d_cur_f32_, d_cur_q8_1_, M[s], H, cfg.rms_norm_eps, stream_);
            launch_dense_gemv_multi(output_w_->d_ptr, output_w_->type,
                d_cur_q8_1_, d_ooo_logits_[s], M[s], cfg.n_vocab, H, stream_);
            phase[s] = (cont != nullptr) ? SlotPhase::kNeedVerifyDraft : SlotPhase::kDone;
            continue;
        }

        // Priority 4 (Continuous Automaton): execute DSpark draft / verify inside NVMe I/O wait holes!
        if (cont != nullptr) {
            int draft_s = -1;
            int draft_i = -1;
            // Enter initial slots promptly so all slots fill the NVMe pipeline on the first I/O gap
            for (int k = 1; k <= n_active; ++k) {
                const int i = (last_advanced_idx + k) % n_active;
                const int s = active_slots[i];
                if (phase[s] == SlotPhase::kNeedInitialDraft) {
                    draft_s = s;
                    draft_i = i;
                    break;
                }
            }
            if (draft_s < 0) {
                for (int k = 1; k <= n_active; ++k) {
                    const int i = (last_advanced_idx + k) % n_active;
                    const int s = active_slots[i];
                    if (phase[s] == SlotPhase::kNeedVerifyDraft) {
                        draft_s = s;
                        draft_i = i;
                        break;
                    }
                }
            }
            if (draft_s >= 0) {
                const int s = draft_s;
                int n_undone = 0;
                int n_waiting_now = 0;
                for (int i = 0; i < n_active; ++i) {
                    const int as = active_slots[i];
                    if (phase[as] != SlotPhase::kDone) ++n_undone;
                    if (phase[as] == SlotPhase::kWaitingIo) ++n_waiting_now;
                }
                const bool want_drain = (cont->should_drain && cont->should_drain());
                const bool allow_continue = (n_undone >= 2) && !want_drain;

                if (phase[s] == SlotPhase::kNeedInitialDraft) {
                    if (!allow_continue) {
                        phase[s] = SlotPhase::kDone;
                    } else {
                        OooSlotInput init_inp{};
                        ++draft_total;
                        if (n_waiting_now > 0) ++draft_overlaps;
                        if (cont->on_initial_draft && cont->on_initial_draft(s, init_inp) &&
                            prepare_slot_round(s, init_inp)) {
                            last_advanced_idx = draft_i;
                        } else {
                            phase[s] = SlotPhase::kDone;
                        }
                    }
                } else {
                    const double round_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - slot_round_t0[s]).count();
                    OooSlotInput next_inp{};
                    const bool keep_going = (cont->on_verify_and_draft &&
                        cont->on_verify_and_draft(s, round_ms, allow_continue, next_inp));
                    if (keep_going && prepare_slot_round(s, next_inp)) {
                        ++draft_total;
                        if (n_waiting_now > 0) ++draft_overlaps;
                        last_advanced_idx = draft_i;
                    } else {
                        phase[s] = SlotPhase::kDone;
                    }
                }
                continue;
            }
        }

        const auto tw0 = std::chrono::steady_clock::now();
        TieqOooMissState wait_states[kTieqMaxOooSlots];
        int wait_ids[kTieqMaxOooSlots];
        int n_wait = 0;
        for (int i = 0; i < n_active; ++i) {
            const int s = active_slots[i];
            if (phase[s] == SlotPhase::kWaitingIo) {
                wait_states[n_wait] = miss_st[s];
                wait_ids[n_wait]    = s;
                ++n_wait;
            }
        }
        if (n_wait > 0) {
            moe_.ooo_wait_any_ready_n(wait_states, wait_ids, n_wait);
            all_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
            ++all_wait_events;
        }
    }

    cudaStreamSynchronize(stream_);
    if (out_stats != nullptr) {
        out_stats->ooo_switches    = ooo_switches;
        out_stats->total_ms        = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        out_stats->all_waiting_ms  = all_wait_ms;
        out_stats->all_wait_events = all_wait_events;
        out_stats->draft_overlaps  = draft_overlaps;
        out_stats->draft_total     = draft_total;
    }
    return true;
}


bool Ds41GpuModel::forward_tail_perturb_kl(
    int start_layer, int perturb_mode, float perturb_strength, std::vector<float>& out_kl, std::vector<int32_t>* out_top1, int sub_ff) {
    out_kl.clear();
    const ModelConfig& cfg = store_.config();
    const int L = cfg.n_layers;
    const int H = cfg.n_embd;
    const int M = tail_last_m_;
    if (M <= 0 || M > kMaxSpecVerifyTokens || start_layer < 0 || start_layer >= L || start_layer != tail_capture_layer_) {
        return false;
    }
    const int start_pos = tail_last_start_pos_;
    const int max_pos_in_batch = start_pos + M - 1;
    const int oa_dim = cfg.o_group_count * cfg.o_lora_rank;
    const int group_K = (cfg.n_heads / cfg.o_group_count) * cfg.head_dim_k;
    const float idx_w_scale = 1.0f / std::sqrt(static_cast<float>(cfg.indexer_head_dim * cfg.indexer_heads));
    Ds41KvCache& kv = active_kv();

    float* d_x_cur = d_x_hc_a_;
    float* d_x_alt = d_x_hc_b_;
    cudaMemcpyAsync(d_x_cur, d_tail_x_hc_, static_cast<size_t>(M) * kHcStreamCount * H * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
    cudaMemcpyAsync(d_pre_mix_, d_tail_pre_mix_, static_cast<size_t>(M) * kHcStreamCount * sizeof(float), cudaMemcpyDeviceToDevice, stream_);

    moe_.set_mid_trim_context(nullptr, 0);
    moe_.set_perturb(perturb_mode, start_layer, L - 1, perturb_strength, sub_ff);

    for (int il = start_layer; il < L; ++il) {
        const Ds41LayerWeights& lw = layers_[static_cast<size_t>(il)];
        launch_hc_mix_sinkhorn(
            d_x_cur,
            reinterpret_cast<const float*>(lw.hc_attn_fn->d_ptr),
            reinterpret_cast<const float*>(lw.hc_attn_scale->d_ptr),
            reinterpret_cast<const float*>(lw.hc_attn_base->d_ptr),
            d_attn_pre_, d_post_, d_comb_,
            M, H, cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters, stream_);
        launch_hc_pre_rmsnorm_q8_1(
            d_x_cur, d_pre_mix_, reinterpret_cast<const float*>(lw.attn_norm->d_ptr),
            d_cur_f32_, d_cur_q8_1_, M, H, cfg.rms_norm_eps, stream_);

        const int ratio = kv.compress_ratio[il];
        const RopeParams& rp = (ratio == 0) ? rope_raw_ : rope_comp_;
        launch_dense_gemv_multi(lw.wq_a->d_ptr, lw.wq_a->type, d_cur_q8_1_, d_qr_f32_, M, cfg.q_lora_rank, H, stream_);
        launch_rmsnorm_q8_1(d_qr_f32_, reinterpret_cast<const float*>(lw.attn_q_a_norm->d_ptr),
                            d_qr_f32_, d_qr_q8_1_, M, cfg.q_lora_rank, cfg.rms_norm_eps, stream_);
        launch_dense_gemv_multi(lw.wq_b->d_ptr, lw.wq_b->type, d_qr_q8_1_, d_q_f32_,
                                M, cfg.n_heads * cfg.head_dim_k, cfg.q_lora_rank, stream_);
        launch_rope_inplace(d_q_f32_, d_pos_, M, cfg.n_heads, cfg.head_dim_k, rp, true, stream_);

        launch_dense_gemv_multi(lw.wkv->d_ptr, lw.wkv->type, d_cur_q8_1_, d_kv_f32_, M, cfg.head_dim_k, H, stream_);
        launch_rmsnorm_q8_1(d_kv_f32_, reinterpret_cast<const float*>(lw.attn_kv_norm->d_ptr),
                            d_kv_f32_, nullptr, M, cfg.head_dim_k, cfg.rms_norm_eps, stream_);
        launch_rope_inplace(d_kv_f32_, d_pos_, M, 1, cfg.head_dim_k, rp, true, stream_);

        // KV 非破壊: raw_kv_layer を d_spec_raw_kv_ へコピーしてから変調 K/V を書く
        const half* raw_kv_layer = kv.d_raw_kv + static_cast<size_t>(il) * kRawKvRingSlots * cfg.head_dim_k;
        cudaMemcpyAsync(d_spec_raw_kv_, raw_kv_layer,
                        static_cast<size_t>(kRawKvRingSlots) * cfg.head_dim_k * sizeof(half),
                        cudaMemcpyDeviceToDevice, stream_);
        launch_store_raw_kv(d_kv_f32_, d_pos_, d_spec_raw_kv_, M, cfg.head_dim_k, stream_);

        half* comp_kv_cache = nullptr;
        if (ratio > 0) {
            const int src_id = kv.kv_source_id[il];
            comp_kv_cache = kv.d_comp_kv + kv.comp_src_offset[src_id];
            half* idx_k_cache = kv.d_idx_k + kv.idx_src_offset[src_id];
            if (kv.is_idx_src_layer[il]) {
                const int max_vis = (max_pos_in_batch + 1) / ratio;
                if (max_vis > cfg.indexer_top_k) {
                    launch_dense_gemv_multi(lw.idx_q_b->d_ptr, lw.idx_q_b->type, d_qr_q8_1_, d_idx_q_f32_,
                                            M, cfg.indexer_heads * cfg.indexer_head_dim, cfg.q_lora_rank, stream_);
                    launch_rope_inplace(d_idx_q_f32_, d_pos_, M, cfg.indexer_heads, cfg.indexer_head_dim, rope_idx_, true, stream_);
                    launch_bf16_gemv(reinterpret_cast<const __nv_bfloat16*>(lw.idx_proj->d_ptr),
                                     d_cur_f32_, d_idx_w_f32_, M, cfg.indexer_heads, H, idx_w_scale, stream_);
                }
                launch_indexer_topk(d_idx_q_f32_, d_idx_w_f32_, idx_k_cache, d_pos_,
                                    kv.d_topk_idx, kv.d_topk_count,
                                    M, ratio, cfg.indexer_heads, cfg.indexer_head_dim,
                                    cfg.indexer_top_k, max_pos_in_batch, stream_);
            }
        }

        launch_dsv41_mqa_attn_derope_q8_1(
            d_q_f32_, d_spec_raw_kv_, comp_kv_cache,
            (ratio > 0) ? kv.d_topk_idx : nullptr,
            (ratio > 0) ? kv.d_topk_count : nullptr,
            reinterpret_cast<const float*>(lw.attn_sinks->d_ptr),
            d_pos_, nullptr, d_attn_out_q8_1_,
            M, cfg.n_heads, cfg.sliding_window, ratio, rp, stream_);
        launch_grouped_wo_a(lw.wo_a->d_ptr, lw.wo_a->type, d_attn_out_q8_1_, d_wo_a_f32_,
                            M, cfg.o_group_count, cfg.o_lora_rank, group_K, stream_);
        launch_quantize_q8_1(d_wo_a_f32_, d_wo_a_q8_1_, M, oa_dim, stream_);
        launch_dense_gemv_multi(lw.wo_b->d_ptr, lw.wo_b->type, d_wo_a_q8_1_, d_attn_out_f32_, M, H, oa_dim, stream_);
        launch_hc_post(d_attn_out_f32_, d_x_cur, d_post_, d_comb_, d_x_alt, M, H, stream_);
        std::swap(d_x_cur, d_x_alt);

        launch_hc_mix_sinkhorn(
            d_x_cur,
            reinterpret_cast<const float*>(lw.hc_ffn_fn->d_ptr),
            reinterpret_cast<const float*>(lw.hc_ffn_scale->d_ptr),
            reinterpret_cast<const float*>(lw.hc_ffn_base->d_ptr),
            d_pre_mix_, d_post_, d_comb_,
            M, H, cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters, stream_);
        launch_hc_pre_rmsnorm_q8_1(
            d_x_cur, d_attn_pre_, reinterpret_cast<const float*>(lw.ffn_norm->d_ptr),
            d_cur_f32_, d_cur_q8_1_, M, H, cfg.rms_norm_eps, stream_);

        const float clamp_exp = (il < static_cast<int>(cfg.swiglu_clamp_exp.size())) ? cfg.swiglu_clamp_exp[il] : 10.0f;
        const float clamp_sh  = (il < static_cast<int>(cfg.swiglu_clamp_shexp.size())) ? cfg.swiglu_clamp_shexp[il] : 10.0f;
        auto run_shexp = [&]() {
            launch_fused_shexp_glu(lw.shexp_gate->d_ptr, lw.shexp_up->d_ptr, lw.shexp_up->type,
                                   d_cur_q8_1_, d_shexp_mid_f32_, M, cfg.n_ff_exp, H, clamp_sh, stream_);
            launch_quantize_q8_1(d_shexp_mid_f32_, d_shexp_mid_q8_1_, M, cfg.n_ff_exp, stream_);
            launch_dense_gemv_multi(lw.shexp_down->d_ptr, lw.shexp_down->type,
                                    d_shexp_mid_q8_1_, d_shexp_out_f32_, M, H, cfg.n_ff_exp, stream_);
        };
        auto no_spec_la = [](const float*, int) -> bool { return false; };
        if (!moe_.forward_layer_with_overlap_and_spec(
                il,
                reinterpret_cast<const __nv_bfloat16*>(lw.ffn_gate_inp->d_ptr),
                reinterpret_cast<const float*>(lw.exp_probs_b->d_ptr),
                d_cur_f32_, d_moe_out_f32_, M, clamp_exp, stream_, run_shexp, no_spec_la)) {
            moe_.set_perturb(0, 0, L - 1, 0.0f);
            return false;
        }
        launch_vec_add(d_moe_out_f32_, d_shexp_out_f32_, d_ffn_out_f32_, M * H, stream_);
        launch_hc_post(d_ffn_out_f32_, d_x_cur, d_post_, d_comb_, d_x_alt, M, H, stream_);
        std::swap(d_x_cur, d_x_alt);
    }

    launch_hc_pre_rmsnorm_q8_1(
        d_x_cur, d_pre_mix_, reinterpret_cast<const float*>(output_norm_->d_ptr),
        d_cur_f32_, d_cur_q8_1_, M, H, cfg.rms_norm_eps, stream_);
    launch_dense_gemv_multi(output_w_->d_ptr, output_w_->type,
                            d_cur_q8_1_, d_tail_logits_, M, cfg.n_vocab, H, stream_);
    kernel_pair_logits_kl<<<M, 256, 0, stream_>>>(d_logits_, d_tail_logits_, d_tail_kl_, d_tail_top1_, M, cfg.n_vocab);
    out_kl.resize(static_cast<size_t>(M), 0.0f);
    cudaMemcpyAsync(out_kl.data(), d_tail_kl_, static_cast<size_t>(M) * sizeof(float), cudaMemcpyDeviceToHost, stream_);
    if (out_top1 != nullptr) {
        out_top1->resize(static_cast<size_t>(M), 0);
        cudaMemcpyAsync(out_top1->data(), d_tail_top1_, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    }
    cudaStreamSynchronize(stream_);
    moe_.set_perturb(0, 0, L - 1, 0.0f, 0);
    return true;
}

int32_t Ds41GpuModel::argmax_logit(int tok_idx) {
    const int V = store_.config().n_vocab;
    kernel_argmax_f32<<<1, 256, 0, stream_>>>(
        d_logits_ + static_cast<size_t>(tok_idx) * V, d_argmax_out_, V);
    int32_t best = 0;
    cudaMemcpyAsync(&best, d_argmax_out_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);
    return best;
}

bool Ds41GpuModel::copy_logits_to_host(int tok_idx, std::vector<float>& out_logits) {
    const int V = store_.config().n_vocab;
    out_logits.resize(static_cast<size_t>(V));
    return cudaMemcpy(out_logits.data(), d_logits_ + static_cast<size_t>(tok_idx) * V,
                      static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool Ds41GpuModel::copy_last_hidden_to_host(int tok_idx, std::vector<float>& out_hidden) {
    const int H = store_.config().n_embd;
    out_hidden.resize(static_cast<size_t>(H));
    return cudaMemcpy(out_hidden.data(), d_cur_f32_ + static_cast<size_t>(tok_idx) * H,
                      static_cast<size_t>(H) * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool Ds41GpuModel::eval_spec_lookahead_batch(
    const std::vector<int32_t>& token_ids,
    int start_pos,
    SpecLookaheadStats& stats) {

    const int M = static_cast<int>(token_ids.size());
    if (M <= 0 || M > kGpuFusedMaxM) return false;

    const ModelConfig& cfg = store_.config();
    const int L = cfg.n_layers;
    const int H = cfg.n_embd;
    const int E = cfg.n_experts;
    const int top_k = cfg.n_experts_used;
    const int oa_dim = cfg.o_group_count * cfg.o_lora_rank;
    const int group_K = (cfg.n_heads / cfg.o_group_count) * cfg.head_dim_k;

    // 静的 'HOTM' キャッシュ状態を固定して全手法を厳密公平に評価
    moe_.set_debug_no_evict(true);
    const int32_t* slot_tbl = moe_.host_slot_table();

    if (static_cast<size_t>(start_pos + M) > token_histories_[0].size()) {
        token_histories_[0].resize(static_cast<size_t>(start_pos + M), -1);
    }
    std::vector<int32_t> h_pos(static_cast<size_t>(M));
    for (int m = 0; m < M; ++m) {
        token_histories_[0][static_cast<size_t>(start_pos + m)] = token_ids[static_cast<size_t>(m)];
        h_pos[static_cast<size_t>(m)] = start_pos + m;
    }
    engram_.prefetch_for_forward(token_histories_[0], h_pos);

    // 診断用一時 GPU バッファ（本番パスには一切影響なし）
    float *d_hit_only_moe = nullptr, *d_spec_x_a = nullptr, *d_spec_x_b = nullptr;
    float *d_spec_pre = nullptr, *d_spec_attn_pre = nullptr, *d_spec_post = nullptr, *d_spec_comb = nullptr;
    float *d_spec_f32 = nullptr, *d_spec_qr_f32 = nullptr, *d_spec_q_f32 = nullptr, *d_spec_kv_f32 = nullptr;
    float *d_spec_wo_a_f32 = nullptr, *d_spec_attn_out_f32 = nullptr;
    float *d_spec_shexp_mid = nullptr, *d_spec_shexp_out = nullptr, *d_spec_ffn_out = nullptr;
    BlockQ8_1 *d_spec_q8_1 = nullptr, *d_spec_qr_q8_1 = nullptr, *d_spec_attn_q8_1 = nullptr;
    BlockQ8_1 *d_spec_wo_a_q8_1 = nullptr, *d_spec_shexp_mid_q8 = nullptr;
    half *d_spec_raw_kv = nullptr;
    int32_t *d_probe_ids = nullptr;
    float *d_probe_w = nullptr;
    cudaEvent_t ev_a = nullptr, ev_b = nullptr;

    auto alloc = [](auto** p, size_t n) -> bool { return cudaMalloc(p, n * sizeof(**p)) == cudaSuccess; };
    bool ok = alloc(&d_hit_only_moe, static_cast<size_t>(M) * H) &&
              alloc(&d_spec_x_a, static_cast<size_t>(M) * kHcStreamCount * H) &&
              alloc(&d_spec_x_b, static_cast<size_t>(M) * kHcStreamCount * H) &&
              alloc(&d_spec_pre, static_cast<size_t>(M) * kHcStreamCount) &&
              alloc(&d_spec_attn_pre, static_cast<size_t>(M) * kHcStreamCount) &&
              alloc(&d_spec_post, static_cast<size_t>(M) * kHcStreamCount) &&
              alloc(&d_spec_comb, static_cast<size_t>(M) * 16) &&
              alloc(&d_spec_f32, static_cast<size_t>(M) * H) &&
              alloc(&d_spec_q8_1, static_cast<size_t>(M) * (H >> 5)) &&
              alloc(&d_spec_qr_f32, static_cast<size_t>(M) * cfg.q_lora_rank) &&
              alloc(&d_spec_qr_q8_1, static_cast<size_t>(M) * (cfg.q_lora_rank >> 5)) &&
              alloc(&d_spec_q_f32, static_cast<size_t>(M) * cfg.n_heads * cfg.head_dim_k) &&
              alloc(&d_spec_kv_f32, static_cast<size_t>(M) * cfg.head_dim_k) &&
              alloc(&d_spec_raw_kv, static_cast<size_t>(kRawKvRingSlots) * cfg.head_dim_k) &&
              alloc(&d_spec_attn_q8_1, static_cast<size_t>(M) * cfg.n_heads * (cfg.head_dim_k >> 5)) &&
              alloc(&d_spec_wo_a_f32, static_cast<size_t>(M) * oa_dim) &&
              alloc(&d_spec_wo_a_q8_1, static_cast<size_t>(M) * (oa_dim >> 5)) &&
              alloc(&d_spec_attn_out_f32, static_cast<size_t>(M) * H) &&
              alloc(&d_spec_shexp_mid, static_cast<size_t>(M) * cfg.n_ff_exp) &&
              alloc(&d_spec_shexp_mid_q8, static_cast<size_t>(M) * (cfg.n_ff_exp >> 5)) &&
              alloc(&d_spec_shexp_out, static_cast<size_t>(M) * H) &&
              alloc(&d_spec_ffn_out, static_cast<size_t>(M) * H) &&
              alloc(&d_probe_ids, static_cast<size_t>(M) * 8) &&
              alloc(&d_probe_w, static_cast<size_t>(M) * 8) &&
              cudaEventCreate(&ev_a) == cudaSuccess &&
              cudaEventCreate(&ev_b) == cudaSuccess;

    auto cleanup = [&]() {
        moe_.set_hit_only_out_buf(nullptr);
        moe_.set_debug_no_evict(false);
        auto sf = [](auto*& p) { if (p != nullptr) { cudaFree(p); p = nullptr; } };
        sf(d_hit_only_moe); sf(d_spec_x_a); sf(d_spec_x_b);
        sf(d_spec_pre); sf(d_spec_attn_pre); sf(d_spec_post); sf(d_spec_comb);
        sf(d_spec_f32); sf(d_spec_q8_1); sf(d_spec_qr_f32); sf(d_spec_qr_q8_1);
        sf(d_spec_q_f32); sf(d_spec_kv_f32); sf(d_spec_raw_kv);
        sf(d_spec_attn_q8_1); sf(d_spec_wo_a_f32); sf(d_spec_wo_a_q8_1); sf(d_spec_attn_out_f32);
        sf(d_spec_shexp_mid); sf(d_spec_shexp_mid_q8); sf(d_spec_shexp_out); sf(d_spec_ffn_out);
        sf(d_probe_ids); sf(d_probe_w);
        if (ev_a) cudaEventDestroy(ev_a);
        if (ev_b) cudaEventDestroy(ev_b);
    };
    if (!ok) { cleanup(); return false; }

    moe_.set_hit_only_out_buf(d_hit_only_moe);

    std::vector<std::vector<int32_t>> actual_top6(static_cast<size_t>(L));
    std::vector<bool> layer_had_miss(static_cast<size_t>(L), false);
    // pred_top8[method][tgt_il] -> [M * 8]
    std::vector<std::vector<std::vector<int32_t>>> pred_top8(
        SpecLookaheadStats::kNumMethods, std::vector<std::vector<int32_t>>(static_cast<size_t>(L)));

    auto capture_probe = [&](int method, int tgt_il, const float* d_in_f32) {
        if (tgt_il < 0 || tgt_il >= L) return;
        const auto& lw_t = layers_[static_cast<size_t>(tgt_il)];
        launch_gpu_router_topk(
            d_in_f32,
            reinterpret_cast<const __nv_bfloat16*>(lw_t.ffn_gate_inp->d_ptr),
            reinterpret_cast<const float*>(lw_t.exp_probs_b->d_ptr),
            d_probe_ids, d_probe_w, M, E, H, 8,
            cfg.expert_weights_norm, cfg.expert_weights_scale, stream_);
        auto& dst = pred_top8[static_cast<size_t>(method)][static_cast<size_t>(tgt_il)];
        dst.resize(static_cast<size_t>(M) * 8);
        cudaMemcpyAsync(dst.data(), d_probe_ids, dst.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        cudaStreamSynchronize(stream_);
    };

    cudaMemcpyAsync(d_tok_ids_, token_ids.data(), static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_pos_, h_pos.data(), static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

    float* d_x_cur = d_x_hc_a_;
    float* d_x_alt = d_x_hc_b_;
    launch_embed_q8_0_to_hc(tok_embd_->d_ptr, d_tok_ids_, d_x_cur, d_pre_mix_, M, H, stream_);

    const float idx_w_scale = 1.0f / std::sqrt(static_cast<float>(cfg.indexer_head_dim * cfg.indexer_heads));
    const int max_pos_in_batch = start_pos + M - 1;

    for (int il = 0; il < L; ++il) {
        const Ds41LayerWeights& lw = layers_[static_cast<size_t>(il)];
        const int eg_idx = engram_.engram_index(il);
        if (eg_idx >= 0) {
            if (!engram_.apply_layer(eg_idx, store_, token_histories_[0], h_pos, d_x_cur, tok_embd_->d_ptr, stream_)) {
                cleanup(); return false;
            }
        }

        launch_hc_mix_sinkhorn(d_x_cur,
            reinterpret_cast<const float*>(lw.hc_attn_fn->d_ptr),
            reinterpret_cast<const float*>(lw.hc_attn_scale->d_ptr),
            reinterpret_cast<const float*>(lw.hc_attn_base->d_ptr),
            d_attn_pre_, d_post_, d_comb_, M, H, cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters, stream_);
        launch_hc_pre_rmsnorm_q8_1(d_x_cur, d_pre_mix_, reinterpret_cast<const float*>(lw.attn_norm->d_ptr),
            d_cur_f32_, d_cur_q8_1_, M, H, cfg.rms_norm_eps, stream_);

        const int ratio = kv_caches_[0].compress_ratio[il];
        const RopeParams& rp = (ratio == 0) ? rope_raw_ : rope_comp_;
        launch_dense_gemv_multi(lw.wq_a->d_ptr, lw.wq_a->type, d_cur_q8_1_, d_qr_f32_, M, cfg.q_lora_rank, H, stream_);
        launch_rmsnorm_q8_1(d_qr_f32_, reinterpret_cast<const float*>(lw.attn_q_a_norm->d_ptr),
            d_qr_f32_, d_qr_q8_1_, M, cfg.q_lora_rank, cfg.rms_norm_eps, stream_);
        launch_dense_gemv_multi(lw.wq_b->d_ptr, lw.wq_b->type, d_qr_q8_1_, d_q_f32_, M, cfg.n_heads * cfg.head_dim_k, cfg.q_lora_rank, stream_);
        launch_rope_inplace(d_q_f32_, d_pos_, M, cfg.n_heads, cfg.head_dim_k, rp, true, stream_);

        launch_dense_gemv_multi(lw.wkv->d_ptr, lw.wkv->type, d_cur_q8_1_, d_kv_f32_, M, cfg.head_dim_k, H, stream_);
        launch_rmsnorm_q8_1(d_kv_f32_, reinterpret_cast<const float*>(lw.attn_kv_norm->d_ptr),
            d_kv_f32_, nullptr, M, cfg.head_dim_k, cfg.rms_norm_eps, stream_);
        launch_rope_inplace(d_kv_f32_, d_pos_, M, 1, cfg.head_dim_k, rp, true, stream_);

        half* raw_kv_layer = kv_caches_[0].d_raw_kv + static_cast<size_t>(il) * kRawKvRingSlots * cfg.head_dim_k;
        launch_store_raw_kv(d_kv_f32_, d_pos_, raw_kv_layer, M, cfg.head_dim_k, stream_);

        half* comp_kv_cache = nullptr;
        if (ratio > 0) {
            const int src_id = kv_caches_[0].kv_source_id[il];
            comp_kv_cache = kv_caches_[0].d_comp_kv + kv_caches_[0].comp_src_offset[src_id];
            half* idx_k_cache = kv_caches_[0].d_idx_k + kv_caches_[0].idx_src_offset[src_id];
            if (kv_caches_[0].is_kv_source_layer[il]) {
                launch_bf16_gemv(reinterpret_cast<const __nv_bfloat16*>(lw.comp_wkv->d_ptr),
                    d_cur_f32_, d_comp_kv_tmp_, M, cfg.head_dim_k, H, 1.0f, stream_);
                const float* d_score_in = d_comp_kv_tmp_;
                if (lw.comp_wgate != nullptr && ratio > 1) {
                    launch_bf16_gemv(reinterpret_cast<const __nv_bfloat16*>(lw.comp_wgate->d_ptr),
                        d_cur_f32_, d_comp_sc_tmp_, M, cfg.head_dim_k, H, 1.0f, stream_);
                    d_score_in = d_comp_sc_tmp_;
                }
                float* ring_kv = kv_caches_[0].d_comp_state_kv + static_cast<size_t>(src_id) * kCompStateRingSlots * cfg.head_dim_k;
                float* ring_sc = kv_caches_[0].d_comp_state_score + static_cast<size_t>(src_id) * kCompStateRingSlots * cfg.head_dim_k;
                launch_comp_kv_update(d_comp_kv_tmp_, d_score_in, d_pos_,
                    reinterpret_cast<const float*>(lw.comp_norm->d_ptr),
                    lw.idx_k ? reinterpret_cast<const __nv_bfloat16*>(lw.idx_k->d_ptr) : nullptr,
                    lw.idx_k_norm ? reinterpret_cast<const float*>(lw.idx_k_norm->d_ptr) : nullptr,
                    ring_kv, ring_sc, comp_kv_cache, lw.idx_k ? idx_k_cache : nullptr,
                    M, ratio, cfg.head_dim_k, cfg.indexer_head_dim, cfg.rms_norm_eps, rope_comp_, rope_idx_, stream_);
            }
            if (kv_caches_[0].is_idx_src_layer[il]) {
                const int max_vis = (max_pos_in_batch + 1) / ratio;
                if (max_vis > cfg.indexer_top_k) {
                    launch_dense_gemv_multi(lw.idx_q_b->d_ptr, lw.idx_q_b->type, d_qr_q8_1_, d_idx_q_f32_,
                        M, cfg.indexer_heads * cfg.indexer_head_dim, cfg.q_lora_rank, stream_);
                    launch_rope_inplace(d_idx_q_f32_, d_pos_, M, cfg.indexer_heads, cfg.indexer_head_dim, rope_idx_, true, stream_);
                    launch_bf16_gemv(reinterpret_cast<const __nv_bfloat16*>(lw.idx_proj->d_ptr),
                        d_cur_f32_, d_idx_w_f32_, M, cfg.indexer_heads, H, idx_w_scale, stream_);
                }
                launch_indexer_topk(d_idx_q_f32_, d_idx_w_f32_, idx_k_cache, d_pos_,
                    kv_caches_[0].d_topk_idx, kv_caches_[0].d_topk_count, M, ratio, cfg.indexer_heads, cfg.indexer_head_dim,
                    cfg.indexer_top_k, max_pos_in_batch, stream_);
            }
        }

        launch_dsv41_mqa_attn_derope_q8_1(d_q_f32_, raw_kv_layer, comp_kv_cache,
            (ratio > 0) ? kv_caches_[0].d_topk_idx : nullptr, (ratio > 0) ? kv_caches_[0].d_topk_count : nullptr,
            reinterpret_cast<const float*>(lw.attn_sinks->d_ptr), d_pos_, nullptr, d_attn_out_q8_1_,
            M, cfg.n_heads, cfg.sliding_window, ratio, rp, stream_);
        launch_grouped_wo_a(lw.wo_a->d_ptr, lw.wo_a->type, d_attn_out_q8_1_, d_wo_a_f32_,
            M, cfg.o_group_count, cfg.o_lora_rank, group_K, stream_);
        launch_quantize_q8_1(d_wo_a_f32_, d_wo_a_q8_1_, M, oa_dim, stream_);
        launch_dense_gemv_multi(lw.wo_b->d_ptr, lw.wo_b->type, d_wo_a_q8_1_, d_attn_out_f32_, M, H, oa_dim, stream_);
        launch_hc_post(d_attn_out_f32_, d_x_cur, d_post_, d_comb_, d_x_alt, M, H, stream_);
        std::swap(d_x_cur, d_x_alt);

        // FFN mHC + RMSNorm
        launch_hc_mix_sinkhorn(d_x_cur,
            reinterpret_cast<const float*>(lw.hc_ffn_fn->d_ptr),
            reinterpret_cast<const float*>(lw.hc_ffn_scale->d_ptr),
            reinterpret_cast<const float*>(lw.hc_ffn_base->d_ptr),
            d_pre_mix_, d_post_, d_comb_, M, H, cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters, stream_);
        launch_hc_pre_rmsnorm_q8_1(d_x_cur, d_attn_pre_, reinterpret_cast<const float*>(lw.ffn_norm->d_ptr),
            d_cur_f32_, d_cur_q8_1_, M, H, cfg.rms_norm_eps, stream_);

        // M0: 現行 V9.5b ベースライン (raw d_cur_f32_ -> il+1 / il+2)
        if (il + 1 < L) capture_probe(0, il + 1, d_cur_f32_);
        if (il + 2 < L) capture_probe(1, il + 2, d_cur_f32_);

        const float clamp_exp = (il < static_cast<int>(cfg.swiglu_clamp_exp.size())) ? cfg.swiglu_clamp_exp[il] : 10.0f;
        const float clamp_sh  = (il < static_cast<int>(cfg.swiglu_clamp_shexp.size())) ? cfg.swiglu_clamp_shexp[il] : 10.0f;
        auto run_shexp = [&]() {
            launch_fused_shexp_glu(lw.shexp_gate->d_ptr, lw.shexp_up->d_ptr, lw.shexp_up->type,
                d_cur_q8_1_, d_shexp_mid_f32_, M, cfg.n_ff_exp, H, clamp_sh, stream_);
            launch_quantize_q8_1(d_shexp_mid_f32_, d_shexp_mid_q8_1_, M, cfg.n_ff_exp, stream_);
            launch_dense_gemv_multi(lw.shexp_down->d_ptr, lw.shexp_down->type,
                d_shexp_mid_q8_1_, d_shexp_out_f32_, M, H, cfg.n_ff_exp, stream_);
        };
        if (!moe_.forward_layer_with_overlap(il,
                reinterpret_cast<const __nv_bfloat16*>(lw.ffn_gate_inp->d_ptr),
                reinterpret_cast<const float*>(lw.exp_probs_b->d_ptr),
                d_cur_f32_, d_moe_out_f32_, M, clamp_exp, stream_, run_shexp)) {
            cleanup(); return false;
        }

        // 現層 il の真値 Top-6 を記録
        actual_top6[static_cast<size_t>(il)].resize(static_cast<size_t>(M) * top_k);
        cudaMemcpyAsync(actual_top6[static_cast<size_t>(il)].data(), moe_.dev_top_ids(),
                        static_cast<size_t>(M) * top_k * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        cudaStreamSynchronize(stream_);
        for (int32_t eid : actual_top6[static_cast<size_t>(il)]) {
            if (eid >= 0 && eid < E && slot_tbl[static_cast<size_t>(il) * E + eid] < 0) {
                layer_had_miss[static_cast<size_t>(il)] = true;
            }
        }

        // 暫定残差 d_spec_x_a = hc_post(d_hit_only_moe + d_shexp_out_f32_, d_x_cur)
        // (現層 il の NVMe ミス分を 100% 抜いた「NVMe 待ち中の GPU に見える状態」!)
        if (il + 1 < L) {
            launch_vec_add(d_hit_only_moe, d_shexp_out_f32_, d_spec_ffn_out, M * H, stream_);
            launch_hc_post(d_spec_ffn_out, d_x_cur, d_post_, d_comb_, d_spec_x_a, M, H, stream_);

            // M1: Post-Hit-MoE 暫定残差 + ffn_norm[il+1/il+2] (Attention ゼロ, ~0.04ms)
            launch_hc_pre_rmsnorm_q8_1(d_spec_x_a, d_pre_mix_,
                reinterpret_cast<const float*>(layers_[static_cast<size_t>(il + 1)].ffn_norm->d_ptr),
                d_spec_f32, d_spec_q8_1, M, H, cfg.rms_norm_eps, stream_);
            capture_probe(2, il + 1, d_spec_f32);
            if (il + 2 < L) {
                launch_hc_pre_rmsnorm_q8_1(d_spec_x_a, d_pre_mix_,
                    reinterpret_cast<const float*>(layers_[static_cast<size_t>(il + 2)].ffn_norm->d_ptr),
                    d_spec_f32, d_spec_q8_1, M, H, cfg.rms_norm_eps, stream_);
                capture_probe(3, il + 2, d_spec_f32);
            }

            // M2: Post-Hit-MoE 暫定残差 + 投機的次層 Attention (非破壊 KV コピー使用, ~0.35ms)
            const Ds41LayerWeights& lw1 = layers_[static_cast<size_t>(il + 1)];
            const int ratio1 = kv_caches_[0].compress_ratio[il + 1];
            const RopeParams& rp1 = (ratio1 == 0) ? rope_raw_ : rope_comp_;
            cudaEventRecord(ev_a, stream_);
            const half* raw_kv_next = kv_caches_[0].d_raw_kv + static_cast<size_t>(il + 1) * kRawKvRingSlots * cfg.head_dim_k;
            cudaMemcpyAsync(d_spec_raw_kv, raw_kv_next,
                            static_cast<size_t>(kRawKvRingSlots) * cfg.head_dim_k * sizeof(half),
                            cudaMemcpyDeviceToDevice, stream_);
            launch_hc_mix_sinkhorn(d_spec_x_a,
                reinterpret_cast<const float*>(lw1.hc_attn_fn->d_ptr),
                reinterpret_cast<const float*>(lw1.hc_attn_scale->d_ptr),
                reinterpret_cast<const float*>(lw1.hc_attn_base->d_ptr),
                d_spec_attn_pre, d_spec_post, d_spec_comb, M, H, cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters, stream_);
            launch_hc_pre_rmsnorm_q8_1(d_spec_x_a, d_pre_mix_, reinterpret_cast<const float*>(lw1.attn_norm->d_ptr),
                d_spec_f32, d_spec_q8_1, M, H, cfg.rms_norm_eps, stream_);
            launch_dense_gemv_multi(lw1.wq_a->d_ptr, lw1.wq_a->type, d_spec_q8_1, d_spec_qr_f32, M, cfg.q_lora_rank, H, stream_);
            launch_rmsnorm_q8_1(d_spec_qr_f32, reinterpret_cast<const float*>(lw1.attn_q_a_norm->d_ptr),
                d_spec_qr_f32, d_spec_qr_q8_1, M, cfg.q_lora_rank, cfg.rms_norm_eps, stream_);
            launch_dense_gemv_multi(lw1.wq_b->d_ptr, lw1.wq_b->type, d_spec_qr_q8_1, d_spec_q_f32,
                M, cfg.n_heads * cfg.head_dim_k, cfg.q_lora_rank, stream_);
            launch_rope_inplace(d_spec_q_f32, d_pos_, M, cfg.n_heads, cfg.head_dim_k, rp1, true, stream_);

            launch_dense_gemv_multi(lw1.wkv->d_ptr, lw1.wkv->type, d_spec_q8_1, d_spec_kv_f32, M, cfg.head_dim_k, H, stream_);
            launch_rmsnorm_q8_1(d_spec_kv_f32, reinterpret_cast<const float*>(lw1.attn_kv_norm->d_ptr),
                d_spec_kv_f32, nullptr, M, cfg.head_dim_k, cfg.rms_norm_eps, stream_);
            launch_rope_inplace(d_spec_kv_f32, d_pos_, M, 1, cfg.head_dim_k, rp1, true, stream_);
            launch_store_raw_kv(d_spec_kv_f32, d_pos_, d_spec_raw_kv, M, cfg.head_dim_k, stream_);

            half* comp_kv_next = nullptr;
            if (ratio1 > 0) {
                const int src1 = kv_caches_[0].kv_source_id[il + 1];
                comp_kv_next = kv_caches_[0].d_comp_kv + static_cast<size_t>(src1) * kv_caches_[0].max_ctx * cfg.head_dim_k;
                if ((max_pos_in_batch + 1) / ratio1 <= cfg.indexer_top_k) {
                    launch_indexer_topk(nullptr, nullptr, nullptr, d_pos_,
                        kv_caches_[0].d_topk_idx, kv_caches_[0].d_topk_count, M, ratio1,
                        cfg.indexer_heads, cfg.indexer_head_dim, cfg.indexer_top_k, max_pos_in_batch, stream_);
                }
            }
            launch_dsv41_mqa_attn_derope_q8_1(d_spec_q_f32, d_spec_raw_kv, comp_kv_next,
                (ratio1 > 0) ? kv_caches_[0].d_topk_idx : nullptr, (ratio1 > 0) ? kv_caches_[0].d_topk_count : nullptr,
                reinterpret_cast<const float*>(lw1.attn_sinks->d_ptr), d_pos_, nullptr, d_spec_attn_q8_1,
                M, cfg.n_heads, cfg.sliding_window, ratio1, rp1, stream_);
            launch_grouped_wo_a(lw1.wo_a->d_ptr, lw1.wo_a->type, d_spec_attn_q8_1, d_spec_wo_a_f32,
                M, cfg.o_group_count, cfg.o_lora_rank, group_K, stream_);
            launch_quantize_q8_1(d_spec_wo_a_f32, d_spec_wo_a_q8_1, M, oa_dim, stream_);
            launch_dense_gemv_multi(lw1.wo_b->d_ptr, lw1.wo_b->type, d_spec_wo_a_q8_1, d_spec_attn_out_f32, M, H, oa_dim, stream_);
            launch_hc_post(d_spec_attn_out_f32, d_spec_x_a, d_spec_post, d_spec_comb, d_spec_x_b, M, H, stream_);
            launch_hc_mix_sinkhorn(d_spec_x_b,
                reinterpret_cast<const float*>(lw1.hc_ffn_fn->d_ptr),
                reinterpret_cast<const float*>(lw1.hc_ffn_scale->d_ptr),
                reinterpret_cast<const float*>(lw1.hc_ffn_base->d_ptr),
                d_spec_pre, d_spec_post, d_spec_comb, M, H, cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters, stream_);
            launch_hc_pre_rmsnorm_q8_1(d_spec_x_b, d_spec_attn_pre, reinterpret_cast<const float*>(lw1.ffn_norm->d_ptr),
                d_spec_f32, d_spec_q8_1, M, H, cfg.rms_norm_eps, stream_);
            cudaEventRecord(ev_b, stream_);
            cudaEventSynchronize(ev_b);
            float ms_attn = 0.0f;
            cudaEventElapsedTime(&ms_attn, ev_a, ev_b);
            stats.m2_spec_attn_ms_sum += static_cast<double>(ms_attn);
            stats.m2_spec_attn_calls  += 1;

            capture_probe(4, il + 1, d_spec_f32);

            // M3: M2 の出力 + 次層 Shared Expert のみ -> il+2 (2-hop)
            if (il + 2 < L) {
                const float cl_sh1 = (il + 1 < static_cast<int>(cfg.swiglu_clamp_shexp.size())) ? cfg.swiglu_clamp_shexp[il + 1] : 10.0f;
                launch_fused_shexp_glu(lw1.shexp_gate->d_ptr, lw1.shexp_up->d_ptr, lw1.shexp_up->type,
                    d_spec_q8_1, d_spec_shexp_mid, M, cfg.n_ff_exp, H, cl_sh1, stream_);
                launch_quantize_q8_1(d_spec_shexp_mid, d_spec_shexp_mid_q8, M, cfg.n_ff_exp, stream_);
                launch_dense_gemv_multi(lw1.shexp_down->d_ptr, lw1.shexp_down->type,
                    d_spec_shexp_mid_q8, d_spec_shexp_out, M, H, cfg.n_ff_exp, stream_);
                launch_hc_post(d_spec_shexp_out, d_spec_x_b, d_spec_post, d_spec_comb, d_spec_x_a, M, H, stream_);
                launch_hc_pre_rmsnorm_q8_1(d_spec_x_a, d_spec_pre,
                    reinterpret_cast<const float*>(layers_[static_cast<size_t>(il + 2)].ffn_norm->d_ptr),
                    d_spec_f32, d_spec_q8_1, M, H, cfg.rms_norm_eps, stream_);
                capture_probe(5, il + 2, d_spec_f32);
            }
        }

        // 正規の完全加算（100% ロスレス本パス）
        launch_vec_add(d_moe_out_f32_, d_shexp_out_f32_, d_ffn_out_f32_, M * H, stream_);
        launch_hc_post(d_ffn_out_f32_, d_x_cur, d_post_, d_comb_, d_x_alt, M, H, stream_);
        std::swap(d_x_cur, d_x_alt);
    }

    // LM head
    launch_hc_pre_rmsnorm_q8_1(d_x_cur, d_pre_mix_, reinterpret_cast<const float*>(output_norm_->d_ptr),
        d_cur_f32_, d_cur_q8_1_, M, H, cfg.rms_norm_eps, stream_);
    launch_dense_gemv_multi(output_w_->d_ptr, output_w_->type, d_cur_q8_1_, d_logits_, M, cfg.n_vocab, H, stream_);
    cudaStreamSynchronize(stream_);

    // 統計集計（真値コールドミス集合 vs 各手法の予測コールドミス集合）
    for (int tgt = 0; tgt < L; ++tgt) {
        std::vector<uint8_t> is_actual_cold(static_cast<size_t>(E), 0);
        uint64_t n_actual_cold = 0;
        for (int32_t e : actual_top6[static_cast<size_t>(tgt)]) {
            if (e >= 0 && e < E && slot_tbl[static_cast<size_t>(tgt) * E + e] < 0 && !is_actual_cold[static_cast<size_t>(e)]) {
                is_actual_cold[static_cast<size_t>(e)] = 1;
                ++n_actual_cold;
            }
        }
        stats.layer_cold_misses[tgt] += n_actual_cold;
        stats.layer_eval_count[tgt]  += 1;

        for (int m_id = 0; m_id < SpecLookaheadStats::kNumMethods; ++m_id) {
            const auto& p8 = pred_top8[static_cast<size_t>(m_id)][static_cast<size_t>(tgt)];
            if (p8.empty()) continue;
            stats.actual_cold_total[m_id] += n_actual_cold;

            // (a) Top-6, votes >= 1
            std::vector<uint8_t> seen_v1(static_cast<size_t>(E), 0);
            uint64_t sub_v1 = 0, hit_v1 = 0;
            for (int tok = 0; tok < M; ++tok) {
                for (int k = 0; k < 6; ++k) {
                    const int32_t e = p8[static_cast<size_t>(tok) * 8 + k];
                    if (e >= 0 && e < E && slot_tbl[static_cast<size_t>(tgt) * E + e] < 0 && !seen_v1[static_cast<size_t>(e)]) {
                        seen_v1[static_cast<size_t>(e)] = 1;
                        ++sub_v1;
                        if (is_actual_cold[static_cast<size_t>(e)]) ++hit_v1;
                    }
                }
            }
            stats.pred_cold_sub_v1[m_id] += sub_v1;
            stats.pred_cold_hit_v1[m_id] += hit_v1;

            // (b) Top-8, votes >= 2 & (c) K=1
            std::vector<int> votes(static_cast<size_t>(E), 0);
            for (int tok = 0; tok < M; ++tok) {
                for (int k = 0; k < 8; ++k) {
                    const int32_t e = p8[static_cast<size_t>(tok) * 8 + k];
                    if (e >= 0 && e < E && slot_tbl[static_cast<size_t>(tgt) * E + e] < 0) {
                        votes[static_cast<size_t>(e)] += 1;
                    }
                }
            }
            uint64_t sub_v2 = 0, hit_v2 = 0;
            int best_e = -1, best_v = 1;
            for (int e = 0; e < E; ++e) {
                if (votes[static_cast<size_t>(e)] >= 2) {
                    ++sub_v2;
                    if (is_actual_cold[static_cast<size_t>(e)]) ++hit_v2;
                    if (votes[static_cast<size_t>(e)] > best_v) {
                        best_v = votes[static_cast<size_t>(e)];
                        best_e = e;
                    }
                }
            }
            stats.pred_cold_sub_v2[m_id] += sub_v2;
            stats.pred_cold_hit_v2[m_id] += hit_v2;
            if (best_e >= 0) {
                stats.pred_cold_sub_k1[m_id] += 1;
                if (is_actual_cold[static_cast<size_t>(best_e)]) stats.pred_cold_hit_k1[m_id] += 1;
            }

            if (m_id == 4 && tgt >= 1) {
                if (layer_had_miss[static_cast<size_t>(tgt - 1)]) {
                    stats.m2_on_miss_actual += n_actual_cold;
                    stats.m2_on_miss_sub_v1 += sub_v1; stats.m2_on_miss_hit_v1 += hit_v1;
                    stats.m2_on_miss_sub_v2 += sub_v2; stats.m2_on_miss_hit_v2 += hit_v2;
                } else {
                    stats.m2_on_hit_actual += n_actual_cold;
                    stats.m2_on_hit_sub_v1 += sub_v1; stats.m2_on_hit_hit_v1 += hit_v1;
                    stats.m2_on_hit_sub_v2 += sub_v2; stats.m2_on_hit_hit_v2 += hit_v2;
                }
            }
        }
    }

    cleanup();
    return true;
}

bool Ds41GpuModel::begin_async_txdr_verify(
    int slot_id,
    int pos,
    int32_t in_tok,
    int32_t cand_tok,
    const std::vector<int32_t>& pass1_hints) {

    if (!moe_.has_delta() || slot_id < 0 || slot_id >= n_kv_slots_ || pos < 0) return false;
    if (async_txdr_.active) {
        cancel_async_txdr_verify();
    }
    const ModelConfig& cfg = store_.config();
    const int H = cfg.n_embd;

    async_txdr_.active     = true;
    async_txdr_.slot_id    = slot_id;
    async_txdr_.pos        = pos;
    async_txdr_.cur_il     = 0;
    async_txdr_.in_tok     = in_tok;
    async_txdr_.cand_tok   = cand_tok;
    async_txdr_.cur_is_b   = false;
    async_txdr_.next_la_il = std::min(cfg.n_layers, kTieqDeltaLaBanks);

    // 入力トークンの Embedding のみ先行生成し、d_async_x_a_ / d_async_pre_mix_ に保持する。
    cudaMemcpyAsync(d_tok_ids_, &in_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    launch_embed_q8_0_to_hc(tok_embd_->d_ptr, d_tok_ids_, d_async_x_a_, d_async_pre_mix_, 1, H, stream_);
    cudaStreamSynchronize(stream_);

    // 先読みリング (最大 kTieqDeltaLaBanks=6 層) を即座に NVMe O_DIRECT ワーカーへ投入し、
    // 通常 TIEQ1 先行生成の裏で SSD 読込を並列開始する (SSD 待ち 0 ms で即リターン)。
    moe_.start_pass1_delta_window(pass1_hints, 0, kTieqDeltaLaBanks);
    return true;
}

int Ds41GpuModel::step_async_txdr_verify(bool block_until_done) {
    if (!async_txdr_.active) return 0;

    const ModelConfig& cfg = store_.config();
    const int L = cfg.n_layers;
    const int H = cfg.n_embd;
    const int oa_dim = cfg.o_group_count * cfg.o_lora_rank;
    const int group_K = (cfg.n_heads / cfg.o_group_count) * cfg.head_dim_k;
    const float idx_w_scale = 1.0f / std::sqrt(static_cast<float>(cfg.indexer_head_dim * cfg.indexer_heads));

    Ds41KvCache& kv = slot_kv(async_txdr_.slot_id);
    const auto& hist = slot_hist(async_txdr_.slot_id);
    const int pos = async_txdr_.pos;
    const std::vector<int32_t> h_pos = { pos };

    // 同一 CUDA stream_ 上で通常 TIEQ1 ラウンドと時分割実行するため、作業バッファの競合はない。
    // ただしメイン KV (d_raw_kv / d_comp_kv / d_comp_state_kv) は一切書き換えない。
    int advanced = 0;
    while (async_txdr_.cur_il < L) {
        const int il = async_txdr_.cur_il;
        if (!block_until_done && !moe_.is_delta_la_layer_ready(il)) {
            break;
        }
        if (advanced == 0) {
            cudaMemcpyAsync(d_pos_, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        }

        float* d_x_cur = async_txdr_.cur_is_b ? d_async_x_b_ : d_async_x_a_;
        float* d_x_alt = async_txdr_.cur_is_b ? d_async_x_a_ : d_async_x_b_;
        const Ds41LayerWeights& lw = layers_[static_cast<size_t>(il)];

        // DSpark 抽出層 (37, 38, 39) の隠れ状態を独立バッファへ退避 (ロールバック時に使用)
        for (size_t ei = 0; ei < extract_layers_.size(); ++ei) {
            if (extract_layers_[ei] == il && ei < d_async_ext_.size() && d_async_ext_[ei] != nullptr) {
                const dim3 egrid((H + 255) / 256, 1, 1);
                kernel_hc_mean_extract<<<egrid, 256, 0, stream_>>>(d_x_cur, d_async_ext_[ei], 1, H);
            }
        }

        // Step A: Engram (hist[0..pos] のみ参照、読取専用)
        const int eg_idx = engram_.engram_index(il);
        if (eg_idx >= 0) {
            if (!engram_.apply_layer(eg_idx, store_, hist, h_pos, d_x_cur, tok_embd_->d_ptr, stream_)) {
                cancel_async_txdr_verify();
                return -1;
            }
        }

        // Step B: Attention mHC mix + RMSNorm + Q8_1
        launch_hc_mix_sinkhorn(
            d_x_cur,
            reinterpret_cast<const float*>(lw.hc_attn_fn->d_ptr),
            reinterpret_cast<const float*>(lw.hc_attn_scale->d_ptr),
            reinterpret_cast<const float*>(lw.hc_attn_base->d_ptr),
            d_attn_pre_, d_post_, d_comb_,
            1, H, cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters, stream_);
        launch_hc_pre_rmsnorm_q8_1(
            d_x_cur, d_async_pre_mix_, reinterpret_cast<const float*>(lw.attn_norm->d_ptr),
            d_cur_f32_, d_cur_q8_1_, 1, H, cfg.rms_norm_eps, stream_);

        // Step C: Attention (非破壊: use_direct_cur_kv 経路で d_kv_f16_ を直接参照し、d_async_raw_kv_ へ保存)
        const int ratio = kv.compress_ratio[il];
        const RopeParams& rp = (ratio == 0) ? rope_raw_ : rope_comp_;
        launch_dense_gemv_multi(lw.wq_a->d_ptr, lw.wq_a->type, d_cur_q8_1_, d_qr_f32_, 1, cfg.q_lora_rank, H, stream_);
        launch_rmsnorm_q8_1(d_qr_f32_, reinterpret_cast<const float*>(lw.attn_q_a_norm->d_ptr),
                            d_qr_f32_, d_qr_q8_1_, 1, cfg.q_lora_rank, cfg.rms_norm_eps, stream_);
        launch_dense_gemv_multi(lw.wq_b->d_ptr, lw.wq_b->type, d_qr_q8_1_, d_q_f32_,
                                1, cfg.n_heads * cfg.head_dim_k, cfg.q_lora_rank, stream_);
        launch_rope_inplace(d_q_f32_, d_pos_, 1, cfg.n_heads, cfg.head_dim_k, rp, true, stream_);

        launch_dense_gemv_multi(lw.wkv->d_ptr, lw.wkv->type, d_cur_q8_1_, d_kv_f32_, 1, cfg.head_dim_k, H, stream_);
        launch_rmsnorm_q8_1(d_kv_f32_, reinterpret_cast<const float*>(lw.attn_kv_norm->d_ptr),
                            d_kv_f32_, nullptr, 1, cfg.head_dim_k, cfg.rms_norm_eps, stream_);
        launch_rope_inplace(d_kv_f32_, d_pos_, 1, 1, cfg.head_dim_k, rp, true, stream_);
        launch_f32_to_f16(d_kv_f32_, d_kv_f16_, cfg.head_dim_k, stream_);
        cudaMemcpyAsync(d_async_raw_kv_ + static_cast<size_t>(il) * cfg.head_dim_k,
                        d_kv_f16_, static_cast<size_t>(cfg.head_dim_k) * sizeof(half),
                        cudaMemcpyDeviceToDevice, stream_);

        half* raw_kv_layer = kv.d_raw_kv + static_cast<size_t>(il) * kRawKvRingSlots * cfg.head_dim_k;
        half* comp_kv_cache = nullptr;
        if (ratio > 0) {
            const int src_id = kv.kv_source_id[il];
            comp_kv_cache = kv.d_comp_kv + kv.comp_src_offset[src_id];
            half* idx_k_cache = kv.d_idx_k + kv.idx_src_offset[src_id];
            if (kv.is_kv_source_layer[il] && src_id >= 0 && src_id < kMaxKvSources) {
                // 圧縮 KV ソース層の入力のみ退避し、ロールバック確定時に初めて comp_kv_update を適用する。
                float* dst_ckv = d_async_comp_kv_ + static_cast<size_t>(src_id) * cfg.head_dim_k;
                float* dst_csc = d_async_comp_sc_ + static_cast<size_t>(src_id) * cfg.head_dim_k;
                launch_bf16_gemv(reinterpret_cast<const __nv_bfloat16*>(lw.comp_wkv->d_ptr),
                                 d_cur_f32_, dst_ckv, 1, cfg.head_dim_k, H, 1.0f, stream_);
                if (lw.comp_wgate != nullptr && ratio > 1) {
                    launch_bf16_gemv(reinterpret_cast<const __nv_bfloat16*>(lw.comp_wgate->d_ptr),
                                     d_cur_f32_, dst_csc, 1, cfg.head_dim_k, H, 1.0f, stream_);
                }
            }
            if (kv.is_idx_src_layer[il]) {
                const int max_vis = (pos + 1) / ratio;
                if (max_vis > cfg.indexer_top_k) {
                    launch_dense_gemv_multi(lw.idx_q_b->d_ptr, lw.idx_q_b->type, d_qr_q8_1_, d_idx_q_f32_,
                                            1, cfg.indexer_heads * cfg.indexer_head_dim, cfg.q_lora_rank, stream_);
                    launch_rope_inplace(d_idx_q_f32_, d_pos_, 1, cfg.indexer_heads, cfg.indexer_head_dim, rope_idx_, true, stream_);
                    launch_bf16_gemv(reinterpret_cast<const __nv_bfloat16*>(lw.idx_proj->d_ptr),
                                     d_cur_f32_, d_idx_w_f32_, 1, cfg.indexer_heads, H, idx_w_scale, stream_);
                }
                launch_indexer_topk(d_idx_q_f32_, d_idx_w_f32_, idx_k_cache, d_pos_,
                                    kv.d_topk_idx, kv.d_topk_count,
                                    1, ratio, cfg.indexer_heads, cfg.indexer_head_dim,
                                    cfg.indexer_top_k, pos, stream_);
            }
        }

        launch_dsv41_mqa_attn_derope_q8_1(
            d_q_f32_, raw_kv_layer, comp_kv_cache,
            (ratio > 0) ? kv.d_topk_idx : nullptr,
            (ratio > 0) ? kv.d_topk_count : nullptr,
            reinterpret_cast<const float*>(lw.attn_sinks->d_ptr),
            d_pos_, nullptr, d_attn_out_q8_1_,
            1, cfg.n_heads, cfg.sliding_window, ratio, rp, stream_,
            d_kv_f16_, pos);

        launch_grouped_wo_a(lw.wo_a->d_ptr, lw.wo_a->type, d_attn_out_q8_1_, d_wo_a_f32_,
                            1, cfg.o_group_count, cfg.o_lora_rank, group_K, stream_);
        launch_quantize_q8_1(d_wo_a_f32_, d_wo_a_q8_1_, 1, oa_dim, stream_);
        launch_dense_gemv_multi(lw.wo_b->d_ptr, lw.wo_b->type, d_wo_a_q8_1_, d_attn_out_f32_, 1, H, oa_dim, stream_);
        launch_hc_post(d_attn_out_f32_, d_x_cur, d_post_, d_comb_, d_x_alt, 1, H, stream_);
        std::swap(d_x_cur, d_x_alt);
        async_txdr_.cur_is_b = !async_txdr_.cur_is_b;

        // Step D: FFN mHC mix (d_async_pre_mix_ を次層向けに更新) + Shared Expert + TXDR-TIEQ1 MoE
        launch_hc_mix_sinkhorn(
            d_x_cur,
            reinterpret_cast<const float*>(lw.hc_ffn_fn->d_ptr),
            reinterpret_cast<const float*>(lw.hc_ffn_scale->d_ptr),
            reinterpret_cast<const float*>(lw.hc_ffn_base->d_ptr),
            d_async_pre_mix_, d_post_, d_comb_,
            1, H, cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters, stream_);
        launch_hc_pre_rmsnorm_q8_1(
            d_x_cur, d_attn_pre_, reinterpret_cast<const float*>(lw.ffn_norm->d_ptr),
            d_cur_f32_, d_cur_q8_1_, 1, H, cfg.rms_norm_eps, stream_);

        const float clamp_exp = (il < static_cast<int>(cfg.swiglu_clamp_exp.size())) ? cfg.swiglu_clamp_exp[il] : 10.0f;
        const float clamp_sh  = (il < static_cast<int>(cfg.swiglu_clamp_shexp.size())) ? cfg.swiglu_clamp_shexp[il] : 10.0f;
        auto run_shexp = [&]() {
            launch_fused_shexp_glu(lw.shexp_gate->d_ptr, lw.shexp_up->d_ptr, lw.shexp_up->type,
                                   d_cur_q8_1_, d_shexp_mid_f32_, 1, cfg.n_ff_exp, H, clamp_sh, stream_);
            launch_quantize_q8_1(d_shexp_mid_f32_, d_shexp_mid_q8_1_, 1, cfg.n_ff_exp, stream_);
            launch_dense_gemv_multi(lw.shexp_down->d_ptr, lw.shexp_down->type,
                                    d_shexp_mid_q8_1_, d_shexp_out_f32_, 1, H, cfg.n_ff_exp, stream_);
        };
        auto no_spec_la = [](const float*, int) -> bool { return false; };

        const bool prev_delta = moe_.use_delta_pass();
        moe_.set_use_delta_pass(true);
        const bool moe_ok = moe_.forward_layer_with_overlap_and_spec(
            il,
            reinterpret_cast<const __nv_bfloat16*>(lw.ffn_gate_inp->d_ptr),
            reinterpret_cast<const float*>(lw.exp_probs_b->d_ptr),
            d_cur_f32_, d_moe_out_f32_, 1, clamp_exp, stream_,
            run_shexp, no_spec_la);
        moe_.set_use_delta_pass(prev_delta);
        if (!moe_ok) {
            cancel_async_txdr_verify();
            return -1;
        }

        launch_vec_add(d_moe_out_f32_, d_shexp_out_f32_, d_ffn_out_f32_, H, stream_);
        launch_hc_post(d_ffn_out_f32_, d_x_cur, d_post_, d_comb_, d_x_alt, 1, H, stream_);
        async_txdr_.cur_is_b = !async_txdr_.cur_is_b;
        ++async_txdr_.cur_il;
        ++advanced;

        // 解放されたバンク (il % kTieqDeltaLaBanks) へ即座に次ウィンドウ層を補充し NVMe を 100% 飽和させる。
        if (async_txdr_.next_la_il < L) {
            moe_.enqueue_pass1_delta_window(async_txdr_.next_la_il, 1);
            ++async_txdr_.next_la_il;
        }
    }
    return advanced;
}

int32_t Ds41GpuModel::finish_async_txdr_verify(bool& out_matched) {
    out_matched = true;
    if (!async_txdr_.active) return 0;

    const ModelConfig& cfg = store_.config();
    const int L = cfg.n_layers;
    const int H = cfg.n_embd;
    if (async_txdr_.cur_il < L) {
        step_async_txdr_verify(true);
    }

    float* d_x_cur = async_txdr_.cur_is_b ? d_async_x_b_ : d_async_x_a_;
    for (size_t ei = 0; ei < extract_layers_.size(); ++ei) {
        if (extract_layers_[ei] == L && ei < d_async_ext_.size() && d_async_ext_[ei] != nullptr) {
            const dim3 egrid((H + 255) / 256, 1, 1);
            kernel_hc_mean_extract<<<egrid, 256, 0, stream_>>>(d_x_cur, d_async_ext_[ei], 1, H);
        }
    }

    // LM Head -> 正確な TXDR-TIEQ1 Top-1 トークンを算出
    launch_hc_pre_rmsnorm_q8_1(
        d_x_cur, d_async_pre_mix_,
        reinterpret_cast<const float*>(output_norm_->d_ptr),
        d_cur_f32_, d_cur_q8_1_, 1, H, cfg.rms_norm_eps, stream_);
    launch_dense_gemv_multi(output_w_->d_ptr, output_w_->type,
                            d_cur_q8_1_, d_logits_, 1, cfg.n_vocab, H, stream_);
    const int32_t txdr_tok = argmax_logit(0);
    out_matched = (txdr_tok == async_txdr_.cand_tok);

    // 厳密な TXDR raw_kv (40 層 x 1 トークン = 40 KiB) をメイン KV の pos 位置へ反映する。
    Ds41KvCache& kv = slot_kv(async_txdr_.slot_id);
    const int pos = async_txdr_.pos;
    const int kv_slot = pos & (kRawKvRingSlots - 1);
    for (int il = 0; il < L; ++il) {
        half* dst_raw = kv.d_raw_kv + (static_cast<size_t>(il) * kRawKvRingSlots + static_cast<size_t>(kv_slot)) * cfg.head_dim_k;
        const half* src_raw = d_async_raw_kv_ + static_cast<size_t>(il) * cfg.head_dim_k;
        cudaMemcpyAsync(dst_raw, src_raw, static_cast<size_t>(cfg.head_dim_k) * sizeof(half),
                        cudaMemcpyDeviceToDevice, stream_);
    }

    // 不一致 (ロールバック確定) 時は圧縮 KV と DSpark 抽出バッファも厳密 TXDR 状態へ同期する。
    if (!out_matched) {
        cudaMemcpyAsync(d_pos_, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        for (int il = 0; il < L; ++il) {
            const int ratio = kv.compress_ratio[il];
            if (ratio <= 0 || !kv.is_kv_source_layer[il]) continue;
            const int src_id = kv.kv_source_id[il];
            if (src_id < 0 || src_id >= kMaxKvSources) continue;
            const Ds41LayerWeights& lw = layers_[static_cast<size_t>(il)];
            const float* src_ckv = d_async_comp_kv_ + static_cast<size_t>(src_id) * cfg.head_dim_k;
            const float* src_csc = (lw.comp_wgate != nullptr && ratio > 1)
                                 ? (d_async_comp_sc_ + static_cast<size_t>(src_id) * cfg.head_dim_k)
                                 : src_ckv;
            half* comp_kv_cache = kv.d_comp_kv + kv.comp_src_offset[src_id];
            half* idx_k_cache   = kv.d_idx_k + kv.idx_src_offset[src_id];
            float* ring_kv = kv.d_comp_state_kv + static_cast<size_t>(src_id) * kCompStateRingSlots * cfg.head_dim_k;
            float* ring_sc = kv.d_comp_state_score + static_cast<size_t>(src_id) * kCompStateRingSlots * cfg.head_dim_k;
            launch_comp_kv_update(
                src_ckv, src_csc, d_pos_,
                reinterpret_cast<const float*>(lw.comp_norm->d_ptr),
                lw.idx_k ? reinterpret_cast<const __nv_bfloat16*>(lw.idx_k->d_ptr) : nullptr,
                lw.idx_k_norm ? reinterpret_cast<const float*>(lw.idx_k_norm->d_ptr) : nullptr,
                ring_kv, ring_sc, comp_kv_cache, lw.idx_k ? idx_k_cache : nullptr,
                1, ratio, cfg.head_dim_k, cfg.indexer_head_dim,
                cfg.rms_norm_eps, rope_comp_, rope_idx_, stream_);
        }
        auto& ext_dst = d_extracted_slots_[async_txdr_.slot_id];
        for (size_t ei = 0; ei < d_async_ext_.size() && ei < ext_dst.size(); ++ei) {
            if (d_async_ext_[ei] != nullptr && ext_dst[ei] != nullptr) {
                cudaMemcpyAsync(ext_dst[ei], d_async_ext_[ei],
                                static_cast<size_t>(H) * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream_);
            }
        }
    }
    cudaStreamSynchronize(stream_);
    moe_.end_pass1_delta_prefetch();
    async_txdr_.active = false;
    return txdr_tok;
}

void Ds41GpuModel::cancel_async_txdr_verify() {
    if (!async_txdr_.active) return;
    cudaStreamSynchronize(stream_);
    moe_.end_pass1_delta_prefetch();
    async_txdr_.active = false;
}

}  // namespace sd_gpu
