// ============================================================================
// sd_dspark.cuh
//
// 責務 (Responsibility):
//   - DeepSeek-V4.1 専用 GPU 常駐 DSpark ドラフタ（3 層・128 experts Q2_K・
//     block_size=5・Markov + Confidence Head）を提供する。
//   - ターゲットモデル (Ds41GpuModel) の抽出隠れ状態（層 37, 38, 39）と
//     token_embd / output.weight を GPU VRAM 内で直接共有し、
//     ホストコピーゼロ・約 7〜8 ms で 1〜5 トークンを一括ドラフトする。
//
// ここでは扱わないこと (Out of Scope):
//   - 40 層ターゲット本体（sd_model.cu）および HTTP サーバ（sd_server.cpp）。
// ============================================================================
#pragma once

#include "sd_attention.cuh"
#include "sd_config.hpp"
#include "sd_dense_kernels.cuh"
#include "sd_gguf.hpp"
#include "sd_model.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace sd_gpu {

constexpr int kDsparkMaxBlockSize = 10;

class Ds41DsparkDrafter {
public:
    Ds41DsparkDrafter() = default;
    ~Ds41DsparkDrafter();

    Ds41DsparkDrafter(const Ds41DsparkDrafter&) = delete;
    Ds41DsparkDrafter& operator=(const Ds41DsparkDrafter&) = delete;

    // ドラフタ GGUF を GPU アリーナへ全層ロードし、target 側の層抽出フックを登録する。
    bool init(const std::string& dspark_gguf_path, Ds41GpuModel& target);

    // 確定済みターゲット隠れ状態（直近 forward の先頭 n_accept 個、位置 start_pos .. start_pos+n_accept-1）
    // を GPU 内で直接 fc -> enc.output_norm -> 各層 wkv -> KV リングへ注入する（ホストコピーゼロ！）。
    bool inject_target_hidden(Ds41GpuModel& target, int start_pos, int n_accept);

    // 位置 pos0 にある確定トークン id_last をアンカーとして、最大 n_max 個（<= block_size=5）の
    // 投機ドラフトトークンを 1 パスで生成する（conf < p_min で動的早期打ち切り）。
    bool draft_block(
        Ds41GpuModel& target,
        int32_t id_last,
        int pos0,
        int n_max,
        int n_min,
        float p_min,
        std::vector<int32_t>& out_draft_tokens,
        std::vector<float>* out_draft_confs = nullptr);

    // N-Slot 並行実行用アクティブスロット切替 (0..3, 1 スロットあたり 768 KiB)
    void set_active_slot(int slot_id) {
        if (slot_id >= 0 && slot_id < kTieqMaxOooSlots && d_kv_rings_[slot_id] != nullptr) {
            active_slot_ = slot_id;
            d_kv_ring_   = d_kv_rings_[slot_id];
        }
    }

    // KV プレフィックスキャッシュ用スナップショット（d_kv_ring_ 768 KiB を D2D 保存・復元）
    void save_kv_snapshot(cudaStream_t stream);
    void restore_kv_snapshot(cudaStream_t stream);

    int block_size() const { return store_.config().dflash_block_size; }
    size_t total_vram_bytes() const { return store_.total_gpu_bytes(); }

private:
    struct DsparkLayerWeights {
        const GpuTensorView* attn_norm     = nullptr;
        const GpuTensorView* attn_sinks    = nullptr;
        const GpuTensorView* wq_a          = nullptr;
        const GpuTensorView* attn_q_a_norm = nullptr;
        const GpuTensorView* wq_b          = nullptr;
        const GpuTensorView* wkv           = nullptr;
        const GpuTensorView* attn_kv_norm  = nullptr;
        const GpuTensorView* wo_a          = nullptr;
        const GpuTensorView* wo_b          = nullptr;
        const GpuTensorView* hc_attn_fn    = nullptr;
        const GpuTensorView* hc_attn_scale = nullptr;
        const GpuTensorView* hc_attn_base  = nullptr;
        const GpuTensorView* hc_ffn_fn     = nullptr;
        const GpuTensorView* hc_ffn_scale  = nullptr;
        const GpuTensorView* hc_ffn_base   = nullptr;
        const GpuTensorView* ffn_norm      = nullptr;
        const GpuTensorView* ffn_gate_inp  = nullptr;  // F32 [5120, 128]
        const GpuTensorView* exp_probs_b   = nullptr;  // F32 [128]
        const GpuTensorView* gate_exps     = nullptr;  // Q2_K [5120, 2304, 128]
        const GpuTensorView* up_exps       = nullptr;  // Q2_K [5120, 2304, 128]
        const GpuTensorView* down_exps     = nullptr;  // Q2_K [2304, 5120, 128]
        const GpuTensorView* shexp_gate    = nullptr;
        const GpuTensorView* shexp_up      = nullptr;
        const GpuTensorView* shexp_down    = nullptr;
    };

    GgufGpuStore store_;
    std::vector<DsparkLayerWeights> layers_;
    const GpuTensorView* fc_w_          = nullptr;  // Q8_0 [15360, 5120]
    const GpuTensorView* enc_norm_w_    = nullptr;  // F32 [5120]
    const GpuTensorView* output_norm_w_ = nullptr;  // F32 [5120]
    const GpuTensorView* markov_w1_     = nullptr;  // BF16 [256, 129280]
    const GpuTensorView* markov_w2_     = nullptr;  // BF16 [256, 129280]
    const GpuTensorView* conf_proj_w_   = nullptr;  // F32 [5376]

    RopeParams rope_cfg_{};
    int n_extract_ = 3;
    int max_inj_batch_ = 512;

    // ドラフタ専用 KV リング (2 スロット分): 各 [n_layers=3, kRawKvRingSlots=256, 512] FP16 (768 KiB x 2)
    half* d_kv_rings_[kTieqMaxOooSlots] = {};
    int   active_slot_    = 0;
    half* d_kv_ring_      = nullptr;
    half* d_snap_kv_ring_ = nullptr;

    // 作業バッファ（すべて GPU 常駐、ホストコピーゼロ）
    float*     d_concat_enc_    = nullptr;  // [max_inj_batch, 15360]
    BlockQ8_1* d_concat_q8_1_   = nullptr;  // [max_inj_batch, 15360/32]
    float*     d_inp_g_f32_     = nullptr;  // [max_inj_batch, 5120]
    BlockQ8_1* d_inp_g_q8_1_    = nullptr;  // [max_inj_batch, 5120/32]
    float*     d_inj_kv_f32_    = nullptr;  // [max_inj_batch, 512]
    int32_t*   d_pos_buf_       = nullptr;  // [max_inj_batch]

    // ノイズブロック (B = block_size <= 8) 作業バッファ
    int32_t*   d_noise_toks_    = nullptr;  // [B]
    float*     d_x_hc_a_        = nullptr;  // [B, 4, H]
    float*     d_x_hc_b_        = nullptr;  // [B, 4, H]
    float*     d_pre_mix_       = nullptr;  // [B, 4]
    float*     d_attn_pre_      = nullptr;  // [B, 4]
    float*     d_post_          = nullptr;  // [B, 4]
    float*     d_comb_          = nullptr;  // [B, 16]
    float*     d_cur_f32_       = nullptr;  // [B, H]
    BlockQ8_1* d_cur_q8_1_      = nullptr;  // [B, H/32]
    float*     d_qr_f32_        = nullptr;  // [B, 1280]
    BlockQ8_1* d_qr_q8_1_       = nullptr;  // [B, 40]
    float*     d_q_f32_         = nullptr;  // [B, 64*512]
    float*     d_kv_noise_f32_  = nullptr;  // [B, 512]
    half*      d_kv_noise_f16_  = nullptr;  // [B, 512]
    BlockQ8_1* d_attn_out_q8_1_ = nullptr;  // [B, 64*16]
    float*     d_wo_a_f32_      = nullptr;  // [B, 8192]
    BlockQ8_1* d_wo_a_q8_1_     = nullptr;  // [B, 256]
    float*     d_attn_out_f32_  = nullptr;  // [B, H]
    int32_t*   d_top_ids_       = nullptr;  // [B, 3]
    float*     d_top_weights_   = nullptr;  // [B, 3]
    float*     d_moe_mid_       = nullptr;  // [B * 3, 2304]
    BlockQ8_1* d_moe_mid_q8_1_  = nullptr;  // [B * 3, 72]
    float*     d_moe_out_       = nullptr;  // [B, H]
    float*     d_shexp_mid_     = nullptr;  // [B, 2304]
    BlockQ8_1* d_shexp_mid_q8_  = nullptr;  // [B, 72]
    float*     d_shexp_out_     = nullptr;  // [B, H]
    float*     d_ffn_out_       = nullptr;  // [B, H]
    float*     d_conf_inp_      = nullptr;  // [B, H] (pre-norm hc_head)
    float*     d_base_logits_   = nullptr;  // [B, V]
    int32_t*   d_markov_out_tok_= nullptr;  // [1]
    float*     d_markov_out_cnf_= nullptr;  // [1]
};

}  // namespace sd_gpu
