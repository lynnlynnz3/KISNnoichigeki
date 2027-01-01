// ============================================================================
// sd_config.hpp
//
// 責務 (Responsibility):
//   - SynapseDirect GPU-Resident エンジンのモデル設定構造体、GGML 量子化型 ID、
//     単位付き定数、および opt-in 環境変数ヘルパを定義する。
//   - モデル固有値（GGUF KV から動的読込）と装置固有値・調整可能値を明確に分離する。
//
// ここでは扱わないこと (Out of Scope):
//   - GGUF ファイルのバイナリ読込処理（sd_gguf.cpp の責務）。
//   - CUDA カーネルの実装と起動（sd_dense_kernels.cu 等の責務）。
// ============================================================================
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace sd_gpu {

// GGML 量子化型 ID（GGUF v3 バイナリ仕様上の不変 ABI 番号）
enum class GgmlType : uint32_t {
    kF32   = 0,
    kF16   = 1,
    kQ4_0  = 2,
    kQ8_0  = 8,
    kQ8_1  = 9,
    kQ2_K  = 10,
    kQ4_K  = 12,
    kQ6_K  = 14,
    kBF16  = 30,
    kMXFP4 = 39,
};

// 量子化ブロック構造のサイズ定数（単位: 要素数 / バイト数）
constexpr int kQ8_0BlockElems     = 32;   // block_q8_0 の要素数 [elements]
constexpr int kQ8_0BlockBytes     = 34;   // 2B half d + 32B int8 qs [bytes]
constexpr int kQ8_1BlockElems     = 32;   // block_q8_1 の要素数 [elements]
constexpr int kQ8_1BlockBytes     = 36;   // 4B half2 ds + 32B int8 qs [bytes]
constexpr int kQ4_KBlockElems     = 256;  // block_q4_K の要素数 [elements]
constexpr int kQ4_KBlockBytes     = 144;  // 2B d + 2B dmin + 12B scales + 128B qs = 9 * 16B [bytes]
constexpr int kQ6_KBlockElems     = 256;  // block_q6_K の要素数 [elements]
constexpr int kQ6_KBlockBytes     = 210;  // 128B ql + 64B qh + 16B scales + 2B d [bytes]
constexpr int kQ2_KBlockElems     = 256;  // block_q2_K の要素数 [elements]
constexpr int kQ2_KBlockBytes     = 84;   // 16B scales + 64B qs + 4B d/dmin [bytes]
constexpr int kMXFP4BlockElems    = 32;   // block_mxfp4 の要素数 [elements]
constexpr int kMXFP4BlockBytes    = 17;   // 1B E8M0 共通指数 + 16B パック済み FP4 E2M1 [bytes]

// 装置・実行エンジン上限定数（単位明記）
constexpr int kMaxLayersSupported      = 128;   // 対応する最大層数 [layers]
constexpr int kMaxSpecVerifyTokens     = 12;     // 投機検証バッチ上限（DSpark n_max=8 + 1） [tokens]
constexpr int kHcStreamCount           = 4;     // DeepSeek-V4 mHC 並列ストリーム数 [streams]
constexpr int kHcMixDim                = 24;    // (2 + 4) * 4 = pre(4) + post(4) + comb(16) [floats]
constexpr int kTieqSvq8RecordBytes     = 4352;  // TIEQ-v2 SVQ8 1 ニューロンレコードサイズ [bytes]
constexpr size_t kGgufDefaultAlignBytes = 32;   // GGUF v3 既定テンソルアライメント [bytes]

// モデルハイパーパラメータ（GGUF KV メタデータから実行時に自動読込）
struct ModelConfig {
    std::string arch;
    std::string model_name;

    int n_layers             = 0;     // 例: DS41 = 40 [layers]
    int n_embd               = 0;     // 例: DS41 = 5120 [dims]
    int n_vocab              = 0;     // 例: DS41 = 129280 [tokens]
    int n_heads              = 0;     // 例: DS41 = 64 [heads]
    int n_heads_kv           = 0;     // 例: DS41 = 1 [heads]
    int head_dim_k           = 0;     // 例: DS41 = 512 [dims]
    int head_dim_v           = 0;     // 例: DS41 = 512 [dims]
    int q_lora_rank          = 0;     // 例: DS41 = 1280 [dims]
    int o_group_count        = 0;     // 例: DS41 = 8 [groups]
    int o_lora_rank          = 0;     // 例: DS41 = 1024 [dims]
    int sliding_window       = 0;     // 例: DS41 = 128 [tokens]
    int rope_dim             = 0;     // 例: DS41 = 64 [dims]
    float rope_freq_base     = 10000.0f;
    float comp_rope_base     = 160000.0f;
    float rope_yarn_factor   = 16.0f;
    int rope_orig_ctx        = 65536;
    float rope_beta_fast     = 32.0f;
    float rope_beta_slow     = 1.0f;
    float rms_norm_eps       = 1e-20f;

    // mHC (Manifold-Constrained Hyper-Connections)
    int hc_count             = kHcStreamCount;
    float hc_eps             = 1e-6f;
    int hc_sinkhorn_iters    = 20;

    // MoE (Mixture of Experts)
    int n_experts            = 0;     // 例: DS41 = 384 [experts]
    int n_experts_used       = 0;     // 例: DS41 = 6 [experts/token]
    int n_ff_exp             = 0;     // 例: DS41 = 2304 [neurons]
    int n_shared_experts     = 0;     // 例: DS41 = 1 [experts]
    int expert_gating_func   = 4;     // 4 = sqrt(softplus(x))
    bool expert_weights_norm = true;
    float expert_weights_scale = 1.5f;

    // Indexer / Compressed KV
    int indexer_heads        = 0;     // 例: DS41 = 32 [heads]
    int indexer_head_dim     = 0;     // 例: DS41 = 128 [dims]
    int indexer_top_k        = 0;     // 例: DS41 = 512 [positions]
    std::vector<int32_t> compress_ratios;      // [n_layers]
    std::vector<float>   swiglu_clamp_exp;     // [n_layers]
    std::vector<float>   swiglu_clamp_shexp;   // [n_layers]

    // Engram
    std::vector<int32_t>  engram_layer_ids;    // 例: [1, 14]
    int engram_heads         = 0;
    int engram_key_len       = 0;
    int engram_max_ngram     = 0;
    int engram_pad_id        = 2;
    std::vector<uint64_t> engram_multipliers;  // [n_eg * max_ngram]
    std::vector<uint64_t> engram_primes;       // [n_eg * (max_ngram-1) * heads]
    std::vector<uint64_t> engram_offsets;      // [n_eg * (max_ngram-1) * heads]
    std::vector<int32_t>  engram_token_map;    // [n_vocab]

    // DSpark / DFlash ドラフタ固有メタデータ
    int dflash_block_size             = 5;
    int dflash_mask_token_id          = 128799;
    bool dflash_sample_from_anchor    = true;
    bool dflash_has_confidence_head   = true;
    std::vector<int32_t> dflash_target_layers; // 例: [37, 38, 39]
};

// 量子化型ごとの 1 行バイト数を返す（失敗時は 0）
inline size_t ggml_row_bytes(GgmlType type, int64_t ne0) {
    switch (type) {
        case GgmlType::kF32:   return static_cast<size_t>(ne0) * 4u;
        case GgmlType::kF16:   return static_cast<size_t>(ne0) * 2u;
        case GgmlType::kBF16:  return static_cast<size_t>(ne0) * 2u;
        case GgmlType::kQ8_0:  return static_cast<size_t>(ne0 / kQ8_0BlockElems) * kQ8_0BlockBytes;
        case GgmlType::kQ4_K:  return static_cast<size_t>(ne0 / kQ4_KBlockElems) * kQ4_KBlockBytes;
        case GgmlType::kQ6_K:  return static_cast<size_t>(ne0 / kQ6_KBlockElems) * kQ6_KBlockBytes;
        case GgmlType::kQ2_K:  return static_cast<size_t>(ne0 / kQ2_KBlockElems) * kQ2_KBlockBytes;
        case GgmlType::kMXFP4: return static_cast<size_t>(ne0 / kMXFP4BlockElems) * kMXFP4BlockBytes;
        default:               return 0;
    }
}

inline const char* ggml_type_name(GgmlType type) {
    switch (type) {
        case GgmlType::kF32:   return "F32";
        case GgmlType::kF16:   return "F16";
        case GgmlType::kBF16:  return "BF16";
        case GgmlType::kQ8_0:  return "Q8_0";
        case GgmlType::kQ4_K:  return "Q4_K";
        case GgmlType::kQ6_K:  return "Q6_K";
        case GgmlType::kQ2_K:  return "Q2_K";
        case GgmlType::kMXFP4: return "MXFP4";
        default:               return "UNKNOWN";
    }
}

// Opt-in 環境変数読取（既定値は必ず名前付き定数から渡す）
inline bool env_flag_enabled(const char* name, bool default_value) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') {
        return default_value;
    }
    return std::atoi(raw) != 0;
}

}  // namespace sd_gpu
