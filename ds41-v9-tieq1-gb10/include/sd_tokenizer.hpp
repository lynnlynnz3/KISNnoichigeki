// ============================================================================
// sd_tokenizer.hpp
//
// 責務 (Responsibility):
//   - DeepSeek-V4.1 GGUF シャード 0 から GPT-2 Byte-Level BPE 語彙・マージ表・
//     制御トークンを読み込み、encode() / decode() / format_chat() を提供する。
//   - 外部ライブラリ依存ゼロ（標準 C++17 のみ）。
//
// ここでは扱わないこと (Out of Scope):
//   - CUDA 推論処理および HTTP ネットワーク処理（sd_server.cpp の責務）。
// ============================================================================
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace sd_gpu {

struct ChatMessage {
    std::string role;
    std::string content;
};

class Ds41BpeTokenizer {
public:
    Ds41BpeTokenizer() = default;

    // GGUF シャード 0（またはディレクトリ）から tokenizer.ggml.* を読み込む
    bool load_from_gguf(const std::string& gguf_file_or_dir);

    // テキストをトークン ID 列へ変換（特殊トークンを完全優先分割）
    std::vector<int32_t> encode(const std::string& text, bool add_bos = false) const;

    // 1 トークン ID を UTF-8 文字列へ変換（制御トークンは既定で空文字）
    std::string decode_token(int32_t id, bool skip_special = true) const;

    // トークン列を UTF-8 文字列へ変換
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = true) const;

    // DeepSeek-V4.1 (ds41_chat_template.jinja 準拠) チャットテンプレート整形
    // enable_thinking=true 時は <｜Assistant｜><think>、false 時は <｜Assistant｜></think> で開始する。
    std::string format_chat(const std::vector<ChatMessage>& messages,
                            bool add_generation_prompt = true,
                            bool enable_thinking = false) const;

    bool is_eog(int32_t id) const;
    // チャット応答中に別ターン (<｜User｜>/<｜Assistant｜>) へ逸脱するのも停止境界として扱う
    bool is_chat_stop(int32_t id) const;
    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    int vocab_size() const { return static_cast<int>(tokens_.size()); }

private:
    void init_byte_tables();
    void encode_normal_chunk(const std::string& chunk, std::vector<int32_t>& out) const;

    std::vector<std::string> tokens_;
    std::vector<int32_t> token_types_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> merge_ranks_;

    // 優先的に完全一致させる制御・特殊トークン一覧（長い順）
    std::vector<std::pair<std::string, int32_t>> special_tokens_;

    int32_t bos_id_ = 0;
    int32_t eos_id_ = 1;
    std::vector<int32_t> eog_ids_;
    std::vector<int32_t> chat_stop_ids_;

    // GPT-2 byte <-> unicode (UTF-8) テーブル
    std::string byte_to_u8_[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte_;
};

}  // namespace sd_gpu
