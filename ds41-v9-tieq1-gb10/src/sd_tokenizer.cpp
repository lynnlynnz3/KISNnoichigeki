// ============================================================================
// sd_tokenizer.cpp
//
// 責務 (Responsibility):
//   - DeepSeek-V4.1 GGUF の GPT-2 Byte-Level BPE トークナイザ実装。
//   - 外部ライブラリなしで GGUF シャード 0 の tokenizer.ggml.{tokens,merges,token_type}
//     を直接解析し、制御トークン認識＋BPE マージ＋UTF-8 復元を提供する。
//
// ここでは扱わないこと (Out of Scope):
//   - GPU 推論（sd_model.cu）および HTTP 処理（sd_server.cpp）。
// ============================================================================
#include "sd_tokenizer.hpp"

#include <dirent.h>
#include <sys/stat.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <limits>

namespace sd_gpu {
namespace {

constexpr uint32_t kGgufMagic  = 0x46554747u;
constexpr uint32_t kVtUInt8    = 0;
constexpr uint32_t kVtInt8     = 1;
constexpr uint32_t kVtUInt16   = 2;
constexpr uint32_t kVtInt16    = 3;
constexpr uint32_t kVtUInt32   = 4;
constexpr uint32_t kVtInt32    = 5;
constexpr uint32_t kVtFloat32  = 6;
constexpr uint32_t kVtBool     = 7;
constexpr uint32_t kVtString   = 8;
constexpr uint32_t kVtArray    = 9;
constexpr uint32_t kVtUInt64   = 10;
constexpr uint32_t kVtInt64    = 11;
constexpr uint32_t kVtFloat64  = 12;

size_t scalar_sz(uint32_t vt) {
    switch (vt) {
        case kVtUInt8: case kVtInt8: case kVtBool: return 1;
        case kVtUInt16: case kVtInt16: return 2;
        case kVtUInt32: case kVtInt32: case kVtFloat32: return 4;
        case kVtUInt64: case kVtInt64: case kVtFloat64: return 8;
        default: return 0;
    }
}

bool read_ex(FILE* fp, void* dst, size_t n) {
    return std::fread(dst, 1, n, fp) == n;
}

bool read_str(FILE* fp, std::string& out) {
    uint64_t len = 0;
    if (!read_ex(fp, &len, 8)) return false;
    out.resize(static_cast<size_t>(len));
    return (len == 0) || read_ex(fp, out.data(), static_cast<size_t>(len));
}

bool skip_val(FILE* fp, uint32_t vt) {
    if (vt == kVtString) {
        uint64_t len = 0;
        if (!read_ex(fp, &len, 8)) return false;
        return ::fseeko(fp, static_cast<off_t>(len), SEEK_CUR) == 0;
    }
    if (vt == kVtArray) {
        uint32_t et = 0; uint64_t cnt = 0;
        if (!read_ex(fp, &et, 4) || !read_ex(fp, &cnt, 8)) return false;
        if (et == kVtString) {
            for (uint64_t i = 0; i < cnt; ++i) {
                uint64_t sl = 0;
                if (!read_ex(fp, &sl, 8)) return false;
                if (::fseeko(fp, static_cast<off_t>(sl), SEEK_CUR) != 0) return false;
            }
            return true;
        }
        const size_t s = scalar_sz(et);
        return (s > 0) && (::fseeko(fp, static_cast<off_t>(cnt * s), SEEK_CUR) == 0);
    }
    const size_t s = scalar_sz(vt);
    return (s > 0) && (::fseeko(fp, static_cast<off_t>(s), SEEK_CUR) == 0);
}

std::string cp_to_utf8(uint32_t cp) {
    std::string out;
    if (cp < 0x80u) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    return out;
}

bool is_ascii_letter(unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
bool is_ascii_digit(unsigned char c)  { return (c >= '0' && c <= '9'); }
bool is_ascii_ws(unsigned char c)     { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }

// GPT-2 / DeepSeek 風プリトークン分割（先頭スペース付き語、数字3桁単位、改行、記号を綺麗に分離）
std::vector<std::string> pretokenize_gpt2(const std::string& text) {
    std::vector<std::string> parts;
    const size_t n = text.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        // 1) 改行群
        if (c == '\r' || c == '\n') {
            size_t j = i;
            while (j < n && (text[j] == '\r' || text[j] == '\n')) ++j;
            parts.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        // 2) 単一スペース + 単語（英語/UTF-8文字）または記号
        if (c == ' ' && i + 1 < n) {
            const unsigned char c1 = static_cast<unsigned char>(text[i + 1]);
            if (is_ascii_letter(c1)) {
                size_t j = i + 1;
                while (j < n && is_ascii_letter(static_cast<unsigned char>(text[j]))) ++j;
                parts.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }
            if (c1 >= 0x80u) {
                // 非 ASCII (日本語等) の先頭スペース付き 1 チャンク
                size_t j = i + 1;
                while (j < n && static_cast<unsigned char>(text[j]) >= 0x80u) ++j;
                parts.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }
            if (!is_ascii_ws(c1) && !is_ascii_digit(c1)) {
                size_t j = i + 1;
                while (j < n) {
                    const unsigned char ck = static_cast<unsigned char>(text[j]);
                    if (is_ascii_ws(ck) || is_ascii_letter(ck) || is_ascii_digit(ck) || ck >= 0x80u) break;
                    ++j;
                }
                parts.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }
        }
        // 3) 空白連続（次が単語なら最後の1スペースを残す）
        if (is_ascii_ws(c)) {
            size_t j = i;
            while (j < n && (text[j] == ' ' || text[j] == '\t')) ++j;
            if (j - i > 1 && j < n && text[j - 1] == ' ' && !is_ascii_ws(static_cast<unsigned char>(text[j]))) {
                --j;
            }
            parts.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        // 4) 英字語
        if (is_ascii_letter(c)) {
            size_t j = i;
            while (j < n && is_ascii_letter(static_cast<unsigned char>(text[j]))) ++j;
            parts.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        // 5) 数字（1〜3 桁単位: DeepSeek/Tiktoken 準拠）
        if (is_ascii_digit(c)) {
            size_t j = i;
            while (j < n && is_ascii_digit(static_cast<unsigned char>(text[j])) && (j - i) < 3) ++j;
            parts.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        // 6) 非 ASCII (UTF-8 マルチバイト列)
        if (c >= 0x80u) {
            size_t j = i;
            while (j < n && static_cast<unsigned char>(text[j]) >= 0x80u) ++j;
            parts.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        // 7) ASCII 記号列
        size_t j = i;
        while (j < n) {
            const unsigned char ck = static_cast<unsigned char>(text[j]);
            if (is_ascii_ws(ck) || is_ascii_letter(ck) || is_ascii_digit(ck) || ck >= 0x80u) break;
            ++j;
        }
        parts.push_back(text.substr(i, j - i));
        i = j;
    }
    return parts;
}

}  // namespace

void Ds41BpeTokenizer::init_byte_tables() {
    bool is_direct[256] = {};
    for (int b = 33; b <= 126; ++b) is_direct[b] = true;
    for (int b = 161; b <= 172; ++b) is_direct[b] = true;
    for (int b = 174; b <= 255; ++b) is_direct[b] = true;

    uint32_t extra = 256u;
    cp_to_byte_.clear();
    for (int b = 0; b < 256; ++b) {
        const uint32_t cp = is_direct[b] ? static_cast<uint32_t>(b) : extra++;
        byte_to_u8_[b] = cp_to_utf8(cp);
        cp_to_byte_[cp] = static_cast<uint8_t>(b);
    }
}

bool Ds41BpeTokenizer::load_from_gguf(const std::string& gguf_file_or_dir) {
    init_byte_tables();
    std::string target_file = gguf_file_or_dir;

    struct stat st{};
    if (::stat(gguf_file_or_dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
        DIR* dir = ::opendir(gguf_file_or_dir.c_str());
        if (dir == nullptr) return false;
        std::vector<std::string> files;
        while (const dirent* ent = ::readdir(dir)) {
            std::string nm(ent->d_name);
            if (nm.size() > 5 && nm.substr(nm.size() - 5) == ".gguf") {
                files.push_back(gguf_file_or_dir + "/" + nm);
            }
        }
        ::closedir(dir);
        if (files.empty()) return false;
        std::sort(files.begin(), files.end());
        target_file = files[0];
        // dspark (arch=dflash) 等の補助 GGUF が同じディレクトリに混在しても本体シャードを選ぶ
        for (const auto& cand : files) {
            FILE* cfp = std::fopen(cand.c_str(), "rb");
            if (cfp == nullptr) continue;
            uint32_t cmagic = 0, cver = 0;
            uint64_t cnt = 0, ckv = 0;
            std::string arch;
            if (read_ex(cfp, &cmagic, 4) && cmagic == kGgufMagic &&
                read_ex(cfp, &cver, 4) && read_ex(cfp, &cnt, 8) && read_ex(cfp, &ckv, 8)) {
                for (uint64_t k = 0; k < ckv; ++k) {
                    std::string ck;
                    uint32_t cvt = 0;
                    if (!read_str(cfp, ck) || !read_ex(cfp, &cvt, 4)) break;
                    if (ck == "general.architecture" && cvt == kVtString) {
                        read_str(cfp, arch);
                        break;
                    }
                    if (!skip_val(cfp, cvt)) break;
                }
            }
            std::fclose(cfp);
            if (arch != "dflash" && arch != "clip" && arch != "mmproj") {
                target_file = cand;
                break;
            }
        }
    }

    FILE* fp = std::fopen(target_file.c_str(), "rb");
    if (fp == nullptr) {
        std::fprintf(stderr, "[sd_tokenizer] ERROR: cannot open %s\n", target_file.c_str());
        return false;
    }

    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!read_ex(fp, &magic, 4) || magic != kGgufMagic ||
        !read_ex(fp, &version, 4) || !read_ex(fp, &n_tensors, 8) || !read_ex(fp, &n_kv, 8)) {
        std::fclose(fp);
        return false;
    }

    tokens_.clear();
    token_types_.clear();
    token_to_id_.clear();
    merge_ranks_.clear();
    special_tokens_.clear();
    eog_ids_.clear();
    chat_stop_ids_.clear();

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt = 0;
        if (!read_str(fp, key) || !read_ex(fp, &vt, 4)) {
            std::fclose(fp);
            return false;
        }
        if (key == "tokenizer.ggml.bos_token_id" && (vt == kVtUInt32 || vt == kVtInt32)) {
            uint32_t v = 0; read_ex(fp, &v, 4); bos_id_ = static_cast<int32_t>(v);
        } else if (key == "tokenizer.ggml.eos_token_id" && (vt == kVtUInt32 || vt == kVtInt32)) {
            uint32_t v = 0; read_ex(fp, &v, 4); eos_id_ = static_cast<int32_t>(v);
        } else if (key == "tokenizer.ggml.tokens" && vt == kVtArray) {
            uint32_t et = 0; uint64_t cnt = 0;
            read_ex(fp, &et, 4); read_ex(fp, &cnt, 8);
            tokens_.resize(static_cast<size_t>(cnt));
            token_to_id_.reserve(static_cast<size_t>(cnt) * 2);
            for (uint64_t t = 0; t < cnt; ++t) {
                read_str(fp, tokens_[static_cast<size_t>(t)]);
                token_to_id_[tokens_[static_cast<size_t>(t)]] = static_cast<int32_t>(t);
            }
        } else if (key == "tokenizer.ggml.token_type" && vt == kVtArray) {
            uint32_t et = 0; uint64_t cnt = 0;
            read_ex(fp, &et, 4); read_ex(fp, &cnt, 8);
            token_types_.resize(static_cast<size_t>(cnt));
            read_ex(fp, token_types_.data(), static_cast<size_t>(cnt) * 4u);
        } else if (key == "tokenizer.ggml.merges" && vt == kVtArray) {
            uint32_t et = 0; uint64_t cnt = 0;
            read_ex(fp, &et, 4); read_ex(fp, &cnt, 8);
            merge_ranks_.reserve(static_cast<size_t>(cnt) * 2);
            for (uint64_t m = 0; m < cnt; ++m) {
                std::string pair;
                read_str(fp, pair);
                merge_ranks_[std::move(pair)] = static_cast<int32_t>(m);
            }
        } else {
            if (!skip_val(fp, vt)) { std::fclose(fp); return false; }
        }
    }
    std::fclose(fp);

    // 制御・特殊トークン一覧を収集（長い順にマッチさせる）
    for (size_t i = 0; i < tokens_.size(); ++i) {
        const int32_t tt = (i < token_types_.size()) ? token_types_[i] : 1;
        if (tt == 3 || tt == 4) {
            if (!tokens_[i].empty()) {
                special_tokens_.emplace_back(tokens_[i], static_cast<int32_t>(i));
            }
        }
    }
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    eog_ids_.push_back(eos_id_);
    auto add_eog_if_found = [&](const std::string& s) {
        auto it = token_to_id_.find(s);
        if (it != token_to_id_.end() && std::find(eog_ids_.begin(), eog_ids_.end(), it->second) == eog_ids_.end()) {
            eog_ids_.push_back(it->second);
        }
    };
    add_eog_if_found("<｜end▁of▁sentence｜>");
    add_eog_if_found("<|eot_id|>");

    chat_stop_ids_ = eog_ids_;
    auto add_chat_stop_if_found = [&](const std::string& s) {
        auto it = token_to_id_.find(s);
        if (it != token_to_id_.end() &&
            std::find(chat_stop_ids_.begin(), chat_stop_ids_.end(), it->second) == chat_stop_ids_.end()) {
            chat_stop_ids_.push_back(it->second);
        }
    };
    add_chat_stop_if_found("<｜User｜>");
    add_chat_stop_if_found("<｜Assistant｜>");

    std::printf("[sd_tokenizer] Loaded vocab=%zu merges=%zu special=%zu bos=%d eos=%d\n",
                tokens_.size(), merge_ranks_.size(), special_tokens_.size(), bos_id_, eos_id_);
    return !tokens_.empty();
}

void Ds41BpeTokenizer::encode_normal_chunk(const std::string& chunk, std::vector<int32_t>& out) const {
    auto parts = pretokenize_gpt2(chunk);
    for (const auto& part : parts) {
        std::vector<std::string> syms;
        syms.reserve(part.size());
        for (unsigned char b : part) {
            syms.push_back(byte_to_u8_[b]);
        }
        // Greedy lowest-rank BPE merge
        while (syms.size() >= 2) {
            int32_t best_rank = std::numeric_limits<int32_t>::max();
            size_t best_idx = std::string::npos;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                std::string key;
                key.reserve(syms[i].size() + 1 + syms[i + 1].size());
                key.append(syms[i]);
                key.push_back(' ');
                key.append(syms[i + 1]);
                auto it = merge_ranks_.find(key);
                if (it != merge_ranks_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx  = i;
                }
            }
            if (best_idx == std::string::npos) break;
            syms[best_idx].append(syms[best_idx + 1]);
            syms.erase(syms.begin() + static_cast<ptrdiff_t>(best_idx + 1));
        }
        for (const auto& s : syms) {
            auto it = token_to_id_.find(s);
            if (it != token_to_id_.end()) {
                out.push_back(it->second);
            }
        }
    }
}

std::vector<int32_t> Ds41BpeTokenizer::encode(const std::string& text, bool add_bos) const {
    std::vector<int32_t> out;
    if (add_bos) out.push_back(bos_id_);

    size_t pos = 0;
    const size_t n = text.size();
    while (pos < n) {
        // 次の最も近い特殊トークンを探す
        size_t best_pos = std::string::npos;
        size_t best_len = 0;
        int32_t best_id = -1;
        for (const auto& sp : special_tokens_) {
            if (sp.first.size() < 4) continue;  // 短すぎる非制御記号を除外
            const size_t found = text.find(sp.first, pos);
            if (found != std::string::npos) {
                if (found < best_pos || (found == best_pos && sp.first.size() > best_len)) {
                    best_pos = found;
                    best_len = sp.first.size();
                    best_id  = sp.second;
                    if (best_pos == pos) break;
                }
            }
        }
        if (best_pos == std::string::npos) {
            encode_normal_chunk(text.substr(pos), out);
            break;
        }
        if (best_pos > pos) {
            encode_normal_chunk(text.substr(pos, best_pos - pos), out);
        }
        out.push_back(best_id);
        pos = best_pos + best_len;
    }
    return out;
}

std::string Ds41BpeTokenizer::decode_token(int32_t id, bool skip_special) const {
    if (id < 0 || static_cast<size_t>(id) >= tokens_.size()) return "";
    if (skip_special && static_cast<size_t>(id) < token_types_.size() && token_types_[static_cast<size_t>(id)] == 3) {
        return "";
    }
    const std::string& tok = tokens_[static_cast<size_t>(id)];
    if (!skip_special && static_cast<size_t>(id) < token_types_.size() && token_types_[static_cast<size_t>(id)] == 3) {
        return tok;
    }
    // GPT-2 unicode codepoints -> raw bytes
    std::string out;
    out.reserve(tok.size());
    size_t i = 0;
    while (i < tok.size()) {
        const unsigned char c0 = static_cast<unsigned char>(tok[i]);
        uint32_t cp = 0;
        size_t adv = 1;
        if (c0 < 0x80u) {
            cp = c0;
        } else if ((c0 & 0xE0u) == 0xC0u && i + 1 < tok.size()) {
            cp = ((c0 & 0x1Fu) << 6) | (static_cast<unsigned char>(tok[i + 1]) & 0x3Fu);
            adv = 2;
        } else if ((c0 & 0xF0u) == 0xE0u && i + 2 < tok.size()) {
            cp = ((c0 & 0x0Fu) << 12) | ((static_cast<unsigned char>(tok[i + 1]) & 0x3Fu) << 6)
               | (static_cast<unsigned char>(tok[i + 2]) & 0x3Fu);
            adv = 3;
        } else if ((c0 & 0xF8u) == 0xF0u && i + 3 < tok.size()) {
            cp = ((c0 & 0x07u) << 18) | ((static_cast<unsigned char>(tok[i + 1]) & 0x3Fu) << 12)
               | ((static_cast<unsigned char>(tok[i + 2]) & 0x3Fu) << 6)
               | (static_cast<unsigned char>(tok[i + 3]) & 0x3Fu);
            adv = 4;
        } else {
            out.push_back(static_cast<char>(c0));
            ++i;
            continue;
        }
        auto it = cp_to_byte_.find(cp);
        if (it != cp_to_byte_.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out.append(tok, i, adv);
        }
        i += adv;
    }
    return out;
}

std::string Ds41BpeTokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    for (int32_t id : ids) out.append(decode_token(id, skip_special));
    return out;
}

std::string Ds41BpeTokenizer::format_chat(const std::vector<ChatMessage>& messages,
                                          bool add_generation_prompt,
                                          bool enable_thinking) const {
    std::string s = "<｜begin▁of▁sentence｜>";
    for (const auto& m : messages) {
        if (m.role == "system") {
            s += m.content;
        } else if (m.role == "user") {
            s += "<｜User｜>" + m.content;
        } else if (m.role == "assistant") {
            // マルチターン履歴に前ターンの <think>...</think> が含まれていても
            // DeepSeek-V4.1 仕様どおり最終回答部のみを履歴へ渡す（</think> の二重化を防止）
            std::string reply = m.content;
            const size_t think_end = reply.find("</think>");
            if (think_end != std::string::npos) {
                reply = reply.substr(think_end + std::strlen("</think>"));
            }
            s += "<｜Assistant｜></think>" + reply + "<｜end▁of▁sentence｜>";
        }
    }
    if (add_generation_prompt) {
        s += enable_thinking ? "<｜Assistant｜><think>" : "<｜Assistant｜></think>";
    }
    return s;
}

bool Ds41BpeTokenizer::is_eog(int32_t id) const {
    return std::find(eog_ids_.begin(), eog_ids_.end(), id) != eog_ids_.end();
}

bool Ds41BpeTokenizer::is_chat_stop(int32_t id) const {
    return std::find(chat_stop_ids_.begin(), chat_stop_ids_.end(), id) != chat_stop_ids_.end();
}

}  // namespace sd_gpu
