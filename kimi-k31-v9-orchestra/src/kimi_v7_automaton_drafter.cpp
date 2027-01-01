// SPDX-License-Identifier: MIT
// KISNnoichigeki V7.5 — C++ Product Automaton Drafter & Logit Guard (Implementation)
//
// 責務 (Responsibility):
//   - `kimi_v7_automaton_drafter.h` の全 C ABI をゼロ外部依存 C++17 で実装する。
//   - 構成順序 (初読者向けガイド):
//       1. 名前付き定数 (単位付き) と 128-bit コンテキストハッシュ
//       2. UTF-8 8 状態 RFC-3629 DFA
//       3. Code-Fence Syntax Bracket/Quote PDA
//       4. Aho-Corasick バイト列ポリシー DFA
//       5. Anti-Echo & Periodic Cycle-Breaker ガード
//       6. Static + Online Hippocampus Kimi-WFSA (1..6-gram 遷移グラフ + .kwfsa 永続化)
//       7. Dynamic Context-SAM (C++ O(N) Blumer Suffix Automaton + 増分キャッシュ)
//       8. 直積オートマトン + DSpark 誘導ツリー構築 (`kimi_auto_build_fused_tree`)
//       9. 検証時ロジット直積ガード (`kimi_auto_mask_tree_logits`)
//
// ここでは扱わないこと (Out of Scope):
//   - CUDA カーネル起動・GPU メモリ確保 (本モジュールは完全 CPU 完結・VRAM 0 B)。

#include "kimi_v7_automaton_drafter.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

// ---- 名前付き定数 (単位付き・無説明リテラル禁止) ----
constexpr int32_t kUtf8StateGround = 0;
constexpr int8_t  kUtf8StateInvalid = -1;
constexpr float   kMaskFloorLogit = -1.0e9f;

constexpr uint32_t kWfsaFileMagicU32 = 0x5346574Bu;  // "KWFS" (little-endian)
constexpr uint32_t kWfsaFileVersion = 1u;
constexpr int32_t  kWfsaMaxEdgesPerState = 16;       // 1 文脈状態あたり保持する最大遷移辺数 [edges]
constexpr uint32_t kWfsaMaxEdgeWeight = 100000000u;  // 頻度カウンタ飽和上限 (オーバーフロー防止) [count]
constexpr double   kWfsaSmoothingAlpha = 0.5;        // ラプラス平滑化定数 (低頻度文脈の過信防止)
constexpr double   kWfsaOrderWeightBase = 4.0;       // 文脈長 +1 ごとのバックオフ重み倍率
constexpr int32_t  kWfsaDefaultMinOrder = 2;         // WFSA 展開の既定最小一致長 [tokens]

constexpr int32_t  kSamMaxCachedContextTokens = 16384;  // SAM 増分キャッシュの上限トークン数 [tokens]
constexpr int32_t  kSamMaxQueryTailTokens = 24;         // SAM 接尾辞検索の最大長 [tokens]
constexpr int32_t  kSamSuffixLinkUpdateMaxHops = 8;     // 接尾辞リンク更新の上限ホップ数 (O(1) 保証) [hops]
constexpr double   kSamRecencyDecayWindowTokens = 512.0;  // 直近出現ボーナスの距離スケール [tokens]

constexpr int32_t  kPdaMaxBracketStackDepth = 64;    // 括弧スタックの最大深度 [brackets]
constexpr int32_t  kAntiEchoMaxPromptOffset = 3;     // ユーザー質問先頭からの許容オフセット [tokens]
constexpr int32_t  kCyclePeriod1MinRepeats = 4;      // 周期 1 の連続反復遮断しきい値 [repeats]
constexpr int32_t  kCyclePeriod2MinCopies = 3;       // 周期 2 の連続ブロック遮断しきい値 [copies]
constexpr int32_t  kCyclePeriodMultiMinCopies = 2;   // 周期 3..16 の連続ブロック遮断しきい値 [copies]
constexpr int32_t  kCycleNumericDotMinCopies = 3;    // 数値ドット連打 (`.5.5.5`) の遮断しきい値 [copies]
constexpr int32_t  kCycleMaxTrailingBacktickBytes = 3;  // 連続バッククォート許容上限 (` ``` ` 3 文字まで) [bytes]
constexpr int32_t  kCycleFuzzyWindowTokens = 48;     // 揺らぎ付き反復検出の直近窓長 [tokens]
constexpr int32_t  kCycleFuzzyPrefixLenTokens = 3;   // 揺らぎ付き反復検出の接頭辞長 (3+1=4-gram) [tokens]
constexpr int32_t  kCycleFuzzyMinOccurrences = 3;    // 窓内で同一 4-gram がこの回数以上出現したら次を遮断 [count]
constexpr int32_t  kCycleMaxBannedPerNode = 12;      // 1 ノードあたり周期遮断で禁止する最大トークン数 [tokens]
constexpr int32_t  kPolicyMaxPatterns = 4096;        // Aho-Corasick ポリシー登録の上限パターン数 [patterns]
constexpr int32_t  kPolicyMaxPatternBytes = 512;     // 1 パターンあたりの最大バイト長 [bytes]
constexpr int32_t  kMinTreeNodes = 2;
constexpr float    kDsparkRetainSoftBoost = 2.5f;    // 上位 min_dspark_keep_nodes 保持用のソフト優先度加算
constexpr float    kMinLogProbFloor = -12.0f;        // 対数確率の下限クリップ

// 経過時間計測ヘルパ [ms]
inline double elapsed_ms(
    const std::chrono::steady_clock::time_point& t0,
    const std::chrono::steady_clock::time_point& t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// ---- 1. 128-bit コンテキストハッシュ (衝突確率 < 2^-128) ----
struct WfsaKey {
    uint64_t h1 = 0;
    uint64_t h2 = 0;
    uint8_t  order = 0;

    bool operator==(const WfsaKey& other) const noexcept {
        return h1 == other.h1 && h2 == other.h2 && order == other.order;
    }
};

struct WfsaKeyHasher {
    std::size_t operator()(const WfsaKey& k) const noexcept {
        uint64_t x = k.h1 ^ (k.h2 * 0x9E3779B97F4A7C15ULL) ^ (static_cast<uint64_t>(k.order) << 56);
        x ^= x >> 33;
        x *= 0xFF51AFD7ED558CCDULL;
        x ^= x >> 33;
        return static_cast<std::size_t>(x);
    }
};

inline uint64_t splitmix64_step(uint64_t z) noexcept {
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline WfsaKey compute_wfsa_key(const int32_t* seq, int32_t len) noexcept {
    // 2 系統の独立ハッシュ (FNV-1a 64bit + SplitMix64 連鎖) で衝突を実質ゼロ化
    uint64_t h1 = 14695981039346656037ULL ^ static_cast<uint64_t>(len);
    uint64_t h2 = 0x243F6A8885A308D3ULL ^ (static_cast<uint64_t>(len) * 0x517CC1B727220A95ULL);
    for (int32_t i = 0; i < len; ++i) {
        const uint64_t v = static_cast<uint64_t>(static_cast<uint32_t>(seq[i]));
        h1 ^= v;
        h1 *= 1099511628211ULL;
        h2 = splitmix64_step(h2 ^ (v + 0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(i + 1)));
    }
    return WfsaKey{h1, h2, static_cast<uint8_t>(len)};
}

// ---- 2. RFC-3629 厳密 UTF-8 8 状態 DFA ----
inline int8_t utf8_dfa_step_byte(int8_t state, uint8_t b) noexcept {
    if (state == 0) {
        if (b <= 0x7Fu) return 0;
        if (b >= 0xC2u && b <= 0xDFu) return 1;
        if (b == 0xE0u) return 2;
        if ((b >= 0xE1u && b <= 0xECu) || (b >= 0xEEu && b <= 0xEFu)) return 3;
        if (b == 0xEDu) return 4;
        if (b == 0xF0u) return 5;
        if (b >= 0xF1u && b <= 0xF3u) return 6;
        if (b == 0xF4u) return 7;
        return kUtf8StateInvalid;
    }
    if (state == 1) return (b >= 0x80u && b <= 0xBFu) ? 0 : kUtf8StateInvalid;
    if (state == 2) return (b >= 0xA0u && b <= 0xBFu) ? 1 : kUtf8StateInvalid;
    if (state == 3) return (b >= 0x80u && b <= 0xBFu) ? 1 : kUtf8StateInvalid;
    if (state == 4) return (b >= 0x80u && b <= 0x9Fu) ? 1 : kUtf8StateInvalid;
    if (state == 5) return (b >= 0x90u && b <= 0xBFu) ? 3 : kUtf8StateInvalid;
    if (state == 6) return (b >= 0x80u && b <= 0xBFu) ? 3 : kUtf8StateInvalid;
    if (state == 7) return (b >= 0x80u && b <= 0x8Fu) ? 3 : kUtf8StateInvalid;
    return kUtf8StateInvalid;
}

// ---- 3. Code-Fence Syntax Bracket/Quote PDA ----
enum QuoteMode : uint8_t {
    kCodeNormal = 0,
    kCodeLineComment = 1,
    kCodeSingleQuote = 2,
    kCodeDoubleQuote = 3,
    kCodeTripleSingle = 4,
    kCodeTripleDouble = 5,
};

struct SyntaxPdaState {
    uint8_t in_code_fence = 0;
    uint8_t pending_backticks = 0;  // 0..2: トークン境界を跨ぐ ``` 検出用
    uint8_t quote_mode = kCodeNormal;
    uint8_t escape_next = 0;
    uint8_t just_opened_quote = 0;
    uint8_t just_closed_empty_quote = 0;  // 1='' 直後, 2="" 直後 (''' / """ 遷移検出用)
    uint8_t triple_close_run = 0;         // 0..2: ''' / """ 終端検出用
    uint8_t stack_depth = 0;
    std::array<char, kPdaMaxBracketStackDepth> bracket_stack{};
    // 各スタック枠内の `:` 出現回数と `=` 出現有無 (未閉 `[` による `)` 永久遮断トラップ防止用)
    std::array<uint8_t, kPdaMaxBracketStackDepth> bracket_colon_count{};
    std::array<uint8_t, kPdaMaxBracketStackDepth> bracket_saw_assign{};

    void reset_code_block() noexcept {
        quote_mode = kCodeNormal;
        escape_next = 0;
        just_opened_quote = 0;
        just_closed_empty_quote = 0;
        triple_close_run = 0;
        stack_depth = 0;
    }

    // 1 バイトを PDA で遷移させる。構文違反 (不一致閉じ括弧 / 単一行文字列中の生改行) は false を返す。
    bool step_byte(uint8_t raw_b) noexcept {
        const char ch = static_cast<char>(raw_b);

        // フェンス外: ``` の出現のみ監視し、通常自然文の括弧・引用符には一切干渉しない
        if (!in_code_fence) {
            if (ch == '`') {
                ++pending_backticks;
                if (pending_backticks >= 3u) {
                    in_code_fence = 1;
                    pending_backticks = 0;
                    reset_code_block();
                }
            } else {
                pending_backticks = 0;
            }
            return true;
        }

        // フェンス内: まずコメント・クォート状態を処理
        if (quote_mode == kCodeLineComment) {
            if (ch == '\n') {
                quote_mode = kCodeNormal;
            }
            return true;
        }

        if (quote_mode == kCodeSingleQuote || quote_mode == kCodeDoubleQuote) {
            const char delim = (quote_mode == kCodeSingleQuote) ? '\'' : '"';
            const uint8_t empty_tag = (quote_mode == kCodeSingleQuote) ? 1u : 2u;
            if (escape_next) {
                escape_next = 0;
                just_opened_quote = 0;
                return true;
            }
            if (ch == '\\') {
                escape_next = 1;
                just_opened_quote = 0;
                return true;
            }
            if (ch == '\n' || ch == '\r') {
                // 単一行文字列リテラル内の未エスケープ改行は Python 等で確実に SyntaxError
                return false;
            }
            if (ch == delim) {
                quote_mode = kCodeNormal;
                just_closed_empty_quote = just_opened_quote ? empty_tag : 0u;
                just_opened_quote = 0;
                return true;
            }
            just_opened_quote = 0;
            return true;
        }

        if (quote_mode == kCodeTripleSingle || quote_mode == kCodeTripleDouble) {
            const char delim = (quote_mode == kCodeTripleSingle) ? '\'' : '"';
            if (escape_next) {
                escape_next = 0;
                triple_close_run = 0;
                return true;
            }
            if (ch == '\\') {
                escape_next = 1;
                triple_close_run = 0;
                return true;
            }
            if (ch == delim) {
                ++triple_close_run;
                if (triple_close_run >= 3u) {
                    quote_mode = kCodeNormal;
                    triple_close_run = 0;
                }
            } else {
                triple_close_run = 0;
            }
            return true;
        }

        // ここから kCodeNormal (フェンス内通常コード状態)
        // 3 連バッククォートでコードブロックを閉じる (閉じタグ時はスタックをリセットして閉じ込め防止)
        if (ch == '`') {
            just_closed_empty_quote = 0;
            ++pending_backticks;
            if (pending_backticks >= 3u) {
                in_code_fence = 0;
                pending_backticks = 0;
                reset_code_block();
            }
            return true;
        }
        pending_backticks = 0;

        // 空文字列 '' / "" 直後の 3 つ目のクォートは三重引用符 (docstring) 開始
        if (ch == '\'' && just_closed_empty_quote == 1u) {
            just_closed_empty_quote = 0;
            quote_mode = kCodeTripleSingle;
            triple_close_run = 0;
            escape_next = 0;
            return true;
        }
        if (ch == '"' && just_closed_empty_quote == 2u) {
            just_closed_empty_quote = 0;
            quote_mode = kCodeTripleDouble;
            triple_close_run = 0;
            escape_next = 0;
            return true;
        }
        just_closed_empty_quote = 0;

        if (ch == '#') {
            quote_mode = kCodeLineComment;
            return true;
        }
        if (ch == '\'') {
            quote_mode = kCodeSingleQuote;
            just_opened_quote = 1;
            escape_next = 0;
            return true;
        }
        if (ch == '"') {
            quote_mode = kCodeDoubleQuote;
            just_opened_quote = 1;
            escape_next = 0;
            return true;
        }

        if (ch == ':' && stack_depth > 0) {
            uint8_t& cnt = bracket_colon_count[stack_depth - 1];
            if (cnt < 255u) ++cnt;
            return true;
        }
        if (ch == '=' && stack_depth > 0 && bracket_colon_count[stack_depth - 1] > 0u) {
            bracket_saw_assign[stack_depth - 1] = 1u;
            return true;
        }
        if (ch == '(' || ch == '[' || ch == '{') {
            if (stack_depth < kPdaMaxBracketStackDepth) {
                bracket_stack[stack_depth] = ch;
                bracket_colon_count[stack_depth] = 0u;
                bracket_saw_assign[stack_depth] = 0u;
                ++stack_depth;
            }
            return true;
        }
        if (ch == ')' || ch == ']' || ch == '}') {
            const char need = (ch == ')') ? '(' : ((ch == ']') ? '[' : '{');
            if (stack_depth > 0 && bracket_stack[stack_depth - 1] == need) {
                --stack_depth;
                return true;
            }
            // 未閉ジェネリック型 `[` の後ろで引数リストが続行 (`= None` 出現または 2 個目以降の型注釈 `:`) され、
            // 直下に外側の `(` がある場合は `)` 永久禁止 (`**kwargs2..18` 無限ループ) を防ぐため回復を許可する。
            // 一方、純粋な添字括弧不一致 (`nums[mid)`) や初回未閉検出 (`list[int, target: int`) は厳密遮断を維持する。
            const bool stuck_in_param_list =
                stack_depth >= 2 &&
                bracket_stack[stack_depth - 1] == '[' &&
                bracket_stack[stack_depth - 2] == '(' &&
                (bracket_colon_count[stack_depth - 1] >= 2u ||
                 (bracket_colon_count[stack_depth - 1] >= 1u && bracket_saw_assign[stack_depth - 1] != 0u));
            if (ch == ')' && stuck_in_param_list) {
                stack_depth -= 2;
                return true;
            }
            return false;  // 不一致または過剰な閉じ括弧を構造的に禁止
        }
        return true;
    }

    bool step_bytes(const uint8_t* data, int32_t len) noexcept {
        for (int32_t i = 0; i < len; ++i) {
            if (!step_byte(data[i])) {
                return false;
            }
        }
        return true;
    }
};

// ---- 4. Aho-Corasick バイト列ポリシー DFA ----
struct PolicyAcNode {
    std::array<int32_t, 256> next{};
    int32_t fail = 0;
    uint8_t forbidden = 0;

    PolicyAcNode() {
        next.fill(-1);
    }
};

class PolicyAhoCorasickDfa {
public:
    PolicyAhoCorasickDfa() {
        clear();
    }

    void clear() {
        patterns_.clear();
        nodes_.clear();
        nodes_.emplace_back();
        dirty_ = false;
    }

    bool empty() const noexcept {
        return patterns_.empty();
    }

    bool add_pattern(const uint8_t* bytes, int32_t len) {
        if (bytes == nullptr || len <= 0 || len > kPolicyMaxPatternBytes) {
            return false;
        }
        if (static_cast<int32_t>(patterns_.size()) >= kPolicyMaxPatterns) {
            return false;
        }
        patterns_.emplace_back(bytes, bytes + len);
        dirty_ = true;
        rebuild_now();
        return true;
    }

    // 指定状態からバイト列を遷移させる。禁止受理状態へ到達した場合は -1 を返す。
    int32_t step_bytes(int32_t state, const uint8_t* bytes, int32_t len) const noexcept {
        if (patterns_.empty() || len <= 0) {
            return 0;
        }
        int32_t st = (state >= 0 && state < static_cast<int32_t>(nodes_.size())) ? state : 0;
        for (int32_t i = 0; i < len; ++i) {
            st = nodes_[static_cast<std::size_t>(st)].next[bytes[i]];
            if (nodes_[static_cast<std::size_t>(st)].forbidden) {
                return -1;
            }
        }
        return st;
    }

private:
    void rebuild_now() {
        nodes_.clear();
        nodes_.emplace_back();
        for (const auto& pat : patterns_) {
            int32_t cur = 0;
            for (uint8_t b : pat) {
                int32_t nxt = nodes_[static_cast<std::size_t>(cur)].next[b];
                if (nxt < 0) {
                    nxt = static_cast<int32_t>(nodes_.size());
                    nodes_[static_cast<std::size_t>(cur)].next[b] = nxt;
                    nodes_.emplace_back();
                }
                cur = nxt;
            }
            nodes_[static_cast<std::size_t>(cur)].forbidden = 1;
        }
        // BFS で全 256 バイトの決定性遷移表 (DFA goto + failure link) を事前展開 -> 遷移 O(1)
        std::queue<int32_t> q;
        for (int32_t b = 0; b < 256; ++b) {
            int32_t nxt = nodes_[0].next[static_cast<std::size_t>(b)];
            if (nxt >= 0) {
                nodes_[static_cast<std::size_t>(nxt)].fail = 0;
                q.push(nxt);
            } else {
                nodes_[0].next[static_cast<std::size_t>(b)] = 0;
            }
        }
        while (!q.empty()) {
            const int32_t u = q.front();
            q.pop();
            const int32_t f = nodes_[static_cast<std::size_t>(u)].fail;
            if (nodes_[static_cast<std::size_t>(f)].forbidden) {
                nodes_[static_cast<std::size_t>(u)].forbidden = 1;
            }
            for (int32_t b = 0; b < 256; ++b) {
                const int32_t v = nodes_[static_cast<std::size_t>(u)].next[static_cast<std::size_t>(b)];
                if (v >= 0) {
                    nodes_[static_cast<std::size_t>(v)].fail =
                        nodes_[static_cast<std::size_t>(f)].next[static_cast<std::size_t>(b)];
                    q.push(v);
                } else {
                    nodes_[static_cast<std::size_t>(u)].next[static_cast<std::size_t>(b)] =
                        nodes_[static_cast<std::size_t>(f)].next[static_cast<std::size_t>(b)];
                }
            }
        }
        dirty_ = false;
    }

    std::vector<std::vector<uint8_t>> patterns_;
    std::vector<PolicyAcNode> nodes_;
    bool dirty_ = false;
};

// ---- 5. Static + Online Hippocampus Kimi-WFSA ----
struct WfsaEdge {
    int32_t  next_token_id = -1;
    uint32_t weight = 0;
};

struct WfsaState {
    uint64_t total_weight = 0;
    std::vector<WfsaEdge> edges;
};

struct WfsaCandidate {
    int32_t token_id = -1;
    float   log_prob = kMinLogProbFloor;
    int32_t matched_order = 0;
};

class KimiContextWfsa {
public:
    KimiContextWfsa(int32_t vocab_size, int32_t max_order_tokens)
        : vocab_size_(std::max(1, vocab_size)),
          max_order_(std::max(1, std::min(max_order_tokens, KIMI_AUTO_WFSA_MAX_ORDER_TOKENS))) {}

    void clear() {
        states_.clear();
        total_observed_tokens_ = 0;
    }

    int32_t max_order() const noexcept { return max_order_; }

    int64_t observe_tokens(const int32_t* token_ids, int32_t num_tokens, uint32_t weight_inc) {
        if (token_ids == nullptr || num_tokens <= 1 || weight_inc == 0u) {
            return 0;
        }
        int64_t updates = 0;
        int32_t seg_start = 0;
        for (int32_t i = 0; i < num_tokens; ++i) {
            const int32_t tid = token_ids[i];
            if (tid < 0 || tid >= vocab_size_) {
                // 境界センチネル: 文書/ターン境界を跨ぐ遷移は学習しない
                seg_start = i + 1;
                continue;
            }
            ++total_observed_tokens_;
            const int32_t avail_ctx = i - seg_start;
            const int32_t max_o = std::min(avail_ctx, max_order_);
            for (int32_t ord = 1; ord <= max_o; ++ord) {
                const WfsaKey key = compute_wfsa_key(token_ids + (i - ord), ord);
                WfsaState& st = states_[key];
                update_edge(st, tid, weight_inc);
                ++updates;
            }
        }
        return updates;
    }

    void query_next_tokens(
        const int32_t* tail_tokens,
        int32_t tail_len,
        int32_t min_order,
        int32_t max_candidates,
        std::vector<WfsaCandidate>& out_cands) const {
        out_cands.clear();
        if (tail_tokens == nullptr || tail_len <= 0 || states_.empty() || max_candidates <= 0) {
            return;
        }
        const int32_t eff_min = std::max(1, std::min(min_order, max_order_));
        const int32_t eff_max = std::min(tail_len, max_order_);
        if (eff_max < eff_min) {
            return;
        }

        // 各次数の一致確率を指数重み (4^(order-1)) で補間統合する
        struct Accum {
            int32_t tok = -1;
            double  weighted_prob = 0.0;
            int32_t best_order = 0;
        };
        std::vector<Accum> acc;
        acc.reserve(static_cast<std::size_t>(kWfsaMaxEdgesPerState * 2));
        double total_order_weight = 0.0;

        for (int32_t ord = eff_max; ord >= eff_min; --ord) {
            const WfsaKey key = compute_wfsa_key(tail_tokens + (tail_len - ord), ord);
            const auto it = states_.find(key);
            if (it == states_.end() || it->second.edges.empty()) {
                continue;
            }
            const WfsaState& st = it->second;
            const double ord_w = std::pow(kWfsaOrderWeightBase, static_cast<double>(ord - 1));
            total_order_weight += ord_w;
            const double denom = static_cast<double>(st.total_weight) + kWfsaSmoothingAlpha;
            for (const WfsaEdge& e : st.edges) {
                const double p_e = static_cast<double>(e.weight) / denom;
                bool found = false;
                for (Accum& a : acc) {
                    if (a.tok == e.next_token_id) {
                        a.weighted_prob += ord_w * p_e;
                        if (ord > a.best_order) {
                            a.best_order = ord;
                        }
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    acc.push_back(Accum{e.next_token_id, ord_w * p_e, ord});
                }
            }
        }

        if (acc.empty() || total_order_weight <= 0.0) {
            return;
        }

        std::sort(acc.begin(), acc.end(), [](const Accum& a, const Accum& b) {
            if (a.weighted_prob != b.weighted_prob) {
                return a.weighted_prob > b.weighted_prob;
            }
            return a.tok < b.tok;
        });

        const int32_t take = std::min(static_cast<int32_t>(acc.size()), max_candidates);
        out_cands.reserve(static_cast<std::size_t>(take));
        for (int32_t i = 0; i < take; ++i) {
            const double prob = std::max(1.0e-6, std::min(1.0, acc[static_cast<std::size_t>(i)].weighted_prob / total_order_weight));
            const float lp = std::max(kMinLogProbFloor, static_cast<float>(std::log(prob)));
            out_cands.push_back(WfsaCandidate{
                acc[static_cast<std::size_t>(i)].tok,
                lp,
                acc[static_cast<std::size_t>(i)].best_order,
            });
        }
    }

    int32_t save_file(const char* file_path) const {
        if (file_path == nullptr || file_path[0] == '\0') {
            return -1;
        }
        std::ofstream ofs(file_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return -2;
        }
        const uint32_t magic = kWfsaFileMagicU32;
        const uint32_t ver = kWfsaFileVersion;
        const uint64_t n_states = static_cast<uint64_t>(states_.size());
        ofs.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        ofs.write(reinterpret_cast<const char*>(&ver), sizeof(ver));
        ofs.write(reinterpret_cast<const char*>(&vocab_size_), sizeof(vocab_size_));
        ofs.write(reinterpret_cast<const char*>(&max_order_), sizeof(max_order_));
        ofs.write(reinterpret_cast<const char*>(&n_states), sizeof(n_states));
        ofs.write(reinterpret_cast<const char*>(&total_observed_tokens_), sizeof(total_observed_tokens_));

        for (const auto& kv : states_) {
            const WfsaKey& k = kv.first;
            const WfsaState& st = kv.second;
            const uint8_t n_edges = static_cast<uint8_t>(std::min<std::size_t>(st.edges.size(), kWfsaMaxEdgesPerState));
            const uint16_t pad = 0u;
            ofs.write(reinterpret_cast<const char*>(&k.h1), sizeof(k.h1));
            ofs.write(reinterpret_cast<const char*>(&k.h2), sizeof(k.h2));
            ofs.write(reinterpret_cast<const char*>(&k.order), sizeof(k.order));
            ofs.write(reinterpret_cast<const char*>(&n_edges), sizeof(n_edges));
            ofs.write(reinterpret_cast<const char*>(&pad), sizeof(pad));
            ofs.write(reinterpret_cast<const char*>(&st.total_weight), sizeof(st.total_weight));
            for (uint8_t i = 0; i < n_edges; ++i) {
                const WfsaEdge& e = st.edges[i];
                ofs.write(reinterpret_cast<const char*>(&e.next_token_id), sizeof(e.next_token_id));
                ofs.write(reinterpret_cast<const char*>(&e.weight), sizeof(e.weight));
            }
        }
        return ofs.good() ? 0 : -3;
    }

    int32_t load_file(const char* file_path, bool merge) {
        if (file_path == nullptr || file_path[0] == '\0') {
            return -1;
        }
        std::ifstream ifs(file_path, std::ios::binary);
        if (!ifs.is_open()) {
            return -2;
        }
        uint32_t magic = 0u;
        uint32_t ver = 0u;
        int32_t f_vocab = 0;
        int32_t f_max_order = 0;
        uint64_t n_states = 0u;
        int64_t f_obs = 0;
        ifs.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        ifs.read(reinterpret_cast<char*>(&ver), sizeof(ver));
        ifs.read(reinterpret_cast<char*>(&f_vocab), sizeof(f_vocab));
        ifs.read(reinterpret_cast<char*>(&f_max_order), sizeof(f_max_order));
        ifs.read(reinterpret_cast<char*>(&n_states), sizeof(n_states));
        ifs.read(reinterpret_cast<char*>(&f_obs), sizeof(f_obs));
        if (!ifs.good() || magic != kWfsaFileMagicU32 || ver != kWfsaFileVersion || f_vocab <= 0 || f_max_order <= 0) {
            return -3;
        }
        if (!merge) {
            clear();
            states_.reserve(static_cast<std::size_t>(n_states));
        }
        total_observed_tokens_ += f_obs;

        for (uint64_t si = 0; si < n_states; ++si) {
            WfsaKey k{};
            uint8_t n_edges = 0u;
            uint16_t pad = 0u;
            uint64_t st_total = 0u;
            ifs.read(reinterpret_cast<char*>(&k.h1), sizeof(k.h1));
            ifs.read(reinterpret_cast<char*>(&k.h2), sizeof(k.h2));
            ifs.read(reinterpret_cast<char*>(&k.order), sizeof(k.order));
            ifs.read(reinterpret_cast<char*>(&n_edges), sizeof(n_edges));
            ifs.read(reinterpret_cast<char*>(&pad), sizeof(pad));
            ifs.read(reinterpret_cast<char*>(&st_total), sizeof(st_total));
            if (!ifs.good()) {
                return -4;
            }
            if (k.order == 0 || k.order > static_cast<uint8_t>(max_order_)) {
                // ファイル側がより大きい order を持つ場合は読み飛ばして前方互換を保つ
                ifs.seekg(static_cast<std::streamoff>(n_edges) * static_cast<std::streamoff>(sizeof(int32_t) + sizeof(uint32_t)), std::ios::cur);
                continue;
            }
            WfsaState& dst = states_[k];
            if (!merge && dst.edges.empty()) {
                dst.total_weight = st_total;
                dst.edges.reserve(n_edges);
                for (uint8_t ei = 0; ei < n_edges; ++ei) {
                    WfsaEdge e{};
                    ifs.read(reinterpret_cast<char*>(&e.next_token_id), sizeof(e.next_token_id));
                    ifs.read(reinterpret_cast<char*>(&e.weight), sizeof(e.weight));
                    if (!ifs.good()) return -5;
                    if (e.next_token_id >= 0 && e.next_token_id < vocab_size_ && e.weight > 0u) {
                        dst.edges.push_back(e);
                    }
                }
            } else {
                for (uint8_t ei = 0; ei < n_edges; ++ei) {
                    WfsaEdge e{};
                    ifs.read(reinterpret_cast<char*>(&e.next_token_id), sizeof(e.next_token_id));
                    ifs.read(reinterpret_cast<char*>(&e.weight), sizeof(e.weight));
                    if (!ifs.good()) return -5;
                    if (e.next_token_id >= 0 && e.next_token_id < vocab_size_ && e.weight > 0u) {
                        update_edge(dst, e.next_token_id, e.weight);
                    }
                }
            }
        }
        return 0;
    }

    void get_stats(KimiAutoWfsaStats& out) const noexcept {
        out.vocab_size = vocab_size_;
        out.max_order_tokens = max_order_;
        out.num_states = static_cast<int64_t>(states_.size());
        int64_t n_trans = 0;
        for (const auto& kv : states_) {
            n_trans += static_cast<int64_t>(kv.second.edges.size());
        }
        out.num_transitions = n_trans;
        out.total_observed_tokens = total_observed_tokens_;
        // ハッシュバケット + 状態ヘッダ + 辺配列の概算 RAM [bytes]
        out.estimated_ram_bytes =
            out.num_states * static_cast<int64_t>(sizeof(WfsaKey) + sizeof(WfsaState) + 32) +
            out.num_transitions * static_cast<int64_t>(sizeof(WfsaEdge));
    }

private:
    static void update_edge(WfsaState& st, int32_t next_tid, uint32_t inc) {
        st.total_weight += static_cast<uint64_t>(inc);
        for (WfsaEdge& e : st.edges) {
            if (e.next_token_id == next_tid) {
                const uint64_t nw = static_cast<uint64_t>(e.weight) + static_cast<uint64_t>(inc);
                e.weight = static_cast<uint32_t>(std::min<uint64_t>(nw, kWfsaMaxEdgeWeight));
                sort_edges_desc(st.edges);
                return;
            }
        }
        if (static_cast<int32_t>(st.edges.size()) < kWfsaMaxEdgesPerState) {
            st.edges.push_back(WfsaEdge{next_tid, std::min(inc, kWfsaMaxEdgeWeight)});
            sort_edges_desc(st.edges);
        } else if (inc > st.edges.back().weight) {
            st.edges.back() = WfsaEdge{next_tid, std::min(inc, kWfsaMaxEdgeWeight)};
            sort_edges_desc(st.edges);
        }
    }

    static void sort_edges_desc(std::vector<WfsaEdge>& edges) {
        std::sort(edges.begin(), edges.end(), [](const WfsaEdge& a, const WfsaEdge& b) {
            if (a.weight != b.weight) return a.weight > b.weight;
            return a.next_token_id < b.next_token_id;
        });
    }

    int32_t vocab_size_ = 163840;
    int32_t max_order_ = KIMI_AUTO_WFSA_MAX_ORDER_TOKENS;
    int64_t total_observed_tokens_ = 0;
    std::unordered_map<WfsaKey, WfsaState, WfsaKeyHasher> states_;
};

// ---- 6. Dynamic Context-SAM (C++ O(N) Blumer Suffix Automaton) ----
struct SamState {
    int32_t length = 0;
    int32_t link = -1;
    int32_t last_end_pos = -1;
    int32_t hit_count = 0;
    std::vector<std::pair<int32_t, int32_t>> edges;  // (token_id, next_state_idx)

    int32_t find_edge(int32_t tok) const noexcept {
        for (const auto& kv : edges) {
            if (kv.first == tok) return kv.second;
        }
        return -1;
    }

    void set_edge(int32_t tok, int32_t target) {
        for (auto& kv : edges) {
            if (kv.first == tok) {
                kv.second = target;
                return;
            }
        }
        edges.emplace_back(tok, target);
    }
};

struct SamCandidate {
    int32_t token_id = -1;
    int32_t next_state = -1;
    float   log_prob = kMinLogProbFloor;
    int32_t matched_len = 0;
};

class DynamicBlumerSam {
public:
    DynamicBlumerSam() { reset(); }

    void reset() {
        tokens_.clear();
        states_.clear();
        states_.push_back(SamState{0, -1, -1, 0, {}});
        last_state_ = 0;
    }

    // 入力列 (session_memory + [-1] + context) に対して増分同期する:
    // 既存キャッシュが厳密接頭辞なら差分のみ O(delta) 追記し、異なれば O(N) 再構築する。
    int32_t sync_sequence(
        const int32_t* session_tokens,
        int32_t session_len,
        const int32_t* context_tokens,
        int32_t context_len) {
        const int32_t total_needed =
            ((session_tokens != nullptr && session_len > 0) ? (session_len + 1) : 0) +
            std::max(0, context_len);
        if (total_needed <= 0) {
            reset();
            return -1;
        }

        // 末尾最大 kSamMaxCachedContextTokens に収める一時フラット配列を構築
        scratch_seq_.clear();
        scratch_seq_.reserve(static_cast<std::size_t>(std::min(total_needed, kSamMaxCachedContextTokens)));
        if (total_needed <= kSamMaxCachedContextTokens) {
            if (session_tokens != nullptr && session_len > 0) {
                scratch_seq_.insert(scratch_seq_.end(), session_tokens, session_tokens + session_len);
                scratch_seq_.push_back(-1);  // 過去セッションと現会話の境界センチネル
            }
            if (context_tokens != nullptr && context_len > 0) {
                scratch_seq_.insert(scratch_seq_.end(), context_tokens, context_tokens + context_len);
            }
        } else {
            // 上限超過時は現コンテキスト末尾を優先保持
            const int32_t take_ctx = std::min(context_len, kSamMaxCachedContextTokens);
            const int32_t ctx_start = context_len - take_ctx;
            if (context_tokens != nullptr && take_ctx > 0) {
                scratch_seq_.insert(scratch_seq_.end(), context_tokens + ctx_start, context_tokens + context_len);
            }
        }

        const std::size_t cur_n = tokens_.size();
        const std::size_t new_n = scratch_seq_.size();
        bool is_prefix_ext = (cur_n > 0 && new_n >= cur_n);
        if (is_prefix_ext) {
            // 先頭・中間・末尾サンプリング＋厳密照合で接頭辞一致を O(N) メモリ比較で確認
            if (std::memcmp(tokens_.data(), scratch_seq_.data(), cur_n * sizeof(int32_t)) != 0) {
                is_prefix_ext = false;
            }
        }

        if (!is_prefix_ext) {
            reset();
            tokens_.reserve(new_n);
            states_.reserve(new_n * 2 + 2);
            for (int32_t t : scratch_seq_) {
                extend_token(t);
            }
        } else {
            for (std::size_t i = cur_n; i < new_n; ++i) {
                extend_token(scratch_seq_[i]);
            }
        }
        return static_cast<int32_t>(tokens_.size()) - 1;
    }

    std::pair<int32_t, int32_t> match_longest_suffix(
        const int32_t* query_tail,
        int32_t query_len,
        int32_t min_match_tokens,
        int32_t exclude_tail_pos) const noexcept {
        if (query_tail == nullptr || query_len < min_match_tokens || states_.size() <= 1) {
            return {-1, 0};
        }
        const int32_t start = std::max(0, query_len - kSamMaxQueryTailTokens);
        int32_t cur = 0;
        int32_t cur_len = 0;
        for (int32_t i = start; i < query_len; ++i) {
            const int32_t t = query_tail[i];
            while (cur != -1 && states_[static_cast<std::size_t>(cur)].find_edge(t) < 0) {
                cur = states_[static_cast<std::size_t>(cur)].link;
                cur_len = (cur != -1) ? states_[static_cast<std::size_t>(cur)].length : 0;
            }
            if (cur == -1) {
                cur = 0;
                cur_len = 0;
            } else {
                cur = states_[static_cast<std::size_t>(cur)].find_edge(t);
                ++cur_len;
            }
        }
        // 自己重複ガード: 現末尾 (exclude_tail_pos) 以外の過去遷移辺を持つ最長状態へ退避
        while (cur > 0 && cur_len >= min_match_tokens) {
            const SamState& st = states_[static_cast<std::size_t>(cur)];
            bool has_usable = false;
            for (const auto& kv : st.edges) {
                if (kv.first < 0) continue;  // 境界センチネル -1 はドラフトしない
                const SamState& nxt = states_[static_cast<std::size_t>(kv.second)];
                if (exclude_tail_pos < 0 || nxt.last_end_pos < exclude_tail_pos) {
                    has_usable = true;
                    break;
                }
            }
            if (has_usable) {
                return {cur, cur_len};
            }
            cur = st.link;
            cur_len = (cur > 0) ? states_[static_cast<std::size_t>(cur)].length : 0;
        }
        return {-1, 0};
    }

    void rank_next_tokens(
        int32_t state_idx,
        int32_t matched_len,
        int32_t max_candidates,
        int32_t exclude_tail_pos,
        std::vector<SamCandidate>& out_cands) const {
        out_cands.clear();
        if (state_idx <= 0 || state_idx >= static_cast<int32_t>(states_.size()) || max_candidates <= 0) {
            return;
        }
        const SamState& st = states_[static_cast<std::size_t>(state_idx)];
        const int32_t total_len = std::max(1, static_cast<int32_t>(tokens_.size()));
        struct Scored {
            double  weight = 0.0;
            int32_t tok = -1;
            int32_t nxt = -1;
        };
        std::vector<Scored> scored;
        scored.reserve(st.edges.size());
        double sum_w = 0.0;
        for (const auto& kv : st.edges) {
            if (kv.first < 0) continue;
            const SamState& nxt = states_[static_cast<std::size_t>(kv.second)];
            if (exclude_tail_pos >= 0 && nxt.last_end_pos >= exclude_tail_pos) {
                continue;
            }
            const int32_t dist = std::max(0, total_len - 1 - nxt.last_end_pos);
            const double recency = 1.0 / (1.0 + static_cast<double>(dist) / kSamRecencyDecayWindowTokens);
            const double w = static_cast<double>(nxt.hit_count) + 2.0 * recency;
            sum_w += w;
            scored.push_back(Scored{w, kv.first, kv.second});
        }
        if (scored.empty() || sum_w <= 0.0) {
            return;
        }
        std::sort(scored.begin(), scored.end(), [](const Scored& a, const Scored& b) {
            if (a.weight != b.weight) return a.weight > b.weight;
            return a.tok < b.tok;
        });
        const int32_t take = std::min(static_cast<int32_t>(scored.size()), max_candidates);
        out_cands.reserve(static_cast<std::size_t>(take));
        for (int32_t i = 0; i < take; ++i) {
            const double p = std::max(1.0e-5, std::min(1.0, scored[static_cast<std::size_t>(i)].weight / (sum_w + 0.25)));
            out_cands.push_back(SamCandidate{
                scored[static_cast<std::size_t>(i)].tok,
                scored[static_cast<std::size_t>(i)].nxt,
                std::max(kMinLogProbFloor, static_cast<float>(std::log(p))),
                matched_len,
            });
        }
    }

private:
    void extend_token(int32_t tid) {
        const int32_t pos = static_cast<int32_t>(tokens_.size());
        tokens_.push_back(tid);

        const int32_t cur = static_cast<int32_t>(states_.size());
        states_.push_back(SamState{
            states_[static_cast<std::size_t>(last_state_)].length + 1,
            0,
            pos,
            1,
            {},
        });

        int32_t p = last_state_;
        while (p != -1 && states_[static_cast<std::size_t>(p)].find_edge(tid) < 0) {
            states_[static_cast<std::size_t>(p)].set_edge(tid, cur);
            p = states_[static_cast<std::size_t>(p)].link;
        }

        if (p == -1) {
            states_[static_cast<std::size_t>(cur)].link = 0;
        } else {
            const int32_t q = states_[static_cast<std::size_t>(p)].find_edge(tid);
            if (states_[static_cast<std::size_t>(p)].length + 1 == states_[static_cast<std::size_t>(q)].length) {
                states_[static_cast<std::size_t>(cur)].link = q;
            } else {
                const int32_t clone = static_cast<int32_t>(states_.size());
                SamState clone_st = states_[static_cast<std::size_t>(q)];
                clone_st.length = states_[static_cast<std::size_t>(p)].length + 1;
                states_.push_back(std::move(clone_st));
                while (p != -1 && states_[static_cast<std::size_t>(p)].find_edge(tid) == q) {
                    states_[static_cast<std::size_t>(p)].set_edge(tid, clone);
                    p = states_[static_cast<std::size_t>(p)].link;
                }
                states_[static_cast<std::size_t>(q)].link = clone;
                states_[static_cast<std::size_t>(cur)].link = clone;
            }
        }

        last_state_ = cur;
        int32_t walk = states_[static_cast<std::size_t>(cur)].link;
        for (int32_t hops = 0; walk > 0 && hops < kSamSuffixLinkUpdateMaxHops; ++hops) {
            SamState& wst = states_[static_cast<std::size_t>(walk)];
            wst.last_end_pos = pos;
            wst.hit_count += 1;
            walk = wst.link;
        }
    }

    std::vector<int32_t> tokens_;
    std::vector<SamState> states_;
    int32_t last_state_ = 0;
    std::vector<int32_t> scratch_seq_;
};

// ---- 7. 直積オートマトン本体 (Opaque Handle 実装) ----
struct ProductNodeState {
    int8_t         utf8_state = kUtf8StateGround;
    SyntaxPdaState pda_state{};
    int32_t        policy_state = 0;
};

}  // namespace

struct KimiAutomatonHandle {
    int32_t vocab_size = 0;
    bool    vocab_registered = false;

    // 全語彙バイト列フラット格納
    std::vector<uint8_t> vocab_bytes;
    std::vector<int32_t> token_offsets;  // size = vocab_size + 1
    // トークン属性ビット (bit 0: 英字または非 ASCII UTF-8 バイトを含む -> 周期ループ判定対象)
    std::vector<uint8_t> token_has_letter_or_non_ascii;
    // トークン属性: 数字/単位/数式/通貨/記号 (Crossword FACT_LOCK 保護対象)
    std::vector<uint8_t> token_is_fact_protected;
    // トークン属性: ASCII 数字を含む (`.5.5.5.5.5` 型数値反復ループの遮断判定用)
    std::vector<uint8_t> token_has_digit;
    // トークン属性: 空白以外の可視バイトを含む (``` 連打などの純記号暴走遮断・インデント保護用)
    std::vector<uint8_t> token_has_non_ws;

    // UTF-8 8 状態 DFA 遷移表: [state * vocab_size + tid] -> next_state (-1=invalid)
    std::vector<int8_t>  utf8_next_state;
    std::vector<int32_t> utf8_ground_invalid_ids;
    // 先頭バイトが `` ` `` (0x60) のトークン ID 一覧 (別トークン ID 混ぜのバッククォート暴走を O(1) 遮断)
    std::vector<int32_t> backtick_leading_token_ids;

    // サブオートマトン群
    PolicyAhoCorasickDfa policy_dfa;
    KimiContextWfsa      wfsa;
    DynamicBlumerSam     sam;

    KimiAutomatonHandle(int32_t vsz, int32_t wfsa_max_ord)
        : vocab_size(std::max(1, vsz)),
          wfsa(vsz, wfsa_max_ord) {}

    inline const uint8_t* token_byte_ptr(int32_t tid, int32_t& out_len) const noexcept {
        if (!vocab_registered || tid < 0 || tid >= vocab_size) {
            out_len = 0;
            return nullptr;
        }
        const int32_t beg = token_offsets[static_cast<std::size_t>(tid)];
        const int32_t end = token_offsets[static_cast<std::size_t>(tid + 1)];
        out_len = std::max(0, end - beg);
        return (out_len > 0) ? (vocab_bytes.data() + beg) : nullptr;
    }

    inline bool has_semantic_content(int32_t tid) const noexcept {
        if (!vocab_registered || tid < 0 || tid >= vocab_size) {
            return true;
        }
        return token_has_letter_or_non_ascii[static_cast<std::size_t>(tid)] != 0u;
    }

    inline bool has_digit_content(int32_t tid) const noexcept {
        if (!vocab_registered || tid < 0 || tid >= vocab_size) {
            return false;
        }
        return token_has_digit[static_cast<std::size_t>(tid)] != 0u;
    }

    inline bool has_non_ws_content(int32_t tid) const noexcept {
        if (!vocab_registered || tid < 0 || tid >= vocab_size) {
            return true;
        }
        return token_has_non_ws[static_cast<std::size_t>(tid)] != 0u;
    }

    inline bool is_fact_protected_token(int32_t tid) const noexcept {
        if (!vocab_registered || tid < 0 || tid >= vocab_size) {
            return false;
        }
        return token_is_fact_protected[static_cast<std::size_t>(tid)] != 0u;
    }

    inline int8_t utf8_transition(int8_t st, int32_t tid) const noexcept {
        if (!vocab_registered || st < 0 || st >= KIMI_AUTO_UTF8_NUM_STATES || tid < 0 || tid >= vocab_size) {
            return kUtf8StateGround;
        }
        return utf8_next_state[static_cast<std::size_t>(st) * static_cast<std::size_t>(vocab_size) + static_cast<std::size_t>(tid)];
    }

    // 直積状態遷移 (1 トークン): いずれかの有効ガードに違反したら false を返す。
    // `strict_guard` が false のときは UTF-8 以外の違反を無視して状態だけ安全進行させる (既確定履歴の再生用)。
    bool advance_product_state(
        const ProductNodeState& prev,
        int32_t tid,
        uint32_t guard_flags,
        bool strict_guard,
        ProductNodeState& out_next) const noexcept {
        out_next = prev;
        if (tid < 0) {
            return true;  // 仮想ルート/境界トークンは恒等遷移
        }

        // 1) UTF-8 8 状態 DFA
        if ((guard_flags & KIMI_AUTO_GUARD_UTF8_BIT) != 0u && vocab_registered) {
            const int8_t nxt_u = utf8_transition(prev.utf8_state, tid);
            if (nxt_u < 0) {
                if (strict_guard) return false;
                out_next.utf8_state = kUtf8StateGround;
            } else {
                out_next.utf8_state = nxt_u;
            }
        }

        int32_t blen = 0;
        const uint8_t* bptr = token_byte_ptr(tid, blen);

        // 2) Code-Fence Syntax PDA
        if ((guard_flags & KIMI_AUTO_GUARD_SYNTAX_PDA_BIT) != 0u && vocab_registered && blen > 0) {
            SyntaxPdaState nxt_pda = prev.pda_state;
            if (!nxt_pda.step_bytes(bptr, blen)) {
                if (strict_guard) return false;
                // 既確定履歴が既に壊れていた場合は安全リセットして後続トークンを救済
                nxt_pda.reset_code_block();
            }
            out_next.pda_state = nxt_pda;
        }

        // 3) Aho-Corasick Policy DFA
        if ((guard_flags & KIMI_AUTO_GUARD_POLICY_DFA_BIT) != 0u && vocab_registered && !policy_dfa.empty() && blen > 0) {
            const int32_t nxt_pol = policy_dfa.step_bytes(prev.policy_state, bptr, blen);
            if (nxt_pol < 0) {
                if (strict_guard) return false;
                out_next.policy_state = 0;
            } else {
                out_next.policy_state = nxt_pol;
            }
        }

        return true;
    }

    // Anti-Echo: 応答先頭付近で最新ユーザー質問の連続丸コピーが続いている場合、
    // 次の丸コピー継続トークン ID を返す (未該当時は -1)。
    int32_t find_anti_echo_banned_token(
        const std::vector<int32_t>& gen_path,
        const int32_t* user_turn_tokens,
        int32_t user_turn_len,
        bool in_code_fence,
        int32_t min_match_tokens) const noexcept {
        if (in_code_fence || user_turn_tokens == nullptr || min_match_tokens <= 0) {
            return -1;
        }
        const int32_t glen = static_cast<int32_t>(gen_path.size());
        if (glen < min_match_tokens || user_turn_len <= min_match_tokens) {
            return -1;
        }
        // 応答の冒頭付近でのみ発火させ、長文後半の正当な用語引用には干渉しない
        if (glen > user_turn_len + 4) {
            return -1;
        }
        const int32_t max_off = std::min(kAntiEchoMaxPromptOffset, user_turn_len - min_match_tokens - 1);
        for (int32_t u_off = 0; u_off <= max_off; ++u_off) {
            // gen_path 末尾が user_turn_tokens[u_off .. u_off + L - 1] に一致する最長 L を検査
            const int32_t max_l = std::min(glen, user_turn_len - 1 - u_off);
            for (int32_t L = max_l; L >= min_match_tokens; --L) {
                bool match = true;
                for (int32_t j = 0; j < L; ++j) {
                    if (gen_path[static_cast<std::size_t>(glen - L + j)] != user_turn_tokens[u_off + j]) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    return user_turn_tokens[u_off + L];
                }
            }
        }
        return -1;
    }

    // Periodic Cycle-Breaker: 生成列末尾に周期 p (1..max_period) の連続反復が存在する場合、
    // 次の反復継続トークンを `out_banned` へ収集する (純記号・純インデントは誤検知防止のため除外)。
    void collect_cycle_banned_tokens(
        const std::vector<int32_t>& gen_path,
        int32_t max_period_tokens,
        std::array<int32_t, kCycleMaxBannedPerNode>& out_banned,
        int32_t& out_count) const noexcept {
        out_count = 0;
        const int32_t glen = static_cast<int32_t>(gen_path.size());
        if (glen < 4 || max_period_tokens <= 0) {
            return;
        }
        const int32_t eff_max_p = std::min(max_period_tokens, 16);

        auto add_unique = [&](int32_t tid) {
            if (tid < 0 || out_count >= kCycleMaxBannedPerNode) return;
            for (int32_t i = 0; i < out_count; ++i) {
                if (out_banned[static_cast<std::size_t>(i)] == tid) return;
            }
            out_banned[static_cast<std::size_t>(out_count++)] = tid;
        };

        // 1) 周期 1: 同一の非空白トークンが連続反復したら次を遮断
        //    意味トークンは 4 回連続、純記号 (例: ``` 連打) も 4 回連続で遮断 (インデント空白は除外!)
        if (glen >= kCyclePeriod1MinRepeats) {
            const int32_t t0 = gen_path[static_cast<std::size_t>(glen - 1)];
            if (has_semantic_content(t0) || has_non_ws_content(t0)) {
                bool all_eq = true;
                for (int32_t k = 2; k <= kCyclePeriod1MinRepeats; ++k) {
                    if (gen_path[static_cast<std::size_t>(glen - k)] != t0) {
                        all_eq = false;
                        break;
                    }
                }
                if (all_eq) {
                    add_unique(t0);
                }
            }
        }

        // 2) 周期 p = 2..eff_max_p: ブロック B が min_copies 回連続 + 任意接頭辞 B[0..rem-1] で
        //    B[rem] を遮断 (3 回目のループ開始を構造的に断ち切る)
        for (int32_t p = 2; p <= eff_max_p && out_count < kCycleMaxBannedPerNode; ++p) {
            const int32_t min_copies = (p == 2) ? kCyclePeriod2MinCopies : kCyclePeriodMultiMinCopies;
            const int32_t base_need = p * min_copies;
            if (glen < base_need) {
                continue;
            }
            for (int32_t rem = 0; rem < p; ++rem) {
                const int32_t span = base_need + rem;
                if (glen < span) {
                    break;
                }
                const int32_t blk_start = glen - span;
                bool periodic = true;
                for (int32_t j = 0; j < span - p; ++j) {
                    if (gen_path[static_cast<std::size_t>(blk_start + j)] !=
                        gen_path[static_cast<std::size_t>(blk_start + j + p)]) {
                        periodic = false;
                        break;
                    }
                }
                if (!periodic) {
                    continue;
                }
                // 純記号・純空白ブロック (Markdown 罫線やインデント) は除外。
                // ただし `0.5.5.5.5.5` 型 (周期 2 かつ数字を含み 5 回以上連続) の異常数値ループは遮断する。
                bool has_sem = false;
                bool has_dig = false;
                for (int32_t j = 0; j < p; ++j) {
                    const int32_t bt = gen_path[static_cast<std::size_t>(blk_start + j)];
                    if (has_semantic_content(bt)) has_sem = true;
                    if (has_digit_content(bt)) has_dig = true;
                }
                bool numeric_dot_loop = false;
                if (!has_sem && has_dig && p == 2) {
                    const int32_t need_num = p * kCycleNumericDotMinCopies + rem;
                    if (glen >= need_num) {
                        const int32_t ns = glen - need_num;
                        numeric_dot_loop = true;
                        for (int32_t j = 0; j < need_num - p; ++j) {
                            if (gen_path[static_cast<std::size_t>(ns + j)] !=
                                gen_path[static_cast<std::size_t>(ns + j + p)]) {
                                numeric_dot_loop = false;
                                break;
                            }
                        }
                    }
                }
                if (has_sem || numeric_dot_loop) {
                    add_unique(gen_path[static_cast<std::size_t>(blk_start + rem)]);
                    break;  // この周期 p について最優先の次継続トークンを禁止
                }
            }
        }

        // 3) 揺らぎ付き反復ガード (Rolling 4-gram):
        //    厳密周期が 1 トークン揺らぐループ (例: 「求めたい数の剰を...剰の剰を...」) に対し、
        //    直近 48 トークン内で意味を含む同一 4-gram が既に 3 回以上出現していれば 4 回目の継続を遮断する。
        if (glen >= kCycleFuzzyPrefixLenTokens + 1 && out_count < kCycleMaxBannedPerNode) {
            const int32_t p0 = gen_path[static_cast<std::size_t>(glen - 3)];
            const int32_t p1 = gen_path[static_cast<std::size_t>(glen - 2)];
            const int32_t p2 = gen_path[static_cast<std::size_t>(glen - 1)];
            if (has_semantic_content(p0) || has_semantic_content(p1) || has_semantic_content(p2)) {
                const int32_t win_start = std::max(0, glen - kCycleFuzzyWindowTokens);
                const int32_t scan_end = glen - kCycleFuzzyPrefixLenTokens;
                std::array<int32_t, 8> seen_toks{};
                std::array<int32_t, 8> seen_cnts{};
                int32_t n_seen = 0;
                for (int32_t i = win_start; i < scan_end; ++i) {
                    if (gen_path[static_cast<std::size_t>(i)] == p0 &&
                        gen_path[static_cast<std::size_t>(i + 1)] == p1 &&
                        gen_path[static_cast<std::size_t>(i + 2)] == p2) {
                        const int32_t nxt = gen_path[static_cast<std::size_t>(i + 3)];
                        int32_t slot = -1;
                        for (int32_t s = 0; s < n_seen; ++s) {
                            if (seen_toks[static_cast<std::size_t>(s)] == nxt) {
                                slot = s;
                                break;
                            }
                        }
                        if (slot < 0 && n_seen < 8) {
                            slot = n_seen++;
                            seen_toks[static_cast<std::size_t>(slot)] = nxt;
                            seen_cnts[static_cast<std::size_t>(slot)] = 0;
                        }
                        if (slot >= 0) {
                            seen_cnts[static_cast<std::size_t>(slot)] += 1;
                        }
                    }
                }
                for (int32_t s = 0; s < n_seen; ++s) {
                    if (seen_cnts[static_cast<std::size_t>(s)] >= kCycleFuzzyMinOccurrences) {
                        add_unique(seen_toks[static_cast<std::size_t>(s)]);
                    }
                }
            }
        }
    }

    // 生成列末尾の連続バッククォートバイト数を最大 kCycleMaxTrailingBacktickBytes まで数える (O(1))
    int32_t count_trailing_backtick_bytes(const std::vector<int32_t>& gen_path) const noexcept {
        if (!vocab_registered) return 0;
        int32_t run = 0;
        for (int32_t idx = static_cast<int32_t>(gen_path.size()) - 1; idx >= 0; --idx) {
            int32_t blen = 0;
            const uint8_t* ptr = token_byte_ptr(gen_path[static_cast<std::size_t>(idx)], blen);
            if (blen <= 0) continue;
            for (int32_t j = blen - 1; j >= 0; --j) {
                if (ptr[j] == static_cast<uint8_t>('`')) {
                    ++run;
                    if (run >= kCycleMaxTrailingBacktickBytes) {
                        return run;
                    }
                } else {
                    return run;
                }
            }
        }
        return run;
    }

    inline bool token_starts_with_backtick(int32_t tid) const noexcept {
        int32_t blen = 0;
        const uint8_t* ptr = token_byte_ptr(tid, blen);
        return (blen > 0 && ptr[0] == static_cast<uint8_t>('`'));
    }

    bool is_token_banned_by_history_guards(
        int32_t cand_tok,
        const std::vector<int32_t>& gen_path,
        const ProductNodeState& cur_state,
        const int32_t* user_turn_tokens,
        int32_t user_turn_len,
        uint32_t guard_flags,
        int32_t anti_echo_min_match,
        int32_t cycle_max_period) const noexcept {
        if ((guard_flags & KIMI_AUTO_GUARD_ANTI_ECHO_BIT) != 0u) {
            const int32_t banned_echo = find_anti_echo_banned_token(
                gen_path, user_turn_tokens, user_turn_len, cur_state.pda_state.in_code_fence != 0u, anti_echo_min_match);
            if (banned_echo >= 0 && cand_tok == banned_echo) {
                return true;
            }
        }
        if ((guard_flags & KIMI_AUTO_GUARD_CYCLE_BREAKER_BIT) != 0u) {
            if (count_trailing_backtick_bytes(gen_path) >= kCycleMaxTrailingBacktickBytes &&
                token_starts_with_backtick(cand_tok)) {
                return true;
            }
            std::array<int32_t, kCycleMaxBannedPerNode> cyc_ban{};
            int32_t cyc_cnt = 0;
            collect_cycle_banned_tokens(gen_path, cycle_max_period, cyc_ban, cyc_cnt);
            for (int32_t i = 0; i < cyc_cnt; ++i) {
                if (cand_tok == cyc_ban[static_cast<std::size_t>(i)]) {
                    return true;
                }
            }
        }
        return false;
    }
};

// ---- C ABI 公開関数実装 ----

extern "C" {

KimiAutomatonHandle* kimi_auto_create(int32_t vocab_size, int32_t wfsa_max_order_tokens) {
    if (vocab_size <= 0 || wfsa_max_order_tokens <= 0) {
        return nullptr;
    }
    return new KimiAutomatonHandle(vocab_size, wfsa_max_order_tokens);
}

void kimi_auto_destroy(KimiAutomatonHandle* handle) {
    delete handle;
}

int32_t kimi_auto_register_vocab_bytes(
    KimiAutomatonHandle* handle,
    const uint8_t* vocab_bytes_concat,
    int64_t total_bytes,
    const int32_t* token_offsets,
    int32_t vocab_size,
    const int32_t* special_ground_ids,
    int32_t num_special_ground_ids) {
    if (handle == nullptr || token_offsets == nullptr || vocab_size <= 0 || total_bytes < 0) {
        return -1;
    }
    if (vocab_size != handle->vocab_size) {
        return -2;
    }
    if (total_bytes > 0 && vocab_bytes_concat == nullptr) {
        return -3;
    }
    if (token_offsets[0] != 0 || token_offsets[vocab_size] != total_bytes) {
        return -4;
    }

    handle->vocab_bytes.assign(vocab_bytes_concat, vocab_bytes_concat + total_bytes);
    handle->token_offsets.assign(token_offsets, token_offsets + vocab_size + 1);
    handle->token_has_letter_or_non_ascii.assign(static_cast<std::size_t>(vocab_size), 0u);
    handle->token_is_fact_protected.assign(static_cast<std::size_t>(vocab_size), 0u);
    handle->token_has_digit.assign(static_cast<std::size_t>(vocab_size), 0u);
    handle->token_has_non_ws.assign(static_cast<std::size_t>(vocab_size), 0u);
    handle->utf8_next_state.assign(
        static_cast<std::size_t>(KIMI_AUTO_UTF8_NUM_STATES) * static_cast<std::size_t>(vocab_size),
        kUtf8StateInvalid);
    handle->backtick_leading_token_ids.clear();

    // 全語彙の UTF-8 8 状態遷移表・意味文字・FACT_LOCK 属性を 1 パス構築 (< 15 ms for 163,840 tokens)
    for (int32_t tid = 0; tid < vocab_size; ++tid) {
        const int32_t beg = handle->token_offsets[static_cast<std::size_t>(tid)];
        const int32_t end = handle->token_offsets[static_cast<std::size_t>(tid + 1)];
        if (end < beg || end > total_bytes) {
            return -5;
        }
        const int32_t len = end - beg;
        if (len == 0) {
            handle->utf8_next_state[static_cast<std::size_t>(tid)] = kUtf8StateGround;
            continue;
        }
        const uint8_t* ptr = handle->vocab_bytes.data() + beg;
        uint8_t has_sem = 0u;
        uint8_t has_dig = 0u;
        uint8_t has_nws = 0u;
        uint8_t is_fact = 0u;
        for (int32_t i = 0; i < len; ++i) {
            const uint8_t b = ptr[i];
            if (b != ' ' && b != '\t' && b != '\n' && b != '\r') {
                has_nws = 1u;
            }
            if ((b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z') || b >= 0x80u) {
                has_sem = 1u;
            }
            if (b >= '0' && b <= '9') {
                has_dig = 1u;
                is_fact = 1u;
            } else if (b == '.' || b == '%' || b == '+' || b == '-' || b == '=' || b == '/' || b == '*' || b == '$') {
                is_fact = 1u;
            } else if (b == 0xC2u && i + 1 < len && (ptr[i + 1] == 0xB0u || ptr[i + 1] == 0xA5u || ptr[i + 1] == 0xA3u)) {
                // ° (C2 B0), ¥ (C2 A5), £ (C2 A3)
                is_fact = 1u;
            } else if (b == 0xE2u && i + 2 < len &&
                       ((ptr[i + 1] == 0x84u && (ptr[i + 2] == 0x83u || ptr[i + 2] == 0x89u)) ||
                        (ptr[i + 1] == 0x82u && ptr[i + 2] == 0xACu))) {
                // ℃ (E2 84 83), ℉ (E2 84 89), € (E2 82 AC)
                is_fact = 1u;
            }
        }
        handle->token_has_letter_or_non_ascii[static_cast<std::size_t>(tid)] = has_sem;
        handle->token_has_digit[static_cast<std::size_t>(tid)] = has_dig;
        handle->token_has_non_ws[static_cast<std::size_t>(tid)] = has_nws;
        handle->token_is_fact_protected[static_cast<std::size_t>(tid)] = is_fact;

        const uint8_t b0 = ptr[0];
        if (b0 == static_cast<uint8_t>('`')) {
            handle->backtick_leading_token_ids.push_back(tid);
        }
        if (b0 <= 0x7Fu || b0 >= 0xC2u) {
            int8_t st = kUtf8StateGround;
            for (int32_t i = 0; i < len && st >= 0; ++i) {
                st = utf8_dfa_step_byte(st, ptr[i]);
            }
            handle->utf8_next_state[static_cast<std::size_t>(tid)] = st;
        } else {
            // 継続バイト 0x80..0xBF 始まりは状態 1..7 からのみ合法
            for (int32_t s0 = 1; s0 < KIMI_AUTO_UTF8_NUM_STATES; ++s0) {
                int8_t st = static_cast<int8_t>(s0);
                for (int32_t i = 0; i < len && st >= 0; ++i) {
                    st = utf8_dfa_step_byte(st, ptr[i]);
                }
                handle->utf8_next_state[static_cast<std::size_t>(s0) * static_cast<std::size_t>(vocab_size) +
                                        static_cast<std::size_t>(tid)] = st;
            }
        }
    }

    // 不完全 UTF-8 断片トークン (ground 状態から ground 状態へ戻らないトークン) も FACT_LOCK 保護
    for (int32_t tid = 0; tid < vocab_size; ++tid) {
        if (handle->utf8_next_state[static_cast<std::size_t>(tid)] != kUtf8StateGround) {
            handle->token_is_fact_protected[static_cast<std::size_t>(tid)] = 1u;
        }
    }
    if (special_ground_ids != nullptr && num_special_ground_ids > 0) {
        for (int32_t i = 0; i < num_special_ground_ids; ++i) {
            const int32_t sid = special_ground_ids[i];
            if (sid >= 0 && sid < vocab_size) {
                handle->utf8_next_state[static_cast<std::size_t>(sid)] = kUtf8StateGround;
                handle->token_is_fact_protected[static_cast<std::size_t>(sid)] = 1u;
            }
        }
    }

    handle->utf8_ground_invalid_ids.clear();
    for (int32_t tid = 0; tid < vocab_size; ++tid) {
        if (handle->utf8_next_state[static_cast<std::size_t>(tid)] < 0) {
            handle->utf8_ground_invalid_ids.push_back(tid);
        }
    }
    handle->vocab_registered = true;
    return 0;
}

void kimi_auto_policy_clear(KimiAutomatonHandle* handle) {
    if (handle != nullptr) {
        handle->policy_dfa.clear();
    }
}

int32_t kimi_auto_policy_add_pattern(
    KimiAutomatonHandle* handle,
    const uint8_t* pattern_bytes,
    int32_t pattern_len) {
    if (handle == nullptr) {
        return -1;
    }
    return handle->policy_dfa.add_pattern(pattern_bytes, pattern_len) ? 0 : -2;
}

void kimi_auto_wfsa_clear(KimiAutomatonHandle* handle) {
    if (handle != nullptr) {
        handle->wfsa.clear();
    }
}

int64_t kimi_auto_wfsa_observe_tokens(
    KimiAutomatonHandle* handle,
    const int32_t* token_ids,
    int32_t num_tokens,
    uint32_t weight_increment) {
    if (handle == nullptr) {
        return -1;
    }
    return handle->wfsa.observe_tokens(token_ids, num_tokens, weight_increment);
}

int32_t kimi_auto_wfsa_save_file(KimiAutomatonHandle* handle, const char* file_path) {
    if (handle == nullptr) {
        return -1;
    }
    return handle->wfsa.save_file(file_path);
}

int32_t kimi_auto_wfsa_load_file(KimiAutomatonHandle* handle, const char* file_path, int32_t merge) {
    if (handle == nullptr) {
        return -1;
    }
    return handle->wfsa.load_file(file_path, merge != 0);
}

int32_t kimi_auto_wfsa_get_stats(const KimiAutomatonHandle* handle, KimiAutoWfsaStats* out_stats) {
    if (handle == nullptr || out_stats == nullptr) {
        return -1;
    }
    handle->wfsa.get_stats(*out_stats);
    return 0;
}

void kimi_auto_default_tree_config(KimiAutoTreeConfig* out_cfg) {
    if (out_cfg == nullptr) {
        return;
    }
    out_cfg->tree_budget_nodes = 16;
    out_cfg->mode = KIMI_AUTO_MODE_HYBRID_DSPARK_GUIDED;
    out_cfg->guard_flags = KIMI_AUTO_GUARD_UTF8_BIT |
                           KIMI_AUTO_GUARD_ANTI_ECHO_BIT |
                           KIMI_AUTO_GUARD_CYCLE_BREAKER_BIT |
                           KIMI_AUTO_GUARD_SYNTAX_PDA_BIT |
                           KIMI_AUTO_GUARD_POLICY_DFA_BIT;
    out_cfg->sam_direct_min_match_tokens = 3;
    out_cfg->sam_direct_min_draft_tokens = 4;
    out_cfg->sam_leaf_min_match_tokens = 2;
    out_cfg->wfsa_min_order_tokens = kWfsaDefaultMinOrder;
    out_cfg->max_branch_width = 3;
    out_cfg->max_depth_nodes = 15;
    out_cfg->min_dspark_keep_nodes = 8;
    out_cfg->anti_echo_min_match_tokens = 6;
    out_cfg->cycle_max_period_tokens = 16;
    out_cfg->wfsa_score_weight = 1.0f;
    out_cfg->sam_score_bonus = 0.35f;
    out_cfg->consensus_score_bonus = 0.75f;
}

int32_t kimi_auto_build_fused_tree(
    KimiAutomatonHandle* handle,
    const int32_t* context_tokens,
    int32_t context_len,
    const int32_t* session_memory_tokens,
    int32_t session_memory_len,
    const int32_t* user_turn_tokens,
    int32_t user_turn_len,
    int32_t generated_len,
    const int32_t* stop_token_ids,
    int32_t num_stop_tokens,
    const int32_t* dspark_token_ids,
    const int32_t* dspark_parent_idx,
    const float* dspark_cum_logp,
    int32_t dspark_num_nodes,
    const int32_t* dspark_root_top_ids,
    const float* dspark_root_top_probs,
    int32_t dspark_root_top_k,
    const KimiAutoTreeConfig* cfg_in,
    KimiAutoTreeResult* out_result) {
    if (handle == nullptr || context_tokens == nullptr || context_len <= 0 || out_result == nullptr) {
        return -1;
    }
    const auto t0 = std::chrono::steady_clock::now();

    KimiAutoTreeConfig cfg{};
    if (cfg_in != nullptr) {
        cfg = *cfg_in;
    } else {
        kimi_auto_default_tree_config(&cfg);
    }

    const int32_t budget = std::max(kMinTreeNodes, std::min(cfg.tree_budget_nodes, KIMI_AUTO_MAX_TREE_NODES));
    const int32_t max_depth = std::max(1, std::min(cfg.max_depth_nodes, budget - 1));
    const int32_t max_branch = std::max(1, std::min(cfg.max_branch_width, 8));
    std::memset(out_result, 0, sizeof(*out_result));

    auto is_stop_token = [&](int32_t tid) -> bool {
        if (stop_token_ids == nullptr || num_stop_tokens <= 0) return false;
        for (int32_t i = 0; i < num_stop_tokens; ++i) {
            if (stop_token_ids[i] == tid) return true;
        }
        return false;
    };

    // 1) Dynamic Context-SAM を現コンテキストへ O(delta) 同期
    const int32_t sam_tail_pos = handle->sam.sync_sequence(
        session_memory_tokens, session_memory_len, context_tokens, context_len);

    // 2) 現ターン生成済みトークン列 + anchor_tok の直積ガード初期状態 S_0 を計算
    const int32_t anchor_tok = context_tokens[context_len - 1];
    const int32_t eff_gen_prefix_len = std::max(0, std::min(generated_len, context_len - 1));
    const int32_t gen_prefix_start = (context_len - 1) - eff_gen_prefix_len;

    ProductNodeState root_state{};
    std::vector<int32_t> root_gen_path;
    root_gen_path.reserve(static_cast<std::size_t>(eff_gen_prefix_len + max_depth + 2));
    for (int32_t i = 0; i < eff_gen_prefix_len; ++i) {
        const int32_t tid = context_tokens[gen_prefix_start + i];
        root_gen_path.push_back(tid);
        ProductNodeState nxt{};
        handle->advance_product_state(root_state, tid, cfg.guard_flags, /*strict_guard=*/false, nxt);
        root_state = nxt;
    }
    root_gen_path.push_back(anchor_tok);
    {
        ProductNodeState nxt{};
        handle->advance_product_state(root_state, anchor_tok, cfg.guard_flags, /*strict_guard=*/false, nxt);
        root_state = nxt;
    }

    // 3) ルート直下 SAM 直接鎖ファストパス (全トークンが直積ガード通過時のみ採用 -> オウム返し絶対防止)
    if (cfg.sam_direct_min_match_tokens > 0 && cfg.sam_direct_min_draft_tokens > 0 && !is_stop_token(anchor_tok)) {
        const auto m_direct = handle->sam.match_longest_suffix(
            context_tokens, context_len, cfg.sam_direct_min_match_tokens, sam_tail_pos);
        if (m_direct.first > 0 && m_direct.second >= cfg.sam_direct_min_match_tokens) {
            std::vector<int32_t> direct_chain;
            direct_chain.reserve(static_cast<std::size_t>(max_depth));
            ProductNodeState cur_st = root_state;
            std::vector<int32_t> cur_gen = root_gen_path;
            int32_t sam_st = m_direct.first;
            std::vector<SamCandidate> scands;
            for (int32_t step = 0; step < max_depth; ++step) {
                handle->sam.rank_next_tokens(sam_st, m_direct.second, 1, sam_tail_pos, scands);
                if (scands.empty()) break;
                const int32_t cand_tok = scands[0].token_id;
                if (handle->is_token_banned_by_history_guards(
                        cand_tok, cur_gen, cur_st, user_turn_tokens, user_turn_len,
                        cfg.guard_flags, cfg.anti_echo_min_match_tokens, cfg.cycle_max_period_tokens)) {
                    ++out_result->guard_pruned_candidates;
                    break;
                }
                ProductNodeState nxt_st{};
                if (!handle->advance_product_state(cur_st, cand_tok, cfg.guard_flags, /*strict_guard=*/true, nxt_st)) {
                    ++out_result->guard_pruned_candidates;
                    break;
                }
                direct_chain.push_back(cand_tok);
                cur_gen.push_back(cand_tok);
                cur_st = nxt_st;
                if (is_stop_token(cand_tok)) break;
                sam_st = scands[0].next_state;
            }
            if (static_cast<int32_t>(direct_chain.size()) >= cfg.sam_direct_min_draft_tokens) {
                out_result->num_nodes = 1 + static_cast<int32_t>(direct_chain.size());
                out_result->token_ids[0] = anchor_tok;
                out_result->parent_idx[0] = -1;
                out_result->depths[0] = 0;
                out_result->node_source[0] = KIMI_AUTO_NODE_SRC_ANCHOR;
                out_result->node_strict_mask[0] = 1u;
                out_result->node_scores[0] = 0.0f;
                for (int32_t i = 0; i < static_cast<int32_t>(direct_chain.size()); ++i) {
                    out_result->token_ids[i + 1] = direct_chain[static_cast<std::size_t>(i)];
                    out_result->parent_idx[i + 1] = i;
                    out_result->depths[i + 1] = i + 1;
                    out_result->node_source[i + 1] = KIMI_AUTO_NODE_SRC_SAM;
                    out_result->node_strict_mask[i + 1] = 1u;
                    out_result->node_scores[i + 1] = -0.05f * static_cast<float>(i + 1);
                }
                out_result->sam_nodes_added = static_cast<int32_t>(direct_chain.size());
                out_result->used_direct_sam = 1;
                out_result->build_ms = elapsed_ms(t0, std::chrono::steady_clock::now());
                return 0;
            }
        }
    }

    // 4) Best-First 融合ツリー構築 (DSpark ニューラル木 ∪ SAM ∪ Static/Hippocampus Kimi-WFSA)
    //    各ノードの直積状態と文脈パスを保持しつつ、トポロジ順 (parent < idx) を厳密維持する。
    std::array<ProductNodeState, KIMI_AUTO_MAX_TREE_NODES> node_states{};
    std::array<int32_t, KIMI_AUTO_MAX_TREE_NODES> dspark_orig_idx{};
    dspark_orig_idx.fill(-1);

    // DSpark 入力木の隣接子リストを事前整理
    const bool use_dspark =
        (cfg.mode == KIMI_AUTO_MODE_HYBRID_DSPARK_GUIDED) &&
        (dspark_token_ids != nullptr) && (dspark_parent_idx != nullptr) && (dspark_num_nodes > 1);
    std::vector<std::vector<int32_t>> dspark_children;
    if (use_dspark) {
        dspark_children.resize(static_cast<std::size_t>(dspark_num_nodes));
        for (int32_t i = 1; i < dspark_num_nodes; ++i) {
            const int32_t p = dspark_parent_idx[i];
            if (p >= 0 && p < i) {
                dspark_children[static_cast<std::size_t>(p)].push_back(i);
            }
        }
    }

    // ルートノード 0 を確定
    out_result->num_nodes = 1;
    out_result->token_ids[0] = anchor_tok;
    out_result->parent_idx[0] = -1;
    out_result->depths[0] = 0;
    out_result->node_source[0] = KIMI_AUTO_NODE_SRC_ANCHOR;
    out_result->node_strict_mask[0] = 0u;
    out_result->node_scores[0] = 0.0f;
    node_states[0] = root_state;
    dspark_orig_idx[0] = use_dspark ? 0 : -1;

    struct QueueItem {
        float   priority = 0.0f;
        float   base_logp = 0.0f;
        int32_t seq_id = 0;
        int32_t parent_idx = 0;
        int32_t tok_id = -1;
        uint8_t src_tag = KIMI_AUTO_NODE_SRC_WFSA;
        uint8_t strict_flag = 1u;
        int32_t dspark_node_idx = -1;
        ProductNodeState next_state{};

        bool operator<(const QueueItem& other) const noexcept {
            if (priority != other.priority) return priority < other.priority;
            return seq_id > other.seq_id;  // 同点時は早い挿入を優先
        }
    };

    std::priority_queue<QueueItem> pq;
    int32_t seq_counter = 0;

    // 同一 (parent_idx, tok_id) の重複展開防止マップ
    std::array<std::vector<int32_t>, KIMI_AUTO_MAX_TREE_NODES> accepted_children_toks;
    auto already_child = [&](int32_t p, int32_t tok) -> bool {
        for (int32_t t : accepted_children_toks[static_cast<std::size_t>(p)]) {
            if (t == tok) return true;
        }
        return false;
    };

    // ノード u までの完全コンテキスト末尾と生成列を構築するヘルパ
    std::vector<int32_t> path_rev;
    std::vector<int32_t> node_ctx_tail;
    std::vector<int32_t> node_gen_path;
    std::vector<SamCandidate> sam_cands;
    std::vector<WfsaCandidate> wfsa_cands;

    auto build_node_paths = [&](int32_t u) {
        path_rev.clear();
        int32_t cur = u;
        while (cur > 0) {
            path_rev.push_back(out_result->token_ids[cur]);
            cur = out_result->parent_idx[cur];
        }
        std::reverse(path_rev.begin(), path_rev.end());

        // コンテキスト末尾 = context_tokens[last K] + path_rev
        node_ctx_tail.clear();
        const int32_t ctx_take = std::min(context_len, kSamMaxQueryTailTokens);
        node_ctx_tail.insert(node_ctx_tail.end(), context_tokens + (context_len - ctx_take), context_tokens + context_len);
        node_ctx_tail.insert(node_ctx_tail.end(), path_rev.begin(), path_rev.end());

        // 生成列 = root_gen_path + path_rev
        node_gen_path = root_gen_path;
        node_gen_path.insert(node_gen_path.end(), path_rev.begin(), path_rev.end());
    };

    // 確定ノード u から DSpark 子 / SAM 子 / WFSA 子を直積ガード検査付きで PQ へ投入する
    auto expand_from_node = [&](int32_t u) {
        if (out_result->depths[u] >= max_depth) return;
        if (u > 0 && is_stop_token(out_result->token_ids[u])) return;

        build_node_paths(u);
        const ProductNodeState& cur_st = node_states[static_cast<std::size_t>(u)];
        const float parent_logp = out_result->node_scores[u];

        // A) SAM 候補取得
        sam_cands.clear();
        if (cfg.sam_leaf_min_match_tokens > 0) {
            const auto ms = handle->sam.match_longest_suffix(
                node_ctx_tail.data(),
                static_cast<int32_t>(node_ctx_tail.size()),
                cfg.sam_leaf_min_match_tokens,
                sam_tail_pos);
            if (ms.first > 0) {
                handle->sam.rank_next_tokens(ms.first, ms.second, max_branch, sam_tail_pos, sam_cands);
            }
        }

        // B) Static + Online Hippocampus Kimi-WFSA 候補取得
        wfsa_cands.clear();
        if (cfg.wfsa_min_order_tokens > 0) {
            handle->wfsa.query_next_tokens(
                node_ctx_tail.data(),
                static_cast<int32_t>(node_ctx_tail.size()),
                cfg.wfsa_min_order_tokens,
                max_branch,
                wfsa_cands);
        }

        // オートマトン候補の存在・スコア検索ヘルパ (DSpark 合意ボーナス判定用)
        auto find_auto_bonus = [&](int32_t tok, bool& has_auto) -> float {
            has_auto = false;
            for (const SamCandidate& sc : sam_cands) {
                if (sc.token_id == tok) {
                    has_auto = true;
                    return cfg.consensus_score_bonus;
                }
            }
            for (const WfsaCandidate& wc : wfsa_cands) {
                if (wc.token_id == tok) {
                    has_auto = true;
                    return cfg.consensus_score_bonus;
                }
            }
            return 0.0f;
        };

        auto try_push = [&](int32_t tok, float base_lp, float prio, uint8_t src_tag, uint8_t strict_f, int32_t ds_idx) {
            if (tok < 0 || tok >= handle->vocab_size) return;
            if (already_child(u, tok)) return;
            if (handle->is_token_banned_by_history_guards(
                    tok, node_gen_path, cur_st, user_turn_tokens, user_turn_len,
                    cfg.guard_flags, cfg.anti_echo_min_match_tokens, cfg.cycle_max_period_tokens)) {
                ++out_result->guard_pruned_candidates;
                return;
            }
            ProductNodeState nxt_st{};
            if (!handle->advance_product_state(cur_st, tok, cfg.guard_flags, /*strict_guard=*/true, nxt_st)) {
                ++out_result->guard_pruned_candidates;
                return;
            }
            pq.push(QueueItem{prio, base_lp, ++seq_counter, u, tok, src_tag, strict_f, ds_idx, nxt_st});
        };

        // 1) DSpark 子ノード投入 (合意ボーナス + 上位 min_dspark_keep_nodes ソフト保護)
        const int32_t ds_u = dspark_orig_idx[static_cast<std::size_t>(u)];
        if (use_dspark && ds_u >= 0 && ds_u < dspark_num_nodes) {
            for (int32_t ds_ch : dspark_children[static_cast<std::size_t>(ds_u)]) {
                const int32_t tok = dspark_token_ids[ds_ch];
                const float ds_lp = (dspark_cum_logp != nullptr)
                                        ? dspark_cum_logp[ds_ch]
                                        : (parent_logp - 0.5f);
                bool has_auto = false;
                const float cons_bonus = find_auto_bonus(tok, has_auto);
                const uint8_t tag = has_auto ? KIMI_AUTO_NODE_SRC_CONSENSUS : KIMI_AUTO_NODE_SRC_DSPARK;
                const float keep_boost = (ds_ch < cfg.min_dspark_keep_nodes) ? kDsparkRetainSoftBoost : 0.0f;
                try_push(tok, ds_lp, ds_lp + cons_bonus + keep_boost, tag, /*strict_f=*/0u, ds_ch);
            }
        }

        // 2) ルート u==0 における DSpark pos+1 上位確率と WFSA/SAM の交差ブースト
        auto root_neural_logp = [&](int32_t tok, bool& in_top) -> float {
            in_top = false;
            if (u != 0 || dspark_root_top_ids == nullptr || dspark_root_top_probs == nullptr || dspark_root_top_k <= 0) {
                return 0.0f;
            }
            for (int32_t k = 0; k < dspark_root_top_k; ++k) {
                if (dspark_root_top_ids[k] == tok) {
                    in_top = true;
                    const float p = std::max(1.0e-5f, std::min(1.0f, dspark_root_top_probs[k]));
                    return std::log(p);
                }
            }
            return 0.0f;
        };

        // 3) Dynamic SAM 候補投入 (strict=1 で Crossword 誤緩和を禁止)
        for (const SamCandidate& sc : sam_cands) {
            bool in_top = false;
            const float n_lp = root_neural_logp(sc.token_id, in_top);
            const float base_lp = parent_logp + sc.log_prob;
            const float prio = base_lp + cfg.sam_score_bonus + (in_top ? (0.5f * n_lp + cfg.consensus_score_bonus) : 0.0f);
            try_push(sc.token_id, base_lp, prio,
                     in_top ? KIMI_AUTO_NODE_SRC_CONSENSUS : KIMI_AUTO_NODE_SRC_SAM,
                     /*strict_f=*/1u, -1);
        }

        // 4) Static + Hippocampus Kimi-WFSA 候補投入 (strict=1)
        for (const WfsaCandidate& wc : wfsa_cands) {
            bool in_top = false;
            const float n_lp = root_neural_logp(wc.token_id, in_top);
            const float base_lp = parent_logp + cfg.wfsa_score_weight * wc.log_prob;
            // 長い文脈一致ほど優先度を少し引き上げる (例: 4-gram > 2-gram)
            const float order_bonus = 0.15f * static_cast<float>(std::max(0, wc.matched_order - cfg.wfsa_min_order_tokens));
            const float prio = base_lp + order_bonus + (in_top ? (0.5f * n_lp + cfg.consensus_score_bonus) : 0.0f);
            try_push(wc.token_id, base_lp, prio,
                     in_top ? KIMI_AUTO_NODE_SRC_CONSENSUS : KIMI_AUTO_NODE_SRC_WFSA,
                     /*strict_f=*/1u, -1);
        }
    };

    expand_from_node(0);

    while (out_result->num_nodes < budget && !pq.empty()) {
        const QueueItem item = pq.top();
        pq.pop();
        if (already_child(item.parent_idx, item.tok_id)) {
            continue;
        }
        const int32_t nid = out_result->num_nodes++;
        out_result->token_ids[nid] = item.tok_id;
        out_result->parent_idx[nid] = item.parent_idx;
        out_result->depths[nid] = out_result->depths[item.parent_idx] + 1;
        out_result->node_source[nid] = item.src_tag;
        out_result->node_strict_mask[nid] = item.strict_flag;
        out_result->node_scores[nid] = item.base_logp;
        node_states[static_cast<std::size_t>(nid)] = item.next_state;
        dspark_orig_idx[static_cast<std::size_t>(nid)] = item.dspark_node_idx;
        accepted_children_toks[static_cast<std::size_t>(item.parent_idx)].push_back(item.tok_id);

        if (item.src_tag == KIMI_AUTO_NODE_SRC_DSPARK) {
            ++out_result->dspark_nodes_kept;
        } else if (item.src_tag == KIMI_AUTO_NODE_SRC_SAM) {
            ++out_result->sam_nodes_added;
        } else if (item.src_tag == KIMI_AUTO_NODE_SRC_WFSA) {
            ++out_result->wfsa_nodes_added;
        } else if (item.src_tag == KIMI_AUTO_NODE_SRC_CONSENSUS) {
            ++out_result->consensus_nodes;
            if (item.dspark_node_idx >= 0) {
                ++out_result->dspark_nodes_kept;
            }
        }

        expand_from_node(nid);
    }

    out_result->build_ms = elapsed_ms(t0, std::chrono::steady_clock::now());
    return 0;
}

// L2 キャッシュ常駐シングルパス融合コア:
//   - 1 ノード分のロジット行 (`163,840 x 4 B = 640 KiB`) は Grace CPU の 1 MiB L2 へ丸ごと収まる。
//   - 従来は `mask_tree_logits` で全 16 行 (`10.5 MiB`) を走査して L2 を追い出した後、
//     `guard_and_verify_tree` でもう一度 `base_state` 再生 + 全 16 行の `argmax` 走査を行っていた。
//   - 本関数では `u = 0..num_nodes-1` の各行が L2 に乗っている間に
//     (A) UTF-8 マスク -> (B) Anti-Echo/Cycle 散乱 -> (C) PDA/Policy Top-K 検査 -> (D) Top-1 argmax
//     を 1 パスで完結させ、`pda_active` 時はソート済み `top_heap` から O(1) で Top-1 を直接確定する。
static int32_t mask_tree_logits_core(
    KimiAutomatonHandle* handle,
    float* logits_in_out,
    int32_t num_nodes,
    int32_t vocab_size,
    const int32_t* tree_token_ids,
    const int32_t* tree_parent_idx,
    const int32_t* generated_prefix_tokens,
    int32_t generated_len,
    const int32_t* user_turn_tokens,
    int32_t user_turn_len,
    uint32_t guard_flags,
    int32_t anti_echo_min_match_tokens,
    int32_t cycle_max_period_tokens,
    int32_t top_k_guard_scan,
    KimiAutoGuardStats* out_stats,
    std::array<ProductNodeState, KIMI_AUTO_MAX_TREE_NODES>* out_node_states,
    std::array<int32_t, KIMI_AUTO_MAX_TREE_NODES>* out_top1_ids,
    std::array<float, KIMI_AUTO_MAX_TREE_NODES>* out_top1_logits,
    std::array<float, KIMI_AUTO_MAX_TREE_NODES>* out_top2_logits) {
    if (handle == nullptr || logits_in_out == nullptr || tree_token_ids == nullptr || tree_parent_idx == nullptr ||
        num_nodes <= 0 || num_nodes > KIMI_AUTO_MAX_TREE_NODES || vocab_size <= 0) {
        return -1;
    }
    const auto t0 = std::chrono::steady_clock::now();
    KimiAutoGuardStats stats{};

    const int32_t eff_vocab = std::min(vocab_size, handle->vocab_size);
    const int32_t eff_top_k = (top_k_guard_scan > 0) ? std::min(top_k_guard_scan, eff_vocab)
                                                     : std::min(KIMI_AUTO_DEFAULT_TOP_K_GUARD_SCAN, eff_vocab);

    // 1) 現ターン既確定生成列の直積状態 base_state を 1 回だけ再生
    ProductNodeState base_state{};
    std::vector<int32_t> base_gen;
    if (generated_prefix_tokens != nullptr && generated_len > 0) {
        base_gen.reserve(static_cast<std::size_t>(generated_len + num_nodes));
        for (int32_t i = 0; i < generated_len; ++i) {
            const int32_t tid = generated_prefix_tokens[i];
            base_gen.push_back(tid);
            ProductNodeState nxt{};
            handle->advance_product_state(base_state, tid, guard_flags, /*strict_guard=*/false, nxt);
            base_state = nxt;
        }
    }

    std::array<ProductNodeState, KIMI_AUTO_MAX_TREE_NODES> local_states{};
    auto& node_states = (out_node_states != nullptr) ? *out_node_states : local_states;
    std::vector<int32_t> path_rev;
    std::vector<int32_t> node_gen;
    std::vector<std::pair<float, int32_t>> top_heap;
    top_heap.reserve(static_cast<std::size_t>(eff_top_k + 1));
    std::vector<std::pair<int32_t, uint8_t>> to_ban;
    to_ban.reserve(static_cast<std::size_t>(eff_top_k));

    const bool need_topk_pda =
        handle->vocab_registered &&
        (((guard_flags & KIMI_AUTO_GUARD_SYNTAX_PDA_BIT) != 0u) ||
         (((guard_flags & KIMI_AUTO_GUARD_POLICY_DFA_BIT) != 0u) && !handle->policy_dfa.empty()));
    const bool want_top1 = (out_top1_ids != nullptr && out_top1_logits != nullptr);

    // 4-way アンロール Top-2 抽出 (L2 帯域 1 パスのまま Top-1 と Top-2 を厳密全順序で同時確定)
    struct RowTop2 {
        int32_t top1_id;
        float   top1_val;
        float   top2_val;
    };
    auto update_top2 = [](float v, int32_t id, float& v1, int32_t& id1, float& v2, int32_t& id2) noexcept {
        if (v > v1 || (v == v1 && id < id1)) {
            v2 = v1;
            id2 = id1;
            v1 = v;
            id1 = id;
        } else if (id != id1 && (v > v2 || (v == v2 && id < id2))) {
            v2 = v;
            id2 = id;
        }
    };
    auto find_row_top2 = [&](const float* row_ptr, int32_t n) noexcept -> RowTop2 {
        float v1 = -std::numeric_limits<float>::infinity();
        int32_t id1 = std::numeric_limits<int32_t>::max();
        float v2 = -std::numeric_limits<float>::infinity();
        int32_t id2 = std::numeric_limits<int32_t>::max();
        int32_t i = 0;
        const int32_t n4 = n & ~3;
        for (; i < n4; i += 4) {
            update_top2(row_ptr[i], i, v1, id1, v2, id2);
            update_top2(row_ptr[i + 1], i + 1, v1, id1, v2, id2);
            update_top2(row_ptr[i + 2], i + 2, v1, id1, v2, id2);
            update_top2(row_ptr[i + 3], i + 3, v1, id1, v2, id2);
        }
        for (; i < n; ++i) {
            update_top2(row_ptr[i], i, v1, id1, v2, id2);
        }
        if (id1 == std::numeric_limits<int32_t>::max()) {
            return {0, row_ptr[0], kMaskFloorLogit};
        }
        return {id1, v1, (id2 == std::numeric_limits<int32_t>::max()) ? kMaskFloorLogit : v2};
    };

    // 2) 各ツリーノード u をトポロジ順に走査し、L2 上の 640 KiB 行を 1 パスでマスク + Top-1 確定
    for (int32_t u = 0; u < num_nodes; ++u) {
        const int32_t p = tree_parent_idx[u];
        const ProductNodeState& prev_st = (p < 0) ? base_state : node_states[static_cast<std::size_t>(p)];
        ProductNodeState cur_st{};
        handle->advance_product_state(prev_st, tree_token_ids[u], guard_flags, /*strict_guard=*/false, cur_st);
        node_states[static_cast<std::size_t>(u)] = cur_st;

        float* row = logits_in_out + static_cast<std::size_t>(u) * static_cast<std::size_t>(vocab_size);

        // (A) UTF-8 8 状態 DFA フル語彙マスク (ground 状態はスパース散乱 < 1 us、継続状態は全走査 < 40 us)
        if ((guard_flags & KIMI_AUTO_GUARD_UTF8_BIT) != 0u && handle->vocab_registered) {
            ++stats.utf8_masked_nodes;
            if (cur_st.utf8_state == kUtf8StateGround) {
                for (int32_t bad_tid : handle->utf8_ground_invalid_ids) {
                    if (bad_tid < eff_vocab) {
                        row[bad_tid] = kMaskFloorLogit;
                    }
                }
            } else if (cur_st.utf8_state > 0 && cur_st.utf8_state < KIMI_AUTO_UTF8_NUM_STATES) {
                const int8_t* tbl = handle->utf8_next_state.data() +
                                    static_cast<std::size_t>(cur_st.utf8_state) * static_cast<std::size_t>(handle->vocab_size);
                for (int32_t tid = 0; tid < eff_vocab; ++tid) {
                    if (tbl[tid] < 0) {
                        row[tid] = kMaskFloorLogit;
                    }
                }
            }
        }

        // ノード u までの生成列を構築 (Anti-Echo / Cycle-Breaker 用)
        const bool need_hist = ((guard_flags & (KIMI_AUTO_GUARD_ANTI_ECHO_BIT | KIMI_AUTO_GUARD_CYCLE_BREAKER_BIT)) != 0u);
        if (need_hist) {
            path_rev.clear();
            int32_t cur = u;
            while (cur >= 0) {
                path_rev.push_back(tree_token_ids[cur]);
                cur = tree_parent_idx[cur];
            }
            std::reverse(path_rev.begin(), path_rev.end());
            node_gen = base_gen;
            node_gen.insert(node_gen.end(), path_rev.begin(), path_rev.end());

            // (B) Anti-Echo 質問丸コピー遮断 (O(1) 単一トークンマスク)
            if ((guard_flags & KIMI_AUTO_GUARD_ANTI_ECHO_BIT) != 0u) {
                const int32_t echo_ban = handle->find_anti_echo_banned_token(
                    node_gen,
                    user_turn_tokens,
                    user_turn_len,
                    cur_st.pda_state.in_code_fence != 0u,
                    anti_echo_min_match_tokens);
                if (echo_ban >= 0 && echo_ban < eff_vocab && row[echo_ban] > kMaskFloorLogit * 0.5f) {
                    row[echo_ban] = kMaskFloorLogit;
                    ++stats.anti_echo_banned_tokens;
                }
            }

            // (C) Periodic Cycle-Breaker 周期ループ + バッククォート連打 + 揺らぎ 4-gram 遮断
            if ((guard_flags & KIMI_AUTO_GUARD_CYCLE_BREAKER_BIT) != 0u) {
                if (handle->count_trailing_backtick_bytes(node_gen) >= kCycleMaxTrailingBacktickBytes) {
                    for (int32_t bt : handle->backtick_leading_token_ids) {
                        if (bt >= 0 && bt < eff_vocab && row[bt] > kMaskFloorLogit * 0.5f) {
                            row[bt] = kMaskFloorLogit;
                            ++stats.cycle_banned_tokens;
                        }
                    }
                }
                std::array<int32_t, kCycleMaxBannedPerNode> cyc_ban{};
                int32_t cyc_cnt = 0;
                handle->collect_cycle_banned_tokens(node_gen, cycle_max_period_tokens, cyc_ban, cyc_cnt);
                for (int32_t i = 0; i < cyc_cnt; ++i) {
                    const int32_t bt = cyc_ban[static_cast<std::size_t>(i)];
                    if (bt >= 0 && bt < eff_vocab && row[bt] > kMaskFloorLogit * 0.5f) {
                        row[bt] = kMaskFloorLogit;
                        ++stats.cycle_banned_tokens;
                    }
                }
            }
        }

        // (D) Top-K 遅延 Syntax-PDA & Policy-DFA マスク + L2 常駐 Top-1 確定
        bool top1_resolved = false;
        const bool pda_active_here =
            ((guard_flags & KIMI_AUTO_GUARD_SYNTAX_PDA_BIT) != 0u) && (cur_st.pda_state.in_code_fence != 0u);
        const bool policy_active_here =
            ((guard_flags & KIMI_AUTO_GUARD_POLICY_DFA_BIT) != 0u) && !handle->policy_dfa.empty();
        if (need_topk_pda && (pda_active_here || policy_active_here)) {
            top_heap.clear();
            // 厳密全順序 (値降順、同値は小さい tid 優先) に従い、ヒープ先頭へ「最劣要素 (最小値・同値時は最大 tid)」を置く
            auto cmp_min = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            };
            const float floor_thr = kMaskFloorLogit * 0.5f;
            float heap_min = -std::numeric_limits<float>::infinity();
            for (int32_t tid = 0; tid < eff_vocab; ++tid) {
                const float v = row[tid];
                if (v <= floor_thr) continue;
                if (static_cast<int32_t>(top_heap.size()) < eff_top_k) {
                    top_heap.emplace_back(v, tid);
                    std::push_heap(top_heap.begin(), top_heap.end(), cmp_min);
                    if (static_cast<int32_t>(top_heap.size()) == eff_top_k) {
                        heap_min = top_heap.front().first;
                    }
                } else if (v > heap_min) {
                    std::pop_heap(top_heap.begin(), top_heap.end(), cmp_min);
                    top_heap.back() = std::make_pair(v, tid);
                    std::push_heap(top_heap.begin(), top_heap.end(), cmp_min);
                    heap_min = top_heap.front().first;
                }
            }

            // 降順ソートし、少なくとも 1 件の合法候補が残る場合のみ違反候補をマスク (全滅デッドロック防止)
            std::sort(top_heap.begin(), top_heap.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });

            to_ban.clear();
            int32_t valid_remaining = 0;
            int32_t first_valid_id = -1;
            float first_valid_val = -std::numeric_limits<float>::infinity();
            float second_valid_val = kMaskFloorLogit;
            for (const auto& kv : top_heap) {
                const int32_t tid = kv.second;
                int32_t blen = 0;
                const uint8_t* bptr = handle->token_byte_ptr(tid, blen);
                bool bad_pda = false;
                bool bad_pol = false;
                if (pda_active_here && blen > 0) {
                    SyntaxPdaState probe = cur_st.pda_state;
                    if (!probe.step_bytes(bptr, blen)) {
                        bad_pda = true;
                    }
                }
                if (!bad_pda && policy_active_here && blen > 0) {
                    if (handle->policy_dfa.step_bytes(cur_st.policy_state, bptr, blen) < 0) {
                        bad_pol = true;
                    }
                }
                if (bad_pda) {
                    to_ban.emplace_back(tid, 1u);
                } else if (bad_pol) {
                    to_ban.emplace_back(tid, 2u);
                } else {
                    if (valid_remaining == 0) {
                        first_valid_id = tid;
                        first_valid_val = kv.first;
                    } else if (valid_remaining == 1) {
                        second_valid_val = kv.first;
                    }
                    ++valid_remaining;
                }
            }
            if (valid_remaining > 0) {
                for (const auto& item : to_ban) {
                    row[item.first] = kMaskFloorLogit;
                    if (item.second == 1u) {
                        ++stats.syntax_pda_banned_tokens;
                    } else {
                        ++stats.policy_dfa_banned_tokens;
                    }
                }
                if (want_top1 && vocab_size <= eff_vocab) {
                    (*out_top1_ids)[static_cast<std::size_t>(u)] = first_valid_id;
                    (*out_top1_logits)[static_cast<std::size_t>(u)] = first_valid_val;
                    if (out_top2_logits != nullptr) {
                        const float t2v = (valid_remaining >= 2)
                                              ? second_valid_val
                                              : ((static_cast<int32_t>(top_heap.size()) >= eff_top_k)
                                                     ? top_heap.back().first
                                                     : kMaskFloorLogit);
                        (*out_top2_logits)[static_cast<std::size_t>(u)] = t2v;
                    }
                    top1_resolved = true;
                }
            } else if (want_top1 && !top_heap.empty() && vocab_size <= eff_vocab) {
                // 全滅デッドロック防止で無マスク継続した場合も先頭要素が即 Top-1 / 2番目が Top-2
                (*out_top1_ids)[static_cast<std::size_t>(u)] = top_heap.front().second;
                (*out_top1_logits)[static_cast<std::size_t>(u)] = top_heap.front().first;
                if (out_top2_logits != nullptr) {
                    (*out_top2_logits)[static_cast<std::size_t>(u)] =
                        (top_heap.size() >= 2u) ? top_heap[1].first : kMaskFloorLogit;
                }
                top1_resolved = true;
            }
        }

        // L2 に乗っている現在の 640 KiB 行から即座に Top-1 / Top-2 を確定 (2 周目の 10.5 MiB 走査を全廃)
        if (want_top1 && !top1_resolved) {
            const RowTop2 best = find_row_top2(row, vocab_size);
            (*out_top1_ids)[static_cast<std::size_t>(u)] = best.top1_id;
            (*out_top1_logits)[static_cast<std::size_t>(u)] = best.top1_val;
            if (out_top2_logits != nullptr) {
                (*out_top2_logits)[static_cast<std::size_t>(u)] = best.top2_val;
            }
        }
    }

    stats.mask_ms = elapsed_ms(t0, std::chrono::steady_clock::now());
    if (out_stats != nullptr) {
        *out_stats = stats;
    }
    return 0;
}

int32_t kimi_auto_mask_tree_logits(
    KimiAutomatonHandle* handle,
    float* logits_in_out,
    int32_t num_nodes,
    int32_t vocab_size,
    const int32_t* tree_token_ids,
    const int32_t* tree_parent_idx,
    const int32_t* generated_prefix_tokens,
    int32_t generated_len,
    const int32_t* user_turn_tokens,
    int32_t user_turn_len,
    uint32_t guard_flags,
    int32_t anti_echo_min_match_tokens,
    int32_t cycle_max_period_tokens,
    int32_t top_k_guard_scan,
    KimiAutoGuardStats* out_stats) {
    return mask_tree_logits_core(
        handle,
        logits_in_out,
        num_nodes,
        vocab_size,
        tree_token_ids,
        tree_parent_idx,
        generated_prefix_tokens,
        generated_len,
        user_turn_tokens,
        user_turn_len,
        guard_flags,
        anti_echo_min_match_tokens,
        cycle_max_period_tokens,
        top_k_guard_scan,
        out_stats,
        /*out_node_states=*/nullptr,
        /*out_top1_ids=*/nullptr,
        /*out_top1_logits=*/nullptr,
        /*out_top2_logits=*/nullptr);
}

void kimi_auto_default_crossword_config(KimiAutoCrosswordConfig* out_cfg) {
    if (out_cfg == nullptr) return;
    out_cfg->guard_flags = KIMI_AUTO_GUARD_UTF8_BIT |
                           KIMI_AUTO_GUARD_ANTI_ECHO_BIT |
                           KIMI_AUTO_GUARD_CYCLE_BREAKER_BIT |
                           KIMI_AUTO_GUARD_SYNTAX_PDA_BIT |
                           KIMI_AUTO_GUARD_POLICY_DFA_BIT;
    out_cfg->anti_echo_min_match_tokens = 6;
    out_cfg->cycle_max_period_tokens = 16;
    out_cfg->top_k_guard_scan = KIMI_AUTO_DEFAULT_TOP_K_GUARD_SCAN;
    out_cfg->prose_margin = 0.0f;
    out_cfg->prose_min_prob_ratio = 0.0f;
    out_cfg->code_margin = 0.0f;
    out_cfg->code_min_prob_ratio = 0.0f;
    out_cfg->protect_first_n_gen_tokens = 0;
    out_cfg->protect_digits_and_units = 1;
}

int32_t kimi_auto_guard_and_verify_tree(
    KimiAutomatonHandle* handle,
    float* logits_in_out,
    int32_t num_nodes,
    int32_t vocab_size,
    const int32_t* tree_token_ids,
    const int32_t* tree_parent_idx,
    const uint8_t* node_strict_mask,
    const int32_t* generated_prefix_tokens,
    int32_t generated_len,
    const int32_t* user_turn_tokens,
    int32_t user_turn_len,
    const int32_t* eog_token_ids,
    int32_t num_eog_tokens,
    const KimiAutoCrosswordConfig* cfg_in,
    KimiAutoVerifyResult* out_result) {
    if (handle == nullptr || logits_in_out == nullptr || tree_token_ids == nullptr ||
        tree_parent_idx == nullptr || out_result == nullptr ||
        num_nodes <= 0 || num_nodes > KIMI_AUTO_MAX_TREE_NODES || vocab_size <= 0) {
        return -1;
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::memset(out_result, 0, sizeof(*out_result));

    KimiAutoCrosswordConfig cfg{};
    if (cfg_in != nullptr) {
        cfg = *cfg_in;
    } else {
        kimi_auto_default_crossword_config(&cfg);
    }

    // 1) L2 キャッシュ常駐シングルパスで「直積ガード適用 + 各ノード状態 S_u + Top-1/Top-2」を一気算出
    std::array<ProductNodeState, KIMI_AUTO_MAX_TREE_NODES> node_states{};
    std::array<int32_t, KIMI_AUTO_MAX_TREE_NODES> top1_ids{};
    std::array<float, KIMI_AUTO_MAX_TREE_NODES> top1_logits{};
    std::array<float, KIMI_AUTO_MAX_TREE_NODES> top2_logits{};
    top2_logits.fill(kMaskFloorLogit);
    const int32_t m_rc = mask_tree_logits_core(
        handle,
        logits_in_out,
        num_nodes,
        vocab_size,
        tree_token_ids,
        tree_parent_idx,
        generated_prefix_tokens,
        generated_len,
        user_turn_tokens,
        user_turn_len,
        cfg.guard_flags,
        cfg.anti_echo_min_match_tokens,
        cfg.cycle_max_period_tokens,
        cfg.top_k_guard_scan,
        &out_result->guard_stats,
        &node_states,
        &top1_ids,
        &top1_logits,
        &top2_logits);
    if (m_rc != 0) {
        return m_rc;
    }
    const float floor_half = kMaskFloorLogit * 0.5f;
    for (int32_t u = 0; u < num_nodes; ++u) {
        const float t1v = top1_logits[static_cast<std::size_t>(u)];
        const float t2v = top2_logits[static_cast<std::size_t>(u)];
        out_result->node_top1_margin[u] =
            (t2v <= floor_half || !std::isfinite(t2v))
                ? KIMI_AUTO_MAX_TOP1_MARGIN_LOGIT
                : std::max(0.0f, t1v - t2v);
    }

    // 2) ツリー隣接リスト構築 (O(num_nodes) <= 16 要素、L1 常駐)
    std::array<std::vector<int32_t>, KIMI_AUTO_MAX_TREE_NODES> children;
    for (int32_t u = 1; u < num_nodes; ++u) {
        const int32_t p = tree_parent_idx[u];
        if (p >= 0 && p < u) {
            children[static_cast<std::size_t>(p)].push_back(u);
        }
    }

    auto is_eog = [&](int32_t tid) -> bool {
        if (eog_token_ids == nullptr || num_eog_tokens <= 0) return false;
        for (int32_t i = 0; i < num_eog_tokens; ++i) {
            if (eog_token_ids[i] == tid) return true;
        }
        return false;
    };

    // 3) 状態依存 Crossword DFS (PROSE_BODY / CODE_FENCE / FACT_LOCK / PREFIX_ANCHOR / GUARD_BAN)
    std::vector<int32_t> best_path = {0};
    int32_t best_strict = 0;
    int32_t best_prose_cw = 0;
    int32_t best_code_cw = 0;
    double best_neg_gap = 0.0;

    std::vector<int32_t> cur_path;
    cur_path.reserve(static_cast<std::size_t>(num_nodes));
    cur_path.push_back(0);

    const int32_t protect_prefix = std::max(0, cfg.protect_first_n_gen_tokens);
    const int32_t base_gen_n = std::max(0, generated_len);

    auto dfs = [&](auto& self, int32_t u, int32_t strict_cnt, int32_t prose_cw, int32_t code_cw, double tot_gap) -> void {
        const int32_t cur_len = static_cast<int32_t>(cur_path.size());
        const int32_t best_len = static_cast<int32_t>(best_path.size());
        bool better = false;
        if (cur_len != best_len) {
            better = (cur_len > best_len);
        } else if (strict_cnt != best_strict) {
            better = (strict_cnt > best_strict);
        } else if ((-tot_gap) != best_neg_gap) {
            better = ((-tot_gap) > best_neg_gap);
        } else {
            better = (u < best_path.back());
        }
        if (better) {
            best_path = cur_path;
            best_strict = strict_cnt;
            best_prose_cw = prose_cw;
            best_code_cw = code_cw;
            best_neg_gap = -tot_gap;
        }

        const int32_t t1 = top1_ids[static_cast<std::size_t>(u)];
        const float t1_l = top1_logits[static_cast<std::size_t>(u)];
        const ProductNodeState& st_u = node_states[static_cast<std::size_t>(u)];
        const float* row_u = logits_in_out + static_cast<std::size_t>(u) * static_cast<std::size_t>(vocab_size);

        // 5 状態常時状態依存 Crossword:
        //   - CODE_SYNTAX (`in_code_fence && quote_mode in {Normal, ', "}`): 実行コード構文 -> code_margin (既定 0.0 Strict)
        //   - CODE_PROSE  (`in_code_fence && quote_mode in {#, ''', """}`): コメント/docstring -> prose_margin で安全高速化
        //   - PROSE_BODY  (`!in_code_fence`): 通常自然文 -> prose_margin
        //   ※ いずれの状態でも FACT_LOCK (数字/単位/EOG/UTF-8 途中) と直積ガードは常に 100% 厳密保護される。
        const bool in_code_fence = (st_u.pda_state.in_code_fence != 0u);
        const bool is_code_prose =
            in_code_fence &&
            (st_u.pda_state.quote_mode == kCodeLineComment ||
             st_u.pda_state.quote_mode == kCodeTripleSingle ||
             st_u.pda_state.quote_mode == kCodeTripleDouble);
        const bool in_code_syntax = in_code_fence && !is_code_prose;
        const float eff_margin = in_code_syntax ? cfg.code_margin : cfg.prose_margin;
        const float eff_min_prob = in_code_syntax ? cfg.code_min_prob_ratio : cfg.prose_min_prob_ratio;
        const bool cw_active_here = (eff_margin > 0.0f) || (eff_min_prob > 0.0f);

        const bool prefix_locked = ((base_gen_n + cur_len) <= protect_prefix);
        const bool utf8_mid_char = (st_u.utf8_state != kUtf8StateGround);
        const bool t1_fact_locked = is_eog(t1) || (cfg.protect_digits_and_units != 0 && handle->is_fact_protected_token(t1));

        for (int32_t ch : children[static_cast<std::size_t>(u)]) {
            const int32_t cand = tree_token_ids[ch];
            if (cand == t1) {
                cur_path.push_back(ch);
                self(self, ch, strict_cnt + 1, prose_cw, code_cw, tot_gap);
                cur_path.pop_back();
                continue;
            }
            if (!cw_active_here) {
                continue;
            }
            if (node_strict_mask != nullptr && node_strict_mask[ch] != 0u) {
                ++out_result->fact_lock_rejects;
                continue;
            }
            if (prefix_locked || utf8_mid_char || t1_fact_locked || is_eog(cand) ||
                (cfg.protect_digits_and_units != 0 && handle->is_fact_protected_token(cand))) {
                ++out_result->fact_lock_rejects;
                continue;
            }
            if (cand < 0 || cand >= vocab_size) {
                continue;
            }
            const float cand_l = row_u[cand];
            if (cand_l <= kMaskFloorLogit * 0.5f) {
                ++out_result->guard_rejects;
                continue;
            }
            // 直積ガード遷移の厳密確認 (PDA / Policy / UTF-8 違反の緩和採択を完全禁止!)
            ProductNodeState probe_st{};
            if (!handle->advance_product_state(st_u, cand, cfg.guard_flags, /*strict_guard=*/true, probe_st)) {
                ++out_result->guard_rejects;
                continue;
            }
            const float gap = t1_l - cand_l;
            if (eff_margin > 0.0f && gap > eff_margin) {
                continue;
            }
            if (eff_min_prob > 0.0f) {
                const float prob_ratio = std::exp(std::min(0.0f, cand_l - t1_l));
                if (prob_ratio < eff_min_prob) {
                    continue;
                }
            }
            cur_path.push_back(ch);
            self(self, ch, strict_cnt, prose_cw + (in_code_syntax ? 0 : 1), code_cw + (in_code_syntax ? 1 : 0),
                 tot_gap + static_cast<double>(std::max(0.0f, gap)));
            cur_path.pop_back();
        }
    };

    dfs(dfs, 0, 0, 0, 0, 0.0);

    out_result->num_winner_nodes = static_cast<int32_t>(best_path.size());
    for (int32_t i = 0; i < out_result->num_winner_nodes; ++i) {
        out_result->winner_nodes[i] = best_path[static_cast<std::size_t>(i)];
    }
    out_result->bonus_token_id = top1_ids[static_cast<std::size_t>(best_path.back())];
    out_result->bonus_top1_margin = out_result->node_top1_margin[best_path.back()];
    out_result->strict_accepts = best_strict;
    out_result->crossword_prose_accepts = best_prose_cw;
    out_result->crossword_code_accepts = best_code_cw;
    out_result->verify_ms = elapsed_ms(t0, std::chrono::steady_clock::now());
    return 0;
}

int32_t kimi_auto_query_prefix_state(
    KimiAutomatonHandle* handle,
    const int32_t* generated_prefix_tokens,
    int32_t generated_len,
    int32_t anchor_token_id,
    KimiAutoPrefixState* out_state) {
    if (handle == nullptr || out_state == nullptr) {
        return -1;
    }
    std::memset(out_state, 0, sizeof(*out_state));

    // UTF-8 DFA + Syntax-PDA のみを軽量前進 (Policy/History 走査不要で < 5 us)
    const uint32_t state_flags = KIMI_AUTO_GUARD_UTF8_BIT | KIMI_AUTO_GUARD_SYNTAX_PDA_BIT;
    ProductNodeState st{};
    if (generated_prefix_tokens != nullptr && generated_len > 0) {
        for (int32_t i = 0; i < generated_len; ++i) {
            ProductNodeState nxt{};
            handle->advance_product_state(st, generated_prefix_tokens[i], state_flags, /*strict_guard=*/false, nxt);
            st = nxt;
        }
    }
    if (anchor_token_id >= 0) {
        ProductNodeState nxt{};
        handle->advance_product_state(st, anchor_token_id, state_flags, /*strict_guard=*/false, nxt);
        st = nxt;
    }

    const uint8_t in_fence = st.pda_state.in_code_fence;
    const uint8_t qm = st.pda_state.quote_mode;
    const bool is_code_prose =
        (in_fence != 0u) &&
        (qm == kCodeLineComment || qm == kCodeTripleSingle || qm == kCodeTripleDouble);
    out_state->in_code_fence = in_fence;
    out_state->quote_mode = qm;
    out_state->in_code_syntax = (in_fence != 0u && !is_code_prose) ? 1u : 0u;
    out_state->in_code_prose = is_code_prose ? 1u : 0u;
    out_state->bracket_depth = st.pda_state.stack_depth;
    out_state->utf8_state = st.utf8_state;
    return 0;
}

}  // extern "C"
