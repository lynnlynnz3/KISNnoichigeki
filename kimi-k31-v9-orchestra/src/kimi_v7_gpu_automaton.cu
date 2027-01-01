// SPDX-License-Identifier: MIT
// KISNnoichigeki V7 — CUDA GPU Product Automaton Logit Guard & Crossword Verifier (Implementation)
//
// 責務 (Responsibility):
//   - `kimi_v7_gpu_automaton.h` の全 C ABI を CUDA C++17 で実装する。
//   - 検証ロジット `d_logits[num_nodes, vocab_size]` を GPU VRAM 上のまま読み取り専用で走査し、
//     CPU 版 `kimi_v7_automaton_drafter.cpp` の `kimi_auto_guard_and_verify_tree()` と
//     数学的に 100% 等価な直積ガード適用および 5 状態 Crossword DFS を 3 段階カーネルで完結させる:
//       Stage 0 (`gpu_auto_prep_nodes_kernel`):
//         既確定生成列の直積状態 `base_state` および各ツリーノード状態 `node_states[0..num_nodes-1]` を再生し、
//         ノードごとの Anti-Echo 禁止 ID・Periodic Cycle-Breaker 禁止 ID (最大 12 個)・連続バッククォート禁止
//         フラグを GPU 上で並列算出する。
//       Stage 1 (`gpu_auto_scan_logits_kernel`):
//         `d_logits[u, 0..vocab_size-1]` を 1 パス Coalesced 走査 (Prose 高速経路は `float4` 128-bit ロード)。
//         L1/L2 常駐のビットパック UTF-8 表 (20 KiB/状態) とバッククォート表 (20 KiB) でマスクを論理適用し、
//         Prose 時は Top-1 argmax のみ、Code-Fence/Policy 有効時は厳密 Top-K (既定 K=64) をブロック間で抽出する。
//       Stage 2 (`gpu_auto_verify_dfs_kernel`):
//         ブロック部分結果を結合して厳密 Top-K を確定し、Top-K 候補の Syntax-PDA / Policy-DFA 遷移を
//         ワープ並列評価した上で、全滅デッドロック回避フォールバックと 5 状態 Crossword 反復 DFS を実行し、
//         確定結果 `KimiAutoVerifyResult` (約 184 B) のみを Pinned ホスト領域へ返却する。
//
// ここでは扱わないこと (Out of Scope):
//   - ドラフトツリー構築 (WFSA / Dynamic Context-SAM) や KV キャッシュ更新。
//   - `d_logits` のインプレース変更 (読み取り専用で元配列を保持する)。
//
// 最適化の成立条件と無効化条件 (Optimization Invariants):
//   - `d_utf8_valid_bits` / `d_backtick_bits` による 1-bit 参照は、語彙登録後に語彙が不変である前提で成立する。
//     語彙を再登録した場合は必ず `kimi_gpu_auto_register_vocab_bytes()` で全テーブルを再生成・再同期する。
//   - Stage 1 の動的しきい値付き Top-K 抽出は、厳密全順序 `is_better_cand(va, ida, vb, idb)` (値降順・同値は
//     小さい ID 優先) の下でブロック内の K 位より劣る要素のみを棄却するため、同値タイを含む全入力で厳密一致する。
//     `kMergeTrigger_cands + kBlockThreads_count + KIMI_GPU_AUTO_MAX_TOP_K_SCAN <= kSortBufferCapacity`
//     が崩れると共有メモリバッファ溢れが起きるため、`static_assert` でコンパイル時保証する。

#include "kimi_v7_gpu_automaton.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <queue>
#include <vector>

namespace {

// ---- 名前付き定数 (単位付き・無説明リテラル禁止) ----
constexpr int32_t kUtf8StateGround = 0;
constexpr int8_t  kUtf8StateInvalid = -1;
constexpr float   kMaskFloorLogit = -1.0e9f;
constexpr float   kMaskFloorHalfLogit = -5.0e8f;

constexpr int32_t kPdaMaxBracketStackDepth = 64;     // 括弧スタックの最大深度 [brackets]
constexpr int32_t kAntiEchoMaxPromptOffset = 3;      // ユーザー質問先頭からの許容オフセット [tokens]
constexpr int32_t kCyclePeriod1MinRepeats = 4;       // 周期 1 連続反復の遮断しきい値 [repeats]
constexpr int32_t kCyclePeriod2MinCopies = 3;        // 周期 2 連続ブロックの遮断しきい値 [copies]
constexpr int32_t kCyclePeriodMultiMinCopies = 2;    // 周期 3..16 連続ブロックの遮断しきい値 [copies]
constexpr int32_t kCycleNumericDotMinCopies = 3;     // 数値ドット連打 (`.5.5.5`) の遮断しきい値 [copies]
constexpr int32_t kCycleMaxTrailingBacktickBytes = 3;  // 連続バッククォート許容上限 [bytes]
constexpr int32_t kCycleFuzzyWindowTokens = 48;      // 揺らぎ付き 4-gram 反復検出の直近窓長 [tokens]
constexpr int32_t kCycleFuzzyPrefixLenTokens = 3;    // 揺らぎ付き反復検出の接頭辞長 [tokens]
constexpr int32_t kCycleFuzzyMinOccurrences = 3;     // 窓内同一 4-gram 遮断しきい値 [count]
constexpr int32_t kCycleFuzzyMaxTrackedNext = 8;     // 揺らぎ 4-gram の後続トークン追跡上限 [tokens]
constexpr int32_t kCycleMaxBannedPerNode = 12;       // 1 ノードあたり周期遮断の最大トークン数 [tokens]
constexpr int32_t kCycleMaxPeriodLimitTokens = 16;   // 周期検査の上限周期 [tokens]

constexpr int32_t kPolicyMaxPatterns = 4096;         // Aho-Corasick ポリシー登録上限 [patterns]
constexpr int32_t kPolicyMaxPatternBytes = 512;      // 1 パターンあたりの最大バイト長 [bytes]
constexpr int32_t kPolicyAlphabetSize = 256;         // バイト遷移表のアルファベットサイズ [bytes]

constexpr int32_t kMaxEogTokensSupported = 64;       // 1 呼び出しあたりの最大 EOG トークン数 [tokens]
constexpr int32_t kInitialPrefixCapTokens = 4096;    // ステージング初期確保プレフィックス長 [tokens]
constexpr int32_t kInitialUserTurnCapTokens = 2048;  // ステージング初期確保ユーザー発話長 [tokens]

constexpr int32_t kPrepBlockThreads = 32;            // Stage 0 起動スレッド数 [threads]
constexpr int32_t kScanBlockThreads = 256;           // Stage 1 起動スレッド数 [threads]
constexpr int32_t kVerifyBlockThreads = 256;         // Stage 2 起動スレッド数 [threads]
constexpr int32_t kWarpSizeThreads = 32;             // CUDA ワープサイズ [threads]
constexpr int32_t kScanWarpsPerBlock = kScanBlockThreads / kWarpSizeThreads;
constexpr int32_t kSortBufferCapacity = 1024;        // Bitonic Sort 共有メモリ配列長 (2 の冪) [entries]
constexpr int32_t kMergeTriggerCands = 256;          // 共有メモリ Top-K マージ発火候補数 [entries]

// 安全不変条件: マージ直前の最大候補数 (kMergeTriggerCands - 1) + 1 チャンク追加分 (kScanBlockThreads)
// + 保持済み Top-K (KIMI_GPU_AUTO_MAX_TOP_K_SCAN) が kSortBufferCapacity を絶対に超えないこと。
static_assert(
    KIMI_GPU_AUTO_MAX_TOP_K_SCAN + (kMergeTriggerCands - 1) + kScanBlockThreads <= kSortBufferCapacity,
    "Top-K merge staging buffer capacity invariant violated");
static_assert(
    KIMI_GPU_AUTO_MAX_BLOCKS_ROW * KIMI_GPU_AUTO_MAX_TOP_K_SCAN <= kSortBufferCapacity,
    "Stage 2 cross-block Top-K merge capacity invariant violated");
static_assert(
    KIMI_AUTO_MAX_TREE_NODES <= kPrepBlockThreads,
    "Stage 0 requires at least one thread per tree node");

// 語彙属性ビットフラグ (`d_token_flags[tid]` の 1 バイトに集約)
constexpr uint8_t kTokFlagSemantic = (1u << 0);
constexpr uint8_t kTokFlagDigit = (1u << 1);
constexpr uint8_t kTokFlagNonWs = (1u << 2);
constexpr uint8_t kTokFlagFactProtected = (1u << 3);
constexpr uint8_t kTokFlagBacktickLeading = (1u << 4);

// 経過時間計測ヘルパ [ms]
inline double elapsed_ms(
    const std::chrono::steady_clock::time_point& t0,
    const std::chrono::steady_clock::time_point& t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// ---- Host/Device 共用 厳密比較・UTF-8 DFA・Code-Fence Syntax PDA ----

__host__ __device__ __forceinline__ bool is_better_cand(
    float va, int32_t ida, float vb, int32_t idb) noexcept {
    return (va > vb) || ((va == vb) && (ida < idb));
}

__host__ __device__ __forceinline__ int8_t utf8_dfa_step_byte(int8_t state, uint8_t b) noexcept {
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

enum QuoteMode : uint8_t {
    kCodeNormal = 0,
    kCodeLineComment = 1,
    kCodeSingleQuote = 2,
    kCodeDoubleQuote = 3,
    kCodeTripleSingle = 4,
    kCodeTripleDouble = 5,
};

struct GpuSyntaxPdaState {
    uint8_t in_code_fence;
    uint8_t pending_backticks;
    uint8_t quote_mode;
    uint8_t escape_next;
    uint8_t just_opened_quote;
    uint8_t just_closed_empty_quote;
    uint8_t triple_close_run;
    uint8_t stack_depth;
    char    bracket_stack[kPdaMaxBracketStackDepth];
    uint8_t bracket_colon_count[kPdaMaxBracketStackDepth];
    uint8_t bracket_saw_assign[kPdaMaxBracketStackDepth];

    __host__ __device__ __forceinline__ void init_zero() noexcept {
        in_code_fence = 0u;
        pending_backticks = 0u;
        quote_mode = kCodeNormal;
        escape_next = 0u;
        just_opened_quote = 0u;
        just_closed_empty_quote = 0u;
        triple_close_run = 0u;
        stack_depth = 0u;
    }

    __host__ __device__ __forceinline__ void reset_code_block() noexcept {
        quote_mode = kCodeNormal;
        escape_next = 0u;
        just_opened_quote = 0u;
        just_closed_empty_quote = 0u;
        triple_close_run = 0u;
        stack_depth = 0u;
    }

    // CPU 版 SyntaxPdaState::step_byte() と 1 バイト単位で完全同一の状態遷移
    __host__ __device__ __forceinline__ bool step_byte(uint8_t raw_b) noexcept {
        const char ch = static_cast<char>(raw_b);

        if (!in_code_fence) {
            if (ch == '`') {
                ++pending_backticks;
                if (pending_backticks >= 3u) {
                    in_code_fence = 1u;
                    pending_backticks = 0u;
                    reset_code_block();
                }
            } else {
                pending_backticks = 0u;
            }
            return true;
        }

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
                escape_next = 0u;
                just_opened_quote = 0u;
                return true;
            }
            if (ch == '\\') {
                escape_next = 1u;
                just_opened_quote = 0u;
                return true;
            }
            if (ch == '\n' || ch == '\r') {
                return false;
            }
            if (ch == delim) {
                quote_mode = kCodeNormal;
                just_closed_empty_quote = just_opened_quote ? empty_tag : 0u;
                just_opened_quote = 0u;
                return true;
            }
            just_opened_quote = 0u;
            return true;
        }

        if (quote_mode == kCodeTripleSingle || quote_mode == kCodeTripleDouble) {
            const char delim = (quote_mode == kCodeTripleSingle) ? '\'' : '"';
            if (escape_next) {
                escape_next = 0u;
                triple_close_run = 0u;
                return true;
            }
            if (ch == '\\') {
                escape_next = 1u;
                triple_close_run = 0u;
                return true;
            }
            if (ch == delim) {
                ++triple_close_run;
                if (triple_close_run >= 3u) {
                    quote_mode = kCodeNormal;
                    triple_close_run = 0u;
                }
            } else {
                triple_close_run = 0u;
            }
            return true;
        }

        if (ch == '`') {
            just_closed_empty_quote = 0u;
            ++pending_backticks;
            if (pending_backticks >= 3u) {
                in_code_fence = 0u;
                pending_backticks = 0u;
                reset_code_block();
            }
            return true;
        }
        pending_backticks = 0u;

        if (ch == '\'' && just_closed_empty_quote == 1u) {
            just_closed_empty_quote = 0u;
            quote_mode = kCodeTripleSingle;
            triple_close_run = 0u;
            escape_next = 0u;
            return true;
        }
        if (ch == '"' && just_closed_empty_quote == 2u) {
            just_closed_empty_quote = 0u;
            quote_mode = kCodeTripleDouble;
            triple_close_run = 0u;
            escape_next = 0u;
            return true;
        }
        just_closed_empty_quote = 0u;

        if (ch == '#') {
            quote_mode = kCodeLineComment;
            return true;
        }
        if (ch == '\'') {
            quote_mode = kCodeSingleQuote;
            just_opened_quote = 1u;
            escape_next = 0u;
            return true;
        }
        if (ch == '"') {
            quote_mode = kCodeDoubleQuote;
            just_opened_quote = 1u;
            escape_next = 0u;
            return true;
        }

        if (ch == ':' && stack_depth > 0u) {
            uint8_t& cnt = bracket_colon_count[stack_depth - 1u];
            if (cnt < 255u) {
                ++cnt;
            }
            return true;
        }
        if (ch == '=' && stack_depth > 0u && bracket_colon_count[stack_depth - 1u] > 0u) {
            bracket_saw_assign[stack_depth - 1u] = 1u;
            return true;
        }
        if (ch == '(' || ch == '[' || ch == '{') {
            if (stack_depth < static_cast<uint8_t>(kPdaMaxBracketStackDepth)) {
                bracket_stack[stack_depth] = ch;
                bracket_colon_count[stack_depth] = 0u;
                bracket_saw_assign[stack_depth] = 0u;
                ++stack_depth;
            }
            return true;
        }
        if (ch == ')' || ch == ']' || ch == '}') {
            const char need = (ch == ')') ? '(' : ((ch == ']') ? '[' : '{');
            if (stack_depth > 0u && bracket_stack[stack_depth - 1u] == need) {
                --stack_depth;
                return true;
            }
            const bool stuck_in_param_list =
                (stack_depth >= 2u) &&
                (bracket_stack[stack_depth - 1u] == '[') &&
                (bracket_stack[stack_depth - 2u] == '(') &&
                ((bracket_colon_count[stack_depth - 1u] >= 2u) ||
                 ((bracket_colon_count[stack_depth - 1u] >= 1u) && (bracket_saw_assign[stack_depth - 1u] != 0u)));
            if (ch == ')' && stuck_in_param_list) {
                stack_depth -= 2u;
                return true;
            }
            return false;
        }
        return true;
    }

    __host__ __device__ __forceinline__ bool step_bytes(const uint8_t* data, int32_t len) noexcept {
        for (int32_t i = 0; i < len; ++i) {
            if (!step_byte(data[i])) {
                return false;
            }
        }
        return true;
    }
};

struct GpuProductNodeState {
    int8_t            utf8_state;
    GpuSyntaxPdaState pda_state;
    int32_t           policy_state;

    __host__ __device__ __forceinline__ void init_zero() noexcept {
        utf8_state = kUtf8StateGround;
        pda_state.init_zero();
        policy_state = 0;
    }
};

// GPU 上の不変語彙テーブル参照ビュー (所有権は KimiGpuAutomatonHandle 側)
struct GpuVocabView {
    int32_t        handle_vocab_size;
    int32_t        vocab_words;
    uint8_t        vocab_registered;
    const uint8_t* vocab_bytes;
    const int32_t* token_offsets;
    const int8_t*  utf8_next_state;
    const uint32_t* utf8_valid_bits;
    const uint32_t* backtick_bits;
    const uint8_t* token_flags;
    const int32_t* policy_next;
    const uint8_t* policy_forbidden;
    int32_t        policy_num_nodes;
    uint8_t        policy_has_patterns;
};

// 1 回の検証呼び出しでホスト→デバイスへ一括転送する固定長ヘッダ (可変長配列はこの直後に連続配置)
struct GpuCallHeader {
    int32_t                 num_nodes;
    int32_t                 vocab_size;
    int32_t                 eff_vocab;
    int32_t                 eff_top_k;
    int32_t                 generated_len;
    int32_t                 user_turn_len;
    int32_t                 num_eog_tokens;
    int32_t                 blocks_per_row;
    uint8_t                 has_node_strict_mask;
    uint8_t                 _pad[3];
    KimiAutoCrosswordConfig cfg;
    int32_t                 tree_token_ids[KIMI_AUTO_MAX_TREE_NODES];
    int32_t                 tree_parent_idx[KIMI_AUTO_MAX_TREE_NODES];
    uint8_t                 node_strict_mask[KIMI_AUTO_MAX_TREE_NODES];
    int32_t                 eog_token_ids[kMaxEogTokensSupported];
};

// Stage 0 -> Stage 1 / Stage 2 間で共有するノードごとの事前計算結果
struct GpuPreparedNodes {
    GpuProductNodeState node_states[KIMI_AUTO_MAX_TREE_NODES];
    int32_t             anti_echo_ban[KIMI_AUTO_MAX_TREE_NODES];
    int32_t             cyc_bans[KIMI_AUTO_MAX_TREE_NODES][kCycleMaxBannedPerNode];
    int32_t             cyc_ban_cnt[KIMI_AUTO_MAX_TREE_NODES];
    uint8_t             ban_backtick_leading[KIMI_AUTO_MAX_TREE_NODES];
    uint8_t             pda_active[KIMI_AUTO_MAX_TREE_NODES];
    uint8_t             policy_active[KIMI_AUTO_MAX_TREE_NODES];
    uint8_t             need_topk[KIMI_AUTO_MAX_TREE_NODES];
};

// Stage 1 ブロック部分出力および Stage 2 作業用スクラッチ領域 (すべて GPU VRAM)
struct GpuScanScratch {
    GpuPreparedNodes prep;
    float   block_argmax_val[KIMI_AUTO_MAX_TREE_NODES * KIMI_GPU_AUTO_MAX_BLOCKS_ROW];
    int32_t block_argmax_id[KIMI_AUTO_MAX_TREE_NODES * KIMI_GPU_AUTO_MAX_BLOCKS_ROW];
    float   block_second_val[KIMI_AUTO_MAX_TREE_NODES * KIMI_GPU_AUTO_MAX_BLOCKS_ROW];
    int32_t block_second_id[KIMI_AUTO_MAX_TREE_NODES * KIMI_GPU_AUTO_MAX_BLOCKS_ROW];
    float   block_topk_val[KIMI_AUTO_MAX_TREE_NODES * KIMI_GPU_AUTO_MAX_BLOCKS_ROW * KIMI_GPU_AUTO_MAX_TOP_K_SCAN];
    int32_t block_topk_id[KIMI_AUTO_MAX_TREE_NODES * KIMI_GPU_AUTO_MAX_BLOCKS_ROW * KIMI_GPU_AUTO_MAX_TOP_K_SCAN];
    int32_t node_pda_banned_ids[KIMI_AUTO_MAX_TREE_NODES][KIMI_GPU_AUTO_MAX_TOP_K_SCAN];
    int32_t node_pda_ban_cnt[KIMI_AUTO_MAX_TREE_NODES];
    int32_t resolved_top1_id[KIMI_AUTO_MAX_TREE_NODES];
    float   resolved_top1_val[KIMI_AUTO_MAX_TREE_NODES];
    float   resolved_top2_val[KIMI_AUTO_MAX_TREE_NODES];
    // Stage 2 (単一 CTA) 専用作業領域: カーネル内ローカルスタック配列を 0 B 化し、
    // CUDA ドライバが全 SM x 全スレッド分のローカルメモリ (~745 MiB @ 3090/V100) を遅延確保して OOM するのを根絶する。
    GpuSyntaxPdaState   pda_probe_states[KIMI_GPU_AUTO_MAX_TOP_K_SCAN];
    GpuProductNodeState dfs_probe_state;
    int32_t             dfs_child_cnt[KIMI_AUTO_MAX_TREE_NODES];
    int32_t             dfs_child_list[KIMI_AUTO_MAX_TREE_NODES][KIMI_AUTO_MAX_TREE_NODES];
    int32_t             dfs_best_path[KIMI_AUTO_MAX_TREE_NODES];
    int32_t             dfs_cur_path[KIMI_AUTO_MAX_TREE_NODES];
    int32_t             dfs_stack_u[KIMI_AUTO_MAX_TREE_NODES];
    int32_t             dfs_stack_child_idx[KIMI_AUTO_MAX_TREE_NODES];
    int32_t             dfs_stack_strict_cnt[KIMI_AUTO_MAX_TREE_NODES];
    int32_t             dfs_stack_prose_cw[KIMI_AUTO_MAX_TREE_NODES];
    int32_t             dfs_stack_code_cw[KIMI_AUTO_MAX_TREE_NODES];
    double              dfs_stack_tot_gap[KIMI_AUTO_MAX_TREE_NODES];
};

// ---- Device ヘルパ群 (CPU 版と 100% 等価な遷移・履歴検査ロジック) ----

__device__ __forceinline__ const uint8_t* dev_token_byte_ptr(
    const GpuVocabView& v, int32_t tid, int32_t& out_len) noexcept {
    if (!v.vocab_registered || tid < 0 || tid >= v.handle_vocab_size) {
        out_len = 0;
        return nullptr;
    }
    const int32_t beg = v.token_offsets[tid];
    const int32_t end = v.token_offsets[tid + 1];
    out_len = (end > beg) ? (end - beg) : 0;
    return (out_len > 0) ? (v.vocab_bytes + beg) : nullptr;
}

__device__ __forceinline__ bool dev_has_semantic(const GpuVocabView& v, int32_t tid) noexcept {
    if (!v.vocab_registered || tid < 0 || tid >= v.handle_vocab_size) {
        return true;
    }
    return (v.token_flags[tid] & kTokFlagSemantic) != 0u;
}

__device__ __forceinline__ bool dev_has_digit(const GpuVocabView& v, int32_t tid) noexcept {
    if (!v.vocab_registered || tid < 0 || tid >= v.handle_vocab_size) {
        return false;
    }
    return (v.token_flags[tid] & kTokFlagDigit) != 0u;
}

__device__ __forceinline__ bool dev_has_non_ws(const GpuVocabView& v, int32_t tid) noexcept {
    if (!v.vocab_registered || tid < 0 || tid >= v.handle_vocab_size) {
        return true;
    }
    return (v.token_flags[tid] & kTokFlagNonWs) != 0u;
}

__device__ __forceinline__ bool dev_is_fact_protected(const GpuVocabView& v, int32_t tid) noexcept {
    if (!v.vocab_registered || tid < 0 || tid >= v.handle_vocab_size) {
        return false;
    }
    return (v.token_flags[tid] & kTokFlagFactProtected) != 0u;
}

__device__ __forceinline__ int8_t dev_utf8_transition(
    const GpuVocabView& v, int8_t st, int32_t tid) noexcept {
    if (!v.vocab_registered || st < 0 || st >= KIMI_AUTO_UTF8_NUM_STATES ||
        tid < 0 || tid >= v.handle_vocab_size) {
        return kUtf8StateGround;
    }
    const int64_t idx = static_cast<int64_t>(st) * static_cast<int64_t>(v.handle_vocab_size) +
                        static_cast<int64_t>(tid);
    return v.utf8_next_state[idx];
}

__device__ __forceinline__ int32_t dev_policy_step_bytes(
    const GpuVocabView& v, int32_t state, const uint8_t* bytes, int32_t len) noexcept {
    if (!v.policy_has_patterns || v.policy_num_nodes <= 0 || len <= 0) {
        return 0;
    }
    int32_t st = (state >= 0 && state < v.policy_num_nodes) ? state : 0;
    for (int32_t i = 0; i < len; ++i) {
        st = v.policy_next[static_cast<int64_t>(st) * kPolicyAlphabetSize + bytes[i]];
        if (v.policy_forbidden[st] != 0u) {
            return -1;
        }
    }
    return st;
}

__device__ __forceinline__ bool dev_advance_product_state(
    const GpuVocabView& v,
    const GpuProductNodeState& prev,
    int32_t tid,
    uint32_t guard_flags,
    bool strict_guard,
    GpuProductNodeState& out_next) noexcept {
    out_next = prev;
    if (tid < 0) {
        return true;
    }

    if ((guard_flags & KIMI_AUTO_GUARD_UTF8_BIT) != 0u && v.vocab_registered) {
        const int8_t nxt_u = dev_utf8_transition(v, prev.utf8_state, tid);
        if (nxt_u < 0) {
            if (strict_guard) return false;
            out_next.utf8_state = kUtf8StateGround;
        } else {
            out_next.utf8_state = nxt_u;
        }
    }

    int32_t blen = 0;
    const uint8_t* bptr = dev_token_byte_ptr(v, tid, blen);

    if ((guard_flags & KIMI_AUTO_GUARD_SYNTAX_PDA_BIT) != 0u && v.vocab_registered && blen > 0) {
        GpuSyntaxPdaState nxt_pda = prev.pda_state;
        if (!nxt_pda.step_bytes(bptr, blen)) {
            if (strict_guard) return false;
            nxt_pda.reset_code_block();
        }
        out_next.pda_state = nxt_pda;
    }

    if ((guard_flags & KIMI_AUTO_GUARD_POLICY_DFA_BIT) != 0u && v.vocab_registered &&
        v.policy_has_patterns && blen > 0) {
        const int32_t nxt_pol = dev_policy_step_bytes(v, prev.policy_state, bptr, blen);
        if (nxt_pol < 0) {
            if (strict_guard) return false;
            out_next.policy_state = 0;
        } else {
            out_next.policy_state = nxt_pol;
        }
    }

    return true;
}

// 仮想連結配列 `generated_prefix[0..gen_len-1] + path_tokens[0..path_len-1]` の O(1) 読み出し
// (ノードごとの動的メモリ確保を完全ゼロ化しつつ CPU 版 `node_gen` と同一配列を参照する)
struct VirtualGenSeq {
    const int32_t* base_gen;
    int32_t        base_len;
    const int32_t* path_toks;
    int32_t        path_len;

    __device__ __forceinline__ int32_t size() const noexcept {
        return base_len + path_len;
    }

    __device__ __forceinline__ int32_t at(int32_t idx) const noexcept {
        return (idx < base_len) ? base_gen[idx] : path_toks[idx - base_len];
    }
};

__device__ int32_t dev_find_anti_echo_banned_token(
    const VirtualGenSeq& gen_seq,
    const int32_t* user_turn_tokens,
    int32_t user_turn_len,
    bool in_code_fence,
    int32_t min_match_tokens) noexcept {
    if (in_code_fence || user_turn_tokens == nullptr || min_match_tokens <= 0) {
        return -1;
    }
    const int32_t glen = gen_seq.size();
    if (glen < min_match_tokens || user_turn_len <= min_match_tokens) {
        return -1;
    }
    if (glen > user_turn_len + 4) {
        return -1;
    }
    const int32_t max_off_raw = user_turn_len - min_match_tokens - 1;
    const int32_t max_off = (kAntiEchoMaxPromptOffset < max_off_raw) ? kAntiEchoMaxPromptOffset : max_off_raw;
    for (int32_t u_off = 0; u_off <= max_off; ++u_off) {
        const int32_t rem_u = user_turn_len - 1 - u_off;
        const int32_t max_l = (glen < rem_u) ? glen : rem_u;
        for (int32_t L = max_l; L >= min_match_tokens; --L) {
            bool match = true;
            for (int32_t j = 0; j < L; ++j) {
                if (gen_seq.at(glen - L + j) != user_turn_tokens[u_off + j]) {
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

__device__ int32_t dev_count_trailing_backtick_bytes(
    const GpuVocabView& v, const VirtualGenSeq& gen_seq) noexcept {
    if (!v.vocab_registered) {
        return 0;
    }
    int32_t run = 0;
    for (int32_t idx = gen_seq.size() - 1; idx >= 0; --idx) {
        int32_t blen = 0;
        const uint8_t* ptr = dev_token_byte_ptr(v, gen_seq.at(idx), blen);
        if (blen <= 0) {
            continue;
        }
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

__device__ void dev_collect_cycle_banned_tokens(
    const GpuVocabView& v,
    const VirtualGenSeq& gen_seq,
    int32_t max_period_tokens,
    int32_t* out_banned,
    int32_t& out_count) noexcept {
    out_count = 0;
    const int32_t glen = gen_seq.size();
    if (glen < 4 || max_period_tokens <= 0) {
        return;
    }
    const int32_t eff_max_p =
        (max_period_tokens < kCycleMaxPeriodLimitTokens) ? max_period_tokens : kCycleMaxPeriodLimitTokens;

    auto add_unique = [&](int32_t tid) {
        if (tid < 0 || out_count >= kCycleMaxBannedPerNode) return;
        for (int32_t i = 0; i < out_count; ++i) {
            if (out_banned[i] == tid) return;
        }
        out_banned[out_count++] = tid;
    };

    // 1) 周期 1
    if (glen >= kCyclePeriod1MinRepeats) {
        const int32_t t0 = gen_seq.at(glen - 1);
        if (dev_has_semantic(v, t0) || dev_has_non_ws(v, t0)) {
            bool all_eq = true;
            for (int32_t k = 2; k <= kCyclePeriod1MinRepeats; ++k) {
                if (gen_seq.at(glen - k) != t0) {
                    all_eq = false;
                    break;
                }
            }
            if (all_eq) {
                add_unique(t0);
            }
        }
    }

    // 2) 周期 2..eff_max_p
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
                if (gen_seq.at(blk_start + j) != gen_seq.at(blk_start + j + p)) {
                    periodic = false;
                    break;
                }
            }
            if (!periodic) {
                continue;
            }
            bool has_sem = false;
            bool has_dig = false;
            for (int32_t j = 0; j < p; ++j) {
                const int32_t bt = gen_seq.at(blk_start + j);
                if (dev_has_semantic(v, bt)) has_sem = true;
                if (dev_has_digit(v, bt)) has_dig = true;
            }
            bool numeric_dot_loop = false;
            if (!has_sem && has_dig && p == 2) {
                const int32_t need_num = p * kCycleNumericDotMinCopies + rem;
                if (glen >= need_num) {
                    const int32_t ns = glen - need_num;
                    numeric_dot_loop = true;
                    for (int32_t j = 0; j < need_num - p; ++j) {
                        if (gen_seq.at(ns + j) != gen_seq.at(ns + j + p)) {
                            numeric_dot_loop = false;
                            break;
                        }
                    }
                }
            }
            if (has_sem || numeric_dot_loop) {
                add_unique(gen_seq.at(blk_start + rem));
                break;
            }
        }
    }

    // 3) 揺らぎ付き反復ガード (Rolling 4-gram)
    if (glen >= kCycleFuzzyPrefixLenTokens + 1 && out_count < kCycleMaxBannedPerNode) {
        const int32_t p0 = gen_seq.at(glen - 3);
        const int32_t p1 = gen_seq.at(glen - 2);
        const int32_t p2 = gen_seq.at(glen - 1);
        if (dev_has_semantic(v, p0) || dev_has_semantic(v, p1) || dev_has_semantic(v, p2)) {
            const int32_t win_start = (glen > kCycleFuzzyWindowTokens) ? (glen - kCycleFuzzyWindowTokens) : 0;
            const int32_t scan_end = glen - kCycleFuzzyPrefixLenTokens;
            int32_t seen_toks[kCycleFuzzyMaxTrackedNext];
            int32_t seen_cnts[kCycleFuzzyMaxTrackedNext];
            int32_t n_seen = 0;
            for (int32_t i = win_start; i < scan_end; ++i) {
                if (gen_seq.at(i) == p0 && gen_seq.at(i + 1) == p1 && gen_seq.at(i + 2) == p2) {
                    const int32_t nxt = gen_seq.at(i + 3);
                    int32_t slot = -1;
                    for (int32_t s = 0; s < n_seen; ++s) {
                        if (seen_toks[s] == nxt) {
                            slot = s;
                            break;
                        }
                    }
                    if (slot < 0 && n_seen < kCycleFuzzyMaxTrackedNext) {
                        slot = n_seen++;
                        seen_toks[slot] = nxt;
                        seen_cnts[slot] = 0;
                    }
                    if (slot >= 0) {
                        seen_cnts[slot] += 1;
                    }
                }
            }
            for (int32_t s = 0; s < n_seen; ++s) {
                if (seen_cnts[s] >= kCycleFuzzyMinOccurrences) {
                    add_unique(seen_toks[s]);
                }
            }
        }
    }
}

// 共有メモリ上の (val, id) 配列を並列 Bitonic Sort (is_better_cand 優先で先頭が最良)
__device__ void dev_block_bitonic_sort(
    float* s_val, int32_t* s_id, int32_t sort_n) noexcept {
    for (int32_t k = 2; k <= sort_n; k <<= 1) {
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
            for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < sort_n;
                 idx += static_cast<int32_t>(blockDim.x)) {
                const int32_t ixj = idx ^ j;
                if (ixj > idx) {
                    const bool ascending = ((idx & k) == 0);
                    const float v_i = s_val[idx];
                    const int32_t id_i = s_id[idx];
                    const float v_j = s_val[ixj];
                    const int32_t id_j = s_id[ixj];
                    const bool do_swap = ascending
                                             ? is_better_cand(v_j, id_j, v_i, id_i)
                                             : is_better_cand(v_i, id_i, v_j, id_j);
                    if (do_swap) {
                        s_val[idx] = v_j;
                        s_id[idx] = id_j;
                        s_val[ixj] = v_i;
                        s_id[ixj] = id_i;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// ---- Stage 0 カーネル: 直積状態再生 + ノード別履歴ガード算出 (1 block, 32 threads) ----
__global__ void gpu_auto_prep_nodes_kernel(
    GpuVocabView vocab,
    const GpuCallHeader* __restrict__ hdr,
    const int32_t* __restrict__ d_gen_prefix,
    const int32_t* __restrict__ d_user_turn,
    GpuScanScratch* __restrict__ scratch,
    KimiAutoVerifyResult* __restrict__ out_res) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t num_nodes = hdr->num_nodes;
    const uint32_t guard_flags = hdr->cfg.guard_flags;

    // 1) スレッド 0 が既確定プレフィックス + ツリートポロジ順で直積状態を再生し、出力統計を 0 初期化
    if (tid == 0) {
        // out_res 全ゼロ化
        uint8_t* out_bytes = reinterpret_cast<uint8_t*>(out_res);
        for (size_t i = 0; i < sizeof(KimiAutoVerifyResult); ++i) {
            out_bytes[i] = 0u;
        }
        if ((guard_flags & KIMI_AUTO_GUARD_UTF8_BIT) != 0u && vocab.vocab_registered) {
            out_res->guard_stats.utf8_masked_nodes = num_nodes;
        }

        GpuProductNodeState base_state;
        base_state.init_zero();
        const int32_t gen_len = hdr->generated_len;
        for (int32_t i = 0; i < gen_len; ++i) {
            GpuProductNodeState nxt;
            dev_advance_product_state(
                vocab, base_state, d_gen_prefix[i], guard_flags, /*strict_guard=*/false, nxt);
            base_state = nxt;
        }

        for (int32_t u = 0; u < num_nodes; ++u) {
            const int32_t p = hdr->tree_parent_idx[u];
            const GpuProductNodeState& prev_st =
                (p < 0) ? base_state : scratch->prep.node_states[p];
            GpuProductNodeState cur_st;
            dev_advance_product_state(
                vocab, prev_st, hdr->tree_token_ids[u], guard_flags, /*strict_guard=*/false, cur_st);
            scratch->prep.node_states[u] = cur_st;
        }
    }
    __syncthreads();

    // 2) 各ノード u を並列に処理し、Anti-Echo / Cycle-Breaker / Top-K 必要性を算出
    if (tid < num_nodes) {
        const int32_t u = tid;
        const GpuProductNodeState& st_u = scratch->prep.node_states[u];

        scratch->prep.anti_echo_ban[u] = -1;
        scratch->prep.cyc_ban_cnt[u] = 0;
        scratch->prep.ban_backtick_leading[u] = 0u;

        const bool need_hist =
            ((guard_flags & (KIMI_AUTO_GUARD_ANTI_ECHO_BIT | KIMI_AUTO_GUARD_CYCLE_BREAKER_BIT)) != 0u);
        if (need_hist) {
            int32_t path_rev[KIMI_AUTO_MAX_TREE_NODES];
            int32_t path_fwd[KIMI_AUTO_MAX_TREE_NODES];
            int32_t path_len = 0;
            int32_t cur = u;
            while (cur >= 0 && path_len < KIMI_AUTO_MAX_TREE_NODES) {
                path_rev[path_len++] = hdr->tree_token_ids[cur];
                cur = hdr->tree_parent_idx[cur];
            }
            for (int32_t i = 0; i < path_len; ++i) {
                path_fwd[i] = path_rev[path_len - 1 - i];
            }

            VirtualGenSeq seq;
            seq.base_gen = d_gen_prefix;
            seq.base_len = hdr->generated_len;
            seq.path_toks = path_fwd;
            seq.path_len = path_len;

            if ((guard_flags & KIMI_AUTO_GUARD_ANTI_ECHO_BIT) != 0u) {
                scratch->prep.anti_echo_ban[u] = dev_find_anti_echo_banned_token(
                    seq,
                    (hdr->user_turn_len > 0) ? d_user_turn : nullptr,
                    hdr->user_turn_len,
                    st_u.pda_state.in_code_fence != 0u,
                    hdr->cfg.anti_echo_min_match_tokens);
            }
            if ((guard_flags & KIMI_AUTO_GUARD_CYCLE_BREAKER_BIT) != 0u) {
                if (dev_count_trailing_backtick_bytes(vocab, seq) >= kCycleMaxTrailingBacktickBytes) {
                    scratch->prep.ban_backtick_leading[u] = 1u;
                }
                int32_t cyc_cnt = 0;
                dev_collect_cycle_banned_tokens(
                    vocab, seq, hdr->cfg.cycle_max_period_tokens, scratch->prep.cyc_bans[u], cyc_cnt);
                scratch->prep.cyc_ban_cnt[u] = cyc_cnt;
            }
        }

        const bool pda_here =
            ((guard_flags & KIMI_AUTO_GUARD_SYNTAX_PDA_BIT) != 0u) && (st_u.pda_state.in_code_fence != 0u);
        const bool pol_here =
            ((guard_flags & KIMI_AUTO_GUARD_POLICY_DFA_BIT) != 0u) && (vocab.policy_has_patterns != 0u);
        const bool need_topk_here = (vocab.vocab_registered != 0u) && (pda_here || pol_here);
        scratch->prep.pda_active[u] = pda_here ? 1u : 0u;
        scratch->prep.policy_active[u] = pol_here ? 1u : 0u;
        scratch->prep.need_topk[u] = need_topk_here ? 1u : 0u;
        scratch->node_pda_ban_cnt[u] = 0;
    }
}

// ---- Stage 1 ヘルパ: 単一トークンへ UTF-8 / Anti-Echo / Cycle / Backtick マスクを論理適用 ----
__device__ __forceinline__ float dev_apply_pre_pda_masks(
    int32_t tid,
    float raw_v,
    int32_t eff_vocab,
    bool utf8_active,
    const uint32_t* __restrict__ utf8_row_bits,
    bool echo_active,
    int32_t echo_ban,
    bool cycle_active,
    bool ban_bt_active,
    const uint32_t* __restrict__ bt_bits,
    const int32_t* __restrict__ s_cyc_bans,
    int32_t cyc_cnt,
    int32_t& local_echo_bans,
    int32_t& local_cyc_bans) noexcept {
    float v = raw_v;
    if (tid >= eff_vocab) {
        return v;
    }
    const int32_t word_idx = tid >> 5;
    const uint32_t bit_mask = 1u << (tid & 31);

    // (A) UTF-8 8 状態 DFA
    if (utf8_active) {
        if ((utf8_row_bits[word_idx] & bit_mask) == 0u) {
            v = kMaskFloorLogit;
        }
    }
    // (B) Anti-Echo
    if (echo_active && tid == echo_ban && v > kMaskFloorHalfLogit) {
        v = kMaskFloorLogit;
        ++local_echo_bans;
    }
    // (C1) 連続バッククォート遮断
    if (ban_bt_active) {
        if (((bt_bits[word_idx] & bit_mask) != 0u) && v > kMaskFloorHalfLogit) {
            v = kMaskFloorLogit;
            ++local_cyc_bans;
        }
    }
    // (C2) 周期・揺らぎ 4-gram 遮断
    if (cycle_active && cyc_cnt > 0 && v > kMaskFloorHalfLogit) {
        for (int32_t i = 0; i < cyc_cnt; ++i) {
            if (tid == s_cyc_bans[i]) {
                v = kMaskFloorLogit;
                ++local_cyc_bans;
                break;
            }
        }
    }
    return v;
}

// ---- Stage 1 カーネル: Coalesced 1 パス走査 (Prose=Top-1 高速経路 / Code・Policy=厳密 Top-K) ----
__global__ void gpu_auto_scan_logits_kernel(
    GpuVocabView vocab,
    const float* __restrict__ d_logits,
    const GpuCallHeader* __restrict__ hdr,
    GpuScanScratch* __restrict__ scratch,
    KimiAutoVerifyResult* __restrict__ out_res) {
    const int32_t blocks_per_row = hdr->blocks_per_row;
    const int32_t u = static_cast<int32_t>(blockIdx.x) / blocks_per_row;
    const int32_t b = static_cast<int32_t>(blockIdx.x) % blocks_per_row;
    if (u >= hdr->num_nodes) {
        return;
    }

    const int32_t tid_x = static_cast<int32_t>(threadIdx.x);
    const int32_t vocab_size = hdr->vocab_size;
    const int32_t eff_vocab = hdr->eff_vocab;
    const int32_t eff_top_k = hdr->eff_top_k;
    const uint32_t guard_flags = hdr->cfg.guard_flags;

    const float* __restrict__ row =
        d_logits + static_cast<int64_t>(u) * static_cast<int64_t>(vocab_size);

    const int8_t utf8_st = scratch->prep.node_states[u].utf8_state;
    const bool utf8_active =
        ((guard_flags & KIMI_AUTO_GUARD_UTF8_BIT) != 0u) &&
        (vocab.vocab_registered != 0u) &&
        (utf8_st >= 0) && (utf8_st < KIMI_AUTO_UTF8_NUM_STATES);
    const uint32_t* __restrict__ utf8_row_bits =
        utf8_active ? (vocab.utf8_valid_bits + static_cast<int64_t>(utf8_st) * vocab.vocab_words) : nullptr;

    const int32_t echo_ban = scratch->prep.anti_echo_ban[u];
    const bool echo_active =
        ((guard_flags & KIMI_AUTO_GUARD_ANTI_ECHO_BIT) != 0u) && (echo_ban >= 0) && (echo_ban < eff_vocab);
    const bool cycle_active = ((guard_flags & KIMI_AUTO_GUARD_CYCLE_BREAKER_BIT) != 0u);
    const bool ban_bt_active =
        cycle_active && (vocab.vocab_registered != 0u) && (scratch->prep.ban_backtick_leading[u] != 0u);
    const int32_t cyc_cnt = cycle_active ? scratch->prep.cyc_ban_cnt[u] : 0;
    const bool need_topk_u = (scratch->prep.need_topk[u] != 0u);

    __shared__ int32_t s_cyc_bans[kCycleMaxBannedPerNode];
    if (tid_x < cyc_cnt) {
        s_cyc_bans[tid_x] = scratch->prep.cyc_bans[u][tid_x];
    }

    __shared__ float   s_warp_val[kScanWarpsPerBlock];
    __shared__ int32_t s_warp_id[kScanWarpsPerBlock];
    __shared__ float   s_warp_val2[kScanWarpsPerBlock];
    __shared__ int32_t s_warp_id2[kScanWarpsPerBlock];
    __shared__ int32_t s_warp_echo[kScanWarpsPerBlock];
    __shared__ int32_t s_warp_cyc[kScanWarpsPerBlock];
    __shared__ float   s_sort_val[kSortBufferCapacity];
    __shared__ int32_t s_sort_id[kSortBufferCapacity];
    __shared__ int32_t s_cand_cnt;
    __shared__ float   s_thresh_val;
    __shared__ int32_t s_thresh_id;

    if (need_topk_u) {
        if (tid_x < eff_top_k) {
            s_sort_val[tid_x] = -INFINITY;
            s_sort_id[tid_x] = INT32_MAX;
        }
        if (tid_x == 0) {
            s_cand_cnt = 0;
            s_thresh_val = -INFINITY;
            s_thresh_id = INT32_MAX;
        }
    }
    __syncthreads();

    float best_v = -INFINITY;
    int32_t best_id = INT32_MAX;
    float second_v = -INFINITY;
    int32_t second_id = INT32_MAX;
    int32_t local_echo_bans = 0;
    int32_t local_cyc_bans = 0;

    auto update_top2 = [](float v, int32_t id, float& v1, int32_t& id1, float& v2, int32_t& id2) {
        if (id == INT32_MAX) return;
        if (is_better_cand(v, id, v1, id1)) {
            v2 = v1;
            id2 = id1;
            v1 = v;
            id1 = id;
        } else if (id != id1 && is_better_cand(v, id, v2, id2)) {
            v2 = v;
            id2 = id;
        }
    };

    if (!need_topk_u) {
        // ---- Prose 高速経路: float4 128-bit Coalesced ロードで Top-1 / Top-2 を 1 パス同時抽出 ----
        const bool aligned_f4 =
            ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u) && (eff_vocab >= 4);
        const int32_t eff_n4 = aligned_f4 ? (eff_vocab & ~3) : 0;
        const int32_t num_vec4 = eff_n4 >> 2;
        const int32_t vec_stride = blocks_per_row * kScanBlockThreads;
        const bool fast_no_extra_bans = (!echo_active) && (!ban_bt_active) && (cyc_cnt == 0);
        const float4* __restrict__ row_f4 = reinterpret_cast<const float4*>(row);

        if (fast_no_extra_bans) {
            for (int32_t q = b * kScanBlockThreads + tid_x; q < num_vec4; q += vec_stride) {
                const float4 vals = row_f4[q];
                const int32_t base_tid = q << 2;
                uint32_t u4 = 0xFu;
                if (utf8_active) {
                    const uint32_t word = utf8_row_bits[base_tid >> 5];
                    u4 = (word >> (base_tid & 31)) & 0xFu;
                }
                const float v0 = ((u4 & 1u) != 0u) ? vals.x : kMaskFloorLogit;
                const float v1 = ((u4 & 2u) != 0u) ? vals.y : kMaskFloorLogit;
                const float v2 = ((u4 & 4u) != 0u) ? vals.z : kMaskFloorLogit;
                const float v3 = ((u4 & 8u) != 0u) ? vals.w : kMaskFloorLogit;
                update_top2(v0, base_tid, best_v, best_id, second_v, second_id);
                update_top2(v1, base_tid + 1, best_v, best_id, second_v, second_id);
                update_top2(v2, base_tid + 2, best_v, best_id, second_v, second_id);
                update_top2(v3, base_tid + 3, best_v, best_id, second_v, second_id);
            }
        } else {
            for (int32_t q = b * kScanBlockThreads + tid_x; q < num_vec4; q += vec_stride) {
                const float4 vals = row_f4[q];
                const int32_t base_tid = q << 2;
                const float v0 = dev_apply_pre_pda_masks(
                    base_tid, vals.x, eff_vocab, utf8_active, utf8_row_bits,
                    echo_active, echo_ban, cycle_active, ban_bt_active, vocab.backtick_bits,
                    s_cyc_bans, cyc_cnt, local_echo_bans, local_cyc_bans);
                const float v1 = dev_apply_pre_pda_masks(
                    base_tid + 1, vals.y, eff_vocab, utf8_active, utf8_row_bits,
                    echo_active, echo_ban, cycle_active, ban_bt_active, vocab.backtick_bits,
                    s_cyc_bans, cyc_cnt, local_echo_bans, local_cyc_bans);
                const float v2 = dev_apply_pre_pda_masks(
                    base_tid + 2, vals.z, eff_vocab, utf8_active, utf8_row_bits,
                    echo_active, echo_ban, cycle_active, ban_bt_active, vocab.backtick_bits,
                    s_cyc_bans, cyc_cnt, local_echo_bans, local_cyc_bans);
                const float v3 = dev_apply_pre_pda_masks(
                    base_tid + 3, vals.w, eff_vocab, utf8_active, utf8_row_bits,
                    echo_active, echo_ban, cycle_active, ban_bt_active, vocab.backtick_bits,
                    s_cyc_bans, cyc_cnt, local_echo_bans, local_cyc_bans);
                update_top2(v0, base_tid, best_v, best_id, second_v, second_id);
                update_top2(v1, base_tid + 1, best_v, best_id, second_v, second_id);
                update_top2(v2, base_tid + 2, best_v, best_id, second_v, second_id);
                update_top2(v3, base_tid + 3, best_v, best_id, second_v, second_id);
            }
        }

        // スカラー末尾 [eff_n4 .. vocab_size) (非 4 倍数語彙・eff_vocab < vocab_size を完全保証)
        for (int32_t t = eff_n4 + b * kScanBlockThreads + tid_x; t < vocab_size;
             t += blocks_per_row * kScanBlockThreads) {
            const float v = dev_apply_pre_pda_masks(
                t, row[t], eff_vocab, utf8_active, utf8_row_bits,
                echo_active, echo_ban, cycle_active, ban_bt_active, vocab.backtick_bits,
                s_cyc_bans, cyc_cnt, local_echo_bans, local_cyc_bans);
            update_top2(v, t, best_v, best_id, second_v, second_id);
        }
    } else {
        // ---- Code-Fence / Policy-DFA 厳密 Top-K 経路 (1 パス + 動的しきい値 Bitonic 統合) ----
        const int32_t stride = blocks_per_row * kScanBlockThreads;
        const int32_t lane = tid_x & (kWarpSizeThreads - 1);
        for (int32_t base = b * kScanBlockThreads; base < vocab_size; base += stride) {
            const int32_t t = base + tid_x;
            float v = -INFINITY;
            bool keep = false;
            if (t < vocab_size) {
                v = dev_apply_pre_pda_masks(
                    t, row[t], eff_vocab, utf8_active, utf8_row_bits,
                    echo_active, echo_ban, cycle_active, ban_bt_active, vocab.backtick_bits,
                    s_cyc_bans, cyc_cnt, local_echo_bans, local_cyc_bans);
                update_top2(v, t, best_v, best_id, second_v, second_id);
                keep = (t < eff_vocab) && (v > kMaskFloorHalfLogit) &&
                       is_better_cand(v, t, s_thresh_val, s_thresh_id);
            }

            const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, keep);
            if (ballot != 0u) {
                const int32_t leader = __ffs(static_cast<int32_t>(ballot)) - 1;
                int32_t base_slot = 0;
                if (lane == leader) {
                    base_slot = atomicAdd(&s_cand_cnt, __popc(ballot));
                }
                base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);
                if (keep) {
                    const uint32_t lower_mask = (1u << lane) - 1u;
                    const int32_t my_slot = eff_top_k + base_slot + __popc(ballot & lower_mask);
                    s_sort_val[my_slot] = v;
                    s_sort_id[my_slot] = t;
                }
            }
            __syncthreads();

            if (s_cand_cnt >= kMergeTriggerCands ||
                (s_thresh_id == INT32_MAX && s_cand_cnt >= eff_top_k)) {
                const int32_t total = eff_top_k + s_cand_cnt;
                const int32_t sort_n = (total <= 256) ? 256 : ((total <= 512) ? 512 : 1024);
                for (int32_t idx = total + tid_x; idx < sort_n; idx += kScanBlockThreads) {
                    s_sort_val[idx] = -INFINITY;
                    s_sort_id[idx] = INT32_MAX;
                }
                __syncthreads();
                dev_block_bitonic_sort(s_sort_val, s_sort_id, sort_n);
                if (tid_x == 0) {
                    s_thresh_val = s_sort_val[eff_top_k - 1];
                    s_thresh_id = s_sort_id[eff_top_k - 1];
                    s_cand_cnt = 0;
                }
                __syncthreads();
            }
        }

        if (s_cand_cnt > 0) {
            const int32_t total = eff_top_k + s_cand_cnt;
            const int32_t sort_n = (total <= 256) ? 256 : ((total <= 512) ? 512 : 1024);
            for (int32_t idx = total + tid_x; idx < sort_n; idx += kScanBlockThreads) {
                s_sort_val[idx] = -INFINITY;
                s_sort_id[idx] = INT32_MAX;
            }
            __syncthreads();
            dev_block_bitonic_sort(s_sort_val, s_sort_id, sort_n);
        }

        const int32_t out_off = (u * blocks_per_row + b) * eff_top_k;
        for (int32_t i = tid_x; i < eff_top_k; i += kScanBlockThreads) {
            scratch->block_topk_val[out_off + i] = s_sort_val[i];
            scratch->block_topk_id[out_off + i] = s_sort_id[i];
        }
    }

    // ワープ + ブロック集約: row Top-1 / Top-2 と 統計カウンタ
    const int32_t lane = tid_x & (kWarpSizeThreads - 1);
    const int32_t warp_id = tid_x >> 5;
    for (int32_t offset = kWarpSizeThreads >> 1; offset > 0; offset >>= 1) {
        const float ov1 = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
        const int32_t oid1 = __shfl_down_sync(0xFFFFFFFFu, best_id, offset);
        const float ov2 = __shfl_down_sync(0xFFFFFFFFu, second_v, offset);
        const int32_t oid2 = __shfl_down_sync(0xFFFFFFFFu, second_id, offset);
        update_top2(ov1, oid1, best_v, best_id, second_v, second_id);
        update_top2(ov2, oid2, best_v, best_id, second_v, second_id);
        local_echo_bans += __shfl_down_sync(0xFFFFFFFFu, local_echo_bans, offset);
        local_cyc_bans += __shfl_down_sync(0xFFFFFFFFu, local_cyc_bans, offset);
    }
    if (lane == 0) {
        s_warp_val[warp_id] = best_v;
        s_warp_id[warp_id] = best_id;
        s_warp_val2[warp_id] = second_v;
        s_warp_id2[warp_id] = second_id;
        s_warp_echo[warp_id] = local_echo_bans;
        s_warp_cyc[warp_id] = local_cyc_bans;
    }
    __syncthreads();

    if (tid_x == 0) {
        float b_val = s_warp_val[0];
        int32_t b_id = s_warp_id[0];
        float b_val2 = s_warp_val2[0];
        int32_t b_id2 = s_warp_id2[0];
        int32_t sum_echo = s_warp_echo[0];
        int32_t sum_cyc = s_warp_cyc[0];
        for (int32_t w = 1; w < kScanWarpsPerBlock; ++w) {
            update_top2(s_warp_val[w], s_warp_id[w], b_val, b_id, b_val2, b_id2);
            update_top2(s_warp_val2[w], s_warp_id2[w], b_val, b_id, b_val2, b_id2);
            sum_echo += s_warp_echo[w];
            sum_cyc += s_warp_cyc[w];
        }
        const int32_t slot = u * blocks_per_row + b;
        scratch->block_argmax_val[slot] = b_val;
        scratch->block_argmax_id[slot] = b_id;
        scratch->block_second_val[slot] = b_val2;
        scratch->block_second_id[slot] = b_id2;
        if (sum_echo > 0) {
            atomicAdd(&out_res->guard_stats.anti_echo_banned_tokens, sum_echo);
        }
        if (sum_cyc > 0) {
            atomicAdd(&out_res->guard_stats.cycle_banned_tokens, sum_cyc);
        }
    }
}

// ---- Stage 2 カーネル: Top-K 統合 + 並列 PDA/Policy 評価 + 5 状態 Crossword 反復 DFS ----
__global__ __launch_bounds__(kVerifyBlockThreads, 1) void gpu_auto_verify_dfs_kernel(
    GpuVocabView vocab,
    const float* __restrict__ d_logits,
    const GpuCallHeader* __restrict__ hdr,
    GpuScanScratch* __restrict__ scratch,
    KimiAutoVerifyResult* __restrict__ out_res) {
    const int32_t tid_x = static_cast<int32_t>(threadIdx.x);
    const int32_t num_nodes = hdr->num_nodes;
    const int32_t vocab_size = hdr->vocab_size;
    const int32_t eff_vocab = hdr->eff_vocab;
    const int32_t eff_top_k = hdr->eff_top_k;
    const int32_t blocks_per_row = hdr->blocks_per_row;
    const uint32_t guard_flags = hdr->cfg.guard_flags;

    __shared__ float   s_sort_val[kSortBufferCapacity];
    __shared__ int32_t s_sort_id[kSortBufferCapacity];
    __shared__ uint8_t s_bad_flag[KIMI_GPU_AUTO_MAX_TOP_K_SCAN];

    // 1) 各ノード u の Top-1 および (必要時) 厳密 Top-K + 並列 PDA/Policy 検査を確定
    for (int32_t u = 0; u < num_nodes; ++u) {
        const bool need_topk_u = (scratch->prep.need_topk[u] != 0u);

        if (need_topk_u) {
            const int32_t total = blocks_per_row * eff_top_k;
            const int32_t base_off = u * blocks_per_row * eff_top_k;
            if (blocks_per_row == 1) {
                for (int32_t i = tid_x; i < eff_top_k; i += kVerifyBlockThreads) {
                    s_sort_val[i] = scratch->block_topk_val[base_off + i];
                    s_sort_id[i] = scratch->block_topk_id[base_off + i];
                }
                __syncthreads();
            } else {
                const int32_t sort_n = (total <= 256) ? 256 : ((total <= 512) ? 512 : 1024);
                for (int32_t i = tid_x; i < sort_n; i += kVerifyBlockThreads) {
                    if (i < total) {
                        s_sort_val[i] = scratch->block_topk_val[base_off + i];
                        s_sort_id[i] = scratch->block_topk_id[base_off + i];
                    } else {
                        s_sort_val[i] = -INFINITY;
                        s_sort_id[i] = INT32_MAX;
                    }
                }
                __syncthreads();
                dev_block_bitonic_sort(s_sort_val, s_sort_id, sort_n);
            }

            // Top-K 候補 (最大 128 件) の Syntax-PDA / Policy-DFA 遷移をスレッド並列で 1 発評価
            const bool pda_here = (scratch->prep.pda_active[u] != 0u);
            const bool pol_here = (scratch->prep.policy_active[u] != 0u);
            if (tid_x < eff_top_k) {
                uint8_t flag = 0u;
                const int32_t cand_tid = s_sort_id[tid_x];
                if (cand_tid != INT32_MAX) {
                    int32_t blen = 0;
                    const uint8_t* bptr = dev_token_byte_ptr(vocab, cand_tid, blen);
                    if (pda_here && blen > 0) {
                        GpuSyntaxPdaState& probe = scratch->pda_probe_states[tid_x];
                        probe = scratch->prep.node_states[u].pda_state;
                        if (!probe.step_bytes(bptr, blen)) {
                            flag = 1u;
                        }
                    }
                    if (flag == 0u && pol_here && blen > 0) {
                        if (dev_policy_step_bytes(vocab, scratch->prep.node_states[u].policy_state, bptr, blen) < 0) {
                            flag = 2u;
                        }
                    }
                }
                s_bad_flag[tid_x] = flag;
            }
            __syncthreads();

            if (tid_x == 0) {
                int32_t topk_cnt = 0;
                int32_t valid_remaining = 0;
                int32_t first_valid_id = -1;
                float first_valid_val = -INFINITY;
                float second_valid_val = kMaskFloorLogit;
                float last_topk_val = kMaskFloorLogit;
                int32_t ban_cnt = 0;
                int32_t pda_bans = 0;
                int32_t pol_bans = 0;

                for (int32_t k = 0; k < eff_top_k; ++k) {
                    const int32_t cand_tid = s_sort_id[k];
                    if (cand_tid == INT32_MAX) {
                        break;
                    }
                    ++topk_cnt;
                    last_topk_val = s_sort_val[k];
                    const uint8_t f = s_bad_flag[k];
                    if (f == 1u) {
                        scratch->node_pda_banned_ids[u][ban_cnt++] = cand_tid;
                        ++pda_bans;
                    } else if (f == 2u) {
                        scratch->node_pda_banned_ids[u][ban_cnt++] = cand_tid;
                        ++pol_bans;
                    } else {
                        if (valid_remaining == 0) {
                            first_valid_id = cand_tid;
                            first_valid_val = s_sort_val[k];
                        } else if (valid_remaining == 1) {
                            second_valid_val = s_sort_val[k];
                        }
                        ++valid_remaining;
                    }
                }

                bool top1_resolved = false;
                if (valid_remaining > 0) {
                    scratch->node_pda_ban_cnt[u] = ban_cnt;
                    out_res->guard_stats.syntax_pda_banned_tokens += pda_bans;
                    out_res->guard_stats.policy_dfa_banned_tokens += pol_bans;
                    if (vocab_size <= eff_vocab) {
                        scratch->resolved_top1_id[u] = first_valid_id;
                        scratch->resolved_top1_val[u] = first_valid_val;
                        scratch->resolved_top2_val[u] =
                            (valid_remaining >= 2) ? second_valid_val
                                                   : ((topk_cnt >= eff_top_k) ? last_topk_val : kMaskFloorLogit);
                        top1_resolved = true;
                    }
                } else {
                    // 全滅デッドロック防止: 合法候補が Top-K に 0 件なら PDA/Policy マスクを無効化
                    scratch->node_pda_ban_cnt[u] = 0;
                    if (topk_cnt > 0 && vocab_size <= eff_vocab) {
                        scratch->resolved_top1_id[u] = s_sort_id[0];
                        scratch->resolved_top1_val[u] = s_sort_val[0];
                        scratch->resolved_top2_val[u] = (topk_cnt >= 2) ? s_sort_val[1] : kMaskFloorLogit;
                        top1_resolved = true;
                    }
                }

                if (!top1_resolved) {
                    float bv1 = -INFINITY;
                    int32_t bid1 = INT32_MAX;
                    float bv2 = -INFINITY;
                    int32_t bid2 = INT32_MAX;
                    auto merge_t2 = [&](float cv, int32_t cid) {
                        if (cid == INT32_MAX) return;
                        if (is_better_cand(cv, cid, bv1, bid1)) {
                            bv2 = bv1; bid2 = bid1;
                            bv1 = cv;  bid1 = cid;
                        } else if (cid != bid1 && is_better_cand(cv, cid, bv2, bid2)) {
                            bv2 = cv;  bid2 = cid;
                        }
                    };
                    for (int32_t bi = 0; bi < blocks_per_row; ++bi) {
                        merge_t2(scratch->block_argmax_val[u * blocks_per_row + bi],
                                 scratch->block_argmax_id[u * blocks_per_row + bi]);
                        merge_t2(scratch->block_second_val[u * blocks_per_row + bi],
                                 scratch->block_second_id[u * blocks_per_row + bi]);
                    }
                    scratch->resolved_top1_id[u] = bid1;
                    scratch->resolved_top1_val[u] = bv1;
                    scratch->resolved_top2_val[u] = (bid2 == INT32_MAX) ? kMaskFloorLogit : bv2;
                }
            }
            __syncthreads();
        } else {
            if (tid_x == 0) {
                float bv1 = -INFINITY;
                int32_t bid1 = INT32_MAX;
                float bv2 = -INFINITY;
                int32_t bid2 = INT32_MAX;
                auto merge_t2 = [&](float cv, int32_t cid) {
                    if (cid == INT32_MAX) return;
                    if (is_better_cand(cv, cid, bv1, bid1)) {
                        bv2 = bv1; bid2 = bid1;
                        bv1 = cv;  bid1 = cid;
                    } else if (cid != bid1 && is_better_cand(cv, cid, bv2, bid2)) {
                        bv2 = cv;  bid2 = cid;
                    }
                };
                for (int32_t bi = 0; bi < blocks_per_row; ++bi) {
                    merge_t2(scratch->block_argmax_val[u * blocks_per_row + bi],
                             scratch->block_argmax_id[u * blocks_per_row + bi]);
                    merge_t2(scratch->block_second_val[u * blocks_per_row + bi],
                             scratch->block_second_id[u * blocks_per_row + bi]);
                }
                scratch->resolved_top1_id[u] = bid1;
                scratch->resolved_top1_val[u] = bv1;
                scratch->resolved_top2_val[u] = (bid2 == INT32_MAX) ? kMaskFloorLogit : bv2;
            }
            __syncthreads();
        }
        if (tid_x == 0) {
            const float t1v = scratch->resolved_top1_val[u];
            const float t2v = scratch->resolved_top2_val[u];
            out_res->node_top1_margin[u] =
                (t2v <= kMaskFloorHalfLogit || !isfinite(t2v))
                    ? KIMI_AUTO_MAX_TOP1_MARGIN_LOGIT
                    : fmaxf(0.0f, t1v - t2v);
        }
        __syncthreads();
    }

    // 2) スレッド 0 が 5 状態 Crossword 反復 DFS (最大 32 ノード, 再帰スタック不要) を実行
    if (tid_x != 0) {
        return;
    }

    int32_t* const child_cnt = scratch->dfs_child_cnt;
    for (int32_t u = 0; u < num_nodes; ++u) {
        child_cnt[u] = 0;
    }
    for (int32_t u = 1; u < num_nodes; ++u) {
        const int32_t p = hdr->tree_parent_idx[u];
        if (p >= 0 && p < u) {
            scratch->dfs_child_list[p][child_cnt[p]++] = u;
        }
    }

    auto is_eog = [&](int32_t tid) -> bool {
        for (int32_t i = 0; i < hdr->num_eog_tokens; ++i) {
            if (hdr->eog_token_ids[i] == tid) return true;
        }
        return false;
    };

    // d_logits を破壊せずに CPU 版 `row_u[cand]` と 100% 同一のマスク後ロジットを O(1) 再構築
    auto eval_masked_logit = [&](int32_t u, int32_t cand) -> float {
        float v = d_logits[static_cast<int64_t>(u) * static_cast<int64_t>(vocab_size) + cand];
        if (cand < eff_vocab) {
            const GpuProductNodeState& st_u = scratch->prep.node_states[u];
            if ((guard_flags & KIMI_AUTO_GUARD_UTF8_BIT) != 0u && vocab.vocab_registered != 0u) {
                if (st_u.utf8_state >= 0 && st_u.utf8_state < KIMI_AUTO_UTF8_NUM_STATES) {
                    const uint32_t word =
                        vocab.utf8_valid_bits[static_cast<int64_t>(st_u.utf8_state) * vocab.vocab_words + (cand >> 5)];
                    if (((word >> (cand & 31)) & 1u) == 0u) {
                        v = kMaskFloorLogit;
                    }
                }
            }
            if ((guard_flags & KIMI_AUTO_GUARD_ANTI_ECHO_BIT) != 0u &&
                cand == scratch->prep.anti_echo_ban[u] && v > kMaskFloorHalfLogit) {
                v = kMaskFloorLogit;
            }
            if ((guard_flags & KIMI_AUTO_GUARD_CYCLE_BREAKER_BIT) != 0u && v > kMaskFloorHalfLogit) {
                if (scratch->prep.ban_backtick_leading[u] != 0u && vocab.vocab_registered != 0u) {
                    const uint32_t word = vocab.backtick_bits[cand >> 5];
                    if (((word >> (cand & 31)) & 1u) != 0u) {
                        v = kMaskFloorLogit;
                    }
                }
                const int32_t c_cnt = scratch->prep.cyc_ban_cnt[u];
                for (int32_t i = 0; i < c_cnt && v > kMaskFloorHalfLogit; ++i) {
                    if (cand == scratch->prep.cyc_bans[u][i]) {
                        v = kMaskFloorLogit;
                    }
                }
            }
            const int32_t pda_cnt = scratch->node_pda_ban_cnt[u];
            for (int32_t i = 0; i < pda_cnt && v > kMaskFloorHalfLogit; ++i) {
                if (cand == scratch->node_pda_banned_ids[u][i]) {
                    v = kMaskFloorLogit;
                }
            }
        }
        return v;
    };

    const KimiAutoCrosswordConfig& cfg = hdr->cfg;
    const int32_t protect_prefix = (cfg.protect_first_n_gen_tokens > 0) ? cfg.protect_first_n_gen_tokens : 0;
    const int32_t base_gen_n = (hdr->generated_len > 0) ? hdr->generated_len : 0;

    int32_t* const best_path = scratch->dfs_best_path;
    best_path[0] = 0;
    int32_t best_len = 1;
    int32_t best_strict = 0;
    int32_t best_prose_cw = 0;
    int32_t best_code_cw = 0;
    double  best_neg_gap = 0.0;

    int32_t* const cur_path = scratch->dfs_cur_path;
    int32_t sp = 0;
    scratch->dfs_stack_u[0] = 0;
    scratch->dfs_stack_child_idx[0] = 0;
    scratch->dfs_stack_strict_cnt[0] = 0;
    scratch->dfs_stack_prose_cw[0] = 0;
    scratch->dfs_stack_code_cw[0] = 0;
    scratch->dfs_stack_tot_gap[0] = 0.0;
    cur_path[0] = 0;
    sp = 1;

    while (sp > 0) {
        const int32_t top = sp - 1;
        const int32_t u = scratch->dfs_stack_u[top];
        const int32_t cur_child_idx = scratch->dfs_stack_child_idx[top];
        const int32_t fr_strict_cnt = scratch->dfs_stack_strict_cnt[top];
        const int32_t fr_prose_cw = scratch->dfs_stack_prose_cw[top];
        const int32_t fr_code_cw = scratch->dfs_stack_code_cw[top];
        const double  fr_tot_gap = scratch->dfs_stack_tot_gap[top];

        // 初回訪問時 (cur_child_idx == 0) に最良経路判定を実行 (CPU 再帰 DFS の先頭判定と完全一致)
        if (cur_child_idx == 0) {
            const int32_t cur_len = sp;
            bool better = false;
            if (cur_len != best_len) {
                better = (cur_len > best_len);
            } else if (fr_strict_cnt != best_strict) {
                better = (fr_strict_cnt > best_strict);
            } else if ((-fr_tot_gap) != best_neg_gap) {
                better = ((-fr_tot_gap) > best_neg_gap);
            } else {
                better = (u < best_path[best_len - 1]);
            }
            if (better) {
                for (int32_t i = 0; i < cur_len; ++i) {
                    best_path[i] = cur_path[i];
                }
                best_len = cur_len;
                best_strict = fr_strict_cnt;
                best_prose_cw = fr_prose_cw;
                best_code_cw = fr_code_cw;
                best_neg_gap = -fr_tot_gap;
            }
        }

        if (cur_child_idx >= child_cnt[u]) {
            --sp;
            continue;
        }

        scratch->dfs_stack_child_idx[top] = cur_child_idx + 1;
        const int32_t ch = scratch->dfs_child_list[u][cur_child_idx];
        const int32_t cand = hdr->tree_token_ids[ch];
        const int32_t t1 = scratch->resolved_top1_id[u];
        const float t1_l = scratch->resolved_top1_val[u];
        const GpuProductNodeState& st_u = scratch->prep.node_states[u];

        if (cand == t1) {
            cur_path[sp] = ch;
            scratch->dfs_stack_u[sp] = ch;
            scratch->dfs_stack_child_idx[sp] = 0;
            scratch->dfs_stack_strict_cnt[sp] = fr_strict_cnt + 1;
            scratch->dfs_stack_prose_cw[sp] = fr_prose_cw;
            scratch->dfs_stack_code_cw[sp] = fr_code_cw;
            scratch->dfs_stack_tot_gap[sp] = fr_tot_gap;
            ++sp;
            continue;
        }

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
        if (!cw_active_here) {
            continue;
        }

        if (hdr->has_node_strict_mask != 0u && hdr->node_strict_mask[ch] != 0u) {
            ++out_res->fact_lock_rejects;
            continue;
        }

        const bool prefix_locked = ((base_gen_n + sp) <= protect_prefix);
        const bool utf8_mid_char = (st_u.utf8_state != kUtf8StateGround);
        const bool t1_fact_locked =
            is_eog(t1) || (cfg.protect_digits_and_units != 0 && dev_is_fact_protected(vocab, t1));
        if (prefix_locked || utf8_mid_char || t1_fact_locked || is_eog(cand) ||
            (cfg.protect_digits_and_units != 0 && dev_is_fact_protected(vocab, cand))) {
            ++out_res->fact_lock_rejects;
            continue;
        }

        if (cand < 0 || cand >= vocab_size) {
            continue;
        }
        const float cand_l = eval_masked_logit(u, cand);
        if (cand_l <= kMaskFloorHalfLogit) {
            ++out_res->guard_rejects;
            continue;
        }

        GpuProductNodeState& probe_st = scratch->dfs_probe_state;
        if (!dev_advance_product_state(vocab, st_u, cand, guard_flags, /*strict_guard=*/true, probe_st)) {
            ++out_res->guard_rejects;
            continue;
        }

        const float gap = t1_l - cand_l;
        if (eff_margin > 0.0f && gap > eff_margin) {
            continue;
        }
        if (eff_min_prob > 0.0f) {
            const float prob_ratio = expf(fminf(0.0f, cand_l - t1_l));
            if (prob_ratio < eff_min_prob) {
                continue;
            }
        }

        cur_path[sp] = ch;
        scratch->dfs_stack_u[sp] = ch;
        scratch->dfs_stack_child_idx[sp] = 0;
        scratch->dfs_stack_strict_cnt[sp] = fr_strict_cnt;
        scratch->dfs_stack_prose_cw[sp] = fr_prose_cw + (in_code_syntax ? 0 : 1);
        scratch->dfs_stack_code_cw[sp] = fr_code_cw + (in_code_syntax ? 1 : 0);
        scratch->dfs_stack_tot_gap[sp] = fr_tot_gap + static_cast<double>(fmaxf(0.0f, gap));
        ++sp;
    }

    out_res->num_winner_nodes = best_len;
    for (int32_t i = 0; i < best_len; ++i) {
        out_res->winner_nodes[i] = best_path[i];
    }
    out_res->bonus_token_id = scratch->resolved_top1_id[best_path[best_len - 1]];
    out_res->bonus_top1_margin = out_res->node_top1_margin[best_path[best_len - 1]];
    out_res->strict_accepts = best_strict;
    out_res->crossword_prose_accepts = best_prose_cw;
    out_res->crossword_code_accepts = best_code_cw;
}

// ---- ホスト側 Aho-Corasick ポリシー DFA ビルダー (CPU 版と同一アルゴリズム) ----
struct HostPolicyAcNode {
    std::array<int32_t, kPolicyAlphabetSize> next;
    int32_t fail = 0;
    uint8_t forbidden = 0;

    HostPolicyAcNode() {
        next.fill(-1);
    }
};

class HostPolicyBuilder {
public:
    HostPolicyBuilder() {
        clear();
    }

    void clear() {
        patterns_.clear();
        nodes_.clear();
        nodes_.emplace_back();
    }

    bool empty() const noexcept {
        return patterns_.empty();
    }

    int32_t num_nodes() const noexcept {
        return static_cast<int32_t>(nodes_.size());
    }

    bool add_pattern(const uint8_t* bytes, int32_t len) {
        if (bytes == nullptr || len <= 0 || len > kPolicyMaxPatternBytes) {
            return false;
        }
        if (static_cast<int32_t>(patterns_.size()) >= kPolicyMaxPatterns) {
            return false;
        }
        patterns_.emplace_back(bytes, bytes + len);
        rebuild_now();
        return true;
    }

    void flatten(std::vector<int32_t>& out_next, std::vector<uint8_t>& out_forbidden) const {
        const std::size_t n = nodes_.size();
        out_next.resize(n * static_cast<std::size_t>(kPolicyAlphabetSize));
        out_forbidden.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            std::memcpy(
                out_next.data() + i * static_cast<std::size_t>(kPolicyAlphabetSize),
                nodes_[i].next.data(),
                static_cast<std::size_t>(kPolicyAlphabetSize) * sizeof(int32_t));
            out_forbidden[i] = nodes_[i].forbidden;
        }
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
            nodes_[static_cast<std::size_t>(cur)].forbidden = 1u;
        }
        std::queue<int32_t> q;
        for (int32_t b = 0; b < kPolicyAlphabetSize; ++b) {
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
            if (nodes_[static_cast<std::size_t>(f)].forbidden != 0u) {
                nodes_[static_cast<std::size_t>(u)].forbidden = 1u;
            }
            for (int32_t b = 0; b < kPolicyAlphabetSize; ++b) {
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
    }

    std::vector<std::vector<uint8_t>> patterns_;
    std::vector<HostPolicyAcNode>     nodes_;
};

// 安全解放ヘルパ
template <typename T>
inline void cuda_free_null(T*& ptr) noexcept {
    if (ptr != nullptr) {
        cudaFree(ptr);
        ptr = nullptr;
    }
}

template <typename T>
inline void cuda_free_host_null(T*& ptr) noexcept {
    if (ptr != nullptr) {
        cudaFreeHost(ptr);
        ptr = nullptr;
    }
}

}  // namespace

// ---- ハンドル本体 (全 GPU / Pinned メモリの唯一所有者) ----
struct KimiGpuAutomatonHandle {
    int32_t device_idx = 0;         // 所有 VRAM テーブル・実行カーネルの固定対象 CUDA デバイス番号 [gpu_index]
    int32_t vocab_size = 0;
    int32_t vocab_words = 0;
    int32_t blocks_per_row = KIMI_GPU_AUTO_DEFAULT_BLOCKS_ROW;
    bool    vocab_registered = false;

    // マルチ GPU 環境で TP8 Spine や他 MoE GPU がスレッドローカル CUDA デバイスを変更しても、
    // 必ず自ハンドルの所有 GPU (`device_idx`) へ戻してからメモリ操作・カーネル起動を行う。
    bool activate_device() const noexcept {
        return cudaSetDevice(device_idx) == cudaSuccess;
    }

    // 静的語彙 GPU テーブル
    uint8_t*  d_vocab_bytes = nullptr;
    int32_t*  d_token_offsets = nullptr;
    int8_t*   d_utf8_next_state = nullptr;
    uint32_t* d_utf8_valid_bits = nullptr;
    uint32_t* d_backtick_bits = nullptr;
    uint8_t*  d_token_flags = nullptr;
    int64_t   vocab_tables_bytes = 0;

    // ポリシー DFA (ホスト原本 + GPU フラット表)
    HostPolicyBuilder policy_builder;
    int32_t*  d_policy_next = nullptr;
    uint8_t*  d_policy_forbidden = nullptr;
    int32_t   policy_num_nodes = 0;
    int64_t   policy_dfa_bytes = 0;

    // 1 回の検証呼び出し用 Pinned ホスト / GPU ステージング領域 + スクラッチ
    uint8_t*              h_stage_in = nullptr;
    uint8_t*              d_stage_in = nullptr;
    std::size_t           stage_in_cap_bytes = 0;
    GpuScanScratch*       d_scratch = nullptr;
    KimiAutoVerifyResult* d_stage_out = nullptr;
    KimiAutoVerifyResult* h_stage_out = nullptr;
    int64_t               staging_scratch_bytes = 0;

    ~KimiGpuAutomatonHandle() {
        release_all();
    }

    void release_vocab_tables() noexcept {
        cuda_free_null(d_vocab_bytes);
        cuda_free_null(d_token_offsets);
        cuda_free_null(d_utf8_next_state);
        cuda_free_null(d_utf8_valid_bits);
        cuda_free_null(d_backtick_bits);
        cuda_free_null(d_token_flags);
        vocab_tables_bytes = 0;
        vocab_registered = false;
    }

    void release_policy_tables() noexcept {
        cuda_free_null(d_policy_next);
        cuda_free_null(d_policy_forbidden);
        policy_num_nodes = 0;
        policy_dfa_bytes = 0;
    }

    void release_all() noexcept {
        (void)activate_device();
        release_vocab_tables();
        release_policy_tables();
        cuda_free_host_null(h_stage_in);
        cuda_free_null(d_stage_in);
        stage_in_cap_bytes = 0;
        cuda_free_null(d_scratch);
        cuda_free_null(d_stage_out);
        cuda_free_host_null(h_stage_out);
        staging_scratch_bytes = 0;
    }

    bool ensure_stage_in_capacity(std::size_t required_bytes) {
        if (!activate_device()) {
            return false;
        }
        if (required_bytes <= stage_in_cap_bytes && h_stage_in != nullptr && d_stage_in != nullptr) {
            return true;
        }
        const std::size_t aligned_bytes = (required_bytes + 4095u) & ~static_cast<std::size_t>(4095u);
        uint8_t* new_h = nullptr;
        uint8_t* new_d = nullptr;
        if (cudaMallocHost(&new_h, aligned_bytes) != cudaSuccess) {
            return false;
        }
        if (cudaMalloc(&new_d, aligned_bytes) != cudaSuccess) {
            cudaFreeHost(new_h);
            return false;
        }
        cuda_free_host_null(h_stage_in);
        cuda_free_null(d_stage_in);
        h_stage_in = new_h;
        d_stage_in = new_d;
        stage_in_cap_bytes = aligned_bytes;
        recompute_staging_bytes();
        return true;
    }

    void recompute_staging_bytes() noexcept {
        staging_scratch_bytes =
            static_cast<int64_t>(stage_in_cap_bytes) +
            ((d_scratch != nullptr) ? static_cast<int64_t>(sizeof(GpuScanScratch)) : 0) +
            ((d_stage_out != nullptr) ? static_cast<int64_t>(sizeof(KimiAutoVerifyResult)) : 0);
    }

    bool sync_policy_to_gpu() {
        if (!activate_device()) {
            return false;
        }
        release_policy_tables();
        if (policy_builder.empty()) {
            return true;
        }
        std::vector<int32_t> flat_next;
        std::vector<uint8_t> flat_forb;
        policy_builder.flatten(flat_next, flat_forb);

        const std::size_t next_bytes = flat_next.size() * sizeof(int32_t);
        const std::size_t forb_bytes = flat_forb.size() * sizeof(uint8_t);
        if (cudaMalloc(&d_policy_next, next_bytes) != cudaSuccess) {
            return false;
        }
        if (cudaMalloc(&d_policy_forbidden, forb_bytes) != cudaSuccess) {
            release_policy_tables();
            return false;
        }
        if (cudaMemcpy(d_policy_next, flat_next.data(), next_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_policy_forbidden, flat_forb.data(), forb_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            release_policy_tables();
            return false;
        }
        policy_num_nodes = policy_builder.num_nodes();
        policy_dfa_bytes = static_cast<int64_t>(next_bytes + forb_bytes);
        return true;
    }

    GpuVocabView make_vocab_view() const noexcept {
        GpuVocabView view{};
        view.handle_vocab_size = vocab_size;
        view.vocab_words = vocab_words;
        view.vocab_registered = vocab_registered ? 1u : 0u;
        view.vocab_bytes = d_vocab_bytes;
        view.token_offsets = d_token_offsets;
        view.utf8_next_state = d_utf8_next_state;
        view.utf8_valid_bits = d_utf8_valid_bits;
        view.backtick_bits = d_backtick_bits;
        view.token_flags = d_token_flags;
        view.policy_next = d_policy_next;
        view.policy_forbidden = d_policy_forbidden;
        view.policy_num_nodes = policy_num_nodes;
        view.policy_has_patterns = (!policy_builder.empty() && d_policy_next != nullptr) ? 1u : 0u;
        return view;
    }
};

// ---- 公開 C ABI 実装 ----

extern "C" {

KimiGpuAutomatonHandle* kimi_gpu_auto_create_on_device(
    int32_t vocab_size,
    int32_t blocks_per_row,
    int32_t device_idx) {
    if (vocab_size <= 0) {
        return nullptr;
    }
    int32_t bpr = (blocks_per_row > 0) ? blocks_per_row : KIMI_GPU_AUTO_DEFAULT_BLOCKS_ROW;
    if (bpr > KIMI_GPU_AUTO_MAX_BLOCKS_ROW) {
        bpr = KIMI_GPU_AUTO_MAX_BLOCKS_ROW;
    }

    int32_t target_dev = device_idx;
    if (target_dev < 0) {
        if (cudaGetDevice(&target_dev) != cudaSuccess) {
            target_dev = 0;
        }
    }
    if (cudaSetDevice(target_dev) != cudaSuccess) {
        return nullptr;
    }

    KimiGpuAutomatonHandle* h = new KimiGpuAutomatonHandle();
    h->device_idx = target_dev;
    h->vocab_size = vocab_size;
    h->vocab_words = (vocab_size + 31) / 32;
    h->blocks_per_row = bpr;

    const std::size_t init_stage_bytes =
        sizeof(GpuCallHeader) +
        static_cast<std::size_t>(kInitialPrefixCapTokens + kInitialUserTurnCapTokens) * sizeof(int32_t) +
        64u;
    if (!h->ensure_stage_in_capacity(init_stage_bytes)) {
        delete h;
        return nullptr;
    }
    if (cudaMalloc(&h->d_scratch, sizeof(GpuScanScratch)) != cudaSuccess ||
        cudaMalloc(&h->d_stage_out, sizeof(KimiAutoVerifyResult)) != cudaSuccess ||
        cudaMallocHost(&h->h_stage_out, sizeof(KimiAutoVerifyResult)) != cudaSuccess) {
        delete h;
        return nullptr;
    }
    h->recompute_staging_bytes();
    return h;
}

KimiGpuAutomatonHandle* kimi_gpu_auto_create(int32_t vocab_size, int32_t blocks_per_row) {
    return kimi_gpu_auto_create_on_device(vocab_size, blocks_per_row, -1);
}

void kimi_gpu_auto_destroy(KimiGpuAutomatonHandle* handle) {
    delete handle;
}

int32_t kimi_gpu_auto_set_blocks_per_row(KimiGpuAutomatonHandle* handle, int32_t blocks_per_row) {
    if (handle == nullptr || blocks_per_row <= 0 || blocks_per_row > KIMI_GPU_AUTO_MAX_BLOCKS_ROW) {
        return -1;
    }
    handle->blocks_per_row = blocks_per_row;
    return 0;
}

int32_t kimi_gpu_auto_get_mem_info(
    const KimiGpuAutomatonHandle* handle, KimiGpuAutomatonMemInfo* out_info) {
    if (handle == nullptr || out_info == nullptr) {
        return -1;
    }
    out_info->vocab_tables_bytes = handle->vocab_tables_bytes;
    out_info->policy_dfa_bytes = handle->policy_dfa_bytes;
    out_info->staging_scratch_bytes = handle->staging_scratch_bytes;
    out_info->total_vram_bytes =
        handle->vocab_tables_bytes + handle->policy_dfa_bytes + handle->staging_scratch_bytes;
    return 0;
}

int32_t kimi_gpu_auto_register_vocab_bytes(
    KimiGpuAutomatonHandle* handle,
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

    const std::size_t vsz = static_cast<std::size_t>(vocab_size);
    const std::size_t vwords = static_cast<std::size_t>(handle->vocab_words);

    std::vector<uint8_t> h_flags(vsz, 0u);
    std::vector<int8_t> h_utf8_next(
        static_cast<std::size_t>(KIMI_AUTO_UTF8_NUM_STATES) * vsz, kUtf8StateInvalid);
    std::vector<uint32_t> h_utf8_bits(
        static_cast<std::size_t>(KIMI_AUTO_UTF8_NUM_STATES) * vwords, 0u);
    std::vector<uint32_t> h_bt_bits(vwords, 0u);

    // CPU 版 kimi_auto_register_vocab_bytes() と 1 ビット単位で同一の語彙属性・UTF-8 遷移表を構築
    for (int32_t tid = 0; tid < vocab_size; ++tid) {
        const int32_t beg = token_offsets[tid];
        const int32_t end = token_offsets[tid + 1];
        if (end < beg || end > total_bytes) {
            return -5;
        }
        const int32_t len = end - beg;
        if (len == 0) {
            h_utf8_next[static_cast<std::size_t>(tid)] = kUtf8StateGround;
            continue;
        }
        const uint8_t* ptr = vocab_bytes_concat + beg;
        uint8_t flags = 0u;
        for (int32_t i = 0; i < len; ++i) {
            const uint8_t b = ptr[i];
            if (b != ' ' && b != '\t' && b != '\n' && b != '\r') {
                flags |= kTokFlagNonWs;
            }
            if ((b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z') || b >= 0x80u) {
                flags |= kTokFlagSemantic;
            }
            if (b >= '0' && b <= '9') {
                flags |= (kTokFlagDigit | kTokFlagFactProtected);
            } else if (b == '.' || b == '%' || b == '+' || b == '-' ||
                       b == '=' || b == '/' || b == '*' || b == '$') {
                flags |= kTokFlagFactProtected;
            } else if (b == 0xC2u && i + 1 < len &&
                       (ptr[i + 1] == 0xB0u || ptr[i + 1] == 0xA5u || ptr[i + 1] == 0xA3u)) {
                flags |= kTokFlagFactProtected;
            } else if (b == 0xE2u && i + 2 < len &&
                       ((ptr[i + 1] == 0x84u && (ptr[i + 2] == 0x83u || ptr[i + 2] == 0x89u)) ||
                        (ptr[i + 1] == 0x82u && ptr[i + 2] == 0xACu))) {
                flags |= kTokFlagFactProtected;
            }
        }
        if (ptr[0] == static_cast<uint8_t>('`')) {
            flags |= kTokFlagBacktickLeading;
            h_bt_bits[static_cast<std::size_t>(tid >> 5)] |= (1u << (tid & 31));
        }
        h_flags[static_cast<std::size_t>(tid)] = flags;

        const uint8_t b0 = ptr[0];
        if (b0 <= 0x7Fu || b0 >= 0xC2u) {
            int8_t st = kUtf8StateGround;
            for (int32_t i = 0; i < len && st >= 0; ++i) {
                st = utf8_dfa_step_byte(st, ptr[i]);
            }
            h_utf8_next[static_cast<std::size_t>(tid)] = st;
        } else {
            for (int32_t s0 = 1; s0 < KIMI_AUTO_UTF8_NUM_STATES; ++s0) {
                int8_t st = static_cast<int8_t>(s0);
                for (int32_t i = 0; i < len && st >= 0; ++i) {
                    st = utf8_dfa_step_byte(st, ptr[i]);
                }
                h_utf8_next[static_cast<std::size_t>(s0) * vsz + static_cast<std::size_t>(tid)] = st;
            }
        }
    }

    for (int32_t tid = 0; tid < vocab_size; ++tid) {
        if (h_utf8_next[static_cast<std::size_t>(tid)] != kUtf8StateGround) {
            h_flags[static_cast<std::size_t>(tid)] |= kTokFlagFactProtected;
        }
    }
    if (special_ground_ids != nullptr && num_special_ground_ids > 0) {
        for (int32_t i = 0; i < num_special_ground_ids; ++i) {
            const int32_t sid = special_ground_ids[i];
            if (sid >= 0 && sid < vocab_size) {
                h_utf8_next[static_cast<std::size_t>(sid)] = kUtf8StateGround;
                h_flags[static_cast<std::size_t>(sid)] |= kTokFlagFactProtected;
            }
        }
    }

    // 8 状態すべてについて 1-bit 合法マスクを生成 (special_ground_ids 反映後に実行!)
    for (int32_t s = 0; s < KIMI_AUTO_UTF8_NUM_STATES; ++s) {
        const std::size_t st_off = static_cast<std::size_t>(s) * vsz;
        const std::size_t bw_off = static_cast<std::size_t>(s) * vwords;
        for (int32_t tid = 0; tid < vocab_size; ++tid) {
            if (h_utf8_next[st_off + static_cast<std::size_t>(tid)] >= 0) {
                h_utf8_bits[bw_off + static_cast<std::size_t>(tid >> 5)] |= (1u << (tid & 31));
            }
        }
    }

    if (!handle->activate_device()) {
        return -9;
    }
    handle->release_vocab_tables();

    const std::size_t vb_alloc = (total_bytes > 0) ? static_cast<std::size_t>(total_bytes) : 1u;
    const std::size_t off_bytes = (vsz + 1u) * sizeof(int32_t);
    const std::size_t u8_next_bytes = h_utf8_next.size() * sizeof(int8_t);
    const std::size_t u8_bits_bytes = h_utf8_bits.size() * sizeof(uint32_t);
    const std::size_t bt_bits_bytes = h_bt_bits.size() * sizeof(uint32_t);
    const std::size_t flags_bytes = h_flags.size() * sizeof(uint8_t);

    if (cudaMalloc(&handle->d_vocab_bytes, vb_alloc) != cudaSuccess ||
        cudaMalloc(&handle->d_token_offsets, off_bytes) != cudaSuccess ||
        cudaMalloc(&handle->d_utf8_next_state, u8_next_bytes) != cudaSuccess ||
        cudaMalloc(&handle->d_utf8_valid_bits, u8_bits_bytes) != cudaSuccess ||
        cudaMalloc(&handle->d_backtick_bits, bt_bits_bytes) != cudaSuccess ||
        cudaMalloc(&handle->d_token_flags, flags_bytes) != cudaSuccess) {
        if (!handle->activate_device()) {
        return -9;
    }
    handle->release_vocab_tables();
        return -10;
    }

    if ((total_bytes > 0 &&
         cudaMemcpy(handle->d_vocab_bytes, vocab_bytes_concat, static_cast<std::size_t>(total_bytes),
                    cudaMemcpyHostToDevice) != cudaSuccess) ||
        cudaMemcpy(handle->d_token_offsets, token_offsets, off_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(handle->d_utf8_next_state, h_utf8_next.data(), u8_next_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(handle->d_utf8_valid_bits, h_utf8_bits.data(), u8_bits_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(handle->d_backtick_bits, h_bt_bits.data(), bt_bits_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(handle->d_token_flags, h_flags.data(), flags_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        if (!handle->activate_device()) {
        return -9;
    }
    handle->release_vocab_tables();
        return -11;
    }

    handle->vocab_tables_bytes = static_cast<int64_t>(
        vb_alloc + off_bytes + u8_next_bytes + u8_bits_bytes + bt_bits_bytes + flags_bytes);
    handle->vocab_registered = true;
    return 0;
}

void kimi_gpu_auto_policy_clear(KimiGpuAutomatonHandle* handle) {
    if (handle == nullptr) {
        return;
    }
    (void)handle->activate_device();
    handle->policy_builder.clear();
    handle->release_policy_tables();
}

int32_t kimi_gpu_auto_policy_add_pattern(
    KimiGpuAutomatonHandle* handle,
    const uint8_t* pattern_bytes,
    int32_t pattern_len) {
    if (handle == nullptr) {
        return -1;
    }
    if (!handle->policy_builder.add_pattern(pattern_bytes, pattern_len)) {
        return -2;
    }
    if (!handle->sync_policy_to_gpu()) {
        return -3;
    }
    return 0;
}

int32_t kimi_gpu_auto_guard_and_verify_tree(
    KimiGpuAutomatonHandle* handle,
    const float* d_logits,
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
    void* cuda_stream,
    KimiAutoVerifyResult* out_result) {
    if (handle == nullptr || d_logits == nullptr || tree_token_ids == nullptr ||
        tree_parent_idx == nullptr || out_result == nullptr ||
        num_nodes <= 0 || num_nodes > KIMI_AUTO_MAX_TREE_NODES || vocab_size <= 0) {
        return -1;
    }
    // マルチ GPU TP8 実行直後はスレッドローカル CUDA デバイスが他ランクになっている場合があるため、
    // 必ず d_logits / 語彙テーブルと同一 GPU (`handle->device_idx`) へ明示切替してから投入する。
    if (!handle->activate_device()) {
        return -7;
    }
    const auto t0 = std::chrono::steady_clock::now();

    KimiAutoCrosswordConfig cfg{};
    if (cfg_in != nullptr) {
        cfg = *cfg_in;
    } else {
        cfg.guard_flags = KIMI_AUTO_GUARD_UTF8_BIT |
                          KIMI_AUTO_GUARD_ANTI_ECHO_BIT |
                          KIMI_AUTO_GUARD_CYCLE_BREAKER_BIT |
                          KIMI_AUTO_GUARD_SYNTAX_PDA_BIT |
                          KIMI_AUTO_GUARD_POLICY_DFA_BIT;
        cfg.anti_echo_min_match_tokens = 6;
        cfg.cycle_max_period_tokens = 16;
        cfg.top_k_guard_scan = KIMI_AUTO_DEFAULT_TOP_K_GUARD_SCAN;
        cfg.prose_margin = 0.0f;
        cfg.prose_min_prob_ratio = 0.0f;
        cfg.code_margin = 0.0f;
        cfg.code_min_prob_ratio = 0.0f;
        cfg.protect_first_n_gen_tokens = 0;
        cfg.protect_digits_and_units = 1;
    }

    const int32_t eff_vocab = std::min(vocab_size, handle->vocab_size);
    const int32_t eff_top_k = (cfg.top_k_guard_scan > 0)
                                  ? std::min(cfg.top_k_guard_scan, eff_vocab)
                                  : std::min(KIMI_AUTO_DEFAULT_TOP_K_GUARD_SCAN, eff_vocab);
    if (eff_top_k > KIMI_GPU_AUTO_MAX_TOP_K_SCAN) {
        return -2;
    }

    const int32_t safe_gen_len =
        (generated_prefix_tokens != nullptr && generated_len > 0) ? generated_len : 0;
    const int32_t safe_user_len =
        (user_turn_tokens != nullptr && user_turn_len > 0) ? user_turn_len : 0;
    const int32_t safe_eog_len =
        (eog_token_ids != nullptr && num_eog_tokens > 0)
            ? std::min(num_eog_tokens, kMaxEogTokensSupported)
            : 0;

    // 1 回の H2D 転送にヘッダ + 可変長トークン列をパッキング (PCIe 起動回数を 1 回に集約)
    const std::size_t hdr_bytes = (sizeof(GpuCallHeader) + 15u) & ~static_cast<std::size_t>(15u);
    const std::size_t gen_bytes = static_cast<std::size_t>(safe_gen_len) * sizeof(int32_t);
    const std::size_t user_bytes = static_cast<std::size_t>(safe_user_len) * sizeof(int32_t);
    const std::size_t total_h2d_bytes = hdr_bytes + gen_bytes + user_bytes;

    if (!handle->ensure_stage_in_capacity(total_h2d_bytes)) {
        return -3;
    }

    GpuCallHeader* h_hdr = reinterpret_cast<GpuCallHeader*>(handle->h_stage_in);
    std::memset(h_hdr, 0, sizeof(GpuCallHeader));
    h_hdr->num_nodes = num_nodes;
    h_hdr->vocab_size = vocab_size;
    h_hdr->eff_vocab = eff_vocab;
    h_hdr->eff_top_k = eff_top_k;
    h_hdr->generated_len = safe_gen_len;
    h_hdr->user_turn_len = safe_user_len;
    h_hdr->num_eog_tokens = safe_eog_len;
    h_hdr->blocks_per_row = handle->blocks_per_row;
    h_hdr->has_node_strict_mask = (node_strict_mask != nullptr) ? 1u : 0u;
    h_hdr->cfg = cfg;
    std::memcpy(h_hdr->tree_token_ids, tree_token_ids, static_cast<std::size_t>(num_nodes) * sizeof(int32_t));
    std::memcpy(h_hdr->tree_parent_idx, tree_parent_idx, static_cast<std::size_t>(num_nodes) * sizeof(int32_t));
    if (node_strict_mask != nullptr) {
        std::memcpy(h_hdr->node_strict_mask, node_strict_mask, static_cast<std::size_t>(num_nodes) * sizeof(uint8_t));
    }
    if (safe_eog_len > 0) {
        std::memcpy(h_hdr->eog_token_ids, eog_token_ids, static_cast<std::size_t>(safe_eog_len) * sizeof(int32_t));
    }
    if (safe_gen_len > 0) {
        std::memcpy(handle->h_stage_in + hdr_bytes, generated_prefix_tokens, gen_bytes);
    }
    if (safe_user_len > 0) {
        std::memcpy(handle->h_stage_in + hdr_bytes + gen_bytes, user_turn_tokens, user_bytes);
    }

    const cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    if (cudaMemcpyAsync(handle->d_stage_in, handle->h_stage_in, total_h2d_bytes,
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return -4;
    }

    const GpuCallHeader* d_hdr = reinterpret_cast<const GpuCallHeader*>(handle->d_stage_in);
    const int32_t* d_gen_prefix = reinterpret_cast<const int32_t*>(handle->d_stage_in + hdr_bytes);
    const int32_t* d_user_turn = reinterpret_cast<const int32_t*>(handle->d_stage_in + hdr_bytes + gen_bytes);
    const GpuVocabView vocab_view = handle->make_vocab_view();

    // Stage 0 -> Stage 1 -> Stage 2 を同一ストリーム上で順次実行 (ストリーム内順序保証により同期漏れゼロ)
    // 各カーネル投入直後に cudaGetLastError() を検査し、無音起動失敗によるゼロ構造体返却を絶対に防ぐ。
    gpu_auto_prep_nodes_kernel<<<1, kPrepBlockThreads, 0, stream>>>(
        vocab_view, d_hdr, d_gen_prefix, d_user_turn, handle->d_scratch, handle->d_stage_out);
    cudaError_t launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) {
        std::fprintf(stderr, "[GPU-AUTO][ERR] Stage0 prep launch failed on dev=%d: %s\n",
                     handle->device_idx, cudaGetErrorString(launch_err));
        return -10;
    }

    const int32_t scan_blocks = num_nodes * handle->blocks_per_row;
    gpu_auto_scan_logits_kernel<<<scan_blocks, kScanBlockThreads, 0, stream>>>(
        vocab_view, d_logits, d_hdr, handle->d_scratch, handle->d_stage_out);
    launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) {
        std::fprintf(stderr, "[GPU-AUTO][ERR] Stage1 scan launch failed on dev=%d (blocks=%d): %s\n",
                     handle->device_idx, scan_blocks, cudaGetErrorString(launch_err));
        return -11;
    }

    gpu_auto_verify_dfs_kernel<<<1, kVerifyBlockThreads, 0, stream>>>(
        vocab_view, d_logits, d_hdr, handle->d_scratch, handle->d_stage_out);
    launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) {
        std::fprintf(stderr, "[GPU-AUTO][ERR] Stage2 verify launch failed on dev=%d: %s\n",
                     handle->device_idx, cudaGetErrorString(launch_err));
        return -12;
    }

    // 結果構造体 (~184 B) のみ D2H 転送 (ロジット 10.24 MiB は一切 D2H しない)
    if (cudaMemcpyAsync(handle->h_stage_out, handle->d_stage_out, sizeof(KimiAutoVerifyResult),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        return -5;
    }
    const cudaError_t sync_err = cudaStreamSynchronize(stream);
    if (sync_err != cudaSuccess) {
        std::fprintf(stderr, "[GPU-AUTO][ERR] cudaStreamSynchronize failed on dev=%d: %s\n",
                     handle->device_idx, cudaGetErrorString(sync_err));
        return -6;
    }
    if (handle->h_stage_out->num_winner_nodes <= 0 || handle->h_stage_out->num_winner_nodes > num_nodes) {
        std::fprintf(stderr, "[GPU-AUTO][ERR] Invalid num_winner_nodes=%d (num_nodes=%d, dev=%d, d_logits=%p, stream=%p)\n",
                     handle->h_stage_out->num_winner_nodes, num_nodes, handle->device_idx,
                     static_cast<const void*>(d_logits), cuda_stream);
        return -13;
    }

    *out_result = *handle->h_stage_out;
    const double total_ms = elapsed_ms(t0, std::chrono::steady_clock::now());
    out_result->verify_ms = total_ms;
    out_result->guard_stats.mask_ms = total_ms;
    return 0;
}

}  // extern "C"
