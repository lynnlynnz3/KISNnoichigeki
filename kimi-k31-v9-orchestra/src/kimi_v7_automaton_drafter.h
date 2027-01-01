// SPDX-License-Identifier: MIT
// KISNnoichigeki V7.5 — C++ Product Automaton Drafter & Logit Guard (C ABI Header)
//
// 責務 (Responsibility):
//   - Kimi-K3.1-Pro (語彙数 163,840) 専用の「オートマトンに乗るドラフター」および
//     「直積ガードオートマトン (Product Guard Automaton)」の安定 C ABI を定義する。
//   - 以下の 6 種の有限/プッシュダウンオートマトンを 1 つの CPU 常駐エンジン (GPU VRAM 0 B,
//     L2 キャッシュ競合 0 B, ラウンドあたり < 0.5 ms) へ統合する:
//       1. Static + Online Hippocampus Kimi-WFSA (1..6-gram 重み付き文脈オートマトン / バイナリ永続化)
//       2. Dynamic Context-SAM (O(N) Blumer Suffix Automaton / 任意長接尾辞一致・自己重複防止)
//       3. UTF-8 8 状態 RFC-3629 厳密 DFA (文字化け U+FFFD 0% 保証)
//       4. Anti-Echo 質問オウム返し防止 DFA (最新ユーザー質問の先頭丸コピー遷移を遮断)
//       5. Periodic Cycle-Breaker 周期ループ遮断 DFA (周期 1..16 の連続暴走を検出・遮断)
//       6. Code-Fence Syntax PDA (``` コードブロック内の ()/[]/{}・単一行文字列クォート整合)
//          + Aho-Corasick Policy DFA (任意バイト列の禁止語・ポリシー遷移を構造遮断)
//   - 既存 DSpark のニューラル木・pos+1 確率分布を受け取り、直積オートマトン上で
//     検証可能な T <= 32 ノード木 (KisnTreeVerifyPlan 互換配列) を `< 0.5 ms` で構築する。
//
// ここでは扱わないこと (Out of Scope):
//   - GPU 推論・DSpark バックボーン実行 (kimi_v7_dspark_bridge.py が担当)。
//   - トークナイザ本体ファイル (tiktoken.model) のパース (Python 側から語彙バイト列を 1 回登録)。
//
// 所有権とスレッド安全性 (Ownership & Thread Safety):
//   - `KimiAutomatonHandle*` は `kimi_auto_create()` が所有権付きで生成し、
//     `kimi_auto_destroy()` で必ず解放する。
//   - 同一ハンドルへの操作は呼び出し側で直列化する (KimiNozoEngine.lock 配下での利用を前提)。
//   - C ABI に渡される入力ポインタは呼び出し中のみ借用し、関数終了後に保持しない。

#ifndef KIMI_V7_AUTOMATON_DRAFTER_H_
#define KIMI_V7_AUTOMATON_DRAFTER_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- ABI / 構造上限の定数 (単位付き) ----
#define KIMI_AUTO_ABI_VERSION                1
#define KIMI_AUTO_MAX_TREE_NODES             32   // 生成可能な投機木の最大ノード数 [nodes]
#define KIMI_AUTO_WFSA_MAX_ORDER_TOKENS      6    // Static/Hippocampus WFSA の最大文脈長 [tokens]
#define KIMI_AUTO_UTF8_NUM_STATES            8    // RFC-3629 UTF-8 DFA 状態数 [states]
#define KIMI_AUTO_DEFAULT_TOP_K_GUARD_SCAN   64   // 検証ロジット側 PDA/Policy 遅延検査の上位件数 [tokens]

// ---- ガード有効化ビットフラグ ----
#define KIMI_AUTO_GUARD_UTF8_BIT             (1u << 0)  // RFC-3629 8 状態 UTF-8 遷移保証
#define KIMI_AUTO_GUARD_ANTI_ECHO_BIT        (1u << 1)  // 最新ユーザー質問の先頭丸コピー遮断
#define KIMI_AUTO_GUARD_CYCLE_BREAKER_BIT    (1u << 2)  // 周期 1..16 の連続反復ループ遮断
#define KIMI_AUTO_GUARD_SYNTAX_PDA_BIT       (1u << 3)  // ``` コードブロック内の括弧・単一行クォート整合
#define KIMI_AUTO_GUARD_POLICY_DFA_BIT       (1u << 4)  // Aho-Corasick 禁止バイト列遷移の遮断

// ---- ノード由来タグ (診断・検証ポリシー切替用) ----
#define KIMI_AUTO_NODE_SRC_ANCHOR            0  // ルート (直近確定アンカー)
#define KIMI_AUTO_NODE_SRC_DSPARK            1  // DSpark ニューラル候補のみ
#define KIMI_AUTO_NODE_SRC_SAM               2  // Dynamic Context-SAM 延長
#define KIMI_AUTO_NODE_SRC_WFSA              3  // Static/Hippocampus Kimi-WFSA 延長
#define KIMI_AUTO_NODE_SRC_CONSENSUS         4  // DSpark と WFSA/SAM が一致した高確信合意ノード

// ---- ツリー融合モード ----
#define KIMI_AUTO_MODE_PURE_AUTOMATON        0  // DSpark を使わず WFSA + SAM のみで木を生成
#define KIMI_AUTO_MODE_HYBRID_DSPARK_GUIDED  1  // DSpark 木 + pos+1 確率で WFSA/SAM を誘導融合

typedef struct KimiAutomatonHandle KimiAutomatonHandle;

// 投機ツリー生成の調整パラメータ (すべて明示指定・単位付き)
typedef struct KimiAutoTreeConfig {
    int32_t tree_budget_nodes;            // 目標ノード総数 (anchor 含む, 2..KIMI_AUTO_MAX_TREE_NODES) [nodes]
    int32_t mode;                         // KIMI_AUTO_MODE_*
    uint32_t guard_flags;                 // KIMI_AUTO_GUARD_* のビット和 (ドラフト枝刈り用)
    int32_t sam_direct_min_match_tokens;  // ルート直下 SAM 直接採用の最小一致接尾辞長 [tokens] (0=無効)
    int32_t sam_direct_min_draft_tokens;  // ルート直下 SAM 直接採用の最小継続長 [tokens]
    int32_t sam_leaf_min_match_tokens;    // 葉延長 SAM の最小一致接尾辞長 [tokens]
    int32_t wfsa_min_order_tokens;        // WFSA 展開を許可する最小文脈一致長 [tokens] (推奨 2)
    int32_t max_branch_width;             // 1 ノードからオートマトンが展開する最大子数 [branches]
    int32_t max_depth_nodes;              // ツリー最大深さ (anchor=0 からの距離) [steps]
    int32_t min_dspark_keep_nodes;        // ハイブリッド時に優先保持する DSpark 上位ノード数 [nodes]
    int32_t anti_echo_min_match_tokens;   // 反おうむ返し発火の最小連続一致トークン数 [tokens] (推奨 6)
    int32_t cycle_max_period_tokens;      // 周期ループ検出の最大周期 [tokens] (1..16, 推奨 16)
    float   wfsa_score_weight;            // WFSA 対数確率のスコア係数 (推奨 1.0f)
    float   sam_score_bonus;              // SAM 一致エッジへのスコア加算 (推奨 0.35f)
    float   consensus_score_bonus;        // DSpark ∩ (WFSA/SAM) 合意時の優先度ボーナス (推奨 0.75f)
} KimiAutoTreeConfig;

// 生成された投機ツリーと診断統計 (出力バッファは呼び出し側が確保)
typedef struct KimiAutoTreeResult {
    int32_t num_nodes;                                      // 生成ノード数 (1..tree_budget_nodes)
    int32_t token_ids[KIMI_AUTO_MAX_TREE_NODES];            // 各ノードの Kimi token ID
    int32_t parent_idx[KIMI_AUTO_MAX_TREE_NODES];           // 親ノード添字 (-1 for root 0, 常に parent < idx)
    int32_t depths[KIMI_AUTO_MAX_TREE_NODES];               // 各ノードの深さ (root=0)
    uint8_t node_source[KIMI_AUTO_MAX_TREE_NODES];          // KIMI_AUTO_NODE_SRC_*
    uint8_t node_strict_mask[KIMI_AUTO_MAX_TREE_NODES];     // 1=厳密 Top-1 のみ許可 (Crossword 緩和禁止)
    float   node_scores[KIMI_AUTO_MAX_TREE_NODES];          // 優先度スコア (診断用)
    int32_t dspark_nodes_kept;                              // 採用された DSpark ノード数
    int32_t sam_nodes_added;                                // 採用された SAM ノード数
    int32_t wfsa_nodes_added;                               // 採用された WFSA ノード数
    int32_t consensus_nodes;                                // DSpark とオートマトンが一致したノード数
    int32_t guard_pruned_candidates;                        // 直積ガード DFA で枝刈りされた候補数
    int32_t used_direct_sam;                                // 1=ルート直下 SAM 直接鎖を採用
    double  build_ms;                                       // C++ 側ツリー生成所要時間 [ms]
} KimiAutoTreeResult;

// 検証時ロジットガードの診断統計
typedef struct KimiAutoGuardStats {
    int32_t utf8_masked_nodes;         // UTF-8 継続状態 (state != 0) または ground マスク適用ノード数
    int32_t anti_echo_banned_tokens;   // 反おうむ返し DFA によりマスクされたトークン数
    int32_t cycle_banned_tokens;       // 周期ループ遮断 DFA によりマスクされたトークン数
    int32_t syntax_pda_banned_tokens;  // 括弧/クォート PDA によりマスクされたトークン数
    int32_t policy_dfa_banned_tokens;  // ポリシー DFA によりマスクされたトークン数
    double  mask_ms;                   // ロジットマスク所要時間 [ms]
} KimiAutoGuardStats;

// WFSA の容量・統計情報
typedef struct KimiAutoWfsaStats {
    int32_t vocab_size;
    int32_t max_order_tokens;
    int64_t num_states;
    int64_t num_transitions;
    int64_t total_observed_tokens;
    int64_t estimated_ram_bytes;
} KimiAutoWfsaStats;

// ---- ライフサイクル API ----

// 新規オートマトンハンドルを生成する。失敗時は NULL。
KimiAutomatonHandle* kimi_auto_create(int32_t vocab_size, int32_t wfsa_max_order_tokens);

// ハンドルおよび全内部テーブルを解放する (NULL 安全)。
void kimi_auto_destroy(KimiAutomatonHandle* handle);

// ---- 語彙・ガード設定 API (起動時 1 回登録) ----

// 全語彙のバイト列を一括登録し、UTF-8 8 状態 DFA 遷移表および語彙分類属性を事前構築する。
//   - vocab_bytes_concat: 全トークンの生バイト列を連結した配列 [total_bytes]
//   - token_offsets:      長さ vocab_size + 1。token t のバイト列は [offsets[t], offsets[t+1])
//   - special_ground_ids: UTF-8 ground 状態 (0) のみで合法とする特殊/EOG トークン ID 配列
// 戻り値: 0=成功, 負値=引数不正。
int32_t kimi_auto_register_vocab_bytes(
    KimiAutomatonHandle* handle,
    const uint8_t* vocab_bytes_concat,
    int64_t total_bytes,
    const int32_t* token_offsets,
    int32_t vocab_size,
    const int32_t* special_ground_ids,
    int32_t num_special_ground_ids);

// ポリシー禁止バイト列パターンをすべてクリアする。
void kimi_auto_policy_clear(KimiAutomatonHandle* handle);

// Aho-Corasick ポリシー DFA に禁止バイト列パターンを 1 件追加する (utf-8 文字列または任意バイト列)。
// 追加完了後に自動で遷移表 (failure link) を再構築する。戻り値: 0=成功, 負値=不正。
int32_t kimi_auto_policy_add_pattern(
    KimiAutomatonHandle* handle,
    const uint8_t* pattern_bytes,
    int32_t pattern_len);

// ---- Static + Online Hippocampus Kimi-WFSA API ----

// WFSA の遷移表を空に初期化する。
void kimi_auto_wfsa_clear(KimiAutomatonHandle* handle);

// トークン列を Kimi-WFSA へ学習 (加算) する。
//   - コーパス蒸留時 (weight_increment >= 1) にも、本番オンライン海馬追記 (weight_increment = 1) にも使用。
//   - token_id < 0 は文書/ターン境界センチネルとして扱い、境界を跨ぐ遷移は学習しない。
// 戻り値: 更新された遷移数 (負値はエラー)。
int64_t kimi_auto_wfsa_observe_tokens(
    KimiAutomatonHandle* handle,
    const int32_t* token_ids,
    int32_t num_tokens,
    uint32_t weight_increment);

// WFSA を独自バイナリ形式 (.kwfsa) へ原子保存可能な形で書き出す。戻り値: 0=成功, 負値=失敗。
int32_t kimi_auto_wfsa_save_file(KimiAutomatonHandle* handle, const char* file_path);

// .kwfsa バイナリファイルを読み込む (merge != 0 なら既存 WFSA へ合算、0 なら置換)。戻り値: 0=成功, 負値=失敗。
int32_t kimi_auto_wfsa_load_file(KimiAutomatonHandle* handle, const char* file_path, int32_t merge);

// WFSA 統計情報を取得する。戻り値: 0=成功, 負値=失敗。
int32_t kimi_auto_wfsa_get_stats(const KimiAutomatonHandle* handle, KimiAutoWfsaStats* out_stats);

// ---- 投機ツリー生成 API (直積オートマトン + DSpark 融合) ----

// 既定の推奨 KimiAutoTreeConfig を初期化する。
void kimi_auto_default_tree_config(KimiAutoTreeConfig* out_cfg);

// Static Kimi-WFSA + Dynamic Context-SAM + 任意 DSpark 木/pos+1 確率を直積ガード DFA 上で融合し、
// 検証用投機ツリーを構築する。
//   - context_tokens[0..context_len-1]: 確定済み会話全体 + 末尾に現在 anchor_token_id
//   - session_memory_tokens:            任意の過去セッション履歴 (NULL 可、SAM のみ参照)
//   - user_turn_tokens:                 最新ユーザー質問テキストのトークン列 (Anti-Echo 用、NULL 可)
//   - generated_len:                    現在ターンで生成済みのトークン数 (anchor を含まない prefix 長)
//   - stop_token_ids:                   EOG 停止トークン ID 配列 (葉の延長打ち切り用、NULL 可)
//   - dspark_*:                         DSpark 由来ツリー情報 (PURE_AUTOMATON 時は NULL / 0 可)
//   - dspark_root_top_ids / probs:      DSpark pos+1 上位候補 (WFSA 分岐のニューラル誘導用、NULL / 0 可)
// 戻り値: 0=成功, 負値=引数不正。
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
    const KimiAutoTreeConfig* cfg,
    KimiAutoTreeResult* out_result);

// ---- 検証時ロジット直積ガード API ----

// Target Kimi のツリー検証ロジット `logits_in_out[num_nodes * vocab_size]` (row-major float32) に対し、
// 直積ガードオートマトン (UTF-8 / Anti-Echo / Cycle-Breaker / Syntax-PDA / Policy-DFA) を
// インプレースで適用する (-1e9f マスク)。
//   - generated_prefix_tokens[0..generated_len-1]: 現ターンで既に確定済みの生成トークン列 (anchor より前)
//   - user_turn_tokens[0..user_turn_len-1]:        最新ユーザー質問のトークン列 (Anti-Echo 用、NULL 可)
//   - tree_token_ids / tree_parent_idx:            検証ツリーのノード列 (長さ num_nodes)
//   - top_k_guard_scan:                            PDA/Policy 遅延検査対象の上位ロジット件数 (0 で既定 64)
// 安全不変条件:
//   - どのノードでも全語彙がマスクされる事態は絶対に起こらない (合法候補が Top-K に無い場合は
//     UTF-8 のみの安全なフォールバックを維持する)。
// 戻り値: 0=成功, 負値=引数不正。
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
    KimiAutoGuardStats* out_stats);

// 状態依存 Crossword 検証の設定 (直積オートマトンの状態 S_u ごとに緩和しきい値を自動切替)
typedef struct KimiAutoCrosswordConfig {
    uint32_t guard_flags;                  // KIMI_AUTO_GUARD_* のビット和
    int32_t  anti_echo_min_match_tokens;   // 反おうむ返し発火の最小連続一致長 [tokens] (推奨 6)
    int32_t  cycle_max_period_tokens;      // 周期ループ遮断の最大周期 [tokens] (推奨 16)
    int32_t  top_k_guard_scan;             // PDA/Policy 遅延検査件数 [tokens] (0 で既定 64)
    float    prose_margin;                 // 通常会話 (PROSE_BODY) の許容ロジット差 (0.0=Strict)
    float    prose_min_prob_ratio;         // 通常会話の最小確率比 p(cand)/p(top1) (0.0=Strict)
    float    code_margin;                  // コードブロック内 (CODE_FENCE) の許容ロジット差 (0.0=コード内 Strict)
    float    code_min_prob_ratio;          // コードブロック内の最小確率比
    int32_t  protect_first_n_gen_tokens;   // 応答冒頭 N トークンは PREFIX_ANCHOR として常に Strict [tokens]
    int32_t  protect_digits_and_units;     // 1=数字/単位/数式/通貨/UTF-8継続を FACT_LOCK 保護
} KimiAutoCrosswordConfig;

// 直積ガード＋状態依存 Crossword 検証の結果構造体
#define KIMI_AUTO_MAX_TOP1_MARGIN_LOGIT  1.0e6f  // 合法候補が 1 件のみのときの Top-1 マージン上限 [logits]

typedef struct KimiAutoVerifyResult {
    int32_t num_winner_nodes;                                // 採択経路ノード数 (1..num_nodes; 0 は常に anchor)
    int32_t winner_nodes[KIMI_AUTO_MAX_TREE_NODES];          // 採択されたノード添字列
    int32_t bonus_token_id;                                  // 採択末尾ノードでの厳密次トークン ID
    int32_t strict_accepts;                                  // 厳密 Top-1 一致による採択数 [tokens]
    int32_t crossword_prose_accepts;                         // PROSE_BODY 状態での Crossword 緩和採択数 [tokens]
    int32_t crossword_code_accepts;                          // CODE_FENCE 状態での Crossword 緩和採択数 [tokens]
    int32_t fact_lock_rejects;                               // FACT_LOCK / PREFIX_ANCHOR / EOG 保護による緩和拒否数
    int32_t guard_rejects;                                   // 構文 PDA / Policy / ガード違反による緩和拒否数
    KimiAutoGuardStats guard_stats;                          // ロジットガード統計
    double  verify_ms;                                       // ガード＋Crossword DFS 合計所要時間 [ms]
    float   node_top1_margin[KIMI_AUTO_MAX_TREE_NODES];      // 各ノード u の (top1_logit - top2_logit) [logits]
    float   bonus_top1_margin;                               // 採択末尾ノードの (top1_logit - top2_logit) [logits]
} KimiAutoVerifyResult;

// 既定の安全 KimiAutoCrosswordConfig を初期化する (既定は 100% Strict)。
void kimi_auto_default_crossword_config(KimiAutoCrosswordConfig* out_cfg);

// 検証ロジット `logits_in_out[num_nodes * vocab_size]` へ直積ガードを適用した上で、
// 直積オートマトン状態 (PROSE_BODY / CODE_FENCE / FACT_LOCK / PREFIX_ANCHOR) に連動した
// Crossword 最長経路探索を C++ 単一呼び出しで完結させる。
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
    const KimiAutoCrosswordConfig* cfg,
    KimiAutoVerifyResult* out_result);

// 現在生成プレフィックスの直積オートマトン状態スナップショット
// (常時状態依存ルーティング: CODE_SYNTAX で厳密 Top-8 / PROSE で高速プール切替に使用)
typedef struct KimiAutoPrefixState {
    uint8_t in_code_fence;   // 1 = ``` コードブロック内
    uint8_t quote_mode;      // 0=Normal, 1=LineComment(#), 2=', 3=", 4=''', 5="""
    uint8_t in_code_syntax;  // 1 = in_code_fence && quote_mode in {0, 2, 3} (実行コード構文)
    uint8_t in_code_prose;   // 1 = in_code_fence && quote_mode in {1, 4, 5} (コメント/docstring)
    uint8_t bracket_depth;   // 現在の未閉括弧スタック深さ [levels]
    int8_t  utf8_state;      // 0=ground, 1..7=UTF-8 マルチバイト継続中
    uint8_t _pad[2];
} KimiAutoPrefixState;

// 生成済みトークン列 + 現在の anchor_token_id から直積オートマトン状態 S を O(L) (< 10 us) で照会する。
int32_t kimi_auto_query_prefix_state(
    KimiAutomatonHandle* handle,
    const int32_t* generated_prefix_tokens,
    int32_t generated_len,
    int32_t anchor_token_id,
    KimiAutoPrefixState* out_state);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // KIMI_V7_AUTOMATON_DRAFTER_H_
