// SPDX-License-Identifier: MIT
// KISNnoichigeki V7 — CUDA GPU Product Automaton Logit Guard & Crossword Verifier (C ABI Header)
//
// 責務 (Responsibility):
//   - Target Kimi のツリー検証ロジット `d_logits[num_nodes, vocab_size]` (GPU VRAM 常駐 float32) に対し、
//     ロジット本体を CPU へ一切 D2H 転送せず (ロジット D2H = 0 B)、GPU 上で直積ガードオートマトン
//     (UTF-8 8 状態 DFA / Anti-Echo / Periodic Cycle-Breaker / Code-Fence Syntax-PDA /
//      Aho-Corasick Policy-DFA) と 5 状態 Crossword 最長経路探索を完結させる C ABI を定義する。
//   - ホストへ返却するのは確定結果 `KimiAutoVerifyResult` (約 184 B) のみとし、汎用 PC における
//     ホスト CPU 高負荷および PCIe D2H 帯域によるテールレイテンシ劣化を解消できるかを実機検証する。
//   - ABI 互換性のため、`KimiAutoCrosswordConfig` / `KimiAutoGuardStats` / `KimiAutoVerifyResult` は
//     CPU 版 `kimi_v7_automaton_drafter.h` の構造体をそのまま共用する。
//
// ここでは扱わないこと (Out of Scope):
//   - ドラフトツリー構築 (WFSA / Dynamic Context-SAM による木生成は CPU 版が担当)。
//   - `d_logits` のインプレース書き換え (本 GPU 実装は `const float* d_logits` 読み取り専用で、
//     元ロジット配列を破壊せず論理マスク値で等価評価する)。
//   - トークナイザファイル (tiktoken.model) のパース (呼び出し側が語彙バイト列を 1 回登録)。
//
// 所有権と同期 (Ownership & Synchronization):
//   - `KimiGpuAutomatonHandle*` は `kimi_gpu_auto_create()` が所有権付きで生成し、
//     `kimi_gpu_auto_destroy()` で GPU/Pinned バッファを必ず解放する。
//   - 同一ハンドルへの並列呼び出しは禁止 (呼び出し側で直列化すること)。
//   - `kimi_gpu_auto_guard_and_verify_tree()` は指定 `cuda_stream` 上で全カーネルを実行し、
//     結果 `KimiAutoVerifyResult` の D2H コピー完了まで同ストリームを同期してから返却する。
//     入力ホストポインタおよび `d_logits` は関数呼び出し中のみ借用する。

#ifndef KIMI_V7_GPU_AUTOMATON_H_
#define KIMI_V7_GPU_AUTOMATON_H_

#include <stdint.h>
#include "kimi_v7_automaton_drafter.h"

#ifdef __cplusplus
extern "C" {
#endif

// ---- GPU 直積オートマトン固有定数 (単位付き) ----
#define KIMI_GPU_AUTO_ABI_VERSION          1
#define KIMI_GPU_AUTO_MAX_TOP_K_SCAN       128  // GPU Top-K 遅延 PDA/Policy 検査の上限件数 [tokens]
#define KIMI_GPU_AUTO_DEFAULT_BLOCKS_ROW   4    // 1 ツリーノード行あたりの既定並列ブロック数 [blocks/row]
#define KIMI_GPU_AUTO_MAX_BLOCKS_ROW       8    // 1 ツリーノード行あたりの最大並列ブロック数 [blocks/row]
// Volta V100 / Ampere RTX 3090 の 1 GPU あたり L2 キャッシュ容量境界 (6 MiB) [bytes]。
// GPU オートマトンの語彙・UTF-8/属性ビット表・作業スクラッチ合計がこの境界内に収まることで、
// 163,840 語彙の全走査が HBM2/GDDR6X へ溢れず L2 ヒット完結することを保証する。
#define KIMI_GPU_AUTO_PER_GPU_L2_BUDGET_BYTES (6LL * 1024LL * 1024LL)

typedef struct KimiGpuAutomatonHandle KimiGpuAutomatonHandle;

// GPU メモリ使用量の内訳スナップショット (診断・監査用)
typedef struct KimiGpuAutomatonMemInfo {
    int64_t vocab_tables_bytes;     // 語彙バイト列・オフセット・UTF-8/属性ビット表の VRAM [bytes]
    int64_t policy_dfa_bytes;       // Aho-Corasick Policy-DFA 遷移表の VRAM [bytes]
    int64_t staging_scratch_bytes;  // 入出力ステージング・Top-K 中間スクラッチの VRAM [bytes]
    int64_t total_vram_bytes;       // ハンドルが占有する合計 GPU VRAM [bytes]
} KimiGpuAutomatonMemInfo;

// ---- ライフサイクル API ----

// 新規 GPU 直積オートマトンハンドルを現在の CUDA デバイス上に生成する。失敗時は NULL。
// `blocks_per_row` が 0 以下の場合は既定値 KIMI_GPU_AUTO_DEFAULT_BLOCKS_ROW を用いる。
KimiGpuAutomatonHandle* kimi_gpu_auto_create(int32_t vocab_size, int32_t blocks_per_row);

// マルチ GPU (例: 8x V100 TP8 + 専用 lm_head/DFlash2 GPU) 向けに、明示指定の CUDA デバイス
// `device_idx` へ固定バインドした GPU 直積オートマトンハンドルを生成する。
//   - `device_idx < 0`: 呼び出し時のカレント CUDA デバイスを捕捉して固定する。
//   - `device_idx >= 0`: `cudaSetDevice(device_idx)` を実行した上で全 VRAM テーブルを確保し、
//     以降の全 API 呼び出し・破棄時にも必ず同デバイスへ切り替える (他 GPU へのポインタ誤参照を防止)。
// 失敗時は NULL。
KimiGpuAutomatonHandle* kimi_gpu_auto_create_on_device(
    int32_t vocab_size,
    int32_t blocks_per_row,
    int32_t device_idx);

// ハンドルおよび全 GPU/Pinned メモリを解放する (NULL 安全)。
void kimi_gpu_auto_destroy(KimiGpuAutomatonHandle* handle);

// 1 行あたり起動ブロック数 (1..KIMI_GPU_AUTO_MAX_BLOCKS_ROW) を切り替える。
// 低 SM 並行実行 (例: 1 block/row) と高帯域単独実行 (例: 4 blocks/row) の A/B 計測用。
// 戻り値: 0=成功, 負値=引数不正。
int32_t kimi_gpu_auto_set_blocks_per_row(KimiGpuAutomatonHandle* handle, int32_t blocks_per_row);

// 現在の GPU メモリ使用量内訳を取得する。戻り値: 0=成功, 負値=引数不正。
int32_t kimi_gpu_auto_get_mem_info(const KimiGpuAutomatonHandle* handle, KimiGpuAutomatonMemInfo* out_info);

// ---- 語彙・ポリシー登録 API (起動時 1 回登録、CPU 版と同一引数形式) ----

// 全語彙のバイト列を一括登録し、UTF-8 8 状態遷移表・ビットパックマスク・語彙属性表を構築して
// GPU VRAM へ 1 回だけ転送する。戻り値: 0=成功, 負値=エラー。
int32_t kimi_gpu_auto_register_vocab_bytes(
    KimiGpuAutomatonHandle* handle,
    const uint8_t* vocab_bytes_concat,
    int64_t total_bytes,
    const int32_t* token_offsets,
    int32_t vocab_size,
    const int32_t* special_ground_ids,
    int32_t num_special_ground_ids);

// Aho-Corasick ポリシー禁止パターンをすべてクリアし GPU テーブルを空にする。
void kimi_gpu_auto_policy_clear(KimiGpuAutomatonHandle* handle);

// Aho-Corasick ポリシー DFA に禁止バイト列パターンを 1 件追加し、遷移表を再構築して GPU へ同期する。
// 戻り値: 0=成功, 負値=エラー。
int32_t kimi_gpu_auto_policy_add_pattern(
    KimiGpuAutomatonHandle* handle,
    const uint8_t* pattern_bytes,
    int32_t pattern_len);

// ---- GPU 完結 検証・直積ガード＋5 状態 Crossword API ----

// GPU VRAM 上の検証ロジット `d_logits[num_nodes * vocab_size]` (row-major float32, 読み取り専用) に対し、
// CPU 版 `kimi_auto_guard_and_verify_tree()` と数学的に 100% 等価な直積ガード適用および
// 5 状態 Crossword 最長経路探索を GPU 上で完結させる。
//   - d_logits:       GPU デバイスポインタ (`num_nodes * vocab_size` 個の float32)
//   - cuda_stream:    実行に使用する `cudaStream_t` (NULL はデフォルトストリーム 0)
//   - その他引数:     CPU 版 `kimi_auto_guard_and_verify_tree()` と完全同一 (ホストポインタ)
// 戻り値: 0=成功, 負値=引数不正または CUDA エラー。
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
    const KimiAutoCrosswordConfig* cfg,
    void* cuda_stream,
    KimiAutoVerifyResult* out_result);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // KIMI_V7_GPU_AUTOMATON_H_
