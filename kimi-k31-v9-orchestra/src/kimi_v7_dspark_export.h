// ============================================================================
// KISNnoichigeki V7 — Shared Target <-> DSpark Export Contract & GPU 4 Lock
// ============================================================================
// 責務 (Responsibility):
//   - Kimi-K3.1-Pro V7 本体エンジンと KISN-DSpark² / Zero-Copy Target-KV-Sharing
//     ドラフター間で共有する read-only ゼロコピー受け渡し構造体
//     (`KisnDsparkTargetExportView`) の ABI 契約を定義する。
//   - 2026-12-12 に `scripts/kisn_dspark_v1/KIMI_V7_DSPARK_IF_REPLY.md` で
//     合意した 4 要素（aux_hidden_states, L92 圧縮 KV, L92 Lightning Indexer
//     Top-K ページ ID + p+1 隣接補完, アンカー座標＋世代番号）を厳密保持する。
//   - Orchestra GPU 4 (`0000:21:00.0`) の複数インスタンス間協調用ロック
//     (`/tmp/kisn_gpu4_active.lock`) と安全空き VRAM 検査を提供する。
//
// ここでは扱わないこと (Out of Scope):
//   - GPU メモリ確保や具体的な CUDA カーネル実装。
// ============================================================================

#pragma once

#include <cuda_fp16.h>
#include <fcntl.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <ctime>
#include <string>

#ifdef __cplusplus
extern "C" {
#endif

// ---- Kimi-K3.1-Pro 公式 DSpark 接続定数（単位付き） ----
constexpr int32_t kKimiDsparkAuxLayerCount     = 5;
constexpr int32_t kKimiDsparkAuxLayerIds[5]    = {76, 80, 84, 88, 92};
constexpr int32_t kKimiDsparkHiddenDim         = 7168;
constexpr int32_t kKimiL92KvLoraRank           = 512;
constexpr int32_t kKimiL92KPeDim               = 64;
constexpr int32_t kKimiDsparkDefaultPageTokens = 16;
constexpr int32_t kKimiDsparkDefaultBudgetTok  = 128;   // Top-8 pages x 16 tok = 128 tok
constexpr int32_t kKimiDsparkMaxSelectedPages  = 32;    // 最大 512 tok 分まで拡張可能

// GPU 安全空き VRAM 定数（単位付き）
//   - RTX 3090 (sm_86, GPU 4): Air-VL + 協調ジョブ保護のため常に >= 2.0 GiB 空きを維持
//   - V100-SXM2-16GB (sm_70, GPU 8/7/0/3): Air-VL 画像 KV 増加余裕として常に >= 1.0 GiB 空きを維持
//     (NEON_KIMI_V100_ALLOCATION_20261212.md: 最低 768 MiB〜1.0 GiB 余裕)
constexpr size_t  kGpu4MinFreeAfterAllocBytes  = 2048ULL * 1024ULL * 1024ULL;  // sm_86+: >= 2.0 GiB 余裕
constexpr size_t  kV100MinFreeAfterAllocBytes  = 1024ULL * 1024ULL * 1024ULL;  // sm_70:  >= 1.0 GiB 余裕
constexpr size_t  kGpu4PreflightMinFreeBytes   = 3072ULL * 1024ULL * 1024ULL;  // >1.5 GiB 利用前の検査下限
constexpr const char* kGpu4LockFilePath        = "/tmp/kisn_gpu4_active.lock";

// Resident INT8-g128 (V100 sm_70 HBM2 900 GB/s 向け常駐線形キャッシュ) 量子化グループ幅
constexpr int32_t kKimiResidentInt8GroupSize   = 128;

// ---- 2026-12-12 NEON_KIMI_NEXT_DECISION.md 合意 ABI: MoE Prefetch Hint フラグ ----
constexpr uint32_t kKisnPrefetchSq2Only        = 1u << 0;  // 粗 2-bit (SQ2) プレーンのみ先読み
constexpr uint32_t kKisnPrefetchFine           = 1u << 1;  // 精 +2-bit (Fine) プレーンも先読み
constexpr uint32_t kKisnPrefetchFadvise        = 1u << 2;  // posix_fadvise(WILLNEED) 非同期 OS 先読み

// ---- 2026-12-12 NEON_KIMI_NEXT_DECISION.md 合意 ABI: Adaptive Tree 検証・勝者コミット ----
// 既定 B=8、散文拡張 B=16 まで同一 ABI で対応する（厳密トポロジ順、node 0 は直近確定アンカー）。
constexpr int32_t kKimiTreeMaxNodes            = 16;

struct KisnTreeVerifyPlan {
    int32_t  n_nodes;                           // T (1 <= T <= 16). node 0 は常に直近確定アンカー
    int32_t  token_ids[kKimiTreeMaxNodes];      // 各ノードの入力トークン ID
    int32_t  parent_idx[kKimiTreeMaxNodes];     // 厳密トポロジ順: parent_idx[0] = -1, 0 <= parent_idx[i] < i
    int32_t  pos_offset[kKimiTreeMaxNodes];     // ルートからの深さ: pos_offset[0] = 0, pos_offset[i] = pos_offset[parent] + 1
    uint16_t ancestor_mask[kKimiTreeMaxNodes];  // bit j=1 iff j は i の祖先または j==i（呼び出し前 O(T) 生成）
};

struct KisnTreeCommitPlan {
    int32_t n_winner_nodes;                     // 採択された最長パス長 L (1 <= L <= max_depth + 1; node 0 を含む)
    int32_t winner_nodes[kKimiTreeMaxNodes];    // ルートから葉へ向かうノード添字列 (winner_nodes[0] == 0)
};

// ============================================================================
// Kimi V7 -> DSpark / Zero-Copy Target-KV-Sharing 共通受け渡し構造体
// 所有権 (Ownership):
//   - すべてのポインタは Target V7 エンジンが所有する GPU デバイスメモリへの
//     read-only 参照。ドラフター側は一切書き込み・解放してはならない。
// 同期不変条件 (Synchronization Invariant):
//   - Target V7 が KV/KDA 状態へ追記またはロールバックすると `kv_generation_id` が
//     単調増加する。ドラフターは読み取り前後で `kv_generation_id` 不変を確認し、
//     古い世代の KV 参照混入（stale-generation read）を防止する。
// ============================================================================
struct KisnDsparkTargetExportView {
    // 1. 公式 kimi-k31-pro-dspark-q8_0.gguf 互換の多層隠れ状態
    //    aux_hidden_state_layer_ids = [76, 80, 84, 88, 92]
    const __half* aux_hidden_states;   // [n_step_tokens, 5, 7168] (FP16, device ptr)
    int32_t       n_step_tokens;       // 検証時は 1 + block_size = 8, 通常は 1

    // 2. 最終 DSA 層 (L92) の既存圧縮 KV キャッシュ（ゼロコピー・追加メモリ 0 B）
    const __half* l92_kv_cmpr;         // [ctx_len, 512] (FP16, device ptr)
    const __half* l92_k_pe;            // [ctx_len,  64] (FP16, device ptr)
    int32_t       ctx_len;             // 現在の総コンテキスト長 T_ctx

    // 3. 直近最大 4 DSA 層 (本番では L83/L87/L91/L92) の Lightning Indexer スコアを
    //    集約して選出した Top-K ページ ID（2026-12-12 追試で単層 86.5% -> 4層集約 98.96% 実証）。
    //    page 0 シンク + 末尾ページ + 上位命中ページ p および前方隣接ページ p+1 を
    //    重複排除済み昇順で格納し、投機ステップ (+1..+7) のページ境界落ちを防ぐ。
    const int32_t* l92_top_page_ids;   // [n_selected_pages] (device ptr)
    int32_t        n_selected_pages;
    int32_t        page_size_tokens;   // 既定 16

    // 4. アンカー座標・世代番号（ロールバック検出・同期整合用）
    int32_t        anchor_pos;         // ctx_len - 1
    int32_t        anchor_token_id;
    uint64_t       kv_generation_id;   // 追記・ロールバックごとに単調増加
};

#ifdef __cplusplus
}  // extern "C"

// 軽量 RAII GPU 4 協調ロック（>2.5 GiB 利用または長時間ベンチ時にのみロックファイルを作成）
class KisnGpu4LockGuard {
public:
    KisnGpu4LockGuard(const char* purpose, int32_t est_seconds, bool enable_lock)
        : enabled_(enable_lock) {
        if (!enabled_) return;
        FILE* fp = std::fopen(kGpu4LockFilePath, "w");
        if (fp) {
            const long now_ts = static_cast<long>(std::time(nullptr));
            std::fprintf(fp, "pid=%d\npurpose=%s\nstarted_unix=%ld\nest_end_unix=%ld\n",
                         static_cast<int>(::getpid()), purpose, now_ts, now_ts + est_seconds);
            std::fclose(fp);
        }
    }

    ~KisnGpu4LockGuard() {
        if (enabled_) {
            ::unlink(kGpu4LockFilePath);
        }
    }

    KisnGpu4LockGuard(const KisnGpu4LockGuard&) = delete;
    KisnGpu4LockGuard& operator=(const KisnGpu4LockGuard&) = delete;

private:
    bool enabled_;
};

#endif
