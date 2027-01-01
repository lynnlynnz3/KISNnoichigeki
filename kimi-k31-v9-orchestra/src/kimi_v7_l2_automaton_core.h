#pragma once
// ============================================================================
// [STRICTLY INTERNAL — DO NOT PUBLISH]
// KISNnoichigeki V7 — Kimi-K3.1-Pro (2.78T) L2-Resident NVFP4 Neuron-Automaton
// Core Binary ABI, 5-State Controller, Sparse Recipe & Deterministic Reference
// ============================================================================
// 責務 (Responsibility):
//   - `docs/INTERNAL_L2_AUTOMATON_SPEC_V1.md` の Spec 1 (L2Slot 544 B / RecipeInstr 4 B /
//     AutomatonCtrl) および Spec 2 (5 状態 ACCEPT / CONTINUE / REOPEN_PREV / QUERY_LTM /
//     UNDECIDED + 256-bit Bloom サイクルガード + max_ticks / max_reopen / max_call_depth)
//     を CUDA (`sm_70`/`sm_86`/`sm_121a`) と純粋ホスト C++17 (`clang++`/`g++`) の双方で
//     完全共有する。
//   - `kimi_v7_nvfp4_format.h` の Kimi-K3.1-Pro 厳密 NVFP4 (`E2M1` + 16 要素 `OCP FP8 E4M3fn`
//     + `FP32 scales2`, `6,048 B/neuron` at `D=3584`) および厳密 `SiTU-GLU (beta1=4.0, beta2=25.0)`
//     を直接用い、L2 常駐 Primitive Bank `B` + 4-byte Sparse Recipe (`Path A`) +
//     不可還元事実エスカレーション (`Path B: QUERY_LTM`) + Sparse CSR 遷移 `T_{v <- u}` を定義する。
//   - Gate 1 セルフテスト用の独立 FP64 地上真値 (`automaton_tick_cpu_fp64_ref`) と
//     GPU カーネル完全同型の決定的 FP32 ホスト実行 (`automaton_run_host_f32`) を提供する。
//
// 所有権・同期・失敗条件 (Ownership / Sync / Failure Invariants):
//   - 本ヘッダ内の全デバイス/ホスト共有関数は純粋関数または呼び出し元所有バッファへの
//     決定的書出しのみを行い、FP32 `atomicAdd` を一切使用しない。
//   - Path B (`kTargetFlagPathBLtm`) のエスカレーション書出しは候補インデックス昇順の
//     決定的スロットへ書き出すため、`T=1` と `T=8` で出力順序・数値が完全ビット一致する。
//   - `KISNV7N4` 実パックのロードは `D == 3584` 厳密一致とファイル長下限を検証し、
//     不正時は `false` を返して既存バンクを破壊しない。
//
// ここでは扱わないこと (Out of Scope):
//   - CUDA カーネル起動・L2 persistence window 設定 (`kimi_v7_l2_neuron_automaton.cu` が担当)。
//   - `publish/KISNnoichigeki/` 向け公開コード。
// ============================================================================

#include "kimi_v7_nvfp4_format.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace kimi_v7 {
namespace l2_automaton {

// ---- 設計定数（単位付き） ----
constexpr int32_t  kL2SlotHiddenDims          = 256;
constexpr int32_t  kAutomatonBloomWords       = 4;      // 4 x 64 = 256-bit visited-cycle Bloom guard
constexpr int32_t  kMaxActiveCandidatesCap    = 4096;   // 1 tick あたりのスパース候補ターゲット上限
constexpr int32_t  kMaxLtmEscalationsPerTok   = 256;    // 1 トークンあたりの最大 LTM エスカレーション件数
constexpr int32_t  kDefaultMaxTicks           = 16;
constexpr uint8_t  kDefaultMaxCallDepth       = 8u;
constexpr uint8_t  kDefaultMaxReopenCount     = 4u;
constexpr uint16_t kDefaultAcceptConfQ15      = 27852u; // ~0.85 * 32767
constexpr uint16_t kDefaultReopenContraQ15    = 19660u; // ~0.60 * 32767
constexpr uint16_t kDefaultEntropyThresholdQ15 = 9830u; // ~0.30 * 32767
constexpr float    kRecipeScaleQ5Inv          = 1.0f / 32.0f;  // Q2.5 signed blend weight
constexpr float    kDefaultTickResidualAlpha  = 0.125f;        // マルチティック残差更新係数

// `RecipeInstr::op_flags` ビット定義 (INTERNAL_L2_AUTOMATON_SPEC_V1.md Section 1.2)
constexpr uint8_t  kRecipeAxisMask            = 0x03u;  // 0=local, 1=horiz, 2=vert(col_x=0), 3=crossbar
constexpr uint8_t  kRecipeFlagGateSilu        = 0x04u;  // Bit 2: gate_silu
constexpr uint8_t  kRecipeFlagResidualAdd     = 0x08u;  // Bit 3: residual_add
constexpr uint8_t  kRecipeFlagChainNext       = 0x10u;  // Bit 4: chain_next

// `TargetNeuronRecipeMeta::flags` ビット定義
constexpr uint16_t kTargetFlagPathARecipe     = 0x0000u; // L2 4-byte Recipe で完全置換実行
constexpr uint16_t kTargetFlagPathBLtm        = 0x0001u; // 不可還元事実ニューロン -> QUERY_LTM へ昇格

// `L2Slot::flags` ビット定義
constexpr uint32_t kSlotFlagLineStart         = 0x00000001u;
constexpr uint32_t kSlotFlagEogCandidate      = 0x00000002u;
constexpr uint32_t kSlotFlagNeedsLtm          = 0x00000004u;

// 5 状態オートマトン (INTERNAL_L2_AUTOMATON_SPEC_V1.md Section 2.1)
enum AutomatonState : uint8_t {
    kStateContinue   = 0u,  // 次ティックを GPU L2 内で継続
    kStateAccept     = 1u,  // 収束・受容完了 (ACCEPT_LITERAL / ACCEPT_CONVERGED)
    kStateReopenPrev = 2u,  // 矛盾検出 -> 前フレームの soft-locked スロットを再開放
    kStateQueryLtm   = 3u,  // Path B 事実ニューロン欠落 -> LTM / Exact NVFP4 6,048 B へ昇格
    kStateUndecided  = 4u,  // max_ticks / 再帰 / 再開放 / Bloom サイクル上限到達 -> 正直な UNDECIDED
};

enum AutomatonStopReason : uint8_t {
    kStopNone                  = 0u,
    kStopAcceptLiteral         = 1u,
    kStopAcceptConverged       = 2u,
    kStopReopenTriggered       = 3u,
    kStopLtmEscalationRequired = 4u,
    kStopTickBudgetExhausted   = 5u,
    kStopCallDepthExhausted    = 6u,
    kStopReopenBudgetExhausted = 7u,
    kStopVisitedCycleDetected  = 8u,
};

// ---- Spec 1.1: Crossword Board Slot (`L2Slot`, 544 bytes aligned to 32 B) ----
struct alignas(32) L2Slot {
    uint16_t h_fp16[kL2SlotHiddenDims];  // 512 bytes
    // Explicit 2D / Hierarchical Coordinates (16 bytes)
    uint16_t doc_frame_id;
    uint16_t line_y;
    uint16_t col_x;
    uint8_t  scale_level;
    uint8_t  modality;
    // Automaton Lock & Control Metadata (16 bytes)
    uint16_t lock_conf_q15;
    uint16_t entropy_q15;
    uint16_t contra_q15;
    uint16_t active_sense_id;
    uint8_t  lock_state;    // 0=OPEN, 1=SOFT_LOCKED, 2=REOPENED, 3=HARD_ACCEPTED
    uint8_t  tick_age;
    uint16_t linked_page_lo;
    uint32_t flags;         // Bit 0: line_start, Bit 1: eog_candidate, Bit 2: needs_ltm
};
static_assert(sizeof(L2Slot) == 544u, "L2Slot must be exactly 544 bytes (Spec 1.1)");
static_assert(alignof(L2Slot) == 32u, "L2Slot must be 32-byte aligned (Spec 1.1)");

// ---- Spec 1.2: 4-Byte Sparse Recipe Instruction (`RecipeInstr`, 4 bytes) ----
#pragma pack(push, 1)
struct RecipeInstr {
    uint16_t prim_fn_id;  // Index into L2-resident Primitive Bank B [0 .. N_prim-1]
    int8_t   scale_q5;    // Signed blend weight in [-4.0, +3.96875] (Q2.5: scale_q5 / 32.0f)
    uint8_t  op_flags;    // Bits 0..1 axis, Bit 2 gate_silu, Bit 3 residual_add, Bit 4 chain_next
};
#pragma pack(pop)
static_assert(sizeof(RecipeInstr) == 4u, "RecipeInstr must be exactly 4 bytes (Spec 1.2)");

// ---- Spec 1.3: Mode Register & Hard Latency Budgets (`AutomatonCtrl`) ----
struct AutomatonCtrl {
    uint8_t  task_mode;          // 0=LITERAL_FAST, 1=STANDARD, 2=DEEP_READ, 3=CREATIVE_RECOMBINE
    uint8_t  scan_axis;          // 0=LINEAR, 1=CROSSWORD_2D, 2=VERTICAL_ACROSTIC, 3=VISUAL_SACCADE
    uint16_t max_ticks;          // Hard timeout (exceeding emits UNDECIDED)
    uint8_t  max_call_depth;     // Hard recursion cap (default = 8)
    uint8_t  max_reopen_count;   // Hard backtrack cap per utterance (default = 4)
    uint16_t accept_conf_q15;    // Mode-dependent ACCEPT threshold
    uint16_t reopen_contra_q15;  // Contradiction threshold triggering REOPEN_PREV
    uint16_t entropy_thresh_q15; // Entropy threshold separating ACCEPT vs CONTINUE
};

// ---- ターゲットニューロン記述子 (Path A: L2 Recipe / Path B: QUERY_LTM 昇格) ----
struct TargetNeuronRecipeMeta {
    uint32_t instr_offset;    // RecipeInstr 配列先頭オフセット
    uint16_t n_instrs;        // 命令数 r (例: 4 / 8 / 16 -> 16..64 B/neuron)
    uint16_t flags;           // kTargetFlagPathARecipe or kTargetFlagPathBLtm
    uint16_t layer_idx;       // 元 Kimi MoE 層 [1..92]
    uint16_t expert_id;       // 元 Kimi エキスパート [0..895]
    uint16_t neuron_id;       // 元 Kimi ニューロン [0..3071]
    uint16_t recipe_cos_q15;  // オフライン辞書学習での再構成コサイン (Q0.15)
};
static_assert(sizeof(TargetNeuronRecipeMeta) == 16u, "TargetNeuronRecipeMeta must be 16 bytes");

// ---- Path B (`QUERY_LTM`) 決定的エスカレーション出力 (kimi_v7_moe_forward_nvfp4_units 直結) ----
struct LtmEscalationEntry {
    uint16_t layer_idx;
    uint16_t expert_id;
    uint16_t neuron_id;
    uint16_t token_idx;
    uint32_t target_neuron_id;
    float    urgency_score;
};
static_assert(sizeof(LtmEscalationEntry) == 16u, "LtmEscalationEntry must be 16 bytes");

// ---- オートマトン実行状態 (GPU グローバルメモリ / ホスト共有、1 トークン単位) ----
struct AutomatonBoardMetrics {
    uint16_t min_conf_q15;
    uint16_t max_entropy_q15;
    uint16_t max_contra_q15;
    uint16_t active_frame_id;
    uint16_t active_sense_id;
    uint8_t  has_prev_frame;
    uint8_t  ltm_gap;           // 1 iff Path B factual neuron escalated this tick
};

struct AutomatonRuntimeState {
    uint16_t tick_count;
    uint8_t  call_depth;
    uint8_t  reopen_count;
    uint8_t  state;             // AutomatonState
    uint8_t  stop_reason;       // AutomatonStopReason
    uint16_t ltm_escalation_count;
    uint64_t reopen_tried_mask; // 再開放済みの (frame_id, sense_id) ハッシュビット (重複再開放禁止)
    uint64_t visited_bloom[kAutomatonBloomWords];  // 256-bit visited-cycle Bloom guard
};

// ---- 次元可変 NVFP4 プリミティブレコードサイズ計算 (D=3584 時は 6,048 B と厳密一致!) ----
KIMI_V7_HD static inline size_t nvfp4_scales_per_vec(int32_t d_dim) {
    return static_cast<size_t>(d_dim / kNvfp4BlockSizeElems);
}

KIMI_V7_HD static inline size_t nvfp4_nibbles_per_vec(int32_t d_dim) {
    return static_cast<size_t>(d_dim / 2);
}

KIMI_V7_HD static inline size_t nvfp4_vec_record_bytes(int32_t d_dim) {
    return nvfp4_nibbles_per_vec(d_dim) + nvfp4_scales_per_vec(d_dim);
}

KIMI_V7_HD static inline size_t nvfp4_prim_record_bytes(int32_t d_dim) {
    return 3u * nvfp4_vec_record_bytes(d_dim);
}

// 256-bit Visited-Cycle Bloom Filter (Spec 2.2: 2 独立ハッシュビットでサイクル検知)
KIMI_V7_HD static inline uint64_t mix_hash64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

KIMI_V7_HD static inline bool bloom256_check_and_insert(
    uint64_t bloom[kAutomatonBloomWords],
    uint64_t sig) {
    const uint64_t h1 = mix_hash64(sig ^ 0x9e3779b97f4a7c15ULL);
    const uint64_t h2 = mix_hash64(sig ^ 0xbf58476d1ce4e5b9ULL);
    const uint32_t b1 = static_cast<uint32_t>(h1 & 255u);
    const uint32_t b2 = static_cast<uint32_t>(h2 & 255u);
    const uint64_t m1 = 1ULL << (b1 & 63u);
    const uint64_t m2 = 1ULL << (b2 & 63u);
    const bool seen = ((bloom[b1 >> 6] & m1) != 0ULL) && ((bloom[b2 >> 6] & m2) != 0ULL);
    bloom[b1 >> 6] |= m1;
    bloom[b2 >> 6] |= m2;
    return seen;
}

KIMI_V7_HD static inline void init_automaton_runtime_state(AutomatonRuntimeState* st) {
    if (!st) return;
    st->tick_count = 0u;
    st->call_depth = 0u;
    st->reopen_count = 0u;
    st->state = kStateContinue;
    st->stop_reason = kStopNone;
    st->ltm_escalation_count = 0u;
    st->reopen_tried_mask = 0ULL;
    for (int i = 0; i < kAutomatonBloomWords; ++i) {
        st->visited_bloom[i] = 0ULL;
    }
}

// ============================================================================
// Spec 2.1 + 2.2: 5 状態オートマトン遷移評価 (GPU/CPU 完全同一ロジック)
//   優先順位:
//     1) ハード上限制約 (call_depth > max_call_depth -> UNDECIDED)
//     2) 256-bit 訪問サイクル検出 (同一状態への無限ループ -> UNDECIDED)
//     3) 矛盾検出 (max_contra >= reopen_contra && prev_frame あり):
//        未試行フレームかつ reopen_count < max_reopen_count なら REOPEN_PREV、
//        予算超過または同一仮説再試行なら UNDECIDED
//     4) Path B 事実欠落 (ltm_gap == 1) -> QUERY_LTM
//     5) 受容条件 (min_conf >= accept_conf && max_contra < reopen_contra &&
//        max_entropy <= entropy_thresh) -> ACCEPT
//     6) ハード tick 予算 (tick_count >= max_ticks) -> UNDECIDED
//     7) それ以外 -> CONTINUE (L2 内で次 tick 継続)
// ============================================================================
KIMI_V7_HD static inline AutomatonState evaluate_automaton_step(
    const AutomatonCtrl& ctrl,
    const AutomatonBoardMetrics& m,
    uint64_t state_signature,
    AutomatonRuntimeState* st) {
    st->tick_count = static_cast<uint16_t>(st->tick_count + 1u);

    // 1) 再帰深度ハード上限
    if (st->call_depth > ctrl.max_call_depth) {
        st->state = kStateUndecided;
        st->stop_reason = kStopCallDepthExhausted;
        return kStateUndecided;
    }

    // 2) 256-bit Visited Cycle Bloom Guard (2 tick 目以降で同一シグネチャ再訪を遮断)
    const bool already_visited = bloom256_check_and_insert(st->visited_bloom, state_signature);
    if (already_visited && st->tick_count > 1u) {
        st->state = kStateUndecided;
        st->stop_reason = kStopVisitedCycleDetected;
        return kStateUndecided;
    }

    // 3) 矛盾検出 -> REOPEN_PREV (単調増加 reopen_count + 同一仮説二重試行禁止)
    if (m.max_contra_q15 >= ctrl.reopen_contra_q15 && m.has_prev_frame != 0u) {
        const uint64_t hyp_bit = 1ULL << (mix_hash64(
            (static_cast<uint64_t>(m.active_frame_id) << 16) | static_cast<uint64_t>(m.active_sense_id)) & 63u);
        if (st->reopen_count < ctrl.max_reopen_count && (st->reopen_tried_mask & hyp_bit) == 0ULL) {
            st->reopen_count = static_cast<uint8_t>(st->reopen_count + 1u);
            st->reopen_tried_mask |= hyp_bit;
            st->state = kStateReopenPrev;
            st->stop_reason = kStopReopenTriggered;
            return kStateReopenPrev;
        }
        st->state = kStateUndecided;
        st->stop_reason = kStopReopenBudgetExhausted;
        return kStateUndecided;
    }

    // 4) Path B 不可還元事実欠落 -> QUERY_LTM
    if (m.ltm_gap != 0u) {
        st->state = kStateQueryLtm;
        st->stop_reason = kStopLtmEscalationRequired;
        return kStateQueryLtm;
    }

    // 5) 受容条件 (LITERAL_FAST モードでは 1 tick 目から即 ACCEPT 可)
    const bool conf_ok = (m.min_conf_q15 >= ctrl.accept_conf_q15);
    const bool contra_ok = (m.max_contra_q15 < ctrl.reopen_contra_q15);
    const bool ent_ok = (m.max_entropy_q15 <= ctrl.entropy_thresh_q15);
    if (conf_ok && contra_ok && ent_ok) {
        st->state = kStateAccept;
        st->stop_reason = (ctrl.task_mode == 0u) ? kStopAcceptLiteral : kStopAcceptConverged;
        return kStateAccept;
    }

    // 6) ハード tick 予算到達 -> 正直な UNDECIDED (ハルシネーション強制出力禁止)
    if (st->tick_count >= ctrl.max_ticks) {
        st->state = kStateUndecided;
        st->stop_reason = kStopTickBudgetExhausted;
        return kStateUndecided;
    }

    // 7) L2 常駐で次 tick を継続
    st->state = kStateContinue;
    st->stop_reason = kStopNone;
    return kStateContinue;
}

// ============================================================================
// 実 Kimi-K3.1-Pro `KISNV7N4` パック (`6,048 B/neuron`, D=3584) の直接ローダ
//   - 指定パスの実ファイルから先頭 `n_prim` 個のニューロンを無変換で L2 Primitive Bank
//     (`prim_pack_out[n_prim * 6048]`, `prim_scales2_out[n_prim * 3]`) へロードする。
// ============================================================================
static inline bool load_real_kisnv7n4_into_prim_bank(
    const std::string& pack_path,
    int32_t max_prims,
    std::vector<uint8_t>& prim_pack_out,
    std::vector<float>& prim_scales2_out,
    int32_t* out_loaded_prims) {
    if (pack_path.empty() || max_prims <= 0) return false;
    const int fd = ::open(pack_path.c_str(), O_RDONLY);
    if (fd < 0) {
        std::fprintf(stderr, "[L2-AUTO] Failed to open KISNV7N4 pack '%s'\n", pack_path.c_str());
        return false;
    }
    Nvfp4PackMeta meta{};
    if (!parse_nvfp4_pack_meta(fd, 1u, &meta)) {
        std::fprintf(stderr, "[L2-AUTO] Invalid KISNV7N4 header in '%s'\n", pack_path.c_str());
        ::close(fd);
        return false;
    }
    const size_t total_avail = static_cast<size_t>(meta.n_experts) * static_cast<size_t>(meta.n_ff);
    const int32_t n_load = static_cast<int32_t>(std::min<size_t>(static_cast<size_t>(max_prims), total_avail));
    prim_pack_out.resize(static_cast<size_t>(n_load) * kNvfp4NeuronRecordBytes);
    prim_scales2_out.resize(static_cast<size_t>(n_load) * 3u);

    // 各エキスパートの上位重要ニューロンから均等にサンプリングして実多様性を確保する
    int32_t loaded = 0;
    for (uint32_t u = 0; u < meta.n_ff && loaded < n_load; ++u) {
        for (uint32_t e = 0; e < meta.n_experts && loaded < n_load; ++e) {
            off_t off = 0;
            if (!compute_nvfp4_neuron_file_offset(meta, static_cast<int32_t>(e), static_cast<int32_t>(u), &off)) {
                ::close(fd);
                return false;
            }
            if (!pread_exact_bytes(
                    fd,
                    prim_pack_out.data() + static_cast<size_t>(loaded) * kNvfp4NeuronRecordBytes,
                    kNvfp4NeuronRecordBytes,
                    off)) {
                ::close(fd);
                return false;
            }
            prim_scales2_out[static_cast<size_t>(loaded) * 3u + 0u] = meta.scales2[static_cast<size_t>(e) * 3u + 0u];
            prim_scales2_out[static_cast<size_t>(loaded) * 3u + 1u] = meta.scales2[static_cast<size_t>(e) * 3u + 1u];
            prim_scales2_out[static_cast<size_t>(loaded) * 3u + 2u] = meta.scales2[static_cast<size_t>(e) * 3u + 2u];
            ++loaded;
        }
    }
    ::close(fd);
    if (out_loaded_prims) *out_loaded_prims = loaded;
    return true;
}

// ============================================================================
// 合成 L2 Primitive Bank + Sparse 4-byte Recipe + CSR 遷移表の生成 (テスト・ベンチ用)
// ============================================================================
static inline void build_synthetic_prim_bank(
    int32_t n_prim,
    int32_t d_dim,
    uint64_t seed,
    std::vector<uint8_t>& prim_pack,
    std::vector<float>& prim_scales2) {
    const size_t rec_b = nvfp4_prim_record_bytes(d_dim);
    const size_t vec_b = nvfp4_vec_record_bytes(d_dim);
    const size_t nib_b = nvfp4_nibbles_per_vec(d_dim);
    const size_t sc_b  = nvfp4_scales_per_vec(d_dim);

    prim_pack.resize(static_cast<size_t>(n_prim) * rec_b);
    prim_scales2.resize(static_cast<size_t>(n_prim) * 3u);

    uint64_t rng = seed;
    auto next_u32 = [&]() -> uint32_t {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>(rng >> 32);
    };

    const float scale2_base = 0.25f / std::sqrt(static_cast<float>(d_dim));
    for (int32_t p = 0; p < n_prim; ++p) {
        uint8_t* rec = prim_pack.data() + static_cast<size_t>(p) * rec_b;
        for (int v = 0; v < 3; ++v) {
            uint8_t* vp = rec + static_cast<size_t>(v) * vec_b;
            for (size_t i = 0; i < nib_b; ++i) {
                vp[i] = static_cast<uint8_t>(next_u32() & 0xFFu);
            }
            // 安全な正常 FP8 E4M3fn スケール範囲 (0x28..0x3E: ~0.125..1.5, NaN 0x7F 除外)
            for (size_t b = 0; b < sc_b; ++b) {
                vp[nib_b + b] = static_cast<uint8_t>(0x28u + (next_u32() % 22u));
            }
        }
        prim_scales2[static_cast<size_t>(p) * 3u + 0u] = scale2_base * (0.8f + 0.4f * ((next_u32() & 255u) / 255.0f));
        prim_scales2[static_cast<size_t>(p) * 3u + 1u] = scale2_base * (0.8f + 0.4f * ((next_u32() & 255u) / 255.0f));
        prim_scales2[static_cast<size_t>(p) * 3u + 2u] = scale2_base * (0.8f + 0.4f * ((next_u32() & 255u) / 255.0f));
    }
}

static inline void build_synthetic_recipes_and_csr(
    int32_t n_targets,
    int32_t n_prim,
    int32_t instrs_per_target,
    int32_t ltm_every_n,       // 例: 16 -> 16 ターゲットに 1 つを Path B (QUERY_LTM) 事実ニューロン化 (0 で無効)
    int32_t csr_fanout,        // 各アクティブニューロン u が次 tick へ発火予測する候補数
    uint64_t seed,
    std::vector<TargetNeuronRecipeMeta>& target_meta,
    std::vector<RecipeInstr>& recipe_instrs,
    std::vector<int32_t>& csr_row_ptr,
    std::vector<int32_t>& csr_col_idx) {
    target_meta.resize(static_cast<size_t>(n_targets));
    recipe_instrs.resize(static_cast<size_t>(n_targets) * static_cast<size_t>(instrs_per_target));
    csr_row_ptr.resize(static_cast<size_t>(n_targets) + 1u);
    csr_col_idx.clear();
    csr_col_idx.reserve(static_cast<size_t>(n_targets) * static_cast<size_t>(csr_fanout));

    uint64_t rng = seed;
    auto next_u32 = [&]() -> uint32_t {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>(rng >> 32);
    };

    for (int32_t v = 0; v < n_targets; ++v) {
        const bool is_ltm = (ltm_every_n > 0) && (((v + 1) % ltm_every_n) == 0);
        TargetNeuronRecipeMeta& tm = target_meta[static_cast<size_t>(v)];
        tm.instr_offset = static_cast<uint32_t>(v * instrs_per_target);
        tm.n_instrs = is_ltm ? 0u : static_cast<uint16_t>(instrs_per_target);
        tm.flags = is_ltm ? kTargetFlagPathBLtm : kTargetFlagPathARecipe;
        tm.layer_idx = static_cast<uint16_t>(1 + (v % 92));
        tm.expert_id = static_cast<uint16_t>((v * 7) % 896);
        tm.neuron_id = static_cast<uint16_t>((v * 13) % kNvfp4FfnNeurons);
        tm.recipe_cos_q15 = is_ltm ? 16384u : 31800u;

        for (int32_t j = 0; j < instrs_per_target; ++j) {
            RecipeInstr& ins = recipe_instrs[static_cast<size_t>(v) * static_cast<size_t>(instrs_per_target) + static_cast<size_t>(j)];
            ins.prim_fn_id = static_cast<uint16_t>((v * 3 + j * 17 + (next_u32() % 7u)) % static_cast<uint32_t>(n_prim));
            const int signed_q = static_cast<int>(next_u32() % 49u) - 24;  // [-0.75, +0.75]
            ins.scale_q5 = static_cast<int8_t>(signed_q == 0 ? 8 : signed_q);
            ins.op_flags = kRecipeFlagResidualAdd;
        }

        csr_row_ptr[static_cast<size_t>(v)] = static_cast<int32_t>(csr_col_idx.size());
        for (int32_t f = 0; f < csr_fanout; ++f) {
            const int32_t nxt = static_cast<int32_t>((static_cast<uint64_t>(v) * 5ULL + static_cast<uint64_t>(f) * 19ULL + 1ULL) %
                                                     static_cast<uint64_t>(n_targets));
            csr_col_idx.push_back(nxt);
        }
    }
    csr_row_ptr[static_cast<size_t>(n_targets)] = static_cast<int32_t>(csr_col_idx.size());
}

// ============================================================================
// 1) 独立 FP64 地上真値参照: 1 ティック分の L2 Primitive + 4-byte Recipe + W2
//    (Gate 1 セルフテスト用: GPU 結果および FP32 決定的参照と cos >= 0.999999 を照合)
// ============================================================================
static inline void automaton_tick_cpu_fp64_ref(
    const uint8_t* prim_pack,
    const float* prim_scales2,
    const TargetNeuronRecipeMeta* target_meta,
    const RecipeInstr* recipe_instrs,
    const int32_t* active_targets,   // [n_active_targets] (全トークン共通または候補集合 V_s)
    int32_t n_active_targets,
    const float* x_in,               // [n_tokens, d_dim]
    double* y_out_f64,               // [n_tokens, d_dim]
    std::vector<LtmEscalationEntry>* out_escalations,
    int32_t n_tokens,
    int32_t n_prim,
    int32_t d_dim) {
    const size_t rec_b = nvfp4_prim_record_bytes(d_dim);
    const size_t vec_b = nvfp4_vec_record_bytes(d_dim);
    const size_t nib_b = nvfp4_nibbles_per_vec(d_dim);
    const size_t sc_b  = nvfp4_scales_per_vec(d_dim);

    double fp8_lut[256];
    for (int i = 0; i < 256; ++i) fp8_lut[i] = static_cast<double>(decode_nvfp4_fp8_e4m3fn(static_cast<uint8_t>(i)));

    if (out_escalations) out_escalations->clear();

    for (int32_t tok = 0; tok < n_tokens; ++tok) {
        const float* x_tok = x_in + static_cast<size_t>(tok) * static_cast<size_t>(d_dim);
        std::vector<double> prim_act(static_cast<size_t>(n_prim), 0.0);

        // Stage 1: Primitive Bank B -> Gate + Up + exact SiTU-GLU(beta1=4.0, beta2=25.0)
        for (int32_t p = 0; p < n_prim; ++p) {
            const uint8_t* rec = prim_pack + static_cast<size_t>(p) * rec_b;
            const uint8_t* w1_nib = rec;
            const uint8_t* w1_sc  = rec + nib_b;
            const uint8_t* w3_nib = rec + vec_b;
            const uint8_t* w3_sc  = rec + vec_b + nib_b;
            double sg = 0.0, su = 0.0;
            for (size_t blk = 0; blk < sc_b; ++blk) {
                const double sc1 = fp8_lut[w1_sc[blk]];
                const double sc3 = fp8_lut[w3_sc[blk]];
                double d1 = 0.0, d3 = 0.0;
                const size_t base = blk * static_cast<size_t>(kNvfp4BlockSizeElems);
                for (size_t j = 0; j < 8u; ++j) {
                    const uint8_t b1 = w1_nib[blk * 8u + j];
                    const uint8_t b3 = w3_nib[blk * 8u + j];
                    const double x0 = static_cast<double>(x_tok[base + 2u * j]);
                    const double x1 = static_cast<double>(x_tok[base + 2u * j + 1u]);
                    d1 += static_cast<double>(decode_nvfp4_e2m1(b1 & 0x0F)) * x0
                        + static_cast<double>(decode_nvfp4_e2m1(b1 >> 4))   * x1;
                    d3 += static_cast<double>(decode_nvfp4_e2m1(b3 & 0x0F)) * x0
                        + static_cast<double>(decode_nvfp4_e2m1(b3 >> 4))   * x1;
                }
                sg += d1 * sc1;
                su += d3 * sc3;
            }
            const double g = sg * static_cast<double>(prim_scales2[static_cast<size_t>(p) * 3u + 0u]);
            const double u = su * static_cast<double>(prim_scales2[static_cast<size_t>(p) * 3u + 1u]);
            const double gc = std::max(-40.0, std::min(40.0, g));
            const double sig_g = 1.0 / (1.0 + std::exp(-gc));
            const double g_act = (4.0 * std::tanh(g / 4.0)) * sig_g;
            const double u_act = 25.0 * std::tanh(u / 25.0);
            prim_act[static_cast<size_t>(p)] = g_act * u_act;
        }

        // Stage 2: Sparse Recipe Composition (Path A) + Factual LTM Escalation (Path B)
        std::vector<double> prim_eff(static_cast<size_t>(n_prim), 0.0);
        const double inv_norm = 1.0 / static_cast<double>(std::max<int32_t>(1, n_active_targets));
        for (int32_t ci = 0; ci < n_active_targets; ++ci) {
            const int32_t v = active_targets[ci];
            const TargetNeuronRecipeMeta& tm = target_meta[static_cast<size_t>(v)];
            if ((tm.flags & kTargetFlagPathBLtm) != 0u) {
                if (out_escalations) {
                    out_escalations->push_back(LtmEscalationEntry{
                        tm.layer_idx, tm.expert_id, tm.neuron_id, static_cast<uint16_t>(tok),
                        static_cast<uint32_t>(v), 1.0f - static_cast<float>(tm.recipe_cos_q15) / 32767.0f});
                }
                continue;
            }
            double t_act = 0.0;
            for (uint16_t j = 0; j < tm.n_instrs; ++j) {
                const RecipeInstr& ins = recipe_instrs[tm.instr_offset + j];
                const double w = static_cast<double>(ins.scale_q5) * static_cast<double>(kRecipeScaleQ5Inv);
                t_act += w * prim_act[ins.prim_fn_id];
            }
            // Path A 出力を基底 W2 空間へ因数分解射影 (同一プリミティブの W2 読込を 1 回へ集約!)
            const double scaled_act = t_act * inv_norm;
            for (uint16_t j = 0; j < tm.n_instrs; ++j) {
                const RecipeInstr& ins = recipe_instrs[tm.instr_offset + j];
                const double w = static_cast<double>(ins.scale_q5) * static_cast<double>(kRecipeScaleQ5Inv);
                prim_eff[ins.prim_fn_id] += scaled_act * w;
            }
        }

        // Stage 3: Deterministic Primitive W2 Output [d_dim]
        double* y_tok = y_out_f64 + static_cast<size_t>(tok) * static_cast<size_t>(d_dim);
        std::fill(y_tok, y_tok + d_dim, 0.0);
        for (int32_t p = 0; p < n_prim; ++p) {
            const double eff = prim_eff[static_cast<size_t>(p)] * static_cast<double>(prim_scales2[static_cast<size_t>(p) * 3u + 2u]);
            if (eff == 0.0) continue;
            const uint8_t* rec = prim_pack + static_cast<size_t>(p) * rec_b;
            const uint8_t* w2_nib = rec + 2u * vec_b;
            const uint8_t* w2_sc  = rec + 2u * vec_b + nib_b;
            for (int32_t d = 0; d < d_dim; ++d) {
                const int nib = (w2_nib[d >> 1] >> ((d & 1) << 2)) & 0x0F;
                const double sc = fp8_lut[w2_sc[d >> 4]];
                y_tok[d] += (eff * sc) * static_cast<double>(decode_nvfp4_e2m1(nib));
            }
        }
    }
}

// ============================================================================
// 2) GPU カーネル完全同型の決定的 FP32 マルチティック・ホスト実行器
//    - GPU の Persistent Cooperative Automaton Kernel と 1 対 1 の固定加算順
//      (FP32 atomicAdd ゼロ、全トークン完全独立) を実行する。
//    - Sparse CSR 遷移 `T_{v <- u}` で tick s -> s+1 の候補集合を動的更新し、
//      5 状態オートマトン制御器 (`evaluate_automaton_step`) を毎 tick 評価する。
// ============================================================================
static inline void automaton_run_host_f32(
    const uint8_t* prim_pack,
    const float* prim_scales2,
    const TargetNeuronRecipeMeta* target_meta,
    const RecipeInstr* recipe_instrs,
    const int32_t* csr_row_ptr,
    const int32_t* csr_col_idx,
    const int32_t* init_active_targets,
    int32_t n_init_active,
    int32_t n_targets_total,
    const AutomatonCtrl& ctrl,
    const AutomatonBoardMetrics* tick_metrics,  // [ctrl.max_ticks] (nullptr 時は自動算出)
    const float* x_in,                          // [n_tokens, d_dim]
    float* y_final_out,                         // [n_tokens, d_dim] (最終残差状態)
    AutomatonRuntimeState* out_rt_state,        // [n_tokens]
    std::vector<LtmEscalationEntry>* out_escalations,
    int32_t n_tokens,
    int32_t n_prim,
    int32_t d_dim,
    float residual_alpha = kDefaultTickResidualAlpha) {
    const size_t rec_b = nvfp4_prim_record_bytes(d_dim);
    const size_t vec_b = nvfp4_vec_record_bytes(d_dim);
    const size_t nib_b = nvfp4_nibbles_per_vec(d_dim);
    const size_t sc_b  = nvfp4_scales_per_vec(d_dim);

    float fp8_lut[256];
    for (int i = 0; i < 256; ++i) fp8_lut[i] = decode_nvfp4_fp8_e4m3fn(static_cast<uint8_t>(i));

    if (out_escalations) out_escalations->clear();
    std::memcpy(y_final_out, x_in, static_cast<size_t>(n_tokens) * static_cast<size_t>(d_dim) * sizeof(float));

    for (int32_t tok = 0; tok < n_tokens; ++tok) {
        AutomatonRuntimeState rt{};
        init_automaton_runtime_state(&rt);

        float* x_cur = y_final_out + static_cast<size_t>(tok) * static_cast<size_t>(d_dim);
        std::vector<int32_t> active(init_active_targets, init_active_targets + n_init_active);
        std::vector<float> prim_act(static_cast<size_t>(n_prim), 0.0f);
        std::vector<float> prim_eff(static_cast<size_t>(n_prim), 0.0f);
        std::vector<float> y_delta(static_cast<size_t>(d_dim), 0.0f);
        std::vector<uint8_t> next_bitmap(static_cast<size_t>(n_targets_total), 0u);

        const int32_t max_t = std::max<int32_t>(1, static_cast<int32_t>(ctrl.max_ticks));
        for (int32_t tick = 0; tick < max_t; ++tick) {
            // Stage 1: Primitive Bank B -> exact SiTU-GLU
            for (int32_t p = 0; p < n_prim; ++p) {
                const uint8_t* rec = prim_pack + static_cast<size_t>(p) * rec_b;
                const uint8_t* w1_nib = rec;
                const uint8_t* w1_sc  = rec + nib_b;
                const uint8_t* w3_nib = rec + vec_b;
                const uint8_t* w3_sc  = rec + vec_b + nib_b;
                float sg = 0.0f, su = 0.0f;
                for (size_t blk = 0; blk < sc_b; ++blk) {
                    const float sc1 = fp8_lut[w1_sc[blk]];
                    const float sc3 = fp8_lut[w3_sc[blk]];
                    float d1 = 0.0f, d3 = 0.0f;
                    const size_t base = blk * static_cast<size_t>(kNvfp4BlockSizeElems);
                    for (size_t j = 0; j < 8u; ++j) {
                        const uint8_t b1 = w1_nib[blk * 8u + j];
                        const uint8_t b3 = w3_nib[blk * 8u + j];
                        const float x0 = x_cur[base + 2u * j];
                        const float x1 = x_cur[base + 2u * j + 1u];
                        d1 = std::fma(decode_nvfp4_e2m1(b1 & 0x0F), x0, d1);
                        d1 = std::fma(decode_nvfp4_e2m1(b1 >> 4),   x1, d1);
                        d3 = std::fma(decode_nvfp4_e2m1(b3 & 0x0F), x0, d3);
                        d3 = std::fma(decode_nvfp4_e2m1(b3 >> 4),   x1, d3);
                    }
                    sg = std::fma(d1, sc1, sg);
                    su = std::fma(d3, sc3, su);
                }
                prim_act[static_cast<size_t>(p)] = eval_nvfp4_situ_glu(
                    sg * prim_scales2[static_cast<size_t>(p) * 3u + 0u],
                    su * prim_scales2[static_cast<size_t>(p) * 3u + 1u]);
            }

            // Stage 2: Sparse Recipe Composition (Path A) + Path B LTM Escalation
            std::fill(prim_eff.begin(), prim_eff.end(), 0.0f);
            const int32_t n_act = static_cast<int32_t>(active.size());
            const float inv_norm = 1.0f / static_cast<float>(std::max<int32_t>(1, n_act));
            uint8_t ltm_gap_found = 0u;
            std::fill(next_bitmap.begin(), next_bitmap.end(), 0u);
            uint64_t active_sig = static_cast<uint64_t>(tick) * 0x9e3779b97f4a7c15ULL;

            for (int32_t ci = 0; ci < n_act; ++ci) {
                const int32_t v = active[static_cast<size_t>(ci)];
                const TargetNeuronRecipeMeta& tm = target_meta[static_cast<size_t>(v)];
                if ((tm.flags & kTargetFlagPathBLtm) != 0u) {
                    ltm_gap_found = 1u;
                    rt.ltm_escalation_count = static_cast<uint16_t>(rt.ltm_escalation_count + 1u);
                    if (out_escalations) {
                        out_escalations->push_back(LtmEscalationEntry{
                            tm.layer_idx, tm.expert_id, tm.neuron_id, static_cast<uint16_t>(tok),
                            static_cast<uint32_t>(v), 1.0f - static_cast<float>(tm.recipe_cos_q15) / 32767.0f});
                    }
                    continue;
                }
                float t_act = 0.0f;
                for (uint16_t j = 0; j < tm.n_instrs; ++j) {
                    const RecipeInstr& ins = recipe_instrs[tm.instr_offset + j];
                    const float w = static_cast<float>(ins.scale_q5) * kRecipeScaleQ5Inv;
                    t_act = std::fma(w, prim_act[ins.prim_fn_id], t_act);
                }
                const float scaled_act = t_act * inv_norm;
                for (uint16_t j = 0; j < tm.n_instrs; ++j) {
                    const RecipeInstr& ins = recipe_instrs[tm.instr_offset + j];
                    const float w = static_cast<float>(ins.scale_q5) * kRecipeScaleQ5Inv;
                    prim_eff[ins.prim_fn_id] = std::fma(scaled_act, w, prim_eff[ins.prim_fn_id]);
                }
                if (std::fabs(t_act) > 1e-6f && csr_row_ptr && csr_col_idx) {
                    active_sig ^= mix_hash64(static_cast<uint64_t>(v) + 1ULL);
                    const int32_t beg = csr_row_ptr[v];
                    const int32_t end = csr_row_ptr[v + 1];
                    for (int32_t edge = beg; edge < end; ++edge) {
                        const int32_t nxt = csr_col_idx[edge];
                        if (nxt >= 0 && nxt < n_targets_total) {
                            next_bitmap[static_cast<size_t>(nxt)] = 1u;
                        }
                    }
                }
            }

            // Stage 3: Deterministic Primitive W2 Gather-Reduce (p 昇順固定、FP32 atomicAdd ゼロ)
            for (int32_t d = 0; d < d_dim; ++d) {
                const int32_t nib_byte_off = d >> 1;
                const int32_t nib_shift = (d & 1) << 2;
                const int32_t blk_idx = d >> 4;
                float acc = 0.0f;
                for (int32_t p = 0; p < n_prim; ++p) {
                    const float eff = prim_eff[static_cast<size_t>(p)] * prim_scales2[static_cast<size_t>(p) * 3u + 2u];
                    if (eff == 0.0f) continue;
                    const uint8_t* rec = prim_pack + static_cast<size_t>(p) * rec_b;
                    const uint8_t* w2_nib = rec + 2u * vec_b;
                    const uint8_t* w2_sc  = rec + 2u * vec_b + nib_b;
                    const int nib = (w2_nib[nib_byte_off] >> nib_shift) & 0x0F;
                    const float sc = fp8_lut[w2_sc[blk_idx]];
                    acc = std::fma(eff * sc, decode_nvfp4_e2m1(nib), acc);
                }
                y_delta[static_cast<size_t>(d)] = acc;
                x_cur[static_cast<size_t>(d)] = std::fma(residual_alpha, acc, x_cur[static_cast<size_t>(d)]);
            }

            // Stage 4: 5 状態オートマトン遷移評価
            AutomatonBoardMetrics bm{};
            if (tick_metrics != nullptr) {
                bm = tick_metrics[tick];
                if (ltm_gap_found != 0u) bm.ltm_gap = 1u;
            } else {
                // 自動算出モード: 残差収束度から疑似信頼度/エントロピーを算出
                float delta_l2 = 0.0f, x_l2 = 0.0f;
                for (int32_t d = 0; d < d_dim; ++d) {
                    delta_l2 += y_delta[static_cast<size_t>(d)] * y_delta[static_cast<size_t>(d)];
                    x_l2 += x_cur[static_cast<size_t>(d)] * x_cur[static_cast<size_t>(d)];
                }
                const float rel = std::sqrt(delta_l2 / std::max(x_l2, 1e-12f));
                const float conf = std::max(0.0f, std::min(1.0f, 1.0f - rel));
                bm.min_conf_q15 = static_cast<uint16_t>(conf * 32767.0f);
                bm.max_entropy_q15 = static_cast<uint16_t>((1.0f - conf) * 32767.0f);
                bm.max_contra_q15 = 0u;
                bm.active_frame_id = 0u;
                bm.active_sense_id = 0u;
                bm.has_prev_frame = 0u;
                bm.ltm_gap = ltm_gap_found;
            }

            const AutomatonState next_st = evaluate_automaton_step(ctrl, bm, active_sig, &rt);
            if (next_st != kStateContinue) {
                break;
            }

            // 次 tick 候補集合 V_{s+1} を昇順ビットマップから決定的に再構築
            if (csr_row_ptr && csr_col_idx) {
                active.clear();
                const int32_t cap = std::min<int32_t>(n_init_active, kMaxActiveCandidatesCap);
                for (int32_t v = 0; v < n_targets_total && static_cast<int32_t>(active.size()) < cap; ++v) {
                    if (next_bitmap[static_cast<size_t>(v)] != 0u) {
                        active.push_back(v);
                    }
                }
                if (active.empty()) {
                    active.assign(init_active_targets, init_active_targets + n_init_active);
                }
            }
        }
        if (out_rt_state) {
            out_rt_state[tok] = rt;
        }
    }
}

}  // namespace l2_automaton
}  // namespace kimi_v7
