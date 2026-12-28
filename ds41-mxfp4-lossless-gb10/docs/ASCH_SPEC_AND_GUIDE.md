# `'ASCH'` v1 — Universal Automaton Scheduler Compiler & Binary Format Specification

**対象実装**:
- コンパイラ本体: [automaton_scheduler_compiler.py](../asch/automaton_scheduler_compiler.py)
- 全 4 モデル一括コンパイラ: [compile_all_4_models_asch.py](../asch/compile_all_4_models_asch.py) / 実例: [all_4_models_summary.json](../asch/compiled_examples/all_4_models_summary.json) & [v8_matrix_summary.json](../asch/compiled_examples/v8_matrix_summary.json)
- C++/CUDA O(1) ローダ (`unit_gpu`): [unit_gpu_v8_asch_mxfp4.cu](../src/unit_gpu_v8_asch_mxfp4.cu) / [unit_gpu_v81_synapse_direct_mxfp4.cu](../src/unit_gpu_v81_synapse_direct_mxfp4.cu)
- V8.1 Synapse-Direct コンパイル済みプラン: [automaton_schedule_gen4_plan.json](../asch/synapse_direct_v81/automaton_schedule_gen4_plan.json) / [automaton_schedule_gen5_10g_plan.json](../asch/synapse_direct_v81/automaton_schedule_gen5_10g_plan.json)

---

## 1. 概要と設計思想（Why `'ASCH'`?）

大規模スパース MoE モデル（DS41-552B / NemoChonk-422B / LingSante-560B / Kimi-3.1-Pro 1T）を `llama.cpp` 上で高速・完全ロスレスに動かす際の最適スケジュールは、**「ハードウェア特性（GPU SM 世代・LPDDR5X/VRAM 帯域・NVMe 実効速度・総メモリ枠）」×「モデル特性（層数・エキスパート数・層別エントロピー・非 MoE 層の空白窓・先読み感度）」の直積**で決まります。

これを人間が手作業で環境変数チューニングする代わりに、**`'ASCH'`（Automaton SCHedule）** は以下の 2 段階コンパイルモデルを採用します：

```text
[初回起動 Self-Profiler] ---> hw_profile.json  (GPU実測帯域 / NVMe帯域 / ロスレス厳密検証)
                                    \
                                     +---> [Automaton Scheduler Compiler (4-Pass)] ---> automaton_schedule.asch (460〜908 B)
                                    /                                              +--> automaton_schedule_plan.json (人間可読)
[モデル層別解析] -----------> model_profile.json (層別エントロピー / ギャップ / 先読み)  +--> automaton_launch.env (起動設定)
```

### 4 つの設計原則
1. **100% ロスレス保証**: 初回プロファイラでスカラー厳密参照との一致（`lossless_verified == 1`, `max_abs_err < 1e-3`）を通過したカーネルパスのみを LUT に採用します。
2. **O(1)・ゼロオーバーヘッド起動**: ランタイムは起動時に `460〜908 B` の固定長バイナリを 1 回読み込むだけ（`< 0.1 ms`）。推論ループ内の判断はすべて配列インデクシング O(1) で完結します。
3. **モデル・GPU 非依存の汎用 IR**: DS41 / NemoChonk / LingSante / Kimi、および GB10 UMA / Orchestra マルチ GPU / RTX 3090〜5090 を同一バイナリ形式で統一記述できます。
4. **オフライン最適化＋オンライン安全弁（閉ループ）**: `'ASCH'` で決定した静的最適計画を基盤としつつ、推論中は `reap_guard_ms` により実 NVMe 遅延が想定を超えた場合のみ自動で先読み本数 `k` を減衰させます。

---

## 2. 4 段コンパイルパス（Compiler Passes）

### Pass 1: Kernel Dispatch Table Synthesis (`dispatch_lut[m = 1..32]`)
* **入力**: `hw_profile.json` の実測カーネル帯域カーブ（`fused_bw_ctas{4,8,16,24,32}_gibs`, `fused_bw_m{2,3,4}_gibs`, `sm`, `lossless_verified`）。
* **処理**:
  1. `m = 1` で最大実効帯域を出す最適な `best_ctas` を決定（例: GB10 では `ctas=16`, `152.6 GiB/s`）。
  2. 各多重度 `m = 1..32` について、`Fused` カーネルの実測帯域と `TensorCore (tc16_v6)` の推定/実測帯域を比較し、**レジスタスピルが発生する `m`（例: GB10 の `m=3: 60.9 GiB/s`, `m=4: 50.6 GiB/s`）を自動除外**して最速カーネル ID を割り当てます。
  3. `lossless_verified == 0` の場合は安全側（`TC16` / `Scalar`）へ自動フォールバックします。
* **Kernel ID 定義**:
  * `0` (`kKernelScalar`): 汎用スカラー厳密参照カーネル
  * `1` (`kKernelFusedV70`): 単一パス・レジスタ直結融合カーネル（32 B `FusedExpertJob`）
  * `2` (`kKernelTc16V6`): Blackwell TensorCore FP8×MXFP4 タイルカーネル（高多重度 `m >= 3` 向け）

### Pass 2: Per-Layer Non-Uniform Cache Quota Solver
* **入力**: `model_profile.json` の各層指標（優先順: `opt_slots_5205` → `rec_vram_slots_at_9089` → `eff_rank^1.35` → `norm_entropy^2.0`）と総キャッシュ予算 `total_slots = floor(cache_gib / expert_bytes)`。
* **処理**:
  1. 最小保証枠 `min_floor = max(4, floor(0.35 * avg_slots))` と上限 `n_experts` の範囲で各層の理想枠を比例配分し、**最大剰余法（Largest Remainder Method）** で厳密に `sum(quota[il]) == min(total_slots, n_layers * n_experts)` を満たす整数解を求めます。
  2. 平均枠 `avg_q` に対する比率 `ratio = quota[il] / avg_q` から、各層の **2-bit CLOCK 保護ティア（`init_ref`）** を決定します：
     * **`BOOST` (`ratio >= 1.12`)** → `init_ref = clock_max_ref`（既定 `3`: 最も追い出されにくい）
     * **`NEUTRAL` (`0.88 < ratio < 1.12`)** → `init_ref = min(clock_max_ref, 2)`
     * **`SHRINK` (`ratio <= 0.88`)** → `init_ref = 1`（余剰枠を早期に BOOST 層へ譲る）
  3. 起動時の `'HOTM'` プリロードもこの `quota[il]` と `init_ref[il]` に従って充填されます。

### Pass 3: Automaton Gap & Lookahead Schedule Synthesis
* **入力**: 実測 NVMe 帯域 `nvme_bw_gibs`, ラップ空白窓時間 `wrap_gap_ms`, 層ごとの非 MoE サブレイヤ時間 `non_moe_gap_ms_per_layer[il]`, 層ごとの Rank-64 先読みリフト `neural_gain_pt`。
* **処理**:
  1. **Wrap Gap 先読み予算（安全率 65%）**:
     `wrap_k = clamp(floor(0.65 * wrap_gap_ms * 1e-3 * nvme_bw_gibs / expert_gib), 1, 6)`
     （これにより `reap` 待ちを `<= 5.0 ms` に抑制）。
  2. **L0 常駐率による `LV69` 自動切替**:
     `l0_residency = quota[0] / n_experts` が `0.38` 未満（タイトな VRAM 構成: LingSante / Kimi 等）なら `use_lv69_on_wrap = True`（Rank-64 先読み優先）、`0.38` 以上（GB10 94.5 GiB 等）なら全層高頻度先読み (`FreqGap`) を選択。
  3. **非 MoE 層ギャップの自動活用**:
     NemoChonk の GDP/DSA 層や LingSante の 8 層ごとの Full MLA 層のように `non_moe_gap_ms` が大きく、かつ `0.60 * gap_ms * nvme_bw >= 1 expert` を満たす高速 NVMe RAID0 環境では、自動的に `pf_mode = kPfAsyncNextLayer (3)` を割り当てます（低速単発 NVMe では無駄な詰まりを防ぐため自動で `0` に抑止）。
  4. **Miss バッチサイズ決定**: `nvme_bw_gibs >= 3.5` なら `miss_batch_exps = 4`、それ未満なら `2`。

### Pass 4: Code Emission & Invariants
以下の 3 ファイルを出力し、コンパイル時アサーションで不変条件を検証します：
- `assert sum(quota_slots) == min(total_slots, n_layers * n_experts)`
- `assert all(0 <= pf_target_layer < n_layers)`
- `assert all(0 <= pf_budget_k <= 8)`

出力物：
1. `automaton_schedule.asch` — C++/CUDA ランタイムが直接読み込む固定長リトルエンディアンバイナリ
2. `automaton_schedule_plan.json` — 全層枠・LUT・ティア分類の人間可読ダンプ
3. `automaton_launch.env` — `source` するだけで起動できる環境変数スクリプト

---

## 3. `'ASCH'` v1 バイナリフォーマット仕様（Little-Endian）

総サイズ = **`40 + 132 + 8 × n_layers = 172 + 8 × n_layers` バイト**

### 3.1 ヘッダ（Offset `0..39`, 40 バイト, `struct.pack("<9If", ...)`）

| Offset | サイズ | 型 | フィールド名 | 内容 |
|---:|---:|---|---|---|
| `0` | 4 B | `uint32_t` | `magic` | `0x48435341`（ASCII `'ASCH'` リトルエンディアン） |
| `4` | 4 B | `uint32_t` | `version` | `1` |
| `8` | 4 B | `uint32_t` | `n_layers` | MoE 層数（DS41=40, NemoChonk=36, LingSante=68, Kimi=92） |
| `12` | 4 B | `uint32_t` | `n_experts` | 1 層あたりエキスパート数（384 / 512 / 896） |
| `16` | 4 B | `uint32_t` | `total_slots` | ExactPool 総スロット予算 |
| `20` | 4 B | `uint32_t` | `miss_batch_exps` | 非同期 Miss 読込バッチ本数（2 または 4） |
| `24` | 4 B | `uint32_t` | `wrap_pf_k` | `L_last -> L00` 空白窓での初期先読み本数 |
| `28` | 4 B | `uint32_t` | `clock_max_ref` | 2-bit CLOCK 最大保護カウンタ（既定 `3`） |
| `32` | 4 B | `uint32_t` | `flags` | bit 0: `use_lv69_on_wrap` (1=Rank-64 優先, 0=Freq-Gap) |
| `36` | 4 B | `float` | `reap_guard_ms` | 閉ループ先読み減衰を発動する `reap` 上限（既定 `5.0 ms`） |

### 3.2 Kernel Dispatch LUT（Offset `40..171`, 132 バイト = `33 × 4 B`）
添字 `m = 0..32`（1 エキスパートを共有するトークン数 `m`、`m=0` は未使用）ごとに `struct.pack("<BBH", ...)`:

| Offset | サイズ | 型 | フィールド名 | 内容 |
|---:|---:|---|---|---|
| `+0` | 1 B | `uint8_t` | `kernel_id` | `0=Scalar`, `1=FusedV70/71/72b`, `2=TC16_v6` |
| `+1` | 1 B | `uint8_t` | `ctas_per_exp` | 1 エキスパートあたりの CTA 分割数（例: `16`） |
| `+2` | 2 B | `uint16_t` | `pad` | アライメント予約 (`0`) |

### 3.3 層別スケジュール表（Offset `172..`, `n_layers × 8 B`）
MoE 層 `il = 0..n_layers-1` ごとに `struct.pack("<HBBHBB", ...)`:

| Offset | サイズ | 型 | フィールド名 | 内容 |
|---:|---:|---|---|---|
| `+0` | 2 B | `uint16_t` | `quota_slots` | 層 `il` の不均等キャッシュ割当枠数 |
| `+2` | 1 B | `uint8_t` | `init_ref` | 層 `il` の 2-bit CLOCK 初期保護度（`3=BOOST, 2=NEUTRAL, 1=SHRINK`） |
| `+3` | 1 B | `uint8_t` | `pf_mode` | `0=None`, `1=FreqGap`, `2=NeuralLV69`, `3=AsyncNextLayer` |
| `+4` | 2 B | `uint16_t` | `pf_target_layer` | 先読み対象層番号（`0..n_layers-1`） |
| `+6` | 1 B | `uint8_t` | `pf_budget_k` | 層 `il` での先読み本数上限 (`0..8`) |
| `+7` | 1 B | `uint8_t` | `flags` | bit 0: `use_lv69_head` (1=Rank-64 ヘッド使用) |

### 3.4 C/C++ 対応構造体
```cpp
struct AschHeader {
    uint32_t magic, version, n_layers, n_experts, total_slots;
    uint32_t miss_batch_exps, wrap_pf_k, clock_max_ref, flags;
    float    reap_guard_ms;
};
struct AschKernelEntry { uint8_t kernel_id, ctas_per_exp; uint16_t pad; };
struct AschLayerEntry  { uint16_t quota_slots; uint8_t init_ref, pf_mode; uint16_t pf_target_layer; uint8_t pf_budget_k, flags; };
```

---

## 4. C++/CUDA ランタイム連携（`unit_gpu`）

環境変数 `LLAMA_UNIT_GPU_AUTOMATON_SCHED=/path/to/automaton_schedule.asch` を指定すると、`ensure_residual_pack_ready()` 内の起動パスで `load_v70_asch_schedule()` が自動実行され、以下の箇所へ即時反映されます：

1. **融合ディスパッチ (`dispatch_v70_fused_experts`)**: 多重度 `m=1..4` ごとに `s.asch_kernel_ctas[m]` と `fused_max_m` を O(1) 参照して起動。
2. **起動時 `'HOTM'` プリロード**: 各層の読込上限を `s.asch_layer_quota[il]` で制御し、`BOOST` 層へ優先配備。
3. **2-bit CLOCK 置換・登録**: 新規ロードおよびプリロード時の初期保護度を `s.asch_layer_init_ref[il]` で設定（`BOOST=3` で追い出し保護、`SHRINK=1` で早期解放）。
4. **閉ループ `reap` ガード**: ライブの `stat_gap_pf_reap_ms > s.asch_reap_guard_ms` を検知すると `gap_prefetch_k` を自動で `-1` 減衰。

---

## 5. 全 4 対象モデルでのコンパイル実例（検証済み）

| モデル | ターゲット機 | キャッシュ枠 | バイナリ | Kernel LUT | BOOST / SHRINK 層 | Wrap 先読み |
|---|---|---:|---:|---|---:|---|
| **DeepSeek-V4.1-Flash-1214 (552B)** | 1× GB10 (94.5G) | 5,376 | **492 B** | `fused m<=2, ctas=16` | 7 / 6 層 | `k=2..3`, FreqGap |
| **NemoChonk-Flash-422B-A24B** | 1× GB10 (94.5G) | 6,451 | **460 B** | `fused m<=2, ctas=16` | 8 / 11 層 | `k=3`, FreqGap |
| **LingSante-3.1-flash (560B)** | Orchestra (96G) | 6,144 | **716 B** | `fused m<=4, ctas=16` | 4 / 9 層 | `k=6`, **LV69** |
| **Kimi-3.1-Pro (1T / 2.78T)** | Orchestra (136G) | 9,421 | **908 B** | `fused m<=4, ctas=16` | 22 / 54 層 | `k=6`, **LV69** |

---

## 6. クイックスタート（CLI 実行例）

```bash
# 1. 単一モデルの 'ASCH' バイナリをコンパイル
python3 experiments/ds41_tieq_delta_proto/automaton_scheduler_compiler.py \
  --hw-profile experiments/ds41_tieq_delta_proto/automaton_hw_profile_v70_gb10.json \
  --model-profile experiments/ds41_tieq_delta_proto/ds41_per_layer_allocation.json \
  --cache-gib 94.5 \
  --out-dir experiments/ds41_tieq_delta_proto/asch_compiled/ds41_gb10

# 2. 全 4 対象モデルを一括コンパイル
python3 experiments/ds41_tieq_delta_proto/compile_all_4_models_asch.py

# 3. コンパイル済み環境変数を読み込んで llama-server を O(1) 起動
source experiments/ds41_tieq_delta_proto/asch_compiled/ds41_gb10/automaton_launch.env
```

---

## 7. Credits & Clean-Room Audit（謝辞・着想元の明記とクリーンルーム監査）

`'ASCH'` コンパイラおよび `llama.cpp` 向け `unit_gpu` ランタイム（`v6.7〜v7.3`）はすべて独自実装（コード流用なし）です。公開プロジェクト・先行研究からの着想元は以下の通りです：

- **[`llama.cpp` / `ggml`](https://github.com/ggml-org/llama.cpp)**: 基盤推論エンジン・GGUF・CUDA バックエンド・OpenAI 互換サーバ。
- **[`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast) (MIT License)**: (1) 層別不均等ホットエキスパート枠配分（`CAP_PROFILE=routed`）、(2) 実モデルルータ重みによるゼロショット次層先読み（`DS41_OFFLOAD_ROUTER_PRED` → 独自 `'ZR72'` へクリーンルーム実装）、(3) ゼロショット予測の低再現率スキップ層（`L0, L1, L15, L16`）の知見から着想を得ています。全 809 ソースファイルと `unit-gpu-r822.v73.cu` の自動照合により、共通関数名 0 件・独自ロジックの連続 3 行一致 0 件を確認済みです。
- **先行研究**: AdapMoE (2024), MoE-Infinity (2024), HOBBIT (2024)（層別不均等キャッシュ配分）／ Pre-gated MoE (ISCA 2024), Fate (2025), ProMoE (2024)（次層ルータ先読み）／ S3-FIFO (SOSP 2023)（頻度ゲート昇格保護）。
