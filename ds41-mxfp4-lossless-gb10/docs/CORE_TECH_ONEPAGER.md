# DS41-552B Pure MXFP4 100% Lossless Engine on Single NVIDIA GB10 — Core Technology One-Pager

> **Target**: 552B MoE (`DeepSeek-V4.1`, **271 GiB** unmodified 4-bit MXFP4 pack, 40 MoE layers × 384 experts = 15,360 experts) running **100% lossless** on a single **NVIDIA GB10 (128 GiB UMA, Blackwell SM121, Gen4 NVMe 4.9 GiB/s)** with **`Swap = 0 B`**.

---

## 1. 全体アーキテクチャ（1枚図）

```mermaid
flowchart LR
  subgraph AUTO["1. オートマトン帯域ギャップ・スケジューラ (v6.7)"]
    S0["S0: HIT 実行\nNVMe 空白検知 → 層内先読み\n(intra_gap_pf)"]
    S1["S1: MISS 細粒度パイプライン\n3〜4 本単位 io_uring ∥ GPU\n(miss_batch_exps)"]
    S2["S2: 2相遅延アンピン\n層末尾同期を排除\n(det_gap_sched)"]
    S3["S3: L39→L0 空白窓先読み\nlm_head+DSpark 中に全40層先読み\n(gap_pf_k=5..8)"]
    S0 --> S2
    S1 --> S2
    S2 -->|"L0..L38"| S0
    S2 -->|"L39完了"| S3
    S3 -->|"次ステップ L0"| S0
  end

  subgraph MEM["2. 128 GiB UMA ゼロコピー階層 (Swap=0 B)"]
    NVME["Gen4 NVMe 4.9 GiB/s\n271 GiB 無改変 MXFP4 Pack\n(O_DIRECT + io_uring 2リング)"]
    POOL["91.5 GiB Exact Hot-Expert Pool\n5,205 / 15,360 experts (33.9%)\n2-bit 飽和 CLOCK-LRU (ref:0..3)\nPrefill Bypass + 頻度ゲート"]
    BANK["ダブルバッファ転送バンク\n(8 KiB 整列 / 低頻度ミス直接実行)"]
    NVME -->|"非同期先読み / 昇格"| POOL
    NVME -->|"単発ミス・Prefill"| BANK
  end

  subgraph KERNEL["3. Blackwell SM121 モデルカーネル & 厳密投機検証"]
    TC["MXFP4×MXFP8 Tensor Core\nkernel_quantize_x_mxfp8_v6\nkernel_mxfp4_gate_up_tc16_v6\nkernel_mxfp4_down_tc16_v6"]
    FUSED["単一トークン融合カーネル\nkernel_mxfp4_residual_add_t1_fused\n(Warp-Shuffle FP4 LUT)"]
    SPEC["DSpark (DFlash) 厳密ロスレス投機\nblock_size=5 先読み → 無改変 MXFP4 検証\n1回の重み読込を 5 トークンで償却"]
    TC --> SPEC
    FUSED --> SPEC
  end

  POOL --> TC
  POOL --> FUSED
  BANK --> TC
  BANK --> FUSED
  AUTO -.->|"空きバス・SM 予測制御"| NVME
  AUTO -.->|"キャッシュ保護・昇格制御"| POOL
```

---

## 2. コア技術の 4 本柱

### ① オートマトン帯域ギャップ・スケジューラ（Automaton Gap Scheduler）
推論サイクル内の **「GPU SM が計算していて NVMe バスが空いている窓」** と **「NVMe が転送していて層末尾の同期待ちが発生する窓」** を状態遷移（オートマトン）としてモデル化し、空き時間ゼロを目指します。

| 状態 / 機構 | 狙い（回収する空きリソース） | 実装詳細 |
|---|---|---|
| **L39→L0 空白窓先読み (`gap_prefetch_k`, `gap_pf_all_layers`)** | `lm_head`・サンプリング・`DSpark` 5-token ドラフト生成の間、**Gen4 NVMe バス（4.9 GiB/s）は完全に遊休** | 独立した `io_uring` リング (`pf_ring`) から全 40 層の高頻度未駐在エキスパートを最大 `K=5..8` 本非同期プリフェッチ。未満杯のウォームアップ時も退去コストゼロで事前充填 |
| **層内空白窓先読み (`intra_gap_pf`)** | ある層で全エキスパートが UMA ヒット（`miss=0`）した瞬間、**その層の GPU 計算中に NVMe バスが空く** | GPU が当該層を実行している裏で、`il+2 .. il+5` 層の次期ホット候補を `pf_ring` へ 1 本先行投入し、完了した CQE だけ非ブロッキング回収 (`try_reap_gap_prefetch`) |
| **細粒度 Miss パイプライン (`miss_batch_exps`)** | 1 層内の全ミス読込完了を待つと GPU SM が遊休する | ミスエキスパートを **3〜4 本単位**のミニバッチに分割し、先頭バッチが NVMe から届いた瞬間に GPU カーネルを起動して後続の `io_uring` 読込と完全オーバーラップ |
| **2相遅延アンピン (`det_gap_sched`)** | 層末尾ごとの `cudaStreamSynchronize` が CPU/GPU パイプラインにバブルを作る | ピン留めスロットの解放を次層開始まで遅延させる 2 相管理により、層間の同期ストールを隠蔽 |

---

### ② 空きメモリ・UMA 帯域の最適配分（2-bit 飽和 CLOCK-LRU & Swap 0 B）
552B モデルの 271 GiB 重みを 128 GiB UMA に収めるため、**OS ページキャッシュ二重コピーを完全排除**しつつヒット率を最大化します。

- **Zero-Copy UMA + `O_DIRECT` + `io_uring`**: 8 KiB 整列の匿名 `mmap` プールに直接 `O_DIRECT` 読込することで OS ページキャッシュ膨張を防ぎ、**`Swap = 0 B`** を厳守。
- **91.5 GiB Exact Hot-Expert Pool**: 全 15,360 エキスパートのうち **`5,205` エキスパート（33.9%, `18.00 MiB/exp`）** を無改変 4-bit MXFP4 のまま GPU 可視 UMA に常駐。
- **2-bit 飽和 CLOCK-LRU (`clock_max_ref=3`)**: 従来の 1-bit CLOCK（0/1）では 1 回のスキャンで重要エキスパートが追い出される問題を解消。ヒットごとに `ref_bit` を `0 → 1 → 2 → 3` と飽和加算し、頻出エキスパートを強く保護。
- **Prefill Bypass & 頻度ゲート (`prefill_bypass_admit`, `min_admit_freq`)**: Prefill（`tc >= 8`）や単発ミス（低頻度エキスパート）はダブルバッファ転送バンクから直接実行してプールへ昇格させず、キャッシュスラッシングを防止。

---

### ③ Blackwell SM121 モデルカーネル（100% 無改変 MXFP4）
重みフォーマットを一切改変せず（4-bit MXFP4 厳密）、トークン数 `tc` に応じて SM 稼働率が最大になるカーネルを自動選択します。

- **バッチ／投機検証向け Tensor Core W4A8 (`tc16_v6`)**:
  - `kernel_quantize_x_mxfp8_v6`: 入力活性値を 32 要素ブロック単位でオンザフライ MXFP8 量子化。
  - `kernel_mxfp4_gate_up_tc16_v6` / `kernel_mxfp4_down_tc16_v6`: Blackwell SM121 のブロック・スケール付き **MXFP4×MXFP8 Tensor Core MMA** を直接駆動し、投機検証時の複数トークン並列計算で SM 演算性能を最大化。
- **単一トークン融合カーネル (`kernel_mxfp4_residual_add_t1_fused`)**:
  - `tc == 1` のデコードでは、Gate / Up / SiLU / Down を 1 カーネルに融合し、ワープシャッフル（`__shfl_sync`）FP4 LUT で共有メモリ・グローバルメモリ往復を削減。
- **ダブルバッファ・ストリーミング (`kernel_mxfp4_residual_add`)**:
  - GPU がバンク `b^1` を計算している間に `io_uring` がバンク `b` へ次の 8 KiB レコードを充填するピンポン構成で、キャッシュミス時にもバス帯域を使い切る。

---

### ④ 厳密ロスレス投機デコード（DSpark / DFlash `block_size=5`）
- **1 回の NVMe / UMA エキスパート読込を最大 5 トークンで償却**: 軽量な `DSpark` ドラフタ（`~5 GiB`）が 5 トークン先読みし、無改変 4-bit MXFP4 ターゲットが 1 回のフォワードパス（`tc = 5`）で一括検証。
- **数学的 100% ロスレス保証**: 受理判定はすべて無改変 4-bit MXFP4 ターゲットのロジットに基づき、近似量子化や出力妥協を一切行わない。
- **空き SM の活用**: 単一トークンデコード（`tc=1`）ではメモリ帯域律速で遊休しがちな Blackwell SM を、`tc=5` 一括検証＋Tensor Core W4A8 実行へ変換することで、同じメモリ／NVMe 転送量あたりの生成トークン数を数倍に引き上げる。

---

## 3. ハードウェア資源の有効活用まとめ

| 資源 | 従来ボトルネック | 本エンジンでの回収アプローチ |
|---|---|---|
| **Gen4 NVMe バス (`4.9 GiB/s`)** | `lm_head`・`DSpark`・Hit 層で遊休し、Miss 層でのみ詰まる | **オートマトン空白窓先読み**（`L39→L0` 全40層 + `miss=0` 層内先読み）でバス稼働を平準化 |
| **128 GiB UMA メモリ** | 271 GiB モデルが収まらずスワップ発生・キャッシュ汚染 | **`O_DIRECT` ゼロコピー + 91.5 GiB 2-bit 飽和 CLOCK-LRU + Prefill Bypass** で `Swap=0 B` |
| **Blackwell SM121 演算器** | `B=1` デコードは帯域律速で SM が遊休、層末尾同期でストール | **DSpark `block_size=5` 一括検証 + SM121 MXFP4×MXFP8 TC + 2相遅延アンピン + 細粒度 Miss バッチ** |

---

## 4. 実測ベンチマーク結果（1 × NVIDIA GB10 / 内蔵 Gen4 NVMe / `Swap = 0 B`）

6 本の標準プロンプト（日本語歴史・富士山・GSM8K・Python コード・医療問診・承久の乱、`temperature=0.0`、100% 無改変 4-bit MXFP4）を `llama.cpp` パッチ版で実測：

| エンジン世代 | 設定（Cache / DSpark / `p_min`） | COLD 総合 | WARM 総合（E2E） | ドラフト採択率 | 個別ピーク | NVMe 実効 / `gap_pf` 的中 |
|---|---|---:|---:|---:|---:|---|
| **v6.7（修正前）** | `91.5G` / `Q2_K` / `0.35` | `3.86 tok/s` | `7.89 tok/s` (`6.83`) | `69.4%` | `9.03 tok/s` | `3.7 GiB/s` / `70.9%` (`reap 619.6ms`) |
| **v6.8 Async Hit∥Miss** | `95.0G` / `Q2_K` / `0.70` | `8.92 tok/s` | `9.37 tok/s` (`8.19`) | `86.7%` | `11.02` (COLD) / `10.94` (WARM) | `4.84 GiB/s` / `77.3%` (`reap 6.4ms`) |
| **v6.9 Pillar 1（Fast-CPU-Group＋不均等 Hot Manifest `'HOTM'`・推奨）** | **`94.5G` / `Q2_K` / `0.70` + `HOTM 3200`** | **`9.26 tok/s`** | **`9.62 tok/s`** (**`8.38`**) | **`88.9%` / `87.1%`** | **`11.56 tok/s`** (`ja_jokyu` WARM) | **`4.73–4.90 GiB/s` / `77.7%` (`reap 3.1ms`)** |
| **v6.9 Pillar 1+2（`L39→L0` 空白窓専用 Rank-64 `'LV69'`）** | `94.5G` / `Q2_K` / `0.70` + `HOTM 3200` + `LV69 (INTRA=0)` | `9.14 tok/s` | `9.33 tok/s` (`8.11`) | `87.2%` / `87.6%` | `10.83 tok/s` (`ja_fuji` WARM) | `4.78 GiB/s` / **`neural 94.1% (381/405)` (`reap 11.1ms`)** |

- **モデル同梱 Rank-64 先読みルータヘッド (`'LV69'`, `26.93 MiB` FP16, GB10 上で `30.3s` 学習・80/20 時系列ホールドアウト検証)**:
  - 全層平均 `L0..L38 → L+1`: P@4 **`65.7%`** vs 頻度ベースライン `42.9%` (**`+22.8 pt`**), R@8 `45.4%` vs `27.9%`
  - ゼロショット予測がスキップする層 (`L0, L1, L15, L16`): P@4 **`63.9%`** vs `37.2%` (**`+26.7 pt`**, `L0→L1` は `64.7%` vs `32.9%` で約 2 倍)
  - `L39 → L0` 空白窓跨ぎ: P@4 **`55.7%`** vs `39.5%` (**`+16.2 pt`**)
  - 実推論ライブ的中率: `L39→L0` 空白窓専用 (`INTRA=0`) で **`94.1%` (`381 / 405`)**、`reap = 11.1 ms`（層内同期 `INTRA=1` は `83.7%` ながら `reap = 4416 ms` のため非推奨。単機 GB10 94.5G では `L0` の 47% が `'HOTM'` で既に常駐するため Pillar 1 単体が最速 `9.62 tok/s`、より狭い VRAM 帯では `'LV69'` が効く）
- **層別不均等キャッシュ配分プロファイル（増枠層 `BOOST` / 減枠層 `SHRINK`）**:
  - **DS41-552B（40 層・40,440 実トレースから厳密最適解を算出）**:
    - **増枠 (`BOOST`, +12%〜+51%)**: **`L00 (+50.6%, 196枠)`**, **`L19 (+39.1%, 181枠)`**, **`L01 (+23.7%, 161枠)`**, **`L03 (+14.5%)`**, **`L11 (+13.7%)`**, **`L02 (+12.2%)`**, **`L13 (+12.2%)`**（高エントロピー `H_norm=0.87–0.92`・上位33%被覆率が低いため増枠の限界ヒット利得が最大）
    - **減枠 (`SHRINK`, -12%〜-18%)**: **`L25 (-17.8%, 107枠)`**, **`L07 (-17.0%)`**, **`L29 (-16.2%)`**, **`L35 (-16.2%)`**, **`L06 (-15.5%)`**, **`L28 (-13.9%)`**（既に上位33%で 82–86% をカバーし余剰枠の限界利得が低い）
  - **LingSante-3.1-flash（68 MoE 層 `L04..L71`・512 experts・ルータ重み SVD＋`expert_bias` 解析）**:
    - **増枠 (`BOOST`)**: 中盤前段の広分散帯 **`L15, L19–L23`**（`eff_rank=247–262`）および SwiGLU クランプ出力境界 **`L66–L71`**（`eff_rank=246–257`, `bias_std` が通常の約 10 倍）
    - **減枠 (`SHRINK`)**: 中盤後段の超集中コア帯 **`L33–L43`**（`eff_rank=202–213`）および先頭 MoE 層 **`L04`**
    - **Rank-64 先読み重点層**: 8 層ごとの Full MLA 境界 **`L15, L23, L47, L55, L71`**
  - **NemoChonk-Flash（422B / 36 MoE 層 + 56 非 MoE 層）**: 40 層の線形アテンション (GDP)・12 層の疎アテンション (DSA)・4 層の Dense 層が 36 MoE 層の間に挟まるため、全非 MoE サブレイヤ区間がオートマトンの先読み空白窓になる（チェックポイント配備先: Orchestra SSD RAID `/mnt/nvme0/`）
- **位置づけ**: `llama.cpp` / GGUF / OpenWebUI の既存エコシステムをそのまま保ちながら、128 GiB UMA 単機およびマルチ GPU サーバ（Orchestra 等）で超大規模スパース MoE を **汎用カーネル＋オートマトン資源配分** で実用速度へ引き上げるパッチ。
- **対象モデル群（汎用カーネル共通対応）**:
  - **DeepSeek-V4.1-Flash-1214 (`DS41-552B`)**: 552B MoE（40 層 × 384 experts, top-8, ネイティブ MXFP4 `271 GiB`, DSpark 投機）
  - **Kimi-K2.5 (`Kimi 1T`)**: ~1T MoE（384 experts, マルチ GPU / DRAM キャッシュ＋NVMe ストリーミング）
  - **NemoChonk-Flash (`NemoChonk-Flash-422B-A24B-Preview` / Mistral 5 Flash)**: 422B / 24B active マルチモーダル MoE（512 routed experts, top-10, ネイティブ MXFP4, 1M context, 内蔵 MTP）
  - **LingSante-3.1-flash (`560B MoE`)**: 560B 医療・推論特化 MoE（`LingSante-3.1-air-VL` 125B SSM ハイブリッドドラフタ連携）
- **SSD 負荷**: 生成中平均 `~2.5〜3.5 GiB/s`（100% リードオンリー・書き込み `0 B/s`・連続読込時 NVMe 温度 `39.8 °C`）。

---

## 4.5 First-Run Lossless Self-Profiler + Automaton Scheduler Compiler (`'ASCH'` v1, 2026-12-26 実測)

初回インストール／起動時のハードウェア実測プロファイルから、ゼロオーバーヘッドの実行計画バイナリ（`'ASCH'` v1）を自動合成するコンパイラパイプラインを実装・実機検証しました。

1. **初回ロスレス・セルフプロファイラ (`v7.0c`)**:
   - スカラー厳密参照との一致確認（**`lossless_verified=1`, `max_abs_err = 1.49e-08`**）を通過したカーネルのみ採用。
   - 単一パス FP32 `__shfl_sync` 融合カーネル (`kernel_mxfp4_expert_fused_v70`, 32B/expert 記述子) が GB10 上で **`151.2 GiB/s` (`ctas=16`, `m=1`)** / **`122.0 GiB/s` (`m=2`)** を達成（従来の `tc16_v6` `m=1` 約 `55 GiB/s` の **2.75 倍**）、レジスタスピルする `m>=3` (`41.3 GiB/s`) は自動除外して `fused_max_m=2` を選択。
2. **Automaton Scheduler Compiler (`automaton_scheduler_compiler.py` → `'ASCH'` v1 バイナリ)**:
   - 4 段パス（Pass 1: `m=1..32` カーネル LUT 合成 / Pass 2: 層別不均等スロット配分＆2-bit CLOCK 保護度 `BOOST=3/NEUTRAL=2/SHRINK=1` / Pass 3: 空白窓＆Rank-64 先読み状態遷移表 / Pass 4: `460〜908 B` の固定長 `'ASCH'` バイナリ＋起動 `.env` 出力）を全 4 対象モデルへ共通適用。
   - 1× DGX Spark GB10 での 6 プロンプト実機ベンチ（`492 B` の `automaton_schedule.asch` から O(1) 起動・100% ロスレス・`Swap = 0 KiB`）:
     - **`v7.0c` (`'ASCH'` 492 B + FP32 `__shfl_sync` 151 GiB/s)**: COLD `9.46` / WARM `9.76`（同一文脈 `WARM_math` **`28.35 tok/s`**, `181.3 ms/step`）
     - **`v7.2b` 最新最高記録（`m=1: 152.1 GiB/s, m=2: 142.4 GiB/s, max_abs_err=1.77e-08` + 2 ストリーム `Fused ∥ TC16` + ゼロショット全トークン次層ルータ `'ZR72'` `k=1, min_votes=2` 的中率 `87.0%` (`3,666/4,216`) + `HOTM 4,800` + `n_max=8, p_min=0.35`）**:
       - 6 分野切替 **COLD `9.68` / WARM `9.93 tok/s`（WARM E2E `8.53 tok/s`）**（`ja_fuji COLD 12.13`, `ja_history WARM 10.20`, `ja_jokyu WARM 11.68`）
       - 同一文脈連続会話 **英語 `25.94〜28.35 tok/s` / 日本語 `19.09 tok/s`**（100% ロスレス・`Swap = 0 B`）
   - 関連ドキュメント: [ASCH_SPEC_AND_GUIDE.md](ASCH_SPEC_AND_GUIDE.md) / [gb10_mxfp4_v70c_block_diagram.png](gb10_mxfp4_v70c_block_diagram.png) / [gb10_mxfp4_improved_timing_chart.png](gb10_mxfp4_improved_timing_chart.png)

---

## 5. Credits & Acknowledgments（謝辞・先行研究および着想元の明記）

本プロジェクトの `llama.cpp` 向けパッチ実装はすべて独自実装（コード流用なし）ですが、以下の公開プロジェクトおよび先行研究から重要な着想・比較軸を得ています：

- **[`llama.cpp` / `ggml`](https://github.com/ggml-org/llama.cpp)**: 基盤となる推論フレームワーク、GGUF フォーマット、CUDA バックエンド、OpenAI 互換サーバ。
- **[DeepSeek AI (`DeepSeek-V4.1-Flash-1214` / `DSpark`)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**: 無改変 4-bit MXFP4 モデル重みおよび DFlash ブロック並列ドラフタ。
- **[`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast) (MIT License)**: 以下の 3 点の設計アイデア・知見から重要な着想を得ています（コード流用はゼロ：全 809 ソースファイルとのクリーンルーム照合済み、共通関数名 0 件、独自ロジックの一致 0 件）：
  1. 層ごとの不均等なホットエキスパート枠配分（`CAP_PROFILE=routed`）の有効性
  2. 実モデルの次層ルータ重みを直接適用するゼロショット次層先読み（`DS41_OFFLOAD_ROUTER_PRED` → 当エンジンでは全トークン一括 GPU 投票 `min_votes=2`・`k=1` 層幅一致・2-Hop `L→L+2` フォールバックを備えた独自 `'ZR72'` としてゼロから実装）
  3. ゼロショット次層ルータ予測における低再現率スキップ層（`L0, L1, L15, L16`）の課題分析（本プロジェクトからの `L39→L0/L1` 空白窓先読みフィードバックパッチは [scripts/](../scripts/) および [src/unit_gpu_v81_synapse_direct_mxfp4.cu](../src/unit_gpu_v81_synapse_direct_mxfp4.cu) にて MIT ライセンスで提供）
- **キャッシュ置換・頻度ゲートに関する先行研究**:
  - **S3-FIFO** (Yang et al., SOSP 2023): 1 回限りの通過要素（one-hit wonders）がホット領域を追い出すキャッシュスラッシングを防ぐ頻度ゲート昇格の考え方（`v7.3` の `LLAMA_UNIT_GPU_FREQ_GATE_ADMIT=1` に応用）。
- **層別不均等キャッシュ配分に関する先行研究**:
  - **AdapMoE** (*Adaptive Sensitivity-based Expert Caching and Prefetching for MoE*, 2024): 層ごとのキャッシュヒット感度に基づく不均等枠配分と非同期先読み。
  - **MoE-Infinity** (Xue et al., 2024): 活性化の偏りに基づくシーケンス・層単位のエキスパートキャッシュ管理と先読み。
  - **HOBBIT** (Tang et al., 2024): エキスパート重要度に応じた混合精度キャッシュと階層的プリフェッチ。
- **次層エキスパート先読み・軽量ルータ予測に関する先行研究**:
  - **Pre-gated MoE** (Hwang et al., ISCA 2024): 前層の隠れ状態から次層のエキスパートを先行予測し、転送と計算をオーバーラップする設計。
  - **Fate** (2025) / **ProMoE** (2024): 層間の隠れ状態類似性や軽量学習予測器を用いた次層ルーティング先読み（ゼロショット予測が効きにくい浅層・遷移層への対処）。


