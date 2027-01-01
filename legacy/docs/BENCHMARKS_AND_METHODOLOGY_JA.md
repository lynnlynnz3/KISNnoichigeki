# 速度・精度の測定方法と実測結果まとめ

[🇬🇧 English](BENCHMARKS_AND_METHODOLOGY_EN.md) · ← [日本語トップガイド](../README_JA.md) · 📘 [なぜ動くか・ECC精度回復 図解](HOW_IT_FITS_AND_RUNS_JA.md) · [`ds41-trellis-v2` (DeepSeek 552B)](../ds41-trellis-v2/README_JA.md) · [`kimi-k31-pro-gb10` (Kimi 2.78T)](../kimi-k31-pro-gb10/README_JA.md)

このページでは、**KISNnoichigeki に掲載しているすべての速度・精度数値を「どのような手順・条件で測定したか」** を透明に説明し、未編集の生ログへのリンク付きで全実測結果をまとめています。

> **誠実な検証契約（Honest Verification Contract）**：
> - `KTR4`（`ECC-KTR4`）は **適応的混合精度（Adaptive Mixed-Precision）推論** であり、全トークンのビット完全一致（Lossless）を数学的に保証するものではありません。
> - **ロジット一致指標**（Top-1 一致率・Mean KL）と、**実タスク正答率**（GSM8K・LiveCodeBench・AIME 2024・Python 実行・33 問監査）は明確に分離して報告します。
> - **強みだけでなく現在の課題**（Kimi 低ビット MoE 下での Python 実行 `1/9〜2/9`、`1× DGX Spark` All-in-One 同居時の日本語 UMA 圧迫など）も生ログと併せてそのまま開示しています。

---

## 1. 速度（`tok/s`）の測定方法

### 1-1. コストを隠さない 4 つの分離指標
すべてのベンチマークで、以下の 4 指標を混ぜずに別々へ計測・記載しています：
1. **定常デコード速度（Decode `tok/s`）**：プロンプト処理完了後の `生成トークン数 / デコード経過秒数`。ターゲット層計算・MoE ルーティング/DMA・`< 10 µs` C++ 直積オートマトンのマスク処理・ドラフタ推論（ON 時）・**`ECC-KTR4` の 4-bit NVMe/DRAM 再検証コストをすべて含みます**。
2. **エンドツーエンド速度（`E2E tok/s` / 総応答秒数）**：リクエスト送信から最終トークン出力までの総壁時計時間（Prefill ＋ Decode ＋ 検証 ＋ デコード文字化すべて込み）。
3. **プロンプト処理速度（Prefill `pp tok/s`）と Cold / Warm 分離**：初回（KV プレフィックスキャッシュなし＝Cold）と 2 ターン目以降（Warm）を厳密に分けて計測しています。
4. **メモリ常駐・I/O 監査**：
   - **ホスト Swap**：`/proc/meminfo`・`free -b` で確認（`1× DGX Spark` 全計測で **`Swap = 0 B`** を確認）。
   - **MoE SSD 読込量**：ランタイムカウンタで直接計測（Zero-SSD `KTR3` では **`0.000 GB`**、`KTR4` 検証時はミス回数・検証ミリ秒を併記）。

### 1-2. 実測マシンと再現条件
- **決定論的グリーディ生成（`T = 0.0`）**：すべての比較ベンチマークで `temperature = 0.0` を固定し、サンプリング揺らぎではなく推論エンジン自体の差を計測しています。
- **検証機 A — 単体 `1× NVIDIA DGX Spark`（`GB10`, `sm_121a`, `128 GB` LPDDR5x UMA, 内蔵 NVMe）**：
  - **なぜ Pure AR（`KTR4` `16.4〜17.5 tok/s` / `KTR3` `19.95 tok/s`）と All-in-One（日本語 `11.5〜14.0 tok/s`）で差が出るのか**：`128 GB` UMA で Pure AR を使うと `97.44 GiB` の `KTR3`（全 `384/384` 体）が 100% Zero-SSD 常駐します。一方、`7.43 GiB` の `DSpark Q8_0` ＋ `0.91 GiB` の `BF16 Vision` を同時常駐させる All-in-One では MoE 常駐枠が `88.5 GiB` に削られるため、日本語自由文で約 `9 GiB` のコールド層 NVMe 読込が発生します（コード・数列・Vision では逆に `25.8〜38.0 tok/s` へ高速化）。
- **検証機 B — 約 5,000 ドル級 単独マルチ GPU PC（**OCuLink 接続**の `6× Tesla V100 16GB` [`sm_70`] ＋ `2× RTX 3090 24GB` [`sm_86`, NVLink `NV4`] = 合計 `144 GiB` VRAM, `128 GB` DRAM, ローカル NVMe RAID）**：
  - `CUDA_DEVICE_ORDER=PCI_BUS_ID` で厳密に固定。DS41 は `106.97 GiB` ＋ `DSpark` ＋ Vision 全部入りでも `100% Zero-SSD`（`29.7〜67.4 tok/s`）、Kimi 2.78T は `93/93` 層 Spine ＋ `9,631` VRAM MoE スロット（`6,624` `V8MB`）を 1 台内で完結させています。
- **オリジナル NVIDIA DGX（`DGX-1 V100 16GB/32GB`・`DGX-2`・`DGX A100` — ※見込み・実機未検証）**：検証機 B 自体が `sm_70` V100（総帯域 `7.27 TB/s`）を OCuLink/PCIe 越しで動かしているため、同等の HBM2 帯域（`7.20 TB/s`）に高速 NVLink（`300 GB/s/GPU`）と `512 GB` RAM を備える `DGX-1` や `DGX-2` / `DGX A100` では検証機 B と同等〜それ以上の性能が見込めます（詳細は [`HOW_IT_FITS_AND_RUNS_JA.md`](HOW_IT_FITS_AND_RUNS_JA.md#5-1-オリジナル-dgx-dgx-1--dgx-2--dgx-a100-での性能見込み)）。

---

## 2. 精度・品質の測定方法

### 2-1. Gate-1 数値・決定論テスト（速度計測前の必須関門）
すべての CUDA カーネルと制御モジュールは、フルモデル速度計測の前に CPU FP64 またはディスク原本との単体比較（Gate-1）へ合格することを必須としています：
- **DS41 CUDA Trellis カーネル（`test_ktr3_gate1.cu`, `test_ktr3_grouped_gate1.cu`）**：`GB10 (sm_121a)`・`RTX 3090 (sm_86)`・`V100 (sm_70)` すべてで CPU FP64 比 `rel_l2 = 1.04〜1.05e-07`（レジスタスピル `0 B`、40 層通し `2.51〜2.67e-07`）。
- **DS41 `KTR4` 制御器・Auto-Bypass**：`runtime/test_kisn_ktr4_ecc.cpp` **`12/12` PASS**（`-Wall -Wextra -Werror`、既定 OFF）＋ `runtime/test_kisn_dspark_autobypass.cpp` **`6/6` PASS**。
- **Kimi Spine `T=1` `Fast-GEMV`**：`test_kimi_v7_spine_fast_gemv_gate1.py` が `RTX 3090`・`V100` 両方で **`34/34` PASS**（`cos = 1.00000000`, `bit_diffs = 0`）。
- **Kimi オートマトン・`KTR4`・7-GPU Full-SQ4 オーバーレイ**：`12/12` KTR4 ＋ `13/13` C++ オートマトン ＋ `2/2` Pipeline C-Loop ＋ 7-GPU `TEST 1A..3D`（`warm_1L = 2.19 ms`, テール掘り `lookups = 0`）＋ GPU Online-Softmax GQA（`15.39×`, `332.74 → 21.62 ms`）。

### 2-2. `DeepSeek-V4.1-Flash`（552B）の 4 層精度評価プロトコル
1. **48 プローブ ロジット分布監査（`probes48` vs 公式 4-bit MXFP4）**：
   - 数学・コード・システム・日本語・歴史を含む 48 問で、**Top-1 一致率・Top-5 一致率・Mean KL Divergence（`nats`）・改悪率（`KTR3 正解 → KTR4 誤り`）** を計測。
   - 生 JSON ログから `benchmarks/eval_kl_top1_lossless_vs_trellis.py` でオフライン再検証可能です。
2. **2×2 統制アブレーション（Arm A / B / C / D）**：
   - 同一 48 問 ＋ 既知誤答 5 問に対し、**Exact Prefill（OFF/ON）× Decode 選択 4-bit HARQ（OFF/ON）** を厳密に切り分けて各機能の寄与を証明します。
3. **正直な 1 トークン逐次 AR WikiText-2 Perplexity（`-b 1 -ub 1`、Exact Prefill OFF）**：
   - 通常のバッチ PPL は 512 トークンを一括 Prefill するため、デコード側のマージンロックを通過しません。本リポジトリでは **Exact Prefill を切り、1 トークンずつ逐次 AR（`-b 1 -ub 1`）で PPL を計測** し、純粋なデコード時 `ECC-KTR4` の誤り回復力（`6.1610 → 4.4938`, `-27.1%`）を実証しています。
4. **標準ベンチマーク（`T = 0.0`）**：
   - **GSM8K**（未知 20 問 `seed=42`、最終数値自動採点）・**LiveCodeBench**（6 問、公開 I/O テスト実行）・**AIME 2024**（5 問、厳密整数採点）・**Vision OCR / Chart JSON**（`BF16 Vision` 完全一致検証）。

### 2-3. `Kimi-K3.1-Pro`（2.78T）の正直な 33 問多領域監査
`1.56 TB → 125 GiB` VRAM という極めて高い圧縮率で動作する 2.78T モデルについては、**4 スイート計 33 問の生プロンプト** を自動実行・厳格採点で評価しています：
- **公式 15Q**（非コード知識・日本語・推論 `11` 問 ＋ 実行可能 Python `4` 問）
- **未知 OpenAI GSM8K**（`#0..#9`、`10` 問）
- **独立監査 4 問（`B1..B4`）**（日本語ビジネス敬語・事実分析・Python 7 テスト・推論）
- **実行可能 Python 合計（`9` 問）**：生成コードを手修正せず `python3` で直接実行して合否判定。

---

## 3. 実測結果 — `DeepSeek-V4.1-Flash`（552B）

![KTR4 実機実証：4群アブレーションと Spine T=1 Fast-GEMV 最適化](kisnnoichigeki_ablation_and_fastgemv_ja.jpg)

### 3-1. ハードウェア・モード別速度一覧（`T = 0.0`, `Swap = 0 B`）

| マシン | モード | 実測デコード速度 (`tok/s`) | Prefill (`tok/s`) | MoE SSD 読込 | 生ログ |
|---|---|---:|---:|---:|---|
| **`1× DGX Spark`** (`128 GB` UMA) | **`KTR4` Pure AR** *(通常推奨)* | **日本語 `16.4〜17.5`** / Rust `17.24` / 数学 `16.2〜18.7`<br/>*(エラー誘発5問込8問平均 `15.64`)* | — | 選択 4-bit (`5〜8%` tok) | [`bench_ktr4_ar`](../ds41-trellis-v2/benchmarks/bench_ktr4_lowbit_ar_nvme_v3_fullpre.json) |
| **`1× DGX Spark`** (`128 GB` UMA) | **`KTR4` All-in-One** *(`DSpark`＋Vision)* | **Vision JSON `35.93`** / 数列 **`29.10`** / 長文 **`25.76`** / Code `16.50`<br/>*(日本語自由文: `11.5〜14.0`)* | — | `5.6%` 検証 (`173.4 ms`) ＋ 約 `9 GiB` 尾 | [`bench8_ktr4`](../ds41-trellis-v2/benchmarks/bench8_ktr4_dspark_vision_v31_nvme_gb10.json) |
| **`1× DGX Spark`** (`128 GB` UMA) | **`KTR3` Pure AR** *(Zero-SSD)* | **日本語 `19.7〜20.3`** *(全体平均 **`19.95`**)* | — | **`0.000 GB`** | [`bench6_ktr3`](../ds41-trellis-v2/benchmarks/bench6_ktr3_mit_97g_zerossd_gb10.json) |
| **`1× DGX Spark`** (`128 GB` UMA) | **`KTR3` All-in-One** *(`DSpark`＋Vision)* | **Vision JSON `38.03`** / 数列 **`36.69`** / Code **`32.78`**<br/>*(日本語自由文: `13.8〜16.8`)* | `34.1〜105.9` | 約 `9 GiB` 尾 | [`bench8_ktr3_gb10`](../ds41-trellis-v2/benchmarks/bench8_ktr3_dspark_vision_grouped_gb10.json) |
| **`6× V100 (OCuLink) + 2× RTX 3090`** (`144 GiB`) | **`KTR4` Pure AR** *(8-GPU EP, `48/48` [100%] Top-1)* | **日本語 `30.28`** / Rust **`30.21`** / 数学 `28.3〜29.0`<br/>*(8問平均 **`27.56`**)* | — | 検証 `5.7%` (`57.2 ms`, `24 GiB` DRAM LRU) | [`bench_ktr4_orch_ar`](../ds41-trellis-v2/benchmarks/bench_ds41_ktr4_ar_orch_8gpu.json) · [`probes48`](../ds41-trellis-v2/benchmarks/probes48_orch_ktr4_ar.json) |
| **`6× V100 (OCuLink) + 2× RTX 3090`** (`144 GiB`) | **`KTR4` All-in-One** *(8-GPU EP + `DSpark` + Vision)* | **Vision JSON `66.96`** / 数学 **`36.54`** / 数列 **`35.06`** / Code **`29.62`** / OCR `28.38` / 会話 `20.0〜21.2`<br/>*(8問平均 **`32.29`**)* | `27.2〜46.4` (Vision) | 検証 `4.3%` (`74.6 ms`, `24 GiB` DRAM LRU) | [`bench8_ktr4_orch`](../ds41-trellis-v2/benchmarks/bench8_ds41_ktr4_dspark_vision_orch_8gpu.json) |
| **`6× V100 + 2× RTX 3090`** (`144 GiB`) | **`KTR3` All-in-One** *(8-GPU EP)* | **Vision JSON `67.44`** / 数列 **`56.11`** / Code **`52.60`** / **日英会話 `29.7〜30.4`** | **`68.7〜218.2`** | **`0.000 GB`** | [`bench8_ktr3_orch`](../ds41-trellis-v2/benchmarks/bench8_ktr3_dspark_vision_grouped_orch_8gpu.json) |

### 3-2. 2×2 統制アブレーション（`probes48` vs 公式 4-bit MXFP4, `1× DGX Spark`）

| 実験群 | Exact Prefill | Decode 選択 4-bit | `probes48` Top-1 | `probes48` Top-5 | Mean KL (`nats`) | 改悪率 | デコード速度 | 既知 5 問修復 | 生ログ |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **Arm A (`KTR3`)** | OFF | OFF | `38/48` (`79.2%`) | `47/48` (`97.9%`) | `0.3087` | `0/38` | `19.67 tok/s` | `3/5` | [`armA`](../ds41-trellis-v2/benchmarks/probes48_ktr3_ar_armA_off_off.json) |
| **Arm B (Prefill のみ)** | **ON** | OFF | `45/48` (`93.8%`) | **`48/48` (`100%`)** | `0.0272` (`11.3×` 改善) | `1/38` (`code_01`) | **`19.06 tok/s`** | `4/5` | [`armB`](../ds41-trellis-v2/benchmarks/probes48_ktr4_lowbit_ar_armB_prefill_only.json) |
| **Arm C (Decode のみ)** | OFF | **ON** | `39/48` (`81.2%`) | `47/48` (`97.9%`) | `0.2841` | `0/38` | `14.60 tok/s` | `2/5` | [`armC`](../ds41-trellis-v2/benchmarks/probes48_ktr4_lowbit_ar_armC_decode_only.json) |
| **Arm D (フル `KTR4`)** | **ON** | **ON** | **`47/48` (`97.9%`)** | **`48/48` (`100%`)** | **`0.0178` (`17.3×` 改善)** | **`0/38` (`0.0%`)** | `15.22 tok/s` | **`5/5`** | [`summary`](../ds41-trellis-v2/benchmarks/ktr4_4arm_ablation_summary.json) · [`armD`](../ds41-trellis-v2/benchmarks/probes48_ktr4_lowbit_ar_armD_both_on.json) |

### 3-3. 標準精度スイート＆1 トークン逐次 AR PPL（`1× DGX Spark`, `Swap = 0 B`）

| ベンチマーク | `KTR3` 単体 | `KTR4` v3.1 (`cap=128`) | `KTR4` v3.2 (`cap=256`) | 検証メモ・生ログ |
|---|---|---|---|---|
| **GSM8K** (`20q`, `seed=42`) | — | **`19/20`** 自動（**数学的正答 `20/20`**、`14.3〜17.2 tok/s`） | *(同)* | `#1` は OpenAI `test.jsonl` 既知誤植（`2280→2180`）; [`std_eval`](../ds41-trellis-v2/benchmarks/ktr4_v31_std_eval_results.json) |
| **LiveCodeBench** (`6q`, 実行) | — | `5/6` (`max=4096`) | **`6/6` (`100%`)** (`#4` `6,571 tok` PASS) | 完走出力 100% PASS; [`v32_diag`](../ds41-trellis-v2/benchmarks/ktr4_v32_aime_lcb_diag.json) |
| **AIME 2024** (`5q`) | — | `3/5` (`#1, #3, #5`) | **`4/5`** (`#2=113` `4,028 tok` PASS, `13.49 tok/s`) | `#4` は `12,288` 上限到達（ループ 0）；完走 30 問中誤答ゼロ |
| **WikiText-2 PPL** (`32×512`, `-b 1 -ub 1`) | `6.1610` ([log](../ds41-trellis-v2/benchmarks/ktr3_97g_wikitext2_ppl_64x512.log)) | — | **`4.4938 ± 0.1124`** (**`-27.1%`**) | Exact Prefill OFF（純粋デコード側回復）; [`log`](../ds41-trellis-v2/benchmarks/ppl_ktr4_lowbit_wikitext2_32x512.log) |
| **WikiText-2 PPL** (Naktong `5×512`) | `13.7658` ([log](../ds41-trellis-v2/benchmarks/ppl_diag_slice125k.log)) | — | **`9.5439 ± 0.6732`** (**`-30.7%`**) | 最難関スライスでの純粋デコード回復; [`log`](../ds41-trellis-v2/benchmarks/ppl_ktr4_lowbit_slice125k_5x512.log) |

---

## 4. 実測結果 — `Kimi-K3.1-Pro`（2.78T）

### 4-1. 単独 PC 実測動作点（約 5,000 ドル級 `6× V100 16GB [OCuLink 接続] + 2× RTX 3090`, `144 GiB` VRAM）

> **要点の区別**：**`ECC-KTR4` ON（精度優先）で `~5+ tok/s`**（日本語対話 `5.09〜5.18 tok/s` / GSM8K・コード `6.3〜16.2 tok/s`）、**`ECC-KTR4` なし（`SPINE-TP4` 高速モード）で `10〜11.2 tok/s`**。

| 動作モード (`T = 0.0`) | `ECC-KTR4` | デコード速度 (`tok/s`) | E2E / 応答時間 | 検証遅延 | 実測品質（正直な 33 問監査） | 生ログ |
|---|---|---:|---:|---:|---|---|
| **軽量 `KTR4` + Auto-AR** *(精度優先・推奨、`Full k=16`, `PREFILL_MAX_COLD=4`)* | **ON** | **日本語対話 `5.09〜5.18`** / GSM8K・コード `6.3〜16.2` | E2E `19.5〜20.7s` (4T) | `1,116〜1,306 ms` (`5〜7%`) | 非コード 15Q **`10/11 (90.9%)`**・GSM8K **`7/10`**・監査 **`3/4`**・Python 実行 `2/9` | [`eval15q`](../kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_ktr4_prefill4_eval15q_v2.json) · [`eval18q`](../kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_ktr4_prefill4_eval18q.json) |
| **`V8MB` + `Fast-GEMV` + Top-4 Full-SQ4 `KTR4`** (`KEEP_PAGECACHE=1`) | **ON (Full-SQ4)** | **日本語対話 `3.37〜4.21`** | `B1・B2` `5.0 tok/s` E2E | **`2,008 ms`**（旧 `6,119 ms` から **`3.05×` 短縮**、DRAM 命中 `76.2%`） | **公式 15Q `12/15`（非コード全 `11/11` [100%] PASS！）**・タイムアウト `0`・GSM8K `6/10`・監査 `2/4`・Python 実行 `1/9` *(※`CODE_MAX_COLD=0` 下の課題)* | [`fix4_15q`](../kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_eval15q_v2.json) · [`fix4_18q`](../kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_eval18q.json) · [`fix4_4t`](../kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_4t.json) |
| **`SPINE-TP4` × `8-GPU EP` 高速 Direct-AR** (`Full k=16`, `V8MB`, `Fast-GEMV T=1`, 厳密 `FP32` AR) | **OFF** *(高速モード)* | **`10.0〜11.2`** *(93層 `88.6〜90.7 ms`, 実測日本語 `11.22`, HTTP `9.5〜10.4`)*<br/>*(参考 `k=8`: **`13.1`** [`76.1 ms`])* | `T=8`: `257.6 ms` / `T=16`: `413.4 ms` | 厳密 `FP32` AR (`cos=1.0000`) | クリーンな日英ライブ対話（`4× V100 PHB` 12/12 P2P Spine ＋ `9,843` MoE VRAM スロット；上の33問監査は `pipeline_3gpu`） | [`kimi-k31-pro-gb10/`](../kimi-k31-pro-gb10/README_JA.md) |
| **`pipeline_3gpu` 高速チャット Direct-AR** (`Full k=16`, `V8MB`, `Fast-GEMV`) | **OFF** *(高速モード)* | **`8.15〜8.85`**<br/>*(参考 `k=8`: `9.73`)* | E2E `5.96〜7.02 tok/s` | `112 ms` VRAM HARQ | 自然な日本語・技術解説（追加 VRAM `0 B` で `6,624` 体を `V8MB` 常駐） | [`kimi-k31-pro-gb10/`](../kimi-k31-pro-gb10/README_JA.md) |

### 4-2. 過去アーカイブ `V7` 単体 `1× 128 GB DGX Spark` ＋ `100GbE` RoCEv2
- 日本語・英語散文デコード：**`8.25 tok/s`**（算術平均）／**`7.11 tok/s`**（総和）／**`11.81 tok/s`**（ピーク）、全 10 問平均 `5.77 tok/s`、E2E `2.14 tok/s`（`628 tok / 293.0 s`, `U+FFFD = 0`, `Swap = 0 B`）。
- 採点監査：dev `10/10`・held-out `4/5`（`v1`）、厳格版 `v2` dev `9/10`・held-out `3/5`、オフライン再採点 `65/65` 再現（[`gb10_v7_10q_winner_audit.json`](../kimi-k31-pro-gb10/results/gb10_v7_10q_winner_audit.json), [`eval_v7_10q_and_heldout5q.py`](../kimi-k31-pro-gb10/benchmarks/eval_v7_10q_and_heldout5q.py)）。

---

## 5. オフライン再検証コマンド（モデル重み不要）

同梱の生 JSON ログと単体テストだけで、`probes48` の KL/Top-1 数値と全 Gate-1 テストを手元で再現できます：

```bash
# 1. DS41 probes48 の Top-1 一致率と Mean KL を生ログから直接再計算:
cd ds41-trellis-v2
python3 benchmarks/eval_kl_top1_lossless_vs_trellis.py \
  --compare benchmarks/probes48_lossless_ref.json \
            benchmarks/probes48_ktr4_lowbit_ar_armD_both_on.json

# 2. DS41 KTR4 (12/12) + Auto-Bypass (6/6) CPU Gate-1 テスト:
g++ -O2 -std=c++17 -Wall -Wextra -Werror -Iruntime runtime/test_kisn_ktr4_ecc.cpp -o /tmp/test_ktr4 && /tmp/test_ktr4
g++ -O2 -std=c++17 -Wall -Wextra -Werror -Iruntime runtime/test_kisn_dspark_autobypass.cpp -o /tmp/test_ab && /tmp/test_ab

# 3. Kimi KTR4 (12/12) + 採点再現 (65/65) Gate-1 テスト:
cd ../kimi-k31-pro-gb10
python3 src/test_kimi_ktr4_automaton_ecc.py
python3 benchmarks/eval_v7_10q_and_heldout5q.py
```

---

## 関連ドキュメント（日本語）
- [日本語トップガイド (`README_JA.md`)](../README_JA.md)
- [なぜ 2.78T / 552B が動くか・ECC 精度回復 完全図解](HOW_IT_FITS_AND_RUNS_JA.md)
- [`ds41-trellis-v2` — DeepSeek-V4.1 (552B) 日本語ガイド](../ds41-trellis-v2/README_JA.md)
- [`kimi-k31-pro-gb10` — Kimi-K3.1-Pro (2.78T) 日本語ガイド](../kimi-k31-pro-gb10/README_JA.md)
