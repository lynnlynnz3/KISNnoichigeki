# KISNnoichigeki 日本語ガイド

[🇬🇧 English](README.md) · ⚡ **[NEW: V8 汎用 `'ASCH'` コンパイラ ＆ 100% ロスレス Pure MXFP4 (`ds41-mxfp4-lossless-gb10`)](ds41-mxfp4-lossless-gb10/README_JA.md)** · **📄 [論文プレプリント PDF v3.3 (英語)](paper/KISN_ECC_KTR4_Preprint.pdf)**（[DOI: `10.5281/zenodo.25402880`](https://doi.org/10.5281/zenodo.25402880)） · **📘 [なぜ動くか・ECC精度回復 図解](docs/HOW_IT_FITS_AND_RUNS_JA.md)** · **📊 [速度・精度の測定法と結果](docs/BENCHMARKS_AND_METHODOLOGY_JA.md)** · **[コード構造図解](docs/KTR4_ARCHITECTURE_JA.md)** · **[V100+3090 手順書](docs/KIMI_K31_PRO_ON_V100_3090_PC_GUIDE_JA.md)** · [`ds41-trellis-v2` (DeepSeek 552B)](ds41-trellis-v2/README_JA.md) · [`kimi-k31-pro-gb10` (Kimi 2.78T)](kimi-k31-pro-gb10/README_JA.md) · 🎨 **[`kisn-visual-ep` (FP16 画像・動画エンジン)](kisn-visual-ep/README_JA.md)** · 🧩 **[`kisn-matrix-automaton` (GPU/FPGA 行列オートマトン)](kisn-matrix-automaton/README_JA.md)**

> **⚡ KISNnoichigeki V8 (`v8.0-asch-mxfp4`, 2026-12-26)**: **汎用 `'ASCH'` v1.1 オートマトン・コンパイラ ＋ 100% 無改変 4-bit MXFP4 完全ロスレス (`KL = 0.000`) `llama.cpp` エンジン** を公開。**DeepSeek-V4.1-Flash (552B)・LingSante-3.1-flash (560B)・NemoChonk-Flash (422B-A24B)・Kimi-3.1-Pro (2.78T)** に共通対応し、**PCIe Gen 4 / Gen 5 / 200G RoCE NVMe-oF** へ自動スケールします。標準 Gen 4 DGX Spark 単機（`4.85 GiB/s`, `Swap = 0 B`）で **同一文脈 `19.30〜28.35 tok/s`・6ドメイン切替 `COLD 10.13 / WARM 10.18 tok/s`・公式 `knapcio/speedbench --mode quick` `8.41 tok/s`（ドロップ 0・SSD帯域正規化で専用C++比 `83.5%`）** を達成。→ **[V8 パッケージ詳細・ポスター・生ログ](ds41-mxfp4-lossless-gb10/README_JA.md)**

**KISNnoichigeki** は、データセンター級の巨大クラスタや InfiniBand を使わず、**手元のワークステーション（DGX Spark 1 台、または OCuLink 接続の中古 V100×6 ＋ RTX 3090×2 を組んだ約 5,000 ドル級の単独 PC）** で超巨大 Sparse MoE モデル（**`DeepSeek-V4.1-Flash` 552B**・**`Kimi-K3.1-Pro` 2.78T**）を実用速度で動かすための MIT オープンソース CUDA カーネル／推論ランタイム／自動制御キット集です。

> **魔法ではない — 正確なバイト計算（なぜ 144 GiB VRAM で 2.78T が動くのか）**：
> - **2.78T を 100 GiB の VRAM に丸ごと圧縮しているわけではありません。** ディスク（ローカル NVMe RAID）上では `Kimi-K3.1-Pro`（`2.78T`・`92` MoE 層 × `896` 体 = 計 `82,432` 体）は **2-bit SQ2/V8MB で `713.6 GiB`**（1 体 `8.865 MiB`）、さらに **公式 4-bit 原本（`Full-SQ4` HARQ 用）が `1.56 TB`** あります。
> - **`144 GiB` VRAM**（`6× V100 16GB + 2× RTX 3090 24GB`）には **`41.7 GiB` の Dense/Attention Spine** と **使用頻度の高いホット体 `9,021〜9,843` 体（全 `82,432` 体の約 11〜12%）** を常駐させ、**Host DRAM Tier-2 キャッシュ（`52 GiB`）に `6,000` 体** を保持し、必要なコールド体と 4-bit HARQ 補正だけを NVMe RAID から選択的に読み込みます。
> - `128〜144 GiB` に 100% 完全常駐（SSD 読込ゼロ）するのは `552B` **`DeepSeek-V4.1`**（`KTR3` `97.44 GiB`）および `560B` **`LingSante-3.1`**（`100.22 GiB`）です。
> - **配布範囲と誠実な検証契約**：本リポジトリは **独自実装コード・パッチ・スクリプト・未編集の生ベンチマークログのみ** を収録し、モデル重みは一切再配布しません。`KTR4` は **適応的混合精度（Adaptive Mixed-Precision）推論** であり、全トークンのビット完全一致（Lossless）を数学的に保証するものではありません。

---

## 実機 1.0倍速ノーカット動画：Kimi 2.78T（約5,000ドル級 PC）× DeepSeek 552B（1× DGX Spark）食べ物ディベート

![実機 1.0倍速ノーカット動画：Kimi-K3.1-Pro (2.78T, 単独PC) × DeepSeek-V4.1 (552B, DGX Spark) ラーメン vs 寿司ディベート](docs/demo_food_debate_ja.gif)

*完全ノーカット 1.0 倍速 SSE 録画（`102.0s`）：[MP4 動画 (`589 KB`)](docs/demo_food_debate_ja.mp4) · [未編集・全トークン時刻付き生ログ JSON](docs/demo_food_debate_ja_raw_log.json)*

<details>
<summary><b>実機写真：約 5,000 ドル級の中古パーツ構成（OCuLink 接続 6× V100 16GB + 2× RTX 3090 24GB）</b></summary>

<p align="center">
  <img src="docs/orchestra_oculink_4k_rig.jpg" alt="約5,000ドル級の実機写真：OCuLink 接続の 6x Tesla V100 16GB + 2x RTX 3090 24GB" width="600" />
</p>

</details>

> **Prefill 遅延（TTFT）についての正直な解説（動画内にもキャプション明記・両機とも `ECC-KTR4` ON）**：
> - **`DeepSeek-V4.1`（552B / `1× DGX Spark`, `ECC-KTR4` ON, `Swap = 0 B`）** は `KTR3` 全 `384/384` 体が `128 GB` UMA に完全常駐（SSD 読込ゼロ）するため、Prefill は **`1.21〜1.31 秒`** で即応し、そのまま **`16.23〜16.87 tok/s`** で流暢にストリーミング生成します。
> - **`Kimi-K3.1-Pro`（2.78T・公式 `1.56 TB` / 約 5,000 ドル級 `144 GiB` VRAM PC, `ECC-KTR4` ON）** は 1 層 896 体と超巨大なため、全コールド体を VRAM に載せ切ることは原理的に不可能です。そのため **Prefill 時のみ KV キャッシュ精度を守る目的でローカル NVMe RAID からコールド体を読込む遅延（TTFT `13.86〜16.69s`）** が発生します。一方、**Decode（生成）に入ると常駐 `6,612` 体 (`V8MB`) ＋ `ECC-KTR4` 動的 4-bit 検証により誤字ゼロで `3.83〜4.75 tok/s`（英語 `7.19〜7.59 tok/s`、`ECC-KTR4` OFF 高速モードは `10〜11.2 tok/s`）** で生成します。

<details>
<summary><b>未編集・完全チャットログを見る — 両機とも ECC-KTR4 ON（クリックで展開）</b></summary>

- **Turn 1 — `Kimi-K3.1-Pro` (2.78T / 約5,000ドル級 PC, `ECC-KTR4` ON)**（`78 tok` · `TTFT 16.69s` · **`4.75 tok/s`** · `Wall 32.92s`）:  
  > ラーメンこそ日本最強！熱々スープの一口で心まで温まるし、麺と具の無限の組み合わせは冒険そのもの。寿司も確かに美味しいが、今夜は湯気と満足感でラーメンに軍配を上げたい。
- **Turn 2 — `DeepSeek-V4.1` (552B / `1× DGX Spark`, `ECC-KTR4` ON)**（`90 tok` · `TTFT 1.31s` · **`16.87 tok/s`** · `Wall 6.58s`）:  
  > 熱々スープの一口で心が温まるのは確かに魅力的ですが、寿司は冷たいシャリとネタの温度差まで計算された繊細な味わいが魅力です。麺と具の無限の組み合わせより、旬の魚と職人の握り加減に宿る一期一会の満足感こそ今夜は寿司に軍配を上げたいですね。
- **Turn 3 — `Kimi-K3.1-Pro` (2.78T / 約5,000ドル級 PC, `ECC-KTR4` ON)**（`84 tok` · `TTFT 13.86s` · **`3.83 tok/s`** · `Wall 35.51s`）:  
  > 寿司の繊細さは認めますが、ラーメンはスープの濃さや麺の硬さまで自分好みにでき、同じ店でも一杯ごとに新しい出会いがあります。冷たい旬の贈り物より、今夜は湯気ごと心へ届く熱い満足感を推します！
- **Turn 4 — `DeepSeek-V4.1` (552B / `1× DGX Spark`, `ECC-KTR4` ON)**（`101 tok` · `TTFT 1.21s` · **`16.23 tok/s`** · `Wall 7.37s`）:  
  > 一杯ごとに味を変えられる自由度はラーメンの魅力ですが、寿司は旬魚の鮮度と職人の握り加減が一貫して守られ、同じ店でも季節ごとに新しい出会いがあります。冷たい旬の贈り物より湯気の熱さを推す気持ちも分かりますが、今夜は温度差まで設計された寿司の繊細な満足感に軍配を上げたいですね。

</details>

---

## 1. ひと目でわかる実機ベンチマーク一覧（最新）

> **詳しい測定方法と全結果**：Decode/E2E 計測ルール・Gate-1 検証・4群アブレーション・1 トークン逐次 AR PPL・33 問監査の詳細は **[速度・精度の測定方法と実測結果まとめ](docs/BENCHMARKS_AND_METHODOLOGY_JA.md)** をご覧ください。

### 1-1. `DeepSeek-V4.1-Flash-1214`（552B, 40 MoE 層 × 384 体）

| マシン | モード・用途 | 実測デコード速度 (`tok/s`) | 精度・品質（実機検証） | 生ログ |
|---|---|---:|---|---|
| **単体 `1× DGX Spark`** (`128 GB` UMA, `Swap = 0 B`) | **`KTR4` Pure AR** *(通常チャット推奨・4-bit 動的修復 ON)* | **日本語 `16.4〜17.5`** / Rust `17.24` / 数学 `16.2〜18.7`<br/>*(※意図的エラー誘発5問込み8問平均 `15.64`)* | **`probes48` `47/48` (`97.9%`)**・**改悪 `0/38`**・KL **`17.3×` 改善**・WikiText-2 PPL **`4.49`** (`-27.1%`)・GSM8K `19/20` (数学 `20/20`)・LCB **`6/6`**・AIME24 **`4/5`**・既知誤答 **`5/5` 修復** | [`bench_ktr4_ar`](ds41-trellis-v2/benchmarks/bench_ktr4_lowbit_ar_nvme_v3_fullpre.json) · [`4arm`](ds41-trellis-v2/benchmarks/ktr4_4arm_ablation_summary.json) · [`std_eval`](ds41-trellis-v2/benchmarks/ktr4_v31_std_eval_results.json) |
| **単体 `1× DGX Spark`** (`128 GB` UMA, `Swap = 0 B`) | **`KTR4` All-in-One** *(DSpark Q8_0 + BF16 Vision 同居)* | **Vision JSON `35.93`** / 数列 **`29.10`** / 長文 **`25.76`** / Code `16.50`<br/>*(※Vision+DSpark同居時の日本語自由文のみ `11.5〜14.0`)* | 再検証率 `5.6%` (`173.4 ms`)、Vision OCR / JSON 正答 | [`bench8_ktr4`](ds41-trellis-v2/benchmarks/bench8_ktr4_dspark_vision_v31_nvme_gb10.json) |
| **単体 `1× DGX Spark`** (`128 GB` UMA, `Swap = 0 B`) | **`KTR3` Pure AR** *(100% Zero-SSD ベースライン)* | **日本語 `19.7〜20.3`** *(全体平均 **`19.95`**)* | `probes48` `38/48` (`79.2%`)・Top-5 `47/48`・PPL `6.16`（4-bit 修復なし） | [`bench6_ktr3`](ds41-trellis-v2/benchmarks/bench6_ktr3_mit_97g_zerossd_gb10.json) |
| **約5,000ドル級 単独 PC `6× V100 16GB (OCuLink) + 2× RTX 3090`** (`144 GiB` VRAM) | **`KTR4` Pure AR** *(8-GPU EP, `24 GiB` Exact-4bit Host DRAM)* | **日本語 `30.28`** / Rust **`30.21`** / 数学 `28.3〜29.0`<br/>*(8問平均 **`27.56`**)* | **`probes48` `48/48` (`100.0%` Top-1完全一致！)**・Mean KL **`0.0200`**（中央値 `0.0007`）・検証率 `5.7%`（`57.2 ms`） | [`bench_ktr4_orch_ar`](ds41-trellis-v2/benchmarks/bench_ds41_ktr4_ar_orch_8gpu.json) · [`probes48`](ds41-trellis-v2/benchmarks/probes48_orch_ktr4_ar.json) |
| **約5,000ドル級 単独 PC `6× V100 16GB (OCuLink) + 2× RTX 3090`** (`144 GiB` VRAM) | **`KTR4` All-in-One** *(8-GPU EP + `DSpark` + `BF16 Vision`)* | **Vision JSON `66.96`** / 数学 **`36.54`** / 数列 **`35.06`** / Code **`29.62`** / Vision OCR **`28.38`** / 会話 `20.0〜21.2` *(8問平均 **`32.29`**)* | 検証率 `4.3%`（`74.6 ms`）・Vision JSON DSpark採択 `100%`・OCR/JSON完全正答 | [`bench8_ktr4_orch`](ds41-trellis-v2/benchmarks/bench8_ds41_ktr4_dspark_vision_orch_8gpu.json) |
| **単独 PC `6× V100 16GB + 2× RTX 3090`** (`144 GiB` VRAM) | **`KTR3` All-in-One** *(100% Zero-SSD EP + DSpark + Vision)* | **Vision JSON `67.44`** / 数列 **`56.11`** / Code **`52.60`** / **日英会話 `29.7〜30.4`** | Prefill `197〜218 tok/s`・MoE SSD 読込 **`0.000 GB`** | [`bench8_orch`](ds41-trellis-v2/benchmarks/bench8_ktr3_dspark_vision_grouped_orch_8gpu.json) |

> **※なぜ `1× DGX Spark` の All-in-One だけ日本語が `11.5〜14.0 tok/s` なのか？**  
> `128 GB` UMA に `DSpark Q8_0 (7.43 GiB)`＋`BF16 Vision (0.91 GiB)` を同時常駐させると、MoE 常駐枠が `97.44 → 88.5 GiB` に削られて日本語で `~9 GiB` のコールド層が NVMe に逃げるためです。**通常チャット用の Pure AR 構成（`100% Zero-SSD`）なら単体 Spark でも日本語 `16.4〜17.5 tok/s` (`KTR4`) / `19.95 tok/s` (`KTR3`)** が出ます。`144 GiB` VRAM の単独 PC では全部入りでも日本語 `29.7〜30.4 tok/s` を維持します。

### 1-2. `Kimi-K3.1-Pro`（2.78T, 93 層・92 MoE 層 × 896 体）

> **約 5,000 ドル級 PC（`6× V100 16GB [OCuLink] + 2× RTX 3090`, `144 GiB` VRAM）の要点**：**`ECC-KTR4` ON（精度優先）で `~5+ tok/s`**（日本語対話 `5.09〜5.18 tok/s` / GSM8K・コード `6.3〜16.2 tok/s`・非コード 15Q `90.9〜100%`）、**`ECC-KTR4` なし（`SPINE-TP4` 高速モード）で `10〜11.2 tok/s`**。

| マシン | モード・用途 | `ECC-KTR4` | 実測デコード速度 (`tok/s`) | 精度・品質（正直な実測） | 生ログ |
|---|---|---|---:|---|---|
| **約5,000ドル級 単独 PC `6× V100 16GB (OCuLink) + 2× RTX 3090`** (`144 GiB` VRAM) | **軽量 `KTR4` + Auto-AR** *(精度優先・推奨、`Full k=16`, `PREFILL_MAX_COLD=4`)* | **ON** | **日本語対話 `5.09〜5.18`** *(E2E `19.5〜20.7s`)* / **GSM8K・コード `6.3〜16.2`** | 非コード 15Q **`10/11 (90.9%)`**・GSM8K `7/10`・監査 `3/4`・Python 実行 `2/9` | [`eval15q`](kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_ktr4_prefill4_eval15q_v2.json) · [`eval18q`](kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_ktr4_prefill4_eval18q.json) |
| **単独 PC `6× V100 16GB + 2× RTX 3090`** (`144 GiB` VRAM) | **`V8MB` + `Fast-GEMV` + Top-4 選択的 Full-SQ4 `KTR4`** (`KEEP_PAGECACHE=1`) | **ON (Full-SQ4)** | **日本語対話 `3.37〜4.21`** / `B1・B2` `5.0` E2E<br/>*(検証 `6,119 → 2,008 ms`, `3.05×` 高速化)* | **公式 15Q `12/15`（非コード全 `11/11` [100%] PASS！）**・タイムアウト `0`・DRAM 命中 `76.2%` *(※`CODE_MAX_COLD=0` 時は Python `1/9` の課題あり)* | [`fix4_15q`](kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_eval15q_v2.json) · [`fix4_18q`](kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_eval18q.json) · [`fix4_4t`](kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_4t.json) |
| **約5,000ドル級 単独 PC `6× V100 16GB (OCuLink) + 2× RTX 3090`** (`144 GiB` VRAM) | **公開フルスタック `SPINE-TP4` × 4-GPU EP** (`run_kimi_ktr4_spine_tp4_full_stack.sh`, 有界先読み `2T/32`) | **ON / OFF** *(3条件・冷起動 E2E)* | **軽量 `2.81` / Full-SQ4 `2.08` / Direct-AR OFF `4.95` tok/s** *(各問平均 E2E；総計 `2.26 / 1.89 / 4.69`)* | `41/76` (`54.0%`)・`47/88` (`53.4%`) Top-1反転修復・`code_cuda 1.85`（無制限4T `0.44` から `4.20×` 改善）・`math_euler 7.54` (OFF) | [`spine_tp4_3arm`](kimi-k31-pro-gb10/results/bench_kimi_public_spine_tp4_full_stack.json) |
| **約5,000ドル級 単独 PC `6× V100 16GB (OCuLink) + 2× RTX 3090`** (`144 GiB` VRAM) | **`SPINE-TP4` × `8-GPU EP` 高速 Direct-AR** (`Full k=16`, `V8MB`, `Fast-GEMV T=1`, 厳密 `FP32` AR) | **OFF** *(高速モード)* | **`10.0〜11.2`** *(93層 `88.6〜90.7 ms`, 実測日本語 `11.22`, HTTP `9.52〜10.44`)*<br/>*(参考 `k=8`: **`13.1`** [`76.1 ms`])* | 自然な日本語・英語ライブ対話（`9,843` VRAM スロット・`6,624` `V8MB`・厳密 `FP32` AllReduce；上の実機ムービー） | [`測定法と結果`](docs/BENCHMARKS_AND_METHODOLOGY_JA.md) |
| **単独 PC `6× V100 16GB + 2× RTX 3090`** (`144 GiB` VRAM) | **`pipeline_3gpu` 高速チャット Direct-AR** (`Full k=16`, `V8MB` 4-bit Top-1,024, `Fast-GEMV`) | **OFF** *(高速モード)* | **`8.15〜8.85`** *(E2E `5.96〜7.02`)*<br/>*(参考 `k=8`: `9.73`)* | 日本語解説・通常会話クリーン（追加 VRAM `0 B` で `6,624` 体を `V8MB` 常駐） | [詳細ページ参照](kimi-k31-pro-gb10/README_JA.md) |

#### Prefill-HARQ & `SPINE-TP4` Rev 2（Kimi 2.78T 冷起動 5 群 TTFT 実機比較・`ECC-KTR4` ON・`T=0`・6 問）

*※ベースラインの VRAM 満杯 LRU 異常スパイク（`code_cuda 39.4s`・`ja_keigo 83.8s`）で平均を水増ししないよう、**通常 4 問平均・全 6 問中央値・最大テール TTFT** を正直に分離記載しています（[生ログ JSON](kimi-k31-pro-gb10/results/bench_kimi_prefill_harq_5arm_orch.json)）。なお英語版 1.0 倍速ライブ録画も **Prefill-HARQ + `SPINE-TP4` Rev 2** 適用版（Kimi TTFT **`6.79s / 8.47s`**、旧 `10.49s / 23.64s` からマルチターン **`2.79×` 短縮**）へ更新済み（[`demo_food_debate_en.mp4`](docs/demo_food_debate_en.mp4)）。*

| 構成（冷起動・`DRAM=6000` [`52 GiB`]） | VRAM `sq2_cap` | 通常 4 問平均 TTFT | 全 6 問中央値 TTFT | 最大テール TTFT | 正直な 6 問出力監査 |
|---|---:|---:|---:|---:|---|
| `0. Baseline` (`PREFILL_MAX_COLD=4`) | `7,608` | `12.60 s` | `16.20 s` | `83.85 s` | `5/6` 非空（`code_cuda` 0t・VRAM 満杯 LRU スラッシュ） |
| **`1. Method A（online・1-Pass＋同一層 Hot∥Cold 重畳）`** | `7,608` | **`9.12 s`** (`1.38×`) | **`8.45 s`** (`1.92×`) | **`12.84 s`** (`6.5×`) | **`6/6` 全問クリーン**・全 6 問 **`100%` LRU ヒット** |
| **`2. Method B（spec・2-Pass 4並列 RAID バースト）`** | `7,608` | **`6.81 s`** (`1.85×`) | **`6.18 s`** (`2.62×`) | **`10.38 s`** (`8.1×`) | `5/6`（RAID バースト `1.26〜1.47s`・`ja_chat` エコー） |
| `3. Hybrid`（`spec`＋`online`・4-GPU MoE） | `7,608` | `12.25 s` | `10.93 s` | `18.87 s` | `5/6`（Pass-1＋バースト＋Method A Pass-2） |
| **`4. SPINE-TP4 Rev 2（8-GPU 共有 MoE ＋ Fused AR）`** | **`9,021`** (`+18.6%`) | `12.16 s` | `11.06 s` | `18.11 s` | **`6/6` 最高品質**（157t CoT 漏れ 0・Decode `+29%`・AR 0 bit 差） |

#### マルチワード Attention 刷新（`KIMI_V7_ATTN_FAST=1`, v3.3）と運用ガードレール
- **厳密 Split-KV マルチワード FlashDecoding DSA ＋ Split-V KDA（追加 VRAM `0 B`・[`kimi_v7_v100_spine_tp8.cu`](kimi-k31-pro-gb10/src/kimi_v7_v100_spine_tp8.cu)）**：`4× V100`（`ctx=3072, T=1`）で DSA が **`3.227 → 0.643 ms/層`（`5.02×`）**、93 層 Attention 合計が **`99.7 → 37.6 ms`（`2.65×`）** に短縮。`T=8`（マルチワード/ツリー検証）でも DSA **`3.708 → 1.444 ms`（`2.57×`）**・93 層 Attention **`146.8 → 92.7 ms`（`1.58×`）**。実重み 4 層 Gate-1（[`test_kimi_v7_attn_fast_gate1.py`](kimi-k31-pro-gb10/src/test_kimi_v7_attn_fast_gate1.py)）で `T=1` **`cos = 1.0000000`**（`max_diff = 1.43e-6`）、`T=8 / T=32 / Tree(n=8)` **`0.9999999`** を確認。
- **93 層実機検証**：`~3,800` トークン長文の **Needle-in-a-Haystack で 100% 厳密抽出**（`ECC-KTR4` ON）、構造化 JSON でのマルチワード **`DSpark`（`tree_budget=12, pool_cap=24`）は `tau = 7.44` tok/round（デコード `17.6 tok/s` / E2E `13.20 tok/s`）** を達成。オプトインの 64 次元 **Crossword 多次元 DSA（`KIMI_V7_DSA_CROSSWORD=1`）** も実重みで KV ドリフト 0 のまま **`cos = 0.9985〜0.9991`** を実証。
- **事実精度ガードレール（`--ktr4-verify-max-cold 2`）**：`verify_max_cold=0` では歴史固有名詞・年号の HARQ 修復が `0/48 (0%)` に落ち込む一方、`--ktr4-verify-max-cold 2`＋`--prose-spec-branch-pool-cap 0` を設定することで Open WebUI 実運用でも **`12/19 (63.2%)`** の Top-1 事実修復（`TTFT 3.43s`・`3.92 tok/s`）を回復することを確認。

---

## 2. 3 ステップでわかる仕組み：`KTR4`（ECC-KTR4）

従来の超低ビット量子化（1.5〜2.2 bit）は高速ですが、**数式・コードの閉じ括弧・固有名詞・歴史年号など、ごく一部の難しいトークンで 1 位候補が誤反転する**弱点がありました。`KTR4` は無線通信の誤り訂正 **Type-II HARQ** を MoE 推論へ組み込み、**「普段は超低ビット常駐で爆速、怪しい数%だけ 4-bit で外科的再検証」** を行います。

![KISNnoichigeki KTR4 推論アーキテクチャ全体図](docs/kisnnoichigeki_ktr4_overview_ja.jpg)

1. **普段の 92〜95% は超低ビット常駐で追加 I/O ゼロ**
   - DS41 は `KTR3` (`97.44 GiB` UMA / `106.97 GiB` EP) で全 384 体を常駐、Kimi は `V8MB`（同一 `8.86 MiB` 枠に重要上位 1,024 ニューロンを 4-bit 混載）で主要 6,624 体を VRAM 常駐させます。
2. **`< 10 µs` の C++ 直積オートマトンが「危ない瞬間」だけを検出**
   - 1 位と 2 位のロジット差（マージン `z1 - z2`）、ルータ重み付き低ビット被曝度、2-gram 反転記憶表、構文状態（`CODE_SYNTAX` / 数字保護 `FACT_LOCK` / UTF-8 / 反復抑止）を同時監視します。
3. **静的切り捨てではなく「動的補償」で難所の `5〜10%` だけ 4-bit 回復**
   - 重みや専門エキスパートを静的に切り捨てて知識を永久喪失するのではなく、4-bit 原本を Host DRAM / NVMe に無傷で保持。通常文章の `90〜95%` は VRAM 常駐で高速に流し、年号・単位・固有名詞・コード括弧など危ない瞬間だけ外科的に 4-bit 補償（DS41 は公式 4-bit MXFP4、Kimi は Full-SQ4＋専門コールド補償）することで、速度と精度を両立します。

![ECC-KTR4 の仕組み：通信理論 Type-II HARQ による MoE 動的誤り訂正](docs/kisnnoichigeki_ecc_ktr4_harq_ja.jpg)

![KISNnoichigeki C++ 直積オートマトン内部構造図](docs/kisnnoichigeki_product_automaton_ja.jpg)

> **より詳しい技術図解**：なぜ 1.56 TB の 2.78T モデルが 144 GiB に収まり高速に動くのか（ニューロン関数・直積オートマトン・異種並列）と ECC-KTR4 の精度回復メカニズムは **[`docs/HOW_IT_FITS_AND_RUNS_JA.md`](docs/HOW_IT_FITS_AND_RUNS_JA.md)** を、ソースファイル別の構造・Gate-1 検証手順は **[`docs/KTR4_ARCHITECTURE_JA.md`](docs/KTR4_ARCHITECTURE_JA.md)** をご覧ください。

---

## 3. なぜ「Exact Prefill × Decode 検証」の両方が必要か（DS41 4 群実機実証）

![KTR4 実機実証：4群アブレーションと Spine T=1 Fast-GEMV 最適化](docs/kisnnoichigeki_ablation_and_fastgemv_ja.jpg)

`1× DGX Spark` (`Swap = 0 B`, `T = 0`) でプロンプト処理（Exact Prefill）と生成時再検証（Decode HARQ）を切り分けた 2×2 統制実験の結果です：

| 実験群 | Exact Prefill | Decode 選択検証 | `probes48` Top-1 | Mean KL (`nats`) | 改悪率 | デコード速度 | 既知 5 問修復 |
|---|---|---|---:|---:|---:|---:|---:|
| Arm A (`KTR3` 単体) | OFF | OFF | `38/48` (`79.2%`) | `0.3087` | `0/38` | `19.67 tok/s` | `3/5` |
| Arm B (Prefill のみ) | **ON** | OFF | `45/48` (`93.8%`) | `0.0272` (`11.3×` 改善) | `1/38` | **`19.06 tok/s`** | `4/5` |
| Arm C (Decode のみ) | OFF | **ON** | `39/48` (`81.2%`) | `0.2841` | `0/38` | `14.60 tok/s` | `2/5` |
| **Arm D (フル `KTR4`)** | **ON** | **ON** | **`47/48` (`97.9%`)** | **`0.0178` (`17.3×` 改善)** | **`0/38` (`0.0%`)** | `15.22 tok/s` | **`5/5`** |

---

## 4. 対応する 4 つのハードウェア構成 ＋ 10GbE 構想

![3階層メモリ配置と10GbE疎結合クラスタ図解](docs/kisnnoichigeki_memory_and_cluster_ja.jpg)

| # | ハードウェア構成 | 対象モデル | 導入・起動スクリプト | 状態 |
|---|---|---|---|---|
| **1** | **単独 `1× DGX Spark`** (`128 GB` UMA, 内蔵 NVMe) | `DeepSeek-V4.1` (552B) | [`install_ktr4_dgx_spark.sh`](ds41-trellis-v2/install_ktr4_dgx_spark.sh) · [`run_server_dgx_spark.sh`](ds41-trellis-v2/scripts/run_server_dgx_spark.sh) | **実機検証済み** |
| **2** | **`2× 4TB DGX Spark`** (`256 GB` UMA, 200GbE) | `Kimi-K3.1-Pro` (2.78T) | [`install_kimi_ktr4_dgx_spark.sh`](kimi-k31-pro-gb10/install_kimi_ktr4_dgx_spark.sh) · [`run_kimi_ktr4_dual_dgx_spark.sh`](kimi-k31-pro-gb10/run_kimi_ktr4_dual_dgx_spark.sh) | ターンキー構築済 *(2台未実測)* |
| **3** | **`V100×N + RTX 3090×N` 単独 PC** (`sm_70;sm_86`) | `DeepSeek-V4.1` (552B) | [`install_ktr4_v100_32g_3090.sh`](ds41-trellis-v2/install_ktr4_v100_32g_3090.sh) · [`run_server_ktr4_4xv100_32g_2x3090.sh`](ds41-trellis-v2/scripts/run_server_ktr4_4xv100_32g_2x3090.sh) | **実機検証済み** |
| **4** | **`V100×N + RTX 3090×N` 単独 PC** (`sm_70;sm_86`, NVMe RAID) | `Kimi-K3.1-Pro` (2.78T) | [`install_kimi_ktr4_4xv100_32g_2x3090.sh`](kimi-k31-pro-gb10/install_kimi_ktr4_4xv100_32g_2x3090.sh) · [`run_kimi_ktr4_6xv100_16g_2x3090.sh`](kimi-k31-pro-gb10/run_kimi_ktr4_6xv100_16g_2x3090.sh) | **実機検証済み** |

> **将来構想（※設計図・実機未検証）：10GbE 疎結合クラスタ**  
> 余剰 PC 群（例：`8 GB GPU + 32 GB RAM × 32 台`）を普通の 10GbE LAN で結び、重み (`9〜18 MiB`) の代わりに FP16 活性ベクトル (`10〜14 KiB` = 約 1/1,000) だけを往復させる Near-Memory MoE RPC 設計図（詳細は [`docs/KTR4_ARCHITECTURE_JA.md`](docs/KTR4_ARCHITECTURE_JA.md) 第 6 節）。

---

## 5. かんたん導入・起動コマンド

### `DeepSeek-V4.1-Flash` (552B) — `1× DGX Spark`
```bash
git clone https://github.com/lynnlynnz3/KISNnoichigeki.git
cd KISNnoichigeki/ds41-trellis-v2
./install_ktr4_dgx_spark.sh --llama-src /path/to/llama-src
LLAMA_KTR4_ECC=1 ./scripts/run_server_dgx_spark.sh
```

### `Kimi-K3.1-Pro` (2.78T) — `V100×N + RTX 3090×N` 単独 PC
```bash
cd KISNnoichigeki/kimi-k31-pro-gb10
./install_kimi_ktr4_4xv100_32g_2x3090.sh
# ※CUDA_VISIBLE_DEVICES の先頭 2 枚に 24GB RTX 3090 を指定
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ./run_kimi_ktr4_6xv100_16g_2x3090.sh
```

*(他構成や `Kimi 2.78T ↔ DeepSeek 552B` 2ノード母娘対話デモ [`scripts/kimi_ds41_oyako_chat.py`](scripts/kimi_ds41_oyako_chat.py) の手順は各フォルダ README を参照してください。)*

---

## 6. ドキュメント案内・リポジトリ構成

| 読みたい内容 | リンク |
|---|---|
| **なぜこの容量で動くか（ニューロン関数・オートマトン・並列）＋ ECC 精度回復 完全図解** | **[`docs/HOW_IT_FITS_AND_RUNS_JA.md`](docs/HOW_IT_FITS_AND_RUNS_JA.md)** |
| **速度・精度の測定方法と全実測結果・オフライン再検証手順** | **[`docs/BENCHMARKS_AND_METHODOLOGY_JA.md`](docs/BENCHMARKS_AND_METHODOLOGY_JA.md)** |
| **ソースコードの読み方・CUDA 詳細・Gate-1 検証** | [`docs/KTR4_ARCHITECTURE_JA.md`](docs/KTR4_ARCHITECTURE_JA.md) |
| **V100×6 + 3090×2 単独 PC で Kimi 2.78T を動かす手順書** | [`docs/KIMI_K31_PRO_ON_V100_3090_PC_GUIDE_JA.md`](docs/KIMI_K31_PRO_ON_V100_3090_PC_GUIDE_JA.md) |
| **Kimi 2.78T 圧縮アーキテクチャ PowerPoint（12 枚）** | [`docs/Kimi_K31_Pro_2.78T_Compression_Architecture_JA.pptx`](docs/Kimi_K31_Pro_2.78T_Compression_Architecture_JA.pptx) |
| **DeepSeek-V4.1 (552B) 詳細・生ログ・エンコーダ（日本語）** | [`ds41-trellis-v2/README_JA.md`](ds41-trellis-v2/README_JA.md) |
| **Kimi-K3.1-Pro (2.78T) 詳細・33 問監査・生ログ（日本語）** | [`kimi-k31-pro-gb10/README_JA.md`](kimi-k31-pro-gb10/README_JA.md) |
| **V6 シリーズ（Lossless 投機・Apple Silicon Mac・医療 560B）** | [`docs/V6_SERIES.md`](docs/V6_SERIES.md) · [`docs/LINGSANTE_BEGINNER_INSTALL_GUIDE.md`](docs/LINGSANTE_BEGINNER_INSTALL_GUIDE.md) |

---

## 7. オリジナル DGX（`DGX-1 V100`・`DGX-2`・`DGX A100`）および `2× 4TB DGX Spark` について

- **オリジナル NVIDIA DGX（`DGX-1` / `DGX-2` / `DGX A100` — ※帯域・NVLink 物理に基づく見込み・実機未検証）**：約 5,000 ドル級検証機（OCuLink 接続 `6× V100 16GB` ＋ `2× RTX 3090` = `144 GiB` VRAM・合計 `7.27 TB/s`）自体が `sm_70` V100 を PCIe/OCuLink 越しで動かしているため、**オリジナル DGX では同等〜それ以上のパフォーマンスが見込めます**（詳細は [帯域・NVLink 根拠解説](docs/HOW_IT_FITS_AND_RUNS_JA.md#5-1-オリジナル-dgx-dgx-1--dgx-2--dgx-a100-での性能見込み) 参照）：
  - **`DGX-1`（`8× V100-SXM2 32GB`, `256 GiB` VRAM, `512 GB` RAM, `7.2 TB/s` HBM2, `300 GB/s` NVLink）**：総 VRAM 帯域が検証機とほぼ同等（`7.2` vs `7.27 TB/s`）であるうえ、GPU 間接続が OCuLink の **10〜40 倍高速な NVLink**、VRAM `+112 GiB`・RAM `4 倍`（`512 GB`）。DS41 552B `ECC-KTR4` は **同等〜高速**、Kimi 2.78T は NVLink により TP AllReduce（`~8〜11 ms` → `~1〜2 ms` 級）が大幅短縮され、`~200 GiB` MoE VRAM ＋ `512 GB` RAM が Full-SQ4 HARQ の SSD 読込もほぼ吸収するため **明確に高速化** する見込みです。
  - **`DGX-1`（`8× V100-SXM2 16GB`, `128 GiB` VRAM, `512 GB` RAM, NVLink）**：Kimi 2.78T は余裕で収まり（Spine `42.5 GiB` ＋ MoE VRAM `~78 GiB` ＋ `512 GB` RAM）NVLink の恩恵で **同等以上**；DS41 552B Pure AR `ECC-KTR4` も `LLAMA_TRELLIS_CACHE_GB=96〜100` と `512 GB` RAM により同等水準で動作見込み。
  - **`DGX-2`（`16× V100 32GB`, `512 GiB`, NVSwitch） / `DGX A100`（`8× A100 80GB`, `640 GiB`, `16 TB/s`）**：`DGX-2` は Kimi の `V8MB`＋Spine を **ほぼ丸ごと VRAM 常駐（Zero-SSD / Zero-PCIe）** でき、`DGX A100` は HBM2e 帯域自体が `2.2 倍` のため **検証機の約 1.5〜3 倍高速** が見込めます。
- **`2× 4TB DGX Spark`（2 台構成）**：**`Kimi-K3.1-Pro` (2.78T)** を **`2× 4TB DGX Spark`**（`256 GB` UMA・`200GbE`）で動かすためのスクリプト（`install_kimi_ktr4_dgx_spark.sh`・`run_kimi_ktr4_dual_dgx_spark.sh`）は用意しましたが、手元に 2 台環境がないため実機では試せていません。現在は堅実な **1 台計算＋1 台 `200GbE` RoCEv2 バッキング**構成ですが、物理的には **`200GbE` RoCEv2 越しの `TP2 × EP2`（Spine を TP2・MoE を EP2 分散）** により単一ユーザーでも 2 倍帯域（`546 GB/s`）・両機合計 `~170〜180 GiB`（約 19,000 体）ローカル常駐（AllReduce 遅延 `< 3 ms/tok`、Kimi 素 `~9.5〜10.5 tok/s` / `ECC-KTR4` `~5.5〜7.5 tok/s`、DS41 `~28〜35 tok/s` 級）が狙えます。**2 台目の DGX Spark をお持ちの方は、ぜひ `TP2 × EP2` 実装・検証に挑戦していただけると嬉しいです！** 手順は [`kimi-k31-pro-gb10/README_JA.md`](kimi-k31-pro-gb10/README_JA.md) に記載しています。

---

## 8. 謝辞・ライセンス

- 独自ソースコード・スクリプト・パッチは **MIT License**（[`LICENSE`](LICENSE)）で公開しています（モデル重みは非同梱）。
- 基盤ランタイム [`llama.cpp`](https://github.com/ggml-org/llama.cpp)、および DS41 エキスパート別ビット配分の着想源となった [akakeishin 氏の DS41-1214 ルーティング解析](https://gist.github.com/akakeishin/88e5bd2cf0a4a9c9d5992f53c2dac781)（ビットマップは MIT 下で独自再計測）に感謝いたします。
