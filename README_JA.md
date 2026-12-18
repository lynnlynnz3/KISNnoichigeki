# KISNnoichigeki 日本語ガイド

[🇬🇧 English](README.md) · **📘 [なぜ動くか・ECC精度回復 図解](docs/HOW_IT_FITS_AND_RUNS_JA.md)** · **📊 [速度・精度の測定法と結果](docs/BENCHMARKS_AND_METHODOLOGY_JA.md)** · **[コード構造図解](docs/KTR4_ARCHITECTURE_JA.md)** · **[V100+3090 手順書](docs/KIMI_K31_PRO_ON_V100_3090_PC_GUIDE_JA.md)** · [`ds41-trellis-v2` (DeepSeek 552B)](ds41-trellis-v2/README_JA.md) · [`kimi-k31-pro-gb10` (Kimi 2.78T)](kimi-k31-pro-gb10/README_JA.md)

**KISNnoichigeki** は、データセンター級の巨大クラスタや InfiniBand を使わず、**手元のワークステーション（DGX Spark 1〜2 台、または中古 V100 / RTX 3090 を積んだ単独 PC）** で超巨大 Sparse MoE モデル（**`DeepSeek-V4.1-Flash` 552B**・**`Kimi-K3.1-Pro` 2.78T**）を実用速度で動かすための MIT オープンソース CUDA カーネル／推論ランタイム／自動制御キット集です。

> **配布範囲と誠実な検証契約**：本リポジトリは **独自実装コード・パッチ・スクリプト・未編集の生ベンチマークログのみ** を収録し、モデル重みは一切再配布しません。また、`KTR4` は **適応的混合精度（Adaptive Mixed-Precision）推論** であり、全トークンのビット完全一致（Lossless）を数学的に保証するものではありません。

---

## 1. ひと目でわかる実機ベンチマーク一覧（最新）

> **詳しい測定方法と全結果**：Decode/E2E 計測ルール・Gate-1 検証・4群アブレーション・1 トークン逐次 AR PPL・33 問監査の詳細は **[速度・精度の測定方法と実測結果まとめ](docs/BENCHMARKS_AND_METHODOLOGY_JA.md)** をご覧ください。

### 1-1. `DeepSeek-V4.1-Flash-1214`（552B, 40 MoE 層 × 384 体）

| マシン | モード・用途 | 実測デコード速度 (`tok/s`) | 精度・品質（実機検証） | 生ログ |
|---|---|---:|---|---|
| **単体 `1× DGX Spark`** (`128 GB` UMA, `Swap = 0 B`) | **`KTR4` Pure AR** *(通常チャット推奨・4-bit 動的修復 ON)* | **日本語 `16.4〜17.5`** / Rust `17.24` / 数学 `16.2〜18.7`<br/>*(※意図的エラー誘発5問込み8問平均 `15.64`)* | **`probes48` `47/48` (`97.9%`)**・**改悪 `0/38`**・KL **`17.3×` 改善**・WikiText-2 PPL **`4.49`** (`-27.1%`)・GSM8K `19/20` (数学 `20/20`)・LCB **`6/6`**・AIME24 **`4/5`**・既知誤答 **`5/5` 修復** | [`bench_ktr4_ar`](ds41-trellis-v2/benchmarks/bench_ktr4_lowbit_ar_nvme_v3_fullpre.json) · [`4arm`](ds41-trellis-v2/benchmarks/ktr4_4arm_ablation_summary.json) · [`std_eval`](ds41-trellis-v2/benchmarks/ktr4_v31_std_eval_results.json) |
| **単体 `1× DGX Spark`** (`128 GB` UMA, `Swap = 0 B`) | **`KTR4` All-in-One** *(DSpark Q8_0 + BF16 Vision 同居)* | **Vision JSON `35.93`** / 数列 **`29.10`** / 長文 **`25.76`** / Code `16.50`<br/>*(※Vision+DSpark同居時の日本語自由文のみ `11.5〜14.0`)* | 再検証率 `5.6%` (`173.4 ms`)、Vision OCR / JSON 正答 | [`bench8_ktr4`](ds41-trellis-v2/benchmarks/bench8_ktr4_dspark_vision_v31_nvme_gb10.json) |
| **単体 `1× DGX Spark`** (`128 GB` UMA, `Swap = 0 B`) | **`KTR3` Pure AR** *(100% Zero-SSD ベースライン)* | **日本語 `19.7〜20.3`** *(全体平均 **`19.95`**)* | `probes48` `38/48` (`79.2%`)・Top-5 `47/48`・PPL `6.16`（4-bit 修復なし） | [`bench6_ktr3`](ds41-trellis-v2/benchmarks/bench6_ktr3_mit_97g_zerossd_gb10.json) |
| **単独 PC `6× V100 16GB + 2× RTX 3090`** (`144 GiB` VRAM) | **`KTR3` All-in-One** *(100% Zero-SSD EP + DSpark + Vision)* | **Vision JSON `67.44`** / 数列 **`56.11`** / Code **`52.60`** / **日英会話 `29.7〜30.4`** | Prefill `197〜218 tok/s`・MoE SSD 読込 **`0.000 GB`** | [`bench8_orch`](ds41-trellis-v2/benchmarks/bench8_ktr3_dspark_vision_grouped_orch_8gpu.json) |

> **※なぜ `1× DGX Spark` の All-in-One だけ日本語が `11.5〜14.0 tok/s` なのか？**  
> `128 GB` UMA に `DSpark Q8_0 (7.43 GiB)`＋`BF16 Vision (0.91 GiB)` を同時常駐させると、MoE 常駐枠が `97.44 → 88.5 GiB` に削られて日本語で `~9 GiB` のコールド層が NVMe に逃げるためです。**通常チャット用の Pure AR 構成（`100% Zero-SSD`）なら単体 Spark でも日本語 `16.4〜17.5 tok/s` (`KTR4`) / `19.95 tok/s` (`KTR3`)** が出ます。`144 GiB` VRAM の単独 PC では全部入りでも日本語 `29.7〜30.4 tok/s` を維持します。

### 1-2. `Kimi-K3.1-Pro`（2.78T, 93 層・92 MoE 層 × 896 体）

| マシン | モード・用途 | 実測デコード速度 (`tok/s`) | 精度・品質（正直な実測） | 生ログ |
|---|---|---:|---|---|
| **単独 PC `6× V100 16GB + 2× RTX 3090`** (`144 GiB` VRAM, 100GbE 不要) | **高速チャット Direct-AR** (`Full k=16`, `V8MB` 4-bit Top-1,024, `Fast-GEMV`) | **`8.15〜8.85`** *(E2E `5.96〜7.02`)*<br/>*(参考 `k=8`: `9.73`)* | 日本語解説・通常会話クリーン（追加 VRAM `0 B` で `6,624` 体を `V8MB` 常駐） | [詳細ページ参照](kimi-k31-pro-gb10/README_JA.md) |
| **単独 PC `6× V100 16GB + 2× RTX 3090`** (`144 GiB` VRAM) | **軽量 `KTR4` + Auto-AR** (`Full k=16`, 2-bit SQ2, `PREFILL_MAX_COLD=4`) | **日本語対話 `5.09〜5.18`** *(E2E `19.5〜20.7s`)* / **GSM8K・コード `6.3〜16.2`** | 非コード 15Q **`10/11 (90.9%)`**・GSM8K `7/10`・監査 `3/4`・Python 実行 `2/9` | [`eval15q`](kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_ktr4_prefill4_eval15q_v2.json) · [`eval18q`](kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_ktr4_prefill4_eval18q.json) |
| **単独 PC `6× V100 16GB + 2× RTX 3090`** (`144 GiB` VRAM) | **`V8MB` + `Fast-GEMV` + Top-4 選択的 Full-SQ4 `KTR4`** (`KEEP_PAGECACHE=1`) | **日本語対話 `3.37〜4.21`** / `B1・B2` `5.0` E2E<br/>*(検証 `6,119 → 2,008 ms`, `3.05×` 高速化)* | **公式 15Q `12/15`（非コード全 `11/11` [100%] PASS！）**・タイムアウト `0`・DRAM 命中 `76.2%` *(※`CODE_MAX_COLD=0` 時は Python `1/9` の課題あり)* | [`fix4_15q`](kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_eval15q_v2.json) · [`fix4_18q`](kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_eval18q.json) · [`fix4_4t`](kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_4t.json) |

---

## 2. 3 ステップでわかる仕組み：`KTR4`（ECC-KTR4）

従来の超低ビット量子化（1.5〜2.2 bit）は高速ですが、**数式・コードの閉じ括弧・固有名詞・歴史年号など、ごく一部の難しいトークンで 1 位候補が誤反転する**弱点がありました。`KTR4` は無線通信の誤り訂正 **Type-II HARQ** を MoE 推論へ組み込み、**「普段は超低ビット常駐で爆速、怪しい数%だけ 4-bit で外科的再検証」** を行います。

![KISNnoichigeki KTR4 推論アーキテクチャ全体図](docs/kisnnoichigeki_ktr4_overview_ja.jpg)

1. **普段の 92〜95% は超低ビット常駐で追加 I/O ゼロ**
   - DS41 は `KTR3` (`97.44 GiB` UMA / `106.97 GiB` EP) で全 384 体を常駐、Kimi は `V8MB`（同一 `8.86 MiB` 枠に重要上位 1,024 ニューロンを 4-bit 混載）で主要 6,624 体を VRAM 常駐させます。
2. **`< 10 µs` の C++ 直積オートマトンが「危ない瞬間」だけを検出**
   - 1 位と 2 位のロジット差（マージン `z1 - z2`）、ルータ重み付き低ビット被曝度、2-gram 反転記憶表、構文状態（`CODE_SYNTAX` / 数字保護 `FACT_LOCK` / UTF-8 / 反復抑止）を同時監視します。
3. **危ない数%のトークンだけ 4-bit オーバーレイへ外科的昇格**
   - DS41 は公式 4-bit MXFP4（`io_uring` 6 GB/s）で昇格エキスパートの全ニューロンを 100% 復元。Kimi は未 `V8MB` 化の高寄与体だけを Full-SQ4（`3,072/3,072` ニューロン）へ昇格します。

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
| **3** | **`V100×N + RTX 3090×N` 単独 PC** (`sm_70;sm_86`, 100GbE 不要) | `DeepSeek-V4.1` (552B) | [`install_ktr4_v100_32g_3090.sh`](ds41-trellis-v2/install_ktr4_v100_32g_3090.sh) · [`run_server_ktr4_4xv100_32g_2x3090.sh`](ds41-trellis-v2/scripts/run_server_ktr4_4xv100_32g_2x3090.sh) | **実機検証済み** |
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

### `Kimi-K3.1-Pro` (2.78T) — `V100×N + RTX 3090×N` 単独 PC（100GbE 不要）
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

## 7. 謝辞・ライセンス

- 独自ソースコード・スクリプト・パッチは **MIT License**（[`LICENSE`](LICENSE)）で公開しています（モデル重みは非同梱）。
- 基盤ランタイム [`llama.cpp`](https://github.com/ggml-org/llama.cpp)、および DS41 エキスパート別ビット配分の着想源となった [akakeishin 氏の DS41-1214 ルーティング解析](https://gist.github.com/akakeishin/88e5bd2cf0a4a9c9d5992f53c2dac781)（ビットマップは MIT 下で独自再計測）に感謝いたします。
