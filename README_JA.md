# KISNnoichigeki 日本語解説ガイド

[English README](README.md) · **📘 [アーキテクチャ＆ソースコード完全図解 (`docs/KTR4_ARCHITECTURE_JA.md`)](docs/KTR4_ARCHITECTURE_JA.md)** · **🖥️ [V100+3090 単独 PC で Kimi 2.78T を動かす手順書](docs/KIMI_K31_PRO_ON_V100_3090_PC_GUIDE_JA.md)** · **📊 [Kimi 2.78T 圧縮スライド (`.pptx`)](docs/Kimi_K31_Pro_2.78T_Compression_Architecture_JA.pptx)** · [`ds41-trellis-v2`（DeepSeek-V4.1 552B 詳細）](ds41-trellis-v2/README.md) · [`kimi-k31-pro-gb10`（Kimi-K3.1-Pro 2.78T 詳細）](kimi-k31-pro-gb10/README.md) · [`V6` シリーズ（Lossless 投機・Mac・LingSante 560B）](docs/V6_SERIES.md)

---

## 1. KISNnoichigeki とは？

**KISNnoichigeki** は、データセンター専用の巨大 GPU クラスタや高価な InfiniBand がなくても、**手元のワークステーション（DGX Spark 1〜2 台、または中古 V100 / RTX 3090 を積んだ単独 PC）** で超巨大 Sparse MoE モデルを実用速度・高品質で動かすための、MIT ライセンスのオープンソース CUDA カーネル／推論ランタイム／自動制御キット集です。

現在メインで対応している 2 つのフロンティア MoE モデルは次の通りです。

- **`DeepSeek-V4.1-Flash-1214`（総パラメータ 552B / 40 MoE 層 × 384 エキスパート）**
- **`Kimi-K3.1-Pro`（総パラメータ 2.78T / 93 層・92 MoE 層 × 896 エキスパート）**

> **ライセンスと重みについての注意**：本リポジトリには **独自実装のソースコード・パッチ・スクリプト・実機検証の生ベンチマークログのみ** を収録しています。モデルの重みファイルは一切再配布していません。ご利用の際は各モデルおよびドラフターの配布元ライセンス（`DeepSeek-V4.1-Flash-1214` の MIT ライセンス、`Kimi-K3.1-Pro` ライセンス、NVIDIA Open Model Agreement 等）に従って別途取得してください。

---

## 2. 核心技術：`KTR4`（ECC-KTR4）の仕組み

従来の超低ビット量子化（1.5〜2.2 bit 級）はメモリを劇的に節約でき、SSD 読み込みなしで高速に動きますが、**ごく一部の難しいトークン（数式・コードの閉じ括弧・固有名詞・歴史年号など）で量子化誤差が Top-1 トークンを反転させてしまう** 問題がありました。

**`KTR4`（ECC-KTR4：Type-II HARQ Margin-Locked Dynamic-Overlay MoE）** は、無線通信の誤り訂正技術 **Type-II HARQ** の発想を MoE 推論へ持ち込むことで、このトレードオフを解決します。

![KISNnoichigeki KTR4 推論アーキテクチャ全体図](docs/kisnnoichigeki_ktr4_overview_ja.jpg)

> より詳しいステップ単位のシーケンス図・4 群アブレーション図・CUDA 最適化図・ファイル別解説・用語集は **[`docs/KTR4_ARCHITECTURE_JA.md`](docs/KTR4_ARCHITECTURE_JA.md)** をご覧ください。

```mermaid
flowchart TD
    A["入力プロンプト / 直前トークン"] --> B["高速パス: 超低ビット常駐推論<br/>DS41: KTR3 (97.4 GiB UMA / 107 GiB EP, 0 SSD)<br/>Kimi: V8MB 4-bit Top-1024 + SQ2 VRAM/DRAM"]
    B --> C["&lt;10 µs 直積オートマトン + 軟判定検査<br/>1. Top-1 vs Top-2 ロジットマージン (z1 - z2)<br/>2. ルータ重み付き低ビット被曝度<br/>3. 2-gram 反転記憶表 / 構文状態 (CODE / 数字 / PROSE)"]
    C -->|"大半のトークン (92〜95%)<br/>マージン十分 → そのまま確定"| D["出力トークン確定 &amp; KV コミット<br/>(オーバーヘッドほぼゼロ)"]
    C -->|"危険な数%のトークンだけ<br/>マージン不足・構文/数値境界"| E["外科的 4-bit オーバーレイ再検証<br/>DS41: 公式 4-bit MXFP4 Exact (io_uring 6 GB/s)<br/>Kimi: 選択的 Full-SQ4 4-bit オーバーレイ (T=1)"]
    E --> F["修復後のロジットで確定<br/>Top-1 変化の 2-gram を学習・記録"]
    F --> D
```

### 3 つのポイント（初学者向け）
1. **普段の 92〜95% は超低ビット常駐パスで爆速実行**
   - ほとんどのトークンでは 1 位候補と 2 位候補のスコア差（ロジットマージン）が十分大きいため、低ビット推論でも Top-1 は変わりません。そのまま高速パスで通します。
2. **怪しい数%の瞬間だけ 4-bit へ動的エスカレーション**
   - コードの構文・数字・マージンが狭いトークンだけを `< 10 µs` の決定論的オートマトンが検出し、その 1 トークン（および該当する高寄与の低ビットエキスパート）だけをローカル NVMe / Host DRAM の 4-bit オーバーレイで厳密再計算します。
3. **誠実な契約の明示（Lossless 保証ではありません）**
   - `KTR4` は **適応的混合精度（Adaptive Mixed-Precision）推論アーキテクチャ** であり、全トークンのビット完全一致（Lossless）を数学的に保証するものではありません。ただし、**DS41（552B）では 48 問マルチドメイン診断で公式 4-bit MXFP4 比 `47/48` 一致・改悪率 `0/38 (0.0%)`・WikiText-2 PPL `-27.1%` 改善・完了済み標準ベンチ `30/30` 正答** を実機で確認しています。
   - また、DS41 のエキスパート別ビット配分設計は [akakeishin 氏の DS41-1214 ルーティング解析](https://gist.github.com/akakeishin/88e5bd2cf0a4a9c9d5992f53c2dac781) から着想を得て、MIT ライセンス下で独自に 102,368 トークンのルーティング計測・ビットマップ再計算を行っています。

---

## 3. 対応する 4 つの主要構成 ＋ 10GbE 疎結合クラスタ構想

![3階層メモリ配置と10GbE疎結合クラスタ図解](docs/kisnnoichigeki_memory_and_cluster_ja.jpg)

### 将来構想：余剰 PC を 10GbE で繋ぐ疎結合ヘテロジニアス・クラスタ（※設計図・実機未検証）
- **狙い**：高価な InfiniBand や同一スペックの GPU 群を用意せず、研究室やオフィスに余っている不揃いな PC（例：`8 GB GPU + 32 GB DRAM` の一般 PC × 32 台 = 計 `256 GB VRAM + 1 TB DRAM`）を普通の **10GbE LAN** で結んで 552B〜2.78T を動かします。
- **重みではなく活性（Activation）を運ぶ Near-Memory MoE RPC**：エキスパート重み（`9〜18 MiB`）をネットワーク転送するのではなく、各ワーカー PC が担当エキスパートを自分の VRAM / DRAM に常駐させ、トークンあたりわずか **`10 KiB`（DS41）/ `14 KiB`（Kimi）** の FP16 活性ベクトル（重みの約 **1/1,000**）だけを往復させます（10GbE 単一ホップ理論回線時間は Kimi `92層 × T=16` で約 `33.8 ms/round`、実効時間は層あたりファンアウト台数・同期待ちに依存）。

### 主要 4 構成一覧（すべてターンキーの導入・起動スクリプト付き）

| # | ハードウェア構成 | 対象モデル | メモリ階層と特徴 | 導入・起動スクリプト | 検証状態 |
|---|---|---|---|---|---|
| **1** | **単独 `1× DGX Spark`**<br/>（128 GB UMA / 内蔵 NVMe） | **`DeepSeek-V4.1-Flash`<br/>(552B)** | `KTR4`（`97.44 GiB` KTR3 常駐 + 内蔵 NVMe 公式 4-bit MXFP4 オーバーレイ、`Swap = 0 B`） | [`install_ktr4_dgx_spark.sh`](ds41-trellis-v2/install_ktr4_dgx_spark.sh)<br/>[`run_server_dgx_spark.sh`](ds41-trellis-v2/scripts/run_server_dgx_spark.sh) | **実機検証済み**<br/>Pure AR `15.64 tok/s` / Vision JSON `35.93 tok/s` / `probes48 47/48` / GSM8K `19/20`（数学 `20/20`）/ LCB `6/6` / AIME24 `4/5` |
| **2** | **`2× 4TB DGX Spark`**<br/>（256 GB UMA / 200GbE QSFP） | **`Kimi-K3.1-Pro`<br/>(2.78T)** | `KTR4` Automaton HARQ（`41.66 GiB` Spine + `~160 GiB` 統合メモリ SQ2/DRAM + 4TB NVMe、静音 ~90W） | [`install_kimi_ktr4_dgx_spark.sh`](kimi-k31-pro-gb10/install_kimi_ktr4_dgx_spark.sh)<br/>[`run_kimi_ktr4_dual_dgx_spark.sh`](kimi-k31-pro-gb10/run_kimi_ktr4_dual_dgx_spark.sh) | ターンキー構築済み（`ROLE=backing\|compute`、実機 2 台構成は未測定） |
| **3** | **`V100×N + RTX 3090×N` 単独 PC**<br/>（`sm_70;sm_86`, 100GbE 不要） | **`DeepSeek-V4.1-Flash`<br/>(552B)** | `KTR4` / `KTR3`（`106.97 GiB` 100% Zero-SSD EP + Host-DRAM Engram + `32 GiB` DRAM Exact-4bit）<br/>`6× V100 16GB + 2× 3090` (`144 GiB`) / `4× V100 32GB + 2× 3090` (`176 GiB`) | [`install_ktr4_v100_32g_3090.sh`](ds41-trellis-v2/install_ktr4_v100_32g_3090.sh)<br/>[`run_server_ktr4_4xv100_32g_2x3090.sh`](ds41-trellis-v2/scripts/run_server_ktr4_4xv100_32g_2x3090.sh) | **実機 `sm_70;sm_86` 検証済み**<br/>Gate-1 全通過、`KTR3` ピーク **`67.44 tok/s`**（Code `52.60`, Vision JSON `67.44`） |
| **4** | **`V100×N + RTX 3090×N` 単独 PC**<br/>（`sm_70;sm_86`, ローカル NVMe RAID, 100GbE 不要） | **`Kimi-K3.1-Pro`<br/>(2.78T)** | `KTR4` + C++ `pipeline_3gpu` `c_loop` + `V8MB`（4-bit Top-1,024 常駐）+ 選択的 Full-SQ4 オーバーレイ + GPU GQA + 動的 Direct-AR<br/>`6× V100 16GB + 2× 3090` (`144 GiB`) / `8× V100 16GB + 2× 3090` / `4× V100 32GB + 2× 3090` | [`install_kimi_ktr4_4xv100_32g_2x3090.sh`](kimi-k31-pro-gb10/install_kimi_ktr4_4xv100_32g_2x3090.sh)<br/>[`run_kimi_ktr4_6xv100_16g_2x3090.sh`](kimi-k31-pro-gb10/run_kimi_ktr4_6xv100_16g_2x3090.sh)<br/>[`run_kimi_ktr4_4xv100_32g_2x3090.sh`](kimi-k31-pro-gb10/run_kimi_ktr4_4xv100_32g_2x3090.sh) | **実機 `6× V100 + 2× 3090` 検証済み**<br/>93/93 層 Spine 完全常駐 + 7-GPU EP MoE（詳細は下表・生ログ参照） |

---

## 4. 実機ベンチマーク結果（すべて未編集の生ログ公開）

### 4-1. `DeepSeek-V4.1-Flash-1214`（552B）— `1× DGX Spark` (`Swap = 0 B`, `T = 0`)

| 実験項目 | `KTR3` 単体（ベースライン） | **`KTR4`（選択的 公式 4-bit MXFP4 オーバーレイ）** | 監査用生ログ |
|---|---:|---:|---|
| **Pure AR 速度 & 既知エラー修復** | `19.59 tok/s`（既知 5 問すべて失敗） | **`15.64 tok/s`**（JA `17.48`, Rust `17.24`, Math `16.16–18.70`）・**5/5 完全修復**（検証率 `7.4%`, 平均 `153.5 ms`） | [`bench_ktr4_lowbit_ar_nvme_v3_fullpre.json`](ds41-trellis-v2/benchmarks/bench_ktr4_lowbit_ar_nvme_v3_fullpre.json) |
| **All-in-One（`DSpark Q8_0` + BF16 Vision + Grouped）** | Vision JSON `38.03` / Seq `36.69` / Long512 `22.36` | Vision JSON **`35.93 tok/s`** (`94.5%`) / Seq **`29.10`** / Long512 **`25.76`**（検証率 `5.6%`） | [`bench8_ktr4_dspark_vision_v31_nvme_gb10.json`](ds41-trellis-v2/benchmarks/bench8_ktr4_dspark_vision_v31_nvme_gb10.json) |
| **48 問マルチドメイン診断（vs 公式 4-bit MXFP4）** | Top-1 `38/48` (`79.2%`)・Mean KL `0.3087` | **Top-1 `47/48` (`97.9%`)**・Top-5 **`48/48` (`100%`)**・Mean KL **`0.0178`**（**17.3× 改善**）・**改悪 `0/38 (0.0%)`** | [`ktr4_4arm_ablation_summary.json`](ds41-trellis-v2/benchmarks/ktr4_4arm_ablation_summary.json) |
| **WikiText-2 PPL（1-tok AR デコード側のみ）** | 標準 `6.1610` / 難所 Naktong `13.7658` | 標準 **`4.4938`**（**-27.1%**）/ 難所 Naktong **`9.5439`**（**-30.7%**） | [`ppl_ktr4_lowbit_wikitext2_32x512.log`](ds41-trellis-v2/benchmarks/ppl_ktr4_lowbit_wikitext2_32x512.log) |
| **未見標準ベンチ（GSM8K / LiveCodeBench / AIME 2024）** | — | **GSM8K `19/20`**（OpenAI データ誤植訂正後 **`20/20`**）・**LCB `6/6` (`100%`)**・**AIME 2024 `4/5`**（完了 30 問中 誤答 0） | [`ktr4_v31_std_eval_results.json`](ds41-trellis-v2/benchmarks/ktr4_v31_std_eval_results.json) · [`ktr4_v32_aime_lcb_diag.json`](ds41-trellis-v2/benchmarks/ktr4_v32_aime_lcb_diag.json) |

#### 4 群アブレーション：Exact Prefill と Decode 検証の寄与切り分け

![KTR4 実機実証：4群アブレーションと Spine T=1 Fast-GEMV 最適化](docs/kisnnoichigeki_ablation_and_fastgemv_ja.jpg)
`1× DGX Spark` での厳密な 2×2 実験により、**Exact Prefill がプロンプト側 KV の量子化ドリフトを 11.3× 削減**し（速度維持率 `96.9%`）、**Decode 側 HARQ 検証が残りの改悪を `0/38` まで治癒して複数トークン誤りを修復する** 相乗効果が確認されています。

| 実験群 | Exact Prefill | Decode 選択検証 | `probes48` Top-1 | Mean KL (`nats`) | 改悪率 | デコード速度 | 5 問修復 |
|---|---|---|---:|---:|---:|---:|---:|
| Arm A（`KTR3` のみ） | OFF | OFF | `38/48` (`79.2%`) | `0.3087` | `0/38` | `19.67 tok/s` | `3/5` |
| Arm B（Prefill のみ） | **ON** | OFF | `45/48` (`93.8%`) | `0.0272` | `1/38` | **`19.06 tok/s`** | `4/5` |
| Arm C（Decode のみ） | OFF | **ON** | `39/48` (`81.2%`) | `0.2841` | `0/38` | `14.60 tok/s` | `2/5` |
| **Arm D（フル `KTR4`）** | **ON** | **ON** | **`47/48` (`97.9%`)** | **`0.0178`** | **`0/38` (`0.0%`)** | `15.22 tok/s` | **`5/5`** |

### 4-2. `Kimi-K3.1-Pro`（2.78T）— `6× V100 16GB + 2× RTX 3090` (`144 GiB` VRAM, 単独機・100GbE 不要)

2.78 兆パラメータの Kimi を 1 台のマルチ GPU PC（`144 GiB` VRAM + `128 GB` RAM + ローカル NVMe RAID）で動かす場合、次の 4 段階の最適化を積み上げています。

1. **93/93 層 `balanced` Spine 3-GPU パイプライン常駐 (`41.66 GiB`) + C++ `c_loop`**
   - 従来の Python 93 層ループ（`2.15–2.65 tok/s`, E2E `48–64s`）を C++ シングルループへ統合し、プリフィルを `2.88×`（`59.6 tok/s`）・デコードを大幅高速化。
2. **GPU オンライン Softmax GQA ドラフター (`9.5–15.4×`) + オートマトン動的 Direct-AR**
   - 自由日本語会話のように投機受諾長 `tau` が短い区間では自動的に `T=1` Direct-AR へ切替え、コード等の高 `tau` 区間では `T=16` ツリーへ自動復帰。
3. **`KISNV8MB`（4-bit Top-1,024 ニューロン混載）+ 選択的 Full-SQ4 4-bit オーバーレイ (`T=1` 外科的検証)**
   - 従来の 2-bit SQ2（`fine_m=0`）では非コード 15Q は `10/11 (90.9%)`・GSM8K `7/10` に達した一方、実行可能 Python は括弧脱落等で `2/9 (22.2%)` に留まっていました。
   - 同じ `8.86 MiB` VRAM スロットへ重要上位 1,024 ニューロンを 4-bit 格納する `KISNV8MB`（追加 VRAM `0 B`）と、不確実な 1 トークン（および未 4-bit 化の高寄与エキスパート）だけを 4-bit Full-SQ4（`3,072/3,072` ニューロン）へ昇格する DeepSeek 式 `lowbit` KTR4 フィルタにより、コード実行品質を大幅に回復します。
4. **`T=1` 高帯域 Spine GEMV（`KIMI_V7_SPINE_FAST_GEMV=1`）**
   - `T=1` 実測プロファイルで全ステップ時間の **77.7%（`91.67 ms / 118.02 ms`）** を占めていた Spine 5 形式（NVFP4 / INT8 / MXFP8 / BF16 / FP32）の `T=1` カーネルを刷新：NVFP4 は **2 行/warp コアレス `float4` 活性共有 + `128B` コアレス `uint32` + 1 命令 `__shfl_sync` レジスタ LUT**（RTX 3090 **`1.44×`**, V100 **`1.48×`**）、MXFP8 は **`uint2` 256B 完全コアレス + `s_fp8_f32` LUT**（RTX 3090 **`1.70×`**, V100 **`1.59×`**）、小 `out_dim` には決定論的 Split-K を導入し、両 GPU で **34/34 Gate-1 PASS (`cos = 1.00000000`, `det = 0`, 警告ゼロ)** を確認済み。

| 単独 PC 実機構成 (`6× V100 16GB + 2× RTX 3090`, `T=0.0`) | 速度・検証レイテンシ | 33 問監査・ライブ対話の実測結果（正直な開示） | 生ログ |
|---|---|---|---|
| **2-bit SQ2 常駐 + Auto-AR (`fine_m=0`, `PREFILL_MAX_COLD=4`)** | 会話 `5.09 / 5.18 tok/s` (`19.5–20.7s` E2E) · GSM8K/コード **`6.3–16.2 tok/s`** | 非コード 15Q `10/11 (90.9%)`・GSM8K `7/10`・監査 `3/4`・Python 実行 `2/9` | [`prefill4_eval15q_v2.json`](kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_ktr4_prefill4_eval15q_v2.json) · [`prefill4_eval18q.json`](kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_ktr4_prefill4_eval18q.json) |
| **`V8MB` (`6,624`) + `Fast-GEMV` + Top-4 枠内 `lowbit` Full-SQ4 + 数字保護 + `KEEP_PAGECACHE=1`** | 検証 **`6,119 → 2,008 ms` (`3.05×` 高速化)**・DRAM Full-SQ4 命中 **`76.2%`**（NVMe ミス **`4.58×` 削減**）・会話 `3.37 / 4.21 tok/s`・`B1/B2` `5.0 tok/s` E2E | **公式 15Q `12/15`（非コード全 `11/11` [100%] PASS！`Q02/Q03/Q05/H03` 全回復）**・監査 `2/4`・タイムアウト `0`・母娘 4 ターン完走（娘 DS41 `14.6–14.9 tok/s`）。※`CODE_MAX_COLD=0`＋`skip_v8mb=1` の副作用で GSM8K `6/10`・Python 実行 `1/9` に留まる課題も正直に記録 | [`v8mb_fastgemv_fix4_eval15q_v2.json`](kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_eval15q_v2.json) · [`v8mb_fastgemv_fix4_eval18q.json`](kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_eval18q.json) · [`v8mb_fastgemv_fix4_4t.json`](kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_4t.json) |

> このスペック（`V100×6 + RTX 3090×2` 単独 PC）での詳細な配線・ビルド・チューニング手順は **[`docs/KIMI_K31_PRO_ON_V100_3090_PC_GUIDE_JA.md`](docs/KIMI_K31_PRO_ON_V100_3090_PC_GUIDE_JA.md)** をご覧ください。

---

## 5. かんたん導入・起動手順（コピペで実行可能）

### ① `DeepSeek-V4.1-Flash`（552B）を `1× DGX Spark` で動かす
```bash
git clone https://github.com/lynnlynnz3/KISNnoichigeki.git
cd KISNnoichigeki/ds41-trellis-v2

# ビルド + Gate-1 自己テスト (12/12 PASS を確認)
./install_ktr4_dgx_spark.sh --llama-src /path/to/llama-src

# KTR4 (ECC-KTR4) 有効で OpenAI 互換サーバ起動 (Swap = 0 B)
LLAMA_KTR4_ECC=1 ./scripts/run_server_dgx_spark.sh
```

### ② `DeepSeek-V4.1-Flash`（552B）を `V100×N + RTX 3090×N` 単独 PC で動かす
```bash
cd KISNnoichigeki/ds41-trellis-v2
./install_ktr4_v100_32g_3090.sh --llama-src /path/to/llama-src
./scripts/run_server_ktr4_4xv100_32g_2x3090.sh
```

### ③ `Kimi-K3.1-Pro`（2.78T）を `V100×N + RTX 3090×N` 単独 PC で動かす（100GbE 不要）
```bash
cd KISNnoichigeki/kimi-k31-pro-gb10

# 5 本のネイティブライブラリ構築 + ゲートテスト実行
./install_kimi_ktr4_4xv100_32g_2x3090.sh

# 起動（必ず CUDA_VISIBLE_DEVICES の先頭 2 枚に 24GB RTX 3090 の PCI ID を指定！）
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ./run_kimi_ktr4_6xv100_16g_2x3090.sh
# 32GB V100 x4 + 3090 x2 構成の場合:
# ./run_kimi_ktr4_4xv100_32g_2x3090.sh
```

### ④ `Kimi-K3.1-Pro`（2.78T）を `2× 4TB DGX Spark`（200GbE）で動かす
```bash
# 両方の Spark でインストール
cd KISNnoichigeki/kimi-k31-pro-gb10
./install_kimi_ktr4_dgx_spark.sh

# Spark #2 (NVMe ストレージ側):
ROLE=backing ./run_kimi_ktr4_dual_dgx_spark.sh
# Spark #1 (推論計算側):
ROLE=compute ./run_kimi_ktr4_dual_dgx_spark.sh
```

### ⑤ おまけ：2 ノード母娘ライブ対話デモ（`Kimi 2.78T` × `DeepSeek 552B`）
2 台のマシンで動かした Kimi（母）と DeepSeek（反抗期の娘）にリアルタイム会話させ、JSON/Markdown ログを残せる標準ライブラリ完結スクリプトを同梱しています。
```bash
python3 scripts/kimi_ds41_oyako_chat.py \
  --kimi-url http://<orchestra-ip>:18450 \
  --ds-url   http://<dgx-spark-ip>:18445 \
  --turns 4
```

---

## 6. リポジトリ構成マップ（読む順番ガイド）

初めて読む方は、まず関心のあるモデルフォルダの `README.md` と `install_*.sh` から追い始めるのがおすすめです。

```text
KISNnoichigeki/
├── README.md                 # 英語メインページ
├── README_JA.md              # 本ページ（日本語総合解説）
├── docs/
│   ├── KTR4_ARCHITECTURE_JA.md                           # KTR4 日本語アーキテクチャ＆ソースコード完全図解
│   ├── KIMI_K31_PRO_ON_V100_3090_PC_GUIDE_JA.md          # V100×6 + RTX 3090×2 単独 PC で Kimi 2.78T を動かす完全ガイド
│   ├── Kimi_K31_Pro_2.78T_Compression_Architecture_JA.pptx # Kimi 2.78T 圧縮・推論アーキテクチャ PowerPoint (12枚)
│   ├── kisnnoichigeki_ktr4_overview_ja.jpg               # KTR4 推論フロー＆4構成インフォグラフィック
│   ├── kisnnoichigeki_memory_and_cluster_ja.jpg          # 3階層メモリ配置＆10GbEクラスタ図解
│   ├── kisnnoichigeki_ablation_and_fastgemv_ja.jpg       # 4群アブレーション＆Spine Fast-GEMV 図解
│   ├── kisnnoichigeki_kimi_v8mb_compression_ja.jpg       # Kimi エキスパート圧縮フォーマット (SQ2/V8MB/Full-SQ4) 図解
│   ├── V6_SERIES.md                                      # V6 シリーズ (Lossless 投機・Apple Silicon Mac 等)
│   └── LINGSANTE_BEGINNER_INSTALL_GUIDE.md               # 初心者向け医療 560B かんたん導入ガイド
├── ds41-trellis-v2/          # DeepSeek-V4.1-Flash-1214 (552B) KTR4 / KTR3 / KTR2
│   ├── cuda/                 # Trellis v2 & MXFP4 Exact オーバーレイ CUDA カーネル
│   ├── runtime/              # KTR4 Margin-Lock コントローラ & Gate-1 テスト (12/12)
│   ├── configs/              # MIT 独自計測 40 層ビットマップ
│   ├── scripts/              # 起動ランチャ & ビルドパッチ
│   └── benchmarks/           # 監査用 生 JSON / PPL ログ一式
├── kimi-k31-pro-gb10/        # Kimi-K3.1-Pro (2.78T) KTR4 / V8MB / V7
│   ├── src/                  # Spine CUDA エンジン / MoE ランタイム / C++ オートマトン / KTR4 制御
│   ├── install_*.sh          # DGX Spark / V100+3090 向けワンコマンド導入スクリプト
│   ├── run_*.sh              # 各ハードウェア向け起動ランチャ
│   └── results/              # 監査用 生 JSON ログ一式
├── patches/                  # V6.x C++/CUDA パッチ群
├── scripts/                  # 母娘対話デモ・自己蒸留・テレメトリ UI
└── paper/                    # 技術論文アーカイブ (V1〜V4)
```

---

## 7. 謝辞・ライセンス

- 本リポジトリの独自ソースコード・スクリプト・パッチは **MIT License**（[`LICENSE`](LICENSE)）のもとで公開しています。
- 基盤推論ランタイムとして [`llama.cpp`](https://github.com/ggml-org/llama.cpp)、エキスパート別ビット配分の着想として [akakeishin 氏の DS41-1214 ルーティング解析](https://gist.github.com/akakeishin/88e5bd2cf0a4a9c9d5992f53c2dac781)（ビットマップ自体は MIT 下で独自再計算）に深く感謝いたします。
