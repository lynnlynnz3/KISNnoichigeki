# `KTR4`（ECC-KTR4）日本語アーキテクチャ＆ソースコード完全図解

← [日本語トップガイド (README_JA.md)](../README_JA.md) · [V100+3090 PC 実機導入ガイド](KIMI_K31_PRO_ON_V100_3090_PC_GUIDE_JA.md) · [圧縮スライド (`.pptx`)](Kimi_K31_Pro_2.78T_Compression_Architecture_JA.pptx) · [English README](../README.md) · [DS41 詳細](../ds41-trellis-v2/README.md) · [Kimi 詳細](../kimi-k31-pro-gb10/README.md)

このドキュメントは、初めて **KISNnoichigeki** のソースコードを読むプログラマー・技術者向けに、**用語・実行の流れ・メモリ階層・CUDA 最適化の理由・ファイルの役割・Gate-1 検証方法** を日本語と図解でまとめた解説書です。  
**実機検証済みの実装** と **将来構想（未実測の設計図）** は明確に区別して記載しています。

---

## 1. 初めて読む人のための「読む順番」ガイド

1. **概念をつかむ（5 分）**：本ページの第 2〜4 節（用語集・`KTR4` 処理フロー・シーケンス図）を読む。
2. **ハードウェア配置を見る（5 分）**：第 5〜6 節（DGX Spark / V100+3090 のメモリ階層と 2 モデルの違い）を読む。
3. **ソースコードとテストをたどる（10 分）**：第 9 節のファイル役割一覧に従い、まず **Gate-1 テスト** を実行して「正しさの境界」を確認してから本体コードを読む。

---

## 2. 用語集（初学者向け）

| 用語 | かんたんな意味 |
|---|---|
| **Sparse MoE** | 全パラメータのうち、1 トークンごとに「ルータが選んだ数個のエキスパートだけ」を計算するモデル構造。DS41 は 384 体中 6 体、Kimi は 896 体中 16 体を使う。 |
| **Spine（背骨）** | Attention（KDA / DSA）、LayerNorm、ルータ、共有エキスパートなど「毎トークン必ず計算する常駐部分」。ここが遅いと MoE をいくら速くしても全体が速くならない。 |
| **KTR3** | DS41 (552B) 向けの 1.0〜3.0 bit 混合 Trellis 量子化パック（`97.44 GiB`）。1 台の 128 GB DGX Spark に全 40 層 MoE が SSD 読込ゼロで丸ごと常駐する。 |
| **`KTR4` (ECC-KTR4)** | 無線通信の誤り訂正 **Type-II HARQ** の発想を MoE 推論へ適用した適応的混合精度アーキテクチャ。普段は超低ビット高速パスで走り、不確実な数%のトークンだけ 4-bit で外科的再検証する。 |
| **ロジットマージン (`z1 - z2`)** | 次トークン予測における「1 位候補と 2 位候補のスコア差」。差が大きいときは低ビット誤差があっても 1 位が入れ替わりにくく、差が小さいときだけ危険になる。 |
| **直積オートマトン** | UTF-8 検査・Anti-Echo（入力反復防止）・Cycle-Breaker（ループ防止）・構文 PDA（括弧/コードブロック状態）を `< 10 µs` で同時追跡する決定論的 C++ 状態機械。 |
| **`V8MB` (Candidate-D)** | Kimi (2.78T) 向け活性校正・非対称ハイブリッド形式。従来の 2-bit SQ2 と **同じ `8.865 MiB` スロット内（`9,293,056 B <= 9,295,872 B`, 追加 VRAM `0 B`）** に、重要上位 1,024 ニューロンを 4-bit Nested Lloyd-Max、中位 1,136 ニューロンを活性校正 2-bit、下位 912 ニューロンを 0-bit 枝刈りで収容する。 |
| **Full-SQ4 (`m=3072`)** | Kimi の 1 エキスパート全 3,072 ニューロンを 4-bit で計算する高精度オーバーレイ（`16.734 MiB/体`）。`KTR4` 再検証時のみ必要な高寄与エキスパートへ適用する。 |
| **Exact Prefill** | プロンプト（入力文）処理時だけ 4-bit 精度で KV キャッシュを構築する手法。後続生成全体への量子化ドリフトの波及を根元で断つ。 |
| **Gate-1 検証** | 速度測定の**前に**必ず通す単体正確性・決定論性・境界条件テスト（`-Wall -Wextra -Werror` 警告ゼロ＋数値誤差・ビット再現性チェック）。 |

---

## 3. 図解：`KTR4`（ECC-KTR4）の推論フロー

![KISNnoichigeki KTR4 全体図](kisnnoichigeki_ktr4_overview_ja.jpg)

![ECC-KTR4 の仕組み：通信理論 Type-II HARQ による MoE 動的誤り訂正](kisnnoichigeki_ecc_ktr4_harq_ja.jpg)

![KISNnoichigeki C++ 直積オートマトン内部構造図](kisnnoichigeki_product_automaton_ja.jpg)

### 3-1. トークン単位の判定と外科的再検証フロー

```mermaid
flowchart TD
    IN["入力トークン (T=1 Direct-AR または T=16 投機ツリー)"] --> FAST["高速常駐パス実行<br/>DS41: KTR3 (97.4 GiB UMA / 107 GiB EP)<br/>Kimi: V8MB 4-bit Top-1024 + SQ2 VRAM/DRAM"]
    FAST --> LOGITS["高速パス ロジット出力 &amp; Top-1 / Top-2 抽出"]
    LOGITS --> JUDGE{"&lt;10 µs KTR4 軟判定<br/>1. margin (z1 - z2) &lt; 閾値?<br/>2. 構文状態 CODE / 数字保護?<br/>3. 2-gram 反転履歴あり?<br/>4. 低ビット被曝度 E_low 高?"}

    JUDGE -->|"安全 (大半: 約 92〜95%)<br/>マージン十分"| COMMIT["そのまま確定 &amp; KV コミット<br/>(追加 I/O ゼロ・高速維持)"]
    JUDGE -->|"危険 (約 5〜8%)<br/>反転リスクあり"| RETRY["外科的 4-bit オーバーレイ再検証 (T=1)<br/>DS41: 公式 4-bit MXFP4 (io_uring 6 GB/s)<br/>Kimi: 選択的 Full-SQ4 (lowbit フィルタ)"]
    RETRY --> LEARN["Top-1 変化あり → 2-gram 反転表へ記録<br/>(一過性ノイズは実証反転率で自動冷却)"]
    LEARN --> COMMIT
```

### 3-2. 1 ステップ実行のタイムライン（通常時 vs 再検証時）

```mermaid
sequenceDiagram
    participant Auto as 直積オートマトン (C++ / &lt;10 µs)
    participant Spine as Spine GPU (Attention + Router)
    participant FastMoE as 常駐 MoE (VRAM KTR3 / V8MB)
    participant Exact4 as 4-bit オーバーレイ (DRAM / NVMe)

    Note over Auto,Exact4: 【通常トークン (約 92〜95%)】追加 I/O ゼロ
    Auto->>Spine: 状態通知 (PROSE / CODE / 数字)
    Spine->>FastMoE: 活性ベクトル x + ルーティング (Top-K)
    FastMoE-->>Spine: MoE 出力 y (VRAM 完結)
    Spine->>Auto: ロジット出力 (margin 十分大)
    Auto-->>Spine: 再検証スキップ → 即時 KV コミット

    Note over Auto,Exact4: 【危険トークン (約 5〜8%)】T=1 外科的再検証
    Spine->>Auto: ロジット出力 (margin 低下 / 構文・数字境界)
    Auto->>Exact4: 対象 1 トークン・低ビット高寄与エキスパートのみ昇格指示
    Exact4-->>Spine: 4-bit オーバーレイ部分和 (未昇格分は高速 VRAM と合算)
    Spine->>Auto: 修復済みロジット出力 → 2-gram 記憶更新
    Auto-->>Spine: 修復済みトークンで KV コミット
```

---

## 4. `DeepSeek-V4.1` (552B) と `Kimi-K3.1-Pro` (2.78T) の設計対比

同じ `KTR4` 思想でも、552B と 2.78T ではパラメータ規模が **5 倍** 異なるため、キャッシュ構造と検証契約を明確に分けています。

| 設計項目 | `DeepSeek-V4.1-Flash-1214` (552B) | `Kimi-K3.1-Pro` (2.78T) |
|---|---|---|
| **総 MoE エキスパート数** | `40 層 × 384 体 = 15,360 体`（`top_k=6`） | `92 層 × 896 体 = 82,432 体`（`top_k=16`） |
| **高速常駐パス** | `KTR3` (`97.44 GiB` UMA / `106.97 GiB` EP, 全 384 体常駐・0 SSD) | `V8MB`（4-bit Top-1,024 + 2-bit）`6,624 体` + SQ2 VRAM/DRAM LRU (`9,631 + 3,000 体`) |
| **再検証時の 4-bit 経路** | **公式 4-bit MXFP4 重み**（昇格エキスパートの全ニューロン 100% 復元） | **選択的 Full-SQ4 (`m=3072`)**（昇格エキスパートの全 3,072 ニューロンを 4-bit 復元） |
| **`lowbit` 選別フィルタ** | `exact_mode=lowbit` (`exact_max_bits=1.20`, `min_w_share=0.16`)：既に高ビットな体・低寄与体を除外 | `--ktr4-full-sq4-skip-v8mb --ktr4-full-sq4-min-w-share 0.05 --ktr4-full-sq4-top-j 4`：既に `V8MB` 済みの体を除外し plain-SQ2 高寄与体のみ昇格 |
| **数値・構文の厳密保護** | `FACT_LOCK` / `CODE_SYNTAX` + DSpark 双対合意 (`dspark_high_conf_disagree`) | C++ 直積オートマトン (`CODE_SYNTAX`) + `--ktr4-strict-digits`（通常文中の数字 `0-9` / `=` にも厳密閾値を適用） |
| **KV 処理の違い** | 危険ステップのみ 1 トークン（または DSpark 部分採択点）をロールバック再計算 | ツリー検証直後・`commit_tree_path` 直前に挿入し、`T=1` 外科的検証で高マージン接頭辞をロールバックゼロで確定 |
| **検証契約の誠実な範囲** | 適応的混合精度（Lossless 保証ではない）。実機 `probes48` `47/48`・改悪 `0/38`・KL `17.3×` 減・PPL `-27.1%`・完了標準ベンチ `30/30` | 適応的混合精度（Spine も量子化済み）。2-bit 単体では崩れる Python 実行・年号・算数の回復を 33 問実機ベンチで定量検証 |

![Kimi-K3.1-Pro (2.78T) エキスパート圧縮フォーマットの進化（SQ2 / V8MB / Full-SQ4）](kisnnoichigeki_kimi_v8mb_compression_ja.jpg)

> スライド形式で Kimi-K3.1-Pro (2.78T) の 5 層圧縮アーキテクチャを解説した PowerPoint 資料も同梱しています：**[`Kimi_K31_Pro_2.78T_Compression_Architecture_JA.pptx`](Kimi_K31_Pro_2.78T_Compression_Architecture_JA.pptx)**

---

## 5. 図解：Exact Prefill × Decode 検証 4 群アブレーション（DS41 実機実証）

![KTR4 実機実証：4群アブレーションと Spine T=1 Fast-GEMV 最適化](kisnnoichigeki_ablation_and_fastgemv_ja.jpg)

「なぜプロンプト側の 4-bit 化（Exact Prefill）と生成中の動的再検証（Decode HARQ）の両方が必要なのか？」を、`1× DGX Spark`（`Swap = 0 B`）の 4 群統制実験で切り分けた結果です。

```mermaid
flowchart LR
    A["Arm A: KTR3 のみ<br/>Prefill=OFF / Decode=OFF<br/>48問一致: 38/48 (79.2%)<br/>KL: 0.3087 | 19.67 tok/s"]
    B["Arm B: Exact Prefill のみ<br/>Prefill=ON / Decode=OFF<br/>48問一致: 45/48 (93.8%)<br/>KL: 0.0272 (11.3x改善!) | 19.06 tok/s<br/>※ただし code_01 で 1/38 改悪残存"]
    C["Arm C: Decode 検証のみ<br/>Prefill=OFF / Decode=ON<br/>48問一致: 39/48 (81.2%)<br/>KL: 0.2841 | 14.60 tok/s<br/>※プロンプト KV 誤差は残る"]
    D["Arm D: フル KTR4 (両方 ON)<br/>Prefill=ON / Decode=ON<br/>48問一致: 47/48 (97.9%)<br/>KL: 0.0178 (17.3x改善!)<br/>改悪: 0/38 (0.0%) | 5/5 完全修復 | 15.22 tok/s"]

    A -->|"+ Exact Prefill<br/>(プロンプト KV ドリフト除去)"| B
    A -->|"+ Decode HARQ<br/>(生成時マージン検査)"| C
    B -->|"+ Decode HARQ<br/>(残余 1/38 改悪を治癒)"| D
    C -->|"+ Exact Prefill<br/>(KV 基盤を正常化)"| D
```

- **結論**：**Exact Prefill** だけで KL 距離が 11.3 分の 1 に激減し速度も `96.9%` 維持されますが、長い生成や歴史年号のような複数トークン誤り・`1/38` の改悪は残ります。**Decode 側 HARQ** を組み合わせることで初めて **`47/48`・改悪 `0/38`・既知 5 問 `5/5` 修復** が成立します（生ログ：[`ktr4_4arm_ablation_summary.json`](../ds41-trellis-v2/benchmarks/ktr4_4arm_ablation_summary.json)）。

---

## 6. 図解：3 階層メモリ配置 ＆ 10GbE 疎結合クラスタ構想

![3階層メモリ配置と10GbE疎結合クラスタ図解](kisnnoichigeki_memory_and_cluster_ja.jpg)

### 6-1. 実機検証済み：単独マルチ GPU PC (`6× V100 16GB + 2× RTX 3090 24GB = 144 GiB`)

```mermaid
flowchart TB
    subgraph T1["第 1 層：GPU VRAM 144 GiB (合計実効帯域 7.27 TB/s / 100GbE 不要)"]
        direction LR
        SP["Spine パイプライン (3 GPU・93/93 層完全常駐 = 41.66 GiB)<br/>GPU 0 (RTX 3090): L0〜L34 + KDA/DSA KV<br/>GPU 1 (RTX 3090, NV4 P2P): L35〜L70 + GPU GQA ドラフタ<br/>GPU 2 (V100 16GB): L71〜L92 + LM Head"]
        MOE["7-GPU Expert-Parallel MoE (GPU 0,1,3,4,5,6,7)<br/>VRAM スロット: 9,631 体 (83.38 GiB)<br/>うち V8MB (4-bit Top-1,024 混載): 6,624/6,624 体 常駐"]
        SP -->|"x_lat [T, 3584] + Top-16 経路"| MOE
        MOE -->|"並列ピン留め D2H → double 厳密合算"| SP
    end

    subgraph T2["第 2 層：Host DRAM (128 GB)"]
        DR1["SQ2 第 2 キャッシュ (3,000〜10,000 体)"]
        DR2["Full-SQ4 (4-bit) ステージングキャッシュ (3,200 体 / 52 GiB)<br/>※ skip_v8mb フィルタで plain-SQ2 のみ収容し高命中率化"]
    end

    subgraph T3["第 3 層：ローカル NVMe SSD RAID (100GbE 不要)"]
        SSD["2.78T 全 82,432 体 SQ2 + Fine 4-bit パック格納<br/>(KTR4 危険トークン時の DRAM ミス分のみ並列 pread)"]
    end

    MOE <-->|"コールド補完 / 昇格時のみ"| T2
    T2 <-->|"ミス時のみ並列 pread"| T3
```

> **PCI バス配置の重要ルール**：`6× V100 16GB + 2× RTX 3090 24GB` 構成で `CUDA_DEVICE_ORDER=PCI_BUS_ID` を使う場合、必ず **`CUDA_VISIBLE_DEVICES` の先頭 2 枚に 24GB RTX 3090** を割り当ててください（GPU 0 には 31 層 Spine + KV/KDA 状態が入るため 16GB V100 では不足します）。

### 6-2. 将来構想（※設計図・実機未検証）：10GbE 疎結合ヘテロジニアス・クラスタ

高価な InfiniBand や均質なデータセンター GPU 群を前提とせず、研究室やオフィスに余っている不揃いな PC 群を通常の **10GbE LAN** で束ねる構想です。

```mermaid
flowchart TB
    HOST["Spine ノード (例: 強めの PC / Spark)<br/>Attention + Router + 直積オートマトン"]
    SW["標準 10GbE LAN スイッチ (NVLink / InfiniBand 不要)"]
    W1["余剰 PC #1<br/>(8GB GPU + 32GB RAM)<br/>担当 MoE シャード + 4-bit 検証"]
    W2["余剰 PC #2<br/>(8GB GPU + 32GB RAM)<br/>担当 MoE シャード + 4-bit 検証"]
    WN["余剰 PC #N (例: 計 32 台)<br/>合計 256GB VRAM + 1TB DRAM"]

    HOST <-->|"❌ 重み (9〜18 MiB) は絶対に送らない<br/>✅ FP16 活性ベクトル (10〜14 KiB = 約 1/1,000) のみ往復"| SW
    SW <--> W1
    SW <--> W2
    SW <--> WN
```

- **帯域見積もりの前提と注意点**：Kimi (`14 KiB/tok`, `92 層`, `T=16`) の単一ホップ往復回線時間は約 `33.8 ms/round` です。実環境では各層での問い合わせワーカー数（ファンアウト）、負荷不均衡（最も遅いワーカー待ち）、RPC オーバーヘッド、スイッチ競合に比例して増加します。現時点では **設計構想（未実測）** として明確に位置づけています。

---

## 7. 図解：なぜ Spine `T=1` GEMV がボトルネックだったのか（`KIMI_V7_SPINE_FAST_GEMV=1`）

Orchestra (`6× V100 + 2× 3090`) での 93 層プロファイル実測（`T=1, K=16`, 計 `118.02 ms = 8.47 tok/s`）により、驚くべき事実が判明しました。

- **全 92 層 MoE (`16 体/層`)**：すでに **`21.96 ms`（18.6%）**（MoE 単体なら `45 tok/s` 相当！）
- **全 93 層 Spine (`41.66 GiB`)**：なんと **`91.67 ms`（77.7%）** を消費していた！

実機マイクロベンチマークで 5 つの重み形式を個別に計測した結果、**2 つの明確なハードウェア・ボトルネック** を特定し、オプトインの `KIMI_V7_SPINE_FAST_GEMV=1`（[kimi_v7_fast_engine.cu](../kimi-k31-pro-gb10/src/kimi_v7_fast_engine.cu)）で解消しました。

```mermaid
flowchart LR
    B1["従来 NVFP4 (Spine の 45.4% = 18.93 GiB)<br/>1 lane = 1 block (stride-64B 非コアレス活性)<br/>→ L1 キャッシュライン要求が過密 (340 GB/s)"] --> F1["新 NVFP4 Fast-GEMV<br/>2 行/warp でコアレス float4 活性共有 +<br/>128B コアレス uint32 + 1命令 SHFL 復号<br/>→ RTX 3090 1.44x / V100 1.48x (cos=1.00000000)"]
    B2["従来 MXFP8 (Spine の 15.1% = 6.30 GiB)<br/>stride-32B 非コアレス重み読込<br/>+ stride-128B 非コアレス活性 (281 GB/s)"] --> F2["新 MXFP8 Fast-GEMV<br/>uint2 256B 完全コアレス + s_fp8_f32 LUT<br/>+ K ループ内 __syncthreads() ゼロ<br/>→ RTX 3090 1.70x / V100 1.59x (cos=1.00000000)"]
    B3["小 out_dim 射影 (f_a 128 / b_proj 96 / kv_a 576)<br/>CTA 数が SM 数 (80〜82) 未満で GPU 遊休"] --> F3["決定論的 Split-K + 固定順縮約<br/>(atomicAdd ゼロで bit_diffs = 0)<br/>→ 1.18〜1.53x 高速化"]
```

---

## 8. ソースコード構成と各ファイルの役割（入出力・検証入口）

### 8-1. `ds41-trellis-v2/`（DeepSeek-V4.1-Flash 552B）

| ファイル | 責務（何をするか） | 検証・実行コマンド |
|---|---|---|
| [`runtime/kisn_ktr4_ecc.h`](../ds41-trellis-v2/runtime/kisn_ktr4_ecc.h) | KTR4 判定本体（Margin-Lock・Exposure・2-gram 反転記憶＋自動冷却・DSpark 不一致強制・拡張アダプタ境界） | `g++ -std=c++17 -O2 -Wall -Wextra -Werror runtime/test_kisn_ktr4_ecc.cpp -o /tmp/test_ktr4 && /tmp/test_ktr4`（**12/12 PASS**） |
| [`scripts/build_ktr4_gb10.py`](../ds41-trellis-v2/scripts/build_ktr4_gb10.py) | `llama.cpp` への KTR4 / Exact MXFP4 オーバーレイ / Bug #5 KV ロールバック結合パッチ | `./install_ktr4_dgx_spark.sh --llama-src /path/to/llama-src` |
| [`scripts/run_server_dgx_spark.sh`](../ds41-trellis-v2/scripts/run_server_dgx_spark.sh) | `1× DGX Spark` 起動ランチャ（`LLAMA_KTR4_ECC=1`） | `LLAMA_KTR4_ECC=1 ./scripts/run_server_dgx_spark.sh` |
| [`scripts/run_server_ktr4_4xv100_32g_2x3090.sh`](../ds41-trellis-v2/scripts/run_server_ktr4_4xv100_32g_2x3090.sh) | `V100×N + RTX 3090×2` 単独 PC 起動ランチャ | `./scripts/run_server_ktr4_4xv100_32g_2x3090.sh` |

### 8-2. `kimi-k31-pro-gb10/`（Kimi-K3.1-Pro 2.78T）

| ファイル | 責務（何をするか） | Gate-1 検証コマンド |
|---|---|---|
| [`src/kimi_v7_fast_engine.cu`](../kimi-k31-pro-gb10/src/kimi_v7_fast_engine.cu) | 93 層 Spine CUDA エンジン（NVFP4 / INT8 / MXFP8 / BF16 / FP32、KDA/DSA 状態、GPU GQA、`KIMI_V7_SPINE_FAST_GEMV=1`） | `python3 src/test_kimi_v7_spine_fast_gemv_gate1.py --so build-ktr4-v100-3090/libkimi_v7_fast_engine.so --gpu 0`（**34/34 PASS**, `cos=1.00000000`, `det=0`） |
| [`src/kimi_v7_moe_runtime.cu`](../kimi-k31-pro-gb10/src/kimi_v7_moe_runtime.cu) | 異種マルチ GPU EP MoE ランタイム（SQ2 / `V8MB` 4-bit 混載 / 選択的 Full-SQ4 / DeepSeek 式 `lowbit` フィルタ / Host DRAM キャッシュ） | `python3 src/test_kimi_v7_ktr4_full_sq4_overlay_gate1.py --moe-lib build-ktr4-v100-3090/libkimi_v7_moe.so --gpus 0,1,3,4,5,6,7` |
| [`src/kimi_v7_automaton_drafter.cpp`](../kimi-k31-pro-gb10/src/kimi_v7_automaton_drafter.cpp) | `< 10 µs` C++ 直積オートマトン（UTF-8 DFA・Anti-Echo 12-tok + UTF-8 途中保護・Cycle-Breaker・Syntax-PDA） | `KIMI_AUTOMATON_LIB=build-ktr4-v100-3090/libkimi_v7_automaton_drafter.so python3 src/test_kimi_v7_automaton_drafter_cpu.py`（**13/13 PASS**） |
| [`src/kimi_ktr4_automaton_ecc.py`](../kimi-k31-pro-gb10/src/kimi_ktr4_automaton_ecc.py) | Kimi 用 KTR4 Margin-Lock 制御（ラウンド/トークン分離集計・2-gram 記憶・`strict_token_ids` 数字保護） | `python3 src/test_kimi_ktr4_automaton_ecc.py`（**12/12 PASS**） |
| [`src/patch_kimi_ktr4_server.py`](../kimi-k31-pro-gb10/src/patch_kimi_ktr4_server.py) | 隔離 KTR4 サーバ生成器（`T=1` 外科的 Full-SQ4 検証・動的 Direct-AR・`/health` テレメトリ組込み） | `python3 src/patch_kimi_ktr4_server.py --src src/kimi_v7_server.py --dst build-ktr4-v100-3090/kimi_ktr4_server.py` |

---

## 9. 変更・コントリビューション時の安全チェックリスト

コードを変更・検証する際は、以下を必ず守ってください（詳細規約はリポジトリ開発ルール準拠）：

1. **新機能はすべてライブラリ既定 OFF（オプトイン）** にし、既存の検証済みパスを壊さない。
2. **コンパイルは `-Wall -Wextra -Werror` 警告ゼロ** を通す。
3. **速度測定の前に Gate-1 正確性・決定論性テスト（`cos` / `max_diff` / `bit_diffs=0`）** を必ず通す。
4. **未実測の設計構想を実測済みと書かない**。また、`KTR4` の結果を「Lossless 保証」と誇張せず、生のベンチマーク JSON ログを無編集で添えて報告する。
5. **マルチ GPU 実機では ECC エラーのある故障 GPU を `CUDA_VISIBLE_DEVICES` から除外**し、DGX Spark では **`Swap = 0 B`** を維持する。
