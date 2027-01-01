# なぜ 1.56 TB（2.78T）/ 300+ GiB（552B）が 128〜144 GiB で速く・高精度に動くのか？

[🇬🇧 English](HOW_IT_FITS_AND_RUNS_EN.md) · ← [日本語トップガイド](../README_JA.md) · 📊 [速度・精度の測定法と結果](BENCHMARKS_AND_METHODOLOGY_JA.md) · [`ds41-trellis-v2` (DeepSeek 552B)](../ds41-trellis-v2/README_JA.md) · [`kimi-k31-pro-gb10` (Kimi 2.78T)](../kimi-k31-pro-gb10/README_JA.md) · [ソースコード詳細](KTR4_ARCHITECTURE_JA.md)

**KISNnoichigeki** を見た方が最初に抱く疑問はシンプルです。
> *公式 4-bit 版でも **`DeepSeek-V4.1` (552B) は約 300+ GiB**、**`Kimi-K3.1-Pro` (2.78T) は 1.56 TB** ある。それがなぜ、`128 GB` の DGX Spark 1 台や、**OCuLink 接続の中古 `V100×6` ＋ `RTX 3090×2` を組んだ約 5,000 ドル級の単独 PC 1 台**（`144 GiB` VRAM）に収まり、`16〜67 tok/s`（DS41）や **`~5+ tok/s`（`ECC-KTR4` ON）／`10〜11 tok/s`（`ECC-KTR4` OFF）**（Kimi）で実用的に動くのか？*

答えは魔法の 1 手ではなく、**互いに直交する 4 つの仕組みの掛け算** です。
1. **ニューロン単位の非均等ビット配分・圧縮**（`KTR3` / `V8MB`）
2. **`< 10 µs` 決定論的 C++ 直積オートマトン**（構文・UTF-8・ループ防止・動的モード切替）
3. **`ECC-KTR4`（通信理論 Type-II HARQ による選択的 4-bit 誤り訂正）**による高精度回復
4. **計算の性質に合わせた異種並列**（密な Spine 並列 × 疎な MoE の Expert Parallel × 3 階層メモリ）

![KISNnoichigeki KTR4 推論アーキテクチャ全体図](kisnnoichigeki_ktr4_overview_ja.jpg)

> **誠実な前提**：`KTR4` は **適応的混合精度（Adaptive Mixed-Precision）推論** であり、全トークンのビット完全一致（Lossless）を数学的に保証するものではありません。記載する速度・精度はすべて本リポジトリ同梱の未編集生ログの実測値です。

---

## 1. 容量の計算：1.56 TB と 300+ GiB はどこへ消えたのか？

Sparse MoE モデルは、性質が真逆の 2 つのパーツに分かれます。
- **Spine（背骨：Attention / LayerNorm / ルータ / 共有エキスパート）**：**毎トークン 100% 必ず計算する部分**。ここは必ず GPU VRAM に完全常駐させます。
- **MoE エキスパート群**：**総容量の 95% 以上** を占めますが、1 トークンで使われるのはごく一部（DS41 は `6/384` 体、Kimi は `16/896` 体）。しかも呼び出し頻度には極端な **Zipf 偏り（上位 8〜15% のホット体が実トラフィックの 99% 超をさばく）** があります。

| モデル | 公式 4-bit 容量 | KISN 常駐容量 | どうやって収めるか |
|---|---:|---:|---|
| **`DeepSeek-V4.1-Flash` (552B)** | `~300+ GiB` | **`97.44 GiB`** (`1× DGX Spark`)<br/>**`106.97 GiB`** (`6× V100 + 2× 3090`) | **`KTR3`（1.0〜3.0 bit 混合 Trellis）で全 `384/384` 体を SSD 読込ゼロで完全常駐**（ニューロン枝刈りゼロ）。公式 4-bit MXFP4 は内蔵 NVMe / Host DRAM に置き、**怪しい `5〜8%` のトークンだけ** 読み出す。 |
| **`Kimi-K3.1-Pro` (2.78T)** | **`1,560 GiB` (1.56 TB)** | **`41.66 GiB`** Spine (`93/93` 層) ＋ **`83.38 GiB`** VRAM Hot MoE (`9,631` 体) ＋ Host DRAM ＋ ローカル NVMe RAID | **Zipf 3 階層常駐**：`93/93` 層 Spine を完全常駐し、最頻 `6,624` 体を **`V8MB`（同一 `8.86 MiB` 枠に 4-bit 上位 1,024 ニューロン混載）** で VRAM 常駐。準ホット体を DRAM、コールド層と Full-SQ4 4-bit をローカル NVMe RAID に配置。 |

---

## 2. 仕組み①：ニューロン関数と非均等ビット配分（`V8MB` / `KTR3`）

なぜ単純な一律 2-bit 量子化はコードや算数で破綻するのに、`V8MB` や `KTR3` は踏ん張れるのでしょうか？

### SwiGLU / SiTU-GLU ニューロンの寄与は極端に偏っている
MoE エキスパート内部では、各ニューロン $i$ が非線形なゲート付き積として出力へ寄与します。

$$y_i(x) = d_i \cdot \mathrm{act}\!\left(g_i^\top x\right)\!\left(u_i^\top x\right)$$

実データの活性で計測すると、全 3,072 ニューロンの出力寄与 $\|y_i(x)\|_2$ は均等ではなく、**ごく一部の重要ニューロン（外れ値スパイク）が意味・括弧・数値を支え、下位約 3 割のニューロンは寄与がほぼゼロ** です。

- **一律 2-bit** は、寄与ゼロの下位ニューロンに容量の 3 割を浪費しつつ、肝心の上位スパイクを 2-bit で潰してしまいます。
- **`Kimi V8MB`（追加 VRAM `0 B`）** は、従来 2-bit SQ2 と **まったく同じ `8.865 MiB` スロット（`9,293,056 B <= 9,295,872 B`）** の中で、ニューロン重要度に応じてビットを 3 段階に再配分します：
  - **上位 `1,024` ニューロン（33.3%）**：**4-bit Nested Lloyd-Max**（重要スパイクを高精度保存）
  - **中位 `1,136` ニューロン（37.0%）**：**活性校正 2-bit**
  - **下位 `912` ニューロン（29.7%）**：**0-bit 枝刈り**（ここを削った容量をそっくり上位 1,024 体の 4-bit 化へ回すため **追加 VRAM ゼロ！**）
- **`DS41 KTR3`（`97.44 GiB` / 枝刈りゼロ）** は、ルーティング頻度と感度に応じて 256 ニューロン単位で **`1.00b`〜`3.00b`** のビット幅を割り当てる Warp-SOA Trellis（`L=10, G=256`, FWHT 回転）を採用し、**全 384 体・全 9 ブロックを欠損ゼロで 128 GB UMA に収容**します。

![Kimi-K3.1-Pro (2.78T) エキスパート圧縮フォーマットの進化（SQ2 / V8MB / Full-SQ4）](kisnnoichigeki_kimi_v8mb_compression_ja.jpg)

---

## 3. 仕組み②：`< 10 µs` 決定論的 C++ 直積オートマトン

超低ビット推論や投機デコードで致命的なのは、文字化け（不正 UTF-8）、プロンプトのオウム返し、無限反復ループ、コードブロックの括弧崩れ、そして自由日本語会話で投機受諾長 $\tau$ が低いのに重いツリー検証を続けてしまう無駄です。

KISNnoichigeki では GPU VRAM を **0 バイト** も使わず、CPU L2 上で **`< 10 µs` で状態遷移** する **C++ 直積オートマトン**（5 つの有限状態／プッシュダウン機械の直積）を毎ステップ挟んでいます。

![KISNnoichigeki C++ 直積オートマトン内部構造図](kisnnoichigeki_product_automaton_ja.jpg)

- **ハード制約（不正トークン遮断）**：UTF-8 DFA（`U+FFFD = 0` 保証）、Anti-Echo DFA、Cycle-Breaker（周期・4-gram ループ遮断）、Syntax-PDA（コードフェンス・括弧・引用符の整合性）。
- **状態に応じた精度・速度の自動制御**：通常文章（`PROSE_BODY`）では高速重視、コード内（`CODE_SYNTAX`）や数字・数式（`FACT_LOCK` / `--ktr4-strict-digits`）に入った瞬間に厳密閾値へ自動切替。さらに自由会話で投機受諾長 $\tau$ が低い区間は自動で `T=1` Direct-AR へ切り替えます。

---

## 4. 仕組み③：どうやって精度を上げているか（`ECC-KTR4` = Type-II HARQ）

超低ビット量子化の誤差は、すべてのトークンを均等に壊すわけではありません。**全体の `92〜95%` のトークンでは 1 位候補と 2 位候補のスコア差（ロジットマージン $z_1 - z_2$）が十分大きい** ため、低ビット誤差があっても 1 位（argmax）は入れ替わりません。

誤答が起きるのは、**①1 位と 2 位が僅差の `5〜8%` の瞬間** と、**②プロンプト処理（Prefill）時の KV 量子化ドリフト** に集中します。

**`ECC-KTR4`** は無線通信の誤り訂正 **Type-II HARQ** を MoE 推論へ持ち込み、この 2 点だけを外科的に修復します。

![ECC-KTR4 の仕組み：通信理論 Type-II HARQ による MoE 動的誤り訂正](kisnnoichigeki_ecc_ktr4_harq_ja.jpg)

### 静的量子化・エキスパート切り捨てではなく「動的補償」で品質を上げる利点

従来の省メモリ MoE 推論は、全層を一律 1.5〜2 bit へ潰す **静的量子化** や、出現頻度の低いエキスパート・ニューロンを永久に捨ててしまう **静的切り捨て** に頼ってきました。しかし静的に削った情報は後から取り戻せず、**固有名詞・年号・単位・コード構文が恒久的に劣化** してしまいます。

**KISNnoichigeki は「静的に削って諦める」のではなく、推論中の『動的補償（Dynamic Compensation / ECC-KTR4）』で品質を回復します**：
1. **知識を永久削除しない**：全 4-bit 原本（および専門コールド・エキスパート）を Host DRAM / ローカル NVMe に無傷で保持し、必要な瞬間だけ呼び出せる状態を維持します。
2. **エントロピーが集中する `5〜10%` だけに帯域を払う**：確信度の高い `90〜95%` の通常文章は VRAM 常駐の超高速パスで駆け抜け、僅差・年号・数値・固有名詞・括弧といった難所トークンだけ動的に 4-bit（および専門コールド体）で補償するため、静的な「速度 vs 精度」の限界を突破できます。
3. **再量子化なしで文脈適応＆リアルタイム調整が可能**：コード内（`CODE_SYNTAX`）や数字（`FACT_LOCK` / `--ktr4-strict-digits`）・2-gram 反転履歴に応じて自動で補償強度を引き上げ、TB 級の重みを再エンコードすることなく `update_policy()` で運用中に精度/速度バランスを調整できます。

### 精度を回復する 4 つの柱
1. **軟判定マージン検査（$m = z_{(1)} - z_{(2)}$）**：マージンが広い `92〜95%` は追加 I/O ゼロで即確定、狭い `5〜8%` だけ 4-bit 再計算へエスカレーション。
2. **ルータ重み付き低ビット被曝度（$E_{\text{low}}(t) = \sum r_j \sigma(e_j)$）**：`< 0.5 µs` の GPU カーネルで「どれだけ低ビットなエキスパートに重みが乗ったか」を常時監視。既に高ビットな体（DS41 の `>= 1.20b` や Kimi の `V8MB`）ばかり選ばれた場合は無駄な再検証をスキップ（`lowbit` 選別）。
3. **2-gram 反転記憶＋実証反転率による自動冷却**：4-bit 再検証で Top-1 が変わった直前 2 トークン `(prev2, prev1)` を記憶して次回から警戒を強める一方、一過性ノイズ（実証反転率 `< 25%`）は自動で冷却して長時間対話での検証率膨張を防止。
4. **Exact Prefill × Decode HARQ の相乗効果（4 群統制実験で実証）**：

![KTR4 実機実証：4群アブレーションと Spine T=1 Fast-GEMV 最適化](kisnnoichigeki_ablation_and_fastgemv_ja.jpg)

| 実験群 (`DS41 552B` on `1× DGX Spark`, `Swap = 0 B`) | Exact Prefill | Decode 選択 4-bit | `probes48` Top-1 | Mean KL (`nats`) | 改悪率 | デコード速度 | 既知 5 問修復 |
|---|---|---|---:|---:|---:|---:|---:|
| Arm A (`KTR3` 単体) | OFF | OFF | `38/48` (`79.2%`) | `0.3087` | `0/38` | `19.67 tok/s` | `3/5` |
| Arm B (Prefill のみ) | **ON** | OFF | `45/48` (`93.8%`) | `0.0272` (`11.3×` 改善) | `1/38` | **`19.06 tok/s`** | `4/5` |
| Arm C (Decode のみ) | OFF | **ON** | `39/48` (`81.2%`) | `0.2841` | `0/38` | `14.60 tok/s` | `2/5` |
| **Arm D (フル `KTR4`)** | **ON** | **ON** | **`47/48` (`97.9%`)** | **`0.0178` (`17.3×` 改善)** | **`0/38` (`0.0%`)** | `15.22 tok/s` | **`5/5`** |

- **Exact Prefill** だけでプロンプト側 KV の量子化ドリフトが **11.3 分の 1** に激減し、**Decode HARQ** を重ねることで残余の改悪を **`0/38 (0.0%)`** まで治癒。さらに WikiText-2 PPL **`6.16 → 4.49 (-27.1%)`**、GSM8K `19/20`（誤植訂正後 **`20/20`**）、LiveCodeBench **`6/6`**、AIME 2024 **`4/5`** を達成しています。
- **Kimi (2.78T) の正直な現状**：`V8MB` ＋ ランク窓付き `lowbit` Full-SQ4 ＋ 数字保護で検証時間を **`3.05×` 短縮（`6,119 → 2,008 ms`）** し、公式 15Q の非コード問題は **`11/11 (100%)` PASS** まで回復しました。一方、厳格な実行可能 Python（括弧・インデント）はまだ `1/9〜2/9` の課題が残っており継続改善中です。

---

## 5. 仕組み④：計算の性質に合わせた異種並列（Spine 並列 × MoE EP × 3 階層メモリ）

約 5,000 ドル級の中古混在 GPU PC（**OCuLink 接続の `6× Tesla V100 16GB`** [`sm_70`, HBM2 `900 GB/s`] ＋ **`2× RTX 3090 24GB`** [`sm_86`, GDDR6X `936 GB/s`, NVLink `NV4`] = 合計 `144 GiB` VRAM・`7.27 TB/s`）でなぜ爆速が出るのか？

それは **「密な Spine」と「疎な MoE」で最適な並列方式を分けている** からです。

![3階層メモリ配置と10GbE疎結合クラスタ図解](kisnnoichigeki_memory_and_cluster_ja.jpg)

1. **MoE 部分 ＝ Expert Parallel (`EP = 7〜8 GPU`)**
   - 896 体（DS41 は 384 体）のエキスパートを空き VRAM 比率に応じて全 GPU へ分散常駐。
   - GPU 間で重みを一切コピーせず、各 GPU が自分の担当体だけを計算してピン留め DMA で合算するため、**Kimi 92 層 `T=1, K=16` でも MoE 全体がわずか `~22 ms`（MoE 単体 `45 tok/s` 相当！）**、DS41 は 100% Zero-SSD で **`30〜67.4 tok/s`** に達します。
2. **Spine 部分（`38.3〜41.7 GiB`） ＝ パイプライン / `SPINE-TP4` ＋ `T=1` `Fast-GEMV`**
   - Spine は全トークン共通のため EP 分割できません。プロファイルの結果、`T=1` ステップ時間の **77.7%（`91.67 / 118.02 ms`）** が Spine にあると判明したため、専用 **`T=1` `Fast-GEMV`**（2 行/warp `float4` 活性共有・128B コアレス NVFP4・256B コアレス MXFP8・決定論的 Split-K、両 GPU で `34/34` Gate-1 PASS `cos=1.00000000`, `det=0`）を実装して `pipeline_3gpu` を **`8.15〜8.85 tok/s`** へ加速。さらに `4× V100` PHB 12/12 P2P での **`SPINE-TP4`（Tensor Parallel）× `8-GPU MoE EP`** ＋厳密 `FP32` AllReduce により、2.78T 単一 `T=1` で **`11.0〜11.2 tok/s`（`Full k=16`, 最短 `88.6 ms/tok`；`k=8` は `13.1 tok/s`）** まで到達し、`10 tok/s` の壁を突破しました！
3. **3 階層メモリ（VRAM → Host DRAM → ローカル NVMe RAID）＆ 10GbE 構想**
   - 単体 PC 内で VRAM（最頻）・Host DRAM（準ホット＋Full-SQ4 `76.2%` 命中）・ローカル NVMe RAID（コールド）の 3 階層を自動運用。
   - 同じ「重み（`9〜18 MiB`）ではなく活性ベクトル（`10〜14 KiB`＝約 1/1,000）だけを運ぶ」原理は、将来構想の **10GbE 余剰 PC クラスタ**（※設計図・実機未検証）にもそのまま接続されます。

### 5-1. オリジナル DGX（`DGX-1` / `DGX-2` / `DGX A100`）での性能見込み

> **誠実な注記**：下表は実測済みの約 5,000 ドル級 OCuLink 検証機（`6× V100 16GB + 2× RTX 3090`, 総帯域 `7.27 TB/s`）を基にした **VRAM 帯域・容量・NVLink 物理に基づく見込み値** であり、オリジナル DGX 実機での実測ではありません。

1 トークン MoE デコードは **HBM/VRAM 帯域幅**・**GPU 間通信遅延（AllReduce / EP 集約）**・**VRAM ＋ Host RAM 常駐量** でほぼ決まるため、オリジナルの NVIDIA DGX シリーズでは検証機と同等以上の性能が見込めます：

| システム | VRAM / Host RAM / GPU間接続 | 総 VRAM 帯域 | `DeepSeek-V4.1` (552B `ECC-KTR4`) 見込み | `Kimi-K3.1-Pro` (2.78T `ECC-KTR4` / `SPINE-TP4`) 見込み |
|---|---|---:|---|---|
| **実測検証機（約 5,000 ドル級 PC）**<br/>`6× V100 16GB (OCuLink) + 2× 3090` | `144 GiB` VRAM / `128 GB` RAM<br/>OCuLink `PCIe Gen3 x4` (`~3.2 GB/s`) + PHB | `7.27 TB/s` | **実測 (`KTR3` 全部入り)**：`29.7〜67.4 tok/s`（SSD 読込 `0 B`） | **実測**：`11.0〜11.2 tok/s` (`SPINE-TP4`), `~5.5〜6.5` / `3.4〜5.2 tok/s` (`ECC-KTR4`) |
| **オリジナル `DGX-1` (32GB)** *(見込み)*<br/>`8× Tesla V100-SXM2 32GB` | **`256 GiB`** VRAM / **`512 GB`** RAM<br/>**NVLink 2.0**（`300 GB/s/GPU`、OCuLink の 10〜40 倍） | `7.20 TB/s` | **同等〜高速**：`107 GiB` KTR3＋Spine＋DSpark＋Vision に加え Exact-4bit MXFP4 も大量常駐（`~110 GiB` VRAM＋`512 GB` RAM 余剰） | **明確に高速**：NVLink で TP AllReduce（`~8〜11 ms → ~1〜2 ms`）が激減し、`~200 GiB` VRAM MoE＋`512 GB` RAM が Full-SQ4 HARQ の SSD 読込もほぼ吸収 |
| **オリジナル `DGX-1` (16GB)** *(見込み)*<br/>`8× Tesla V100-SXM2 16GB` | `128 GiB` VRAM / **`512 GB`** RAM<br/>**NVLink 2.0**（`300 GB/s/GPU`） | `7.20 TB/s` | **Pure AR で同等**：`LLAMA_TRELLIS_CACHE_GB=96〜100` とし `512 GB` RAM で Engram・Exact-4bit MXFP4 を吸収 | **同等〜高速**：`42.5 GiB` Spine＋`~78 GiB` VRAM MoE＋`512 GB` RAM が収まり、NVLink で AllReduce が高速化 |
| **オリジナル `DGX-2`** *(見込み)*<br/>`16× Tesla V100-SXM2 32GB` | **`512 GiB`** VRAM / **`1.5 TB`** RAM<br/>**NVSwitch** | `14.4 TB/s` | **公式 4-bit MXFP4 を 100% VRAM 常駐可能** | **`V8MB`（`~318 GiB`）＋ Spine（`42.5 GiB`）をほぼ丸ごと VRAM 常駐**（Zero-SSD / Zero-PCIe、**約 1.5〜2 倍以上**） |
| **`DGX A100` (80GB)** *(見込み)*<br/>`8× A100-SXM4 80GB` | **`640 GiB`** VRAM / **`1〜2 TB`** RAM<br/>**NVSwitch** ＋ ネイティブ `BF16` | **`16.0 TB/s`** | **公式 4-bit MXFP4 を 100% VRAM 常駐可能**（帯域 `2.2 倍`） | **`2.2 倍` の HBM2e 帯域 ＋ NVSwitch**（**約 2〜3 倍高速** 見込み） |

---

## 関連ドキュメント（日本語）
- [日本語トップガイド (`README_JA.md`)](../README_JA.md)
- [速度・精度の測定方法と実測結果まとめ (`BENCHMARKS_AND_METHODOLOGY_JA.md`)](BENCHMARKS_AND_METHODOLOGY_JA.md)
- [`ds41-trellis-v2` — DeepSeek-V4.1 (552B) 日本語ガイド](../ds41-trellis-v2/README_JA.md)
- [`kimi-k31-pro-gb10` — Kimi-K3.1-Pro (2.78T) 日本語ガイド](../kimi-k31-pro-gb10/README_JA.md)
- [ソースファイル別解説・シーケンス図・Gate-1 検証手順 (`KTR4_ARCHITECTURE_JA.md`)](KTR4_ARCHITECTURE_JA.md)
- [V100×6 + RTX 3090×2 単独 PC で Kimi 2.78T を動かす手順書](KIMI_K31_PRO_ON_V100_3090_PC_GUIDE_JA.md)
- [Kimi 2.78T 圧縮アーキテクチャ PowerPoint（12 枚）](Kimi_K31_Pro_2.78T_Compression_Architecture_JA.pptx)

*(English version: [`HOW_IT_FITS_AND_RUNS_EN.md`](HOW_IT_FITS_AND_RUNS_EN.md))*
