# kimi-k31-pro-gb10（`KTR4` / `V8MB` / `V7`）— Kimi-K3.1-Pro (2.78T)

[🇬🇧 English](README.md) · ← [日本語トップガイド](../README_JA.md) · 📘 [なぜ動くか・ECC精度回復 図解](../legacy/docs/HOW_IT_FITS_AND_RUNS_JA.md) · 📊 [速度・精度の測定法と結果](../legacy/docs/BENCHMARKS_AND_METHODOLOGY_JA.md) · 🖥️ [V100+3090 PC 導入ガイド](../legacy/docs/KIMI_K31_PRO_ON_V100_3090_PC_GUIDE_JA.md) · [`ds41-trellis-v2` (DeepSeek 552B)](../legacy/ds41-trellis-v2/README_JA.md)

**`Kimi-K3.1-Pro`**（総パラメータ `2.78T`、93 層・92 MoE 層 × 896 体）を **約 5,000 ドル級の中古パーツ構成・単独 `V100×N (OCuLink 接続) + RTX 3090×N` PC（`144〜176 GiB` VRAM・ローカル NVMe RAID）** または **`2× 4TB DGX Spark` (`200GbE`)** 上で動かすための MIT オープンソース CUDA エンジン・`< 10 µs` C++ 直積オートマトン・`KISNV8MB` 4-bit Top-1,024 混載オーバーレイ・導入ランチャー群です。

> **ひと目でわかる速度と精度のトレードオフ（約 5,000 ドル級 PC, `144 GiB` VRAM）**：
> - **`ECC-KTR4` ON（精度優先・推奨）**：**`~5+ tok/s`**（軽量 KTR4 日本語 `5.09〜5.18 tok/s`・Full-SQ4 `3.37〜5.0 tok/s`・GSM8K/コード `6.3〜16.2 tok/s`、公式 15Q 非コード **`90.9〜100%`**）
> - **`ECC-KTR4` なし（高速 Direct-AR モード）**：**`10〜11.2 tok/s`**（`SPINE-TP4` × `8-GPU EP`, `Full k=16`, `V8MB`, `Fast-GEMV T=1`, 厳密 `FP32` AR；HTTP `9.5〜10.4 tok/s`・単体日本語 `11.22 tok/s`）

> **誠実な前提**：本エンジンは **適応的混合精度（Adaptive Mixed-Precision）近似推論**（量子化 Spine ＋ `V8MB` / 2-bit SQ2 ファストパス ＋ 選択的 4-bit Full-SQ4 HARQ 再検証）であり、公式 `NVFP4`/`BF16` とのビット完全一致（Lossless）ではありません。モデル重みは一切再配布しません。

---

## 1. ひと目でわかる実測動作点（約 5,000 ドル級 `6× V100 16GB [OCuLink 接続] + 2× RTX 3090`, `144 GiB` VRAM）

<p align="center">
  <img src="../docs/orchestra_oculink_4k_rig.jpg" alt="約5,000ドル級の実機写真：OCuLink 接続の 6x Tesla V100 16GB + 2x RTX 3090 24GB" width="520" />
</p>

いずれのモードも `93/93` 層 `balanced` Spine（`41.66 GiB`）を VRAM に完全常駐し、`9,631〜9,843` VRAM MoE スロット（`83+ GiB`）を GPU Expert Parallel (`EP`) ＋ Host DRAM 第 2 階層 ＋ ローカル NVMe RAID で運用します。

| 動作モード (`T = 0.0`) | `ECC-KTR4` | デコード速度 (`tok/s`) | 検証遅延 | 実測品質（正直な 33 問監査） | 生ログ |
|---|---|---:|---:|---|---|
| **軽量 `KTR4` + Auto-AR** *(精度優先・推奨、`Full k=16`, `PREFILL_MAX_COLD=4`)* | **ON** | **日本語対話 `5.09〜5.18`** *(E2E `19.5〜20.7s`)* / **GSM8K・コード `6.3〜16.2`** | `1,116〜1,306 ms` (`5〜7%`) | **非コード 15Q `10/11 (90.9%)`**・**GSM8K `7/10`**・**監査 `3/4`**（`B1` 敬語完璧、`B3` Python 7/7）・Python 実行 `2/9` | [`eval15q`](results/orchestra_8gpu_kimi_ktr4_prefill4_eval15q_v2.json) · [`eval18q`](results/orchestra_8gpu_kimi_ktr4_prefill4_eval18q.json) · [`autoar_4t`](results/orchestra_8gpu_kimi_ktr4_autoar_k16_fast_4t.json) |
| **`V8MB` + `Fast-GEMV` + Top-4 選択的 Full-SQ4 `KTR4`** (`KEEP_PAGECACHE=1`, `VERIFY_MAX_COLD=0`) | **ON (Full-SQ4)** | **日本語対話 `3.37〜4.21`** / `B1・B2` `5.0` E2E | **`2,008 ms`** *(旧 `6,119 ms` から **`3.05×` 短縮**、DRAM 命中 **`76.2%`**)* | **公式 15Q `12/15`（非コード全 `11/11` [100%] PASS — `Q02/Q03/Q05/H03` を修復！）**・タイムアウト `0`・GSM8K `6/10`・監査 `2/4`・Python 実行 `1/9` *(※`CODE_MAX_COLD=0` 下の課題)* | [`fix4_15q`](results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_eval15q_v2.json) · [`fix4_18q`](results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_eval18q.json) · [`fix4_4t`](results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_4t.json) |
| **`SPINE-TP4` × `8-GPU EP` 高速 Direct-AR** (`4× V100 PHB TP4` Spine ＋ `8-GPU EP`, `Full k=16`, `V8MB`, `Fast-GEMV T=1`, 厳密 `FP32` AR) | **OFF** *(高速モード)* | **`10.0〜11.2`** *(93層 `88.6〜90.7 ms`, 実測日本語 `11.22`, HTTP `9.5〜10.4`)*<br/>*(参考 `k=8`: **`13.1`** [`76.1 ms`])* | 厳密 `FP32` AR | クリーンな日英ライブ対話（`9,843` VRAM スロット・`6,624` `V8MB`・2.78T 単一 `T=1` で **`10 tok/s` 突破！**） | — *(最新実機ベンチ)* |
| **`pipeline_3gpu` 高速チャット Direct-AR** (`Full k=16`, `V8MB` `6,624` 体 4-bit Top-1,024, `Fast-GEMV`) | **OFF** *(高速モード)* | **`8.15〜8.85`** *(E2E `5.96〜7.02`)*<br/>*(参考 `k=8`: `9.73`)* | `112 ms` VRAM HARQ | 自然な日本語解説・通常対話（追加 VRAM `0 B` で `6,624` 体を `V8MB` 常駐） | — *(公開スクリプト選択可)* |

---

## 2. 主要技術コンポーネント（全 Gate-1 合格）

![Kimi-K3.1-Pro (2.78T) エキスパート圧縮フォーマットの進化（SQ2 / V8MB / Full-SQ4）](../legacy/docs/kisnnoichigeki_kimi_v8mb_compression_ja.jpg)

![KISNnoichigeki C++ 直積オートマトン内部構造図](../legacy/docs/kisnnoichigeki_product_automaton_ja.jpg)

![ECC-KTR4 の仕組み：通信理論 Type-II HARQ による MoE 動的誤り訂正](../legacy/docs/kisnnoichigeki_ecc_ktr4_harq_ja.jpg)

1. **`KISNV8MB` Candidate-D ハイブリッド形式（追加 VRAM `0 B`）**：従来の 2-bit SQ2 と完全に同一の `8.865 MiB` スロット（`9,293,056 <= 9,295,872 B`）内に **上位 1,024 ニューロンを 4-bit Nested Lloyd-Max ＋ 中位 1,136 を 2-bit ＋ 下位 912 を 0-bit 枝刈り** して格納（全 92 層・6,624 ホット体）。
2. **Spine `T=1` `Fast-GEMV`（`KIMI_V7_SPINE_FAST_GEMV=1`）**：`T=1, K=16` で `77.7%`（`91.67 / 118.02 ms`）を占めた Spine ボトルネックに対し、2 行/warp `float4` 活性共有・128B コアレス NVFP4 (`1.44〜1.48×`)・256B コアレス MXFP8 (`1.59〜1.70×`)・決定論的 Split-K を実装（`RTX 3090`＋`V100` 両方で `34/34` Gate-1 PASS、`cos = 1.00000000`、`det = 0`）。
3. **ランク窓付き `lowbit` Full-SQ4 オーバーレイ ＋ NVMe/キャッシュ 4 点最適化**：Full-SQ4 昇格を未 `V8MB` 化の上位 `J` 高寄与体へ限定し、`thread_local` バッファと `KIMI_V7_MOE_KEEP_PAGECACHE=1` で検証遅延を **`3.05×` 短縮（`6,119 → 2,008 ms`）**・NVMe ミスを **`4.58×` 削減（`197 → 43`/検証）**。
4. **C++ `< 10 µs` 直積オートマトン ＋ ゼロロールバック `KTR4` ＋ GPU Online-Softmax GQA (`15.4×`)**：`commit_tree_path` 直前に Type-II HARQ 軟判定・`--ktr4-strict-digits`・動的 `update_policy()`・Spec↔Direct-AR 自動切替を統合（`12/12` KTR4 + `13/13` オートマトン + `2/2` Pipeline C-Loop + GPU GQA `15.39×` Gate-1 PASS）。

---

## 3. 正直な 33 問多領域監査サマリ（`6× V100 + 2× 3090`, `T = 0.0`）

| 評価スイート（全 33 問） | `2-bit SQ2` (`PREFILL_MAX_COLD=0`) | `2-bit SQ2` (`PREFILL_MAX_COLD=4`) | **`V8MB` + `Fast-GEMV` + Top-4 Full-SQ4** | 正直な所見 |
|---|---:|---:|---:|---|
| **公式 15Q — 非コード** (`11` 問) | `3/11` *(KV 崩壊)* | `10/11` (`90.9%`) | **`11/11` (`100.0%`)** | Full-SQ4 + `V8MB` + 数字保護で `Q02/Q03/Q05/H03` を完全修復・タイムアウト `0` |
| **未知 OpenAI GSM8K (`#0..#9`)** | — | **`7/10`** (`6.3〜16.2 tok/s`) | `6/10` | DS41 `552B` `KTR4` MXFP4 (`20/20`) にはまだ及ばない |
| **監査 4 問 (`B1..B4`)** | — | **`3/4`** (`B1` 敬語完璧、`B3` 7/7) | `2/4` (`B1/B2` `5.0 tok/s` E2E) | — |
| **実行可能 Python 全問 (`9` 問)** | `0/4` *(15Q 内)* | **`2/9`** (`22.2%`) | `1/9` *(※`CODE_MAX_COLD=0` 下)* | **既知の課題**：低ビット MoE 下の括弧・インデント欠落が残存しており継続改善対象 |

---

## 4. かんたん導入・起動手順

### 1. 単独 `V100×N + RTX 3090×N` PC（`sm_70;sm_86`）
```bash
cd kimi-k31-pro-gb10

# ネイティブ C++/CUDA ライブラリ 5 種をビルド＆Gate-1 CPU テスト実行:
./install_kimi_ktr4_4xv100_32g_2x3090.sh

# 起動（必ず 24GB RTX 3090 の 2 枚を CUDA_VISIBLE_DEVICES の先頭 2 枠に配置！）:
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ./run_kimi_ktr4_6xv100_16g_2x3090.sh
# 他構成:
# ./run_kimi_ktr4_8xv100_16g_2x3090.sh
# ./run_kimi_ktr4_4xv100_32g_2x3090.sh
```

### 2. `2× 4TB DGX Spark` (`256 GB` UMA, `200GbE` QSFP)
```bash
# 両方の Spark で実行:
./install_kimi_ktr4_dgx_spark.sh

# Spark #2（NVMe バッキング側）:
ROLE=backing ./run_kimi_ktr4_dual_dgx_spark.sh
# Spark #1（計算側）:
ROLE=compute ./run_kimi_ktr4_dual_dgx_spark.sh
```
> **2 台目の DGX Spark をお持ちの方へ（`TP2 × EP2` 拡張）**：上記スクリプトは手元に 1 台しかないため確実な「1 台計算＋1 台 `200GbE` RoCEv2 バッキング」構成としています。物理的には `200GbE` RoCEv2 越しの **`TP2 × EP2`**（総帯域 `546 GB/s`・両機合計 `~170〜180 GiB` / 約 19,000 体ローカル常駐・AllReduce `< 3 ms/tok`）で単一ユーザー速度も約 2 倍（Kimi 素 `~9.5〜10.5 tok/s` / `ECC-KTR4` `~5.5〜7.5 tok/s`）が狙えます。2 台目をお持ちの方は、ぜひ `TP2 × EP2` 実装・検証にも挑戦していただけると嬉しいです！

> **オリジナル NVIDIA DGX（`DGX-1 V100 16GB/32GB`・`DGX-2`・`DGX A100` — ※見込み・実機未検証）**：約 5,000 ドル級検証機が OCuLink（`~3.2 GB/s`）接続の `sm_70` V100 で動作しているため、NVLink（`300 GB/s/GPU`）と `512 GB` RAM を備える `DGX-1` では同等〜それ以上の速度が見込めます（`DGX-2` / `DGX A100` はほぼ全 `V8MB`＋Spine の VRAM 常駐が可能）。詳細は [`HOW_IT_FITS_AND_RUNS_JA.md`](../legacy/docs/HOW_IT_FITS_AND_RUNS_JA.md#5-1-オリジナル-dgx-dgx-1--dgx-2--dgx-a100-での性能見込み) を参照してください。

> **セキュリティ注意**：`kimi_v7_server.py` / `kimi_ktr4_server.py` には認証機能がなく、ローカル UI 連携のため CORS `*` を許可しています。隔離 LAN または認証付きリバースプロキシ背後以外では `HOST=127.0.0.1` で運用してください。

---

## ライセンス
独自ソースコード・カーネル・スクリプトは **MIT License**（[`LICENSE`](../LICENSE)）です。モデル重みは一切配布しません。各モデルの公式ライセンス（`Kimi-K3.1-Pro License` 等）に従って別途取得してください。
