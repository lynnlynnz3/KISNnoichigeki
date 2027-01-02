# KISNnoichigeki V9 (`ds41-tieq`) — 純 `TIEQ1` (`1.531 bpw`) ＋ `EB64` 固有残差バイパス (`+0.038 bpp`) ＋ `TXDR-TIEQ1` ＋ `PM6_Sim`

[🇺🇸 English](README.md) · [⬆️ KISNnoichigeki トップへ戻る](../README_JA.md) · 🚀 **[独立リポジトリ (`lynnlynnz3/ds41-tieq`)](https://github.com/lynnlynnz3/ds41-tieq)** · 📦 **[ビルド済み ARM64 パッケージ (`v1.0-tieq1`, 全13バイナリ)](https://github.com/lynnlynnz3/ds41-tieq/releases/tag/v1.0-tieq1)** · 📊 **[生ベンチマーク JSON](benchmarks/v9_sub1152_pm6_live_8prompt.json)**

> **🚀 DS41-TIEQ 独立リポジトリ**：V8.1 や旧アーカイブを含まない V9 単体のクリーンな `git clone` → `make -j8 all` パッケージは **[`https://github.com/lynnlynnz3/ds41-tieq`](https://github.com/lynnlynnz3/ds41-tieq)** から直接取得できます。

<p align="center">
  <img src="docs/kisn_v9_tieq1_poster_ja.jpg" alt="KISNnoichigeki V9 純 TIEQ1 + TXDR-TIEQ1 + PM6_Sim 技術ポスター (日本語)" width="960" />
</p>

### ブロックダイアグラム & 実行タイミングチャート

<p align="center">
  <img src="docs/kisn_v9_block_diagram_ja.jpg" alt="KISNnoichigeki V9 アーキテクチャ・ブロック図 (日本語)" width="960" />
</p>
<p align="center">
  <img src="docs/kisn_v9_timing_chart_ja.jpg" alt="KISNnoichigeki V9 実行タイミングチャート (日本語)" width="960" />
</p>

NVIDIA DGX Spark（GB10, `128 GB` Unified Memory）**1 台**で **`DeepSeek-V4.1-Flash-1214`（552B MoE, 40 層 × 384 エキスパート）** を、**推論時 MXFP4 ゼロの純 `TIEQ1` スタック**（`Swap = 0 B`・全 CUDA カーネル `0 B` スピル）で動作させる外部依存ゼロの MIT オープンソース実装です。

1. **RAM 常駐本体（`SynapseDirect-TIEQ1` Block-LDLQ ＋ `EB64` Rank-64 Gate/Up INT4 固有残差バイパス — 既定）**：
   - 本体 `TIEQ1`（`97.03 GiB`, `1.531 bpw`）は Walsh–Hadamard `FWHT-64` 空間上の 3-Tier DP（`L=10` トレリス ＋ `pi_e` ニューロン配分 ＋ Block-LDLQ）により `WikiText-2 Base_PPL = 2.9983` を達成。
   - **Rank-64 Gate/Up INT4 固有残差バイパス（`EB64`, `+2.40 GiB`, `+0.038 bpp`, `convert_eb64_bypass` で自動生成）** が活性化上位 64 固有ベクトル $U_{64}$（`cuSOLVER`）へ Gate/Up 残差を射影し、`WikiText-2 Base_PPL` を **`2.9447`**（`-0.0536`・Original TIEQ v1 `5.6258` の約 2 倍優秀）へ引き下げ、`PM6_Sim` 発火率も削減（`30.9% → 28.1%`）。`sd_server` は `--pack-dir` 内の `eb64_u.bin`（または `SD_EIGEN_BYPASS_DIR`）を自動検出し、`--cache-gb` から `2.40 GiB` を自動控除するため `Swap = 0 B` を厳守します（TXDR 併用時の既定 `CACHE_GB=91.5` で 117 GiB GB10 UMA に約 `3.5 GiB` の OS 余裕を確保）。
2. **ビット完全一致ロスレス差分（`TXDR-TIEQ1`, `184 GiB`, 271 GiB 比 `-32.2%`）**：純 TIEQ 差分による **重み誤差 `0 / 543.6B`** の厳密ロスレス復元（Gate-1 およびマルチトークン `ch = 1, 4, 6, 12` ビット完全一致を検証済み）。ローカル NVMe SSD 単体動作に加え、**デュアルパス（ローカル NVMe `3/8` ＋ 100GbE ゼロコピー `sendfile` `5/8`）＋ Pass-1 層間先読み** により 1 補正あたり **`922 ms → 461–494 ms`（約 1.9 倍高速化）** を達成。
3. **確率閾値ゼロ・ユニタリ相似位相変調オートマトン（`PM6_Sim`, 追加 RAM `0 GiB`）**：
   - `FWHT-64` 空間で **ノルム完全保存の Givens 位相回転**（$R_{-\theta} \circ \mathrm{MoE}_{\text{sub}} \circ R_{+\theta}$、既定 `L30–L39`, $\theta = 0.45\text{ rad}$, **`--pm-sub-ff 1152`**＝重要度上位 `1/2` 縮退行列）を KV キャッシュ非破壊で実行。
   - **`p1`・マージン・KL 等の浮動小数点閾値を一切使わず**、純粋にモデル演算の離散一致／不一致（`argmax(P_Q) != argmax(P_{PM})`）のみで `TXDR-TIEQ1` ロスレス補正を呼び出します（`DSpark` 一致スキップも禁止し、共通バイグラムの死角を排除）。

> ### 発案・開発の役割分担（透明性開示）
> - **人間（リポジトリ管理者）の役割**：
>   - 実機環境（DGX Spark GB10 / Orchestra / Mac）の提供と要件決定、旧 `TIEQ-v2 / v3`（廃番 V9 / V9.1）の廃止判断、**元の `TIEQ1` への回帰と純 TIEQ ロスレス差分（実行時 MXFP4 なし）**の設計指針、**浮動小数点パラメータに頼らずモデル演算結果のみで決まるオートマトン**・**特定層変調**・そして **`PM6_Sim` の直接の起点となった「位相変調」の着想**を提起し、全実機検証を統括。
> - **AI アシスタント（Antigravity / Gemini）の役割**：
>   - `SynapseDirect-TIEQ1`・`TXDR-TIEQ1` ビット完全一致エンコーダ／デコーダ、`kernel_sd_fwht64` 内の `PM6_Sim` ユニタリ相似 Givens 回転、デュアルパス（`O_DIRECT` ＋ `sendfile` TCP）＋ Pass-1 層間先読み、バグ修正（`TXDR` `bm <= 4` レジスタ上限修正、`5A/5B/5C` ジョブバッファ競合修正）、およびアブレーション実験の実装・実行。
> - **精度契約と配布範囲**：
>   - MIT ライセンスの独自ソース・スクリプトのみを収録し、モデル重みは一切再配布しません。
>   - 用語の厳密分離：厳密 Top-1 フル Crossword＝*Strict Lossless*、確率許容型フル Crossword（`--crossword-full`）＝*Distribution-Preserving Lossless*、選択的 `PM6_Sim` オートマトン（`--corr-automaton`）＝*Error-Corrected / Near-Lossless*（発火トークンは 100% ビット完全一致 `TXDR-TIEQ1`）。

---

## 1. 位相変調（`PM6_Sim`）vs 振幅変調（`AM`）実機比較

6 ドメイン `144` トークン（厳密 `TXDR-TIEQ1` 教師軌跡・真の誤り `29` 件・うち過信ミス `p1>=0.50` が `15` 件）および、`AM` が取りこぼした過信 `p1 = 0.799` の歴史人名トラップ（`承久の乱` → `藤原定家` vs 真の `TXDR`）での比較結果です：

| 手法（`L30–39`, 追加 RAM `0 GiB`, 確率閾値 0 個） | 1 回打ち 適合率 / 再現率 / 過信捕獲 | 共役 `±θ` 適合率 / 再現率 / 過信捕獲 | `KL` AUROC | `p1=0.80` `藤原定家` トラップ |
|---|---:|---:|---:|---|
| `AM_Tier0_Drop`（`mode=3`, 振幅遮断） | `60.0%` / `20.7%` (`6/29`) / `2/15` | — | `0.852` | ❌ 見逃し (`same "定"`) |
| `AM_Tier2_Drop`（`mode=2`, 振幅遮断） | `62.5%` / `17.2%` (`5/29`) / `0/15` | — | `0.859` | ❌ 見逃し (`same "定"`) |
| `PM4_In`（`mode=4`, 入力 `FWHT-64` 回転 `0.45 rad`） | `61.5%` / `27.6%` (`8/29`) / `2/15` | `55.0%` / `37.9%` (`11/29`) / `3/15` | **`0.884`** | ✅ `-θ` 側で撃破 (`"秀"` = 藤原秀康!) |
| `PM5_Out`（`mode=5`, 出力 `FWHT-64` 回転 `0.60 rad`） | `55.6%` / `17.2%` (`5/29`) / `1/15` | `57.1%` / `41.4%` (`12/29`) / `3/15` | **`0.885`** | ✅ `±θ` で撃破 |
| **`PM6_Sim_0.45`**（`mode=6`, $R_{-\theta}\circ\mathrm{MoE}\circ R_{+\theta}$） | **`66.7%`** / `34.5%` (`10/29`) / `1/15` | **`72.2%`!!** / `44.8%` (`13/29`) / `3/15` | `0.858` | — |
| **★ `PM6_Sim_0.60`**（`mode=6`, **既定**） | **`60.0%` / `51.7%` (`15/29`, AM の 2.5 倍!) / `6/15` (3.0 倍!)** | **`58.8%` / `69.0%` (`20/29`, AM の 3.3 倍!) / `9/15` (4.5 倍!!)** | `0.843` | ✅ **1 回打ちで即撃破 (`+θ` → 真の正解 `"（"` 的中!)** |

**なぜ `PM6_Sim` が `AM` を圧倒するか**：ニューロン遮断（`AM`）は既存ベクトルの大きさ方向の変化が主であり、量子化誤差 $\Delta W$ が直交方向にずれた静的バイアスを動かしにくい弱点があります。一方、ユニタリ相似位相回転 $R_{-\theta} \circ \mathrm{MoE} \circ R_{+\theta}$（`PM6_Sim`）は $\|\tilde{x}\|_2$ と残差座標系を厳密保存したまま Hadamard-64 量子化格子の直交曲率を直接叩くため、同じ適合率（`60%`）で再現率 `2.5〜3.3 倍`・過信ミス捕獲率 `3.0〜4.5 倍` を達成しました。

### 1B. 縮退行列による高速エラー検出（`--pm-sub-ff`, 追加 RAM `0 GiB`）

`SynapseDirect-TIEQ1` の全 `2,304` ニューロンは SwiGLU 重要度順（`perm[0..2303]`）に事前整列されているため、エラー検出プローブにフル行列は不要です。上位 `sub_ff` ニューロンの縮退行列（既定 `--pm-sub-ff 1152`＝**1/2 縮退**）だけで位相変調プローブを回すことで、適合率を維持したまま再現率を引き上げつつプローブ遅延を **`-16〜-32%`** 短縮しました（[144トークン生ログ](benchmarks/bench_sub_matrix_144tok.txt) / [実機8問JSON](benchmarks/v9_sub1152_pm6_live_8prompt.json)）：

| 検出手法（`L30–39`, 追加 RAM `0 GiB`） | `ms/probe` | 1回打ち 適合率 / 再現率 / 過信捕獲 | `KL` AUROC | `p1=0.80` `藤原定家` トラップ |
|---|---:|---:|---:|---|
| `Full2304_PM6_60`（フル行列） | `14.23 ms` | `50.0%` / `44.0%` (`11/25`) / `2/11` | `0.872` | ✅ 撃破 |
| **★ `Sub1152_PM6_45`（1/2 縮退行列, 新既定）** | **`11.99 ms`** | **`50.0%` / `48.0%` (`12/25`)** / `2/11` | `0.853` | ✅ **撃破（`+θ`/`-θ` 両側）** |
| `Sub576_PM6_60`（1/4 縮退行列） | `10.88 ms` | `36.8%` / **`56.0%` (`14/25`) / `4/11`** | `0.789` | ✅ 撃破 |
| `Sub1152_Trunc0`（1/2 縮退・位相回転ゼロ） | `11.82 ms` | `45.5%` / `20.0%` (`5/25`) / `2/11` | **`0.889`** | ✅ 撃破 |
| `Sub576_Trunc0`（1/4 縮退・位相回転ゼロ） | `10.83 ms` | `40.7%` / `44.0%` (`11/25`) / `2/11` | `0.843` | ✅ 撃破 |

実機 8 問 E2E（`T = 0.0`, `Swap = 0 B`, Dual-Path）では **`Sub1152_PM6_45`** が **8/8 全問正解** を維持したままプローブ時間を **`-19〜-32%`** 短縮（Code **`30.98 tok/s`** E2E / **`34.51 tok/s`** Decode、Arith `32278` **`25.55 tok/s`** E2E / **`27.08 tok/s`** Decode、Math **`17.09 tok/s`**、暖機 7 問平均 **`11.61 tok/s`**）。

---

## 2. クリーンビルド実機 8 問ライブベンチマーク（1× DGX Spark, `T = 0.0`, `Swap = 0 B`, `0 B` スピル）

全 4 条件とも **公開リポジトリからクリーンビルドした同一本番バイナリ（`build/sd_server`）** で実測。6 ドメイン（`ja_reason`・`ja_history`・`ja_jokyu` [承久の乱]・`ja_med`・`math_proof` [$\sqrt{2}$]・`code_py` [LIS]）＋ 難算術 2 問（`47×89+202 = 4385`・`137×249-1835 = 32278`）。未編集全文ログ：[`benchmarks/v9_tieq1_pm6_live_8prompt.json`](benchmarks/v9_tieq1_pm6_live_8prompt.json)。

| 構成（純 `TIEQ1 1.531 bpw` ＋ `TXDR-TIEQ1` 完全ロスレス差分） | 6 ドメイン平均 E2E | `code_py` | `math_proof` | `ja_jokyu`（承久の乱） | 算術 2 問 | 全 8 問監査 |
|---|---:|---:|---:|---|---|---|
| `Base TIEQ1`（補正なし・100% RAM 基準） | `28.00 tok/s` | `37.43` | `35.70` | `24.93`・❌ `藤原定家` 誤人名 | `4385` ✅ / `40.19` *(192上限)* | `7 / 8` *(補正が必要な実証)* |
| **★ `V9 PM6_Sim 0.60 rad (1×)` ローカル SSD 単体** *(外部 0 W・単機完結)* | **`9.62 tok/s`** | **`26.83`** | **`15.90`** | **`7.40`**・後鳥羽上皇・北条義時 *(誤人名ゼロ)* | `4385` ✅ / `17.79` *(192上限・`34113`迄)* | 完走 `7/7` 正解・`1` 問 `192` 上限 |
| **★ `V9 PM6_Sim 0.60 rad (1×)` デュアルパス** *(既定 `--corr-automaton`)* | **`11.44 tok/s`** | **`27.77`** | **`17.04`** | **`11.03`**・後鳥羽上皇・北条義時 *(誤人名ゼロ)* | `4385` ✅ / `18.54` *(192上限・`34113`迄)* | 完走 `7/7` 正解・`1` 問 `192` 上限 |
| **`V9 PM6_Sim ±0.45 rad (±θ 共役)` デュアルパス** (`--pm-angle 0.45 --pm-conj`) | **`8.43 tok/s`** | **`24.61`** | **`13.08`** | `6.26`・後鳥羽上皇・**藤原光親・大江親広**・北条義時・泰時 | `4385` ✅ / `12.61` *(192上限・`34113`迄)* | 完走 `7/7` 正解・`1` 問 `192` 上限 |
| 確率許容型フル Crossword (`B=12`, `--crossword-full`) | `1.48 tok/s` | — | — | `mean = 6.43–10.11 / 12` tok/盤面 | `4385` ✅ / `32278` ✅ | 分布保存ロスレス |

*※純 `TXDR-TIEQ1`（`--delta-layers 0-39`）において `tcp_only` / `local_only` / `dual_path` の 3 経路が 100% 文字単位で完全一致することも検証済みです。*

### 2B. 部分層補正 & Tier-2 プレフィックス高速化アブレーション（`benchmarks/v9_layer_prefix_ab.json`）

同一 8 問（`T = 0.0`, `Swap = 0 B`）で事実記憶の局在層とローカル NVMe 単体高速モードを実測検証しました（[生 JSON](benchmarks/v9_layer_prefix_ab.json)）：

| 補正層範囲 / ティア | 8 問平均 E2E | `code_py` | `math_proof` | `ja_jokyu`（承久の乱） | 全 8 問監査 |
|---|---:|---:|---:|---|---|
| `L0–L19` Full TXDR デュアルパス | `14.09 tok/s` *(暖機)* | **`33.73`** | `17.22` | `12.28`・後鳥羽上皇・北条義時 | 完走 `5/5` 正解・`3` 問 `128` 上限 |
| **`L10–L29` Full TXDR デュアルパス** (`--delta-layers 10-29`) | **`14.18 tok/s`** | **`29.08`** | **`20.99`** | **`12.13`**・後鳥羽上皇・北条義時 | 完走 `5/5` 正解・`3` 問 `128` 上限 (`267.5 ms/trig`) |
| `L20–L39` Full TXDR デュアルパス | `12.81 tok/s` | `26.87` | `20.51` | `8.31`・❌ `藤原信頼・三浦義村` *(陣営誤認)* | 完走 `4/5` 正解 *(事実記憶は `L0–L29` に局在)* |
| **★ `L0–L39 SD_TXDR_PREFIX=1`** *(Tier-2 残差のみ・ローカル SSD 単体 0 W)* | **`15.06 tok/s`** | **`30.00`** | **`24.21`** | **`12.35`**・後鳥羽上皇・北条義時 | 完走 `5/5` 正解・`3` 問 `128` 上限 (`216.9 ms/trig`) |
| `L0–L39 SD_TXDR_PREFIX=2` *(Tier-2+1・ローカル SSD 単体)* | `11.31 tok/s` | `27.50` | `17.07` | `10.92`・後鳥羽上皇・北条義時 | 完走 `5/5` 正解・`3` 問 `128` 上限 |

### 2C. 同一マシン・単機完結比較（`ds41-fast v0.22.1` vs KISN V9 — Stock Gen4 NVMe `4.85 GiB/s`, RDMA なし・外部 0 W）

**同一の Stock PCIe Gen4 NVMe DGX Spark GB10 単体**（CUDA 13.0・RDMA なし・外部サーバ 0 W・`Swap = 0 B`・**完全同一の集計法で統一**）での直接実測比較です：[`ds41-fast` 8問 JSON](benchmarks/ds41_fast_v0221_gb10_gen4_8prompt.json) · [`ds41-fast` `speedbench balanced` JSON](benchmarks/ds41_fast_v0221_gb10_gen4_speedbench_balanced.json) · [KISN V9 単機40層フル JSON](benchmarks/v9_tieq1_pm6_live_8prompt.json) · [KISN V9 単機Prefix-1 JSON](benchmarks/v9_layer_prefix_ab.json)。

| 単機 Gen4 / RDMA なし比較 *(同一集計法)* | **`ds41-fast v0.22.1`** *(TP=1, CUDA 13.0, 常駐 125/384体)* | **KISN V9 `PM6_Sim 0.60`** *(単体ローカル 40層 Full TXDR)* | **★ KISN V9 `SD_TXDR_PREFIX=1`** *(単体ローカル Tier-2 残差)* |
|---|---:|---:|---:|
| **8 問 総トークン ÷ 総時間** (`Σtok / Σs`) | `9.72` (Cold) / **`11.32 tok/s`** (Warm) | `10.72 tok/s` | **`15.06 tok/s`** *(Warm 比 **+33.0%**)* |
| **6 分野 総トークン ÷ 総時間** (`Σtok / Σs`) | `9.03` (Cold) / **`10.44 tok/s`** (Warm) | `9.62 tok/s` | **`14.56 tok/s`** *(Warm 比 **+39.4%**)* |
| **6 分野 速度の算術平均** (`6問 tps 平均`) | `9.34` (Cold) / **`10.53 tok/s`** (Warm) | **`11.95 tok/s`** *(Warm 比 **+13.5%**)* | **`16.82 tok/s`** *(Warm 比 **+59.7%**)* |
| **コード (`code_py`) E2E** | `6.69` / **`8.57 tok/s`** (Dec `11.20`) | **`26.83 tok/s`** *(**3.1×**)* | **`30.00 tok/s`** *(**3.5×**)* |
| **数学 (`math_proof`) E2E** | `8.31` / **`10.67 tok/s`** | **`15.90 tok/s`** *(**1.5×**)* | **`24.21 tok/s`** *(**2.3×**)* |
| **承久の乱 (`ja_jokyu`) E2E** | `12.40` / **`13.99 tok/s`** | `7.40 tok/s` | `12.35 tok/s` |
| **短文 TTFT（初回待ち）** | `2.08–4.62 秒` *(speedbench 中央値 `4.76 秒`)* | **`~0.15–0.4 秒`** | **`~0.15–0.4 秒`** |
| **通常推論の Expert SSD 読込** | あり（`259/384` 体非常駐） | **なし**（`384/384` 全常駐） | **なし**（`384/384` 全常駐） |
| **出力上限・精度契約** | `8/8` 完走 (`max=192`・原モデル無改変・1M ctx・Vision) | `7/8` 完走＋`1` 問 `192` 上限 *(発火部 0-bit 重み復元・選択的補正)* | `5/8` 完走＋`3` 問 `128` 上限 *(Tier-2 高速残差・選択的補正)* |

*（誠実注記：`ds41-fast` と `V9 単機40層フル` は `max_tokens=192`、`V9 Prefix-1` (`v9_layer_prefix_ab.json`) は `max_tokens=128` で、`ja_history`・`math_proof`・`arith_32278` が EOG 前に上限終了しています。また重みの可逆復元 (`TXDR-TIEQ1`: 誤差 `0 / 543.6B`) と選択的補正後の推論出力同等性は区別されます。同一 Stock Gen4 GB10 + CUDA 13.0 での `ds41-fast v0.22.1` 公式 `speedbench --mode balanced` 実測は C1 geomean `11.2 tok/s` Decode / `7.18 tok/s` E2E、C4 `11.83`、C8 `11.89 tok/s`。公式公表値 `21.8 tok/s` は PCIe Gen5 `10 GB/s` NVMe ＋ CUDA 13.5.79 環境での数値です。）*

### 2D. 最新リリース再ベンチマーク（`7d82775`, CUDA 13.2, 公式ネイティブ `MXFP4` DSpark ＆ 100GbE SSD RAID＋ページキャッシュ TXDR）

**1× DGX Spark GB10**（`117 GiB` UMA, CUDA `13.2`, 全構成で実行前後 **`Swap = 0 B`** を厳格検証）上で、同一の 6 問決定論スイート（`T = 0.0`: 算術 `4385`・日本史 `承久の乱`・医療 `糖尿病診断基準`・コーディング `Python LRU`・高推論 `reasoning_effort="high"` 調和平均・256 トークン技術長文生成）＋ 対話健全性 1 問（`T = 0.6, top_p = 1.0`）を **9 構成横並び** で再計測しました。未編集の全回答・詳細ログ：[`benchmarks/ds41_v9_gb10_rebench_20270102.json`](benchmarks/ds41_v9_gb10_rebench_20270102.json)。

- **100GbE RoCEv2 RDMA 実測帯域**（`4 MiB` メッセージ・MTU `9000`・`4×25G` 直結）：**RDMA READ = `98.02 Gb/s`（`12.25 GB/s`, `11.41 GiB/s`）**、**RDMA WRITE = `98.03 Gb/s`（`12.25 GB/s`, `11.41 GiB/s`）**。
- **トランスポート注記**：`ds41-tieq` の `sd_server` は 100GbE 回線上でゼロコピー `sendfile()` TCP（`tcp_pack_srv_sf`）により `TXDR-TIEQ1` を配信します（生 IB verbs ではなく、対向サーバの NVMe SSD RAID ＋ `120 GiB` Linux RAM ページキャッシュが高速配信を担います）。

| 構成（全 9 構成とも `Swap = 0 B`・事実/対話 `6/6` 全問正解） | 加重平均 Decode (`Σtok/Σs`) | `code_lru` | `think_high` (`<think>`) | `long_gen_256` | 算術 / 医療 | 平均 tok/rnd (`受理率`) | TXDR `ms/回` | 使用 RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Orig TIEQ v1`（100% RAM）＋ `--no-dspark`（`CACHE_GB=97.5`） | `13.97 tok/s` | `13.97` | `13.93` | `13.83` | `14.29` / `14.26` | `1.00` (OFF) | — | `110.2 GiB` |
| `Orig TIEQ v1` ＋ `Q2_K` DSpark（`4.85 GiB`, `CACHE_GB=92.0`） | `21.71 tok/s` | **`29.13`** | `22.97` | `19.13` | `17.49` / `17.42` | `2.64` (`74.0%`) | — | `111.9 GiB` |
| **★ `Orig TIEQ v1` ＋ 公式 `MXFP4` DSpark（`7.42 GiB`, `CACHE_GB=88.0`）** | **`22.94 tok/s`** | `28.38` | **`24.95`** | **`20.11`** | **`22.28` / `21.17`** | **`3.14`** (`67.2%`) | — | `110.5 GiB` |
| `V9 TIEQ1+EB64` ＋ **ローカル NVMe TXDR** ＋ `PM6` ＋ `Q2_K`（`91.5`） | `9.85 tok/s` | `24.31` | `10.21` | `7.27` | `10.30` / `14.81` | `2.82` (`71.6%`) | `682.2 ms` | `114.7 GiB` |
| `V9 TIEQ1+EB64` ＋ **Dual-Path TXDR**（1周目）＋ `PM6` ＋ `Q2_K`（`91.5`） | `11.26 tok/s` | `24.83` | `13.50` | `8.20` | `10.92` / `14.63` | `2.94` (`76.7%`) | `643.8 ms` | `114.6 GiB` |
| `V9 TIEQ1+EB64` ＋ **Dual-Path TXDR**（1周目）＋ `PM6` ＋ **公式 `MXFP4`**（`88.0`） | `10.84 tok/s` | `24.04` | `10.95` | `8.19` | `12.95` / `14.30` | **`3.24`** (`66.3%`) | `611.6 ms` | `113.8 GiB` |
| `V9 TIEQ1+EB64` ＋ **Dual-Path TXDR**（対向キャッシュ温状態）＋ `Q2_K`（`91.5`） | `12.17 tok/s` | `25.37` | **`15.32`** | `8.65` | `12.54` / `16.04` | `2.87` (`75.9%`) | `487.5 ms` | `114.7 GiB` |
| `V9 TIEQ1+EB64` ＋ **純リモート 100GbE TXDR**（1周目・SSD RAID+キャッシュ） | `13.06 tok/s` | `25.32` | `14.35` | **`10.70`** | `11.83` / `16.16` | `2.95` (`75.7%`) | `508.6 ms` | `114.6 GiB` |
| **★ `V9 TIEQ1+EB64` ＋ 純リモート 100GbE TXDR（対向キャッシュ温状態）** | **`13.16 tok/s`** | **`27.35`** | `14.92` | `9.94` | **`12.77` / `17.28`** | `2.89` (`74.2%`) | **`479.5 ms`** | `114.8 GiB` |

*主な知見*：
1. **公式 `dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`（ネイティブ `MXFP4` エキスパート）** が 0-spill CUDA カーネルで直接動作し、`Orig TIEQ v1` 上で加重平均 **`22.94 tok/s`**（高推論 `<think>` 時 **`24.95 tok/s`**, 平均 `3.14` tok/round, `Swap = 0 B`）を達成しました。
2. **100GbE SSD RAID ＋ 対向 RAM ページキャッシュ TXDR（`--delta-dir tcp://<peer>:19895`）** は、ローカル NVMe 単体比 **`+33.6%`** 高速（`9.85 → 13.16 tok/s`、1 補正あたり `682.2 → 479.5 ms`、`code_lru = 27.35 tok/s`）となり、対向側に `120 GiB` RAM ページキャッシュ＋`12.25 GB/s` 100GbE 帯域がある場合はローカル NVMe との競合・遅れを排除できるため Dual-Path（`12.17 tok/s`）を上回りました。

---

## 3. うまくいかなかった実験の正直な記録（陰性結果）

1. **`W_down` 左零空間パリティ $H$（`2.4 GiB` INT8, $k=32$）**：単層 `W_down` L2 誤差との相関は高い（`r = 0.88`）ものの、`承久の乱` 実トークン列 171 件での最終トークン誤り検出は **`AUROC = 0.539`**（出口 `L39` のみでも `0.691`、神の視点の真の FFN L2 誤差ですら `0.461`）。肝心の `#97 定`（`藤原定家`）は真の FFN 誤差 **`1 / 171` 位（`0.758`）** だったにもかかわらずパリティでは **`102 / 171` 位（完全素通り）** でした。原因は `W_gate / W_up` 側でのニューロン誤発火が $H W_{\text{down}} z_{\text{wrong}} = 0$ の零空間に落ちてしまう数学的死角によるものです。そのためパリティは不採用とし `2.4 GiB` RAM を節約しました。
2. **`DSpark` 一致スキップ（`if (dspark_agree && hyst == 0)`）**：小規模ドラフターも日本語の頻出連想（`藤原→定家`）を共有してしまうため、一致を安全根拠にすると静的ミスを見逃すことが判明し廃止しました。
3. **複数トークン一括 Batch-TXDR（`--corr-batch 4`）**：投機ブロック内の連続 4 トークンを束ねて一括補正したところ、`B=1`（**`11.09 tok/s`**, `77` 回, `476.6 ms/回`, Code `35.62 tok/s`）に対し `B=4` は **`4.86 tok/s`**（`61` 回, `2,039.9 ms/回`＝**1回あたり `4.28×` 減速**）となりました。DS41（`E = 384, top_k = 6`）は連続 4 トークン間でエキスパート重複がほぼ無く、層あたり約 20〜22 個のユニーク I/O に膨張＋Pass-1 先読みが崩れるため不採用とし、既定は `--corr-batch 1` を維持しています。
4. **旧 `TIEQ-v2 / TIEQ-v3`（旧 V9 / V9.1）**：本アップデートに伴い廃番とし、リポジトリから削除しました。

---

## 3B. チャット安定化＆ループ解消バグ修正（`sd_server.cpp`, 2027-01-01）

Open WebUI での対話（`temperature > 0` およびマルチターン）時に発生した繰り返しループ・スロット詰まりの 4 大原因を特定・修正しました：
1. **不完全な `restore_prefix_snapshot` の廃止**：`d_comp_kv` / `d_idx_k` を保存しない部分スナップショット復元によるマルチターン Attention 破損を解消。
2. **`trigger_idx > 0` 時の `DSpark` KV 同期追加**：投機検証ブロックの途中トークンで補正が発火した際、`inject_target_hidden` でドラフター状態を厳密同期。
3. **`temperature > 0` 時のプローブを `argmax` 対 `argmax` 比較へ修正**：サンプリング揺らぎによる誤発火・ループを完全に防止。
4. **クライアント切断時の即時中断＋既定 `max_tokens = 4096`**：SSE `send_all` 失敗で即座に生成を打ち切り、放置リクエストによるスロット専有を解消。

実機 Open WebUI（`"2027年に予定されていることを教えて"`, 384 tok）で **`13.09 tok/s`**（`temp = 0.0`）・**`10.42 tok/s`**（`temp = 0.7`）、**ループ 0 件**を検証済みです。

---

## 4. 1 コマンド導入またはソースビルド（DGX Spark GB10 および各種 CUDA GPU 対応）

エンジンと全 4 段量子化ツールは **ARM64 / x86_64 Linux・CUDA 12.8 / 13.0** でポータブルにビルド・実行できます（`liburing-dev` は自動検出し未導入時は POSIX `pread` へ自動フォールバック、非 ATS のディスクリート PCIe GPU では `mmap` プールを `cudaHostRegisterMapped` で自動登録します）：

- **対応 `SM_ARCH`**：`sm_121a`（DGX Spark GB10 既定）、`sm_120`（RTX 5090）、`sm_90`（H100）、`sm_89`（RTX 4090）、`sm_86`（RTX 3090 — x86_64 CUDA 12.8.93 で全 10 バイナリのビルドおよび Stage 1〜4・Gate-1 実機検証済み）、`sm_70`（コンパイル確認済み、推論 BF16 は `sm_80+` 推奨）。
- **メモリ要件の目安**：オフライン量子化・TXDR 検証ツール群（`convert_mxfp4_to_tieq1x3` / `convert_tieq1x3_ldlq` / `convert_txdr_tieq1` / `bench_txdr_tieq1_gate1`）は **1 GiB 未満の VRAM** で動作するため RTX 3090 等の単体 GPU でも実行可能です。552B 全層サービング（`sd_server`）には密層＋KV 用の GPU VRAM（約 22 GiB）と `--cache-gb` に応じたホスト RAM（DGX Spark GB10 の 128 GB UMA なら `97.03 GiB` 全エキスパート 100% 常駐）が必要です。

```bash
# 方法 A（最も簡単 — 1 本完結スクリプト：環境確認 → ビルド → 既存モデル自動スキップ → 稼働中サーバ安全切替 → 起動）:
git clone https://github.com/lynnlynnz3/ds41-tieq.git
cd ds41-tieq
# A1) モデル・パックがすでに配置済みの場合（環境確認＋ビルド＋既存切替＋起動＋疎通確認を一発実行）:
./scripts/setup_and_run_ds41_v9.sh \
  --gguf-dir  /path/to/ds41_gguf \
  --tieq1-dir /path/to/ds41_tieq1_153b_pack \
  --txdr-dir  /path/to/ds41_txdr_tieq1_pack \
  --dspark    /path/to/dspark-1214-exps-q2k.gguf \
  --replace --daemon
# A2) ゼロから全自動（公式 safetensors 取得 → GGUF 変換 → TIEQ1+EB64+TXDR 変換 → 起動）:
# ./scripts/setup_and_run_ds41_v9.sh --work-dir /path/to/ds41_work --llama-cpp-dir /path/to/llama.cpp
# 便利オプション: --dry-run（実行計画のみ確認）, --build-only, --no-start, --prebuilt, --dual tcp://<対向IP>:19895

# 方法 B: 手動で 1 ステップずつビルド＆起動（推奨：全 13 最新バイナリを約 50 秒でビルド）
make -j8 all                         # DGX Spark GB10 (sm_121a 既定)
# make -j8 SM_ARCH=sm_86 all         # RTX 3090 / x86_64 (CUDA 12.8+, liburing 不要)
# make -j8 SM_ARCH=sm_89 all         # RTX 4090
# make -j8 SM_ARCH=sm_90 all         # H100 / H200
# make -j8 SM_ARCH=sm_120 all        # RTX 5090

# （任意）ARM64 sm_121a リリース版バイナリ導入（最新修正を使うには上の make ビルド推奨）:
# ./scripts/install_v9_tieq1_dgx_spark.sh

# 1) DGX Spark ローカル SSD 単体（自動で 0.0.0.0:$PORT にバインド・--host 指定不要）
GGUF_DIR=/path/to/ds41_gguf \
TIEQ1_DIR=/path/to/ds41_tieq1_153b_pack \
TXDR_DIR=/path/to/ds41_txdr_tieq1_pack \
DSPARK_GGUF=/path/to/dspark-1214-exps-q2k.gguf \
PORT=18445 \
./scripts/run_ds41_v9_tieq1_local.sh

# 1b) Original TIEQ v1 単体（100% RAM 常駐 15,360/15,360 experts・TXDR_DIR 省略）:
# GGUF_DIR=/path/to/ds41_gguf TIEQ1_DIR=/path/to/ds41_orig_tieq_v1_pack CACHE_GB=97.5 PORT=8080 ./scripts/run_ds41_v9_tieq1_local.sh

# 2) デュアルパス加速（ローカル NVMe 3/8 ＋ 100GbE ゼロコピー sendfile 5/8、TXDR 1.9 倍高速化）
# 対向ノード側:
./build/tcp_pack_srv_sf /path/to/ds41_txdr_tieq1_pack 19895
# DGX Spark 側:
TXDR_SECONDARY=tcp://<対向IP>:19895 ./scripts/run_ds41_v9_tieq1_dual.sh

# 3) 高検出・共役位相ペアモード (+/-0.45 rad, 適合率 72.2%):
./scripts/run_ds41_v9_tieq1_dual.sh --pm-angle 0.45 --pm-conj

# 4) 疎通・Swap=0 確認（LISTENING 表示後に実行、通常 3〜7 秒で応答）:
./scripts/test_smoke.sh 18445
```

### スクリプト一覧と役割
- **通常利用**: `setup_and_run_ds41_v9.sh`（一括構築・起動）、`encode_ds41_v9_tieq1.sh`（オフライン変換）、`run_ds41_v9_tieq1_local.sh`（単機起動・`0.0.0.0:$PORT` 自動バインド）、`test_smoke.sh`（疎通＋算術＋Swap 確認）
- **上級・検証用**: `run_ds41_v9_tieq1_dual.sh`（100GbE Dual-Path TXDR）、`run_ds41_v9_tieq1_full_cw.sh`（Crossword 実験用）、`install_v9_tieq1_dgx_spark.sh`（プリビルドスナップショット導入）

---

## Step 0: 公式 `safetensors`（`deepseek-ai/DeepSeek-V4.1-Flash-1214`）から `MXFP4` GGUF への変換手順

公式リポジトリ [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) は **Hugging Face `safetensors`（全 48 シャード・約 510 GB）** 形式で配布されており（Routed MoE Expert はネイティブ `MXFP4`、密層・Engram は `FP8`）、公式 GGUF は配布されていません。`encode_ds41_v9_tieq1.sh` を実行する前に、公式 `safetensors` から Routed MoE Expert を **ネイティブ `GGML_TYPE_MXFP4`（type ID `39`）のまま保持した `general.architecture = deepseek41` GGUF** を生成してください。

### 前提条件・容量の目安
- **`DeepseekV41ForCausalLM`（`deepseek41`）＋ `--dspark` ＋ `MXFP4_MOE`** に対応した [`llama.cpp`](https://github.com/ggml-org/llama.cpp)（`convert_hf_to_gguf.py`・`llama-quantize`・必要に応じ `llama-gguf-split`）。
- **DGX Spark（128 GB UMA）でのディスク・RAM 目安**：
  - 公式 `safetensors`：約 `510 GB`／変換直後 GGUF（Engram `Q8_0`）：約 `480 GB`／Engram `Q2_K` 化後 GGUF：約 `340 GB`／Stage 1 中間 `--mxfp4-dir`：`271 GiB`／最終 `TIEQ1+EB64`：`99.43 GiB`／最終 `TXDR-TIEQ1`：`183.05 GiB`。
  - NVMe 空き容量を節約する場合は、Step 0.2・0.3 完了後に `510 GB` の `safetensors` を削除し、さらに Stage 4 が `Errs=0 PASS!` で完了したら中間 `--mxfp4-dir`（`271 GiB`）を削除できます。
  - `convert_hf_to_gguf.py` は 552B モデル変換時に大きなホストメモリを消費します。128 GB UMA の DGX Spark 単体で変換する場合は十分な NVMe スワップを確保するか、大容量 RAM マシン／シャード逐次変換スクリプトをご利用ください。

### 0.1 公式 `safetensors` のダウンロード
```bash
# 実機検証済みリビジョン: 1589ebaad349c28fa53ee02584ff0b48c1728522
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local-dir /path/to/hf-ds41-1214
```

### 0.2 本体 `safetensors` → `MXFP4`-Experts GGUF 変換（`--outtype q8_0`）
```bash
mkdir -p /path/to/ds41_1214_gguf_raw /path/to/ds41_1214_gguf

# FP8 密層を Q8_0 化・ルータ/圧縮器を BF16・Norm 類を F32 のまま出力しつつ、
# blk.{0..39}.ffn_{gate,up,down}_exps.weight をネイティブ GGML_TYPE_MXFP4 (type 39) で無劣化再パック:
# （※ DeepseekV41ForCausalLM では mtp.* (DSpark) と vision_tower はデフォルトで自動除外されるため、
#   --no-nextn は不要です。付与すると llama.cpp 側でエラーになるため外してください）
python3 /path/to/llama.cpp/convert_hf_to_gguf.py /path/to/hf-ds41-1214 \
  --outtype q8_0 \
  --outfile /path/to/ds41_1214_gguf_raw/ds41-1214-mxfp4-raw.gguf

# MXFP4 Expert・Q8_0 密層・BF16 ルータ/圧縮器を保持したまま、
# Engram テーブル（新版 llama.cpp r853+ では per_layer_token_embd.weight、旧 r843 では blk.{1,14}.engram_embd.weight）のみ ~208 GB -> Q2_K (~64.8 GB) へ量子化:
/path/to/llama.cpp/build/bin/llama-quantize --allow-requantize \
  --tensor-type "(per_layer_token_embd|engram_embd)\.weight=q2_K" \
  --tensor-type "ffn_gate_inp\.weight=bf16" \
  --tensor-type "attn_compressor_(kv|gate)\.weight=bf16" \
  --tensor-type "indexer\.(attn_k|proj)\.weight=bf16" \
  --tensor-type "hc_(attn|ffn)_fn\.weight=f32" \
  /path/to/ds41_1214_gguf_raw/ds41-1214-mxfp4-raw.gguf \
  /path/to/ds41_1214_gguf/DeepSeek-V4.1-Flash-1214-MXFP4-Q8_0.gguf \
  MXFP4_MOE

# 任意: 扱いやすいよう約 8 GB 単位に分割する場合（sd_server は単一・分割どちらにも対応）:
# /path/to/llama.cpp/build/bin/llama-gguf-split --split --split-max-size 8G \
#   /path/to/ds41_1214_gguf/DeepSeek-V4.1-Flash-1214-MXFP4-Q8_0.gguf \
#   /path/to/ds41_1214_gguf/DeepSeek-V4.1-Flash-1214-MXFP4-Q8_0
```
*（`MXFP4_MOE` と `bf16` 指定の理由：`llama-quantize` は `cur_type == new_type` のテンソルを再量子化せずビットそのままコピーするため、`MXFP4` Expert と `Q8_0` 密層を一切劣化させずに保持できます。また `--tensor-type ...=bf16` により、`sd_server` が `BF16` として直接読む `ffn_gate_inp`・`attn_compressor_{kv,gate}`・`indexer.proj` が `Q8_0` 化されるのを防ぎます。密層 VRAM を約 `7.4 GiB` → 約 `5.0 GiB` に抑えたい場合は `--tensor-type "blk\.(?:[2-9]|[1-3][0-9])\.(?:attn_(?:q_b|output_[ab])|ffn_(?:gate|up|down)_shexp)\.weight=q4_K"` を追加することも可能です。）*

### 0.3 任意：公式 `DSpark` 投機ドラフタのエクスポート＆ `Q2_K` 化（VRAM `4.85 GiB`）
```bash
# 1) 同じ safetensors から公式 3 層 DSpark ドラフタを抽出 (~7.5 GB Q8_0/BF16/F32):
python3 /path/to/llama.cpp/convert_hf_to_gguf.py /path/to/hf-ds41-1214 \
  --dspark \
  --outtype q8_0 \
  --outfile /path/to/dspark-1214-q8_0.gguf

# 2) DSpark 内の Routed MoE Expert のみを Q2_K 化（VRAM 4.85 GiB に収容）:
/path/to/llama.cpp/build/bin/llama-quantize --allow-requantize \
  --tensor-type "blk\.[0-9]+\.ffn_(gate|up|down)_exps\.weight=q2_K" \
  --tensor-type "markov_w[12]\.weight=bf16" \
  /path/to/dspark-1214-q8_0.gguf \
  /path/to/dspark-1214-exps-q2k.gguf \
  Q8_0
```
*（`DSpark` は任意です。`run_ds41_v9_tieq1_*.sh` 実行時に `DSPARK_GGUF` を省略すると自動で `--no-dspark` 起動になります。）*

### `ds41-tieq` が前提とするテンソル型仕様（ソースコード照合済み）

| テンソル群 | 必須 GGML 型 | 読み込み元 |
|---|---|---|
| `blk.{0..39}.ffn_{gate,up,down}_exps.weight` | **`MXFP4`**（type `39`, 17 B / 32 要素） | `gguf_to_ds41_exact_pack` のみ *(※`Q4_K`/`Q8_0` へ再量子化済みのコミュニティ GGUF は非対応)* |
| `token_embd.weight` | **`Q8_0`** | `sd_server` (`launch_embed_q8_0_to_hc`) |
| `output.weight`, `blk.*.attn_*`, `blk.*.ffn_*_shexp`, `blk.*.indexer.attn_q_b`, `blk.{1,14}.engram_{wkv,kv}` | **`Q8_0`** または **`Q4_K`** *(密 GEMV は `Q6_K` も可)* | `sd_server` (`sd_dense_kernels.cu`) |
| `blk.*.ffn_gate_inp`, `blk.*.attn_compressor_{kv,gate}`, `blk.*.indexer.{attn_k,proj}`, `blk.{1,14}.engram_{k,q,gate}` | **`BF16`** *(`F32`/`Q8_0` でもロード時自動変換・`engram_gate` は `F32`/`BF16` 両対応)* | `sd_server` (`sd_gguf.cpp` / `sd_engram.cu`) |
| `*_norm.weight`, `attn_sinks`, `exp_probs_b`, `hc_*` | **`F32`** *(`Q8_0`/`BF16`/`F16` でもロード時自動 `F32` 展開)* | `sd_server` (`sd_gguf.cpp`) |
| `per_layer_token_embd.weight` *(r853+)* または `blk.{1,14}.engram_embd.weight` *(r843)* | **`Q2_K`** *(`Q8_0`/`BF16`/`F16`/`F32` も SSD から直接展開可・GPU VRAM には載せません)* | `bench_collect_tieq1_calib`・`sd_server` *(無効化は `SD_GPU_ENGRAM_MODE=off`)* |
| *(任意)* `DSpark`: `blk.{0..2}.ffn_*_exps.weight` | **`Q2_K`** *(密層 `Q8_0`, `markov_w{1,2}` `BF16`, ルータ/Norm/`conf_proj` `F32`)* | `sd_server --dspark` (`sd_dspark.cu`) |

*（補足：独自ストリーミング変換等で `safetensors` から直接 `hot-{00..39}.bin`（`8,192 B/unit` MXFP4）を生成済みの場合は、下の `encode_ds41_v9_tieq1.sh` に `--skip-mxfp4 --mxfp4-dir /path/to/pack` を渡せば Stage 1 をスキップでき、`--gguf-dir` は密層＋Tokenizer＋`Q2_K` Engram スパインのみで動作します。）*

---

## Step 1–4: DS41-552B MXFP4 GGUF からの一括エンコード (`encode_ds41_v9_tieq1.sh`)

ハードコードパスを一切含まない全変換バイナリ（`gguf_to_ds41_exact_pack` / `bench_collect_tieq1_calib` / `convert_tieq1x3_ldlq`・`convert_mxfp4_to_tieq1x3` / **既定 Rank-64 Gate/Up INT4 固有残差バイパス用 `convert_eb64_bypass`（オンザフライ `cuSOLVER` 固有値分解内蔵）** / `convert_txdr_tieq1` / 任意オプション `convert_mxfp4_to_tieq_v1_e8`）をすべて同梱しています。

```bash
# 方法 1（既定 — V9 Block-LDLQ ＋ Rank-64 固有残差バイパス EB64 ＋ ビット完全復元 TXDR-TIEQ1）：
# Base_PPL = 2.9447・TIEQ1_DIR 内に eb64_u.bin + eb64-{00..39}.bin も自動生成（40 層で約 3.5 分）：
./scripts/encode_ds41_v9_tieq1.sh \
  --gguf-dir  /path/to/ds41_1214_gguf \
  --mxfp4-dir /path/to/staging_mxfp4_exact_pack \
  --tieq1-dir /path/to/ds41_tieq1_153b_pack \
  --txdr-dir  /path/to/ds41_txdr_tieq1_pack
# オプション: --no-ldlq / --no-eb64 / --skip-mxfp4 / --skip-calib / --skip-tieq1（途中再開可）

# 方法 2（任意オプション — 原論文準拠 Original TIEQ v1: Q_L * blockdiag(H_64) + 厳密 DP {4b LM, 2b E_8, 1b Sign}）：
# Trellis ゼロ・LDLQ ゼロ・97.25 GiB (1.534 bpp 実効)・INT8 Q_L も cuSOLVER で自動生成：
./scripts/encode_ds41_v9_tieq1.sh \
  --orig-tieq-v1 \
  --gguf-dir  /path/to/ds41_1214_gguf \
  --mxfp4-dir /path/to/staging_mxfp4_exact_pack \
  --tieq1-dir /path/to/ds41_orig_tieq_v1_pack
```

### 原論文準拠 Original TIEQ v1 vs V9 Block-LDLQ 実機比較（`1× DGX Spark GB10`, `max_tokens=512`, `T=0.0`, `Swap = 0 B`）

| 方式（100% RAM 常駐単体・TXDR 補正なし） | RAM 容量 | 単層 SQNR (`L00` / `L20`) | 8 問完走 (`max=512`) | STEM 10 問 (`AIME+GPQA`) | E2E 速度 (`agg8` / `code_py`) | WikiText-2 `Base_PPL` (`N=256`) | 生 JSON |
|---|---:|---:|---:|---:|---:|---:|---|
| **Original TIEQ v1** (`Q_L * H_64` + `{4b LM, 2b E_8, 1b Sign}`, **Trellis 0・LDLQ 0**) | **`97.25 GiB`** (`1.534 bpp`) | **`7.63` / `5.69 dB`** | **`8/8` 完走** *(4385, 32278, $\sqrt{2}$, LIS 全正解)* | **`9/10`** *(`gpqa_phys=1.25` 正解)* | **`20.70`** / `27.20 tok/s` | `5.6258` *(64t: `2.8529`)* | [`orig_tieq_v1_512_stem_audit.json`](benchmarks/orig_tieq_v1_512_stem_audit.json) |
| **V9 `TIEQ1x3` + Block-LDLQ** (`FWHT-64` + `L=10` Trellis + `Block-LDLQ`) | `97.03 GiB` (`1.531 bpp`) | `7.54` / `5.03 dB` | `8/8` 完走 *(無補正 `ja_jokyu` は PM6+TXDR 推奨)* | **`9/10`** | **`30.07`** / `40.00 tok/s` | **`2.9983`** *(64t: `1.6762`)* | [`v9_untruncated_512_stem_audit.json`](benchmarks/v9_untruncated_512_stem_audit.json) |
| **V9 `TIEQ1x3` + Rank-64 Eigen-Bypass** (`SD_EIGEN_BYPASS_DIR`) | `99.43 GiB` (`1.569 bpp`) | — | — | — | — | **`2.9447`** (`-0.0536`) | — |

*誠実注記*: Original TIEQ v1 は較正済み活性化上の単層 SQNR で V9 を上回り（`L00 +0.09 dB`, `L20 +0.66 dB`）、`藤原定家` ハルシネーションも解消しつつ **Trellis ゼロ・LDLQ ゼロ** で STEM `9/10` に到達します。一方、Gate/Up の `62/80` ブロックが 1-bit Sign フロア（`1.275 bpp`）であるため、分布外 WikiText-2 の PPL（`5.6258` vs `2.9983`）は V9 Block-LDLQ に軍配が上がります。`sd_server` は `--pack-dir` から両フォーマットを自動判別します。

Stage 4 が全 40 層 `Errs=0 PASS!` で完了したら、中間フォルダの `--mxfp4-dir`（`271 GiB`）は削除して構いません（推論実行時は **MXFP4 重みゼロ** で動作します）。
