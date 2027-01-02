# KISNnoichigeki V9 — 純 `TIEQ1` (`1.531 bpw`) ＋ `TXDR-TIEQ1` 完全ロスレス差分 ＋ `PM6_Sim` 位相変調オートマトン（DGX Spark 1 台）

[🇬🇧 English](README.md) · 🚀 **[V9 純 TIEQ1 (`ds41-v9-tieq1-gb10`)](ds41-v9-tieq1-gb10/README_JA.md)** · 📦 **[V8.1 Pure MXFP4 (`ds41-mxfp4-lossless-gb10`)](ds41-mxfp4-lossless-gb10/README_JA.md)** · 🧠 **[Kimi 2.78T (`kimi-k31-pro-gb10`)](kimi-k31-pro-gb10/README_JA.md)** · 📷 **[V100 並列 SfM (`kisn-sfm-ep`)](kisn-sfm-ep/README_JA.md)** · 📄 **[論文プレプリント PDF v3.3](paper/KISN_ECC_KTR4_Preprint.pdf)**（[DOI: `10.5281/zenodo.25402880`](https://doi.org/10.5281/zenodo.25402880)）

> **🚀 DS41-TIEQ 独立リポジトリ**: V8.1 や旧アーカイブを含まないクリーンな `git clone` → `make -j8 all` パッケージは **[`https://github.com/lynnlynnz3/ds41-tieq`](https://github.com/lynnlynnz3/ds41-tieq)** をご利用ください。

### リポジトリ構成マップ（最短案内）
| ディレクトリ | 役割 | おすすめ用途 |
|---|---|---|
| **[`ds41-v9-tieq1-gb10/`](ds41-v9-tieq1-gb10/README_JA.md)** ([`ds41-tieq`](https://github.com/lynnlynnz3/ds41-tieq)) | **★ 現行最新 V9** — 純 `TIEQ1` (`1.531 bpw` 全常駐) ＋ `TXDR-TIEQ1` ＋ 縮退行列 `PM6_Sim` | 単機 `DS41-552B` 通常経路 SSD ゼロ・複数 GPU 世代ビルド対応 (`sm_121a` / `sm_120` / `sm_90` / `sm_89` / `sm_86` / `sm_70`) |
| **[`ds41-mxfp4-lossless-gb10/`](ds41-mxfp4-lossless-gb10/README_JA.md)** | **V8.1 `Synapse-Direct`** — 公式無改変 4-bit MXFP4 (`KL=0`) ＋ `'ASCH'` ＋ NVMe/RoCEv2 | 汎用 `llama.cpp` ドロップイン（`DS41-552B` / `LingSante-560B` / `NemoChonk-422B`） |
| **[`kimi-k31-pro-gb10/`](kimi-k31-pro-gb10/README_JA.md)** | **Kimi-K3.1-Pro (2.78T)** Multi-GPU / Orchestra エンジン | 2.78T MoE のマルチ GPU / DRAM 推論 |
| **[`kisn-sfm-ep/`](kisn-sfm-ep/README_JA.md)** | **KISN-SfM-EP** — 低通信マルチ V100 (`sm_70`) 並列 FlashSfM＋分散 FP64 Schur BA＋ゼロ依存 Mac クライアント | OCuLink 接続 4×V100 での爆速 3D 復元（185 枚 `0.413 秒`・`AUC@1° 96.51%`, 1,106 枚 `7.12 秒`） |
| **[`kisn-visual-ep/`](kisn-visual-ep/README_JA.md)** | **KISN-Visual-EP** — 異種マルチ GPU FP16 画像・動画生成エンジン（[`legacy/kisn-visual-ep/`](legacy/kisn-visual-ep/README_JA.md) へ案内） | 6×V100 / 8-GPU での純 FP16 動画・画像生成 |
| **[`paper/`](paper/KISN_ECC_KTR4_Preprint.pdf)** | Zenodo 論文プレプリント PDF (`v3.3`) | 引用・理論詳細 |
| **[`legacy/`](legacy/README.md)** | 旧世代 V1〜V7 アーカイブ（`patches/`, `ds41-trellis-v2/`, `benchmarks/`, 旧 V6 資料） | 過去記録の参照用（V8.1 / V9 のビルド・実行には不要） |

## ★ **V9（純 `TIEQ1` `1.531 bpw` 100% RAM 常駐 ＋ `TXDR-TIEQ1` 完全ロスレス差分 ＋ 確率閾値ゼロ `PM6_Sim` 位相変調オートマトン）** — 2027-01-01

> **🚀 V9 独立リポジトリ（`ds41-tieq`）**：**[`https://github.com/lynnlynnz3/ds41-tieq`](https://github.com/lynnlynnz3/ds41-tieq)** · 📦 **[ビルド済み ARM64 パッケージ (`v1.0-tieq1`)](https://github.com/lynnlynnz3/ds41-tieq/releases/tag/v1.0-tieq1)** · 📖 **[V9 詳細ドキュメント (`ds41-v9-tieq1-gb10/`)](ds41-v9-tieq1-gb10/README_JA.md)**

<p align="center">
  <img src="ds41-v9-tieq1-gb10/docs/kisn_v9_tieq1_poster_ja.jpg" alt="KISNnoichigeki V9 純 TIEQ1 + TXDR-TIEQ1 + PM6_Sim 技術ポスター (日本語)" width="960" />
</p>
<p align="center">
  <img src="ds41-v9-tieq1-gb10/docs/kisn_v9_block_diagram_ja.jpg" alt="KISNnoichigeki V9 アーキテクチャ・ブロック図 (日本語)" width="475" />
  <img src="ds41-v9-tieq1-gb10/docs/kisn_v9_timing_chart_ja.jpg" alt="KISNnoichigeki V9 実行タイミングチャート (日本語)" width="475" />
</p>

> **V9 の新機能（`ds41-v9-tieq1-gb10/`）** *(※旧 `TIEQ-v2 / v3` 系統の旧 V9 / V9.1 は廃番・削除しました)*：
> 外部依存ゼロの MIT CUDA (`sm_121a`) エンジン 1 本で **`DeepSeek-V4.1-Flash-1214`（552B MoE）** を **推論時 MXFP4 ゼロの純 `TIEQ1` スタック**（`Swap = 0 B`・全カーネル `0 B` スピル）で駆動します：
> 1. **`SynapseDirect-TIEQ1`（`97.03 GiB`, `1.531 bpw`）**：全 `15,360 / 15,360` エキスパートを 100% RAM 常駐（通常経路 `SSD I/O = 0.0 ms`・素速度 `28.00 tok/s`）。
> 2. **`TXDR-TIEQ1` 完全ロスレス差分（`184 GiB`, 271 GiB 比 `-32.2%`, 重み誤差 `0 / 543.6B`）**：ローカル NVMe SSD からオンデマンド復元。さらに **デュアルパス（ローカル NVMe `3/8` ＋ 100GbE ゼロコピー `sendfile` `5/8`）＋ Pass-1 層間先読み** で 1 補正 **`922 ms → 461–494 ms`（約 1.9 倍高速化）**。
> 3. **確率閾値ゼロ・縮退行列ユニタリ位相変調オートマトン（`Sub1152_PM6_45`: `FWHT-64` 空間 $R_{-\theta}\circ\mathrm{MoE}_{\text{sub}}\circ R_{+\theta}$, 追加 RAM `0 GiB`）**：
>    - 重要度順上位 `1,152 / 2,304` ニューロン（**1/2 縮退行列**, `--pm-sub-ff 1152 --pm-angle 0.45`）だけで `L30–L39` ノルム保存 Givens 位相回転を実行し、フル行列比 **プローブ遅延 `-16%〜-32%` 短縮・同適合率 `50.0%` のまま再現率向上（`44.0% → 48.0%`）**。**振幅変調（`AM`）に対し再現率 `2.5〜3.3 倍`・過信ミス捕獲率 `3.0〜4.5 倍`** を達成し、`p1 = 0.80` の `藤原定家` トラップも撃破（純粋縮退 `Sub1152_Trunc0` でも `AUROC = 0.889`）。
>    - **チャット安定化・ループ解消修正（`sd_server.cpp`）**：不完全な `restore_prefix_snapshot` 廃止、`trigger_idx > 0` 時の `DSpark` KV 同期追加、`temperature > 0` 時の `argmax` 比較プローブ修正、クライアント切断時の即時中断を実装（Open WebUI 実機で `13.09 tok/s` @ `T=0.0`・`10.42 tok/s` @ `T=0.7`・ループ 0 件を検証済）。
>    - **原論文準拠 Original TIEQ v1（`--orig-tieq-v1`, `Q_L * blockdiag(H_64)` ＋ `{4b Lloyd-Max, 2b Conway-Sloane E_8, 1b Sign}`, Trellis ゼロ・LDLQ ゼロ, `97.25 GiB = 1.534 bpp` 実効）**：`convert_mxfp4_to_tieq_v1_e8` にオンザフライ `cuSOLVER` 固有値分解 $\Sigma_L = Q_L \Lambda_L Q_L^\top$ を内蔵。単層 SQNR で V9 を上回り（`L00: 7.63 vs 7.54 dB`, `L20: 5.69 vs 5.03 dB`）、補正なし単体で `8/8` 完走（`4385`, `32278`, $\sqrt{2}$, LIS 全正解）＋ **STEM `9/10`** を **`20.70 tok/s`**（SSD I/O `0 B`, `Swap = 0 B`）で達成（誠実注記：分布外 WikiText-2 `Base_PPL = 5.6258` vs V9 Block-LDLQ `2.9983` / V9+Eigen-Bypass `2.9447`）。生 JSON：[`orig_tieq_v1_512_stem_audit.json`](ds41-v9-tieq1-gb10/benchmarks/orig_tieq_v1_512_stem_audit.json)。
>    - **1 コマンド導入（ビルド済み ARM64 `sm_121a` パッケージ・全 12 バイナリ＆`encode_ds41_v9_tieq1.sh` 同梱・ハードコードパス完全ゼロ・重み非同梱）**：[`v9.0-tieq1-pm6` Release](https://github.com/lynnlynnz3/KISNnoichigeki/releases/tag/v9.0-tieq1-pm6) · `./ds41-v9-tieq1-gb10/scripts/install_v9_tieq1_dgx_spark.sh`
>    - 詳細・陰性結果（`W_down` パリティ $H$ `AUROC = 0.539`・連続バッチ `B=4` TXDR `4.86 tok/s` の不採用根拠）・役割分担：[`ds41-v9-tieq1-gb10/README_JA.md`](ds41-v9-tieq1-gb10/README_JA.md) · 生 JSON：[`v9_sub1152_pm6_live_8prompt.json`](ds41-v9-tieq1-gb10/benchmarks/v9_sub1152_pm6_live_8prompt.json) · [`v9_layer_prefix_ab.json`](ds41-v9-tieq1-gb10/benchmarks/v9_layer_prefix_ab.json)。

| V9 クリーンビルド実測 `DS41-552B`（`1× DGX Spark GB10`, `T=0.0`, `Swap = 0 B`, 確率閾値 0 個） | 6 ドメイン平均 E2E | `code_py` / `math` | `ja_jokyu` | 全 8 問監査（`承久の乱`, `4385`, `32278`） |
|---|---:|---:|---:|---|
| `Base TIEQ1`（補正なし・100% RAM 基準） | `28.00 tok/s` | `37.43` / `35.70` | `24.93` | ❌ `藤原定家` 誤人名 *(補正が必要な実証)* |
| **★ V9 `Sub1152_PM6_45`（1/2 縮退・40層 Full Dual, 既定）** | **`11.61 tok/s`** *(暖機)* | **`30.98`** (`34.51` dec) / **`17.09`** | `9.08` | 完走 `5/5` 正解（`後鳥羽上皇・北条義時`, `4385`）・`3` 問は `max=128` 途中終了 |
| **V9 `PM6_Sim 0.60 rad (1×)` ローカル SSD 単体** *(外部 0 W・40層 Full)* | **`9.62 tok/s`** *(6分野総和)* | **`26.83`** / **`15.90`** | `7.40` | 完走 `7/7` 正解（`後鳥羽上皇・北条義時`, `4385`）・`arith_32278` は `192` 上限で途中終了 |
| **V9 `L10–L29` 20層 Full TXDR デュアルパス** (`--delta-layers 10-29`) | **`14.18 tok/s`** *(8問総和)* | **`29.08`** / **`20.99`** | **`12.13`** | 完走 `5/5` 正解・`3` 問は `max=128` 途中終了（`L20–39` は `ja_jokyu` 誤答） |
| **V9 `SD_TXDR_PREFIX=1` Tier-2 残差のみ** *(ローカル SSD 単体・外部 0 W)* | **`15.06 tok/s`** *(8問総和)* | **`30.00`** / **`24.21`** | **`12.35`** | 完走 `5/5` 正解・`3` 問は `max=128` 途中終了（`216.9 ms/trig`・高速近似残差） |
| **V9 `PM6_Sim ±0.45 rad (±θ 共役)` デュアルパス** (`--pm-angle 0.45 --pm-conj`) | **`8.43 tok/s`** *(6分野総和)* | **`24.61`** / **`13.08`** | `6.26` | 完走 `7/7` 正解（`後鳥羽上皇・藤原光親・大江親広・北条義時・泰時`）・`arith_32278` は `192` 上限 |
| **V9 確率許容型フル Crossword (`B=12`, `--crossword-full`)** | `1.48 tok/s` | — | — | 分布保存ロスレス（`6.4〜10.1 / 12` tok/盤面） |

### 同一マシン・単機完結比較 — Stock Gen4 NVMe DGX Spark (`4.85 GiB/s`, RDMA なし・外部 0 W, `Swap = 0 B`)

**同一の Stock PCIe Gen4 NVMe DGX Spark GB10 単体**（CUDA 13.0・RDMA/100GbE なし・外部サーバ 0 W・`T = 0.0`・**完全同一の集計法で統一**）での直接実測比較です：[`ds41-fast` 8問 JSON](ds41-v9-tieq1-gb10/benchmarks/ds41_fast_v0221_gb10_gen4_8prompt.json) · [`ds41-fast` `speedbench balanced` JSON](ds41-v9-tieq1-gb10/benchmarks/ds41_fast_v0221_gb10_gen4_speedbench_balanced.json) · [KISN V9 単機40層フル JSON](ds41-v9-tieq1-gb10/benchmarks/v9_tieq1_pm6_live_8prompt.json) · [KISN V9 単機Prefix-1 JSON](ds41-v9-tieq1-gb10/benchmarks/v9_layer_prefix_ab.json)。

| 単機 Gen4 NVMe・RDMA なし比較 *(同一集計法)* | **`ds41-fast v0.22.1`** *(TP=1, CUDA 13.0, 常駐 125/384体)* | **KISN V9 `PM6_Sim 0.60`** *(単体ローカル 40層 Full TXDR)* | **★ KISN V9 `SD_TXDR_PREFIX=1`** *(単体ローカル Tier-2 残差)* |
|---|---:|---:|---:|
| **8 問 総トークン ÷ 総時間** (`Σtok / Σs`) | `9.72` (Cold) / **`11.32 tok/s`** (Warm) | `10.72 tok/s` | **`15.06 tok/s`** *(Warm 比 **+33.0%**)* |
| **6 分野 総トークン ÷ 総時間** (`Σtok / Σs`) | `9.03` (Cold) / **`10.44 tok/s`** (Warm) | `9.62 tok/s` | **`14.56 tok/s`** *(Warm 比 **+39.4%**)* |
| **6 分野 速度の算術平均** (`6問 tps 平均`) | `9.34` (Cold) / **`10.53 tok/s`** (Warm) | **`11.95 tok/s`** *(Warm 比 **+13.5%**)* | **`16.82 tok/s`** *(Warm 比 **+59.7%**)* |
| **コード生成 (`code_py`) E2E** | `6.69` (Cold) / **`8.57 tok/s`** (Warm; Dec `11.20`) | **`26.83 tok/s`** *(**3.1×**)* | **`30.00 tok/s`** *(**3.5×**)* |
| **数学証明 (`math_proof`) E2E** | `8.31` (Cold) / **`10.67 tok/s`** (Warm) | **`15.90 tok/s`** *(**1.5×**)* | **`24.21 tok/s`** *(**2.3×**)* |
| **承久の乱 (`ja_jokyu`) E2E** | `12.40` (Cold) / **`13.99 tok/s`** (Warm) | `7.40 tok/s` | `12.35 tok/s` |
| **短文 TTFT（初回応答待ち）** | `2.08–4.62 秒` *(speedbench 中央値 `4.76 秒`)* | **`~0.15–0.4 秒`** | **`~0.15–0.4 秒`** |
| **通常推論の Expert SSD 読込** | あり（`259/384` 体が非常駐） | **なし**（`384/384` 100% RAM 常駐） | **なし**（`384/384` 100% RAM 常駐） |
| **出力上限・精度契約** | `8/8` 完走 (`max=192`・原モデル無改変・1M ctx・Vision) | `7/8` 完走＋`1` 問 `192` 上限 *(発火部 0-bit 重み復元・選択的補正)* | `5/8` 完走＋`3` 問 `128` 上限 *(Tier-2 高速残差・選択的補正)* |

*※誠実注記：`ds41-fast v0.22.1` と `V9 単機40層フル` は `max_tokens=192`（計 `939` / `867` tok）、`V9 Prefix-1` (`v9_layer_prefix_ab.json`) は `max_tokens=128`（計 `776` tok、`ja_history`・`math_proof`・`arith_32278` が 128 tok 上限で途中終了）で出力長が異なります。また「重みのビット完全復元（`TXDR-TIEQ1`: 誤差 `0 / 543.6B`）」と「選択的補正後の全トークン推論同等性」は区別されます。同一 Stock Gen4 GB10 (CUDA 13.0) での `ds41-fast v0.22.1` 公式 `speedbench --mode balanced` 実測は C1 geomean **`11.2 tok/s`** Decode / **`7.18 tok/s`** E2E（C4 `11.83` / C8 `11.89 tok/s`, `18/18` valid, `Swap = 0 B`）。公式公表値 `21.8 tok/s` は PCIe Gen5 (`10 GB/s`) NVMe ＋ CUDA 13.5.79 環境での数値です。*

---

> **100% 無改変公式 4-bit MXFP4 (`KL = 0.000`) · 汎用 `llama.cpp` ドロップイン CUDA エンジン · 汎用 `'ASCH'` v1.1 オートマトン・コンパイラ · Zero-Sudo 100GbE/200GbE RoCEv2 ＋ Tier-2 RAM キャッシュ · 全 4 モデル対応 (`DeepSeek-V4.1-552B` / `LingSante-560B` / `NemoChonk-422B` / `Kimi-2.78T`) · `Swap = 0 B`**

## 旧リリース（別系統）：**V8.1（`Synapse-Direct`・無改変 4-bit MXFP4＋SSD ストリーミング）** の新機能とバグ修正 — 2026-12-28

> **公式無改変 4-bit MXFP4 完全ロスレス · ローカル Gen4 NVMe（`4.59 GiB/s` 実測）＋ ローカル Gen5 NVMe（`10.0 GiB/s` 保守的推定＆専用 `.asch` 同梱） · `Swap = 0 B` · 全変更・バグ修正履歴: [`CHANGELOG.md`](ds41-mxfp4-lossless-gb10/CHANGELOG.md)**

- **Attention→Expert 直結残差ルーター（`'ZR72'`）**：厳密 80/20 ホールドアウト検証で退行ゼロ、残差ジャンプ層で **`L00→L01 +10.2pt R@8`**・**`L14→L15 +18.4pt R@16`**・**`L18→L19 +5.4pt`**、実推論の先読み的中率 **`80.9%`**（`5,344 / 6,604`）。
- **GPU 計算∥Lookahead＋NVMe 先読みの完全並列化（`unit_gpu_v81_synapse_direct_mxfp4.cu`）**＋ **0.1ms ステップ内訳プロファイラ（`[SDV2_STEP_PROF]`）**＋ Gen4（`4.6 GiB/s`）/ Gen5（`10.0 GiB/s`）コンパイル済み `'ASCH'` 同梱。
- **主な V8.1 バグ修正**：`il == 0` 強制 Reap 撤廃（需要駆動非ブロッキング化）、投機検証時 `prefill_bypass_admit` 閾値修正（`tc >= 8 → tc > 20`）、`.asch` による `wrap_pf_k` 上書き修正、`L01 / L15` スキップ解除（`ZR_SKIP_LAYERS=0`）、DS41 専用 `libllama.so` 分離固定（DSpark 受理率 `80.8〜91.0%` 回復）。

| V8.1 `Synapse-Direct`（DS41-552B 無改変 MXFP4, `96.0 GiB`, `Swap = 0 B`） | COLD 6ドメイン | WARM 6ドメイン | WARM E2E | 同一文脈 Peak (`math_2nd` / `ja_jokyu_2nd`) | 生 JSON / `.asch` |
|---|---:|---:|---:|---:|---|
| **ローカル Gen4 NVMe *（GB10 実測 `4.59 GiB/s`）*** | **`10.12 tok/s`** *(dft `84.9%`)* | **`9.91 tok/s`** *(dft `80.8%`)* | **`8.57 tok/s`** *(v1.0比 +36.2%)* | **`25.97`** *(E2E `23.73`)* / **`16.92 tok/s`** | [`v81_gen4_gen5est.json`](ds41-mxfp4-lossless-gb10/benchmarks/ds41_gb10_mxfp4_v81_synapse_direct_gen4_and_gen5est.json) |
| **ローカル Gen5 NVMe *（保守的 `10.0 GiB/s` 推定\*）*** | **`~16.06 tok/s`** | **`~15.72 tok/s`** | **`~13.59 tok/s`** | **`~32.5 tok/s`** | [`gen5_10g.asch`](ds41-mxfp4-lossless-gb10/asch/synapse_direct_v81/automaton_schedule_gen5_10g.asch) |

### 1コマンド・インストール（1× NVIDIA DGX Spark ARM64 `sm_121a` ビルド済み V8.1 パッケージ）
ビルド済みバイナリ＋直結ルーター＋Gen4/Gen5 `.asch` 一式（[`ds41-mxfp4-lossless-gb10-v8.1-synapse-direct-arm64.tar.gz`](https://github.com/lynnlynnz3/KISNnoichigeki/releases/tag/ds41-mxfp4-lossless-gb10-v8.1), `164 MiB`）を自動取得して `/opt/ds41-mxfp4-lossless` へ導入できます：
```bash
./ds41-mxfp4-lossless-gb10/scripts/install_mxfp4_v81_dgx_spark.sh
```

---

<p align="center">
  <img src="ds41-mxfp4-lossless-gb10/docs/asch_v1_technical_poster.png" alt="KISNnoichigeki V8 ASCH v1.1 オートマトン・スケジューラ・コンパイラ 技術ポスター" width="960" />
</p>

---

## KISNnoichigeki V8 の特長

128 GB の単独ワークステーション（**NVIDIA DGX Spark GB10**）で 400B〜600B 級の超巨大 Sparse MoE を動かす際、従来は「単一モデル専用の独自エンジンを書く」か「非可逆な低ビット圧縮で品質を削る」しかありませんでした。**KISNnoichigeki V8** は **公式 4-bit MXFP4 重みを 1 ビットも改変せず (`KL = 0.000`)**、汎用 **`llama.cpp` ドロップイン CUDA エンジン** のまま初回起動時にハードウェア最適スケジューラ（**`'ASCH'` v1.1**）を自動コンパイルします：

1. **初回ロスレス自己プロファイラ ＋ `'ASCH'` v1.1 オートマトン・コンパイラ（`ds41-mxfp4-lossless-gb10/asch/automaton_scheduler_compiler.py`）**:
   - 初回起動時（約 15 秒）に実機の LPDDR5X 帯域（`m = 1..4`）と NVMe/RoCE 帯域を自動計測し、全候補 CUDA カーネルを FP32 厳密参照と照合（**`max_abs_err = 1.49e-08`**）したうえで、`460〜908 B` の超軽量バイナリ・スケジューラ（`'ASCH'`）を自動生成します。
   - **PCIe Gen 4 ×4 NVMe (`4.85 GiB/s`)・Gen 5 ×4 NVMe (`10.5 GiB/s`)・100G/200G RoCEv2 (`9〜20 GiB/s`)** へ自動スケールします。
2. **Blackwell `sm_121a` Pure MXFP4 エンジン（`ds41-mxfp4-lossless-gb10/src/unit_gpu_v8_asch_mxfp4.cu`）**:
   - 非 volatile Blackwell PTX `cvt.rn.f16x2.e2m1x2` 2-ニューロン融合 GEMV（**`152.1 GiB/s`** @ `m=1`, **`max_abs_err = 1.77e-08`**）＋ Dual-Stream `Fused (m=1..2) ∥ TC16 (m>=3)` 同時実行。
   - **ゼロショット全トークン次層ルータ先読み (`'ZR72'`)**：複数トークン投票（`min_votes=2`）・ノンブロッキング回収 `try_reap`・**2-Hop `L → L+2` フォールバック**により先読み的中率 **`87.0%`** を達成。
   - **ステップ差分 `reap_delta_ms` 閉ループ制御 ＋ S3-FIFO 頻度ゲート昇格保護 (`FREQ_GATE_ADMIT=1`)**。
   - 連続層・オフセット層（`LingSante L04..L71`）・インターリーブ層（`NemoChonk 36/92層`）を自動認識（最大 `1024` エキスパート対応）。
3. **Zero-Sudo 100GbE/200GbE RoCEv2 ＋ 80 GiB Tier-2 RAM キャッシュ（`kisn_v8_roce_pack_server.cpp` / `kisn_v8_roce_pack_client.hpp`）**:
   - リモート SSD RAID0 の手前に **インプロセス CLOCK-LRU RAM キャッシュ**（Linux OS ページキャッシュの folio 競合・スラッシングを完全回避）を配置し、生 RDMA **`97.81 Gb/s`** / 4 スレッドコピー込み **`9.02 GiB/s`** を達成。**GB10 ローカル SSD 使用 0 B・`Swap = 0 B`** で 422B〜560B モデルを直接推論できます。

---

## 1. 実機ベンチマーク — 標準 Gen 4 DGX Spark GB10 単機（`4.85 GiB/s` NVMe, `Swap = 0 B`）

すべて **100% 無改変公式 4-bit MXFP4 (`DeepSeek-V4.1-Flash-1214`, `KL = 0.000`)**・標準 1 TB GB10（`PCIe Gen 4 ×4`, 実測 `4.85 GiB/s` = `5.2 GB/s`）での実測値です。

### 1A. 単一ユーザー `B = 1`（`T = 0.0`, 同一文脈チャット vs 6 ドメイン強制切替）

| エンジン版 | 6 ドメイン切替 **COLD** | 6 ドメイン切替 **WARM** (E2E) | 同一文脈 **日本語** | 同一文脈 **英語数学** | Swap | 生ログ JSON |
|---|---:|---:|---:|---:|---:|---|
| `v7.0c` (`'ASCH'` + FP32 `__shfl_sync`) | `9.46 tok/s` | `9.76 tok/s` (`8.43`) | — | **`28.35 tok/s`** (`n_max=5`) | `0 B` | [`v70c`](ds41-mxfp4-lossless-gb10/benchmarks/ds41_gb10_mxfp4_v70c_asch.json) |
| `v7.2b` (Dual-Stream + `'ZR72'` 精度 `87.0%`) | `9.68 tok/s` | `9.93 tok/s` (`8.53`) | `19.09 tok/s` | `25.80 tok/s` | `0 B` | [`v72b`](ds41-mxfp4-lossless-gb10/benchmarks/ds41_gb10_mxfp4_v72b.json) |
| **★ V8 (`v7.3`: 差分 `reap` + S3-FIFO + 2-Hop `'ZR72'`)** | **`10.13 tok/s`** | **`10.18 tok/s`** (**`8.75`**) | **`19.30 tok/s`** *(E2E `18.62`)* | **`25.75 tok/s`** *(E2E `23.42`)* | **`0 B`** | [`v73_break10`](ds41-mxfp4-lossless-gb10/benchmarks/ds41_gb10_mxfp4_v73_break10.json) |

### 1B. 公式 [`knapcio/speedbench`](https://github.com/knapcio/speedbench) `--mode quick`（6 カテゴリ交互 30 問 × 160 tok, エラー 0, `Swap = 0 B`）

| カテゴリ (`n`問) | **KISN V8 (`llama.cpp` + ASCH) — 標準 Gen 4 NVMe (`5.2 GB/s`)** | 参考: `ds41-fast` TP=1 (専用C++) — Gen 5 NVMe (`10.0 GB/s`) | SSD 帯域正規化効率 |
|---|---:|---:|---:|
| **ALL（幾何平均, `n=30`）** | **`8.41 tok/s`** `[8.1, 8.8]` *(中央値 TTFT `156.8 ms`)* | `19.4 tok/s` | **KISN V8 `1.62`** vs `1.94` (**`83.5%`**) |
| Structured / Multilingual / Code | **`9.4` / `8.8` / `8.3 tok/s`** | `21.4` / `18.5` / `19.8 tok/s` | [`speedbench_v73_quick_gb10_gen4.json`](ds41-mxfp4-lossless-gb10/benchmarks/speedbench_v73_quick_gb10_gen4.json) |
| Agentic / LongCtx / Prose | **`8.2` / `8.1` / `8.1 tok/s`** | `19.5` / `18.5` / `19.2 tok/s` | エラー 0・`Swap = 0 B` |

- **並列マルチシーケンス**: `B = 16`: **`19.13 tok/s`**（E2E `9.13`） · `B = 32`: **`26.44〜29.37 tok/s`**（E2E **`16.38`** @ 128t）— [`par16_32`](ds41-mxfp4-lossless-gb10/benchmarks/ds41_gb10_mxfp4_par16_32.json), [`b32_e2e`](ds41-mxfp4-lossless-gb10/benchmarks/ds41_gb10_mxfp4_b32_e2e_opt.json)。

---

## 2. 実機ベンチマーク — 100GbE RoCEv2 ＋ 80 GiB Tier-2 RAM キャッシュ マルチモデル（GB10 ローカル SSD 使用 0 B, `Swap = 0 B`）

リモート SSD RAID0（`2× Lexar NQ790 4TB`）の手前に **80 GiB インプロセス Tier-2 RAM CLOCK-LRU キャッシュ**（`kisn_v8_roce_pack_server` v8.2）を挟み、100% 無改変公式 MXFP4 重みを 100GbE RoCEv2 で GB10 へ直接ストリーミングした実測値です：

| 対象モデル | 測定スコープ | リモートパック | 100GbE RoCEv2 + 80G Tier-2 RAM 実測 | 実効 RoCE 帯域 | 品質・パリティ検証 | 生ログ JSON |
|---|---|---:|---|---:|---|---|
| **DeepSeek-V4.1-Flash (552B)** *(40 MoE `L00..L39`, DSpark)* | **フル E2E `llama-server`** (`T = 0`) | `271 GiB` (`18 MiB/exp`) | **COLD `9.61` / WARM `9.15`** (E2E `7.98`) / **同文脈 `18.91〜26.30 tok/s`** | **`6.32 GiB/s`** | 100% 無劣化 MXFP4・全回答正常 | [`ds41_roce`](ds41-mxfp4-lossless-gb10/benchmarks/ds41_gb10_mxfp4_v8_roce_ramcache.json) |
| **LingSante-3.1-flash (560B)** *(68 MoE `L04..L71`, 純 AR)* | **フル E2E `llama-server`** (`T = 0`, ドラフタ無し) | `341 GiB` (`10 MiB/exp`) | **COLD `2.75`**（最高 `3.32`） / **WARM `2.69`** (E2E `2.54`) / **同文脈 `3.11 tok/s`** | **`4.1〜5.00 GiB/s`** | 100% 無劣化 MXFP4・`'ZR72'` 先読み **`15,015`** 回・日本語医療/数学/コード `11/11` 正常 | [`lingsante_roce`](ds41-mxfp4-lossless-gb10/benchmarks/lingsante_gb10_mxfp4_v8_roce.json) |
| **NemoChonk-Flash (422B-A24B)** *(36 インターリーブ MoE / 92層, top-10)* | **実重み 36 層 MoE コンポーネント実測** *(Spine `+45 ms` 推定は別枠表示)* | `200.8 GiB` (`11.16 MiB/exp`) | **36 層 MoE 実測**: `T=1` 95%ヒット **`67.1 ms`** *(フル推定 `8.92 tok/s`)* / `T=1` WARM 切替 **`194.5 ms`**（COLD `363 ms` 比 **`1.87×`**, Tier-2 RAM ヒット **`70%`**） / `T=4` 内蔵 MTP 95%ヒット **`174.8 ms`** *(推定 `14.56 tok/s`)* / `T=4` WARM **`394.0 ms`** *(推定 `7.29 tok/s`)* | **`4.38〜6.52 GiB/s`** | **Gate-1 `max_abs_err = 8.382e-09`, `cos = 1.000000000`（100% 無劣化）**（実 `L05.E00` `squared_relu`） | [`nemochonk_roce`](ds41-mxfp4-lossless-gb10/benchmarks/nemochonk_gb10_mxfp4_v8_roce.json) |

---

## 3. 全 4 モデル `'ASCH'` v1.1 コンパイル一覧 ＆ アーキテクチャ図

<p align="center">
  <img src="ds41-mxfp4-lossless-gb10/docs/gb10_mxfp4_v70c_block_diagram.png" alt="KISN V8 ブロック図" width="880" /><br/>
  <img src="ds41-mxfp4-lossless-gb10/docs/gb10_mxfp4_improved_timing_chart.png" alt="KISN V8 帯域占有タイミングチャート" width="880" />
</p>

| 対象モデル | MoE 構成 | GB10 Gen 4 (`4.85 GiB/s`) | GB10 Gen 5 (`10.5 GiB/s`) | 200G RoCE (`20 GiB/s`) | `'ASCH'` バイナリ | 起動スクリプト |
|---|---|---|---|---|---|---|
| **DeepSeek-V4.1-Flash (552B)** | 40 MoE (`L00..L39`), 384体, top-8 | `wrap_k=4, zr_k=1, mb=4` | `wrap_k=8, zr_k=2, mb=8` | `wrap_k=12, zr_k=4, mb=8` | `492 B` | [`run_v8_asch_mxfp4.sh`](ds41-mxfp4-lossless-gb10/scripts/run_v8_asch_mxfp4.sh) |
| **LingSante-3.1-flash (560B)** | 68 MoE (`L04..L71`), 512体, top-8 | `wrap_k=4, zr_k=1, lv69=1` | `wrap_k=10, zr_k=2, mb=8` | `wrap_k=12, zr_k=4, mb=8` | `716 B` | [`run_v8_lingsante.sh`](ds41-mxfp4-lossless-gb10/scripts/run_v8_lingsante.sh) |
| **NemoChonk-Flash (422B-A24B)** | 36 インターリーブ MoE / 92層, 512体, top-10 | `wrap_k=4, zr_k=1, mb=4` | `wrap_k=10, zr_k=2, mb=8` | `wrap_k=12, zr_k=4, mb=8` | `460 B` | [`run_v8_nemochonk.sh`](ds41-mxfp4-lossless-gb10/scripts/run_v8_nemochonk.sh) |
| **Kimi-3.1-Pro (2.78T)** | 92 MoE (`L01..L92`), 896体, top-8 | *(Orchestra 136G RAID0: `wrap_k=8, zr_k=3, mb=8, lv69=1`)* | — | — | `908 B` | [`kimi-k31-pro-gb10/`](kimi-k31-pro-gb10/README_JA.md) |

### クイックスタート

```bash
# 1. 実機プロファイルとモデル構成から 'ASCH' バイナリをコンパイル:
python3 ds41-mxfp4-lossless-gb10/asch/automaton_scheduler_compiler.py \
  --hw-profile ds41-mxfp4-lossless-gb10/asch/compiled_examples/hw_profile_gb10_gen5.json \
  --model-profile ds41-mxfp4-lossless-gb10/asch/compiled_examples/ds41_per_layer_allocation.json \
  --cache-gib 94.5 --out-dir /tmp/asch_v8_compiled

# 2. ローカル NVMe で DS41-552B を起動（LLAMA_UNIT_GPU_ROCE_HOST=<ip> 指定でローカル SSD 0 B の RoCEv2 動作）:
MODEL_GGUF=/path/to/DeepSeek-V4.1-Flash-1214-MXFP4-experts-r844-00001-of-00044.gguf \
EXACT_PACK=/path/to/ds41_1214_exact_pack \
H64_STUB=/path/to/ds41_1214_meta_h64_stub \
DSPARK_GGUF=/path/to/dspark-1214-exps-q2k.gguf \
  ./ds41-mxfp4-lossless-gb10/scripts/run_v8_asch_mxfp4.sh

# 3. （任意）80 GiB Tier-2 RAM キャッシュ付き Zero-Sudo 100GbE/200GbE RoCEv2 サーバ:
g++ -O3 -std=c++17 ds41-mxfp4-lossless-gb10/src/kisn_v8_roce_pack_server.cpp -libverbs -lpthread -o kisn_v8_roce_pack_server
./kisn_v8_roce_pack_server --pack-dir /path/to/ds41_1214_exact_pack --host <PEER-IP> --port 19420 --dram-cache-gib 80

# 4. NemoChonk-Flash-422B & NemoChonk-Nano-95B ワンコマンド導入キット（最新 llama.cpp + V8 MXFP4 Latent-MoE CUDA 統合）:
./ds41-mxfp4-lossless-gb10/scripts/install_nemochonk_v8_gb10.sh --install-dir /opt/kisn-v8-nemochonk
```

---

## 4. 旧世代アーカイブ（`legacy/`）

V8 以前の過去資料・旧 `llama.cpp` パッチ（V2〜V6.6）・実験モジュール（`ECC-KTR4`・画像動画/FPGA 試作等）はすべて [`legacy/`](legacy/README.md) へ集約しました（V8.1 / V9 のビルド・実行には不要です）：

- **アーカイブ一覧**: [`legacy/README.md`](legacy/README.md)
- **V8 以前の旧トップページ**: [`legacy/docs/LEGACY_V1_V7_README_JA.md`](legacy/docs/LEGACY_V1_V7_README_JA.md) · [`legacy/docs/LEGACY_V1_V7_README_EN.md`](legacy/docs/LEGACY_V1_V7_README_EN.md)
- **旧サブモジュール**: [`legacy/ds41-trellis-v2/`](legacy/ds41-trellis-v2/README_JA.md)（`ECC-KTR4`） · [`legacy/kisn-visual-ep/`](legacy/kisn-visual-ep/README_JA.md) · [`legacy/kisn-matrix-automaton/`](legacy/kisn-matrix-automaton/README_JA.md) · [測定法・解説](legacy/docs/BENCHMARKS_AND_METHODOLOGY_JA.md) · [論文 PDF v3.3](paper/KISN_ECC_KTR4_Preprint.pdf)

---

## 5. クリーンルーム監査・謝辞・ライセンス

V8 の全ソースコード（`unit_gpu_v8_asch_mxfp4.cu`, `automaton_scheduler_compiler.py`, `kisn_v8_roce_pack_server.cpp`, `kisn_v8_roce_pack_client.hpp`, `bench_nemochonk_v8_roce_gb10.cu`）は **100% クリーンルーム独自実装（MIT ライセンス・外部エンジンからのコード流用ゼロ）** です（`knapcio/ds41-fast` 全 809 ファイルとの自動照合で共通関数名 0 件・独自ロジック一致 0 件）。モデル重みの再配布は一切行いません。

着想元となった公開プロジェクト・先行研究に深く感謝いたします：
- **[`llama.cpp` / `ggml`](https://github.com/ggml-org/llama.cpp)** — 基盤推論エンジン、GGUF、CUDA バックエンド、OpenAI 互換サーバ。
- **[DeepSeek AI (`DeepSeek-V4.1-Flash-1214` / `DSpark`)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**・**Mistral AI (`NemoChonk-Flash-422B-A24B`)**・**LingSante-3.1-flash** — 公式 4-bit MXFP4 重みおよびモデルアーキテクチャ。
- **[`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast) (MIT)**・**[`knapcio/speedbench`](https://github.com/knapcio/speedbench)** — 以下の 3 点の着想元（いずれもゼロから独自実装）：層別不均等ホット枠配分（`CAP_PROFILE=routed`）、実モデル次層ルータによるゼロショット先読み（`DS41_OFFLOAD_ROUTER_PRED` → 全トークン投票＋2-Hop 独自 `'ZR72'`）、低再現率スキップ層（`L0, L1, L15, L16`）。またクロスドメイン標準計測に `speedbench` を使用しました。
- **先行研究**: **AdapMoE** (2024), **MoE-Infinity** (2024), **HOBBIT** (2024) ／ **Pre-gated MoE** (ISCA 2024), **Fate** (2025), **ProMoE** (2024) ／ **S3-FIFO** (Yang et al., SOSP 2023)。

**ライセンス**: MIT License.
