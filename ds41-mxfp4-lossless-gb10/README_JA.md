# KISNnoichigeki V8 — 汎用 `'ASCH'` オートマトン・コンパイラ ＆ 100% ロスレス Pure MXFP4 エンジン (`llama.cpp`)

[🇬🇧 English](README.md) · 📘 **[ASCH 仕様・ガイド](docs/ASCH_SPEC_AND_GUIDE.md)** · 📄 **[コア技術 1枚まとめ](docs/CORE_TECH_ONEPAGER.md)** · 🖼️ **[技術ポスター](docs/asch_v1_technical_poster.png)** · 📊 **[未編集ベンチマーク生ログ](benchmarks/)**

> **公式無改変 4-bit MXFP4 100% ロスレス (`KL = 0.000`) · 汎用 `llama.cpp` パッチ · マルチモデル対応（`DS41-552B` / `LingSante-560B` / `NemoChonk-422B` / `Kimi-2.78T`） · Gen 4 / Gen 5 / 200G RoCE NVMe-oF 自動スケール · `Swap = 0 B`**

<p align="center">
  <img src="docs/asch_v1_technical_poster.png" alt="KISNnoichigeki V8 ASCH v1.1 技術ポスター" width="960" />
</p>

---

## ★ **V8.1 (`Synapse-Direct`)** の新機能とバグ修正 — 2026-12-28

> **公式無改変 4-bit MXFP4 完全ロスレス · ローカル Gen4 NVMe（`4.59 GiB/s` 実測）＋ ローカル Gen5 NVMe（`10.0 GiB/s` 保守的推定＆専用 `.asch` 同梱） · `Swap = 0 B` · 全バグ修正・変更履歴: [`CHANGELOG.md`](CHANGELOG.md)**

<p align="center">
  <img src="docs/synapse_direct_v81_poster_ja.jpg" alt="Synapse-Direct V8.1 技術ポスター (日本語)" width="960" />
</p>

1. **Attention→Expert 直結残差ルーター（`'ZR72'`, `scripts/train_synapse_direct_routers.py`）**：厳密 80/20 時系列ホールドアウト検証で全 39 遷移退行ゼロ、残差ジャンプ層で **`L00→L01 +10.2pt R@8`**・**`L14→L15 +13.7pt R@8 / +18.4pt R@16`**・**`L18→L19 +5.4pt`** を達成し、実推論の先読み的中率 **`80.9%`（`5,344 / 6,604`）** を記録。
2. **GPU 計算∥Lookahead＋NVMe 先読みの完全並列オーバーラップ（`src/unit_gpu_v81_synapse_direct_mxfp4.cu`）**：融合 MXFP4（`m=1..2`）と Blackwell FP4 Tensor Core（`m≥3`）のヒット計算を **先に GPU へ投入**し、その裏で `'ZR72'` 予測と `io_uring O_DIRECT` 先読みを並行実行。
3. **0.1 ms ステップ内訳プロファイラ（`[SDV2_STEP_PROF]`）＋ Gen4 / Gen5（`10.0 GiB/s`）両対応 `'ASCH'` スケジュール（`asch/synapse_direct_v81/`）**：
   - Gen4 実測（`4.59 GiB/s`, 403 ステップ）：全体時間の **`68.34%`** が NVMe `io_ms`（GPU 固定時間 `31.66%`。`tc=6` は `446.8 ms = GPU 103.3 ms + IO 343.5 ms`）。
   - Gen5 NVMe 保守的持続帯域 **`10.0 GiB/s`**（`io_ms` のみスケーリング、GPU 時間は完全固定）：全体 **`1.59×`**（`tc=6`: `446.8 ms → 261.1 ms`, **`1.71×`**）。
4. **主な V8.1 バグ修正**（詳細: [`CHANGELOG.md`](CHANGELOG.md)）：
   - **需要駆動の非ブロッキング Reap**：`il == 0` 無条件同期待ちを撤廃（`tail_sync = 0.0 ms`, `reap = 1.3〜5.2 ms/step`）。
   - **投機検証時の `prefill_bypass_admit` 閾値修正（`tc >= 8 → tc > 20`）**：`tc = 2..16` でのキャッシュ昇格バイパスを解消。
   - **`.asch` による `LLAMA_UNIT_GPU_GAP_PREFETCH_K` 上書き修正**：明示的な環境変数指定を優先。
   - **残差ジャンプ層 `L01 / L15` のスキップ解除（`LLAMA_UNIT_GPU_ZR_SKIP_LAYERS=0`）**：旧 v7.2 既定スキップを解除し最大利得層を解放。
   - **DS41 専用 `libllama.so` の分離固定**：他モデル用ビルド混入による DSpark 受理率低下（`46〜69%` → `80.8〜84.9%`, `code_py 91.0%`）を防止。

| V8.1 `Synapse-Direct`（無改変 Pure MXFP4, `96.0 GiB`, `Swap = 0 B`） | COLD 6ドメイン | WARM 6ドメイン | WARM E2E | 同一文脈 `math_2nd` | 同一文脈 `ja_jokyu_2nd` | 生 JSON / スケジュール |
|---|---:|---:|---:|---:|---:|---|
| **ローカル Gen4 NVMe *（GB10 実測 `4.59 GiB/s`）*** | **`10.12 tok/s`** *(dft `84.9%`)* | **`9.91 tok/s`** *(dft `80.8%`)* | **`8.57 tok/s`** *(v1.0比 +36.2%)* | **`25.97 tok/s`** *(E2E `23.73`)* | **`16.92 tok/s`** *(E2E `16.40`)* | [`ds41_gb10_mxfp4_v81_synapse_direct_gen4_and_gen5est.json`](benchmarks/ds41_gb10_mxfp4_v81_synapse_direct_gen4_and_gen5est.json) |
| **ローカル Gen5 NVMe *（保守的 `10.0 GiB/s` 推定\*）*** | **`~16.06 tok/s`** | **`~15.72 tok/s`** | **`~13.59 tok/s`** | **`~32.5 tok/s`** | — | [`automaton_schedule_gen5_10g.asch`](asch/synapse_direct_v81/automaton_schedule_gen5_10g.asch) |

### 1コマンド・インストール（1× NVIDIA DGX Spark ARM64 `sm_121a` ビルド済み V8.1 パッケージ）
ビルド済みバイナリ＋直結ルーター＋Gen4/Gen5 `.asch` 一式（[`ds41-mxfp4-lossless-gb10-v8.1-synapse-direct-arm64.tar.gz`](https://github.com/lynnlynnz3/KISNnoichigeki/releases/tag/ds41-mxfp4-lossless-gb10-v8.1), `164 MiB`）を自動取得して `/opt/ds41-mxfp4-lossless` へ導入できます：
```bash
./scripts/install_mxfp4_v81_dgx_spark.sh
```

---

## KISNnoichigeki V8 (`v8.0-asch-mxfp4`) の主な進化点

1. **初回ロスレス・セルフプロファイラ ＋ `'ASCH'` v1.1 オートマトン・スケジューラコンパイラ (`asch/automaton_scheduler_compiler.py`)**:
   - 初回起動時（約 15 秒）に実機の GPU 帯域（`m=1..4`）と NVMe 帯域を自動計測し、FP32 スカラー厳密参照との一致確認（**`max_abs_err = 1.49e-08`**）を通過したカーネルのみ採用。**`460〜908 B`** の固定長 `'ASCH'` バイナリへコンパイルし、ランタイムから O(1) でゼロオーバーヘッド起動します。
   - **ストレージ帯域に応じた自動スケーリング（Gen 4 / Gen 5 / 200G RoCE NVMe-oF）**:
     - **PCIe Gen 4 ×4 (`~4.85 GiB/s`, `3.62 ms/exp`)**: `wrap_pf_k=4`, `zr_k=1`, `miss_batch=4`
     - **PCIe Gen 5 ×4 (`~10.5 GiB/s`, `1.67 ms/exp`)**: `wrap_pf_k=8..10`, `zr_k=2`, `miss_batch=8`
     - **200G RoCE NVMe-oF RAM プール (`~20 GiB/s`, `0.88 ms/exp`)**: `wrap_pf_k=12`, `zr_k=4`, `miss_batch=8`
2. **V8 100% ロスレス Blackwell `sm_121a` CUDA エンジン (`src/unit_gpu_v8_asch_mxfp4.cu`)**:
   - **非 volatile Blackwell PTX `cvt.rn.f16x2.e2m1x2` 2-ニューロン融合カーネル**（`m=1: 152.1 GiB/s`, `m=2: 142.4 GiB/s`, `max_abs_err = 1.77e-08`）＋ **2 ストリーム `Fused (m=1..2) ∥ TC16 (m>=3)` 並列実行**。
   - **ゼロショット全トークン次層ルータ先読み (`'ZR72'`)**：複数トークン投票フィルタ（`min_votes=2`）・層幅 1:1 整合（Gen 4 は `k=1`、Gen 5 は `k=2`）・非ブロッキング回収・**2-Hop `L→L+2` フォールバック**（隠蔽窓 `7.4 ms`）により **先読み精度 `87.0%` (`3,666 / 4,216`)** を達成。
   - **ステップ差分 `reap_delta_ms` 閉ループ制御 ＋ S3-FIFO 頻度ゲート昇格 (`FREQ_GATE_ADMIT=1`)** でワンヒット通過体によるキャッシュ汚染を防止。
3. **マルチモデル標準対応（`DS41-552B` / `LingSante-560B` / `NemoChonk-422B` / `Kimi-2.78T`）**:
   - 最大 1,024 エキスパート (`kMaxExpertsSupported=1024`)、先頭 Dense 層スキップ（LingSante `L04..L71`）、非連続インターリーブ MoE 層自動探索（`find_next_valid_moe_layer` — NemoChonk の 56 非 MoE 層 [40 GDP + 12 DSA + 4 Dense] を跨いで次 MoE 層を自動先読み）、`LLAMA_UNIT_GPU_ZR_SKIP_LAYERS` によるモデル別スキップ層指定を実装・NVCC 13.0 コンパイル検証済み。
   - 全 4 モデル × Gen 4 / Gen 5 / 200G RoCE / Orchestra RAID0 の **13 本のコンパイル済み `'ASCH'` スケジュール** を同梱（[`v8_matrix_summary.json`](asch/compiled_examples/v8_matrix_summary.json)）。
4. **2台目インストール不要の 200G RoCE NVMe-oF ヘルパー (`scripts/setup_roce_nvmeof_pool.sh`)**:
   - 2台目の DGX Spark や Linux サーバの余剰 RAM (`brd`)／NVMe を Linux 標準 `nvmet-rdma` で公開するだけで、1台目の `'ASCH'` + `io_uring O_DIRECT` がコード無改造のまま **`~20 GB/s` 仮想 SSD** として爆走します。

---

## 実測ベンチマーク（1× NVIDIA DGX Spark GB10 / 標準 PCIe Gen 4 ×4 NVMe `4.85 GiB/s` = `5.2 GB/s` / `Swap = 0 B`）

すべて **公式無改変 4-bit MXFP4（`KL = 0.000`・完全ロスレス）**、内蔵 **1 TB Gen 4 SSD (`ESL01TBTLCZ-27J2-TYN`, `16.0 GT/s x4`)** 単体での実測です。

### 1. 単一ユーザー `B = 1` 進化比較（6ドメイン強制切替 vs 同一文脈チャット、`T = 0.0`）

| 世代 | 6ドメイン切替 **COLD** | 6ドメイン切替 **WARM** (E2E) | 同一文脈 **日本語** (`ja_jokyu_2nd`) | 同一文脈 **英語数学** (`math_2nd`) | Swap | 生ログ |
|---|---:|---:|---:|---:|---:|---|
| `v6.6` (旧 V1.0) | `9.59` *(4問)* | `9.84` *(4問)* | — | — | `0 B` | [`benchmarks/`](benchmarks/) |
| `v7.0c` (`'ASCH'` + FP32 `__shfl_sync` `151 GiB/s`) | `9.46 tok/s` | `9.76 tok/s` (`8.43`) | — | **`28.35 tok/s`** (`181.3 ms/step`, `n_max=5`) | `0 B` | [`ds41_gb10_mxfp4_v70c_asch.json`](benchmarks/ds41_gb10_mxfp4_v70c_asch.json) |
| `v7.2b` (Dual-Stream + `'ZR72'` `k=1` 精度 `87.0%`) | `9.68 tok/s` | `9.93 tok/s` (`8.53`) | `19.09 tok/s` | `25.80 tok/s` | `0 B` | [`ds41_gb10_mxfp4_v72b.json`](benchmarks/ds41_gb10_mxfp4_v72b.json) |
| **★ V8 (`v7.3`: ステップ差分 `reap` + S3-FIFO + 2-Hop `'ZR72'`)** | **`10.13 tok/s`** | **`10.18 tok/s`** (**`8.75`**) | **`19.30 tok/s`** *(E2E `18.62`)* | **`25.75 tok/s`** *(E2E `23.42`)* | **`0 B`** | [`ds41_gb10_mxfp4_v73_break10.json`](benchmarks/ds41_gb10_mxfp4_v73_break10.json) |

### 2. 公式 [`knapcio/speedbench`](https://github.com/knapcio/speedbench) `--mode quick`（6カテゴリ交互 30問 × 160 tok, `T = 0`, エラー 0, `Swap = 0 B`）

`speedbench --mode quick` は毎問カテゴリを切り替える（`agentic → longctx → multilingual → prose → structured → code`）ため、キャッシュミス時のデコード速度は **NVMe 読込帯域にほぼ正比例** します：

| カテゴリ (`n`問) | **KISN V8 (`llama.cpp` + ASCH) — 標準 Gen 4 NVMe (`5.2 GB/s`)** | 参考: `ds41-fast` TP=1 (専用C++) — Gen 5 NVMe (`10.0 GB/s`) | SSD 帯域正規化効率 (`tok/s` / `GB/s`) |
|---|---:|---:|---:|
| **ALL (幾何平均, `n=30`)** | **`8.41 tok/s`** `[8.1, 8.8]` *(中央値 TTFT `156.8 ms`)* | `19.4 tok/s` | **KISN V8: `1.62`** vs `ds41-fast: 1.94` (**`83.5%`**) |
| Structured (`n=4`) | **`9.4 tok/s`** *(最高 `10.6`)* | `21.4 tok/s` | — |
| Multilingual (`n=4`) | **`8.8 tok/s`** *(最高 `9.5`)* | `18.5 tok/s` | — |
| Code (`n=6`) | **`8.3 tok/s`** *(最高 `9.8`)* | `19.8 tok/s` | — |
| Agentic (`n=4`) | **`8.2 tok/s`** *(最高 `9.3`)* | `19.5 tok/s` | — |
| Long context (`n=4`) | **`8.1 tok/s`** *(最高 `9.8`)* | `18.5 tok/s` | — |
| Prose (`n=8`) | **`8.1 tok/s`** *(最高 `9.0`)* | `19.2 tok/s` | — |

未編集 `speedbench` 生ログ: [`benchmarks/speedbench_v73_quick_gb10_gen4.json`](benchmarks/speedbench_v73_quick_gb10_gen4.json)。
> **物理ボトルネックの要点**：
> - **キャッシュヒット主体（同一文脈の通常会話）**: LPDDR5X ＋ CUDA カーネル律速 → Gen 4 環境でも **`19.3〜28.4 tok/s`** を達成。
> - **キャッシュミス主体（毎問ドメイン切替 `speedbench`）**: NVMe 帯域律速（Gen 4 は `3.62 ms/exp`、Gen 5 は `1.67 ms/exp`、200G RoCE NVMe-oF は `0.88 ms/exp`）。Gen 5 搭載 Spark や 200G RoCE 構成では `'ASCH'` v1.1 が自動的に `zr_k=2..4 / wrap_pf_k=8..12 / miss_batch=8` を解放します。

### 3. Zero-Sudo 100GbE RoCEv2 ＋ 80 GiB Tier-2 RAM キャッシュ マルチモデル実測（GB10 ローカル SSD 使用 0 B, `Swap = 0 B`）

リモート SSD RAID0（`2× Lexar NQ790 4TB`）の手前に **80 GiB インプロセス Tier-2 RAM CLOCK-LRU キャッシュ**（`src/kisn_v8_roce_pack_server.cpp` v8.2 + `src/kisn_v8_roce_pack_client.hpp`、生 RDMA `97.81 Gb/s` / 4 スレッドコピー込み `9.02 GiB/s` 検証済み）を挟み、100% 無改変公式 MXFP4 重みを **100GbE RoCEv2** 経由で GB10 へ直接ストリーミングした実測結果です（GB10 ローカル SSD 使用 **0 B**・`Swap = 0 B`）：

| 対象モデル | 測定スコープ | リモート RAID0 上のパック | 100GbE RoCEv2 + 80G Tier-2 RAM 実測 | 実効 RoCE 帯域 | 品質・パリティ検証 | 生ログ JSON |
|---|---|---:|---|---:|---|---|
| **DeepSeek-V4.1-Flash (552B)** *(40 MoE `L00..L39`, DSpark)* | **フル E2E `llama-server`** (`T = 0`) | `271 GiB` (`18 MiB/exp`) | **COLD `9.61` / WARM `9.15`** (E2E `7.98`) / **同文脈 `18.91〜26.30 tok/s`** | **`6.32 GiB/s`** | 100% 無劣化 MXFP4・全回答正常 *(※QLC RAID0 の GC 発火時のみ単発遅延あり)* | [`ds41_gb10_mxfp4_v8_roce_ramcache.json`](benchmarks/ds41_gb10_mxfp4_v8_roce_ramcache.json) |
| **LingSante-3.1-flash (560B)** *(68 MoE `L04..L71`, 純 AR)* | **フル E2E `llama-server`** (`T = 0`, ドラフタ無し) | `341 GiB` (`10 MiB/exp`) | **COLD `2.75`（最高 `3.32`） / WARM `2.69`** (E2E `2.54`) / **同文脈 `3.11 tok/s`** | **`4.1〜5.00 GiB/s`** | 100% 無劣化 MXFP4・`'ZR72'` 先読み **`15,015`** 回・日本語医療/数学/コード `11/11` 正常 | [`lingsante_gb10_mxfp4_v8_roce.json`](benchmarks/lingsante_gb10_mxfp4_v8_roce.json) |
| **NemoChonk-Flash (422B-A24B)** *(36 インターリーブ MoE / 92層, top-10)* | **実重み 36 層 MoE コンポーネント実測** *(Spine `+45 ms` 推定は別枠表示)* | `200.8 GiB` (`11.16 MiB/exp`) | **36 層 MoE 実測**: `T=1` 95%ヒット **`67.1 ms`** *(フル推定 `8.92 tok/s`)* / `T=1` WARM 切替 **`194.5 ms`**（COLD `363 ms` 比 **`1.87×`**・Tier-2 RAM ヒット **`70%`**） / `T=4` 内蔵 MTP 95%ヒット **`174.8 ms`** *(フル推定 `14.56 tok/s`)* / `T=4` WARM **`394.0 ms`** *(推定 `7.29 tok/s`)* | **`4.38〜6.52 GiB/s`** | **Gate-1 `max_abs_err = 8.382e-09`, `cos = 1.000000000`（100% 無劣化）**（実 `L05.E00` `squared_relu`） | [`nemochonk_gb10_mxfp4_v8_roce.json`](benchmarks/nemochonk_gb10_mxfp4_v8_roce.json) |

---

## アーキテクチャ図 ＆ 帯域占有タイミングチャート

<p align="center">
  <img src="docs/gb10_mxfp4_v70c_block_diagram.png" alt="KISN V8 ブロック図" width="900" /><br/>
  <img src="docs/gb10_mxfp4_improved_timing_chart.png" alt="帯域占有タイミングチャート改善比較" width="900" />
</p>

---

## 全 4 対象モデル × ストレージ階層 `'ASCH'` v1.1 コンパイル一覧

| 対象モデル | MoE 構成 | GB10 Gen 4 (`4.85 GiB/s`) | GB10 Gen 5 (`10.5 GiB/s`) | 200G RoCE (`20 GiB/s`) | バイナリ | 起動スクリプト |
|---|---|---|---|---|---|---|
| **DeepSeek-V4.1-Flash-1214 (552B)** | 40 MoE (`L00..L39`), 384体, top-8 | `wrap_k=4, zr_k=1, mb=4` | `wrap_k=8, zr_k=2, mb=8` | `wrap_k=12, zr_k=4, mb=8` | `492 B` | [`run_v8_asch_mxfp4.sh`](scripts/run_v8_asch_mxfp4.sh) |
| **LingSante-3.1-flash (560B)** | 68 MoE (`L04..L71`), 512体, top-8 | `wrap_k=4, zr_k=1, lv69=1` | `wrap_k=10, zr_k=2, mb=8` | `wrap_k=12, zr_k=4, mb=8` | `716 B` | [`run_v8_lingsante.sh`](scripts/run_v8_lingsante.sh) |
| **NemoChonk-Flash (422B-A24B)** | 36 インターリーブ MoE / 92層, 512体, top-10 | `wrap_k=4, zr_k=1, mb=4` | `wrap_k=10, zr_k=2, mb=8` | `wrap_k=12, zr_k=4, mb=8` | `460 B` | [`install_nemochonk_v8_gb10.sh`](scripts/install_nemochonk_v8_gb10.sh) |
| **Kimi-3.1-Pro (2.78T)** | 92 MoE (`L01..L92`), 896体, top-8 | *(Orchestra 136G RAID0: `wrap_k=8, zr_k=3, mb=8, lv69=1`)* | — | — | `908 B` | [`kimi-k31-pro-gb10/`](../kimi-k31-pro-gb10/) |

---

## 必要なモデルファイルと入手・生成方法（`MODEL_GGUF` / `EXACT_PACK` / `H64_STUB`）

| 環境変数 | 内容 | 入手・生成方法 |
|---|---|---|
| `MODEL_GGUF` | `DeepSeek-V4.1-Flash-1214` MXFP4 GGUF の先頭シャード（`*-00001-of-00044.gguf` 等。Attention / Router / Shared Expert / Engram 読込用） | Hugging Face 公式 [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) から公式モデルを取得し、`llama.cpp` 互換の MXFP4 GGUF シャード群を用意します。 |
| `EXACT_PACK` | `hot-00.bin..hot-39.bin`（`271 GiB`、無改変 4-bit MXFP4 Expert の 8 KiB 整列パック、`KL = 0.000`） | 同梱の [`scripts/build_ds41_exact_pack.sh`](scripts/build_ds41_exact_pack.sh)（[`src/gguf_to_ds41_exact_pack.cpp`](src/gguf_to_ds41_exact_pack.cpp)）で上記 GGUF ディレクトリから生成します:<br>`/opt/ds41-mxfp4-lossless/scripts/build_ds41_exact_pack.sh /path/to/ds41_mxfp4_gguf_dir /path/to/ds41_1214_exact_pack 16` |
| `H64_STUB` | `ds41_h64vq_L00.bin..L39.bin`（合計 `532 KiB`、V8/V8.1 Pure MXFP4 用の重みなし形状メタデータヘッダ） | **パッケージ標準同梱＆自動生成対応**（既定パス `/opt/ds41-mxfp4-lossless/models/ds41_1214_meta_h64_stub`、[`scripts/gen_h64_meta_stub.py`](scripts/gen_h64_meta_stub.py)）。未指定でもランチャーが自動で参照・生成します。 |

---

## 謝辞・先行研究・クリーンルーム監査（Credits & Clean-Room Audit）

本パッケージのコード（`src/unit_gpu_v8_asch_mxfp4.cu`, `asch/automaton_scheduler_compiler.py`, スクリプト群）はすべて **100% クリーンルーム独自実装（MIT ライセンス・他プロジェクトからのコード流用ゼロ）** です。`knapcio/ds41-fast` の全 809 ソースファイルとの自動照合により、**共通関数名 0 件・独自ロジックの連続 3 行一致 0 件**（一致は標準 ARM64 `dmb osh` バリア慣用句のみ）を確認済みです。

着想元となった公開プロジェクト・先行研究を以下に明記します：
- **[`llama.cpp` / `ggml`](https://github.com/ggml-org/llama.cpp)**: 基盤推論エンジン、GGUF、CUDA バックエンド、OpenAI 互換サーバ。
- **[DeepSeek AI (`DeepSeek-V4.1-Flash-1214` / `DSpark`)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**: 公式 4-bit MXFP4 重みおよび DFlash ドラフタ。
- **[`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast) (MIT License)**・**[`knapcio/speedbench`](https://github.com/knapcio/speedbench)**: 以下の 3 点の設計知見から着想を得ています（いずれもゼロから独自実装）：(1) 層別不均等ホット枠配分 (`CAP_PROFILE=routed`)、(2) 実モデル次層ルータによるゼロショット先読み (`DS41_OFFLOAD_ROUTER_PRED` → 全トークン投票 `min_votes=2`・2-Hop `L→L+2` を備えた独自 `'ZR72'`)、(3) 低再現率スキップ層（`L0, L1, L15, L16`）の分析。また単一ストリーム実測に `speedbench` を使用しました。
- **先行研究**: **AdapMoE** (2024), **MoE-Infinity** (2024), **HOBBIT** (2024)（層別不均等キャッシュ）／ **Pre-gated MoE** (ISCA 2024), **Fate** (2025), **ProMoE** (2024)（次層ルータ先読み）／ **S3-FIFO** (Yang et al., SOSP 2023)（頻度ゲート昇格保護）。

ライセンス: [MIT](LICENSE) · 英語版: [README.md](README.md)
