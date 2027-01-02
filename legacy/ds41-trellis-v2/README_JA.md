# ds41-trellis-v2（`KTR4` / `KTR3`）— DeepSeek-V4.1-Flash (552B)

[🇬🇧 English](README.md) · ← [日本語トップガイド](../../README_JA.md) · 📘 [なぜ動くか・ECC精度回復 図解](../docs/HOW_IT_FITS_AND_RUNS_JA.md) · 📊 [速度・精度の測定法と結果](../docs/BENCHMARKS_AND_METHODOLOGY_JA.md) · [`kimi-k31-pro-gb10` (Kimi 2.78T)](../../kimi-k31-pro-gb10/README_JA.md)

**`DeepSeek-V4.1-Flash-1214`**（総パラメータ `552B`、40 MoE 層 × 384 体、活性 `top_k = 6` + 共有 1 体）を、実効 ~1.5〜2.2 bit・ファストパス SSD 読込ゼロで常駐動作させ、さらに Type-II HARQ 軟判定による **選択的 4-bit MXFP4 再検証（`ECC-KTR4`）** で精度を回復するための MIT オープンソース CUDA カーネル・`llama.cpp` 統合・決定論的エンコーダ・導入スクリプト・未編集ベンチマークログ一式です。

---

## 1. ひと目でわかる実測速度と精度（`T = 0`、`Swap = 0 B`）

| ハードウェア | モード | デコード速度 (`tok/s`) | 精度・品質（公式 4-bit MXFP4 比） | 生ログ |
|---|---|---:|---|---|
| **単体 `1× DGX Spark`** (`128 GB` UMA・内蔵 NVMe) | **`KTR4` Pure AR** *(通常チャット推奨・Zero-SSD KTR3 ＋ 選択的 4-bit MXFP4)* | **日本語 `16.4〜17.5`** / Rust `17.24` / 数学 `16.2〜18.7`<br/>*(※エラー誘発5問込み8問平均 `15.64`)* | **`probes48` `47/48` (`97.9%`)**・**改悪 `0/38 (0.0%)`**・Mean KL **`0.0178` (`17.3×` 改善)**・WikiText-2 PPL **`4.49`** (`-27.1%`)・GSM8K `19/20`（数学 `20/20`）・LCB **`6/6`**・AIME24 **`4/5`**・既知誤答 **`5/5` 修復** | [`bench_ktr4_ar`](benchmarks/bench_ktr4_lowbit_ar_nvme_v3_fullpre.json) · [`4arm`](benchmarks/ktr4_4arm_ablation_summary.json) |
| **単体 `1× DGX Spark`** (`128 GB` UMA・内蔵 NVMe) | **`KTR4` All-in-One** *(`DSpark Q8_0` ＋ `BF16 Vision` 同居)* | **Vision JSON `35.93`** / 数列 **`29.10`** / 長文 **`25.76`** / Code `16.50`<br/>*(※日本語自由文のみ `11.5〜14.0`)* | 再検証率 `5.6%` (`173.4 ms`、命中 `37.3%`)・Vision OCR / Chart JSON 完全一致 | [`bench8_ktr4`](benchmarks/bench8_ktr4_dspark_vision_v31_nvme_gb10.json) |
| **単体 `1× DGX Spark`** (`128 GB` UMA・内蔵 NVMe) | **`KTR3` Pure AR** *(100% Zero-SSD ベースライン・`97.44 GiB`)* | **日本語 `19.7〜20.3`** *(全体平均 **`19.95`**)* | `probes48` `38/48` (`79.2%`)・Top-5 `47/48`・Mean KL `0.3097`・PPL `6.16` | [`bench6_ktr3`](benchmarks/bench6_ktr3_mit_97g_zerossd_gb10.json) |
| **単体 `1× DGX Spark`** (`128 GB` UMA) | **`KTR3` All-in-One** *(`DSpark Q8_0` ＋ `BF16 Vision` 同居)* | **Vision JSON `38.03`** / 数列 **`36.69`** / Code **`32.78`**<br/>*(※日本語自由文のみ `13.8〜16.8`)* | Prefill `62.0〜105.9 tok/s`・Vision OCR / Chart JSON 完全一致 | [`bench8_ktr3_gb10`](benchmarks/bench8_ktr3_dspark_vision_grouped_gb10.json) |
| **単独 PC `6× V100 16GB + 2× RTX 3090`** (`144 GiB` VRAM) | **`KTR3` All-in-One** *(100% Zero-SSD EP `106.97 GiB` ＋ `DSpark` ＋ Vision)* | **Vision JSON `67.44`** / 数列 **`56.11`** / Code **`52.60`** / **日英会話 `29.7〜30.4`** | Prefill **`197.4〜218.2 tok/s`**・MoE SSD 読込 **`0.000 GB`**・Vision OCR / JSON 正答 | [`bench8_ktr3_orch`](benchmarks/bench8_ktr3_dspark_vision_grouped_orch_8gpu.json) |

> **なぜ `1× DGX Spark` の All-in-One だけ日本語が `11.5〜14.0` / `13.8〜16.8 tok/s` になるのか？**  
> `128 GB` UMA に `DSpark Q8_0 (7.43 GiB)`＋`BF16 Vision (0.91 GiB)` を同時常駐させると、MoE 常駐枠が `97.44 GiB`（100% Zero-SSD）から `88.5 GiB` へ削られ、日本語自由文で約 `9 GiB` のコールド層 NVMe 読込が発生するためです。通常の日本語対話では **Pure AR**（`KTR4` `16.4〜17.5 tok/s` / `KTR3` `19.95 tok/s`、`0.000 GB` SSD）を推奨します。`144 GiB` VRAM の単独 PC では全部入りでも `100% Zero-SSD` のまま日本語 `29.7〜30.4 tok/s`・Code/Vision `52.6〜67.4 tok/s` を維持します。

---

## 2. `KTR4`（ECC-KTR4）と `KTR3` の仕組み

![ECC-KTR4 の仕組み：通信理論 Type-II HARQ による MoE 動的誤り訂正](../docs/kisnnoichigeki_ecc_ktr4_harq_ja.jpg)

1. **`KTR3` ファストパス（`97.44 GiB` UMA / `106.97 GiB` EP、MoE SSD 読込 `0.000 GB`）**：全 384 体のルーティング先エキスパートと全 9 ニューロンブロックを枝刈りゼロで統一 `v=2` Bitshift Trellis（`L=10`, `G=256`, Warp-SOA + FWHT 回転）へ格納し、ブロック単位で `1.00b〜3.00b` の非均等ビット配分を行います。
2. **Type-II HARQ マージンロック（非 I/O 負荷 `< 1%`、`LLAMA_KTR4_ECC=1`）**：`< 0.5 µs` の 1-warp GPU カーネルがルータ重み付き低ビット被曝度 `E_low(t)` を監視。マージン僅差・2-gram 反転履歴（実証反転率による自動冷却付き）・`dspark_high_conf_disagree` に該当する `5〜8%` のトークンだけ 1 トークン KV ロールバックして公式 **4-bit MXFP4**（`4.5 MiB` `O_DIRECT + io_uring` `5.4〜6.6 GB/s`）で外科的に再検証します。
3. **選択昇格モード（`full` / `lowbit`）**：高速プロファイル `exact_mode=lowbit`（`exact_max_bits=1.20, min_router_share=0.16`）では、低ビットかつ寄与の大きいエキスパートだけ 100% MXFP4 へ復元し、既に高ビット（`>= 1.20b`）な体は `KTR3` のまま維持します。`KTR4 v3.2` では Bug #5 多段 KV ロールバック、`EXACT_PREFILL_CAP=256`、動的 `update_policy()`、`Ktr4AdapterCallback` を搭載しています。

---

## 3. 4 群アブレーションと標準精度ベンチマーク（`1× DGX Spark`, `Swap = 0 B`）

![KTR4 実機実証：4群アブレーションと Spine T=1 Fast-GEMV 最適化](../docs/kisnnoichigeki_ablation_and_fastgemv_ja.jpg)

### 3-1. Exact Prefill × Decode 選択検証（`probes48` vs 公式 4-bit MXFP4）

| 実験群 | Exact Prefill | Decode 選択検証 | `probes48` Top-1 | `probes48` Top-5 | Mean KL (`nats`) | 改悪率 | デコード速度 | 既知 5 問修復 | 生ログ |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **Arm A (`KTR3`)** | OFF | OFF | `38/48` (`79.2%`) | `47/48` (`97.9%`) | `0.3087` | `0/38` | `19.67 tok/s` | `3/5` | [`armA`](benchmarks/probes48_ktr3_ar_armA_off_off.json) |
| **Arm B (Prefill のみ)** | **ON** | OFF | **`45/48` (`93.8%`)** | **`48/48` (`100%`)** | **`0.0272`** (`11.3×` 改善) | `1/38` (`code_01`) | **`19.06 tok/s`** | `4/5` | [`armB`](benchmarks/probes48_ktr4_lowbit_ar_armB_prefill_only.json) |
| **Arm C (Decode のみ)** | OFF | **ON** | `39/48` (`81.2%`) | `47/48` (`97.9%`) | `0.2841` | `0/38` | `14.60 tok/s` | `2/5` | [`armC`](benchmarks/probes48_ktr4_lowbit_ar_armC_decode_only.json) |
| **Arm D (フル `KTR4`)** | **ON** | **ON** | **`47/48` (`97.9%`)** | **`48/48` (`100%`)** | **`0.0178`** (**`17.3×` 改善**) | **`0/38` (`0.0%`)** | **`15.22 tok/s`** | **`5/5`** | [`summary`](benchmarks/ktr4_4arm_ablation_summary.json) · [`armD`](benchmarks/probes48_ktr4_lowbit_ar_armD_both_on.json) |

### 3-2. 標準ベンチマークと 1 トークン AR WikiText-2 PPL

| ベンチマーク | `KTR3` 単体 | **`KTR4` v3.1 (`cap=128`)** | **`KTR4` v3.2 (`cap=256`)** | 備考・生ログ |
|---|---|---|---|---|
| **GSM8K** (`20q`, `seed=42`) | — | **`19/20`** 自動採点（**数学的正答 `20/20`**、`14.3〜17.2 tok/s`） | *(同)* | `#1` は OpenAI `test.jsonl` 既知誤植（`2280→2180`）; [`std_eval`](benchmarks/ktr4_v31_std_eval_results.json) |
| **LiveCodeBench** (`6q`, 公開 I/O 実行) | — | `5/6` (`max=4096`) | **`6/6` (`100%`)** (`#4` `6,571 tok` で PASS) | 完走出力 100% 正答; [`v32_diag`](benchmarks/ktr4_v32_aime_lcb_diag.json) |
| **AIME 2024** (`5q`) | — | `3/5` (`#1, #3, #5`) | **`4/5`** (`#2=113` `4,028 tok` PASS, `13.49 tok/s`) | `#4` は `12,288` 上限到達（ループ 0）; 完走 30 問中誤答ゼロ |
| **WikiText-2 PPL** (`32×512`, `-b 1 -ub 1`) | `6.1610` ([log](benchmarks/ktr3_97g_wikitext2_ppl_64x512.log)) | — | **`4.4938 ± 0.1124`** (**`-27.1%`**) | Exact Prefill OFF での純粋デコード側回復; [`log`](benchmarks/ppl_ktr4_lowbit_wikitext2_32x512.log) |
| **WikiText-2 PPL** (Naktong `5×512`) | `13.7658` ([log](benchmarks/ppl_diag_slice125k.log)) | — | **`9.5439 ± 0.6732`** (**`-30.7%`**) | 最難関スライスでの純粋デコード回復; [`log`](benchmarks/ppl_ktr4_lowbit_slice125k_5x512.log) |

---

## 4. かんたん導入・起動手順

### 1. 単体 `1× NVIDIA DGX Spark` (`128 GB` UMA, `sm_121a`)
```bash
# ビルド＆12/12 KTR4 + 6/6 Auto-Bypass + GB10 GPU Gate-1 検証:
./install_ktr4_dgx_spark.sh --llama-src /path/to/llama-src

# OpenAI 互換サーバ起動（内蔵 NVMe 4-bit オーバーレイ、Swap = 0 B）:
LLAMA_KTR4_ECC=1 \
SERVER_BIN=./build-ktr4-gb10/llama/bin/llama-server \
LIB_DIR=./build-ktr4-gb10/llama/bin \
MODEL_GGUF=$HOME/ds41_1214_gguf/DeepSeek-V4.1-Flash-1214-MXFP4-experts-r844-00001-of-00044.gguf \
TRELLIS_DIR=$HOME/ds41_1214_ktr3_97g \
EXACT_PACK_DIR=$HOME/ds41_1214_exact_pack \
H64_STUB_DIR=$HOME/ds41_1214_meta_h64_stub \
ENGRAM_DIR=$HOME/engram/ds41_1214 \
./scripts/run_server_dgx_spark.sh
```
*(純粋 Zero-SSD `KTR3` `19.95 tok/s` で使う場合は `LLAMA_KTR4_ECC=0` を指定)*

### 2. 単独 `V100×N + RTX 3090×N` PC / オリジナル `DGX-1` (`sm_70;sm_86`)
> ※独立 PCIe GPU 環境向けに `run_server_ktr4_4xv100_32g_2x3090.sh` は `LLAMA_UNIT_GPU_DISCRETE=1`（`cudaHostRegisterMapped` ゼロコピー）を自動有効化します。オリジナル `DGX-1`（`8× V100 16GB/32GB`）での見込みは [`HOW_IT_FITS_AND_RUNS_JA.md`](../docs/HOW_IT_FITS_AND_RUNS_JA.md#5-1-オリジナル-dgx-dgx-1--dgx-2--dgx-a100-での性能見込み) を参照してください。
```bash
./install_ktr4_v100_32g_3090.sh --llama-src /path/to/llama-src
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
SERVER_BIN=./build-ktr4-v100-3090/llama/bin/llama-server \
LIB_DIR=./build-ktr4-v100-3090/llama/bin \
MODEL_GGUF=$HOME/ds41_1214_gguf/DeepSeek-V4.1-Flash-1214-MXFP4-experts-r844-00001-of-00044.gguf \
TRELLIS_DIR=$HOME/ds41_1214_ktr3_107g \
EXACT_PACK_DIR=$HOME/ds41_1214_exact_pack \
H64_STUB_DIR=$HOME/ds41_1214_meta_h64_stub \
ENGRAM_DIR=$HOME/engram/ds41_1214 \
./scripts/run_server_ktr4_4xv100_32g_2x3090.sh
```

### 3. 決定論的エンコード（`trellis-L00..39.bin`）
```bash
source .venv-gb10/bin/activate
python3 encoder/ktr3_codec.py --gate1
CUDA_VISIBLE_DEVICES=0 python3 encoder/encode_ktr3_from_bitmap.py \
  --bitmap configs/bitmap_ktr3_97g_zerossd.json \
  --pack-dir /path/to/mxfp4_pack_dir \
  --out-dir $HOME/ds41_1214_ktr3_97g \
  --layers 0-39
```

---

## 謝辞・ライセンス
エキスパート別ビット配分は [akakeishin 氏の DS41-1214 ルーティング解析](https://gist.github.com/akakeishin/88e5bd2cf0a4a9c9d5992f53c2dac781) から着想を得ており、ルーティング統計（[`ds41_self_routing_counts_100k_mit.json`](benchmarks/ds41_self_routing_counts_100k_mit.json)）およびビットマップは **MIT License**（[`LICENSE`](LICENSE)）下で独自再計測しています。コード・設定・ログのみを収録し、モデル重みは配布しません。
