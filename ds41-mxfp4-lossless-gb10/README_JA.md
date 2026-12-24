# DeepSeek-V4.1-Flash (552B) — 1× NVIDIA DGX Spark (128 GiB・ローカル Gen4 NVMe) 100% 公式 4-bit MXFP4 ロスレス推論パッケージ

> **100% 無改変 公式 4-bit MXFP4 重み · 100% ローカル Gen4 NVMe（`~4.9 GiB/s`） · `Swap = 0 B` · 外部オフロード不要 · 標準 `llama.cpp` + 公式 DSpark**

単体の持ち出し可能な **1× NVIDIA DGX Spark（GB10, 128 GiB UMA）** と内蔵 Gen4 NVMe のみで、**DeepSeek-V4.1-Flash-1214（552B MoE, Exact MXFP4 パック 270 GiB）** を 100% 公式 4-bit MXFP4 精度のまま高速推論するための CUDA エンジン、スクリプト、ARM64（`sm_121a`）ビルド済みリリース構成、および生ベンチマーク JSON 一式です。

---

## 実測スコア一覧（単一ユーザ `B=1` と 並列合計 `B=16 / B=32` を明確に分離表記）

以下はすべて **1× DGX Spark（ローカル Gen4 NVMe のみ・`Swap = 0 B`）** での実測値です。**`B=32` の `26.44〜29.37 tok/s` は 32 本並列の合計スループット（1 本あたり `0.83〜0.92 tok/s`）であり、単一ユーザ速度ではありません。**

### 1. 単一ユーザ対話（`B = 1`・4 分野 `ja_history`, `math_gsm8k`, `code_py`, `ja_med`, Greedy `T = 0.0`）

| 構成（単一ユーザ `B = 1`・`Swap = 0 B`） | `ja_history` | `math_gsm8k` | `code_py` | `ja_med` | **4 問 Decode** | **4 問 E2E** | 受理率 / 備考 |
|---|---:|---:|---:|---:|---:|---:|---|
| Pure `T=1`（`96.0 GiB` Exact LRU + `sm_121a` FP4 TC + `MADV_NOHUGEPAGE`） | `6.80` | `8.09` | `7.66` | `8.15` | **`7.81 tok/s`** | **`5.15 tok/s`** | ドラフターなし基準（Multi-Turn KV 再利用時：TTFT `2.83 s`, Decode **`8.55 tok/s`**） |
| **★ Cold 4 問最速**：`95.0〜96.5 GiB` Exact LRU + **`Q2_K` 圧縮公式 DSpark (`4.79 GiB`)** + `p_min=0.65` + **決定論的隙間スケジューラ** | **`6.96`** | **`10.90`** | **`10.52`** *(E2E `6.51`)* | **`9.46`** *(E2E `6.74`)* | **`9.59〜9.62 tok/s`** (`+23.2%`) | **`5.74〜5.85 tok/s`** (`+13.6%`) | **`91.6%` 受理**, `tail_sync=0.0 ms`, `gap_pf=201/448` (`reap=0.0 ms`) |
| **★ Warm 4 問最速**（キャッシュ温存・実用対話状態） | **`8.69`** *(TTFT `4.10 s`)* | **`11.31`** *(E2E **`6.88`**)* | **`10.02`** *(E2E `6.07`)* | **`8.95`** *(E2E `6.61`)* | **`9.84 tok/s`** (`+26.0%`) | **`6.29 tok/s`** (`+22.1%`) | **`88.3%` 受理**, 単一ユーザ最大 **`11.31 tok/s`** / E2E **`6.88 tok/s`** |

### 2. 並列バッチ合計スループット（`B = 16 / B = 32`・複数リクエスト同時処理の合計値）

| 構成（`Swap = 0 B`, `94.0 GiB` Exact LRU） | `B` | 総生成数 | `TTFT` | **合計 Decode** | 1 seq あたり | **合計 E2E** | 生 JSON |
|---|---:|---:|---:|---:|---:|---:|---|
| `multi_seq_b16_exact4b`（`n_ubatch=512`） | **16** | `1,024t` | `59.46 s` | **`19.13 tok/s`** | `1.20 tok/s/seq` | **`9.13 tok/s`** | [`ds41_gb10_mxfp4_par16_32.json`](benchmarks/ds41_gb10_mxfp4_par16_32.json) |
| `multi_seq_b32_exact4b`（`n_ubatch=512`） | **32** | `2,048t` | `92.65 s` | **`26.44 tok/s`** | `0.83 tok/s/seq` | **`12.13 tok/s`** | [`ds41_gb10_mxfp4_par16_32.json`](benchmarks/ds41_gb10_mxfp4_par16_32.json) |
| **★ `b32_single_pass_64t`**（`n_ubatch=2048`） | **32** | `2,048t` | `88.83 s` | **`29.37 tok/s`** | `0.92 tok/s/seq` | **`13.01 tok/s`** | [`ds41_gb10_mxfp4_b32_e2e_opt.json`](benchmarks/ds41_gb10_mxfp4_b32_e2e_opt.json) |
| **★ `b32_single_pass_128t`**（`n_ubatch=2048`） | **32** | `4,096t` | `85.22 s` | **`24.65 tok/s`** | `0.77 tok/s/seq` | **`16.38 tok/s`** | [`ds41_gb10_mxfp4_b32_e2e_opt.json`](benchmarks/ds41_gb10_mxfp4_b32_e2e_opt.json) |
| `b32_shared_kv_128t`（共通プレフィックス KV） | **32** | `4,096t` | **`52.61 s`** | `15.24 tok/s` | `0.48 tok/s/seq` | `12.83 tok/s` | [`ds41_gb10_mxfp4_b32_e2e_opt.json`](benchmarks/ds41_gb10_mxfp4_b32_e2e_opt.json) |

---

## 主な技術ポイント（すべて標準 CUDA・Linux I/O・公式 DSpark の組み合わせ）

1. **`MADV_NOHUGEPAGE` による THP コンパクション停止の完全排除**：GB10 Ubuntu 既定の `defrag=[madvise]` 起因の 3,450 万回コンパクション停止をゼロ化し、`io_uring O_DIRECT` 実効帯域を **`4.74〜4.91 GiB/s`** へ安定化。
2. **Blackwell `sm_121a` ネイティブ MXFP4 Tensor Core 検証**：`TC_MIN_PAIRS=1` で公式 4-bit MXFP4 をハードウェア FP4 Tensor Core で直接演算（`scalar_u=0`）。
3. **投機キャッシュ昇格修正（`LLAMA_UNIT_GPU_SPEC_ADMIT_MAX_TC=16`）**：単一ユーザ投機検証（`tc = 2..16`）時の昇格バイパスを解消（`fb` を `15,467 → 3,163` へ 80% 削減）。
4. **公式 DSpark の Expert 限定 `Q2_K` 圧縮（`scripts/quantize_dspark_q2k.py`）**：9 本の Expert テンソルのみを `Q2_K` 圧縮して **`7.43 GiB → 4.79 GiB`** へ小型化（69 本の密層・Markov・信頼度ヘッドは元精度を維持）。浮いた `+2.64 GiB` を本体 4-bit キャッシュ（`96.5 GiB`）へ還元し、`--spec-draft-p-min 0.65` と組み合わせて受理率 **`91.6%`** を達成。
5. **決定論的隙間スケジューラ（`LLAMA_UNIT_GPU_DET_GAP_SCHED=1`, `LLAMA_UNIT_GPU_GAP_PREFETCH_K=4`）**：
   - **2 相遅延アンピン**：各層末尾の GPU 同期待ちを次層 Attention/Router 投入の裏へ隠し、`tail_sync` を **`23〜39 ms → 0.0 ms`** 化。
   - **`L39 → L0` 空白窓の非同期 `io_uring` 先読み**：`lm_head + DSpark` 実行中の決定論的 NVMe アイドル区間（15〜20 ms）に先頭層の頻出未常駐 Expert 4 本を先読みし、**`201 / 448`（44.9% ヒット）を待ち時間 `reap = 0.0 ms` で回収**。

---

## インストールと起動方法（1× DGX Spark ARM64 `sm_121a`）

1. [GitHub Releases](https://github.com/lynnlynnz3/KISNnoichigeki/releases) から `ds41-mxfp4-lossless-gb10-v1.0-arm64.tar.gz` を取得します。
2. インストールを実行します：
   ```bash
   RELEASE_TARBALL=/path/to/ds41-mxfp4-lossless-gb10-v1.0-arm64.tar.gz \
     ./scripts/install_mxfp4_dgx_spark.sh
   ```
3. （単一ユーザ `9.6〜11.3 tok/s` 用）公式 DS41-1214 DSpark を `Q2_K` 圧縮します（約 43 秒）：
   ```bash
   python3 /opt/ds41-mxfp4-lossless/scripts/quantize_dspark_q2k.py \
     --quantize-bin /opt/ds41-mxfp4-lossless/bin/llama-quantize \
     --src /path/to/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf \
     --dst /opt/ds41-mxfp4-lossless/models/dspark-1214-exps-q2k.gguf
   ```
4. サーバ起動：
   ```bash
   # 単一ユーザ最速（9.6〜11.3 tok/s, Swap=0 B）
   MODEL_GGUF=/path/to/DeepSeek-V4.1-Flash-1214-MXFP4-experts-r844-00001-of-00044.gguf \
   EXACT_PACK=/path/to/ds41_1214_exact_pack \
   H64_STUB=/path/to/ds41_1214_meta_h64_stub \
     /opt/ds41-mxfp4-lossless/scripts/run_single_q2k_dspark_detgap.sh

   # 並列 B=32 スループット（合計 26.4〜29.4 tok/s, Swap=0 B）
   MODEL_GGUF=/path/to/DeepSeek-V4.1-Flash-1214-MXFP4-experts-r844-00001-of-00044.gguf \
   EXACT_PACK=/path/to/ds41_1214_exact_pack \
   H64_STUB=/path/to/ds41_1214_meta_h64_stub \
   PARALLEL=32 CACHE_GB=94.0 \
     /opt/ds41-mxfp4-lossless/scripts/run_llama_server_mxfp4.sh
   ```

English documentation: [README.md](README.md). License: [MIT](LICENSE).
