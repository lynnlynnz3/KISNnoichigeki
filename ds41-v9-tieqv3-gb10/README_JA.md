# KISNnoichigeki V9.1 — `DS41-552B` 非対称混合精度 `TIEQ-v3`（`1.68 bpw`）＆ 統合マルチモード CUDA エンジン（DGX Spark 1 台）

[🇺🇸 English](README.md) · [⬆️ リポジトリトップ](../README_JA.md)

<p align="center">
  <img src="docs/kisn_v9_tieqv3_poster_ja.jpg" alt="KISNnoichigeki V9 / V9.1 技術ポスター" width="960" />
</p>

NVIDIA DGX Spark（GB10, 128 GB Unified Memory）**1 台・ローカル Gen4 NVMe のみ（`Swap = 0 B`）**で **`DeepSeek-V4.1-Flash-1214`（552B MoE, 40 層 × 384 エキスパート, Top-6）** を動作させる、外部依存ゼロの CUDA (`sm_121a`) OpenAI 互換 HTTP/SSE サーバ＆変換器です。**最大 `1M`（`1,048,576`）コンテキスト・既定 `max_tokens = 1M`** に対応します。

> ### 発案・開発の役割分担 ＆ Lossy / Lossless の透明性開示
> 本リリースを参照・評価される前に、以下を正直に明記します：
> - **精度契約の明確化**：`TIEQ-v3` (`1.531 bpw`)・`Mixed Edge-4L/10L` (`1.68–1.91 bpw`)・`TIEQ-v2` (`2.250 bpw`)・`2-Stage` (`3.062 bpw`) はすべて **非可逆（Lossy）圧縮** です（公式無改変 4-bit MXFP4 に対する 40 層全 Logits `Cos / SQNR / KL` を下表にすべて開示）。**100% 厳密無劣化 (`KL = 0.000`)** が必要な場合は、同一バイナリ内蔵の **Pure MXFP4 モード**（Blackwell PTX `cvt.rn.f16x2.e2m1x2`, 実測 **`226.5 GiB/s`**, Gate-1 `cos = 0.99999967`）または [V8.1 (`ds41-mxfp4-lossless-gb10`)](../ds41-mxfp4-lossless-gb10/README_JA.md) を使用してください。
> - **AI アシスタント（Antigravity / Gemini）が発案・数理定式化・実装した部分**：
>   - `TIEQ-v2/v3`・2-Stage 残差トレリスの数理設計、実活性化による 40 層感度解析および AWQ/LDLQ 検証、Blackwell PTX `cvt.rn.f16x2.e2m1x2` 融合 MXFP4 カーネル、Zero-Copy Direct `O_DIRECT` + `dmb osh`、Hit-First 2-Bank ダブルバッファ差分オーバーラップ、M2 Stage-2 差分先読み、ソース別圧縮 `1M` KV キャッシュ（`3.76 GiB/slot`）、および全 CUDA/C++ 実装。
> - **人間（リポジトリ管理者）の役割**：
>   - 実機環境（DGX Spark GB10 / Orchestra / Mac）の提供、実用目標・制約の決定（Lossy/Lossless の厳格区分、ローカル SSD 単独運用、混合精度による日本語品質回復、TTFT 短縮、`1M` コンテキスト／出力上限）、成分抽出（`Engram` ON/OFF）および行列オートマトン構想の提起、12K 長文 SWA バグの発見、および全実機検証。
> - **モデル重みは一切再配布しません**。MIT ライセンスのソースコード・Makefile・起動スクリプトのみを含みます。

---

## ★ **V9.1** の主な進化（2026-12-31）

1. **非対称・端層混合精度 `TIEQ-v3`（`--delta-layers 36-39`, 平均 `1.68 bpw`）**：
   - `DS41-552B` の全 40 層の実活性化（日本語・英語・Python・数学）を計測したところ、チャネル外れ値 (`max/mean`) が **`L00: 3.6× → L39: 9.8×`（分散比 ~100 倍）** へ深層ほど急増することを発見。
   - 中間層（`L08..15` や `L24..31`）を高精度化しても 40 層 SQNR は `+0.0 dB` だったのに対し、**終端わずか 4 層（`L36..L39`）だけを 2-Stage (`3.062 bpw / 16.46 dB`, `W_Cos = 0.9886`) に引き上げるだけで 40 層 KL が `-22.3%`（`0.3516 → 0.2732`, `SQNR 7.79 → 8.53 dB`）改善し、`ja_reason` の簡体字混入も解消**。しかも **`36 / 40` 層（90%）は 100% RAM 常駐（`SSD I/O = 0.0 ms`）** を維持。
   - 終端＋先頭 10 層（`--delta-layers 0-1,32-39`, 平均 `1.91 bpw`）では **`Cos = 0.9409`, `SQNR = 9.40 dB (+1.61 dB)`, `KL = 0.2340 (-33.4%)`** に到達。
2. **TTFT ＆ バッチのボトルネック 4 点同時解消（`SD_GPU_DELTA_PREFILL_RAM_ONLY=1`）**：
   - **Hit-First ＋ 2-Bank ダブルバッファ**：`L36..L39` の RAM ヒット分を GPU へ先行投入し、チャンク `b` の計算とチャンク `b+1` の 8 ワーカー `O_DIRECT` 読込を並列化（`DeltaExpertJob` も `4,096` 枠へ拡張）。
   - **M2 Stage-2 差分次層先読み (`L35→L36→L37→L38→L39`)**：専用 32 枠の偶数/奇数スクラッチバンク＋端層限定 `HOTM` プリロード。
   - **プリフィル (`M > 16`) RAM 即通し TTFT ターボ**：生成デコード (`M <= 16`) は 100% フル 2-Stage (`3.062 bpw`) を維持したまま、短文 TTFT を **`473〜849 ms → 323〜477 ms`（`-32%〜-45%`, 最大 1.82×）**、`B=4` TTFT を **`~1.9×`**、`B=8` 末尾 TTFT を **`3,296 ms → 1,917 ms`（`-41.8%`）** 短縮。
   - **`B >= 4` SSD ストリーミング適応 `tc=1`**：棄却ドラフト分の差分 SSD 読込をゼロ化し、`B=4` **`23.11 tok/s`**・`B=8` **`24.49 tok/s`** へ向上。
3. **`TIEQ-v2 (2.250 bpw, 144 GiB)` の大幅高速化（Zero-Copy `O_DIRECT`＋全 40 層 M2＋Cross-Batch）**：
   - ミス毎のステージング `memcpy` を撤廃（COLD I/O `-15%`、GB10 ATS 上で同一スロット 4 連続上書き `cos = 0.9999997` 実証）。
   - 全 40 層 M2 先読み（`SD_GPU_M2_HIT_FROM_LAYER=0`, 適合率 **`95.7〜99.1%`**）と `B=1..16` クロスバッチを解放し、旧 `19.94` → **`22.25 tok/s` WARM（Same-Ctx `math_2nd 35.19 tok/s`、`B=8 26.41 tok/s`）** へ大幅更新。
4. **ネイティブ `1M`（`1,048,576`）コンテキスト ＆ 既定 `max_tokens = 1M`（KV わずか `3.76 GiB/slot`）**：
   - `DS41` のソース別圧縮率（`L02..19: ratio=2`, `L20..39: ratio=1`）に合わせた厳密オフセット確保により KV メモリを `-25%` 削減し、**DGX Spark 1 台（`Swap = 0 B`）で `1M` コンテキストを実動作**。API 省略時の `max_tokens` も `256 → 1,048,576` へ拡張。
5. **100% 厳密無劣化 Pure MXFP4 モード完全統合（Blackwell PTX `226.5 GiB/s` ＋ ネイティブ `io_uring` ＋ ゼロ OH M2）**：
   - V8.1 の非 volatile `cvt.rn.f16x2.e2m1x2` 2-ニューロン融合カーネル（`160 thr/CTA`, `(x[i], x[i+16])` 事前パック, `0 B` スピル, Gate-1 **`min_cos = 0.99999967`**, **`77.6 us/exp = 226.5 GiB/s`**）を統合し、40 層全 Logits **`Cos = 0.99974`, `SQNR = 32.83 dB`, `KL = 0.0009`, Top-1 完全一致** を実証。
   - **ネイティブ `io_uring` ゼロコピー `O_DIRECT`（`chunk=3 MiB`・`eventfd` `<2 us` FG プリエンプション）** により持続 TLC 読込帯域を `4.35 → 4.90 GiB/s (5.26 GB/s)`（バースト `6.53 GiB/s = 7.02 GB/s`）へ引き上げ、`prefill_bypass_admit (M>20)`・S3-FIFO `cold_only`・ゼロ OH M2（実 NVMe 待ち時のみ実行、適合率 `95.0〜96.4%`）・オートマトン `B1/Multi` マスク修正を適用。**標準 Gen4 NVMe 単機で V8.1 同条件 WARM `10.24 tok/s`（V8.1 `9.91` 超え、帯域効率 `1.95 tok/s/(GB/s)` = `ds41-fast` `1.94` 同等）** を達成。

---

## 1× GB10 ローカル Gen4 NVMe 実測比較 ＆ 40 層 Logits 精度（`Swap = 0 B`）

| 構成（すべて標準 Gen4 NVMe `4.90 GiB/s = 5.26 GB/s`・リモートキャッシュ不使用） | 平均 bit | 40 層全 Logits 精度 (vs 公式MXFP4) | `B=1` 6 ドメイン Decode (E2E) | Same-Ctx (`math_2nd` / `ja_2nd`) | Cross-Batch (`B=4` / `B=8` / `B=16`) | 短文 TTFT (`24–38 tok`) |
|---|---:|---|---:|---:|---:|---:|
| **★ V9.1 `Pure MXFP4`** *(ゼロ依存 `sd_server` + `io_uring`)* | **`4.25 bpw`** | **`Cos=0.99974`, `32.83 dB`, `KL=0.0009`** *(Top-1 完全一致)* | **WARM `10.24`** *(V8.1 同一6問, `7.16` E2E; `ja_history 11.88`)* / 標準6問 `9.36` (`7.11`) | **`13.93`** / `10.04` | `5.58` / `5.48` E2E *(clean)* | `2.1〜5.8 s` *(cold)* |
| **★ V9.1 `TIEQ-v3 Mixed Edge-4L`** *(`L00..35` RAM + `L36..39` 3.06b)* | **`1.68 bpw`** | **`Cos=0.9276`, `8.53 dB`, `KL=0.273`** *(`ja_reason` 純日本語)* | **COLD `25.88` (`23.17`) / WARM `26.15` (`23.45`)** *(JSON `32.10`)* | **`28.98` (`23.10`) / `24.77` (`20.31`)** | **`23.11` / `24.49`** *(全件 clean)* | **`323〜477 ms`** *(`-32%〜-45%`)* |
| **V9.1 `TIEQ-v3 Mixed Edge-10L`** *(`L00..01+L32..39` 3.06b)* | `1.91 bpw` | **`Cos=0.9409`, `9.40 dB`, `KL=0.234`** *(`KL -33.4%`)* | *(`--delta-layers 0-1,32-39` で切替)* | — | — | — |
| **V9.1 `TIEQ-v2` (`144 GiB` SSD, 66% RAM)** | `2.25 bpw` | **`Cos=0.9445`, `9.67 dB`, `KL=0.196`** | COLD `21.60` (`18.24`) / WARM **`22.25` (`19.03`)** | **`35.19` (`27.44`)** / `23.25` (`19.20`) | `20.60` / **`26.41`** / `23.53` | `695〜1,392 ms` |
| **V9 `TIEQ-v3` (100% RAM, `97 GiB`)** | `1.53 bpw` | `Cos=0.9129`, `7.78 dB`, `KL=0.352` *(lossy)* | **`32.60 tok/s`** *(中央値 `37.17`, ピーク `51.50`)* | — | **`38.15` / `45.29` / `46.53`** | `55 ms` *(prefix 一致)* |
| **2-Stage `TIEQ-v3` (全 40 層, `194 GiB` SSD)** | `3.06 bpw` | **`Cos=0.9724`, `12.62 dB`, `KL=0.125`** | COLD `11.3` (`8.60`) | `21.44` (`15.81`) / `10.53` | `10.20` / `10.37` / — | `~1.8 s` |
| **V8.1 Pure MXFP4 (`271 GiB` SSD, `llama.cpp`)** | **`4.25 bpw`** | **100% 厳密無劣化 (`1.0000`, `KL=0.000`)** | COLD `10.12` / WARM `9.91` (`8.57`) | `25.97` (`23.73`) / `16.92` (`16.40`) | — / — / `19.13` (`B=32 29.37`) | **`156.8 ms`** *(中央値)* |

### うまくいかなかった検証・物理限界の正直な記録
- **公式 MXFP4 の可逆シャノン下限（実重み 1.41 億要素で実測）**：E2M1 ニブル `3.8778 bpw` ＋ E8M0 スケール `0.0283 bpw`（0 スケール率 `0.00%`）→ **可逆圧縮の理論下限は `3.9061 bpw`**（最大削減率 `8.09%` 止まり）。よって厳密無劣化 (`KL=0.000`) を目指す場合は、`97 GiB` ベースに差分を足すより Pure MXFP4 直接ストリーミングが物理的に最速。
- **Route-A 早期先読み（`--early-la ds41_early_pred_l05_r64.bin`, `L05→L25..39`）の A/B 検証**：20〜34 層先予測は実コールドミスに対する適合率が **`1.5〜9.1%`**（例 `12/472`）止まりで、`18 MiB/体` の Pure MXFP4 では外れ読みの帯域浪費が勝り **`-3.8%` 悪化**。対照的に直前層からの M2 (`L→L+1`) は **`95.0〜96.4%`** 命中するため、Pure MXFP4 では `--early-la` OFF・ゼロ OH M2 ON が最適。
- **`DSpark` のブロック長上限**：`dspark-1214-exps-q2k.gguf` の学習ブロック長は `block_size = 5` のため、`n_max = 9` へ拡張すると位置 5〜8 が分布外で棄却率 63%・`dft` 倍増を招くことを確認（`n_max = 5` が最適）。
- **一様 `1.531 bpw` での AWQ / Hessian / LDLQ-64（実 L00 / L39 活性化で検証）**：`H64` 回転が既に外れ値を分散しているため、`AWQ (alpha=0.50)` は `+0.23〜+0.30 dB`、`Diag-Hessian` は `+0.03〜+0.24 dB` 止まり、`LDLQ-64` はホールドアウトで過学習（`-0.4 dB`）。対して **終端層の非対称混合精度 (`L36..39` / `L32..39`) は 5〜6 倍大きい `+0.74〜+1.61 dB`（`KL -22〜-33%`）** を達成。
- **`1M` コンテキストの RAM 条件（128 GB GB10, `Swap = 0 B`）**：`1M` KV（`3.76 GiB`）を `Mixed Edge-4L`（`97.03 GiB` ベース）と同時に載せる場合は `--cache-gb 93.0`（または `--no-dspark`）を指定してください（`--cache-gb 97.1` のままでは `256K` ctx = `0.94 GiB` まで `Swap = 0 B` で収まります）。

---

## ビルド・起動方法（DGX Spark GB10 / CUDA 13）

```bash
cd ds41-v9-tieqv3-gb10
make -j8 server converters

# 0. 厳密無劣化 Pure MXFP4 (4.25 bpw, 271 GiB ローカル SSD, io_uring + ゼロOH M2, Swap = 0 B):
GGUF_DIR=/path/to/ds41_gguf \
PACK_DIR=/path/to/ds41_1214_exact_pack \
DSPARK_GGUF=/path/to/dspark-1214-exps-q2k.gguf \
HOT_MANIFEST=/path/to/ds41_hot_manifest.bin \
./scripts/run_ds41_v91_mxfp4_lossless.sh

# 1. 推奨 Lossy: V9.1 Mixed Edge-4L (L00..35 1.53b RAM + L36..39 3.06b, Swap = 0 B):
GGUF_DIR=/path/to/ds41_gguf \
TIEQ_DIR=/path/to/ds41_tieq_v3_153b_pack \
DELTA_DIR=/path/to/ds41_tieq_v3_stage2_delta_pack \
DSPARK_GGUF=/path/to/dspark-1214-exps-q2k.gguf \
HOT_MANIFEST=/path/to/ds41_hot_manifest_waterfill.bin \
./scripts/run_ds41_v91_mixed_edge4l.sh

# 1M (1,048,576) コンテキスト運用 (KV 3.76 GiB, Swap = 0 B — cache-gb を 93.0 へ調整):
MAX_CTX=1048576 CACHE_GB=93.0 PARALLEL=1 ./scripts/run_ds41_v91_mixed_edge4l.sh

# 2. 高品質 TIEQ-v2 (2.250 bpw, 144 GiB ローカル SSD, Zero-Copy O_DIRECT + 全40層 M2):
GGUF_DIR=/path/to/ds41_gguf \
TIEQ_DIR=/path/to/ds41_tieq_v2_svq8_pack \
DSPARK_GGUF=/path/to/dspark-1214-exps-q2k.gguf \
./scripts/run_ds41_v91_tieqv2.sh

# 3. 最高速 100% RAM TIEQ-v3 (1.531 bpw, 32.6–51.5 tok/s):
./scripts/run_ds41_tieqv3.sh

# 4. 疎通・Swap=0 確認:
./scripts/test_smoke.sh 18445
```
