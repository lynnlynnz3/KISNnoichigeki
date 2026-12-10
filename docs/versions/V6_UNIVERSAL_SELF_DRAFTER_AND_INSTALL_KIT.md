# KISNnoichigeki V6 — Model-Agnostic 2-bit Self-Drafter + Exact-MXFP4 Verifier & Resource-Selecting Install Kit

> **Navigation:** **[⬆️ Top (`README`)](../../README.md)** · **[📦 V6 Install Kit (`kisn-v6-kit/`)](../../benchmarks/kisn-v6-kit/README.md)** · **[V5.3](../V5_3_PARALLEL_PREFILL_EARLY_ABORT_AND_ABLATION.md)** · **[V5](V5_DS41_510B_AND_KIMI_2.78T_REPORT.md)** · [V4](V4_RDMA_2.78T_AND_GB10_NVFP4.md) · [V3](V3_PARALLEL_SOT_MULTI_V100_GB10.md) · [V2](V2_DISCRETE_FP8_AND_MULTIMODEL_ORCHESTRA.md) · [V1](V1_SINGLE_NODE_UMA_AND_HETEROGENEOUS_MOE.md)

*単一バイナリで任意の 64 次元整合 MoE モデル（**DeepSeek-V4.1 552B**・**LingSante-3.1-flash 560B** 等）を **DGX Spark (GB10 UMA)** および **単一 RTX 3090 / 4090 / 5090 (24–32 GB PCIe)** 上で `64K〜256K（最大 1M）` コンテキスト・`Swap = 0 B` で駆動する V6 統一推論エンジン＆自動インストールスクリプト生成キット*

---

## 1. Transparent Scientific Disclosures / 誠実な技術区分（V6.0.2 監査・実機検証強化）

### 1.1 検証用語の厳密な 3 区分（Exact-Weight / Strict Greedy / Bit-Exact は同義ではない）
- **`Exact-weight verification`（元の 4-bit MXFP4 重みによる検証）**：`residual_m = -1`（全 `n_ff` ニューロン）を指定し、H64-VQ を使わず元の MXFP4 重みで検証計算を行うこと。
- **`Strict greedy verification`（厳密 Top-1 一致ゲート）**：`relax_topk = 1, relax_margin = 0.0` により、検証器の argmax Top-1 と完全一致したドラフトトークンのみ採択すること。
- **`Bit-exact decoding`（逐次 AR との出力トークン列完全一致）**：バッチ検証（`T > 1`）と逐次 AR（`T = 1`）の出力トークン ID 列が全トークン一致すること。
  - **`SM_121a` FP4×FP8 Tensor Core 経路（`LLAMA_UNIT_GPU_TC_EXACT=1`, `cos = 0.999105`）** は活性値を FP32→FP8 E4M3 へ量子化するため **Near-Exact モードであり Bit-exact decoding は保証されません**（実測 [`v6_gb10_speedup_sm121a_tc.json`](../../benchmarks/kisn-v6-kit/results/v6_gb10_speedup_sm121a_tc.json)：`jp_arithmetic` `54/54` 完全一致、`python_algo` `24/128` 以降分岐、`math_proof` `40/128` 以降分岐）。
  - **FP32 スカラー Exact 経路（`LLAMA_UNIT_GPU_TC_EXACT=0`）** でも、バッチ vs `T=1` の GEMM / FP32 `atomicAdd` 加算順序差により極僅差タイで分岐し得ます（実測 [`v6_lossless_proof_ds41.json`](../../benchmarks/kisn-v6-kit/results/v6_lossless_proof_ds41.json)：最初の 2 問 `54/54 + 96/96 = 150/150` 完全一致、3 問目 `math_proof` は `11/96` で分岐；[`v6_gb10_speedup_freqfilter.json`](../../benchmarks/kisn-v6-kit/results/v6_gb10_speedup_freqfilter.json)：`jp_arithmetic 54/54` + `math_proof 128/128 = 182/182` 完全一致、`python_algo` は冒頭書式で分岐）。

### 1.2 4 つの動的精度モード（同一プロセス・追加 RAM `0 B` でリクエスト単位切替）
1. **`V6 Pure H64-VQ Full-RAM`（`M = 0`, `100.46 GiB`, `1.5875 BPW` MoE, `n_ctx = 4096`）**：
   - 生 JSON 公開済み：[`v6_gb10_fullram_22tps_std16.json`](../../benchmarks/kisn-v6-kit/results/v6_gb10_fullram_22tps_std16.json) *(元計測ログ ID: `r869_ds41_h64vq_e2e_cg1_hard8.json`)*。
   - **Standard-16: `16/16 (100%)`・平均デコード `22.12 tok/s`（ピーク `22.68`）・実質 E2E `16.44 tok/s`（Smoke 実質 E2E `20.87`）**・MoE SSD 読込 **`0 B`**（Engram ルックアップのみ `15.7–65.6 MiB/prompt`）・`Swap = 0 B`。
   - 付帯 Hard-8 結果も生 JSON 内に全件収録（`3/8 = 37.5%`, `21.73` dec / `20.64` E2E — 不正解のうち 4 問の AIME-2024 は推論途中で `n_gen=1024` 上限打ち切り）。
   - ※ **`n_ctx = 4096` での `22.12 tok/s`（Full-RAM）と、`n_ctx = 65536` 確保の `48G` LRU（`7.28` gen / `5.06` E2E）は明確に区別します。**
2. **`V6 Hybrid Exact-Residual`（`M = 256`）— 実用・研究の両面で最有力の中核モード**：
   - 2-bit/1.5-bit H64-VQ を背景として維持しつつ、活性上位 256 ニューロンのみ元の 4-bit Exact MXFP4 で厳密置換。
   - **`SM_121a` TC=1 実測**：平均生成 `3.64` / **実質 E2E `2.70 tok/s`（Cached Exact AR `2.21` 比 `+22.2%`）**・NVMe **`17.9 GiB`（`-88.6%`）**。
   - **FP32 Scalar TC=0 実測**：平均生成 **`4.70` / 実質 E2E `3.49 tok/s`（Cached Exact AR `2.13` 比 `+63.8%`！）**・NVMe **`14.2 GiB`（`-90.8%`）**（`M=256` では計算量が小さく FP8 変換オーバーヘッドがないため TC=0 がさらに高速！）。
3. **`V6 Strict Self-Crossword`（`M = -1`, Exact-weight + Strict greedy）**：
   - `SM_121a` TC=1（Near-Exact）：平均生成 `3.25`（ピーク `4.94`）/ **実質 E2E `2.11 tok/s`**（Cached Exact AR `2.21` 比 `-4.6%`、NVMe `149.5` vs `156.8 GiB`）。算術平均生成速度では上回る一方、3 問合算の実質 E2E では僅かに遅い点も明記します。
   - FP32 Scalar TC=0：平均生成 `2.19` / 実質 E2E `1.41 tok/s`（`2/3` 問で `182/182` 完全一致）。
4. **`Batch-Union Weight-Reuse B=16 Ensemble`**：同一問題に対する 16 本の多視点・選択肢シャッフル推論経路で、タイル単位（Gate/Up `kGuTileM=4`・Down `kDnTileM=8`）の H64-VQ 重み読込＋FP16 LUT 復号結果を複数トークン間で再利用（集約 `70.55 tok/s` [= `4.41 tok/s/path`]・Hard-8 正答率 `3/8 → 4/8`・正解時確信度 **`93.8%`** vs 不正解時 **`0.0%`**。※ `22.12 tok/s` と `70.55 tok/s` は別ベンチ構成のため単純倍率すべてを Batch-Union 単体効果とは断定しません）。

### 1.3 数学的保証の 6 要素分解と 5 段階検証フレームワーク（Level 1–5）

V6 のすべての高速化を一括して「近似」または「完全無劣化」と扱うのではなく、**数学的に等価な演算最適化**と**近似による高速化**を明確に分離します：

| V6 構成要素 | 数学的保証の性質 | 現状の検証水準（Level 1–5） |
|---|---|---|
| **Batch-Union 重み＆LUT復号再利用** | **実数演算上で数学的に等価**（$y_i = \sum_{e \in S_i} g_{i,e} F_e(x_i)$ を和集合 $U = \bigcup_{i=1}^B S_i$ 上で評価し $S_i, g_{i,e}$ を不変に保持；浮動小数点加算順の微小差のみ） | **Level 5（代数的等価）**＋ Level 4 カーネル単体 `diff=0.00e+00` |
| **KV キャッシュロールバック (`seq_rm`)** | **状態完全復元が条件**（fail-closed 戻り値検査＋`CHECK_KV_ROLLBACK`） | **Level 4 確認済み（6/6 PASS）**（`n_prompt=39`: `M=0→0` `cos=1.00000000 / diff=0.000`, `M=0→-1` FP32 `cos=0.99983249 / diff=0.456`, `SM_121a` TC `cos=0.99996904 / diff=0.157`；`n_prompt=4,508`: `cos=0.99914557 / top1=True`） |
| **H64-VQ 超低ビット量子化 (`1.59 BPW`)** | **近似演算**（$\hat{W}=W+E$, 単層上限 $\|\hat{W}x-Wx\|_2 \le \|E\|_2\|x\|_2$；多層伝播とルータ切替は実測評価が必須） | **Level 1–2**（Std-16 `16/16` — ※ $N=16$ での不一致率片側 95% 信頼上限は `17.1%` のため GPQA 全 198 問・AIME 全 30 問へ拡大予定） |
| **部分 Exact 補正 (`Hybrid M=256`)** | **補正ニューロン数 $M$ に依存する適応近似** | **Level 1–2**（NVMe `-88.6%〜-90.8%`＋実質 E2E `+22%〜+64%`） |
| **Self-Crossword 検証** | **検証器依存**（Exact-weight + Strict greedy Top-1；将来的に最大・第2ロジット差 $\Delta > 2\epsilon$ による理論保証ゲートへ拡張可能） | **Level 3–4**（`TC=0` で `2/3` 問完全一致、`TC=1` は Near-Exact `cos=0.9991`） |
| **多経路並列アンサンブル (`B=16`)** | **統計的な正答率・信頼度改善** | **Level 1**（Hard-8 `3/8 → 4/8`, 正解時確信度 `93.8%` vs 不正解 `0.0%`） |

> **今後の厳密分離実験（3 群要因分解 A/B/C）**：同一入力トークン列に対し **A（無改造 MXFP4 参照）**・**B（H64-VQ・Batch-Union なし）**・**C（H64-VQ・Batch-Union あり）** の層出力・Expert 選択・最終ロジットを比較し、量子化影響（A vs B）とカーネル並列化影響（B vs C）を数値分離します。

### 1.4 未完了・継続計測項目の明示
- 本リリース（V6.0.2）の主力 E2E 実測は **DeepSeek-V4.1 552B**（DGX Spark GB10 1 台：`n_ctx=4096` Full-RAM、`n_ctx=65536` 確保 LRU、**実入力 `4,508 / 18,313 / 36,682 / 61,230` トークンの Needle-in-a-Haystack 4/4 PASS**、`6/6` 異精度 KV ロールバック行列、`5/5` Cold-Start 回帰）および **Apple Silicon Metal V6 カーネル＋CLOCK-LRU（M1 Max 64 GB / M1 Pro 16 GB）＋ M1 Max MLX 30B 外部ドラフター実測**です。
- **今後の継続検証項目**：`CHECK_KV_ROLLBACK` の反復 100 回誤差分布・逆方向切替（`M=-1 → M=0`）・連続ロールバック累積誤差・`16K/32K/64K` での KV ロールバック、GPQA 全 198 問・AIME 全 30 問、量子化方式別（MXFP4 / H64-VQ / IQ2 / Hybrid）精度比較、および Apple Silicon Metal 全モデル E2E 統合（次期 `V6.1.0`）を順次実施します。
- **LingSante-3.1-flash 560B** は単一バイナリのモデル非依存性実証（CUDA `0.218 ms / diff=0.00e+00`、Metal M1 Max `15.6 ms (64.3 tok/s FFN) / diff=0.00e+00`、単層 `L04` 忠実度 `wg_cos=0.9504, e0_y_cos=0.8589`、および単一 RTX 3090 `R853` 実測 `3.52 avg / 3.88 peak tok/s`）まで完了済みで、全 68 層フル変換・RTX 3090 V6 E2E 差替えは後続アップデートで反映します。

---

## 2. Cross-Kernel & Cross-System Benchmark Comparison / 他カーネル・システムとの比較

![552B-560B Frontier MoE Cross-Kernel and Cross-System Comparison (B=1 Single-User Only)](../KISNnoichigeki_V6_Cross_System_B1_Comparison.png)

| System / Kernel | Hardware & RAM | Target Model & Precision | Measured Speed (`B=1` unless noted) | Context / Notes |
|---|---|---|---:|---|
| **Vanilla `llama.cpp` (`mmap`)** | 1× 128 GB Box | 552B / 560B 4-bit MXFP4 (`341 GiB`) | **OOM / `~0.3–0.4 tok/s`** | Page-cache thrashing on 128 GB host |
| **Mac Studio 256 GB (MLX 2-bit · Ref)** | 256 GB UMA (`2×` RAM) | 510B–552B Heavy 2-bit | `9.5 tok/s` | Published community ref (`llmspeed.dev`, diff prompt/runtime; same ~2-bit class, `2×` RAM) |
| **Single RTX 5090 + 128 GB RAM (Ref)** | 32 GB VRAM PCIe | 510B–552B Cold Offload | `5.1–20 tok/s` | Published community ref (diff prompt/runtime) |
| **2× DGX Spark (`MixedQ2` · Ref)** | 256 GB UMA (2 Nodes, `2×` RAM) | 510B–552B Q2 Quant | `10–20 tok/s` | Published community ref (diff prompt/runtime; same Q2 class, `2×` RAM / 2 nodes) |
| **KISN V1/V3 (`R859c` Pure AR)** | 1× GB10 (`117 GiB`, `Swap=0 B`) | 510B MXFP4 (`M=768` neuron-packed) | `15.2 avg / 18.6 peak tok/s` | `9/9` exact, single node |
| **KISN V2 (`R851c` Pure AR)** | 2× RTX 3090 + 128 GB DDR4 | 510B Lossless FP8-down | `15.8 avg / 18.6 peak tok/s` | `9/9` exact, discrete PCIe |
| **KISN V5.3 / V6 External Drafter (`+ Mac MLX`)** | 1× GB10 (`60–68G` Arena) + M1 Max 64 GB MLX | 552B `R862` Full-TC PTX Verify | **Cold `13.4` (`19.9` pk) / Warm `36.5` (`40.4` pk) tok/s E2E** (Verify up to **`236.9 tok/s`**, `46°C / 19.1 W`) | 1GbE LAN OK, live 552B sniper patch (`minimizes→transforms`), `Swap = 0 B` |
| **🆕 KISN V6 Full-RAM H64-VQ (`1× GB10`)** | **1× GB10 (`100.46 GiB` RAM, `Swap=0 B`)** | **552B `1.5875 BPW` MoE (`M=0`, 0 SSD MoE)** | **`22.12` dec (`22.68` pk) / `16.44` Std-16 E2E (`20.87` smoke E2E)** | **`n_ctx=4096`**, **`16/16 (100%)` Std-16 PASS** ([raw JSON](../../benchmarks/kisn-v6-kit/results/v6_gb10_fullram_22tps_std16.json)) — same Q2/2-bit class at **half the RAM** (128 vs 256 GB) |
| **🆕 KISN V6 LRU (`1× GB10`, 64K alloc)** | **1× GB10 (`48G H64 + 28G Exact`, `Swap=0 B`)** | **552B Universal 1-Proc (Model-Agnostic)** | **Exact AR `3.12` (`2.21` E2E) · Strict TC `3.25` (`2.11` E2E) · Hybrid `3.64` (`2.70` E2E, TC=1) / `4.70` (`3.49` E2E, TC=0) · Pure `7.28` (`5.06` E2E)** | **`64K` ctx allocated (3 short prompts `35–63` tok)**, **Hybrid `-88.6%` to `-90.8%` NVMe & `+22%`–`+64%` True E2E!** |
| **KISN `R853` on `1× RTX 3090`** | **1× RTX 3090 (`24 GB`) + 74.5 GB DDR4** | **560B `LingSante-3.1-flash`** | **`3.52 avg / 3.88 peak tok/s`** (`~9×` vs mmap) | Single 24 GB GPU, `Swap = 0 B` *(V6 E2E pending 68L pack)* |
| *Mac Studio M3 / M5 Ultra 512 GB* | *512 GB UMA (`~$9.5k–$10k+`)* | *510B Q3/Q4 Full RAM* | *`45–53` / `50–78 tok/s`* | *4.4× RAM hardware reference* |
| *Cloud / Datacenter (`8× H100`)* | *640 GB HBM3 (`~$250k+`)* | *vLLM / SGLang FP4/FP8* | *`102–145+ tok/s`* | *Datacenter reference* |

*※ 上記グラフ・表はすべて **1 ユーザーチャット（`B=1`）のみ** で統一しています。別途、同一問題 16 経路並列の `Batch-Union B=16` アンサンブルは集約 `70.55 tok/s`（1 経路 `~4.41 tok/s`・正解時確信度 `93.8%` vs 不正解 `0.0%`）です（`B=1` 比較バーからは除外しています）。*

---

## 3. DGX Spark (1× GB10) Same-Model 552B Speedup & NVMe Reduction

![DGX Spark 1x GB10 Same-Model 552B V6 Throughput vs NVMe Reduction](../KISNnoichigeki_V6_GB10_Ablation_and_NVMe.png)

### Optional 2-Box External Drafter (`Apple M1 Max 64 GB MLX` ↔ `1× DGX Spark GB10 552B R862`)

![2-Box External Drafter B=1: Apple M1 Max 64 GB MLX <-> 1x DGX Spark GB10 552B R862 Verify](../KISNnoichigeki_V6_External_Drafter_M1Max_GB10.png)

### Key Engineering Breakthroughs in V6 (`unit_gpu_v6_h64vq_lru.cu`)
1. **One Compiled Binary Across Completely Different 550B+ Architectures (Zero Recompile)**：
   - `DeepSeek-V4.1 (552B, L20, E=384, FF=2304, D=5120, mode=15)`: `cold 48.17 ms → warm 0.362 ms (133.0×) | ev=49 | diff=0.00e+00 -> PASS`
   - `LingSante-3.1-flash (560B, L04, E=512, FF=1280, D=4096, mode=20)`: `cold 40.93 ms → warm 0.218 ms (187.9×) | ev=33 | diff=0.00e+00 -> PASS` (`0.218 ms × 68 layers = 14.8 ms/tok` MoE ceiling!)
2. **2-Bank Double-Buffered `io_uring`/GPU Overlap + Opt-In Exact-MXFP4 Hot-Expert CLOCK-LRU**：
   - Adding a `28 GiB` Exact-MXFP4 Hot-Expert Cache + 2-Bank (`2 × 128 MiB`) ping-pong DMA boosted **100% Exact MXFP4 AR** from **`1.06 → 3.12 avg / 3.96 peak tok/s` (`2.94×` avg)** while cutting NVMe reads from **`395 → 156.8 GiB/prompt`** at full **`64K` context**.
3. **Frequency-Filtered Exact-Cache Admission（スラッシング対策）＋ Blackwell `SM_121a` FP4 Tensor Core (`kind::mxf8f6f4` PTX) 合流**：
   - Telemetry during `K=32` batch verify revealed that admitting cold tail experts (`exp_count == 1`) evicted all `~40 slots/layer` hot entries every round (`0.0%` inter-round hit rate!). V6 adds **Frequency-Filtered Admission** (`tc>=16` admits `ec>=3`, `tc>=4` admits `ec>=2`, streaming cold tails directly through the 2-bank double buffer).
   - Combining Frequency-Filtered Admission with our model-agnostic **`SM_121a` Blackwell FP4 Tensor Core (`kind::mxf8f6f4`) Exact Verifier** (`LLAMA_UNIT_GPU_TC_EXACT=1` default on `SM >= 12.0`, `=0` for FP32 bit-exact scalar fallback):
     - **Standalone Exact Verification (`L20`, `T=16`, full `2,304` neurons × 8 experts)**: **`74.719 ms → 2.302 ms` (`32.45×` kernel speedup!!)**, **`cos = 0.999105` -> PASS**.
     - **Full 552B E2E (`64K` ctx allocated, 3 short prompts `35–63` tok)** — reporting **both** arithmetic mean generation TPS and true aggregate E2E TPS (`sum(tokens) / sum(wall_s)`):
       - **Cached Exact MXFP4 AR (`28G` Exact Cache + 2-Bank DMA)**: `3.12` avg gen (`3.96` pk) / **`2.21` true E2E** (`156.8 GiB` NVMe)
       - **V6 Strict `K=32` (`SM_121a` Near-Exact TC, `TC=1`)**: `3.25` avg gen (`4.94` pk) / **`2.11` true E2E** (`-4.6%` true E2E vs Cached Exact AR; `149.5 GiB` NVMe; `jp_arithmetic 54/54` bit-exact, `python_algo 24/128`, `math_proof 40/128`)
       - **V6 Hybrid `M=256` (`SM_121a` TC=1 / FP32 Scalar TC=0)**: **`3.64` gen / `2.70` true E2E (`+22.2%`, `17.9 GiB` = `-88.6%` NVMe)** under TC=1, and **`4.70` gen / `3.49` true E2E (`+63.8%`, `14.2 GiB` = `-90.8%` NVMe)** under TC=0!
       - **V6 Pure H64-VQ (`48G` LRU, `64K` alloc)**: `7.28` avg gen (`8.63` pk) / **`5.06` true E2E** (`12.7 MiB` Engram only, `0 B` MoE SSD).
4. **Native Ultra-Long Context (`64K` Default, `128K–256K` Practical, up to `1M` DeepSeek)**：
   - Verified directly from GGUF headers and runtime KV allocations:
     - `DeepSeek-V4.1 (552B)`: **`45.0 MiB / 1K`** (`4K = 0.18 GiB`, `64K = 2.81 GiB`, `256K = 11.25 GiB`, native max `1,048,576`).
     - `LingSante-3.1-flash (560B)`: **`13.5 MiB / 1K`** (`64K = 0.84 GiB`, **native max `256K = 3.38 GiB`** — fits on a single 24 GB RTX 3090!).

### 3.1 Exact Effective BPW & RAM / SSD Memory Footprint (`DeepSeek-V4.1 552B`, Byte-Measured)

| Component / Format | Per-Expert / Per-Layer Size | Effective BPW (incl. Scales & Header) | Weight `w_cos` | Total Footprint (RAM / SSD) |
|---|---:|---:|---:|---|
| **H64-VQ `mode=20` (`2.0-bit`, `L00` & `L39`)** | `9,123,840 B` (`8.701 MiB/exp`) / `3.263 GiB/layer` | **`2.0625 BPW`** (`2.00` codes + `0.0625` FP16 g256 scale) | `0.9504` | `6.53 GiB` (2 layers) · `130.52 GiB` if all 40L |
| **H64-VQ `mode=15` (`1.5-bit`, `L01..L38`)** | `6,912,000 B` (`6.592 MiB/exp`) / `2.472 GiB/layer` | **`1.5625 BPW`** (`1.50` lo4+hi2 + `0.0625` FP16 g256 scale) | `0.9036` | `93.93 GiB` (38 layers) |
| **DS41 Mixed Full-RAM Pack (`2×2.0b + 38×1.5b`)** | `107,867,383,296 B` across `543.58 B` MoE params | **`1.5875 BPW`** (exact MoE effective BPW) | `0.906` avg | **`100.46 GiB` RAM** (`0 B` MoE SSD in Full-RAM mode) |
| **DS41 Exact 4-bit MXFP4 Pack (`hot-00..39.bin`)** | `7,247,757,312 B` (`6.750 GiB/layer`) | **`4.267 BPW`** (`4.00` E2M1 + `0.25` E8M0/32 + 8 KiB align) | `1.0000` (ref) | **`270.07 GiB` (`289.98 GB`) NVMe** + optional `28 GiB` Hot Cache |
| **DS41 Spine + 44-Shard GGUF (incl. 196.5B Engram)** | Spine + MLA KV (`~13.5 GiB` @ `n_ctx=64K`) | `3.84 BPW` total GGUF | — | `245.80 GiB` (`263.92 GB`) NVMe (`15.7–171 MiB/prompt` Engram) |

### 3.2 V6.0.2 Integrity Hardening: 5/5 Cold-Start Regression, 6/6 Cross-Precision KV Rollback Matrix & Real Filled-Context `4K–61K` Needle-in-a-Haystack

Following independent code & peer review, V6.0.1–V6.0.2 verified all structural integrity invariants on real `1× GB10` hardware (`n_ctx = 65536`, `Swap = 0 KiB` throughout; full raw JSON: [`v6_gb10_kv_rollback_and_filled64k.json`](../../benchmarks/kisn-v6-kit/results/v6_gb10_kv_rollback_and_filled64k.json)):

1. **Lazy-Init `residual_m` Bug Fix & `5/5` Cold-Start / Mode-Switch Regression (`ALL PASS`)**:
   - Running `CHECK_KV_ROLLBACK` caught a real state-transition bug: if a caller invoked `kisn_h64vq_set_residual_m(-1)` on a cold engine *before* the first `llama_decode()`, `ensure_initialized()` overwrote `s.residual_m` back to `LLAMA_UNIT_GPU_RESIDUAL_M=0`. Fixed via `residual_m_overridden` + `residual_m_override_raw` and logged via `effective_residual_m` & `exact_kernel_dispatches` on every JSON record.
   - **Regression Matrix (`5/5 PASS`, `Swap = 0 KiB`)**: Cold-start `M=-1` (`eff_pre=2304, eff_fin=2304, exact_dispatches=4,737,024`), cold-start `M=256` (`eff_pre=256, eff_fin=256, exact_dispatches=436,032`), and sequential dynamic switch `M=0 → -1 → 0` (`exact_dispatches = 0 → 4,748,544 → 0`, `nvme = 0.41 → 14,004.37 → 0.00 MiB`).

2. **`6/6` Cross-Precision KV Rollback Matrix (`CHECK_KV_ROLLBACK`, `n_ctx = 65536`, `n_adv = 16`, `Swap = 0 KiB`)**:
   - Every `llama_memory_seq_rm()` call in [`kisn_v6_self_crossword.cpp`](../../benchmarks/kisn-v6-kit/kisn_v6_self_crossword.cpp) checks its boolean return value fail-closed. Each test compares post-rollback re-evaluation against a zero-rollback repeatability control on the identical `T=1` path:

| Case (`Draft M → Verifier M`, `n_ctx = 65536`) | Actual `n_prompt` | No-Rollback Repeat (`cos` / `max_diff`) | Post-Rollback (`cos` / `max_diff`) | Top-1 | Rollback Time | Result |
|---|---:|---:|---:|:---:|---:|:---:|
| `M=0 → M=0` (Pure H64-VQ, `TC=0`) | `39` | `1.00000000` / `0.000` | **`1.00000000` / `0.000`** | PASS | `68.8 µs` | **PASS (Bit-Exact)** |
| `M=-1 → M=-1` (Exact FP32, `TC=0`) | `39` | `0.99971475` / `0.559` | **`0.99995143` / `0.203`** | PASS | `67.6 µs` | **PASS** |
| `M=0 → M=-1` (Strict Self-Crossword, `TC=0`) | `39` | `0.99964987` / `0.558` | **`0.99983249` / `0.456`** | PASS | `67.6 µs` | **PASS** |
| `M=0 → M=256` (Hybrid Self-Crossword, `TC=0`) | `39` | `0.98841440` / `3.207` | **`0.99070833` / `2.617`** | PASS | `68.1 µs` | **PASS** |
| `M=0 → M=-1` (Strict `SM_121a` FP4 TC, `TC=1`) | `39` | `0.99945654` / `0.626` | **`0.99996904` / `0.157`** | PASS | `67.8 µs` | **PASS** |
| `M=0 → M=0` (Filled `4.5K` Prompt, `TC=1`) | `4,508` | `1.00000000` / `0.000` | `0.99914557` / `0.713` | PASS | `78.7 µs` | **PASS** |

   - *慎重な学術的解釈*：短文（`n_prompt = 39`）の異精度切替を含む全 5 条件で、**測定されたベースライン変動（ロールバックなし再実行の誤差範囲）を超える KV 汚染は検出されず**、観測された微小変動は FP32 `atomicAdd` の非決定性と整合します（ロールバックなしより誤差が小さいケースも通常変動の範囲内であり、ロールバックが精度を改善するという主張ではありません）。また `n_prompt = 4,508` では Top-1 一致（`PASS`）を維持しつつ `max_diff = 0.713` が観測されており、長文での反復分布・逆方向切替（`M=-1 → M=0`）・連続ロールバック累積誤差は今後の継続検証対象とします。

3. **Real Filled-Context Needle-in-a-Haystack (`4/4 PASS` up to `61,230` Real Tokens, `n_ctx = 65536`, `76G H64 LRU`, `Swap = 0 KiB`)**:
   - Distinguishing **KV allocation (`n_ctx = 65536`)** from **actually filling context with real tokens**, we embedded a unique 6-digit vault passkey at 50% depth inside realistic audit log haystacks and evaluated greedy recall verbatim:

| Case (`n_ctx = 65536`, `76G H64 LRU`) | Actual `n_prompt` | Prefill (`tok/s`) | Decode (`tok/s`) | Needle (50% Depth) | `MemAvailable` / Temp | `Swap` | Result |
|---|---:|---:|---:|---|---:|---:|:---:|
| `filled_4k` *(cold LRU)* | `4,508` | `20.15` *(cold)* | **`9.66`** | `739481` verbatim | `10.39 GiB` / `49°C` | **`0 KiB`** | **PASS** |
| `filled_16k` | `18,313` | **`83.55`** | **`8.87`** | `284619` (`LOG-00226`) | `7.48 GiB` / `61°C` | **`0 KiB`** | **PASS** |
| `filled_32k` | `36,682` | **`71.75`** | **`7.29`** | `915204` (`LOG-00453`) | `7.09 GiB` / `71°C` | **`0 KiB`** | **PASS** |
| `filled_61k` | `61,230` | **`48.91`** | **`4.82`** | `461837` (`LOG-00757`) | `11.13 GiB` / `67°C` | **`0 KiB`** | **PASS** |
| `ctx_overflow_guard_69k` | `69,469 > 65,536` | — | — | `prompt_exceeds_ctx` (`0.181 s`) | `7.09 GiB` / `69°C` | **`0 KiB`** | **PASS (Fail-Closed)** |

---

## 3.5. Apple Silicon Metal H64-VQ + CLOCK-LRU & Remote Mac ↔ Home DGX Spark (Tailscale)

![Apple Silicon V6 Metal H64-VQ 552B/560B Self-Drafter: M1 Max 64 GB vs M1 Pro 16 GB](../KISNnoichigeki_V6_Apple_Silicon_Metal_Drafter.png)

V6 には CUDA（GB10 / RTX 3090–5090 / V100）だけでなく、同一バイナリフォーマット（`KISNH64V`）を Apple Silicon 統合メモリ（`MTLResourceStorageModeShared` ゼロコピー）で直接実行する **Metal エンジン (`unit_metal_v6_h64vq_lru.mm`)** も同梱しています。全層を単一 `MTLCommandBuffer` へ投入する実推論同等計測（`GPUEndTime - GPUStartTime` 実測）と、macOS UBC キャッシュを完全無効化した **`F_NOCACHE` 実 NVMe 読込計測**を **Apple M1 Max 64 GB** と **Apple M1 Pro 16 GB** の 2 機種で完走・検証しました（全 6 構成 `PASS`）。

### 実機検証結果（Apple M1 Max 64 GB `400 GB/s` · `maxWorkingSet=51.84 GiB, maxBuf=38.88 GiB` / M1 Pro 16 GB `200 GB/s`）

| Device | Target Model & Mode | CPU Ref Cos / LRU Reload Diff | Full-Model Single-CB (100% UMA) | Effective Metal BW | `F_NOCACHE` Real NVMe | 95%-Hit LRU + 5% NVMe |
|---|---|---:|---:|---:|---:|---:|
| **Apple M1 Max 64 GB** | **DeepSeek-V4.1 552B (`2.0-bit`, 40L)** | **`1.000000` / `0.00e+00`** | **`18.2 ms`** (`GPU 17.9 ms` → **`54.8 tok/s` FFN**) | **`160.1 GB/s`** | `1.60 ms/exp` (`5.71 GB/s`) | **`43.8 ms` (`22.8 tok/s` FFN)** |
| **Apple M1 Max 64 GB** | **DeepSeek-V4.1 552B (`1.5-bit`, 40L)** | **`0.999999` / `0.00e+00`** | **`25.3 ms`** (`GPU 24.9 ms` → **`39.5 tok/s` FFN**) | **`87.4 GB/s`** | `1.31 ms/exp` (`5.28 GB/s`) | **`46.3 ms` (`21.6 tok/s` FFN)** |
| **Apple M1 Max 64 GB** | **LingSante-3.1-flash 560B (`2.0-bit`, 68L)** | **`1.000000` / `0.00e+00`** | **`15.6 ms`** (`GPU 15.2 ms` → **`64.3 tok/s` FFN**) | **`141.8 GB/s`** | `0.85 ms/exp` (`4.80 GB/s`) | **`38.5 ms` (`25.9 tok/s` FFN)** |
| **Apple M1 Max 64 GB** | **MLX External Drafter (`Qwen3-30B-A3B-4bit`, Live E2E)** | 3 V6 Prompts (same suite) | **`52.43 avg / 53.29 peak tok/s` (Full E2E)** | — | — | `19.1 ms/tok` E2E |
| **Apple M1 Pro 16 GB** | **DeepSeek-V4.1 552B (`2.0-bit`, 40L)** | **`1.000000` / `0.00e+00`** | **`34.6 ms`** (`GPU 34.2 ms` → **`28.9 tok/s` FFN**) | **`84.4 GB/s`** | `1.60 ms/exp` (`5.72 GB/s`) | **`60.1 ms` (`16.6 tok/s` FFN)** |
| **Apple M1 Pro 16 GB** | **DeepSeek-V4.1 552B (`1.5-bit`, 40L)** | **`0.999999` / `0.00e+00`** | **`49.2 ms`** (`GPU 48.7 ms` → **`20.3 tok/s` FFN**) | **`45.0 GB/s`** | `1.38 ms/exp` (`5.00 GB/s`) | **`71.3 ms` (`14.0 tok/s` FFN)** |
| **Apple M1 Pro 16 GB** | **LingSante-3.1-flash 560B (`2.0-bit`, 68L)** | **`1.000000` / `0.00e+00`** | **`29.5 ms`** (`GPU 29.0 ms` → **`33.9 tok/s` FFN**) | **`74.8 GB/s`** | `0.85 ms/exp` (`4.79 GB/s`) | **`52.5 ms` (`19.0 tok/s` FFN)** |

- **64 GB M1 Max の核心的発見**：`maxWorkingSet = 51.84 GiB / maxBuf = 38.88 GiB` により **552B 2-bit/1.5-bit のホット Expert プールを単一ゼロコピー `MTLBuffer` へ常駐**でき、2-bit FFN は **`54.8 tok/s`（100% UMA）/ `22.8 tok/s`（95% LRU + 実 NVMe）** と、同機上の **30B MLX 4-bit 外部ドラフター（`52.43 tok/s` E2E）と同格の速度帯**に到達しました。
- **外出先 Mac ↔ 自宅 DGX Spark（Tailscale 疎結合）**：Crossword 方式では `100〜500` トークンごとに `~1 KB` のトークン ID 列しか往復しないため、外出先 5G/Wi-Fi（RTT 50 ms）でも実質遅延は **`~0.1 ms/tok`**。Cloudflare Zero Trust は Web 玄関（Open WebUI / モニタ）に維持しつつ、API／生 TCP バックエンド直結には **Tailscale（WireGuard P2P・100 秒タイムアウト制限ゼロ）** の併用を推奨しています。

---

## 4. Resource-Selecting Local-LLM Guided Install Kit (`kisn_v6_installer.py`)

For GitHub developers, V6 ships a zero-dependency installer ([`kisn-v6-kit/README.md`](../../benchmarks/kisn-v6-kit/README.md)) that:
1. Automatically probes GPUs (`SM_70..121`, UMA vs PCIe, busy VRAM), Apple Silicon Metal UMA, RAM (`Swap = 0 B`), NVMe, CUDA `nvcc`, GCC compatibility (auto-inserts `-ccbin /usr/bin/g++-13` on GCC 14/15), and `liburing` (auto-falls back to 16-thread `pread`).
2. Accepts explicit resource budgets via CLI or natural-language guide powered by any lightweight local LLM (`Qwen3-4B` / `Qwen2.5-3B` via localhost HTTP or `llama-cli`, with offline parser fallback).
3. Supports all 5 V6 execution modes: **`pure_h64vq` (default everyday zero-SSD)**, **`external_drafter` (88.7 avg / 148.7 peak verify)**, **`metal_mac_drafter` (64 GB Mac + Tailscale ↔ Home DGX Spark)**, **`hybrid_m256`**, and **`strict_lossless`**.
4. **Never runs LLM-generated shell commands** — validates typed JSON preferences against physical VRAM/RAM/thermal invariants (auto-upgrading `f16 → q8_0` KV if needed, or rejecting impossible configs with exact safe max `ctx`), and emits clean, reviewable scripts (`install_kisn_v6.sh`, `build_v6.sh`, `convert_model_v6.sh`, `launch_v6_engine.sh`, `self_test_v6.sh`) for the user to inspect and execute.

> *運用メモ: 著者の環境では ThinkStation PGX に外部ファンを使用しています。その他の環境での高効率な GPU 運用の熱的影響は未検証のため、環境次第で `--quiet` オプションをご利用ください。*

---

## 4.5. Related Work & Positioning / 先行研究との位置づけ

Self-Crossword and H64-VQ sit alongside three major recent works in low-bit quantization and self-speculative decoding:

| Prior Work | Venue | Core Idea | Relationship & KISNnoichigeki V6 Distinction |
|---|---|---|---|
| **QuIP#** (Tseng et al.) | ICML 2024 | Randomized Hadamard incoherence processing + lattice vector quantization (2-bit) | H64-VQ adopts the same Hadamard-rotation + low-bit VQ family, optimized into a hardware-friendly 64-dim FWHT + 4-dim FP16 LUT (`1.5625 / 2.0625 BPW`) that runs identically across Blackwell CUDA (`SM_121a`), older CUDA (`SM_70/86`), and Apple Silicon Metal (`KISNH64V`). |
| **QuantSpec** (Tiwari et al.) | ICML 2025 | Self-speculative decoding using quantized weights of the same model + hierarchical KV quantization | Shares the self-speculative same-model drafting principle; V6 extends it to **552B–560B sparse MoE** under severe single-box 128 GB memory constraints where full 4-bit weights (`270 GiB`) cannot fit in RAM and must stream from NVMe. |
| **QSpec** (Zhao et al.) | EMNLP 2025 | Low-precision draft + high-precision verification with shared weights & shared KV cache | Directly aligned with V6 Self-Crossword's shared-spine / shared-KV architecture; V6 uniquely integrates **cross-token max-activation shared Exact residual selection (`Hybrid M=256`, cutting NVMe I/O by `88.6%–90.8%` while improving True E2E TPS)**, **2-bank `io_uring`/GPU DMA overlap + frequency-filtered Exact caching**, **Blackwell native `SM_121a` FP4 Tensor Core (`mxf8f6f4`) verification**, and **cross-platform CUDA + Metal binary compatibility** on single-node consumer hardware. |
| **Deja Vu** (Liu et al.) | ICML 2023 | Union Contextual Sparsity (batch union of active MLP neurons / heads) | Established the batch-union sparsity principle; KISN V6 does not claim Grouped GEMM or batch union itself as novel, instead introducing **H64-VQ LUT-decode-amortized tiled kernels** (hoisting FP16 codebook dequantization outside the multi-token loop, `kGuTileM=4 / kDnTileM=8`) and **shared max-activation Top-M Exact residual promotion**. |
| **Klotski** (2025) / **MoE-Infinity** (2024) / **Self-Consistency** (2022) | 2022–2025 | Multi-batch MoE I/O scheduling, expert caching, and multi-path reasoning | KISN V6 combines ultra-low-bit MoE weight/decode reuse with **same-problem multi-path reasoning (`B=16`)** on a single 128 GB node — where shared context across reasoning paths increases expert overlap. Controlled ablations (*unrelated 16 prompts vs same-problem 16 paths*, *Batch-Union ON vs OFF*, *B=1..32 scaling*, *DRAM read bytes*, *per-token vs shared Top-M*) are planned as follow-up work. |

---

## 5. Open Optimization Targets (MIT Community PR Welcome) & Official V6.x Roadmap

V6.0 ships under the **MIT License** with clean architectural hooks for high-impact follow-ups (both community PRs and official V6.x updates):

1. **8 KiB Unit-Level Exact Cache for `Hybrid M=256` (`unit_gpu_v6_h64vq_lru.cu`)**:
   - Currently `exact_pool` caches full `18 MiB` experts (`2,304` neurons). Switching to an `8 KiB` neuron-unit CLOCK-LRU (`135 MiB` index table for all `40×384×2304` neurons) fits **`93–100%` of all Top-256 active Exact MXFP4 neurons across the entire 552B model inside `28–30 GiB` DRAM** — lifting `Hybrid M=256` from `~4–6 tok/s` toward **`15–20 tok/s` (near-zero SSD)**!
2. **MTP / DFlash2 / Suffix-Automaton Lookahead on the 2-bit Self-Drafter**:
   - Single-box `22.1 tok/s` is currently `T=1` LPDDR5X bandwidth-bound; verifying `2–4` lookahead tokens per 2-bit weight load via Batch-Union unlocks **`35–45 tok/s` standalone `B=1`** on 1× GB10.
3. **`ggml-metal` Full-Graph Integration (`unit_metal_v6_h64vq_lru.mm`)**:
   - Standalone Metal kernel (`54.8 tok/s` FFN / `160.1 GB/s` on 64 GB M1 Max, binary-compatible with CUDA `KISNH64V`) is ready to wire directly into `llama.cpp` `ggml-metal` for full E2E Mac self-drafting.
4. **Inline Speculative IME Streaming UI (UI-Integrated Speculative Decoding)**:
   - Brings Japanese IME-style inline composition to **Remote Mac (2-bit / 1.5-bit local draft) ↔ Home DGX Spark (Exact-MXFP4 backend over Tailscale)**:
     - **Unconfirmed span (underlined)**: local Mac streams immediately at **0 ms network TTFT**.
     - **Confirmed span (solid text)**: home DGX Spark locks verified chunks asynchronously over Tailscale.
     - **Seamless live rewrite**: if Exact verification corrects a token, the UI smoothly rewrites from that exact position and rewinds local KV automatically.
