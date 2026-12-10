# KISNnoichigeki V6 — Model-Agnostic 2-bit Self-Drafter + Exact-MXFP4 Verifier & Resource-Selecting Install Kit

> **Navigation:** **[⬆️ Top (`README`)](../../README.md)** · **[📦 V6 Install Kit (`kisn-v6-kit/`)](../../benchmarks/kisn-v6-kit/README.md)** · **[V5.3](../V5_3_PARALLEL_PREFILL_EARLY_ABORT_AND_ABLATION.md)** · **[V5](V5_DS41_510B_AND_KIMI_2.78T_REPORT.md)** · [V4](V4_RDMA_2.78T_AND_GB10_NVFP4.md) · [V3](V3_PARALLEL_SOT_MULTI_V100_GB10.md) · [V2](V2_DISCRETE_FP8_AND_MULTIMODEL_ORCHESTRA.md) · [V1](V1_SINGLE_NODE_UMA_AND_HETEROGENEOUS_MOE.md)

*単一バイナリで任意の 64 次元整合 MoE モデル（**DeepSeek-V4.1 552B**・**LingSante-3.1-flash 560B** 等）を **DGX Spark (GB10 UMA)** および **単一 RTX 3090 / 4090 / 5090 (24–32 GB PCIe)** 上で `64K〜256K（最大 1M）` コンテキスト・`Swap = 0 B` で駆動する V6 統一推論エンジン＆自動インストールスクリプト生成キット*

---

## 1. Transparent Scientific Disclosures / 誠実な技術区分

- **4 つの実行モードを明示分離（同じプロセス・追加 RAM 0 B でリクエスト単位切替）**：
  1. **`V6 Strict Lossless` (`M = -1`, 100% Exact MXFP4 Verifier, Top-1)**：数学的に完全無劣化の厳密検証経路。実測で **`150/150` 連続トークン完全一致（`EXACT_EQUAL = True`）**、単一頭脳 2-bit 自己ドラフターによる **`71〜98%` 厳密 Top-1 採択率**を確認済み（※FP32 `atomicAdd` 順序差による極微小ロジット同点での書式揺れは別記・正直に開示）。
  2. **`V6 Hybrid Exact-Residual` (`M = 256`)**：2-bit H64-VQ を全ニューロン背景として活かしつつ、活性上位 256 ニューロンのみ 4-bit Exact MXFP4 で厳密置換。NVMe 読込を **`1/17〜1/37`** に削減しつつ高精度を維持（`GPQA-Diamond 4/4 = 100%`, `AIME24_01 PASS`）。
  3. **`V6 Pure H64-VQ LRU` (`M = 0`)**：ウォーム後 **SSD MoE 読込ゼロ（`0 B`）** の 2-bit 自己ドラフター単体高速モード。
  4. **`Batch-Union Weight-Reuse B=16 Ensemble`**：1 回の重みロードを 16 本の多視点・選択肢シャッフル推論で共有（`70.55 tok/s` 集約・Hard-8 正答率 `3/8 → 4/8`・正解時確信度 **`93.8%`** vs 不正解時 **`0.0%`**）。
- **未完了・継続計測項目の明示**：
  - 本リリース（V6.0）の主力 E2E 実測は **DeepSeek-V4.1 552B**（DGX Spark GB10 1 台）および **Apple Silicon Metal V6 カーネル＋CLOCK-LRU（M1 Max 64 GB / M1 Pro 16 GB）＋ M1 Max MLX 30B 外部ドラフター実測**です。
  - **LingSante-3.1-flash 560B** は単一バイナリのモデル非依存性実証（CUDA `0.218 ms / diff=0.00e+00`、Metal M1 Max `15.6 ms (64.3 tok/s FFN) / diff=0.00e+00`、単層 `L04` 忠実度 `wg_cos=0.9504, e0_y_cos=0.8589`、および単一 RTX 3090 `R853` 実測 `3.52 avg / 3.88 peak tok/s`）まで完了済みで、全 68 層フル変換・RTX 3090 V6 E2E 差替えは後続アップデートで反映します。

---

## 2. Cross-Kernel & Cross-System Benchmark Comparison / 他カーネル・システムとの比較

![552B-560B Frontier MoE Cross-Kernel and Cross-System Comparison](../KISNnoichigeki_V6_Cross_System_Comparison.png)

| System / Kernel | Hardware & RAM | Target Model & Precision | Measured Speed (`B=1` unless noted) | Context / Notes |
|---|---|---|---:|---|
| **Vanilla `llama.cpp` (`mmap`)** | 1× 128 GB Box | 552B / 560B 4-bit MXFP4 (`341 GiB`) | **OOM / `~0.3–0.4 tok/s`** | Page-cache thrashing on 128 GB host |
| **Mac Studio 256 GB (MLX 2-bit)** | 256 GB UMA (`2×` RAM) | 510B–552B Heavy 2-bit | `9.5 tok/s` | Community ref (`llmspeed.dev`), requires 256 GB |
| **Single RTX 5090 + 128 GB RAM** | 32 GB VRAM PCIe | 510B–552B Cold Offload | `5.1–20 tok/s` | Community ref, 32 GB VRAM |
| **2× DGX Spark (`MixedQ2`)** | 256 GB UMA (2 Nodes) | 510B–552B 2-bit Quant | `10–20 tok/s` | Community ref, requires 2 nodes |
| **KISN V1/V3 (`R859c` Pure AR)** | 1× GB10 (`117 GiB`, `Swap=0 B`) | 510B MXFP4 (`M=768` neuron-packed) | `15.2 avg / 18.6 peak tok/s` | `9/9` exact, single node |
| **KISN V2 (`R851c` Pure AR)** | 2× RTX 3090 + 128 GB DDR4 | 510B Lossless FP8-down | `15.8 avg / 18.6 peak tok/s` | `9/9` exact, discrete PCIe |
| **KISN V5.3 / V6 External Drafter (`+ Mac MLX`)** | 1× GB10 (`60–68G` Arena) + M1 Max 64 GB MLX | 552B `R862` Full-TC PTX Verify | **Cold `13.4` (`19.9` pk) / Warm `36.5` (`40.4` pk) tok/s E2E** (Verify up to **`236.9 tok/s`**, `46°C / 19.1 W`) | 1GbE LAN OK, live 552B sniper patch (`minimizes→transforms`), `Swap = 0 B` |
| **🆕 KISN V6 Full-RAM H64-VQ (`1× GB10`)** | **1× GB10 (`100.5 GiB` RAM, `Swap=0 B`)** | **552B 1-Proc Everyday Mode (`M=0`, 0 SSD MoE)** | **`22.12 avg / 22.68 peak tok/s`** | **Standard-16 `16/16 (100%)` PASS! Beats 2× GB10 & 256 GB MLX 2-bit on 1 box** |
| **🆕 KISN V6 LRU (`1× GB10`, 64K ctx)** | **1× GB10 (`48G H64 + 28G Exact`, `Swap=0 B`)** | **552B Universal 1-Proc (Model-Agnostic)** | **Exact AR `2.85` (`3.44` pk) · Hybrid `3.76` (`4.85` pk) · Pure `7.25` (`8.82` pk) tok/s** | **`64K` ctx, zero external drafter, `-95%` NVMe in Hybrid** |
| **🆕 KISN Batch-Union `B=16`** | **1× GB10 (`117 GiB`, `Swap=0 B`)** | **552B 16-Path Parallel Ensemble** | **`70.55 tok/s` aggregate** (`58–73` range) | 16 perspectives × option shuffle, `conf 93.8% vs 0%` |
| **KISN `R853` on `1× RTX 3090`** | **1× RTX 3090 (`24 GB`) + 74.5 GB DDR4** | **560B `LingSante-3.1-flash`** | **`3.52 avg / 3.88 peak tok/s`** (`~9×` vs mmap) | Single 24 GB GPU, `Swap = 0 B` *(V6 E2E pending 68L pack)* |
| *Mac Studio M3 / M5 Ultra 512 GB* | *512 GB UMA (`~$9.5k–$10k+`)* | *510B Q3/Q4 Full RAM* | *`45–53` / `50–78 tok/s`* | *4.4× RAM hardware reference* |
| *Cloud / Datacenter (`8× H100`)* | *640 GB HBM3 (`~$250k+`)* | *vLLM / SGLang FP4/FP8* | *`102–145+ tok/s`* | *Datacenter reference* |

---

## 3. DGX Spark (1× GB10) Same-Model 552B Speedup & NVMe Reduction

![DGX Spark 1x GB10 Same-Model 552B V6 Throughput vs NVMe Reduction](../KISNnoichigeki_V6_GB10_Ablation_and_NVMe.png)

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
     - **Full 552B E2E (`64K ctx`)**: **`V6 Strict K=32` jumped from `1.74 → 3.25 avg / 4.94 peak tok/s` (`+87%`!)**, beating even **Cached Exact AR (`3.12 avg / 3.96 peak`)** while reading **less NVMe (`149.5` vs `156.8 GiB`)** — including **`jp_arithmetic = 4.94 tok/s (1.25× vs Cached Exact AR, 54/54 EXACT=True)`** and **`python_algo = 2.65 tok/s (1.14× vs Cached Exact AR, acc=83.1%)`**!
4. **Native Ultra-Long Context (`64K` Default, `128K–256K` Practical, up to `1M` DeepSeek)**：
   - Verified directly from GGUF headers and runtime KV allocations:
     - `DeepSeek-V4.1 (552B)`: **`45.0 MiB / 1K`** (`64K = 2.81 GiB`, `256K = 11.25 GiB`, native max `1,048,576`).
     - `LingSante-3.1-flash (560B)`: **`13.5 MiB / 1K`** (`64K = 0.84 GiB`, **native max `256K = 3.38 GiB`** — fits on a single 24 GB RTX 3090!).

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
