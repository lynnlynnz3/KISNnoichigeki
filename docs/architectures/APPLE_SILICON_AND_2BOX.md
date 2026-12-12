# Architecture Track 3: Apple Silicon Mac (`64 GB+` UMA) & Mac + DGX Spark 2-Box

This guide covers two Apple Silicon Unified Memory architectures cleanly separated from single-Spark standalone and legacy discrete-PC setups:
1. **Standalone `64 GB` Apple M1 Max Native 552B Metal E2E (`V6.1`)** — running 552B `DeepSeek-V4.1` natively in Metal without needing a 256 GB Mac Studio.
2. **2-Box Mac Drafter ↔ 1× DGX Spark 4-Bit MXFP4 552B Verifier (`V5.1`–`V6.1`)** — pairing a silent 64 GB Mac (`Qwen3-30B-A3B-4bit` MLX) over ordinary 1GbE LAN with an authoritative 4-bit MXFP4 552B verifier on 1× DGX Spark.

![2-Box External Drafters B=1: Fast 30B MLX vs V6.1 Same-Brain 552B Metal <-> 1x GB10](../KISNnoichigeki_V61_External_Drafter_Comparison.png)

---

## 1. Standalone `64 GB` Apple M1 Max — Native 552B Metal E2E (`V6.1.0`)

- **Speed**: Warm **`6.14 agg dec / 5.42 E2E tok/s`** (`7.70` JP / `8.78` peak), cold boot **`4.6–7.2 s`** (`5.70 GiB` Spine + `34 GiB` local NVMe `F_NOCACHE` LRU, `89–98%` hit, **`5/5 (100%)` PASS**) — running a 552B MoE in **1/4 the RAM** of a 256 GB Mac Studio.
- **Chart**: [`KISNnoichigeki_V61_Apple_Silicon_Metal_E2E.png`](../KISNnoichigeki_V61_Apple_Silicon_Metal_E2E.png)
- **Raw JSON**: [`v61_metal_ds41_e2e_34g_bench.json`](../../benchmarks/kisn-v6-kit/results/v61_metal_ds41_e2e_34g_bench.json)
- **Code**: `benchmarks/kisn-v6-kit/` (`unit_metal_v6_h64vq_lru.mm`, `extract_ds41_spine_gguf.py`, `serve_engram_rows_v6.py`, `patch_v61_metal_e2e.py`)

---

## 2. 2-Box: Mac 4-Bit 30B MLX Drafter ↔ 1× DGX Spark 4-Bit MXFP4 552B Verifier

> **Important Clarification:** The **`35.4–40.4 tok/s`** Mac + Spark mode drafts with **`Qwen3-30B-A3B-4bit`** (MLX) on the Mac and verifies every token in one batched pass against **4-bit MXFP4 552B** on the DGX Spark (NOT 1.59-bit!).

| 2-Box Configuration (`64 GB Mac` + `1× GB10`, 1GbE LAN, `Swap = 0 B`) | Speed (`B=1` E2E) | Standard-16 Accuracy | Notes & Full Report |
|---|---:|---|---|
| **V6.1 / `R862` Relaxed Crossword (Max Throughput)** | **`35.4 agg` (`36.5` avg / `40.4` pk)** (552B verify `88.7–236.9 tok/s`) | **`15/16`** (`HumanEval 4/4`, `GSM8K 4/4`, `MMLU 7/8`) | [Setup Guide](../MAC_MLX_PLUS_DGX_SPARK_AND_SM121_MXFP4_PTX.md) · [`v6_m1max_gb10_link_bench.json`](../../benchmarks/kisn-v6-kit/results/v6_m1max_gb10_link_bench.json) |
| **V5.3 Full Parallel + Early Abort + 3C + `KV=1`** | `7.32` Std-16 E2E (`+13.1%` vs Pure AR), `12.66` Hard-16 E2E | **`15/16`** (`HumanEval 4/4`, `GSM8K 4/4`, `MMLU 7/8`) | `37/37 (100%)` `KV=1` reuse · [V5.3 Report](../V5_3_PARALLEL_PREFILL_EARLY_ABORT_AND_ABLATION.md) |
| **V5.1 Strict Adaptive Escalation (Branch 3A)** | `4.73` avg / `14.43` pk E2E | **`16/16 (100%)`** | Rescues 30B's lone `MMLU_machine_learning` error via 552B AR · [V5.1 Report](../V5_1_ADAPTIVE_3BRANCH_AND_4ARM_AUDIT.md) |
| **V6.1 Same-Brain 552B Metal Drafter ↔ 1× GB10 552B** | `4.22` agg / `5.60` pk E2E (verify `267.4` pk) | `3/4` exact (`4/4` 0-wrinkle)* | \*Honest audit: 1.59-bit `jp_arithmetic` had a `120/80=15` slip · [`v61_same_brain_mac_metal_gb10_link.json`](../../benchmarks/kisn-v6-kit/results/v61_same_brain_mac_metal_gb10_link.json) |

---

## 3. Small-Office Hub-and-Spoke Sovereign AI Appliance

Multiple lightweight desk Macs/PCs (local Vision / Screen-Op / fast 4-bit edge drafters) can share a single **1× DGX Spark Authoritative 552B MXFP4 Core** over ordinary 1GbE LAN or Tailscale, sending only `~1 KB` token drafts while keeping centralized audit logs and `64K` filled-context reporting strictly on-premise. See [`docs/versions/V6_UNIVERSAL_SELF_DRAFTER_AND_INSTALL_KIT.md`](../versions/V6_UNIVERSAL_SELF_DRAFTER_AND_INSTALL_KIT.md) for details.
