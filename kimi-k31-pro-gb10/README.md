# KISNnoichigeki `KTR4` & `V7` — Kimi-K3.1-Pro (2.78T) Inference Engine

← [Repository Home](../README.md) · 🇯🇵 [日本語解説ガイド](../README_JA.md) · [V100+3090 PC 導入ガイド](../docs/KIMI_K31_PRO_ON_V100_3090_PC_GUIDE_JA.md) · [日本語アーキテクチャ図解](../docs/KTR4_ARCHITECTURE_JA.md) · [`ds41-trellis-v2` (`DeepSeek-V4.1` 552B `KTR4`/`KTR3`)](../ds41-trellis-v2/README.md) · [`V6` Series](../docs/V6_SERIES.md)

## New: `KTR4` (`ECC-KTR4` — Automaton-Embedded Zero-Rollback HARQ, Experimental Selective Re-Verification)

`KTR4` embeds Type-II HARQ soft-decision logit margin checking directly inside the **C++ Product Automaton** verification loop (`guard_and_verify_tree` → `KimiKtr4EccController` → `commit_tree_path`), delivering **0 KV rollbacks**, **live dynamic policy mutation (`update_policy()`)**, and **extensible external dictionary / DB / EHR adapters (`adapter_callback`)**:
- **Gate-1 Verified**:
  - [`src/test_kimi_ktr4_automaton_ecc.py`](src/test_kimi_ktr4_automaton_ecc.py) passes **12/12** invariants (default OFF opt-in, `PROSE_BODY` vs `CODE_SYNTAX`/`FACT_LOCK` thresholds, zero-exposure skip, 4096-entry SplitMix64 2-gram flip memory, live dynamic `update_policy()` + clamping, strict separation of round-level `rounds_with_top1_change` vs token-level `token_top1_disagreements`, opt-in `--ktr4-strict-digits` protection inside prose, and `build_ktr4_strict_digit_token_ids` on `PureTiktokenBPE`).
  - [`src/test_kimi_v7_spine_fast_gemv_gate1.py`](src/test_kimi_v7_spine_fast_gemv_gate1.py) passes **34/34** (`17/17` on `RTX 3090 sm_86` + `17/17` on `Tesla V100 sm_70`, `-Wall -Wextra -Werror` 0 warnings, `cos = 1.00000000`, `relL2 <= 3.07e-7`, `bit_diffs = 0`): `NVFP4 12288×7168` **`1.44×`** (`3090`, `489 GB/s`) / **`1.48×`** (`V100`), `NVFP4 576×7168` **`1.53×`**, `MXFP8 7168×3584` **`1.70×`** (`3090`) / **`1.59×`** (`V100`), `INT8`/`BF16`/`FP32` **`1.18–1.37×`**.
  - [`src/test_kimi_v7_ktr4_full_sq4_overlay_gate1.py`](src/test_kimi_v7_ktr4_full_sq4_overlay_gate1.py) passes **7-GPU `TEST 1A..3D`** on real `6× V100 + 2× 3090` silicon: `TEST 3C` Rank-Windowed `lowbit` Full-SQ4 (`skip_v8mb=1, min_w_share=0.05`) cuts 1-layer warm verify from `50.12 ms → 2.19 ms (~202 ms/92L, 22.9× faster)` with `all-V8MB short-circuit max_diff = 0.00e+00`, and `TEST 3D` proves zero cold-tail digging (`top-4 V8MB + 12 plain-SQ2 tail -> full_sq4 lookups = 0`).
  - [`src/test_kimi_v7_automaton_drafter_cpu.py`](src/test_kimi_v7_automaton_drafter_cpu.py) passes **13/13** (including UTF-8 multi-byte & 12-token Anti-Echo DFA fix).
  - [`src/test_kimi_v7_pipeline_cloop_gate1.py`](src/test_kimi_v7_pipeline_cloop_gate1.py) passes **2/2** Multi-GPU Pipeline Spine C++ `c_loop` invariants (3-GPU 93-layer owner routing & boundary handoff + real-silicon `RTX 3090 <-> RTX 3090` `NV4` NVLink P2P DMA and `RTX 3090 <-> Tesla V100` `alloc_kv_kda_states=0` cross-GPU `h_cur` & `aux_hidden` transfer `max_diff = 0.0e+00`).
  - [`src/test_kimi_v7_gpu_gqa_p2p_gate1.py`](src/test_kimi_v7_gpu_gqa_p2p_gate1.py) passes **Gate-1A + Gate-1B** on real `6× V100 + 2× 3090` silicon ([`results/orchestra_8gpu_gate1_gpu_gqa_p2p.json`](results/orchestra_8gpu_gate1_gpu_gqa_p2p.json)):
    - **Gate-1A (`KIMI_V7_DSPARK_GPU_ATTN=1` GPU Online-Softmax GQA Drafter)**: single-layer `seq=720+16` `max_diff = 3.43e-7` (`causal=0`) / `4.47e-7` (`causal=1`, `cos = 1.00000000`); 5-layer `DFlash2-b16` **`198.36 ms → 20.93 ms` (`9.48×` at `ctx=428`)** and **`332.74 ms → 21.62 ms` (`15.39×` at `ctx=720`, `cos = 1.0000001`, `16/16` Top-1, `100.0%` exact `draft_adaptive_tree` `tb=8/16` match)**.
    - **Gate-1B (`KIMI_V7_MOE_P2P_REDUCE=1` 2-Island P2P MoE Reduce)**: auto-detects `[island0: gpu0 gpu1 (3090 NV4)]` and `[island1: gpu3..7 (V100×5)]`, exact `double` parity (`max_diff <= 1.49e-8`, `cos = 1.00000000` across all 10 `(T, K)` shapes); at `100%` HBM2 SQ2 hit, parallel pinned D2H (`1.232 ms/L` at `T=16, K=12`) outperforms PCIe 4:1 V100 P2P fan-in (`1.931 ms/L`), so `KIMI_V7_MOE_P2P_REDUCE` defaults to `0` (opt-in for SXM2/NVLink rigs) while Spine `3090↔3090 NV4` P2P DMA stays automatic.
- **Zero-Rollback Tree Rewind Invariant**: Fixed uncommitted speculative tree re-verification in `kimi_v7_fast_engine.cu` so consecutive uncommitted tree calls (draft tree → KTR4 `k=16` re-verify → `commit_tree_path`) automatically rewind DSA KV slots (`dsa_tree_prev_len`) and KDA snapshot base (`snap_ctx_len`) in-place at `0 ms` cost with zero leaked draft tokens, and guarded `refresh_aggregated_dspark_top_pages` against empty Indexer snapshots on non-Indexer DSA layers.
- **Verification Contract & Escalation Tiers (Important Disclosure)**:
  - `--ktr4-verify-active-k 16 --ktr4-verify-fine-m 0` upgrades `k=8 → k=16` routing **still in 2-bit SQ2** (with quantized Spine); `--ktr4-verify-fine-m 256` (or `512`) further adds partial 4-bit SQ4 residual refinement (`8.3%–16.7%` of `3,072` neurons). Both modes are higher-fidelity **approximate** verifiers rather than bit-exact NVFP4. For selective escalation against full 4-bit MXFP4 weights on DS41 (`552B`), see [`../ds41-trellis-v2/`](../ds41-trellis-v2/README.md).

### Deployment Targets (Dual `2× 4TB DGX Spark` · `V100×N + RTX 3090×N` Standalone PC · `10GbE` Cluster Blueprint)

1. **Loosely-Coupled Heterogeneous PC Cluster (`10GbE` Near-Memory MoE RPC — Architecture Blueprint, Untested On-Site)**:
   - Runs `2.78T` Kimi across asymmetric leftover PCs (e.g., `32×` `8 GB GPU + 32 GB DRAM` = `256 GB` VRAM + `1 TB` DRAM on standard `10GbE`) by shipping only `14 KiB`/token FP16 activations (`~33.8 ms/round` single-hop wire baseline for `92L × T=16` over `10GbE`, scaling with per-layer worker fanout) instead of `8.86 MiB` expert weights (`~1,000×` less traffic). Stronger nodes host Spine + hot experts; commodity nodes host warm/cold & KTR4 verification shards.
2. **Dual `2× 4TB DGX Spark` (`256 GB` UMA, `200GbE` QSFP, Whisper-Quiet `~90W`)**:
   - Install (both Sparks): [`./install_kimi_ktr4_dgx_spark.sh`](install_kimi_ktr4_dgx_spark.sh) (builds all 5 native libs + `kimi_v7_rdma_server` + generates `kimi_ktr4_server.py` + `10/10` KTR4 & `12/12` Automaton Gate-1).
   - Launch: [`./run_kimi_ktr4_dual_dgx_spark.sh`](run_kimi_ktr4_dual_dgx_spark.sh) (`ROLE=backing` on Spark #2 + `ROLE=compute` on Spark #1).
3. **`V100×N + RTX 3090×N` Standalone Multi-GPU PC (`144–176 GiB` VRAM + Host DRAM + Local NVMe RAID — Zero `100GbE` Required)**:
   - Install (verified on real CUDA 12.4 `sm_70;sm_86` silicon — all 5 libs + `10/10` KTR4 + `12/12` Automaton PASS): [`./install_kimi_ktr4_4xv100_32g_2x3090.sh`](install_kimi_ktr4_4xv100_32g_2x3090.sh)
   - Launch **`6× V100 16GB + 2× RTX 3090 24GB` (`144 GiB` VRAM — Verified Live on Real Silicon)**: [`./run_kimi_ktr4_6xv100_16g_2x3090.sh`](run_kimi_ktr4_6xv100_16g_2x3090.sh) (`93/93` `balanced` Spine across `2×3090 + 1×V100`, `9,631` VRAM + `10,000` DRAM = `19,631` SQ2 experts, full `k=16` uniform, GPU GQA, Auto-AR, `PREFILL_MAX_COLD=4`).
   - Launch **`8× V100 16GB + 2× RTX 3090 24GB`** (`7.2 TB/s` HBM2 + `1.87 TB/s` GDDR6X): [`./run_kimi_ktr4_8xv100_16g_2x3090.sh`](run_kimi_ktr4_8xv100_16g_2x3090.sh) (`~13,000` SQ2 LRU + `128 GB` DRAM Tier-2 + local NVMe RAID).
   - Launch **`4× V100 32GB + 2× RTX 3090 24GB`**: [`./run_kimi_ktr4_4xv100_32g_2x3090.sh`](run_kimi_ktr4_4xv100_32g_2x3090.sh) (`MOE_DRAM_SQ2_SLOTS=20000/48000/70000` scales up to 100% Zero-SSD SQ2 on 768 GB–1 TB DRAM servers).

#### Verified Live Standalone Multi-GPU `KTR4` Measurement (`6× V100 16GB + 2× RTX 3090`, `144 GiB` VRAM, Local NVMe RAID, Zero `100GbE`)

Measured live in a multi-node Japanese conversation pairing **`Kimi-K3.1-Pro (2.78T)` `KTR4` on Orchestra (`6× V100 16GB + 2× RTX 3090`)** with **`DeepSeek-V4.1-Flash (552B)` `KTR4 v3.2` on `1× DGX Spark`** via [`../scripts/kimi_ds41_oyako_chat.py`](../scripts/kimi_ds41_oyako_chat.py):

| Configuration (`6× V100 16GB + 2× 3090`, Zero `100GbE`) | Spine Residency | SQ2 Residency & Hit | Prefill (Cold / Prefix-Cached) | Decode / E2E (Multi-Turn) | `KTR4` Verify Latency & Counters | Raw Auditable Logs |
|---|---|---|---:|---:|---|---|
| Before tuning (`option_a` 4-GPU Spine, `PREFILL_MAX_COLD=24`, Python loop, `T=0.7`) | `93/93` (`option_a`, 4 GPUs) | `6,084` VRAM + `6,000` DRAM (`75.5%` cum, `54,731` SSD misses) | `139.8s` / `~300s` (prefix miss) | `1.82 tok/s` decode / `0.48 tok/s` E2E (`189.3s`) | `0` (skipped at `T=0.7`) | — |
| Tuned `KTR4` — **Python 93L Loop** (`balanced` 3-GPU Spine, `PREFILL_MAX_COLD=0`, `VERIFY_MAX_COLD=0`, `T=0.0`) | `93/93` (`balanced`, Python loop) | `9,636` VRAM + `6,000` DRAM = `15,636` (`100.0%` hit) | `17.52s` (`362 tok`, `20.7 tok/s`) / `6.79s` (`469/601` reused) | `2.15–2.65 tok/s` decode / `1.25–1.85 tok/s` E2E (`48.2–63.8s`) | `340.3 ms/verify` (`6.2×` faster than GB10 `2,121 ms`), `8/46 (17.4%)` rounds (`7/8` changed, `9/28` token disagreements) | [`orchestra_8gpu_kimi_ktr4_live_chat.json`](results/orchestra_8gpu_kimi_ktr4_live_chat.json) · [`orchestra_8gpu_kimi_ktr4_health.json`](results/orchestra_8gpu_kimi_ktr4_health.json) |
| **NEW: Tuned `KTR4` — C++ `pipeline_3gpu` `c_loop` (`ENABLE_C_LOOP=1`, 7-GPU EP MoE, 0-rollback tree rewind — Max Speed `k=8`)** | **`93/93`** (`balanced`, C++ `c_loop=true`, `48.02 MiB` pre-reserved state across 3 Spine GPUs) | **`9,631` VRAM + `6,000` DRAM = `15,631` (`100.0%` hit, 0 SSD reads)** | **`6.08s`** (`362 tok`, **`59.6 tok/s`**, **`2.88×`**) · **`7.22s`** (`428 tok`, **`59.3 tok/s`**) · **`2.43s`** (`451/578` prefix-cached) | **`5.66 / 4.96 tok/s`** natural 160-tok JA prose decode (`4.51 / 3.56` E2E, `tau=2.91–3.08`, `finish=length`) · **`7.20 tok/s`** (`18.6s` wall, **`2.59×`**) in same-prompt 90-tok A/B | **`170.8–228.4 ms/verify`** (**`9.3–12.4×` faster** than GB10 `2,121 ms`), `21/140 (15.0%)` rounds (`16/21` changed, `19/111` token disagreements); `cw=0.25`/`k=8` had 2 JA kanji slips (`誼嬉しい`/`花咲`) | [`orchestra_8gpu_kimi_ktr4_cloop_live_4t.json`](results/orchestra_8gpu_kimi_ktr4_cloop_live_4t.json) · [`orchestra_8gpu_kimi_ktr4_cloop_ab_90tok.json`](results/orchestra_8gpu_kimi_ktr4_cloop_ab_90tok.json) · [`orchestra_8gpu_kimi_ktr4_cloop_health.json`](results/orchestra_8gpu_kimi_ktr4_cloop_health.json) |
| **NEW: Quality-Tuned Zero-SSD (`Preset A`: `k=12` uniform, `cw=0.0`, `pool_cap=0`, `VERIFY_MAX_COLD=0`)** | **`93/93`** (`balanced`, C++ `c_loop=true`) | **`9,631` VRAM (`8,420` prewarm) + `10,000` DRAM (`100.0%` hit)** | **`7.65s`** (`428 tok`, `56.0 tok/s`) · **`2.88s`** (`517/652` prefix-cached) | **`3.88 / 3.67 tok/s`** decode · **`30.6s / 29.6s`** E2E (`89 / 98 tok`, clean **`finish=stop`**) | **`182.1–190.5 ms/verify`**, `19/81 (23.5%)` rounds (`5/19` changed, `5/51` token disagreements); 0 broken kanji, natural EOS, 1 katakana slip (`ハヤキライ`) | [`orchestra_8gpu_kimi_ktr4_tuned_presetA_4t.json`](results/orchestra_8gpu_kimi_ktr4_tuned_presetA_4t.json) |
| Quality-Tuned `k=12` (`Preset F`: `k=12` uniform, `cw=0.0`, `pool_cap=0`, `VERIFY_MAX_COLD=1`, CPU GQA) | `93/93` (`balanced`, C++ `c_loop=true`) | `9,631` VRAM (`8,415` prewarm) + `10,000` DRAM (`100.0%` normal-round hit, `99.74%` cum) | `7.63s` (`428 tok`, `56.1 tok/s`) · `3.30s` (`530/688` prefix-cached) | `3.09 / 2.18 tok/s` decode · `40.3s / 46.0s` E2E (`101 / 93 tok`, clean `finish=stop`) | `1,090–1,232 ms/verify`, `19/89 (21.4%)` rounds (`10/19` changed, `10/47` token disagreements); repaired `ハヤキライ → ハヤシライス`, 0 broken kanji | [`orchestra_8gpu_kimi_ktr4_tuned_presetF_4t.json`](results/orchestra_8gpu_kimi_ktr4_tuned_presetF_4t.json) |
| **NEW: Full `k=16` Uniform + GPU GQA (`T=16` Tree, `hard_prose=0.15`, `VERIFY_MAX_COLD=1`)** | **`93/93`** (`balanced`, C++ `c_loop=true`, GPU GQA `15.4×`) | **`9,631` VRAM (`8,365` prewarm) + `10,000` DRAM (`100.0%` hit, `99.90%` cum)** | **`8.10s`** (`428 tok`, `52.9 tok/s`) · **`4.01s`** (`504/684` prefix-cached) | **`3.46 / 4.69 tok/s`** decode · **`30.1s / 26.0s`** E2E (`76 / 103 tok`, clean **`finish=stop`**) | **`1,294–1,330 ms/verify`**, `8/92 (8.7%)` rounds (`5/8` changed, `5/15` token disagreements); full `k=16` routing, 0 slips; paired GB10 DS41 `17.33 / 18.39 tok/s` (`8.3s / 6.9s` E2E) | [`orchestra_8gpu_kimi_ktr4_gpugqa_k16_4t.json`](results/orchestra_8gpu_kimi_ktr4_gpugqa_k16_4t.json) |
| **NEW: Full `k=16` + GPU GQA + Automaton Dynamic Direct-AR (`tau_thresh=2.6`, `probe=24`, `hard_prose=0.15`)** | **`93/93`** (`balanced`, C++ `c_loop=true`, GPU GQA + Auto-AR) | **`9,631` VRAM (`8,531` prewarm) + `10,000` DRAM (`100.0%` hit)** | **`8.01s`** (`428 tok`) · **`2.72s`** (`509/635` prefix-cached) | **`3.98 / 4.30 tok/s`** decode · **`28.4s / 18.8s`** E2E (`81 / 69 tok`, `69 / 50` Direct-AR steps, **`finish=stop`**) | **`1,288–1,306 ms/verify`**, `6.7%` rounds (`50.0%` changed); 0 slips across all 4 turns (`61s` total 4-turn dialogue; paired GB10 DS41 `13.78 / 16.57 tok/s`, `7.2s / 6.3s` E2E) | [`orchestra_8gpu_kimi_ktr4_autoar_k16_warm_4t.json`](results/orchestra_8gpu_kimi_ktr4_autoar_k16_warm_4t.json) |
| **NEW: Full `k=16` + GPU GQA + Automaton Dynamic Direct-AR Fast (`tau_thresh=2.6`, `probe=48`, `hard_prose=0.08`, `hard_strict=0.45`)** | **`93/93`** (`balanced`, C++ `c_loop=true`, GPU GQA + Auto-AR) | **`9,631` VRAM (`8,531` prewarm) + `10,000` DRAM (`100.0%` hit)** | **`7.97s`** (`428 tok`) · **`2.59s`** (`492/610` prefix-cached) | **`5.09 / 5.18 tok/s`** decode · **`20.7s / 19.5s`** E2E (`64 / 85 tok`, `45 / 75` Direct-AR steps, **`finish=stop`**) | **`1,116–1,180 ms/verify`**, `5.3%` rounds (`45.5%` changed); **`54s` total 4-turn dialogue** (`2.1–2.4×` faster E2E than `Preset F` at full `k=16`!; 1 foreign title katakana slip noted in Turn 3 under `hard_prose=0.08`) | [`orchestra_8gpu_kimi_ktr4_autoar_k16_fast_4t.json`](results/orchestra_8gpu_kimi_ktr4_autoar_k16_fast_4t.json) |
| **NEW: `V8MB` (`6,624` 4-bit Top-1,024, `0 B` VRAM) + Spine `Fast-GEMV` + Rank-Windowed `lowbit` Full-SQ4 (`top_j=4, min_w_share=0.08`) + Strict Digits + `KEEP_PAGECACHE=1`** | **`93/93`** (`balanced`, `Fast-GEMV=1`, C++ `c_loop=true`) | **`9,631` VRAM (`6,624` V8MB) + `5,500` DRAM SQ2 + `2,000` DRAM Full-SQ4 (`76.2%` hit)** | `507` prefix tokens reused on Turn 3 (`36.6s` E2E) | **`3.37 / 4.21 tok/s`** JP chat (`64.2s / 36.6s` E2E, `finish=stop`) · **`4.7–5.0 tok/s`** E2E (`B1/B2/PY_U4`) · DS41 GB10 **`14.89 / 14.58 tok/s`** (`7.4s / 8.1s`) | **`2,008 ms/verify`** (cut **`3.05×`** from `6,119 ms`, NVMe misses cut **`4.58×`** `197 → 43`/verify, `306/2,421 = 12.6%` rounds, `102/306 = 33.3%` changed); **15Q `12/15` (`11/11` [100%] non-code PASS**, fixing `Q02/Q03/Q05/H03`, 0 timeouts); GSM8K `6/10`, Auditor `2/4`, Python `1/9` under `CODE_MAX_COLD=0` + `skip_v8mb=1` | [`orchestra_8gpu_kimi_v8mb_fastgemv_fix4_eval15q_v2.json`](results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_eval15q_v2.json) · [`orchestra_8gpu_kimi_v8mb_fastgemv_fix4_eval18q.json`](results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_eval18q.json) · [`orchestra_8gpu_kimi_v8mb_fastgemv_fix4_4t.json`](results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_4t.json) |

> *Honest Engineering Findings & Disclosures*:
> - **Automaton Dynamic Spec↔Direct-AR Physics (`--ktr4-auto-ar-tau-thresh`)**: On Orchestra (`6× V100 + 2× 3090`, `7.27 TB/s` aggregate VRAM bandwidth), 93-layer profiling shows `T=1, K=16` takes only **`118.0 ms/tok` (`8.47 tok/s`)**, whereas `T=16, K=16` speculative tree takes `~366 ms/round` (`3.10×`, even after GPU GQA cut the drafter from `333 ms → 22 ms`). While coding/repetitive spans (`tau >= 3.5`) benefit from `T=16`, open-ended Japanese conversation averages `tau ≈ 1.94`. Enabling `--ktr4-auto-ar-tau-thresh 2.6` lets the Product Automaton switch dynamically to `T=1` Direct-AR (`~132 ms/tok` with KTR4 HARQ + lockstep 1-tok aux sync) during low-`tau` prose and automatically probe back to `T=16` every `probe_interval` tokens or on `CODE_SYNTAX`. Under `hard_prose=0.08`, Turn 3 achieved `5.18 tok/s` (`19.5s` E2E) with 1 foreign-title katakana slip (`ブリフ・ジヤンキーの日記`); raising `hard_prose=0.15, soft=0.35` eliminates that slip at `3.98–4.30 tok/s` (`18.8–28.4s` E2E).
> - **Paired `DGX Spark` DS41 Daughter Fast-Prefill**: In the paired multi-node logs above, switching the `1× DGX Spark` `DeepSeek-V4.1-Flash (552B)` server to `LLAMA_KTR4_EXACT_PREFILL=0` + `LLAMA_TRELLIS_GROUPED_BATCH=1` (keeping `LLAMA_KTR4_ECC=1` active for decode and `Swap = 0 B`) accelerated DS41 prompt prefill **`22–25×`** from `5.3–6.0 tok/s` (`32–43s`) to **`119–147 tok/s` (`0.84–1.65s` TTFT)**, reducing per-turn DS41 E2E from `38–49s` to **`6.3–9.8s`** (`12.5–18.4 tok/s` decode).

#### Honest 33-Question Multi-Domain Accuracy Audit (`6× V100 16GB + 2× RTX 3090`, Full `k=16` 2-Bit SQ2 + `KTR4`, `T = 0.0`)

To separate conversational fluency from general multi-domain accuracy, we evaluated the live Orchestra server (`k=16` uniform, `fine_m=0`, `cw=0.0`, GPU GQA + Automaton Direct-AR + `KTR4`) across **33 verbatim prompts** (`15Q` official strict `v2` + isolated Python exec, `4Q` auditor diagnostics, `10` unseen OpenAI GSM8K test problems `#0..#9`, and `4` unseen Python algorithmic problems with real `ast.parse` + unit-test execution):

| Evaluation Suite (Orchestra `k=16` 2-Bit SQ2, `fine_m=0`, `T=0.0`) | `PREFILL_MAX_COLD=0` *(JP-chat snapshot)* | **`PREFILL_MAX_COLD=4`** *(Balanced Default)* | Measured Decode / Wall | Honest Verbatim Quality Findings | Raw Auditable Log |
|---|---:|---:|---|---|---|
| **Official 15Q — Non-Code** (`11` Qs: EN/JP QA, Science, History, Logic, Arithmetic, Shor) | `3 / 11` *(KV collapse on out-of-domain prefill)* | **`10 / 11` (`90.9%`)** | `5.8–33.5s` wall | Setting `PREFILL_MAX_COLD=0` starved out-of-domain prefill (`$2` misread as `$1`, light=`30 min`, Everest=`56℃`); `PREFILL_MAX_COLD=4` restored `10/11` (manual inspection still found 3 minor 2-bit slips: `Q02` `3,0000m`/`90℃`, `Q03` `頃上`, `H01` `1億1億1500万km`) | [`orchestra_8gpu_kimi_ktr4_prefill0_eval15q_v2.json`](results/orchestra_8gpu_kimi_ktr4_prefill0_eval15q_v2.json) · [`orchestra_8gpu_kimi_ktr4_prefill4_eval15q_v2.json`](results/orchestra_8gpu_kimi_ktr4_prefill4_eval15q_v2.json) |
| **Unseen OpenAI GSM8K (`#0..#9`)** | — | **`7 / 10` (`70.0%`)** | **`6.3–16.2 tok/s`** (`9.7–24.8s`, `100%` HBM2) | `#1..#6, #8` exact (`#6` hit `16.19 tok/s` via `T=16`); 2-bit arithmetic slips on `#0` (`430+320=630`), `#7` (`\boxed{50}` without steps), `#9` (`40+36+46=86`). Clearly trails DS41 `552B` `KTR4` MXFP4 Exact (`20/20` math-exact) | [`orchestra_8gpu_kimi_ktr4_prefill4_eval18q.json`](results/orchestra_8gpu_kimi_ktr4_prefill4_eval18q.json) |
| **Auditor 4Q (`B1` Keigo, `B2` CUDA, `B3` `longest_unique`, `B4` `7^2026 mod 100`)** | — | **`3 / 4` (`75.0%`)** | `3.8–6.0 tok/s` (`45–73s`) | `B1` Keigo spotless (`5.99 tok/s`, fixed `お手手`); `B3` `longest_unique_substring` **`7/7` unit tests PASS** (fixed `last_seen[ch)` SyntaxError, though trailing meta-thought leaked); `B2` CUDA prose OK but broken C++ loop; `B4` misread `7^2026` as `7^{20^{26}}` | [`orchestra_8gpu_kimi_ktr4_prefill4_eval18q.json`](results/orchestra_8gpu_kimi_ktr4_prefill4_eval18q.json) |
| **All Executable Python (`9` Qs: `4` from 15Q + `B3` + `4` unseen)** | `0 / 4` *(15Q subset)* | **`2 / 9` (`22.2%`)** | `3.3–14.9 tok/s` (`PY_U4` `14.92 tok/s`) | PASS: `B3 longest_unique_substring` (7/7), `PY_U3 gcd_lcm` (4/4). **Dominant 2-bit SQ2 failure mode**: dropped closing brackets (`nums[mid ==`, `f'{prev{count}'`), indent drops, token stutter (`reretry_limit`), and 1 logic error (`H05`). Eliminating these requires uniform 4-bit / NVFP4 recovery (unlike DS41 `KTR4`, Kimi `fine_m=0` still runs 2-bit SQ2 during verification) | [`orchestra_8gpu_kimi_ktr4_prefill4_eval15q_v2.json`](results/orchestra_8gpu_kimi_ktr4_prefill4_eval15q_v2.json) · [`orchestra_8gpu_kimi_ktr4_prefill4_eval18q.json`](results/orchestra_8gpu_kimi_ktr4_prefill4_eval18q.json) |
> - **Cross-Token SQ2 vs. SQ4 Fine Norm-Shock Finding**: Direct 7-GPU numerical auditing on `layer_01` confirmed that the HBM2 SQ4 Fine LRU cache (`--moe-lru-fine-neurons -1`, `6.16M` neurons / `15.42 GiB`) is **0-bit exact** vs. direct disk SQ4 (`max_diff = 0.0e+00`, `cos = 1.000000`), **however** `m_active = 128` increases per-layer output norm by **`+9.5%`** vs. `m_active = 0` (`0.5471 → 0.5990`, `cos = 0.9721`). Injecting `verify_fine_m = 128` **only on sparse KTR4 verify rounds** while prefill and normal decode stay at `m = 0` caused a cross-token KDA/DSA KV distribution shock (degrading prose quality and raising verify latency to `1,181 ms`). Therefore `KTR4_VERIFY_FINE_M` defaults to `0` (uniform distribution with prefill/decode), and any SQ4 Fine refinement should be applied uniformly across all tokens via `--nozo-layer-m-schedule`.
> - In `orchestra_8gpu_kimi_ktr4_cloop_ab_90tok.json`, Turn 3 echoed Turn 2 via `prompt_lookup` (`28.97 tok/s`, `tau=11.25`, `5.58s` wall); natural non-echo dialogues (`cloop_live_4t`, `tuned_presetA_4t`, `tuned_presetF_4t`) are reported directly. Earlier `1× GB10 + RDMA` experimental smoke JSONs remain preserved untouched in `results/` for auditability.

---

## V7 Archive — Kimi-K3.1-Pro (2.78T) Inference on One 128 GB DGX Spark with Remote NVMe Backing

**Nothing new, scientifically — no new model architecture; an experiment in inference systems engineering.**

We combine established inference techniques to explore how far a single 128 GB unified-memory accelerator (`NVIDIA GB10`) can be pushed when running all 93 layers of a 2.78-trillion-parameter MoE model backed by remote NVMe storage: mixed-precision Spine quantization (`NVFP4-b16` / `INT8-g128` with sensitive projections protected), 2-bit Hadamard `SQ2` MoE caching (`5,217` hot experts), coalesced `sm_121a` `WMMA` kernels, sparse Top-256 CPU `INT8` Markov drafting (`~10 ms/R`, freeing `80 MiB` GPU VRAM), a single-pass C++ product automaton (`UTF-8 DFA × Anti-Echo × Cycle-Breaker × Syntax-PDA` + optional `Policy-DFA` / `WFSA` / `SAM`) driving **State-Dependent Selection & State-Adaptive MoE Routing**, and `100GbE` RoCEv2 cold-miss streaming.

The original KISNnoichigeki source code is released under the **MIT License**. **No model weights are distributed.** Users must obtain the required model and drafter weights separately and comply with their respective licenses, including the **NVIDIA Open Model Agreement** (`nvidia/Kimi-K3.1-Pro-NVFP4`) and the **Kimi-K3.1-Pro License**, as applicable.

![KISNnoichigeki V7 Single 128 GB GB10 with Remote NVMe Backing Pipeline](docs/kimi_v7_gb10_pipeline_poster.jpg)

```mermaid
flowchart LR
    S1["1. Speculative Draft<br/>5L DFlash2 (b=16) / DSpark (b=7)<br/>Sparse Top-256 CPU INT8 Markov (~10 ms)<br/>Optional Static WFSA + SAM (0.045 ms)<br/>T=16 Tree -> 1 WMMA Tile"]
    S2["2. 2.78T Kimi Verify (93L)<br/>Balanced Spine: 41.66 GiB<br/>Hot MoE LRU: 5,217 SQ2 (45.17 GiB)<br/>Remote NVMe Backing (100GbE RoCEv2)<br/>PROSE k=8/pool=16 | CODE k=12/cold=2/pool=0"]
    S3["3. Guard & Crossword (1.84 ms)<br/>UTF-8 DFA, Anti-Echo, Cycle-Breaker,<br/>Syntax-PDA (+ optional Policy-DFA)<br/>PROSE & Comments Relaxed (2.0/0.12)<br/>FACT_LOCK & CODE_SYNTAX Strict (0.0)"]
    S4["4. Commit & Stream Output<br/>KDA/DSA KV Commit & Rollback<br/>Optional Online Session Memory<br/>U+FFFD=0 | Swap=0 B Snapshot<br/>10/10 Dev Checks | 4/5 Held-Out"]

    S1 -->|"T=16 Tree"| S2 -->|"Logits [16 x 163k]"| S3 -->|"Selected Path"| S4
```

---

## 1. Hardware & Scope Boundary

| Item | Verified Configuration |
|---|---|
| **Compute Node** | Single **NVIDIA DGX Spark** (`1× GB10`, `sm_121a`, 48 SMs, 24 MiB L2 / `16 MiB` L2 pin, 128 GB Unified Memory / `117.51 GiB` Linux, `273 GB/s` theoretical LPDDR5X) |
| **Swap & Telemetry Snapshots** | Host Linux swap disabled; `free -h` snapshot verified **`Swap = 0 B`** (`112 GiB` used including OS pagecache, `5.0–5.3 GiB` available). Note: `run_gb10_server.sh` does not programmatically disable OS swap; zero swap relies on host OS configuration + `--*-min-free-mib 6144` headroom guards. Single-point telemetry snapshot on live server: `54 °C`, `42.5 W` (instantaneous snapshot, not mean inference power). |
| **Resident Footprint (`balanced`)** | **`41.66 GiB`** 93-layer Spine (`MXFP8 6.30 GiB [78]` + `NVFP4-b16 18.93 GiB [681]` + `BF16 7.96 GiB [199]` + `INT8-g128 8.47 GiB [365]`, logged verbatim in [`results/gb10_v7_boot_memory_and_gate1_log.json`](results/gb10_v7_boot_memory_and_gate1_log.json)) + **`45.17 GiB`** SQ2 Hot LRU in Winner 10Q audit (`5,217 × 9,295,872 / 2^30 = 45.1659 GiB`, `56.7/layer`; live `:18450` server allocated `5,211` slots = `45.11 GiB`) + Drafter/KV/Runtime. |
| **Storage Backing (Important Distinction)** | **Local NVMe / USB-SSD** cold-read throughput is measured directly on the GB10 ([`results/gb10_local_ssd_bench.json`](results/gb10_local_ssd_bench.json)). **Full 93-layer live benchmarks** stream cold MoE weights over **100GbE RoCEv2 RDMA** from a separate NVMe storage host because the full 2.78T converted store exceeds free capacity on the Spark's internal drive (live `/health` prior to held-out requests showed `184` RDMA batches / `40.72 GB` = `37.92 GiB` transferred during initial load & prewarm). Local Gen4 NVMe cold-miss latency will be bounded by its `3.11 GiB/s` 8-thread random read rate. |

---

## 2. Explicit Disclosure of Every Approximation (Lossy vs. Exact)

Do **not** interpret outputs from this setup as lossless, greedy-AR-equivalent, or quality-identical to full-precision `BF16`/`FP8` Kimi-K3.1-Pro. Every lossy approximation active in V7 is disclosed below:

### Lossy Approximations Active in the V7 93-Layer Runs
1. **Spine Quantization (`--spine-quant-profile balanced`, `41.66 GiB`)**:
   - **Protected at native precision (`MXFP8` / `BF16`, never quantized to NVFP4 or INT8)** per [`src/kimi_v7_fast_proto.py`](src/kimi_v7_fast_proto.py#L103-L113) and lines `3008–3043`:
     - Always protected across profiles: `Layer 0`, `Layer 92`, `.kv_b_proj.`, `.block_sparse_moe.gate.`, `.lm_head.` (in Spine loader), and `.embed_tokens.`.
     - Additionally protected in **`balanced`**: **`.q_a_proj.`, `.kv_a_proj*`, and `.o_proj.`** (protected from **both** `NVFP4-b16` and `INT8-g128`).
   - **Quantized to `NVFP4-b16` (`681` tensors, `18.93 GiB`)**: remaining unprotected 2D `F8_E4M3` Spine weights (e.g., KDA `q/k/v/g` projections and shared-expert MLP projections).
   - **Quantized to `INT8-g128` (`365` tensors, `8.47 GiB`)**: remaining unprotected 2D `BF16` Spine weights (e.g., DSA `q_b_proj`/`g_proj` and other unprotected `BF16` projections).
   - *Note on `maxspeed` ablation*: `maxspeed` removes protection from `.q_a_proj.`, `.kv_a_proj*`, and `.o_proj.`, freeing space for `5,748` SQ2 slots (individual per-format tensor byte logs for `maxspeed` are not bundled in `results/`). Lower `tau` and prose throughput were observed under `maxspeed` in the 4-arm sweep ([`results/gb10_v7_4arm_ablation_audit.json`](results/gb10_v7_4arm_ablation_audit.json)), so `balanced` was adopted.
2. **Independent LM Head INT8 Quantization (`--resident-int8`)**:
   - Independently of the Spine layer protection list, [`src/kimi_v7_server.py`](src/kimi_v7_server.py#L1115) enables `resident_lm_head_int8=True` when `--resident-int8` is passed (`run_gb10_server.sh` and all V7 93L runs use `--resident-int8`).
3. **MoE Weight Compression (`--v7-layer-m-schedule all:0`)**:
   - Routed experts (`92 layers × 896 experts`) are quantized to **2-bit Hadamard SQ2** (`9,295,872 B ≈ 8.86 MiB/expert`, `0` 4-bit fine residual channels).
4. **State-Adaptive MoE Routing (`--state-adaptive-routing`)**:
   - Before each round, `kimi_auto_query_prefix_state()` classifies the current automaton state in `< 10 µs`:
     - **`PROSE_BODY` / `CODE_PROSE` (`# comment`, `"""docstring"""`)**: Top-8 hot experts (`k = 8`, `cache_bias = 0.20`, `max_cold = 0`, depth-weighted `pool_cap = 16`). Note: `max_cold = 0` disables cold-expert selection during prose decode rounds (`~585–605 ms/R`); per-round RDMA byte counters are not logged separately in the saved JSONs.
     - **`CODE_SYNTAX` (normal code / short strings inside code fences)**: Automatically escalates to **`k = 12`, `cache_bias = 0.05`, `max_cold = 2`, `pool_cap = 0`** to pull specialist coding experts into the GPU LRU without branch-pool logit approximation.
5. **State-Dependent Automaton Selection & Non-Lossless Parity Disclosure**:
   - **V7 does NOT claim lossless greedy AR equivalence.**
   - In a separate 24-token `T=1` AR vs. `T=16` tree parity check recorded in [`results/gb10_v7_4arm_ablation_audit.json`](results/gb10_v7_4arm_ablation_audit.json) (`parity_check` on `Q10`), **7/24 positions matched (`29.2%`), with the first divergence at index 3** (`ar_text` jumped straight to `def fetch_records(...)`, while `tree_text` emitted `from typing import Any, List\n\ndef fetch_records(...)`). Because positions after index 3 evaluate a diverged prefix, `7/24` cannot be interpreted as an independent per-token error rate, and this diagnostic check ran under the 4-arm ablation settings rather than the final Winner preset; nonetheless, greedy token equivalence is not guaranteed.
   - **Hard Filters (always active when `--automaton-logit-guard` is set; single-pass CPU L2-friendly scan, `1.84 ms` for `T=16, V=163,840`, `0 B` GPU VRAM)**: RFC-3629 8-state UTF-8 DFA, Anti-Echo DFA, Periodic + Backtick + Rolling 4-gram Cycle-Breaker, and Code-Fence Bracket/Quote Syntax-PDA (with dangling-`[` recovery).
   - **Optional Filters & Static WFSA**: Aho-Corasick `Policy-DFA` (`--automaton-policy-pattern`) and static `.kwfsa` WFSA (`--automaton-wfsa-path`) are **optional CLI inputs**. In the audited live `:18450` run, `2,416,679` WFSA states (`225.2 MiB`) were loaded and `policy_patterns = 0`. Default `run_gb10_server.sh` leaves both unset unless configured by the user.
   - **Relaxed Crossword**: Active only in `PROSE_BODY` & `CODE_PROSE` on neural drafter candidates (`margin = 2.0`, `min_prob_ratio = 0.12`); `FACT_LOCK` (digits, units, EOG, mid-UTF-8, first 2 generated tokens), `CODE_SYNTAX`, and SAM/WFSA copy edges (`node_strict_mask`) stay at `margin = 0.0` (masked Top-1).
6. **Drafter Architecture (`DFlash2 b=16` vs. `DSpark b=7`) & Sparse Top-256 CPU INT8 Markov (`--dspark-sparse-markov-topk 256`)**:
   - **Important distinction**: The 93-layer V7 Winner (`gb10_v7_10q_winner_audit.json`), 4-arm ablation (`gb10_v7_4arm_ablation_audit.json`), and live held-out (`gb10_v7_live_heldout_5q_audit.json`) benchmarks were measured using a **self-distilled `DFlash2 (b=16)` drafter** trained with the bundled [`src/collect_kimi_dflash2_traces.py`](src/collect_kimi_dflash2_traces.py) and [`src/train_kimi_dflash2_b16.py`](src/train_kimi_dflash2_b16.py) scripts. Users may pass either the official `DSpark (b=7)` drafter or a self-distilled `DFlash2` drafter to `--dspark-dir` (acceptance `tau` and speed will vary by drafter).
   - `--dspark-sparse-markov-topk 256` quantizes `markov_w2` (`[163,840, 512]`) per-row to CPU `int8` (`80 MiB` CPU RAM, `0 B` GPU VRAM) and scores Markov bias on the top-256 `base_logits` candidates per visited depth (`~10 ms/R` live vs. `~85 ms/R` dense, `5.28 ms` GB10 ARM64 microbench, `Top-1 = 20/20`, `Top-6 = 120/120`), without modifying target verification logits.

### Gate-1 Component Self-Tests (Verbatim GPU Logs Included)
- `test_kimi_v7_gb10_spine_quant_gpu --self-test`: **PASS** (`INT8-g128 WMMA vs_QuantFP64 cos=0.99999996`, `NVFP4-b16 WMMA vs_q cos=0.99999998`, `T1==T8 0 bits`; verbatim GB10 stdout in [`results/gb10_v7_boot_memory_and_gate1_log.json`](results/gb10_v7_boot_memory_and_gate1_log.json)).
- `test_kimi_v7_single_loop_gpu 0`: **5/5 PASS** (`TEST 3A post-rollback cos=1.00000000`, `TEST 3B tree 6-node finalize_last cos=1.00000000`, `Determinism bit_diffs=0`; verbatim GB10 stdout in [`results/gb10_v7_boot_memory_and_gate1_log.json`](results/gb10_v7_boot_memory_and_gate1_log.json)).
- CPU Gate-1 suites (**29/29 PASS**): `test_kimi_v7_automaton_drafter_cpu.py` (`12/12`, GB10 ARM64 `tree_build=0.045 ms`, `mask_T16_V163840=1.844 ms`), `test_kimi_dspark_sparse_markov_cpu.py` (`2/2`, `Top-1=20/20`, `Top-6=120/120`), `test_kimi_v7_prompt_lookup_cpu.py` (`5/5`), `test_kimi_v7_server_cpu.py` (`10/10`).

---

## 3. Verified Real-Silicon Benchmarks (`GB10`, Host `Swap = 0 B` Snapshot)

### 3.1 Headline Speed Views for V7 Winner (`gb10_v7_10q_winner_audit.json`)

Because prefill latency dominates short single-turn queries while multi-round prose reflects steady-state streaming speed, all four speed definitions recomputed directly from [`results/gb10_v7_10q_winner_audit.json`](results/gb10_v7_10q_winner_audit.json) are reported side by side:

| Speed Metric (`V7 Winner`, 93L 2.78T, `DFlash2 b=16`, RoCEv2 backing) | Measured Value | Exact Definition |
|---|---:|---|
| **Prose Decode — Arithmetic Mean** | **`8.25 tok/s`** | Mean of `decode_tok_s` across the 6 multi-round prose prompts (`Q02, Q03, Q05, Q06, Q07, Q08`; `Q01` & `Q04` finish in round 1) |
| **Prose Decode — Peak** | **`11.81 tok/s`** | Highest single-prompt decode speed (`Q05_EN_Math_Change24`) |
| **Prose Decode — Time-Weighted Aggregate** | **`7.11 tok/s`** | `sum(tok_after_first) / sum(decode_wall_s)` across the 6 multi-round prose prompts |
| **All-10 Decode — Time-Weighted Aggregate (Arithmetic Mean)** | **`5.77 tok/s`** (`7.33`) | Including cold-expert `CODE_SYNTAX` prompts (`Q09` `5.41`, `Q10` `3.77 tok/s`) |
| **Full End-to-End (Prefill-Inclusive E2E)** | **`2.14 tok/s`** | **`628`** total generated tokens / **`292.989 s`** total wall time across all 10 prompts |

### 3.2 Cold-L2 Spine Kernels (`>= 100 MiB` rotating working set, 0 H2D/D2H)

Raw JSON: [`results/gb10_cold_l2_spine_kernels.json`](results/gb10_cold_l2_spine_kernels.json)

| Benchmark (Cold L2 > 24 MiB) | Before | After (`sm_121a` Coalesced WMMA + REG-512 KDA) | Speedup / Notes |
|---|---:|---:|---|
| 69L KDA-Tree Attention (`T = 16`) | `314.0 ms` | **`156.2 ms`** | **`2.01×`** (1-launch fused tree conv1d + DFS delta) |
| 69L KDA-Linear Attention (`T = 8`) | `193.2 ms` | **`120.2 ms`** | **`1.61×`** |
| KDA Delta Recurrence (`T = 16`, 69L) | `19.2 ms` | **`6.8 ms`** | **`2.83×`** (register-resident 512-thread state) |
| Integrated `INT8 [12288, 7168]` (`T = 8` / `T = 16`) | `109.1 / 89.1 GB/s` | **`206.8 / 191.0 GB/s`** | Standalone WMMA peak: **`217.8 GB/s`** (`79.8%` of `273 GB/s`) |
| Integrated `NVFP4 [12288, 7168]` (`T = 8` / `T = 16`) | `160.5 / 125.9 GB/s` | **`177.9 / 150.5 GB/s`** | Standalone WMMA-Prefetch peak: **`212.4 GB/s`** (`77.8%` of `273 GB/s`) |

### 3.3 Local GB10 Storage Cold-Read Ceiling

Raw JSON: [`results/gb10_local_ssd_bench.json`](results/gb10_local_ssd_bench.json)

| Storage Device & Pattern (`O_DIRECT` / cold cache) | Threads | Throughput | Effective Latency / Slice |
|---|---:|---:|---:|
| Internal Gen4 NVMe — `8.86 MiB` SQ2 Random | 1T / 4T / 8T | `1.17` / `1.98` / **`3.11 GiB/s`** | `7.41` / `4.36` / `2.78 ms` |
| Internal Gen4 NVMe — `8.86 MiB` SQ2 Sequential | 4T | **`4.07 GiB/s`** | `2.13 ms` |
| Internal Gen4 NVMe — `1.10 MiB` Fine M256 Random | 4T / 8T | `2.07` / **`3.37 GiB/s`** | `0.52` / `0.32 ms` |
| External USB-SSD — `8.86 MiB` Random / Seq | 4T | `0.50` / `0.59 GiB/s` | `17.19` / `14.57 ms` |

### 3.4 Full 93-Layer V7 Verification & Ablations (`GB10`, 100GbE RoCEv2 Backing, Host `Swap = 0 B`)

All table metrics below are verified automatically against the verbatim round-by-round JSON logs:
- **V7 Deployed Winner & Control B**: [`results/gb10_v7_10q_winner_audit.json`](results/gb10_v7_10q_winner_audit.json)
- **4-Arm Sweep + `T=1 AR` vs `T=16 Tree` (`7/24`) Parity Check**: [`results/gb10_v7_4arm_ablation_audit.json`](results/gb10_v7_4arm_ablation_audit.json)
- **Live Server Additional 5-Question Held-Out Check**: [`results/gb10_v7_live_heldout_5q_audit.json`](results/gb10_v7_live_heldout_5q_audit.json)
- **Verbatim 15-Question Prompts & Reproducible Offline Grader**: [`benchmarks/eval_v7_10q_and_heldout5q.py`](benchmarks/eval_v7_10q_and_heldout5q.py)
- **Earlier Strict Top-1 Capped vs Unlimited Prefill A/B**: [`results/gb10_93l_capped_prefill_live_bench.json`](results/gb10_93l_capped_prefill_live_bench.json), [`results/gb10_93l_unlimited_prefill_live_bench.json`](results/gb10_93l_unlimited_prefill_live_bench.json)

| Configuration (`1× GB10`, 93L 2.78T, `Swap = 0 B`) | Spine (`sq2_cap`) | Dev Checks | `U+FFFD` | Prose Decode (`arith / agg / peak`) | Overall Decode (`agg / avg`) | E2E (`tok/s`) | `avg_ms/R` | `avg_tau` | Observations *(multiple knobs vary across sweep arms — do not over-interpret causality)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`V7 Winner`** (`PROSE: k=8, cold=0, pool=16 DW, CW=2.0/0.12`; `CODE: k=12, bias=0.05, cold=2, pool=0, CW=0.0`) | `balanced` (`5,217`) | **`10/10`** | **`0`** | **`8.25 / 7.11 / 11.81`** | `5.77 / 7.33` | **`2.14`** | `848.3 ms` *(PROSE `601.7 ms`)* | `5.36` | **Adopted default** (`Q01..Q08` 8/8 checks, `Q09` `exec 7/7`, `Q10` `ast+exec PASS`; see supporting-explanation errors below) |
| `V7 Control B` (`PROSE pool=14, CW=2.2/0.10`) | `balanced` (`5,217`) | `9/10` | `0` | `8.47 / 6.88 / 11.15` | `6.01 / 7.66` | `2.38` | `754.9 ms` | `5.19` | Rejected (`Q09` pre-fence monologue leak observed) |
| `Ablation: BAL_K8_P20` *(SAM `node_strict_mask` OFF, `CODE cold=0`)* | `balanced` (`5,191`) | `7/10` | `0` | `9.69 / 8.94 / 15.02` | `9.45 / 9.84` | `3.16` | `634.0 ms` | `6.20` | Rejected (`Q05=$24` OK; lower score observed without SAM strict mask & code cold rescue) |
| `Ablation: BAL_K6_P16_CW24` *(confounded: `k=6`, `pool=16`, `CW=2.4`)* | `balanced` (`5,191`) | `6/10` | `0` | `9.40 / 8.24 / 13.22` | `8.13 / 9.04` | `3.07` | `596.4 ms` | `5.41` | Rejected (`Q05=$24` OK; lower check score & `tau` observed under combined `k=6`/pool/CW change) |
| `Ablation: MAXSPEED_K8_P20` | `maxspeed` (`5,748`) | `7/10` | `0` | `8.33 / 6.58 / 10.77` | `7.58 / 8.52` | `2.88` | `612.7 ms` | `5.46` | Rejected (`Q05=$24` OK; lower `tau` & prose throughput observed under `maxspeed` vs `BAL_K8_P20`) |
| `Ablation: MAXSPEED_K6_P16_CW24` *(confounded: `maxspeed`, `k=6`, `pool=16`, `CW=2.4`)* | `maxspeed` (`5,748`) | `6/10` | `0` | `10.23 / 8.21 / 19.04` | `9.10 / 11.05` | `2.93` | `570.2 ms` | `6.48` | Rejected (`$50-$26=$26`, echo, and monologue observed under combined `maxspeed` + `k=6`/pool/CW) |

> **Honest Interpretation of Task Checks (`v1` vs. Stricter `v2`)**:  
> - **Original `v1` task checks**: `10/10` development (`Control B`: `9/10`), `4/5` held-out.  
> - **Stricter post-hoc `v2` checks**: **`9/10` development (tied with `Control B` at `9/10`, where `Control B` achieved `8.47` prose arith / `2.38` E2E vs. Winner A's `8.25` prose arith / `7.11` prose agg / `2.14` E2E)**, **`3/5` held-out**.  
> - **All 65 archived `v1` verdicts were reproduced by the offline grader (`65/65` offline grading reproducibility — distinct from model accuracy).**
>
> Some passing responses contain substantial factual errors in supporting explanations. Specifically, in [`results/gb10_v7_10q_winner_audit.json`](results/gb10_v7_10q_winner_audit.json):
> - `Q02_JP_Fuji`: main boiling-point answer (`約86℃`) and pressure explanation passed the task check, **but supporting figures stated altitude `約3.7 m` and pressure `約0.7 hPa`** (~1,000× off from `3,776 m` / `~640 hPa`).
> - `Q03_JP_Everest_MT`: main boiling-point answer (`約70℃`) passed the task check, **but supporting figures stated altitude `約8.8 m` and pressure `約0.3 hPa`** (~1,000× off from `8,849 m` / `~315 hPa`).
> - `Q08_JP_Tech_Shor`: core period-finding explanation passed the check, **but miswrote `量子フーリエ変換` as `量子フロー変換`**.
> - `Q10_Py_FetchRecords`: functional `ast+exec` test passed (`timeout=30`, retries OK), **but the output emitted `for attempt in range(re_retry_limit := retry_limit):`** — introducing an extra walrus variable not present in the original code. The original `v1` grader (`if "reretry_limit" in code`) did not catch `re_retry_limit`; passing `--grader-version v2` enforces strict AST checks on parameter/return type annotations and variable preservation.
>
> You can inspect every exact prompt and reproduce all 65 recorded `v1` verdicts offline on CPU (`65/65` offline grading reproducibility — distinct from model accuracy).
> **Security warning**: generated Python answers are executed only when `--allow-unsafe-code-exec` is explicitly passed (inside a restricted child subprocess with empty `env`, empty temp `cwd`, `rlimit`, and allowlisted builtins). Because Python-level isolation is defense-in-depth rather than a kernel sandbox, evaluate untrusted JSON or model outputs inside a network-disabled, read-only container or VM (e.g. `docker run --rm --network=none --read-only ...`):
> ```bash
> # Reproduces 65/65 recorded v1 task-check verdicts (explicit opt-in code execution):
> python3 benchmarks/eval_v7_10q_and_heldout5q.py \
>   --allow-unsafe-code-exec \
>   --regrade-json results/gb10_v7_10q_winner_audit.json \
>   --regrade-json results/gb10_v7_4arm_ablation_audit.json \
>   --regrade-json results/gb10_v7_live_heldout_5q_audit.json
>
> # Optional stricter v2 audit (flags Q10 walrus variable / missing annotations & H04 duplicate fences):
> python3 benchmarks/eval_v7_10q_and_heldout5q.py \
>   --allow-unsafe-code-exec --grader-version v2 \
>   --regrade-json results/gb10_v7_10q_winner_audit.json \
>   --regrade-json results/gb10_v7_live_heldout_5q_audit.json
> ```

### 3.5 Additional 5-Question Held-Out Check on Live `:18450` Server (`Swap = 0 B`, `54 °C / 42.5 W` Snapshot)

Five additional prompts not used during development tuning were sent to the live V7 server (`POST /v1/chat/completions`, `temperature = 0.0`, `sq2_cap = 5,211`; raw JSON: [`results/gb10_v7_live_heldout_5q_audit.json`](results/gb10_v7_live_heldout_5q_audit.json); exact prompts & grader: [`benchmarks/eval_v7_10q_and_heldout5q.py`](benchmarks/eval_v7_10q_and_heldout5q.py)):

| Prompt ID | Task Check | Wall Time | Tokens | Honest Audit of Verbatim Output |
|---|---|---:|---:|---|
| `H01_JP_Science_Light` | **PASS** | `14.30 s` | `21` | `約8分` correct; kanji omission (`地球` → `地`) |
| `H02_EN_Math_Discount` | **PASS** | `19.04 s` | `36` | Exact `$80 × 0.25 = $20`, `$80 − $20 = $60` |
| `H03_JP_History_Meiji` | **PASS** | `14.33 s` | `19` | `1868年` present, but mixes `186年` and `1868年` (`186年（1868年）`) |
| `H04_Py_Palindrome` | **PASS** | `44.42 s` | `140` | First code block passes `ast + exec 5/5`, **but output repeats 3 complete fenced blocks total plus 1 unclosed trailing fence** |
| `H05_Py_MergeIntervals` | **FAIL** | `42.30 s` | `160` | **Failure**: leaked English planning monologue (`I need implement merge_intervals...`) on token 0 *before* opening ```` ``` ````, so `CODE_SYNTAX` cold-expert rescue never activated and no executable Python was produced. |

#### Honest Limitations & Known Defects (Unedited)
1. **Substantial supporting-detail errors under 2-bit SQ2 (`M = 0`) + `k = 8`**: While main task answers passed `10/10` dev checks and `4/5` held-out checks, `Q02`/`Q03` dropped ~3 orders of magnitude on altitude/pressure side figures (`3.7 m`, `0.7 hPa`, `8.8 m`, `0.3 hPa`), `Q08` miswrote `量子フロー変換`, and occasional kanji/digit slips (`地球`→`地`, `186年`) occurred. There is no evidence that this approximate 2-bit setup preserves full `BF16`/`FP8` Kimi-K3.1-Pro reasoning quality.
2. **Pre-fence monologue leak (`H05_Py_MergeIntervals`) & post-fence repetition (`H04_Py_Palindrome`)**: Because `CODE_SYNTAX` routing activates once a code fence opens, failing to open ```` ``` ```` on token 0 leaves the model in `0-Cold` prose mode (`H05`). Conversely, `H04` emitted 3 complete fenced blocks plus a trailing unclosed fence before stopping.
3. **Cold RDMA latency on code rounds**: Escalating `CODE_SYNTAX` to `k = 12, max_cold = 2, pool_cap = 0` improved Python execution pass rate in this run (`Q09` `7/7`, `Q10` `PASS`, `H04` `5/5`) at the cost of `~1.2–2.0 s/round` during cold coding rounds until those experts populate the GPU LRU.
4. **Future Work — 2×2 Controlled Factor Isolation**: In the current runs, maximizing speculative acceptance length $\tau$ (`MAXSPEED K6`: $\tau = 6.48$, `6/10`) did **not** maximize answer quality (`Winner`: $\tau = 5.36$, `v1 10/10` / `v2 9/10`). One possible explanation is that quantization changes target logit margins, allowing relaxed Crossword acceptance to follow drafter trajectories more frequently; this hypothesis remains to be tested. A dedicated 2×2 factorial experiment (`Fixed K8` vs. `State-Adaptive Routing` × `Strict Top-1` vs. `State-Dependent Crossword`) holding Spine, drafter, initial LRU state, prompt order, and generation budget constant is planned to isolate each mechanism's exact contribution.

---

## 4. Build, Convert, Optional WFSA / RDMA Server, and Run

### Prerequisites & Model Licenses
- NVIDIA DGX Spark (`GB10`, `sm_121a`) with CUDA Toolkit (`nvcc`), `g++` (C++17), and Python 3 (`numpy`; `torch` is only needed if running optional `train_kimi_dflash2_b16.py`).
- Optional: `libibverbs-dev` on both GB10 (`ENABLE_RDMA=1`) and the remote NVMe storage host if using 100GbE RoCEv2 backing.
- **Model & Drafter Weights (Not Included)**: Obtain `nvidia/Kimi-K3.1-Pro-NVFP4` (or compatible `Kimi-K3.1-Pro` weights), `tiktoken.model`, and either official `DSpark` or self-distilled `DFlash2` drafter weights separately, complying with the **NVIDIA Open Model Agreement**, the **Kimi-K3.1-Pro License**, and any applicable drafter license.

### 4.1 Build & Gate-1 Verification (Run Before Any Benchmark)
```bash
cd kimi-k31-pro-gb10

# Local NVMe build (default; compiles with -Wall -Wextra -Werror):
bash legacy_v7/build_gb10.sh

# Or with optional 100GbE RoCEv2 RDMA client enabled:
ENABLE_RDMA=1 bash legacy_v7/build_gb10.sh

# Gate-1 GPU & CPU self-tests (run GPU binaries before launching the ~100 GiB server):
./build/test_kimi_v7_gb10_spine_quant_gpu --self-test
./build/test_kimi_v7_single_loop_gpu 0
python3 src/test_kimi_v7_automaton_drafter_cpu.py
python3 src/test_kimi_dspark_sparse_markov_cpu.py
python3 src/test_kimi_v7_prompt_lookup_cpu.py
python3 src/test_kimi_v7_server_cpu.py
```

### 4.2 Stream-Convert Safetensors -> `v7-store`
```bash
# Dry-run disk trajectory check (uses actual CLI flags of kimi_v7_stream_convert_96shards.py):
python3 src/kimi_v7_stream_convert_96shards.py \
  --reuse-dir /path/to/Kimi-K3.1-Pro-NVFP4 \
  --index-json /path/to/Kimi-K3.1-Pro-NVFP4/model.safetensors.index.json \
  --out-root /path/to/kimi-k31-v7-store \
  --converter-bin ./build/kimi_v7_pack_converter \
  --dry-run

# Run full conversion (omitting --dry-run):
python3 src/kimi_v7_stream_convert_96shards.py \
  --reuse-dir /path/to/Kimi-K3.1-Pro-NVFP4 \
  --index-json /path/to/Kimi-K3.1-Pro-NVFP4/model.safetensors.index.json \
  --out-root /path/to/kimi-k31-v7-store \
  --converter-bin ./build/kimi_v7_pack_converter
```

### 4.3 Optional: Build Static WFSA (`.kwfsa`)
The audited live server loaded a prebuilt `.kwfsa` (`2,416,679` states, `225.2 MiB`) compiled from non-overlapping text + Python stdlib via [`src/build_kimi_wfsa_corpus.py`](src/build_kimi_wfsa_corpus.py):
```bash
python3 src/build_kimi_wfsa_corpus.py \
  --tok-model /path/to/tiktoken.model \
  --lib-path ./build/libkimi_v7_automaton_drafter.so \
  --out ./build/kimi_v7_static.kwfsa
```
Pass `WFSA_PATH=./build/kimi_v7_static.kwfsa` to `run_gb10_server.sh` (and optionally `--automaton-policy-pattern "<regex>"` for Policy-DFA). If omitted, the server runs without static WFSA or Policy-DFA rules.

### 4.4 Optional: Self-Distill DFlash2 (`b=16`) Drafter
The audited 93-layer benchmarks used a self-distilled `DFlash2 (b=16)` drafter trained from **39 teacher traces collected using benchmark-keyword filtering** (`3,054` total generated tokens split across training and held-out validation anchors, `450` LoRA+head steps; SHA256 digests and post-hoc `39 × 15` overlap check confirming `0` exact matches and `max char 8-gram Jaccard = 0.0064` are recorded in [`results/gb10_v7_boot_memory_and_gate1_log.json`](results/gb10_v7_boot_memory_and_gate1_log.json)). The current [`src/collect_kimi_dflash2_traces.py`](src/collect_kimi_dflash2_traces.py) further hardens overlap filtering with full-text SHA256, substring, keyword, and 8-gram Jaccard checks against all 15 benchmark prompts (`Q01..Q10` and `H01..H05`).

Prompt inputs accepted by [`src/collect_kimi_dflash2_traces.py`](src/collect_kimi_dflash2_traces.py):
- `--en-jsonl`: JSONL file where each line has `{"text": "..."}`. A small MIT smoke-test sample (16 bilingual/code prompts disjoint from `Q01..Q10` and `H01..H05`) is bundled at [`benchmarks/sample_dflash2_prompts.jsonl`](benchmarks/sample_dflash2_prompts.jsonl).
- `--dolly-ja` *(optional)*: JSON array of `{"instruction": "...", "input": "..."}` records (for full bilingual distillation, users can supply a third-party Japanese instruction dataset such as `databricks-dolly-15k-ja` subject to its own license).

```bash
# 1. Collect teacher traces from your running-capable local store (add --moe-rdma-host <ip> for RoCEv2):
python3 src/collect_kimi_dflash2_traces.py \
  --out-dir ./build/dflash2-b16-traces \
  --store-root /path/to/kimi-k31-v7-store \
  --tok-model /path/to/tiktoken.model \
  --dspark-dir /path/to/official-kimi-k31-pro-dspark \
  --build-dir ./build \
  --en-jsonl benchmarks/sample_dflash2_prompts.jsonl \
  --n-jp 0 --n-en 16

# 2. Train & export merged DFlash2 (block_size=16) weights (requires PyTorch; run --self-test first):
python3 src/train_kimi_dflash2_b16.py --self-test
python3 src/train_kimi_dflash2_b16.py \
  --base-dspark-dir /path/to/official-kimi-k31-pro-dspark \
  --global-spine /path/to/kimi-k31-v7-store/spine/global_spine.safetensors \
  --trace-dir ./build/dflash2-b16-traces \
  --out-dir ./build/kimi-k31-pro-dflash2-b16 \
  --steps 450
```

### 4.5 Optional: Build & Run Remote NVMe RoCEv2 Storage Server
On the remote Linux NVMe host storing `/path/to/kimi-k31-v7-store` (with `libibverbs-dev`):
```bash
# Build RDMA storage server (omit -DKIMI_V7_ENABLE_RDMA -libverbs for TCP-only testing):
g++ -O3 -std=c++17 -Wall -Wextra -Werror -DKIMI_V7_ENABLE_RDMA -fopenmp \
  -Isrc src/kimi_v7_rdma_server.cpp -o build/kimi_v7_rdma_server -libverbs -lpthread

# Launch storage server (adjust --dev / --gid / --host for your RoCEv2 NIC):
ulimit -l unlimited
./build/kimi_v7_rdma_server \
  --store-root /path/to/kimi-k31-v7-store \
  --host 0.0.0.0 --port 19890 --dev rocep97s0f0 --gid 3 --threads 16
```

### 4.6 Launch GB10 V7 Server (Safe Localhost Defaults)
```bash
# Localhost-only default (HOST=127.0.0.1, online WFSA learning OFF by default):
STORE_ROOT=/path/to/kimi-k31-v7-store \
TOK_MODEL=/path/to/tiktoken.model \
DSPARK_DIR=/path/to/kimi-k31-pro-dspark-or-dflash2 \
bash legacy_v7/run_gb10_server.sh

# Optional: set MOE_RDMA_HOST=<storage-host-ip> (with ENABLE_RDMA=1 build) for remote NVMe backing,
# WFSA_PATH=./build/kimi_v7_static.kwfsa for static WFSA,
# ENABLE_HIPPOCAMPUS=1 for single-user opt-in online WFSA learning,
# HOST=0.0.0.0 only on a trusted network.
```
> **Security Note**: `kimi_v7_server.py` has no built-in authentication and sets `Access-Control-Allow-Origin: *` for local WebUI convenience. Keep the default `HOST=127.0.0.1` and `ENABLE_HIPPOCAMPUS=0` unless running behind an authenticating reverse proxy or on an isolated single-user network.

---

## 5. Files

- [`install_kimi_ktr4_dgx_spark.sh`](install_kimi_ktr4_dgx_spark.sh) — **[CURRENT]** Dual `2× 4TB DGX Spark` (`sm_121a`) KTR4 builder (all 5 libs + `kimi_v7_rdma_server` + `kimi_ktr4_server.py` + `10/10` & `12/12` Gate-1).
- [`install_kimi_ktr4_4xv100_32g_2x3090.sh`](install_kimi_ktr4_4xv100_32g_2x3090.sh) — **[CURRENT]** `V100×N + RTX 3090×N` (`sm_70;sm_86`) KTR4 builder (verified on real CUDA 12.4 silicon).
- [`run_kimi_ktr4_dual_dgx_spark.sh`](run_kimi_ktr4_dual_dgx_spark.sh) / [`run_kimi_ktr4_8xv100_16g_2x3090.sh`](run_kimi_ktr4_8xv100_16g_2x3090.sh) / [`run_kimi_ktr4_4xv100_32g_2x3090.sh`](run_kimi_ktr4_4xv100_32g_2x3090.sh) — **[CURRENT]** KTR4 launchers.
- [`legacy_v7/build_gb10.sh`](legacy_v7/build_gb10.sh) & [`legacy_v7/run_gb10_server.sh`](legacy_v7/run_gb10_server.sh) — Archived `V7` single-GB10 build & launch scripts.
- [`src/`](src/) — Standalone C++/CUDA kernels, C++ Product Automaton, RDMA storage server, WFSA corpus compiler, converter, optional DFlash2 training scripts, and Gate-1 tests.
- [`benchmarks/eval_v7_10q_and_heldout5q.py`](benchmarks/eval_v7_10q_and_heldout5q.py) — Exact verbatim 15-question prompts (`Q01..Q10` + `H01..H05`), isolated opt-in subprocess grader (`--allow-unsafe-code-exec`, `--grader-version v1|v2`), strict offline JSON re-grader, and live server runner.
- [`benchmarks/sample_dflash2_prompts.jsonl`](benchmarks/sample_dflash2_prompts.jsonl) — 16 MIT zero-leak bilingual/code sample prompts for smoke-testing `src/collect_kimi_dflash2_traces.py`.
- [`docs/`](docs/) — 4-stage architecture poster (`kimi_v7_gb10_pipeline_poster.jpg`).
- [`results/`](results/) — Sanitized JSON logs backing the kernel, local-storage, 93-layer 10Q/4-arm/held-out, GB10 boot-memory + Gate-1 GPU tests, and WFSA/DFlash2 SHA256 provenance digests reported in this document.

---

## License

The original KISNnoichigeki source code, kernels, and scripts in this directory are released under the **MIT License** (see repository root [`LICENSE`](../LICENSE)). No model weights are distributed. Users must obtain any third-party model and drafter weights separately and comply with their respective licenses, including the **NVIDIA Open Model Agreement** and the **Kimi-K3.1-Pro License**, as applicable.
