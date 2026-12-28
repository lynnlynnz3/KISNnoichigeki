# Changelog — `ds41-mxfp4-lossless-gb10`

All notable engineering upgrades, kernel optimizations, and bug fixes for **DeepSeek-V4.1-Flash (552B) 100% Unmodified 4-bit MXFP4 Lossless** on 1× NVIDIA DGX Spark (GB10, `sm_121a`, 128 GiB UMA, Local NVMe, `Swap = 0 B`).

---

## [V8.1 — Synapse-Direct] — 2026-12-28

### New Features
- **Direct-Coupled Attention→Expert Residual Router (`'ZR72'`, `scripts/train_synapse_direct_routers.py`)**:
  - Learns a residual projection directly from layer $\ell$'s hidden/attention output to layer $\ell+1$ (and 2-hop $\ell+2$) MoE router logits, bypassing the serial wait on high-jump layers.
  - Strictly held-out verified (`80/20` chronological split, `train=808 / val=203`) with zero regressions across all 39 transitions and major gains on residual-jump layers: **`L00→L01 +10.2 pp R@8`**, **`L14→L15 +13.7 pp R@8 / +18.4 pp R@16`**, **`L18→L19 +5.4 pp R@8`**.
  - Achieves **`80.9%` live prefetch hit rate (`5,344 / 6,604`, `4,189` neural hits)** on GB10 local Gen4 NVMe.
- **True GPU Compute ∥ Lookahead + NVMe Prefetch Overlap (`src/unit_gpu_v81_synapse_direct_mxfp4.cu`)**:
  - Flipped the hit-path dispatch order so `dispatch_v70_fused_experts` (`m = 1..2`) and Blackwell `sm_121a` FP4 Tensor Core `dispatch_exact_unit_list` (`m ≥ 3`) launch **first** on GPU streams, overlapping `'ZR72'` lookahead scoring and `io_uring O_DIRECT` NVMe prefetch submission behind active GPU execution.
- **Compiled `'ASCH'` Schedules for Both Local Gen4 & Local Gen5 NVMe (`asch/`)**:
  - `asch/automaton_schedule_gen4.asch` (492 B): tuned for GB10 local Gen4 NVMe (`~4.6 GiB/s`, `5,461` slots = `96.0 GiB`, `BOOST=[0,1,11,15,19,39]`, `SHRINK=[6,25,28,29]`).
  - `asch/automaton_schedule_gen5_10g.asch` (492 B): precompiled for conservative sustained PCIe Gen5 NVMe (`10.0 GiB/s` random 18 MiB `O_DIRECT`, `wrap_pf_k=6`), accompanied by a transparent step-by-step analytical projection from measured `[SDV2_STEP_PROF]` timings.
- **Built-in 0.1 ms Step-Breakdown Profiler (`[SDV2_STEP_PROF]`)**:
  - Logs per-step `tc`, `tot`, `wrap(dspark+lmh)`, `intra(attn+shexp)`, `moe`, `io`, `reap`, fused multiplicity histogram (`m1..4`), and Tensor Core expert count (`tc_exps`).

### Bug Fixes
- **Fixed Unconditional `il == 0` Prefetch Reap Stall**:
  - *Issue*: `bool need_wait = (il == 0);` forced a synchronous `io_uring` wait at Layer 0 on every decode step even when no in-flight prefetch targeted an active expert of Layer 0, accumulating multi-second blocking `reap` stalls across a run.
  - *Fix*: Switched to demand-driven non-blocking reap (`bool need_wait = false;`), blocking **only** when an in-flight prefetch matches an active `(il, e)` of the current layer (`reap` cut to `1.3–5.2 ms/step`, `tail_sync = 0.0 ms`).
- **Fixed Speculative Verification `prefill_bypass_admit` Threshold (`tc >= 8 → tc > 20`)**:
  - *Issue*: With `LLAMA_UNIT_GPU_PREFILL_BYPASS_ADMIT=1`, the old `tc >= 8` guard could mistakenly treat large speculative verification batches (`tc ≤ 16`) as prefill chunks and bypass Exact CLOCK-LRU cache admission.
  - *Fix*: Raised the bypass threshold to `tc > 20` on both miss-classification paths so speculative decoding always admits working-set experts cleanly.
- **Fixed `.asch` Overriding Explicit `LLAMA_UNIT_GPU_GAP_PREFETCH_K` Environment Variable**:
  - *Issue*: `load_automaton_schedule()` unconditionally overwrote `s.gap_prefetch_k` with `hdr.wrap_pf_k`, silently ignoring user-provided `LLAMA_UNIT_GPU_GAP_PREFETCH_K`.
  - *Fix*: Explicit `LLAMA_UNIT_GPU_GAP_PREFETCH_K` now cleanly takes precedence over the `.asch` default when set.
- **Fixed Hardcoded Skip of Residual-Jump Layers `L01` and `L15` (`LLAMA_UNIT_GPU_ZR_SKIP_LAYERS=0`)**:
  - *Issue*: Legacy v7.2 raw zero-shot routing skipped `L01` and `L15` by default because raw unadapted next-layer routing had low accuracy on jump layers—which inadvertently disabled `Synapse-Direct`'s two highest-lift residual router layers (`L00→L01 +10.2 pp`, `L14→L15 +18.4 pp R@16`).
  - *Fix*: Launch scripts now set `LLAMA_UNIT_GPU_ZR_SKIP_LAYERS=0` (skipping only `L00` which has no predecessor MoE layer), unlocking both jump layers.
- **Fixed Standalone `libllama.so` Pinning (DSpark Acceptance Regression Prevention)**:
  - *Issue*: Sharing a single `libllama.so.0.4.1` symlink across multi-model experimental directories caused a different model's `libllama.so` build to silently replace DS41's hidden-state extraction hooks, dropping official DSpark acceptance from `80–91%` down to `46–69%` and cutting throughput by ~25%.
  - *Fix*: Pinned DS41 standalone runtime directories to the verified DS41 `libllama.so.0.4.1` (MD5 `8ce3bf22bdc9fa6ce6ac7c8829e90945`), restoring **`80.8–84.9%` aggregate DSpark acceptance (`91.0%` on `code_py`)** and **`25.97 tok/s` same-context peak**.

---

## [V8.0 — ASCH Compiled Automaton] — 2026-12-26
- Introduced 4-pass `'ASCH'` binary schedule compiler (`automaton_scheduler_compiler.py`), non-uniform per-layer cache quotas (`BOOST` / `NEUTRAL` / `SHRINK`), dual-stream fused (`m = 1..2`) + FP4 Tensor Core (`m ≥ 3`) hit dispatch, and frequency-gated CLOCK-LRU admission (`S3-FIFO` inspired).
- Reached `10.13 tok/s` COLD / `10.18 tok/s` WARM / `25.75 tok/s` same-context peak on GB10 local Gen4 NVMe (`v7.3` / `V8.0`).

---

## [v1.0 (v66) — Initial Public Release] — 2026-12-24
- Initial MIT release of 100% unmodified 4-bit MXFP4 lossless DS41-552B on 1× DGX Spark (`9.59–9.84 tok/s` decode, `5.85–6.29 tok/s` E2E, `Swap = 0 B`):
  - `MADV_NOHUGEPAGE` zero-compaction UMA pool (`io_uring O_DIRECT` `~4.8 GiB/s`).
  - Blackwell `sm_121a` native MXFP4 Tensor Core kernel (`mma.sync.aligned.m16n8k64...e2m1`).
  - `SPEC_ADMIT_MAX_TC` speculative cache admission fix.
  - Expert-only `Q2_K` official DSpark compactor (`7.43 GiB → 4.79 GiB`).
  - Deterministic Gap Scheduler (2-phase deferred unpin + `L39 → L0` async wrap prefetch).
