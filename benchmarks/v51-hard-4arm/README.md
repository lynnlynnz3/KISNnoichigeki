# KISNnoichigeki v5.1 / v5.2 — Controlled 6-Arm Hard Benchmark (`Hard-8` / `Hard-16`) & Standard-16 Audit Artifacts

All raw per-problem outputs, extracted answers, deterministic grading verdicts, branch routing decisions (`Branch 1 / 2 / 3A / 3B / 3C`), `CHECK_KV_REUSE` exactness diagnostics, latencies, GPU temperatures, and `Swap = 0 B` telemetry from our real-silicon `1× NVIDIA DGX Spark (GB10)` + `1× Apple M1 Max 64 GB` runs.

See full analysis & methodology in:
- **[🆕 `v5.2` Arm-6 Control, Branch 3C, Hard-16 & KV/CSA Rollback Audit](../../docs/V5_2_ARM6_BRANCH3C_AND_HARD16_AUDIT.md)**
- **[`v5.1` 3-Branch Adaptive & Parameter Disclosure Report](../../docs/V5_1_ADAPTIVE_3BRANCH_AND_4ARM_AUDIT.md)**

## Files in This Directory

| File | Contents | Key Verified Result |
|---|---|---|
| [`fetch_hard40_dataset.py`](fetch_hard40_dataset.py) | Official Hugging Face dataset fetcher (`fingertap/GPQA-Diamond` test `0..19` + `HuggingFaceH4/aime_2024` train `0..19`) | Deterministic 40-question dataset generator |
| [`run_hard_benchmark.py`](run_hard_benchmark.py) | Universal 6-arm runner with deterministic exact grading + thermal (`< 75°C`) & `Swap == 0 B` guard | Reproduces all 6 arms cleanly |
| [`health_v52.json`](health_v52.json) | **`v5.2` Startup `CHECK_KV_REUSE` Self-Test:** DSV4 hybrid SWA/CSA/HCA/LID `seq_rm` numerical audit | Caught upstream DSV4 compressed-KV rollback leak (`prompt_cut cos=0.9486, max_diff=5.30`) and auto-gated `kv_reuse_enabled=false` |
| [`arm1_qwen30b_hard16.json`](arm1_qwen30b_hard16.json) | **Arm 1:** `Qwen3-30B-A3B-4bit` standalone (M1 Max MLX, `max_tokens=1024`) | Hard-8: `1/8` (`12.5%`) · Hard-16: `3/16` (`18.8%`) · `11.0 s` |
| [`arm2_strict_full_expert_ar_hard8.json`](arm2_strict_full_expert_ar_hard8.json) | **Arm 2:** Strict Full-Expert Quantized AR (`3.84 BPW` MXFP4/Q4_K GGUF, **zero dynamic MoE/neuron pruning**: `M=2304, md=2304, mtk=0, cb=0, TC=0`) | Hard-8: **`3/8` (`37.5%`)** · `4.90 avg / 5.89 peak tok/s` · `146.8 s` · `<= 50°C`, `Swap=0 B` |
| [`arm3_r862_pure_ar_hard16.json`](arm3_r862_pure_ar_hard16.json) | **Arm 3:** `R862` Aggressive Approx Pure AR (`M=768, md=128, mtk=4, cb=0.15, TC=3`) | Hard-8: **`3/8` (`37.5%`)** · Hard-16: `4/16` (`25.0%`) · **`15.23 tok/s`** · `<= 59°C`, `Swap=0 B` |
| [`arm4_v5_old_crossword_hard40.json`](arm4_v5_old_crossword_hard40.json) | **Arm 4:** Old V5 2-Branch Crossword (`R862`) | Hard-8: `1/8` (`12.5%`, `R=0%`) · Hard-16: `3/16` (`18.8%`, **`R=0%`**) · Hard-40: `9/40` (`22.5%`) |
| [`arm6_pure_ar_matched_hard16.json`](arm6_pure_ar_matched_hard16.json) | **🆕 Arm 6 (Matched Control):** Pure 552B/748.49B AR (`M=768, md=256, mtk=0, cb=0.0, TC=3`, **NO Crossword**, exact `1024` budget) | Hard-8: **`3/8` (`37.5%`, `61.6 s`)** · Hard-16: **`4/16` (`25.0%`, `67.3 s`, `14.35 tok/s`)** · `<= 58°C`, `Swap=0 B` |
| [`arm5_v51_adaptive_3branch_hard8.json`](arm5_v51_adaptive_3branch_hard8.json) | **Arm 5 (`v5.1`):** 3-Branch Adaptive Crossword (`M=768, md=256, mtk=0, cb=0.0, TC=3`) | Hard-8: **`4/8` (`50.0%`, `R=150%`)** · `89.4 s` · `0%` fallback · `<= 56°C`, `Swap=0 B` |
| [`arm5_v52_adaptive_3c_hard16.json`](arm5_v52_adaptive_3c_hard16.json) | **🆕 Arm 5 (`v5.2`):** Adaptive 3-Branch + **Branch 3C** + Full-Seq Critical Scan + Fail-Closed (`1024` budget parity) | Hard-8: **`3/8` (`37.5%`, `R=100%`, `73.2 s`)** · Hard-16: **`5/16` (`31.2%`, `R>=100%`, `79.8 s`)** · `2` B1 / `1` B3B (`KV=1`) / `3` B3C / `10` B3A / `0` FB · `942` verified tokens kept |
| [`v51_standard16.json`](v51_standard16.json) | **Standard-16 (`v5.1`):** `MMLU 8 + GSM8K 4 + HumanEval 4 exec()` + 2 Hot | **`16/16` (`100.0%`)** — rescued `MMLU_machine_learning` (`15/16 → 16/16`) · `<= 53°C`, `Swap=0 B` |
| [`v52_standard16.json`](v52_standard16.json) | **Standard-16 (`v5.2`):** `MMLU 8 + GSM8K 4 + HumanEval 4 exec()` + 2 Hot | **`15/16` (`93.8%`)** — `MMLU 8/8` (rescued `MMLU_ML`), `HumanEval 4/4`, `GSM8K 3/4` (honest `734` rounding audit), `0` FB · `<= 52°C`, `Swap=0 B` |
