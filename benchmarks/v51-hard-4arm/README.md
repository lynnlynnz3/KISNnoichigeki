# KISNnoichigeki v5.1 — Controlled 5-Arm Hard Benchmark & Standard-16 Audit Artifacts

All raw per-problem outputs, extracted answers, deterministic grading verdicts, branch routing decisions, latencies, GPU temperatures, and `Swap = 0 B` telemetry from our real-silicon `1× NVIDIA DGX Spark (GB10)` + `1× Apple M1 Max 64 GB` verification runs.

See full analysis & methodology in **[`docs/V5_1_ADAPTIVE_3BRANCH_AND_4ARM_AUDIT.md`](../../docs/V5_1_ADAPTIVE_3BRANCH_AND_4ARM_AUDIT.md)**.

## Files in This Directory

| File | Contents | Key Verified Result |
|---|---|---|
| [`fetch_hard40_dataset.py`](fetch_hard40_dataset.py) | Official Hugging Face dataset fetcher (`fingertap/GPQA-Diamond` test `0..19` + `HuggingFaceH4/aime_2024` train `0..19`) | Deterministic 40-question dataset generator |
| [`run_hard_benchmark.py`](run_hard_benchmark.py) | Universal 5-arm runner with deterministic exact grading + thermal (`< 75°C`) & `Swap == 0 B` guard | Reproduces all 5 arms cleanly |
| [`arm1_qwen30b_hard16.json`](arm1_qwen30b_hard16.json) | **Arm 1:** `Qwen3-30B-A3B-4bit` standalone (M1 Max MLX, `max_tokens=1024`) | Hard-8: `1/8` (`12.5%`) · Hard-16: `3/16` (`18.8%`) · `42.2 tok/s` |
| [`arm2_strict_full_expert_ar_hard8.json`](arm2_strict_full_expert_ar_hard8.json) | **Arm 2:** Strict Full-Expert `552B/748.49B` Pure AR (**ZERO approx**: `M=2304, M_DEMAND=2304, MID_TOPK=0, CACHE_BONUS=0.0, TC_UNION=0`) | Hard-8: **`3/8` (`37.5%`)** · `4.90 avg / 5.89 peak tok/s` · `146.8 s` · `<= 50°C`, `Swap=0 B` |
| [`arm3_r862_pure_ar_hard16.json`](arm3_r862_pure_ar_hard16.json) | **Arm 3:** `R862` Aggressive Approx Pure AR (`M=768, M_DEMAND=128, MID_TOPK=4, CACHE_BONUS=0.15, TC_UNION=3`) | Hard-8: **`3/8` (`37.5%`)** · Hard-16: `4/16` (`25.0%`) · **`15.23 tok/s`** (`3.11×` vs Arm 2) · `<= 59°C`, `Swap=0 B` |
| [`arm4_v5_old_crossword_hard40.json`](arm4_v5_old_crossword_hard40.json) | **Arm 4:** Old V5 2-Branch Crossword (`R862`) | Hard-8: `1/8` (`12.5%`, **`R = 0.0%`**) · Hard-40: `9/40` (`22.5%`) · `<= 48°C`, `Swap=0 B` |
| [`arm5_v51_adaptive_3branch_hard8.json`](arm5_v51_adaptive_3branch_hard8.json) | **Arm 5 (NEW `v5.1`):** 3-Branch Adaptive Crossword (`M=768, M_DEMAND=256, MID_TOPK=0, CACHE_BONUS=0.0, TC_UNION=3`, in-process 552B AR escalation) | Hard-8: **`4/8` (`50.0%`, GPQA `3/4 = 75%`, `R = 150%`)** · AR `13.1–15.2 tok/s` · `0%` fallback · `<= 56°C`, `Swap=0 B` |
| [`v51_standard16.json`](v51_standard16.json) | **Standard-16 (`v5.1`):** `MMLU 8 + GSM8K 4 + HumanEval 4 exec()` + 2 Hot re-runs | **`16/16` (`100.0%`)** — rescued `MMLU_machine_learning` (`15/16 → 16/16`) · `5` B1 / `2` B2 / `9` B3A / `0` FB · `<= 53°C`, `Swap=0 B` |
