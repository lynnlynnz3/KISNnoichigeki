# KISNnoichigeki `V6.6.1` — Lossless Greedy Speculative Decoding Certification & Bug #5 Multi-Step KV Rollback Fix

> **Lossless Greedy Speculative Decoding for Ultra-Low-Bit MoE Models**
>
> *Algorithmically equivalent to greedy autoregressive decoding, with experimentally verified token-exact parity against the same quantized target (`Swap = 0 B`).*
>
> **超低ビット MoE モデルにおける Lossless Greedy 投機推論（`V6.6.1` 認定レポート）**
> 同一の量子化ターゲットモデル（2-bit `H64-VQ` Track A および Pure 4-bit `MXFP4` Track C）に対し、投機推論（DSpark）が逐次自己回帰推論（AR）と **アルゴリズム的に等価** であることを、4 種の独立検証実験（未見 100 問生トークン ID 完全一致・意図的誤ドラフト 92 条件・KV 境界 `128..32768` 網羅＋Bug #5 修正・非同質 6 入力×全 40 層ビット一致）および数学的帰納法証明によって確認しました。
>
> **Scope Disclosure:** `"Lossless Greedy Speculative Decoding"` certifies exact equivalence to the **same quantized target model** under greedy decoding (`T = 0.0`) — **not** `"Lossless Quantization"` (2-bit weights remain lossy relative to 4-bit/FP16). Track B (`Hybrid M=256` batch-union top-M), Crossword `R689` Relaxed Acceptance, and stochastic sampling (`T > 0`) are explicitly outside the Lossless Greedy claim scope (see Section 6).

---

## 1. Executive Summary: All 4 Certification Experiments (`1× Gen4 GB10`, 552B `DeepSeek-V4.1`, `Swap = 0 B`)

Following the external audit criteria proposed after `V6.6`, **`V6.6.1`** adds all four verification pillars AND fixes **Bug #5** (`src/llama-kv-cache-dsv4.cpp` multi-step rollback snapshot plane shift) uncovered directly by Experiment #3a:

| # | Certification Pillar | Test Scope (`1× Gen4 GB10`, `LLAMA_KISN_EXACT_T1_MATCH=1`, `Swap = 0 B`) | Verified Result | Raw JSON & Harness |
|---|---|---|---|---|
| **Exp #1** | **Unseen Prompt Raw Token-ID Parity** | **Track A (`M=0` 2-bit H64-VQ)**: `100` unseen prompts across `10` domains, `max_tokens=512`<br>**Track C (`M=-1` Pure 4-bit MXFP4)**: `10` domain-representative unseen prompts, `max_tokens=256` | **Track A**: **`32,386 / 32,386`** raw tokens, `token_mm=0`, `seq_mm=0`, `eos_mm=0` (`66/100` EOS, 95% 1-sided UCB = **`2.95%`**)<br>**Track C**: **`1,573 / 1,573`** raw tokens, `token_mm=0`, `seq_mm=0`, `eos_mm=0` (`7/10` EOS) | [`v661_gb10_exp1_100prompts_tokids.json`](../benchmarks/kisn-v6-kit/results/v661_gb10_exp1_100prompts_tokids.json)<br>[`bench_v661_exp1_100prompts_tokids.py`](../benchmarks/kisn-v6-kit/bench_v661_exp1_100prompts_tokids.py) |
| **Exp #2** | **Adversarial Wrong-Draft Matrix** | Draft lengths `K = 1..7` (`batch = K+1 = 2..8`) × `7` adversarial patterns (`all_correct`, `wrong_at_0`, `wrong_at_1`, `wrong_at_2`, `wrong_at_last`, `all_random`, `fake_eos_mid`) on BOTH Track A & Track C | **`92 / 92 PASS`** (`46/46` Track A + `46/46` Track C), **`595` forced KV rollbacks**, `token_mm=0`, **`logit_bit_diffs=0`** | [`v661_gb10_exp2_exp3_certified.json`](../benchmarks/kisn-v6-kit/results/v661_gb10_exp2_exp3_certified.json)<br>[`verify_v661_exp2_exp3_gb10.cpp`](../patches/gb10/verify_v661_exp2_exp3_gb10.cpp) |
| **Exp #3a** | **Exhaustive KV-Cache & DSV4 Rollback Boundary Sweep** | Speculative batch straddling **all 9 power-of-2 boundaries** `127\|128`, `255\|256`, `511\|512`, `1023\|1024`, `2047\|2048`, `4095\|4096`, `8191\|8192`, `16383\|16384`, `32767\|32768` with forced partial rejection + `llama_memory_seq_rm` rollback + re-decode | **`9 / 9 PASS`** after **Bug #5** fix: **`pre_boundary_bit_diffs = 0`**, **`post_rollback_bit_diffs = 0`**, `max_abs = 0.0`, `token_mismatches = 0` across **every boundary `128..32768`**! | [`v661_gb10_exp2_exp3_certified.json`](../benchmarks/kisn-v6-kit/results/v661_gb10_exp2_exp3_certified.json)<br>[`apply_v66_oracle_parity_fixes.py`](../patches/gb10/apply_v66_oracle_parity_fixes.py) |
| **Exp #3b** | **Heterogeneous 6-Input All-6-Position 40-Layer MoE Audit** | `6` distinct inputs with distinct expert routes in a single `T=6` batch across **all 40 MoE layers (`L00..L39`)**, verifying **all 6 positions `0..5`** (`7,372,800` floats per track) against independent `T=1` | **Track A (2-bit)**: **`0 / 7,372,800` bit diffs** (`ma=0.0`)<br>**Track C (Pure 4-bit)**: **`0 / 7,372,800` bit diffs** (`ma=0.0`) | [`v661_gb10_exp2_exp3_certified.json`](../benchmarks/kisn-v6-kit/results/v661_gb10_exp2_exp3_certified.json) |
| **Exp #4** | **Algorithmic Equivalence Proof** | Formal 5-condition mathematical induction proof of greedy AR equivalence + explicit audit of tie-breaking, EOS/EOG handling, and KV rollback invariants | **Proved (Section 5)** — maps directly to Bugs #1–#5 and Strict Top-1 acceptance code | Section 5 below |

---

## 2. Bug #5 Discovery & Exact Fix: Multi-Step DSV4 Rollback Snapshot Plane Shift (`src/llama-kv-cache-dsv4.cpp`)

**Experiment #3a immediately earned its keep by catching a real 5th bug** that had also caused the historical `V6.0.2` `4,508`-token multi-step rollback drift (`cos = 0.99914557`) noted in `V6.5.1`/`V6.6`!

### Root Cause (`dsv4_build_comp_plan` in `src/llama-kv-cache-dsv4.cpp`)
DeepSeek-V4.1's compressed sparse/hybrid attention (`DSV4 CSA/HCA`) maintains `n_rs_seq` rollback snapshot planes (`d = 1..n_rs_seq`) so `llama_memory_seq_rm` can restore exact pre-speculation compressed state. When a single `T=1` decode step ran (`n_seq_tokens = 1`) after earlier steps, the snapshot builder executed:

```cpp
// BEFORE (Bug #5): Whenever d > n_seq_tokens, all deeper rollback planes were overwritten from Plane 0!
for (uint32_t d = 1; d <= n_rs_seq; ++d) {
    const int64_t dst_plane = (int64_t) d*state_rows;
    const uint32_t prefix = d <= n_seq_tokens ? n_seq_tokens - d : 0;

    for (uint32_t r = 0; r < state_size; ++r) {
        int32_t src = (int32_t) (stream_off + r);  // <-- BUG: always read Plane 0 instead of shifting prior planes!
```

When a multi-step `T=1` sequence was rolled back (`llama_memory_seq_rm`), `Plane d` (`d > 1`) contained a stale copy of `Plane 0` instead of the shifted prior snapshot `prev_plane = min(n_rs_seq, rollback + (d - n_seq_tokens))`. Before this fix, Exp #3a showed `token_mismatches = 0` yet `pre_boundary_bit_diffs ~ 387,840` (`max_abs = 0.52..4.20`) at `B = 128..32768`.

### Exact Non-Heuristic Fix (Added to `patches/gb10/apply_v66_oracle_parity_fixes.py`)
```cpp
// AFTER (V6.6.1 Bug #5 Fix): Shift prior rollback snapshot planes intact when d > n_seq_tokens.
for (uint32_t d = 1; d <= n_rs_seq; ++d) {
    const int64_t dst_plane = (int64_t) d*state_rows;
    const bool from_ubatch = (d <= n_seq_tokens);
    const uint32_t prefix = from_ubatch ? (n_seq_tokens - d) : 0;
    const uint32_t prev_plane = from_ubatch
        ? 0u
        : std::min<uint32_t>(n_rs_seq, rollback + (d - n_seq_tokens));

    for (uint32_t r = 0; r < state_size; ++r) {
        int32_t src = (int32_t) ((int64_t) prev_plane*state_rows + stream_off + r);
```

### Verification Across All 9 KV Boundaries (`128` through `32,768`)
After applying Bug #5 alongside Bugs #1–#4, **every single boundary in Experiment #3a dropped to ZERO bit differences** (full raw JSON: [`v661_gb10_exp2_exp3_certified.json`](../benchmarks/kisn-v6-kit/results/v661_gb10_exp2_exp3_certified.json)):

| KV Boundary (`pos` straddle) | `rm_ok` | `token_mismatches` | `pre_boundary_bit_diffs` (`3 × 129,280 = 387,840` logits) | `pre_max_abs` | `post_rollback_bit_diffs` (`3 × 129,280 = 387,840` logits) | `post_max_abs` | Status |
|---:|:---:|---:|---:|---:|---:|---:|:---:|
| **`127 \| 128`** *(sliding window)* | `true` | `0` | **`0`** | `0.0` | **`0`** | `0.0` | **PASS** |
| **`255 \| 256`** *(KV pad boundary)* | `true` | `0` | **`0`** | `0.0` | **`0`** | `0.0` | **PASS** |
| **`511 \| 512`** | `true` | `0` | **`0`** | `0.0` | **`0`** | `0.0` | **PASS** |
| **`1023 \| 1024`** | `true` | `0` | **`0`** | `0.0` | **`0`** | `0.0` | **PASS** |
| **`2047 \| 2048`** | `true` | `0` | **`0`** | `0.0` | **`0`** | `0.0` | **PASS** |
| **`4095 \| 4096`** | `true` | `0` | **`0`** | `0.0` | **`0`** | `0.0` | **PASS** |
| **`8191 \| 8192`** | `true` | `0` | **`0`** | `0.0` | **`0`** | `0.0` | **PASS** |
| **`16383 \| 16384`** | `true` | `0` | **`0`** | `0.0` | **`0`** | `0.0` | **PASS** |
| **`32767 \| 32768`** | `true` | `0` | **`0`** | `0.0` | **`0`** | `0.0` | **PASS** |

---

## 3. Experiment #1 Details: 100 Unseen Prompts Full Raw Token-ID Parity

To eliminate string-decoding ambiguity and test generalization far beyond the 6 official prompts, [`bench_v661_exp1_100prompts_tokids.py`](../benchmarks/kisn-v6-kit/bench_v661_exp1_100prompts_tokids.py) evaluates **100 brand-new unseen prompts** across **10 domains** (`algorithms`, `arithmetic`, `coding`, `humanities`, `japanese`, `logic`, `math`, `science`, `systems`, `writing`), comparing **complete raw token ID arrays (including EOS `id = 1`)**, stop reasons (`eos` vs `limit`), and decoded strings under Greedy decoding (`temperature = 0.0`, `LLAMA_KISN_EXACT_T1_MATCH = 1`, `Swap = 0 KiB`):

| Arm (`1× Gen4 GB10`, `Swap = 0 KiB`) | Prompts | `max_tokens` | Total Raw Tokens | `token_mm` | `seq_mm` | `eos_mm` | `text_mm` | Natural EOS | 95% 1-Sided UCB | Agg Dec / E2E (`tok/s`) | Accept Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Track A (`M=0` 2-bit H64-VQ) AR** | `100` | `512` | `32,386` | — | — | — | — | `66 / 100` | — | `18.33 / 17.44` | — |
| **Track A (`M=0` 2-bit H64-VQ) DSpark** | `100` | `512` | `32,386` | **`0`** | **`0`** | **`0`** | **`0`** | `66 / 100` | **`0.0295 (2.95%)`** | `17.33 / 16.47` | `44.83%` |
| **Track C (`M=-1` Pure 4-bit MXFP4) AR** | `10` | `256` | `1,573` | — | — | — | — | `7 / 10` | — | `3.70 / 3.05` | — |
| **Track C (`M=-1` Pure 4-bit MXFP4) DSpark** | `10` | `256` | `1,573` | **`0`** | **`0`** | **`0`** | **`0`** | `7 / 10` | `0.2589` | `2.30 / 2.03` | `45.01%` |

> **Honest Throughput Disclosure (Exp #1 Co-Resident Load):** Exp #1 was intentionally executed under memory-constrained co-resident conditions (`min_avail_gib = 4.76 GiB`, `Swap = 0 KiB`, fixed H64 cache cap), which lowered Track A throughput from `22.86 tok/s` (standalone warm `V6.6`) to `17.33 tok/s` (`AR 18.33 tok/s`). Exp #1 certifies **zero-mismatch raw token-ID parity** across `33,959` combined raw tokens (`32,386` Track A + `1,573` Track C); standalone throughput remains documented separately in [`V6_6_ORACLE_HIDDEN_QUANT_BOUNDARY_AND_LOSSLESS_PARITY.md`](V6_6_ORACLE_HIDDEN_QUANT_BOUNDARY_AND_LOSSLESS_PARITY.md) and recovering non-det `V6.5.1` speed (`25.45 tok/s`) under exact parity is the goal of `V6.7`.

---

## 4. Experiment #2 & #3b Details: Drafter-Independent Correctness & Heterogeneous 40-Layer Parity

### 4.1 Experiment #2: Adversarial Wrong-Draft Matrix (`92 / 92 PASS`)
To prove correctness **independently of drafter quality**, [`verify_v661_exp2_exp3_gb10.cpp`](../patches/gb10/verify_v661_exp2_exp3_gb10.cpp) bypasses the drafter and injects deterministic adversarial draft sequences across every draft length `K = 1..7` (`verify batch T = K+1 = 2..8`, the full exact-T1 batch span) and all 7 acceptance/rejection patterns (`all_correct`, `wrong_at_0`, `wrong_at_1`, `wrong_at_2`, `wrong_at_last`, `all_random`, `fake_eos_mid`):

| Track (`LLAMA_KISN_EXACT_T1_MATCH=1`) | Cells Tested (`K=1..7 × 7 patterns`) | Cells Passed | Forced KV Rollbacks | `token_mismatches` | `max_logit_bit_diffs` |
|---|---:|---:|---:|---:|---:|
| **Track A: 2-bit H64-VQ (`M=0`)** | `46` | **`46 / 46`** | `371` | **`0`** | **`0`** |
| **Track C: Pure 4-bit MXFP4 (`M=-1`)** | `46` | **`46 / 46`** | `224` | **`0`** | **`0`** |
| **Combined** | **`92`** | **`92 / 92 (100%)`** | **`595`** | **`0`** | **`0`** |

*(Note: `wrong_at_1` requires `K >= 2` and `wrong_at_2` requires `K >= 3`, skipping 3 cells out of `7 × 7 = 49` and yielding `5 + 6 + 7 + 7 + 7 + 7 + 7 = 46` distinct cells per track = `92` total cells; `fake_eos_mid` runs across all `K = 1..7`.)*

### 4.2 Experiment #3b: Heterogeneous 6-Input All-6-Position 40-Layer MoE Audit (`40 / 40 Layers, 0 Bits`)
Addressing the `V6.6` audit note that `audit_v66_40L_4bit_oracle.cpp` had replicated a single input `6×`, Experiment #3b constructs a **heterogeneous `T=6` batch from 6 completely distinct tokens/prompts with distinct MoE expert routes** and evaluates **all 6 output slots (`0..5`) across all 40 MoE layers (`L00..L39`)** against 6 independent `T=1` calls (`40 × 6 × 6 × 5120 = 7,372,800` FP32 outputs per track):
- **Track A (`M=0` 2-bit H64-VQ)**: **`0 / 7,372,800` bit diffs (`max_abs = 0.0`)**
- **Track C (`M=-1` Pure 4-bit MXFP4)**: **`0 / 7,372,800` bit diffs (`max_abs = 0.0`)**

---

## 5. Experiment #4: Formal Algorithmic Proof of Greedy Equivalence

Let $f_\theta(x_{1:t}) \in \mathbb{R}^{|V|}$ denote the target quantized model's logit vector after prefix $x_{1:t}$ under deterministic single-token autoregressive execution (`T = 1`, `LLAMA_KISN_EXACT_T1_MATCH = 1`), and define the deterministic greedy rule with lowest-index tie-breaking:
$$x_{t+1}^{\text{AR}} = \arg\max_{v \in V} f_\theta(x_{1:t})_v \quad (\text{ties broken deterministically by smallest } v \text{ via strict } >).$$

### Five Sufficiency Conditions Maintained by KISN `V6.6.1`
For any speculative verification step starting at prefix $x_{1:t}$ with draft sequence $\hat{y}_1, \dots, \hat{y}_K$ ($1 \le K \le 7$, so batch size $T = K + 1 \le 8$):

1. **Prefix-Exact Verifier Logits (`Bugs #1–#4`):** For every position $j \in \{0, \dots, K\}$ in the causal verification batch $[x_t, \hat{y}_1, \dots, \hat{y}_K]$, the logits $L_j$ returned by the `T = K+1` verification call are bit-identical to the `T = 1` autoregressive logits $f_\theta(x_{1:t}, \hat{y}_{1:j})$ (enforced by R841 `slot_pinned`/`overflow_data`, uniform `nwarps=4` `mmvq`, single-pass `mmvf`, non-contiguous `strideC` guard, `fattn` `Q->ne[1]==1` padding-invariant softmax, and associative `Q33.30` integer superaccumulation).
2. **Strict Top-1 Acceptance:** Draft token $\hat{y}_j$ ($j \ge 1$) is accepted if and only if $\hat{y}_j = \arg\max_v L_{j-1, v}$ (with identical strict-`>` lowest-index tie-breaking) and no prior position $i < j$ was rejected or terminated by EOG/EOS.
3. **First-Mismatch Replacement & Bonus Token:** Let $m \in \{1, \dots, K+1\}$ be the first index where either $m = K+1$ (all $K$ draft tokens matched) or $\hat{y}_m \neq \arg\max_v L_{m-1, v}$. The step emits the exact accepted prefix $\hat{y}_1, \dots, \hat{y}_{m-1}$ followed by the verifier's own greedy token $y^*_m = \arg\max_v L_{m-1, v}$ (giving $m \ge 1$ new tokens guaranteed per step).
4. **Exact State & KV Rollback (`Bug #5`):** Before the next step, all KV entries and compressed DSV4 CSA/HCA state planes for positions strictly after $t + m - 1$ (including all rejected draft positions $\hat{y}_m, \dots, \hat{y}_K$) are excised via `llama_memory_seq_rm` with Bug #5's exact snapshot-plane shift (`prev_plane = rollback + (d - n_seq_tokens)`), leaving internal state bit-identical to sequential `T=1` decoding of $x_{1:t+m-1}$.
5. **Identical Termination & EOG/EOS Semantics:** Generation halts immediately at the first emitted token $y$ satisfying `llama_vocab_is_eog(vocab, y)` or when `n_gen == max_tokens`, matching sequential AR identically (verified explicitly by `fake_eos_mid` in Exp #2 and `eos_mismatch_count = 0` in Exp #1).

### Proof by Strong Induction on Generated Length $n$
- **Base case ($n = 0$):** Both AR and DSpark begin from the identical prompt prefix $x_{1:P}$ and identical initial KV/DSV4 state.
- **Inductive step:** Assume at step start that both systems share identical prefix $x_{1:t}$ and bit-identical KV/DSV4 state. By Condition 1, for $j = 0$, $L_0 = f_\theta(x_{1:t})$ bit-for-bit, so $y^*_1 = \arg\max_v L_0 = x_{t+1}^{\text{AR}}$. If $\hat{y}_1 \neq y^*_1$, Condition 3 emits $y^*_1 = x_{t+1}^{\text{AR}}$ and Condition 4 rolls back all rejected slots so state matches AR after $x_{1:t+1}$. If $\hat{y}_1 = y^*_1 = x_{t+1}^{\text{AR}}$, then by causal masking and Condition 1, $L_1 = f_\theta(x_{1:t}, x_{t+1}^{\text{AR}})$ bit-for-bit, so $y^*_2 = x_{t+2}^{\text{AR}}$, and repeating up to first mismatch $m$ proves every emitted token $(\hat{y}_1, \dots, \hat{y}_{m-1}, y^*_m)$ equals $(x_{t+1}^{\text{AR}}, \dots, x_{t+m}^{\text{AR}})$. Condition 5 guarantees identical stopping on EOG/limit, and Condition 4 restores the inductive invariant for $t' = t + m$. $\blacksquare$

*(Finite empirical tests alone cannot mathematically prove zero bugs across all possible inputs; this certification combines the inductive proof above with `33,959` unseen raw tokens, `92/92` adversarial draft patterns, `9/9` KV boundaries up to `32K`, and `40/40` heterogeneous MoE layer checks as an end-to-end regression suite.)*

---

## 6. Explicit Scope Boundary Table (`What Is and Is Not Covered`)

| Configuration / Mode | Covered by `Lossless Greedy` Claim? | Rationale |
|---|:---:|---|
| **Track A (`H64-VQ M=0`, `EXACT_T1=1`, `T = 0.0`, `K <= 7`)** | **✅ YES** | Proved + verified (`100/100` unseen `32,386` tok, `46/46` adv, `9/9` KV `128..32K`, `40/40` het) against 2-bit H64-VQ AR target |
| **Track C (`Pure 4-bit MXFP4 M=-1`, `EXACT_T1=1`, `T = 0.0`, `K <= 7`)** | **✅ YES** | Proved + verified (`10/10` unseen `1,573` tok, `46/46` adv, `40/40` het, `6/6` official) against Pure 4-bit MXFP4 AR target |
| **Track B (`Hybrid M=256`, shared batch-union Top-M)** | **❌ NO** | Deterministic sequentially (`6/6` `P1==P2`), but `T>1` batch-union Top-M depends on sibling tokens in the batch |
| **Crossword `R689` Relaxed Acceptance (`top_k=5, margin=2.0`)** | **❌ NO** | Intentionally trades exact Top-1 identity for higher acceptance (opt-in only, grammar/EOG guarded) |
| **Stochastic Sampling (`Temperature > 0`)** | **❌ NO** | Requires distribution-preserving rejection sampling verification (future work) |
| **Quantization Fidelity (`2-bit` vs `4-bit` / `FP16`)** | **❌ NO** | Separate concept from speculative lossless parity; audited quantitatively in [`V6.6 Oracle Report`](V6_6_ORACLE_HIDDEN_QUANT_BOUNDARY_AND_LOSSLESS_PARITY.md#4-40-layer-4-bit-oracle-hidden-audit--8-prompt-klnll-distribution-oracle-anti-overfitting-proof) |

---

## 7. Pure-MIT `V6.6.1` Artifacts Included in This Repository

- **Updated 5-Bug Source Patcher (incl. Bug #5 DSV4 Rollback Shift, `--self-test` verified)**: [`patches/gb10/apply_v66_oracle_parity_fixes.py`](../patches/gb10/apply_v66_oracle_parity_fixes.py)
- **Experiment #1 Harness (100 Unseen Prompts Raw Token-ID Comparator)**: [`benchmarks/kisn-v6-kit/bench_v661_exp1_100prompts_tokids.py`](../benchmarks/kisn-v6-kit/bench_v661_exp1_100prompts_tokids.py)
- **Experiment #2 + #3a + #3b C++/CUDA Verification Suite**: [`patches/gb10/verify_v661_exp2_exp3_gb10.cpp`](../patches/gb10/verify_v661_exp2_exp3_gb10.cpp)
- **Complete Raw Unedited Verification JSONs**:
  - [`benchmarks/kisn-v6-kit/results/v661_gb10_exp1_100prompts_tokids.json`](../benchmarks/kisn-v6-kit/results/v661_gb10_exp1_100prompts_tokids.json)
  - [`benchmarks/kisn-v6-kit/results/v661_gb10_exp2_exp3_certified.json`](../benchmarks/kisn-v6-kit/results/v661_gb10_exp2_exp3_certified.json)
