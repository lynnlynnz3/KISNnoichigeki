# KISN Matrix-Embedded Automaton & `kmac` Compiler (GPU & FPGA Target)

[🇯🇵 日本語 (Japanese)](README_JA.md) · 📄 **[Preprint PDF (Paper #2)](../../paper/KISN_Matrix_Automaton_Preprint.pdf)** · [Back to KISNnoichigeki](../../README.md)

**`kisn-matrix-automaton`** provides a **human- & AI-readable Automaton Description Language (`.kma` DSL)** and the **`kmac` compiler**, which compiles any finite-state **Product Automaton + Multi-Tier HARQ Margin-Lock + MoE Router Domain Biaser** strictly into **3 branchless dense ReLU weight matrices** (e.g., `3,661` parameters = **`7.15 KiB` Q8.8** for default ECC-KTR4, or `1,609` params = **`3.14 KiB` Q8.8 = 1× 36Kb FPGA BRAM** for a custom 3-tier clinical guard):

$$h_1 = \text{ReLU}(\tilde{W}_1 x_t + \tilde{b}_1), \qquad h_2 = \text{ReLU}(\tilde{W}_2 h_1 + \tilde{b}_2), \qquad \begin{bmatrix}\tilde{s}_{t+1} \\ g_{\text{harq},t} \\ r_{\text{bias},t}\end{bmatrix} = \tilde{W}_3 h_2 + \tilde{b}_3$$

### Author in `.kma`, Deploy as a Unified Neural Weight Binary
Humans and AI agents author, diff, and review clean declarative `.kma` files ([`examples/ecc_ktr4_default.kma`](examples/ecc_ktr4_default.kma), [`examples/clinical_dosage_guard.kma`](examples/clinical_dosage_guard.kma)), while `kmac` compiles them into **standard branchless weight binaries** (`.kmab` / `.npz` / `.safetensors` / FPGA Q8.8 `.mem` + auto-generated `kisn_kma_dims.h` / `.vh`) and automatically runs a **Gate-1 100.00% FP32 + FPGA Q8.8 equivalence & zero-drift proof** before emitting the artifact:

```bash
# 1. Compile the 8-state ECC-KTR4 automaton (7.15 KiB Q8.8 = 2x 36Kb BRAM)
./kmac compile examples/ecc_ktr4_default.kma -o build/ecc_ktr4

# 2. Compile a custom 3-tier clinical dosage guard (3.14 KiB Q8.8 = 1x 36Kb BRAM)
./kmac compile examples/clinical_dosage_guard.kma -o build/clinical_guard

# 3. Inspect compiled dimensions, BRAM footprint, and Gate-1 proof metadata
./kmac inspect build/clinical_guard

# 4. Simulate side-by-side against compiled FP32 & bit-exact FPGA Q8.8
./kmac sim examples/clinical_dosage_guard.kma \
  --inputs TEXT,DRUG_TOK,NUMBER,UNIT_TOK,CONTRAINDICATION --margin 0.65
```

### Why Compile Automata into Neural Matrices?
1. **Zero `if/else` in the Kernel (Unified GPU & FPGA Execution)**: Control logic runs on the exact same 3-GEMM + ReLU primitive as the LLM itself (`cuda/kisn_matrix_automaton_kernel.cu`: 1 CTA, CUDA-Graph native, zero CPU sync; `rtl/kisn_matrix_automaton.sv`: fixed FPGA DSP48 MAC datapath using 1–2× 36Kb BRAM blocks).
2. **Hot-Swappable Model Binary Deployment**: Swap domain policies (prose/code/clinical/sleep-adapted) simply by loading a different `3–15 KiB` `.kmab` / `.mem` weight file — zero `llama-server` recompilation and zero FPGA resynthesis. Basis-invariant orthogonal state rotation ($Q^\top Q = I$) confirms the dynamics do not depend on sparse axis-aligned one-hot coordinates.
3. **Self-Restoring Digital Attractor (`±25%` Q8.8 Noise Immunity)**: Layer 2 implements `clip(2·z - 0.5, 0, 1)` on every state coordinate so recurrent execution over 200+ steps in 16-bit Q8.8 fixed-point has **ZERO state drift**.
4. **Zero-Resynthesis FPGA Sleep Adaptation**: Because the FPGA circuit is a fixed MAC engine with MMIO-writable BRAM weights, `sleep_trainer.py` fine-tunes the HARQ gate on empirical flip logs via gradient descent and hot-swaps the BRAM weights in microseconds without resynthesizing the FPGA bitstream.

### Verified Gate-1 Results (`python3 tests/test_matrix_automaton_gate1.py`)
- **`[PASS 1/6]` Exhaustive 3,840-point grid** (`8 states × 6 classes × 10 margins × 4 exposures × 2 ngram`): **FP32 = `100.00%`**, **FPGA Q8.8 = `100.00%`** (`bias_err fp32 = 1.49e-7`, `q88 = 0.0078`).
- **`[PASS 2/6]` 204-step recurrent sequence**: **ZERO state drift** in FP32 and FPGA Q8.8.
- **`[PASS 3/6]` Binary + FPGA BRAM export**: `.kmab` / `.npz` / `.safetensors` + `$readmemh` `.mem` hex files + C/SV headers (`7.15 KiB` Q8.8).
- **`[PASS 4/6]` Phase-2 Differentiable Sleep Adaptation**: HARQ F1 **`0.8415 → 0.9928`**, false positives **`51 → 0`**, while deterministic state transitions remain **100% preserved**.
- **`[PASS 5/6]` KMA-DSL `ecc_ktr4_default.kma`**: 100% parity with reference spec + clean `.kma` round-trip formatting + 960-point FP32/Q8.8 compiler proof.
- **`[PASS 6/6]` Custom 3-tier `clinical_dosage_guard.kma`** (`13→48→16→9`, **`3.14 KiB` Q8.8 = 1× 36Kb BRAM**): FP32 `100.0%` + FPGA Q8.8 `100.0%` + 220-step zero-drift + strict syntax error rejection.

### Real-Silicon NVIDIA DGX Spark (`GB10`, `sm_121a`, CUDA 13.2, `Swap = 0 B`)
Compiled cleanly with `-Wall -Wextra -Werror` (`tests/test_matrix_automaton_gpu.py`, raw log [`bench_matrix_automaton_dgx_gb10.json`](benchmarks/bench_matrix_automaton_dgx_gb10.json)):

| `.kma` Automaton | Params / Q8.8 BRAM | GPU Gate-1 (FP32 & Q8.8) | 1-CTA FP32 | Dynamic `.kma` FP32 | Bit-Exact Q8.8 GPU | CUDA Graph | Fused 16-Tok Tree |
|---|---:|---|---:|---:|---:|---:|---:|
| `ecc_ktr4_default` (`17→64→32→13`) | `3,661` (`7.15 KiB`) | **100.0% / 100.0%** (204-step drift=0) | **`5.13 µs`** | `6.24 µs` | `6.15 µs` | **`4.06 µs`** | **`3.07 µs/tok`** |
| `clinical_dosage_guard` (`13→48→16→9`) | `1,609` (`3.14 KiB`) | **100.0% / 100.0%** (204-step drift=0) | — | `4.16 µs` | `5.11 µs` | **`2.91 µs`** | **`1.54 µs/tok`** |

### Live End-to-End 552B LLM Integration (`DeepSeek-V4.1-Flash` on `1× DGX Spark`, `Swap = 0 B`)
Running `llama-server` with `LLAMA_KTR4_MATRIX_AUTOMATON=build/ecc_ktr4/kisn_kma_runtime.kmab` (`14.7 KiB` portable weight binary; raw log [`bench_ds41_552b_kma_gpu_dgx.json`](benchmarks/bench_ds41_552b_kma_gpu_dgx.json)):
- **Live Decode Speed**: **`16.47 tok/s` mean** (`code_rust 18.40`, `clinical_dose 17.88`, `math_euler 16.70`, `ja_history 12.92` cold), **`Swap = 0 B`**.
- **GPU Matrix Automaton HARQ Control**: `736` decode steps, **`32` triggers (`4.3%`)**, **`11` genuine Top-1 flips repaired (`34.4%` repair rate)**, `0` rollback skips, `96.5%` exact-cache hit, **`14.05 µs/step`** live GPU control latency — autonomously switching domain bias between `PROSE (0.25,0.00,0.00,0.05)` and `MATH_NUMERIC (0.00,0.10,0.50,0.05)` strictly via branchless 3-GEMM + ReLU!
