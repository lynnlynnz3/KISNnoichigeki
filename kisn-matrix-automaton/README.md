# KISN Matrix-Embedded Automaton (GPU & FPGA Target)

[🇯🇵 日本語 (Japanese)](README_JA.md) · [Back to KISNnoichigeki](../README.md)

**`kisn-matrix-automaton`** compiles a deterministic **Product Automaton + HARQ Margin-Lock + MoE Router Domain Biaser** strictly into **3 dense, orthogonally rotated weight matrices** (`W1 [64×17]`, `W2 [32×64]`, `W3 [13×32]` = **`3,661` parameters = `7.15 KiB` in Q8.8 fixed-point**):

$$h_1 = \text{ReLU}(\tilde{W}_1 x_t + \tilde{b}_1), \qquad h_2 = \text{ReLU}(\tilde{W}_2 h_1 + \tilde{b}_2), \qquad \begin{bmatrix}\tilde{s}_{t+1} \\ g_{\text{harq},t} \\ r_{\text{bias},t}\end{bmatrix} = \tilde{W}_3 h_2 + \tilde{b}_3$$

### Why Embed an Automaton Inside Matrices?
1. **Zero `if/else` in the Kernel (CUDA & FPGA)**: The entire runtime reduces to a single branchless 3-GEMM + ReLU kernel (`cuda/kisn_matrix_automaton_kernel.cu`: 1 CTA × 64 threads, `< 2 µs`, CUDA-Graph native, zero CPU sync) or a fixed FPGA DSP48 MAC datapath (`rtl/kisn_matrix_automaton.sv`, `7.15 KiB` BRAM = 2× 36Kb BRAM blocks!).
2. **Distributable as an Opaque Model Weight Binary**: Random Haar orthogonal state rotation ($Q^\top Q = I$) + hidden permutations + positive diagonal scaling (`ReLU(D z) = D ReLU(z)`) turns the discrete transition table into dense continuous neural weights (`89.5%` non-integer) while remaining **100.00% mathematically exact**.
3. **Self-Restoring Digital Attractor (`±25%` Q8.8 Noise Immunity)**: Layer 2 implements `clip(2·z - 0.5, 0, 1)` on every state coordinate so recurrent execution over 200+ steps in 16-bit Q8.8 fixed-point has **ZERO state drift**.
4. **Zero-Resynthesis FPGA Sleep Adaptation**: Because the FPGA circuit is a fixed MAC engine with MMIO-writable BRAM weights, `sleep_trainer.py` can fine-tune the HARQ gate on empirical flip logs via gradient descent and hot-swap the `7.15 KiB` BRAM weights in microseconds without resynthesizing the FPGA bitstream.

### Verified Gate-1 Results (`tests/test_matrix_automaton_gate1.py`)
- **`[PASS 1/4]` Exhaustive 3,840-point grid** (`8 states × 6 classes × 10 margins × 4 exposures × 2 ngram`): **FP32 = `100.00%`**, **FPGA Q8.8 = `100.00%`** (`bias_err fp32 = 1.19e-7`, `q88 = 0.0078`).
- **`[PASS 2/4]` 204-step recurrent sequence**: **ZERO state drift** in FP32 and FPGA Q8.8.
- **`[PASS 3/4]` Binary + FPGA BRAM export**: `.npz` / `.safetensors` + `$readmemh` `.mem` hex files (`7.15 KiB` Q8.8).
- **`[PASS 4/4]` Phase-2 Differentiable Sleep Adaptation**: HARQ F1 **`0.8415 → 0.9928`**, false positives **`51 → 0`**, while deterministic state transitions remain **100% preserved**.
