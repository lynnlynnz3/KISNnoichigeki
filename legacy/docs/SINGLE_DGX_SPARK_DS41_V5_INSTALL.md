# Single DGX Spark (GB10) Standalone Setup & Benchmarks — 510B `DeepSeek-V4.1-Flash-1017` × KISNnoichigeki V5 (Zero RoCE / Zero 2nd PC)

> **Navigation:** **[⬆️ Top (`README`)](../README.md)** · **[🆕 Mac MLX + DGX Spark & `SM_121a` Full-TC MXFP4 PTX (`R862`: `148.7 tok/s`)](MAC_MLX_PLUS_DGX_SPARK_AND_SM121_MXFP4_PTX.md)** · **[V5 Full Benchmark Report](versions/V5_DS41_510B_AND_KIMI_2.78T_REPORT.md)** · **[GB10 R846a Build Guide](REPRODUCTION_GB10.md)**

Run **510B `DeepSeek-V4.1-Flash-1017` (341 GiB 4-bit MXFP4)** + a **local fast drafter (`Qwen4-35B-A3B ALL_MXFP4 + DFlash2 Q8_0`)** — and optionally a **3rd vision model (`Jev-Vision-V9` 4-bit NF4 for raw-screen + USB HID automation)** — **simultaneously on ONE single NVIDIA DGX Spark (GB10, 117 GiB UMA, 1 TB NVMe)** with **ZERO RoCE, ZERO second server, ZERO cloud API, and `Swap = 0 B`**.

![DeepSeek-V4.1-Flash-1017 Community Speed Comparison vs. KISNnoichigeki V1-V5](KISNnoichigeki_DS41_Community_Comparison.png)

---

## 1. Verified Single-Box Benchmark Summary (`B = 1` Single-User Chat, `Swap = 0 B`)

**Every number below passes 100% of every answer token through all layers of the 510B target model (no Oracle / no local-only routing).**

| Single-DGX-Spark (1× GB10) Configuration | Arena Cache | Hit Rate | **Single-User E2E Speed** | **510B Verify Pass (Draft / Total)** | Bug Catch & Repair | Memory Safety |
|---|---:|---:|---:|---:|---|---|
| **🆕 Silent Mac MLX + 1× GB10 `R862` Full-TC PTX ([Guide](MAC_MLX_PLUS_DGX_SPARK_AND_SM121_MXFP4_PTX.md))** | `68 GiB` | `73.4%` (`union=0.249`) | **Cold `19.0–25.4` · Hot `20.4–26.1 tok/s`** | **Avg `88.7` · Peak `148.7 total tok/s`** (`Gate+Up+Down` TC, `2.25×` vs R859) | **`15/16` (MMLU `7/8`, GSM8K `4/4`, HumanEval `4/4`)** | **`15.4 GiB` free, `42–47°C`, `Swap = 0 B`** |
| **100% Standalone 1-Box (`Qwen4-35B` 31 GiB co-resident, `R859`)** | `44 GiB` | `63.0–67.6%` | **`11.2–14.3 tok/s`** (1-pass) | **Cold `12.7–13.4` / `14.8` · Hot `65.7–86.7` / `98.6–114.7 tok/s`** | **`5/5 (100%)`** + live `255→510` catch | `13.8–17.4 GiB` free, **`Swap = 0 B`** |
| **Full-Arena GB10 (`72 GiB` Arena, lightweight or external drafter)** | `72 GiB` | `70.3–73.4%` | **Avg `17.1` · Peak `29.8–48.3 tok/s`** | **Cold `19.3–30.4` / `20.8–38.4` · Hot `33.8–90.7` / `36.5–114.1 tok/s`** | **`10/10 (100%)`** (`1.64–3.06 s/task`) | **`Swap = 0 B`** |
| **3-Model Standalone (+ `Jev-Vision-V9` 4-bit NF4, `7.0 GiB`)** | `36 GiB` | Warm | Planning `24.2 s` (`1-pass 123 tok`) + Vision **`1.31–1.54 s/pass`** | `11.2–12.7 total tok/s` (cold 36 GiB) | Raw pixel grounding **`0.992`** conf, `effect 0.976` | **`14.36–17.65 GiB` free, `Swap = 0 B`** |

> **Tip for Maximum Single-Box Speed:** Replacing the `31 GiB` `Qwen4-35B` local drafter with a smaller 4-bit drafter (`8B–14B`, `~6–9 GiB` UMA) frees `+22 GiB` of UMA on the exact same single DGX Spark — allowing `LLAMA_UNIT_GPU_CACHE_GB=64–70` and pushing single-box E2E speeds into the **`17–48 tok/s`** Full-Arena band!

![KISNnoichigeki V5.1 20-Task Verification & Throughput Suite](KISNnoichigeki_V5_20Task_Verification.png)

---

## 2. Detailed Per-Task Standalone Benchmarks (Zero RoCE, `Swap = 0 B`)

### Part A — 1-Box Multi-Domain Fault Detection & Surgical Repair (`5/5 = 100%` Caught & Fixed)

| Task | Planted Bug | 510B Sniper Detection (`pos > 2`) | 510B Verify Pass | Result |
|---|---|---|---:|---|
| `P01_arith_537` | `486 + 50 = 537` | `'537' → '536'` (`margin = 7.01`) | `3.04 s` (`16.4 tot/s`) | **CAUGHT & FIXED ✓** |
| `P04_physics_speed` | `180 / 2.5 = 74 km/h` | `'74' → '72'` (`margin = 11.04`) | `2.72 s` (`19.9 tot/s`) | **CAUGHT & FIXED ✓** |
| `P05_med_warfarin` | `Vitamin C` reverses warfarin | `' C' → ' K'` (`margin = 7.97`) | `3.42 s` (`14.0 tot/s`) | **CAUGHT & FIXED ✓** |
| `P08_jp_train_err` | `400 ÷ 20 = 25秒` | `'25' → '20'` (`margin = 11.40`) | `5.46 s` (`15.0 tot/s`) | **CAUGHT & FIXED ✓** |
| `P09_jp_chinese_leak` | Chinese `"思路"` leaked in JP | `'思路' → '平均'` (`margin = 21.93`) | `2.89 s` (`20.1 tot/s`) | **CAUGHT & FIXED ✓** |

*(Full 20-task V5.1 suite at `72 GiB` Arena: **`10/10` (100%) poison caught & repaired** in `1.64–3.06 s/task`.)*

### Part B — Single-User Live Chat (`B = 1`, Co-Resident `Qwen4-35B` + `510B DS41` on 1× GB10)

| Task | Draft Tokens | Local Qwen4 (`127.0.0.1`) | 510B Verify Pass | **Single-User E2E** | **510B Draft / Total** | Valid % | Notable Live Catch |
|---|---:|---:|---:|---:|---:|---:|---|
| `S01_mod_pow` (1-pass) | `179` | `1.94 s` (`116 tok/s`) | `14.08 s` | **`11.2 tok/s`** | `12.7 / 14.8 tok/s` | `95.5%` | 0 wrinkles |
| `S02_jp_train` (Hot) | `192` | `2.85 s` (`75 tok/s`) | **`2.22 s`** | **`14.3 tok/s`** | **`86.7 / 114.7 tok/s`** | `92.7%` | 1-box **`>114 total tok/s`** |
| `S03_jp_crane_turtle` (Hot) | `88` | `1.22 s` (`87 tok/s`) | **`1.34 s`** | **`13.2 tok/s`** | **`65.7 / 98.6 tok/s`** | `87.5%` | `Swap = 0 B` |
| `S04_python_dedupe` (1-pass) | `326` | `3.84 s` (`95 tok/s`) | `24.26 s` | **`11.6 tok/s`** | `13.4 / 14.8 tok/s` | `92.6%` | 326-tok Python clean |
| `S05_long_nvme_dma` (Warm) | `499` | `8.63 s` (`60 tok/s`) | `27.47 s` | `6.8 tok/s` (2R) | **`18.2 / 19.9 tok/s`** | `86.0%` | **Caught Qwen4 writing `255`→`510` (`m=6.1`) & fixed!** |

### Part C — Memory & Disk Budget on ONE 117 GiB DGX Spark (`Swap = 0 B`)

| Component (Co-Resident on 1× GB10) | Memory Footprint (UMA) | Disk Footprint | Role |
|---|---:|---:|---|
| **Local Drafter**: `Qwen4-35B-A3B ALL_MXFP4` + `DFlash2 Q8_0` (`:18399`) | `~31 GiB` | `~29 GiB` | Drafts `80–500 tok` board locally at **`60–170 tok/s`** |
| **Local 510B Verifier**: `DeepSeek-V4.1-Flash-1017` (`ds41_crossword_b128`, `CACHE_GB=44`) | `~68–72 GiB` (`44 GiB` Arena + Spine + Sketch) | `~380 GiB` (`gguf` + `8 KB pack` + `sketch`) | Verifies **100% of every token across all 510B layers** in 1 pass |
| **Optional Vision Grounder**: `Jev-Vision-V9` (`--load-in-4bit` NF4, `:8811`, set `CACHE_GB=36`) | `~7.0 GiB` (`5.45 GiB` alloc) | `~16 GiB` (can sit on external USB NVMe) | Raw-screen UI grounding + `effect`/`done` verification (`1.3–1.5 s/pass`) |
| **OS + Free Headroom** | **`13.8–17.6 GiB` free (`Swap = 0 B`)** | — | Zero swap thrashing verified via `/proc/meminfo` |

---

## 3. Step-by-Step Installation on a Single DGX Spark (GB10)

### Prerequisites
- NVIDIA DGX Spark / ThinkStation PGX (**GB10**, 117 GiB UMA, **CUDA 13.0** for `SM_121a`)
- `>= 450 GiB` free on local NVMe SSD (`~380 GiB` for 510B DS41 `gguf` + `8 KB pack` + `sketch`, `~29 GiB` for `Qwen4-35B ALL_MXFP4`)
- Packages: `liburing-dev`, `cmake`, `ninja-build`, `python3`, `curl`

### Step 1 — Clone KISNnoichigeki
```bash
git clone https://github.com/lynnlynnz3/KISNnoichigeki.git
cd KISNnoichigeki
```

### Step 2 — Build 510B `DeepSeek-V4.1-Flash-1017` `R859` Runtime & Repack 8 KB MXFP4
Follow [`docs/REPRODUCTION_GB10.md`](REPRODUCTION_GB10.md) (Steps 1–4) to prepare your `$KISN_DS41_WORKDIR` containing:
- `gguf-r843-q4k-mix/DeepSeek-V4.1-Flash-1017-MXFP4-experts-r819-00001-of-00044.gguf`
- `pack/` (8 KB aligned MXFP4-down units), `sketch/` (rank-64 SVD sketches), `core.bin`
- `build-r859/bin/libllama.so` (built with `patches/gb10/build_r859.sh`)

Then compile the standalone V5 Crossword verification binary (`ds41_crossword_b128`, takes ~2 seconds):
```bash
export KISN_DS41_WORKDIR=/path/to/deepseek41-work
g++ -O3 -std=c++17 -Wall -Wextra \
  -I"${KISN_DS41_WORKDIR}/src-r859/include" \
  -I"${KISN_DS41_WORKDIR}/src-r859/ggml/include" \
  benchmarks/kimi-k31-2.78t-rdma-link/ds41_crossword_b128.cpp \
  -L"${KISN_DS41_WORKDIR}/build-r859/bin" \
  -Wl,-rpath,"${KISN_DS41_WORKDIR}/build-r859/bin" \
  -lllama -lggml -lggml-base -lggml-cpu -lggml-cuda \
  -o "${KISN_DS41_WORKDIR}/ds41_crossword_b128"
```

### Step 3 — Build & Quantize Local Drafter (`Qwen4-35B ALL_MXFP4 + DFlash2 Q8_0`)
Follow [`benchmarks/gb10-qwen4-35b/V4_NVFP4_DFLASH2.md`](../benchmarks/gb10-qwen4-35b/V4_NVFP4_DFLASH2.md) to build `llama-server` with `CUDA 13.0 SM_121a` + DFlash2 and quantize `Qwen4-35B-A3B-ALL_MXFP4.gguf` (`28.6 GiB`).

### Step 4 — Launch Everything in 1 Command (Zero RoCE, `Swap = 0 B`)
> **Startup Order Note:** Start the 510B DS41-V5 proxy **first** (before other large GPU models) so Linux allocates its 2 MB hugepage Arena cleanly without memory compaction stalls.

```bash
KISN_DS41_WORKDIR=/path/to/deepseek41-work \
KISN_QWEN_DIR=/path/to/qwen4-dflash2-bench \
LLAMA_UNIT_GPU_CACHE_GB=44 \
PROXY_PORT=18420 \
  bash scripts/serve_single_dgx_spark_ds41_v5.sh
```
> Wait ~2.5 minutes once at startup for the one-time 44 GiB 2 MB-hugepage Arena + 28 GB sketch preload. After `Listening on http://0.0.0.0:18420`, every query runs warm!

### Step 5 — Connect Open WebUI or `curl`
```bash
# Quick API test
curl -s http://127.0.0.1:18420/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "KISN-v5-DS41-510B-Single-DGX-Spark",
    "messages": [{"role": "user", "content": "Compute 18 * 27 + 50 step by step."}],
    "max_tokens": 256
  }'
```
For **Open WebUI**, set `OPENAI_API_BASE_URL=http://127.0.0.1:18420/v1` and `OPENAI_API_KEY=none`.

---

## 4. Optional: Image Input & Offline Air-Gapped PC Control (HDMI Capture + USB HID)

### Option A — Multimodal Chat (`Qwen4-35B + mmproj`)
`serve_ds41_v5_standalone_proxy.py` natively supports OpenAI multipart `image_url` messages:
1. Pass `--mmproj /path/to/drafter-mmproj.gguf` (~0.8–1.5 GiB extra UMA) to the local `:18399` drafter `llama-server`.
2. Image + question requests are read and drafted by the local VLM drafter, then verified across all 510B layers by `DeepSeek-V4.1-Flash-1017`.

### Option B — 3-Model Offline Hardware GUI Automation (`510B DS41-V5` + `Jev-Vision-V9` 4-bit + USB HID)
For zero-software air-gapped Windows PC control via HDMI capture (`/dev/video0`) + USB HID (CH9329 / RP2040 / Linux USB Gadget):
1. Set `LLAMA_UNIT_GPU_CACHE_GB=36` (leaves `14.3–17.6 GiB` free with all 3 models resident, `Swap = 0 B`).
2. Run `Jev-Vision-V9` with `--load-in-4bit` (`bitsandbytes` NF4, `~7.0 GiB` GPU, **`1.3–1.5 s/pass`** on GB10).
3. Use `510B DS41-V5` as the JSON task planner (`~24 s` cold / `<5 s` hot) and `Jev-Vision-V9-NF4` for 2-stage coarse-to-fine 4×4 red-grid grounding + two-image `effect`/`done` verification.
