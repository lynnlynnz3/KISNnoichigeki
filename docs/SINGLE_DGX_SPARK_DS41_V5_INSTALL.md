# Single DGX Spark (GB10) Standalone Installation Guide — 510B `DeepSeek-V4.1-Flash-1017` × KISNnoichigeki V5 (Zero RoCE / Zero 2nd PC)

> **Navigation:** **[⬆️ Top (`README`)](../README.md)** · **[V5 Benchmark Report](versions/V5_DS41_510B_AND_KIMI_2.78T_REPORT.md)** · **[GB10 R846a Build & Repack Guide](REPRODUCTION_GB10.md)**

Run **510B `DeepSeek-V4.1-Flash-1017` (341 GiB 4-bit MXFP4)** + a **local fast drafter (`Qwen4-35B-A3B ALL_MXFP4 + DFlash2 Q8_0`)** **simultaneously on ONE single NVIDIA DGX Spark (GB10, 117 GiB UMA, 1 TB NVMe)** with **ZERO RoCE, ZERO second server, and `Swap = 0 B`**.

---

## 1. Verified Standalone Hardware & Memory Budget (1× DGX Spark, `Swap = 0 B`)

| Component (Co-Resident on 1× GB10) | Memory Footprint (UMA) | Disk Footprint (1 TB NVMe) | Role |
|---|---:|---:|---|
| **Local Drafter**: `Qwen4-35B-A3B ALL_MXFP4` + `DFlash2 Q8_0` (`:18399`) | `~31 GiB` | `~29 GiB` | Drafts `80–500 tok` board locally at **`60–170 tok/s`** |
| **Local 510B Verifier**: `DeepSeek-V4.1-Flash-1017` (`ds41_crossword_b128`, `CACHE_GB=44`) | `~68–72 GiB` (`44 GiB` Arena + Spine + Sketch) | `~380 GiB` (`gguf` + `8 KB pack` + `sketch`) | Verifies **100% of every token across all 510B layers** in 1 pass |
| **OS + Free Headroom** | **`13.8–17.4 GiB` free (`Swap = 0 B`)** | — | Zero swap thrashing verified via `/proc/meminfo` |

> **Tip:** If you use a smaller 4-bit local drafter (`8B–14B`, `~6–9 GiB` UMA) instead of `35B` (`31 GiB`), you can increase `LLAMA_UNIT_GPU_CACHE_GB` from `44` to `64` on the exact same single GB10 — lifting the Arena hit rate from `63–68%` toward `70–73%` (`17–30+ tok/s` E2E).

---

## 2. Verified Standalone Single-Box Benchmark Results (Zero RoCE, `Swap = 0 B`)

### Part A — Multi-Domain Fault Detection & Surgical Repair (`5/5 = 100%` Caught & Fixed)

| Task | Planted Bug | 510B Sniper Detection (`pos > 2`) | 510B Verify Pass | Result |
|---|---|---|---:|---|
| `P01_arith_537` | `486 + 50 = 537` | `'537' → '536'` (`margin = 7.01`) | `3.04 s` (`16.4 tot/s`) | **CAUGHT & FIXED ✓** |
| `P04_physics_speed` | `180 / 2.5 = 74 km/h` | `'74' → '72'` (`margin = 11.04`) | `2.72 s` (`19.9 tot/s`) | **CAUGHT & FIXED ✓** |
| `P05_med_warfarin` | `Vitamin C` reverses warfarin | `' C' → ' K'` (`margin = 7.97`) | `3.42 s` (`14.0 tot/s`) | **CAUGHT & FIXED ✓** |
| `P08_jp_train_err` | `400 ÷ 20 = 25秒` | `'25' → '20'` (`margin = 11.40`) | `5.46 s` (`15.0 tot/s`) | **CAUGHT & FIXED ✓** |
| `P09_jp_chinese_leak` | Chinese `"思路"` leaked in JP | `'思路' → '平均'` (`margin = 21.93`) | `2.89 s` (`20.1 tot/s`) | **CAUGHT & FIXED ✓** |

### Part B — Single-User Live Chat (`B = 1`, Co-Resident `Qwen4-35B` + `510B DS41` on 1× GB10)

| Task | Draft Tokens | Local Qwen4 (`127.0.0.1`) | 510B Verify Pass | **Single-User E2E** | **510B Draft / Total** | Valid % | Notable Live Catch |
|---|---:|---:|---:|---:|---:|---:|---|
| `S01_mod_pow` (1-pass) | `179` | `1.94 s` (`116 tok/s`) | `14.08 s` | **`11.2 tok/s`** | `12.7 / 14.8 tok/s` | `95.5%` | 0 wrinkles |
| `S02_jp_train` (Cold) | `192` | `2.85 s` (`75 tok/s`) | **`2.22 s`** | **`14.3 tok/s`** | **`86.7 / 114.7 tok/s`** | `92.7%` | 1-box `>114 total tok/s` |
| `S03_jp_crane_turtle` | `88` | `1.22 s` (`87 tok/s`) | **`1.34 s`** | **`13.2 tok/s`** | **`65.7 / 98.6 tok/s`** | `87.5%` | `Swap = 0 B` |
| `S04_python_dedupe` (1-pass) | `326` | `3.84 s` (`95 tok/s`) | `24.26 s` | **`11.6 tok/s`** | `13.4 / 14.8 tok/s` | `92.6%` | 326-tok Python clean |
| `S05_long_nvme_dma` (Warm) | `499` | `8.63 s` (`60 tok/s`) | `27.47 s` | `6.8 tok/s` (2R) | **`18.2 / 19.9 tok/s`** | `86.0%` | **Caught Qwen4 writing `255`→`510` (`m=6.1`) & fixed!** |

- **`R859` 44 GiB Arena Telemetry**: `63.0–67.6%` hit rate across `778M` unit lookups (`245M` skipped via `w_demand`), **`MemAvailable = 13.8–17.4 GiB`, `Swap = 0 B`**.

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

## 4. Optional: Enabling Image / Multimodal Input on the Single-DGX-Spark V5 Set

`serve_ds41_v5_standalone_proxy.py` natively supports OpenAI multipart `image_url` messages:
1. Pass `--mmproj /path/to/drafter-mmproj.gguf` to the local `:18399` drafter `llama-server` (e.g., Qwen4-VL / Qwen3-VL `mmproj`, ~0.8–1.5 GiB extra UMA).
2. When a user sends an image + question, the proxy automatically forwards the image to the local VLM drafter to extract visual facts and draft the answer, then runs **510B `DeepSeek-V4.1-Flash-1017`** over the extracted visual context + draft in 1 pass to verify all reasoning, math, code, and domain facts.
