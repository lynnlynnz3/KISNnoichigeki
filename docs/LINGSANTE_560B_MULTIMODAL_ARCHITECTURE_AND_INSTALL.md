# LingSante-3.1 (560B Flash + 125B Air-VL) — Multimodal Medical Architecture & Install Guide

> **🔰 はじめての方・パソコンやコマンド操作が苦手な方はこちら：**
> [🩺 LingSante かんたんインストールガイド（ステップ別マニュアル）](LINGSANTE_BEGINNER_INSTALL_GUIDE.md)

**Loosely-Coupled Vision-Language Drafter (`LingSante-3.1-air-VL`, 125B MoE) + Authoritative 560B Verifier (`LingSante-3.1-flash`, 560B MoE on `1× DGX Spark` · `1M` Context · `Swap = 0 B`)**

*単一の **DGX Spark（128 GB GB10、`Swap = 0 B`・最大 1M コンテキスト）** 上で動く **560B 医療特化 MoE 検証器 `LingSante-3.1-flash`** に、手元の **Apple Silicon Mac（64–192 GB）** または **Linux GPU ホスト** 上の **125B 画像対応 VLM `LingSante-3.1-air-VL`** を「目＋高速な手」として疎結合し、画像読影・自動 ROI 拡大クロップ再読影・560B 並列 Crossword 検証を一気通貫で実行するための構造解説およびインストールガイドです。*

![KISNnoichigeki V6 — LingSante-3.1 Multimodal 560B Architecture Poster](KISNnoichigeki_LingSante_560B_Architecture_Poster.jpg)

> [!CAUTION]
> **Research & Decision-Support Only / 研究・読影支援用途限定**
> This system is NOT a certified medical device and MUST NOT be used for autonomous clinical diagnosis or treatment decisions. All outputs must be reviewed and verified by a licensed physician.
> （本システムは研究・読影支援用であり、確定医療診断には使用できません。必ず医師による確認を行ってください。）

---

## 1. Architecture Overview — Why Loosely-Coupled Vision + 560B Brain?

`LingSante-3.1-flash (560B, 25B active)` is a text-specialized frontier medical reasoning MoE whose **60 / 72 layers are SSM (State Space Models)**, giving an ultra-compact KV footprint (**`~10.1 MiB / 1K tokens`**, meaning a full **`1,048,576` (1M) token context allocates only `~10.1 GiB` of KV cache** on a single 128 GB DGX Spark with **`Swap = 0 B`**).

Because `LingSante-3.1-flash` is text-only while clinical workflows require reading medical images, KISN V6 pairs it with its same-family multimodal sibling **`LingSante-3.1-air-VL (125B MoE VLM, 35/42 layers SSM)`** over standard OpenAI-compatible HTTP (**token-only black-box loose coupling**):

```mermaid
flowchart TB
    IN["Multimodal Input<br/>Medical Image(s) + Clinical Query"] --> S1

    subgraph EYE["Multimodal Eye & Fast Hands — Mac (64–192 GB) or GPU Host (:18402)"]
        S1["Stage 1: LingSante-3.1-air-VL (125B)<br/>Objective Visual Findings + ROI_BOX [x1,y1,x2,y2]"]
        S25["Stage 2.5: Zoomed ROI Re-Read<br/>Re-examines Original + Auto-Cropped ROI Image"]
        DRAFT["Fast Draft / Sniper Repair (~67 tok/s Q8_0 · 128K Native Ctx)<br/>Anti-loop guards: repeat_penalty=1.08, presence_penalty=0.15"]
    end

    subgraph BRAIN["Authoritative 560B Brain — 1x DGX Spark (128 GB · 1M Context · Swap = 0 B)"]
        S2["Stage 2: 560B Flash Generates 2–3 Targeted Visual Check Questions"]
        VERIFY["Stage 3: Parallel Crossword Verification (Full-Board Check)<br/>Flags Numeric / Drug / Contradiction Wrinkles"]
    end

    S1 -->|"Objective findings text + ROI_BOX"| CROP["Auto-ROI Zoom Crop (PIL)"]
    S1 --> S2
    CROP --> S25
    S2 -->|"Check questions"| S25
    S25 -->|"Confirmed visual evidence"| DRAFT
    DRAFT -->|"Candidate clinical report"| VERIFY
    VERIFY -->|"Sniper repair prompt (if wrinkle found)"| DRAFT
    VERIFY --> OUT["560B-Verified Clinical Report<br/>(flash / medical-set / medical-deep / air-vl)"]
```

### Why Token-Level Loose Coupling Beats White-Box Drafters (`DSpark` / `MTP`) Here
- **Multimodal fusion works naturally:** Hidden-state drafters (`DSpark` / `MTP`) are text-only and tightly bound to exact internal hidden-state coordinates; changing target precision (e.g., 2-bit H64-VQ) causes hidden-state drift and collapses acceptance.
- **Cross-architecture freedom:** Because `Air-VL` and `560B Flash` exchange only text tokens and structured visual findings, the multimodal drafter can run on **Apple Silicon Metal (Mac)** while the `560B` authoritative verifier runs on **NVIDIA CUDA (1× DGX Spark)** over ordinary LAN or Tailscale.

### 4 Unified Model Modes on One Endpoint (`:18430`)

| Model ID | Pipeline Flow | Best For |
|---|---|---|
| `lingsante-3.1-flash` | Stage 1 Air-VL visual findings → Stage 2 clinical draft → 560B parallel Crossword verify + sniper repair | Everyday fast clinical Q&A and image checks |
| `lingsante-3.1-medical-set` | Explicit 2-stage orchestration (Objective Findings + 560B-Verified Clinical Report) | Clear separation of visual observation vs. clinical reasoning |
| `lingsante-3.1-medical-deep` | **3-stage active re-read + Auto-ROI Zoom Crop** (`ROI_BOX` → 560B check questions → zoomed re-read → 560B verified synthesis) | Small/subtle lesions requiring close-up inspection |
| `lingsante-3.1-air-vl` | Direct pass-through to the `Air-VL 125B` drafter | Instant raw VLM preview |

---

## 2. Hardware & Memory Blueprint (`Swap = 0 B`)

| Role | Recommended Hardware | Model / Quant | Context Window | Memory Footprint |
|---|---|---|---|---|
| **560B Authoritative Verifier** | `1× NVIDIA DGX Spark` (`128 GB` GB10 UMA) | `LingSante-3.1-flash` Spine (`Q8_0`) + `H64-VQ` 2-bit LRU (`56 GiB`) | **`1,048,576` (1M)** *(KV `~10.1 GiB`, native train `256K`)* | `~97 GiB` peak (**`~20 GiB` headroom, `Swap = 0 B`**) |
| **Multimodal Drafter — Option A (64 GB Mac)** | Apple Silicon `64 GB` *(M1/M2/M3/M4 Max)* | `LingSante-3.1-air-VL-IQ2_XS.gguf` (`36 GiB`) + `mmproj` (`0.81 GiB`) | `32K–128K` *(KV `7.9 MiB/1K`)* | `~37–39 GiB` |
| **Multimodal Drafter — Option B (96–128 GB Mac)** | Apple Silicon `96–128 GB` *(Max / Studio)* | `LingSante-3.1-air-VL-Q4_K_M*.gguf` (`~66–70 GiB`) + `mmproj` (`0.81 GiB`) | `32K–128K` | `~70 GiB` |
| **Multimodal Drafter — Option C (192 GB+ Mac Studio)** | Apple Silicon `192–512 GB` *(M2/M3/M4 Ultra)* | `LingSante-3.1-air-VL-Q8_0` (`123.3 GiB`, 4 shards) + `mmproj` (`0.81 GiB`) | **`131,072` (128K native)** | `~125 GiB` |
| **Multimodal Drafter — Option D (Linux Multi-GPU)** | Multi-GPU CUDA host (`>= 144 GiB` VRAM) | `LingSante-3.1-air-VL-Q8_0` (`123.3 GiB`) + `mmproj` (`0.81 GiB`) | **`131,072` (128K native)** | `~132 GiB` VRAM (`~67 tok/s`) |

---

## 3. Installation Guide

### Part A — Multimodal Drafter (`LingSante-3.1-air-VL`) on Apple Silicon Mac

#### Step 1: Build `llama.cpp` with Metal & Vision (`mtmd`) Support
```bash
brew install cmake huggingface-cli
git clone https://github.com/ggml-org/llama.cpp.git ~/llama.cpp-lingsante
cd ~/llama.cpp-lingsante
cmake -B build -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server -j
```

#### Step 2: Download `Air-VL` GGUF + Vision Projector (`mmproj`)
Source repository: **`bartowski/LingSante-3.1-air-VL-GGUF`**

```bash
# Example 1: 64 GB Mac (IQ2_XS, ~37 GiB total)
mkdir -p ~/models/LingSante-3.1-air-VL
huggingface-cli download bartowski/LingSante-3.1-air-VL-GGUF \
  LingSante-3.1-air-VL-IQ2_XS.gguf \
  mmproj-LingSante-3.1-air-VL-f16.gguf \
  --local-dir ~/models/LingSante-3.1-air-VL

# Example 2: 192 GB+ Mac Studio (Near-lossless Q8_0, 4 shards, 124.1 GiB total)
mkdir -p ~/models/LingSante-3.1-air-VL/Q8_0
huggingface-cli download bartowski/LingSante-3.1-air-VL-GGUF \
  --include "LingSante-3.1-air-VL-Q8_0/*" \
  --local-dir ~/models/LingSante-3.1-air-VL/Q8_0
huggingface-cli download bartowski/LingSante-3.1-air-VL-GGUF \
  mmproj-LingSante-3.1-air-VL-f16.gguf \
  --local-dir ~/models/LingSante-3.1-air-VL
```

#### Step 3: Launch the Multimodal Drafter Server (`:18402`)
> [!IMPORTANT]
> Always pass **`--image-min-tokens 1024`** for Qwen-VL / LingSante-Air-VL grounding and ROI accuracy.

```bash
# Optional on 96–192 GB Macs if macOS wired memory limit triggers:
# sudo sysctl iogpu.wired_limit_mb=153600

~/llama.cpp-lingsante/build/bin/llama-server \
  -m ~/models/LingSante-3.1-air-VL/LingSante-3.1-air-VL-IQ2_XS.gguf \
  --mmproj ~/models/LingSante-3.1-air-VL/mmproj-LingSante-3.1-air-VL-f16.gguf \
  --image-min-tokens 1024 \
  -ngl 99 \
  -fa on \
  -c 131072 \
  -b 1024 \
  -ub 512 \
  -np 1 \
  --jinja \
  --no-warmup \
  --alias lingsante-3.1-air-vl \
  --host 0.0.0.0 \
  --port 18402
```
*(For `Q8_0` on a 192 GB+ Mac Studio, replace `-m` with `~/models/LingSante-3.1-air-VL/Q8_0/LingSante-3.1-air-VL-Q8_0-00001-of-00004.gguf`.)*

Verify readiness:
```bash
curl -s http://127.0.0.1:18402/health
# -> {"status":"ok"}
```

---

### Part B — Authoritative 560B Verifier (`LingSante-3.1-flash`) on `1× DGX Spark`

#### Step 1: Disable Swap (Protect SSD & Guarantee Deterministic Latency)
```bash
sudo swapoff -a
free -h   # Confirm Swap: 0B
```

#### Step 2: Build the Universal V6 Engine & Prepare the `H64-VQ` Pack
Use the included [`benchmarks/kisn-v6-kit/`](../benchmarks/kisn-v6-kit/README.md) install kit to build `libggml-cuda.so` (`unit_gpu_v6_h64vq_lru.cu`) and convert the 68 MoE layers of `LingSante-3.1-flash` (`E=512, FF=1280, D=4096`) into `H64-VQ` packs (served locally or over 100GbE via `serve_h64vq_pack_v6.py`).

#### Step 3: Start the Unified Multimodal Crossword Proxy (`:18430`, `1M` Context)
```bash
KISN_LINGSANTE_CTX=1048576 \
KISN_LINGSANTE_UBATCH=512 \
KISN_LINGSANTE_MAX_DRAFT_TOKENS=16384 \
KISN_LINGSANTE_IMAGE_DRAFT_MAX_TOKENS=3072 \
python3 -u serve_lingsante_gb10_crossword_proxy.py \
  --host 127.0.0.1 \
  --port 18430 \
  --drafter-url http://<MAC_OR_GPU_HOST_IP>:18402 \
  --cache-gb 56
```

Verify both the 560B verifier and the remote multimodal drafter are connected:
```bash
curl -s http://127.0.0.1:18430/health
# -> {"status": "ok", "gb10_flash_560b": true, "drafter_air_vl_ok": true,
#     "models": ["lingsante-3.1-flash", "lingsante-3.1-medical-set",
#                "lingsante-3.1-medical-deep", "lingsante-3.1-air-vl"]}
```

---

## 4. Operational Notes & Troubleshooting

1. **Preventing Stage-2 Vision Repetition Loops & Live Token Streaming:**
   When a multimodal drafter receives both the original image and Stage-1 objective findings at `temperature=0.0` with no repetition penalty, greedy decoding can occasionally enter a long repetition loop. `serve_lingsante_gb10_crossword_proxy.py` mitigates this by default with `temperature=0.15`, `repeat_penalty=1.08`, `repeat_last_n=128`, `presence_penalty=0.15`, `KISN_LINGSANTE_IMAGE_DRAFT_MAX_TOKENS=3072`, an in-stream 3× trailing repeat-loop circuit-breaker, and true SSE token-by-token text streaming (`stream=True`) from Stage 1 onward.
2. **Image Grounding / ROI Box Accuracy:**
   Ensure `--image-min-tokens 1024` is passed to the `Air-VL` `llama-server` process so high-resolution lesions and numeric labels are preserved cleanly.
3. **1M Context (`1,048,576`) Memory Budget (`Swap = 0 B`):**
   - `LingSante-3.1-flash (560B)` allocates `~10.1 GiB` of KV cache plus `~2.3 GiB` compute scratch at `1,048,576` tokens (native training context `262,144`, SSM layers unbounded). Pairing `1M` context with `--cache-gb 56` (instead of `72`) keeps peak UMA usage around `~97 GiB` with `~20 GiB` permanent headroom and zero OOM risk (`Swap = 0 B`).
   - `LingSante-3.1-air-VL (125B)` has native training context `131,072` (128K); `llama-server` automatically caps per-slot context to `131,072` unless explicit RoPE scaling is enabled.
4. **Avoiding Linux THP Compaction Stalls on Long-Uptime DGX Spark Nodes:**
   On Linux nodes with `transparent_hugepage/defrag=[madvise]` and fragmented 4 KiB pages after long uptime, calling `MADV_HUGEPAGE` on a `56 GiB` anonymous LRU arena can trigger synchronous kernel compaction stalls during cold expert loads. Keep `MADV_HUGEPAGE` disabled by default (or spawn the verifier child with `prctl(PR_SET_THP_DISABLE, 1)`).
