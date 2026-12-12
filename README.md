# KISNnoichigeki V6 (`v6.5.1`)

**🆕 `V6.5.1` (Single Gen4 `128 GB` DGX Spark / ThinkStation PGX, `1× GB10`, `B=1`, `Swap = 0 B`, Pure MIT Patches Only):**
**`25.45 avg dec / 23.83 true E2E / 28.33 peak tok/s`** (100% Lossless 2-bit Self-Distilled DSpark) · **`25.86 avg dec / 23.97 true E2E / 29.82 peak tok/s`** (+ Opt-In Crossword `R689`) on 552B `DeepSeek-V4.1` (`1.59–2.0 BPW` H64-VQ, **`ev = 0`** warm, [raw JSON](benchmarks/kisn-v6-kit/results/v651_gb10_official6_dynamic_uma_dspark.json)) · **🎁 Bonus: Zero-Swap Dynamic Elastic UMA Pool (`MADV_DONTNEED` Grow/Shrink)** eliminates speculative LRU thrashing (`12.03 → 25.45 tok/s`, `+111.5%`) AND survives a live **`+2.89 GiB` external app allocation mid-inference without restarting 552B** (`avail 1.10 → 2.02 GiB`, `20.11 tok/s`, `Swap = 0 KiB`, zero SSD writeback!) · **🧪 Dual DGX Spark Same-Brain Testbed (`alpha code — untested on 2× Sparks`, loopback 5/5 PASS) + `200GbE RDMA Pool` & `streamd` RFCs** ([Twin Spark Guide](docs/DUAL_DGX_SPARK_TWIN_TESTBED.md)).

*単一 **Gen4 DGX Spark / ThinkStation PGX（128 GB GB10、`Swap = 0 B`）** 上で 552B `DeepSeek-V4.1` を **自己蒸留 DSpark + Crossword `R689`（平均 `25.45–25.86` / 最大 `29.82 tok/s`、`ev=0`）** で動かし、さらに**おまけ機能として「Zero-Swap 動的伸縮 UMA キャッシュ（`MADV_DONTNEED` で 552B 無停止のまま外部 +2.89 GiB 圧迫から自律回復、SSD スワップ書き込みゼロ）」**と **2 台 DGX Spark 向けテストベッド（`alpha code — untested on 2× Sparks`）** を **完全 MIT パッチ＆スクリプトのみ（重み非配布）** で公開します。*

> **[🆕 V6.5.1 Full Report, Honest STBLarge Comparison & Live Shrink Proof](docs/V6_5_1_DYNAMIC_UMA_DSPARK_AND_TWIN_SPARK.md)** &nbsp;|&nbsp; **[🧪 Dual DGX Spark Testbed (`alpha code — untested`) & `streamd` RFC](docs/DUAL_DGX_SPARK_TWIN_TESTBED.md)** &nbsp;|&nbsp; **[V6.1 Report & 64 GB Apple Metal 552B E2E](docs/versions/V6_UNIVERSAL_SELF_DRAFTER_AND_INSTALL_KIT.md)** &nbsp;|&nbsp; **[🩺 LingSante かんたん導入ガイド（初心者向け）](docs/LINGSANTE_BEGINNER_INSTALL_GUIDE.md)** &nbsp;|&nbsp; **[🩺 LingSante 560B Architecture & Install](docs/LINGSANTE_560B_MULTIMODAL_ARCHITECTURE_AND_INSTALL.md)** &nbsp;|&nbsp; **[📦 V6 Install Kit (`kisn-v6-kit/`)](benchmarks/kisn-v6-kit/README.md)** &nbsp;|&nbsp; **[📄 2.78T Paper](paper/KISNnoichigeki_v4_2.78T_Paper.md)**

![KISNnoichigeki V6.5.1 Single Gen4 DGX Spark Comparison & Live Zero-Swap Shrink Proof](docs/KISNnoichigeki_V651_Single_Spark_Comparison.png)

### `V6.5.1` Official 6-Prompt Single Gen4 DGX Spark Summary (`Swap = 0 KiB`)

| Arm (`1× Gen4 GB10`, 552B `DeepSeek-V4.1`, Warm Pass 2, `max_tokens=256`) | **6-Prompt Agg Dec** | **Peak Dec** | **True E2E** | LRU Evictions | Raw JSON & Notes |
|---|---:|---:|---:|---:|---|
| **Arm 0: 2-bit H64-VQ AR Baseline (Static `80 GiB`, no drafter)** | `22.15 tok/s` | `23.13` | `20.86 tok/s` | `ev = 0` | [`v651_gb10_official6_dynamic_uma_dspark.json`](benchmarks/kisn-v6-kit/results/v651_gb10_official6_dynamic_uma_dspark.json) (`avail 15.6 GiB`) |
| **Arm 1 *(Negative Control)*: Static `80 GiB` + 2-bit SD DSpark** | `12.03 tok/s` | `19.06` | `10.34 tok/s` | `ev = 7,055` | Speculative LRU thrashing while `6.7 GiB` RAM sat idle! |
| **🆕 Arm 2: `V6.5.1` Dynamic Elastic UMA + 2-bit SD DSpark (100% Lossless)** | **`25.45 tok/s`** (`+14.9%` vs AR) | **`28.33`** | **`23.83 tok/s`** | **`ev = 0`** (`13` grows) | `48.5%` acc (`python_code 63.6%`), `avail 4.0 GiB`, **+ Live `+2.89 GiB` Shrink Survival PASS (`20.11 tok/s`, `Swap=0 B`)** |
| **🆕 Arm 3: `V6.5.1` Dynamic Elastic UMA + 2-bit SD DSpark + Crossword `R689`** | **`25.86 tok/s`** (`+16.7%` vs AR) | **`29.82`** | **`23.97 tok/s`** | **`ev = 0`** (`11` grows) | `top_k=5, margin=2.0`, `python_code 29.24`, `math_proof 29.82`, `avail 4.4 GiB`, **`Swap=0 B`** |
| *Community Ref: STBLarge (Author-reported, 1× **Gen5** FE PM9E1 `11.4 GiB/s`, **unmodified 4-bit MXFP4**)* | *`20.8 tok/s`* | *`29.8`* | *—* | *SSD stream* | *Different hardware (Gen5 vs Gen4) & precision (Exact MXFP4 vs 1.59–2.0 BPW H64-VQ) — see [honest comparison](docs/V6_5_1_DYNAMIC_UMA_DSPARK_AND_TWIN_SPARK.md#3-humble-apples-to-apples-comparison-vs-stblarge-stblabs).* |

---

*(Below: Sealed `V6.1.0` benchmarks — `22.12` Full-RAM `16/16` Std-16, `64 GB` Apple M1 Max Native 552B Metal E2E `6.14/8.78 tok/s`, `35.4–40.4 tok/s` 2-Box Mac MLX Drafter, and `61,230`-tok Needle `4/4 PASS`.)*

---

<details>
<summary><b>📊 Sealed V6.1 Cross-System B=1 Comparison Chart (click to expand)</b></summary>

![552B-560B Frontier MoE Single-User B=1 Comparison — KISNnoichigeki V6.1 vs Community](docs/KISNnoichigeki_V61_Cross_System_B1_Comparison.png)

</details>

## V6.1 on 1× DGX Spark (`128 GB GB10`) & `64 GB` Apple M1 Max (`B=1` Single-User)

| V6 / V6.1 Mode (`DeepSeek-V4.1 552B`) | Avg Gen / **True Agg E2E** (`sum tok / sum wall_s`) | NVMe Read / Prompt | Context & Verified Raw Log |
|---|---:|---:|---|
| **Everyday Standalone (`1× GB10`, `Pure H64-VQ`, `100.46 GiB` Full-RAM, `1.5875 BPW`)** | **`22.12` dec (`22.68` pk) / `16.44` Std-16 E2E (`20.87` smoke E2E)** | **`0 B` MoE** (`15.7–65.6 MiB` Engram) | **`n_ctx=4096`**, **`16/16` Std-16 PASS**, `Swap = 0 B` — same Q2/2-bit class at **half the RAM** vs 256 GB refs. Raw: [`v6_gb10_fullram_22tps_std16.json`](benchmarks/kisn-v6-kit/results/v6_gb10_fullram_22tps_std16.json) |
| **Universal `64K`-Alloc LRU (`1× GB10`, `48G H64 + 28G Exact`, 3 short prompts)** | **Pure `7.28` (`5.06` E2E) · Hybrid `M=256` `3.64` (`2.70` E2E, TC=1) / `4.70` (`3.49` E2E, TC=0) · Strict TC `3.25` (`2.11` E2E, `4.94` pk)** | `0 B` MoE / **`14.2–17.9 GiB` (`-89%`)** / `149.5 GiB` | Cached Exact AR baseline: `3.12` gen / `2.21` E2E (`156.8 GiB`). **Hybrid `M=256` cuts NVMe `~90%` & wins True E2E by `+22%` to `+64%`!** Raw: [`v6_gb10_speedup_sm121a_tc.json`](benchmarks/kisn-v6-kit/results/v6_gb10_speedup_sm121a_tc.json), [`v6_gb10_speedup_freqfilter.json`](benchmarks/kisn-v6-kit/results/v6_gb10_speedup_freqfilter.json) |
| **Real Filled-Context `4K–61K` (`1× GB10`, `76G H64 LRU`, `n_ctx=65536`, `Swap=0 B`)** | **`4,508` tok: `9.66` dec · `18,313` tok: `83.55` pp / `8.87` dec · `36,682` tok: `71.75` pp / `7.29` dec · `61,230` tok: `48.91` pp / `4.82` dec tok/s** | `0.35–2.88 GiB` | **Needle-in-a-Haystack `4/4 PASS`** (50% depth exact 6-digit passkey verbatim) + fail-closed `69,469 > 65,536` guard PASS. Raw: [`v6_gb10_kv_rollback_and_filled64k.json`](benchmarks/kisn-v6-kit/results/v6_gb10_kv_rollback_and_filled64k.json) |
| **🆕 `V6.1` Native Metal Full E2E (`64 GB Apple M1 Max Only`, `5.70 GiB` Spine + `34 GiB` LRU)** | **Cold `5.12` dec (`4.34` E2E) · Warm `6.14` agg dec (`5.42` E2E, `jp_arith 7.70` / `8.42` 3s-pk, `smoke 8.78` tok/s)** | Local NVMe (`F_NOCACHE`, `89–98%` hit) | **`5/5 (100%)` PASS**, **`4.6–7.2 s` cold boot**, **`1/4` RAM of 256 GB Mac Studio (`9.5 tok/s`)**, remote GB10 Engram (`< 15 MiB` RAM). Raw: [`v61_metal_ds41_e2e_34g_bench.json`](benchmarks/kisn-v6-kit/results/v61_metal_ds41_e2e_34g_bench.json) |
| **Optional 2-Box External Drafters (`+ 64 GB Mac` ↔ `1× GB10 552B R862`, `1GbE LAN`)** | **Fast MLX 30B: Warm `35.4` agg (`36.5` avg / `40.4` pk) E2E (`4/4` exact, verify `236.9` pk) · 🆕 `V6.1` Same-Brain 552B Metal: Warm `4.22` agg (`5.60` pk) E2E (`4/4` 0-wrinkle, `80.2–98.0%` valid, verify `267.4` pk, `3/4` exact\*)** | `56–68G` Arena (`Swap = 0 B`) | Both drafters verified on identical 4 prompts over 1GbE LAN (`41–46°C / 16–19 W`). \*Honest audit: 1.59-bit `jp_arithmetic` had a `120/80=15` slip that passed the relaxed V5 gate. Raw: [`v6_m1max_gb10_link_bench.json`](benchmarks/kisn-v6-kit/results/v6_m1max_gb10_link_bench.json), [`v61_same_brain_mac_metal_gb10_link.json`](benchmarks/kisn-v6-kit/results/v61_same_brain_mac_metal_gb10_link.json) |

*All rows above are **100% single-user (`B=1`)**. Separately, multi-path **`B=16` Batch-Union Ensemble** (16 parallel reasoning paths for the same question, tiled `kGuTileM=4, kDnTileM=8`) reaches `70.55 tok/s` aggregate (`~4.41 tok/s/path`, `conf 93.8%` right vs `0.0%` wrong) — kept strictly outside the `B=1` chart & table above.*

### Optional 2-Box External Drafters (`Fast 30B MLX` vs `V6.1 Same-Brain 552B Metal` ↔ `1× GB10 552B`, `B=1`)

![2-Box External Drafters B=1: Fast 30B MLX vs V6.1 Same-Brain 552B Metal <-> 1x GB10](docs/KISNnoichigeki_V61_External_Drafter_Comparison.png)

### 🏢 Small-Office Sovereign AI Appliance: Single Authoritative `DeepSeek-V4.1-Flash-1017` MXFP4 Core + Multiple Edge-AI Drafters

Because almost every developer or small office already owns desk PCs / Macs alongside a single `$4,000` DGX Spark / ThinkStation PGX, KISN V6.1 naturally forms a **hub-and-spoke Sovereign AI Appliance** where **`DeepSeek-V4.1-Flash-1017` MXFP4 (`1× GB10`) acts as the single Authoritative Core** queried by multiple lightweight **Edge-AI Drafter servers**:

```mermaid
flowchart LR
    E1["Edge Server / Desk Mac 1<br/>Local Vision · Screen-Op · Encrypted Pre-Mirror<br/>Fast Edge Drafter (0 ms local UI latency)"] -->|"~1 KB drafts, queries & events<br/>(1GbE LAN / Tailscale)"| CORE["1x DGX Spark / ThinkStation PGX (128 GB GB10)<br/>Authoritative DeepSeek-V4.1-Flash-1017 MXFP4 Core<br/>• 88-267 tok/s 552B Batch Verification & Sniper Patch<br/>• Centralized Audit Log Ingestion (All Edge Nodes)<br/>• 64K Filled-Context Security & File Analysis<br/>• Co-Resident Local Vision Security (~8 GiB UMA)<br/>• Zero Cloud Leakage · Swap = 0 B"]
    E2["Edge Server / Desk PC 2<br/>Local VLM / Camera / Security Feed<br/>Edge Drafter"] -->|"~1 KB drafts & alerts"| CORE
    E3["Edge Server / Mobile Mac 3<br/>V6.1 64 GB Metal Same-Brain 552B<br/>(Offline-Capable + Tailscale Verify)"] -->|"~1 KB drafts (Tailscale)"| CORE
    CORE -->|"Append-only structured logs<br/>+ 64K periodic / incident synthesis"| REPORT["Audit Trail & Automated Reports<br/>• Edge Query, Patch & Policy Logs<br/>• Daily Security & Ops Summaries<br/>• Encrypted Off-Site Mirroring"]
```

- **Why keep Vision / Screen-Op / Security Cameras on the Edge Drafter?** High-bandwidth screen frames and camera streams stay 100% local on the user's desk machine (zero LAN congestion, 0 ms UI capture latency); only tiny `~1 KB` token/action drafts and structured events cross 1GbE LAN or Tailscale to the Authoritative `DeepSeek-V4.1-Flash-1017` MXFP4 core.
- **Centralized Audit Logging & Automated `64K` Reporting:** Because every edge server queries the single Authoritative Core, the `1× GB10` node records an append-only structured audit trail (edge node ID, query/action class, verification & sniper-patch diffs, policy denials, security camera anomalies) and uses its verified **`64K` filled-context window** (`4/4` Needle recall up to `61,230` tokens, `Swap = 0 B`) to synthesize daily operational, security, and compliance reports 100% locally.
- **Sovereign Data & Encrypted Mirroring:** Organizations that cannot move sensitive documents outside unencrypted can keep all private file indexing, audit logs, local reporting, and encrypted pre-mirroring pipelines strictly on-premise — serving 3–8 office users simultaneously from one Authoritative `552B` node (`88–267 tok/s` verify capacity) while giving a single active user `35.4–40.4 tok/s` perceived E2E chat speed!
- **Future Design (`V6.5 / V7` — Not Yet Shipped):** Replace cross-tokenizer edge drafters with a **lightweight same-family Edge AI (`~10–30B` 4-bit + local VLM sharing the flagship's exact tokenizer)** — continuously aligned overnight via **on-premise closed-loop distillation from the Authoritative Core's own audit logs & sniper-patch diffs** so every office edge PC stays fast (`16–32 GB` RAM class, zero `1.59-bit` arithmetic loss) and specialized to local workflows with zero cloud leakage.

#### 💭 Wish List: Small Matching Edge-AI / Drafter Siblings / 小さい兄弟モデルほしいなあ
It would be awesome to see lightweight `8B–30B` (`2B–4B` active, clean 4-bit, ideally with Vision/Screen-Op VLM) sibling models sharing the **exact same tokenizer** as flagship `500B+` frontier MoEs (DeepSeek-V4, GLM, or future commercial-grade open frontier models). Local sovereign AI only holds up when a commercial-frontier-class brain runs on-premise as the Authoritative Core — and having a small, fast same-tokenizer companion for ordinary `16–32 GB` desk PCs/Macs would make this hub-and-spoke setup effortless (`50–70+ tok/s` verified single-user feel, without cross-tokenizer friction or `<2-bit` arithmetic loss). *(商用 AI に引けを取らない `500B+` 級フロンティア MoE と同じトークナイザで動く `8B–30B`・4-bit くらいの小さいエッジ AI／ドラフター兄弟モデルがあると嬉しいなあ、と思っています。)*

> **V6.0.2 Verification Disclosures (All Raw JSONs Published):**
> - **Verification Taxonomy:** We strictly distinguish (1) *Exact-weight verification* (`M=-1`, original 4-bit MXFP4 weights), (2) *Strict greedy verification* (Top-1 match gate), and (3) *Bit-exact decoding vs sequential AR* (not guaranteed under `SM_121a` FP4×FP8 Tensor Core `TC=1, cos=0.999105` due to FP8 activation quantization; under FP32 Scalar `TC=0`, `2/3` tasks match bit-exactly [`150/150` in `v6_lossless_proof_ds41.json`, `182/182` in `v6_gb10_speedup_freqfilter.json`], with rare close-tie splits from batch-vs-`T=1` FP32 `atomicAdd` ordering).
> - **Fail-Closed KV Rollback Matrix (`6/6 PASS`) & Cold-Start Regression (`5/5 PASS`)**: Verified in [`v6_gb10_kv_rollback_and_filled64k.json`](benchmarks/kisn-v6-kit/results/v6_gb10_kv_rollback_and_filled64k.json) (`n_ctx=65536`, `Swap=0 B`): `M=0→0` (`n_prompt=39`, `cos=1.00000000`, `diff=0.000`, `68.8 µs`), `M=-1→-1` (`cos=0.99995143`, `diff=0.203` vs no-rollback repeat `0.559`), `M=0→-1` FP32 Strict (`cos=0.99983249`, `diff=0.456` vs `0.558`), `M=0→-1` `SM_121a` TC (`cos=0.99996904`, `diff=0.157` vs `0.626`), `M=0→256` Hybrid (`cos=0.99070833`, `diff=2.617` vs `3.207`), and `M=0→0` at `n_prompt=4,508` (`cos=0.99914557`, `diff=0.713`, `top1=True`, `78.7 µs`). In all short-prompt cross-precision tests, **no KV contamination exceeding the measured no-rollback repeatability variance was detected** (observed variance is consistent with FP32 `atomicAdd` non-determinism). Cold-start `M=-1`/`M=256` and `0→-1→0` switches passed `5/5` with verified `effective_residual_m` and `exact_kernel_dispatches`.
> - **Context Allocation vs Real Filled-Context (`4/4 PASS` up to `61,230` tokens)**: The `22.12 tok/s` Full-RAM run uses `n_ctx=4096`; the `48G/28G` LRU runs allocate `n_ctx=65536` with short `35–63` tok prompts; and the new `V6.0.2` Needle-in-a-Haystack suite fills **`4,508 / 18,313 / 36,682 / 61,230` real prompt tokens** inside `n_ctx=65536` (`Swap=0 B`, `4/4` verbatim passkey recall, plus `69,469 > 65,536` fail-closed overflow rejection). See [the V6 report](docs/versions/V6_UNIVERSAL_SELF_DRAFTER_AND_INSTALL_KIT.md) for full tables and remaining long-horizon benchmarks.

### 30-Second Install Kit Quickstart (Inspect Script Before Running)

```bash
cd benchmarks/kisn-v6-kit
python3 kisn_v6_installer.py --interactive --emit-bundle --install-dir ./my-kisn-v6
cat ./my-kisn-v6/install_kisn_v6.sh && bash ./my-kisn-v6/install_kisn_v6.sh
```

> *Note: 著者の環境では ThinkStation PGX に外部ファンを使用しています。その他の環境での高効率な GPU 運用の熱的影響は未検証のため、環境次第で `--quiet` オプションをご利用ください。*
> *Full V6 technical details, `SM_121a` Tensor Core & NVMe ablation charts, and experimental V6.x notes (Apple Silicon Metal / Discrete RTX / IME Streaming UI): **[`docs/versions/V6_UNIVERSAL_SELF_DRAFTER_AND_INSTALL_KIT.md`](docs/versions/V6_UNIVERSAL_SELF_DRAFTER_AND_INSTALL_KIT.md)***

---

<details>
<summary><b>📂 Archive: V5.3 & V5 Detailed Headline Tables (click to expand)</b></summary>

## `v5.3` Headline: Parallel Prefill + Early Abort + `KV=1` (100% Zero-Reprefill) & Controlled `Arm 6 / 7 / 9` Ablation (`1× GB10 + 1× M1 Max`, `Swap = 0 B`)

> **Transparent Scientific Disclosures (`v5.3`):**
> - **Method Classification:** Crossword is an **approximate adaptive verification & step-level rollback system** (cross-tokenizer, relaxed verification, SVD neuron-packed `M=768, md=256` kernel), **not** lossless speculative decoding. Prefix retention uses **model-compatible prefixes**, not formal mathematical proof.
> - **Exact Parameter Count:** `DeepSeek-V4.1-Flash-1017` loads **`748.49 B` total parameters** (`334.72 GiB`, `3.84 BPW` MXFP4/Q4_K GGUF, 44 shards): **`552.0 B` MoE Transformer backbone** (`543.58 B` routed experts + `~8.4 B` dense/shared/attn/embed) + **`196.5 B` Engram lookup tables** (`O_DIRECT + io_uring`).
> - **KV Rollback & `GPQA_06` Determinism Resolved:** Extended 6-case warm audit ([`kv_iso_m256_tc3.json`](benchmarks/v51-hard-4arm/kv_iso_m256_tc3.json), [`health_v53.json`](benchmarks/v51-hard-4arm/health_v53.json)) proved upstream `dsv4::seq_rm` is healthy (**all 4 rollback cuts `0.979–0.980` beat zero-rollback repeatability baseline `0.956`**, `6/6 top1_match`, **`32/32` exact continuous AR**), unlocking **`kv_reuse_enabled = true`** (**`37/37 = 100%` `KV=1`**, `ar_prefill_s = 0.0001 s`). Meanwhile [`gpqa06_determinism_test.json`](benchmarks/v51-hard-4arm/gpqa06_determinism_test.json) proved single-run variance comes from `M_DEMAND < M` cache state + FP32 `atomicAdd`, not KV leakage.

### Controlled `Arm 6` vs `Arm 7 (No-3C)` vs `Arm 9 (v5.3 Full)` (`M=768, md=256, mtk=0, cb=0, TC=3`, `Swap = 0 B`)

| Benchmark Suite & Arm *(Same Output-Token Budget, `1× GB10`)* | Score | Avg Wall / Q | **True E2E TPS** (`sum(tok)/sum(s)`) | Decode-Only TPS | `KV=1` Reuse | Kept Prefix / Highlights |
|---|---:|---:|---:|---:|---:|---|
| **Standard-16 — Arm 6:** Matched Pure AR (`NO Crossword`) | `16/16` (`100%`) | `9.62 s` | `6.47 tok/s` | — | — | `153.85 s` total (`<= 51°C`) |
| **🆕 Standard-16 — Arm 9 (`v5.3` Full):** Parallel + Early Abort + 3C + `KV=1` | `15/16` (`GSM8K 4/4`, `HE 4/4`) | **`8.92 s` (`-7.3%`)** | **`7.32 tok/s` (`+13.1%`!)** | — | **`7 / 7` (`100%`)** | **Outright E2E win over Pure AR!** `HE_04` `2.35×`, `HE_03_HOT` **`21.0 tok/s`**, `GSM8K_02=734.40` fixed |
| **Hard-16 — Arm 6:** Matched Pure AR (`NO Crossword`, `max=1024`) | `4/16` (`25.0%`) | **`67.30 s`** | `12.64 tok/s` | `14.35 tok/s` | — | `12/16` hit `1024`-tok cap (`4/4 = 100%` when finished!) |
| **Hard-16 — Arm 5 (`v5.2`):** Serial + No KV Reuse + 3C (`max=1024`) | `5/16` (`31.2%`) | `79.76 s` (`+18.5%`) | `10.55 tok/s` | `14.32 tok/s` | `1 / 14` (`7%`) | `942t` kept; `+12.5 s` serial/reprefill overhead |
| **🆕 Hard-16 — Arm 7 (`v5.3` No-3C):** Parallel + Early Abort + `KV=1`, **3C OFF** | `3/16` (`18.8%`) | `74.96 s` (`+11.4%`) | `12.03 tok/s` | `14.52 tok/s` | **`16 / 16` (`100%`)** | `-4.8 s` vs `v5.2` (`3` Early Aborts, `0` FB) |
| **🆕 Hard-16 — Arm 9 (`v5.3` FULL):** Parallel + Early Abort + **3C** + **`KV=1`** | `3/16` (`18.8%`) | **`69.88 s` (`+3.8%`)** | **`12.66 tok/s`** | **`14.94 tok/s`** | **`14 / 14` (`100%`)** | **`-9.9 s` vs `v5.2`, `-5.1 s` vs `Arm 7`**, `429t` kept (`AIME24_07` `62.4 s` vs `75.9 s` AR, `AIME24_08` `2.06×`), `0` FB |
| **🆕 Hard-8 Thinking (`max=4096`, `-c 8192`):** `DS4.1-552B <think>` vs `Qwen3-30B Think` | `3/8` vs `5/8` (`GPQA 4/4`) | `210.4 s` vs `60.8 s` | `13.84` vs `48.64 tok/s` | `14.29 tok/s` | — | **552B `3/3 (100%)` on completed items** (newly solved `GPQA_02` in `862t`); `5/8` hit `4096t` mid-derivation |

→ Full `v5.3` ablation audit, fail-closed `HTTP 503` fault-injection evidence, `Kimi-K3.1-Pro 2.78T` bit-resolution FFN probe (`2-bit W_gate y_cos=0.941` vs old `SVD 0.689`), and literature positioning (`SpecReason`, `BiLD`, `Speculative Cascades`, `SpecGuard`): **[`docs/V5_3_PARALLEL_PREFILL_EARLY_ABORT_AND_ABLATION.md`](docs/V5_3_PARALLEL_PREFILL_EARLY_ABORT_AND_ABLATION.md)** · **[`benchmarks/v51-hard-4arm/`](benchmarks/v51-hard-4arm/README.md)**

---

## 🔥 V5 Headline: Single-User (`B=1` Chat) Verified Achievements on 1× GB10 (`Swap = 0 B`)

> **No Oracle Routing Mixed In (Oracle 逃げなし・シングルチャット実測):** Every number below is **single-user (`B = 1` chat)** with **100% of answer tokens passing through all layers of the target 510B / 2.78T model**. Mixed-routing averages (`V4 RoCE Oracle`) are excluded here so pure frontier-model throughput is unmistakable.

### Key V5 Milestones (All 100% Through All Target-Model Layers)
1. **🆕 510B `DeepSeek-V4.1-Flash-1017` × V5 `B128/B512` Crossword (1× GB10 Local 8 KB NVMe + 72 GiB Arena)** — **Cold: `19.3–30.4` draft / `20.8–38.4` total tok/s** (`488-tok` 1-pass E2E `25.7 s` = `19.0 tok/s` E2E) · **Warm: `33.8–90.7` draft / `36.5–114.1` total tok/s** (`70.3–73.4%` Arena hit, `90.7–96.7%` valid, **`2.0×–7.5×`** vs. `R859c` AR, `Swap = 0 B`).
2. **🆕 2.78T `Kimi-K3.1-Pro` × V5 `B128/B512` Crossword + Partitioned Tier-1 Hot/Scratch Cache (`mid_topk=4`)** — **`7.34–7.86` draft / `8.87–10.22` total tok/s (`20.4×` vs. Stage 1)**: Partitioning GB10's `40 GiB` Tier-1 GPU cache into `35.1 GiB` Hot + `384`-slot Cold Scratch Ring raised B512 Tier-1 hits from **`0.0% → 16.6%` (`-32.3 GB/pass`)**, sniper-catching `"537"→"536"` (`margin=10.96`), `"思路"→"問題"` (`margin=9.4`), and `"anything"→"lists"` (`margin=8.1`).
3. **Pure 2.78T Provisional Hidden Shortcuts (`仮hidden`, zero Qwen4 / zero Oracle)** — **`1.68 tok/s`** (`S0_mid_topk8`, `-34.2%` MoE) → **`2.23 tok/s`** (`S2_mid_topk4`, **`-51.4%` MoE**, **`-64.2%` RDMA/tok = `2.63 GB/tok`**, `Tier-1 hit 49.8%`, **5/5 PASS**, hits **98% of the `6 GB/s` 2-NVMe roofline**).
4. **Pure 2.78T Exact Streaming (`RDMA v4` + Tier-1 GCLOCK, zero Qwen4 / zero shortcut)** — `0.50 → 1.06 tok/s` (`2.1×`, `4/4` exact): `O_DIRECT` + `88 GiB` prefaulted Tier-2 DRAM (`4.36–6.8 GB/s`, `7.0×` vs. buffered `v3`, `95.6%` wire hidden).

| Target Model & V5 Mode (Single-User Chat, 100% Through All Layers) | Edge Draft Board? | Weight Transfer / Hit | Verified Speed | Quality / Fault Gate |
|---|---|---:|---:|---|
| **🆕 510B `DeepSeek-V4.1-Flash` — Silent Mac MLX + 1× GB10 `R862` Full-TC PTX ([Setup](docs/MAC_MLX_PLUS_DGX_SPARK_AND_SM121_MXFP4_PTX.md))** | **M1 Max 64 GB MLX over 1GbE LAN (Zero RoCE)** | `68 GiB` Arena (`73.4%` hit), **`union=0.249` (`-75.1%` LPDDR5X)**, **`Gate+Up+Down` all on `SM_121a` `mxf8f6f4`** + `-ub 512` + `md=128` + `mtk=4` | **510B Verify: `88.7 avg / 148.7 peak total tok/s` (`2.25×` vs R859) · E2E `19.0–26.1 tok/s` (Cold & Hot)** | **`15/16` exact match (MMLU `7/8`, GSM8K `4/4`, HumanEval `4/4`), `42–47°C`, `Swap = 0 B`** |
| **🆕 510B `DeepSeek-V4.1-Flash` — 100% Standalone 1× GB10 ([Setup](docs/SINGLE_DGX_SPARK_DS41_V5_INSTALL.md))** | **Local `Qwen4-35B` on same GB10 (Zero RoCE)** | Local 8 KB NVMe, `44 GiB` Arena (**`63–68%`** hit) | **E2E `11.2–14.3` · Hot 510B `66–87` / `99–115` tok/s** | **`5/5` (100%)** poison fixed + live `255→510` catch, **`Swap = 0 B`** |
| **🆕 510B `DeepSeek-V4.1-Flash` — V5 Full-Arena 1× GB10 (`72 GiB`)** | Qwen4 draft → **100% verified by all 510B layers** | Local 8 KB NVMe, **`70.3–73.4%`** Arena hit | **Cold `19–30` / `21–38` · Hot `34–91` / `37–114` tok/s** (E2E avg `17.1` / peak `48.3`) | **`10/10` (100%)** poison fixed, `90.7–96.7%` valid, `Swap = 0 B` |
| **🆕 2.78T `Kimi-K3.1-Pro` — V5 `B128/B512` Crossword + Tier-1 Hot/Scratch** | Qwen4 draft → **100% verified by all 92 layers of 2.78T** | **`0.46 GB/tok`**, **`16.6%`** Tier-1 hit (`-32 GB/pass`) | **`7.34–7.86` draft / `8.87–10.22` total tok/s** (`20.4×` vs S1) | Sniper catch: `"537"→"536"`, `"思路"→"問題"`, `"anything"→"lists"` |
| **2.78T `Kimi-K3.1-Pro` — Pure 2.78T 仮hidden (`S0` / `S2`)** | **None (pure 2.78T)** | **`-34%` to `-51%` MoE**, `2.63 GB/tok` (`-64%` RDMA) | **`1.68` (`S0`) → `2.23 tok/s` (`S2`)** | **5/5 PASS** (`98%` of NVMe roofline, `Swap = 0 B`) |
| **2.78T `Kimi-K3.1-Pro` — Pure 2.78T Exact (`RDMA v4` + GCLOCK)** | **None (pure 2.78T)** | `7.34 GB/tok`, `95.6%` wire hidden | `1.03–1.06 tok/s` (`2.1×` vs S1) | `4/4` exact, `Swap = 0 B` |

→ Full single-user V5 report (510B DS41 + 2.78T Kimi `10.22 tok/s` + honest caveats): **[`docs/versions/V5_DS41_510B_AND_KIMI_2.78T_REPORT.md`](docs/versions/V5_DS41_510B_AND_KIMI_2.78T_REPORT.md)** · **[`docs/versions/V5_2.78T_CROSSWORD_B512.md`](docs/versions/V5_2.78T_CROSSWORD_B512.md)**

![DeepSeek-V4.1-Flash-1017 Community Speed Comparison vs. KISNnoichigeki V1-V5](docs/KISNnoichigeki_DS41_Community_Comparison.png)

</details>

---

## 📚 Version Pages (`V6 → V1`) / バージョン別ページ一覧

Each generation of KISNnoichigeki has its own dedicated page while preserving all original papers, code, and reproducible benchmarks:

| Version | Dedicated Page | Focus & Verified Headline Results |
|---|---|---|
| **🆕 V6.5.1 (Top)** | **[`V6.5.1: Dynamic Elastic UMA Pool, 2-Bit Self-Distilled DSpark, Crossword R689 & Dual Spark Testbed`](docs/V6_5_1_DYNAMIC_UMA_DSPARK_AND_TWIN_SPARK.md)** | Pure MIT patches only (zero weights): `25.45` avg / `28.33` peak tok/s (Lossless DSpark) & `25.86` avg / `29.82` peak tok/s (+ Crossword `R689`) on 1× Gen4 GB10 (`ev=0`, `Swap=0 B`); **Bonus Zero-Swap Dynamic Elastic UMA Pool** (`MADV_DONTNEED` Grow/Shrink: `+111.5%` over static 80 GiB thrash + live `+2.89 GiB` external pressure survival at `20.11 tok/s` with zero restart & zero swap writeback); Dual DGX Spark Testbed (`alpha code — untested on 2× Sparks`, loopback 5/5 PASS) + `200GbE RDMA Pool` & `streamd` RFCs ([guide](docs/DUAL_DGX_SPARK_TWIN_TESTBED.md)). |
| **V6.1.0** | **[`V6.1: Universal Self-Drafter, 64 GB Apple Metal 552B E2E & Install Kit`](docs/versions/V6_UNIVERSAL_SELF_DRAFTER_AND_INSTALL_KIT.md)** | Dynamic-precision 552B/560B MoE engine: `22.12` dec / `16.44` Std-16 E2E tok/s standalone `1× GB10` (`1.59 BPW`, `n_ctx=4K`, `16/16` Std-16), **`35.4–40.4 tok/s` E2E with Console Mac MLX drafter (`267.4 tok/s` peak 552B verify)**, **🆕 Full 552B Metal E2E natively on `64 GB` Apple M1 Max (`6.14` agg dec / `5.42` E2E / `8.78` pk, `5/5 PASS`, `4.6–7.2 s` boot, `5.70 GiB` Spine + Remote Engram)**, Same-Brain 2-Box link audit, `61,230`-tok filled-context Needle `4/4 PASS` + `6/6` KV Rollback PASS, Small-Office Authoritative Core + Edge-AI Drafter architecture, and safe Install Kit (`kisn-v6-kit/`). |
| **V5.3** | **[`V5.3: Parallel Prefill, Early Abort, KV=1 & Arm 6/7/9 Ablation`](docs/V5_3_PARALLEL_PREFILL_EARLY_ABORT_AND_ABLATION.md)** | Heterogeneous parallel Mac SSE + GB10 `PREFILL_PROMPT`, 96-tok `VERIFY_CHUNK` Early Abort, calibrated 6-case + `32/32` continuous AR KV gate (`kv_reuse_enabled=true`, `37/37 = 100%` `KV=1`, `0.1 ms` rollback), Standard-16 outright E2E win (`+13.1%` vs Pure AR), Hard-16 `Arm 6/7/9` ablation (`12.66` vs `12.64` True E2E tok/s), `GPQA_06` determinism proof, `4096-tok` `<think>` audit, HTTP `503` fault test, and 2.78T bit-resolution FFN probe. |
| **V5.2** | **[`V5.2: Controlled Arm-6, Branch 3C & Hard-16 Audit`](docs/V5_2_ARM6_BRANCH3C_AND_HARD16_AUDIT.md)** | Matched Pure AR `Arm 6` (`4/16`, `67.3 s`) vs `v5.2` Branch 3C (`5/16 = 31.2%`, `942t` kept, `2.19×` faster on `GPQA_03` B1 & `1.23×` on `AIME24_07` B3B `KV=1`), 6 code-audit fixes, and initial startup `CHECK_KV_REUSE` gate. |
| **V5.1** | **[`V5.1: 3-Branch Adaptive Crossword & 5-Arm Hard Audit`](docs/V5_1_ADAPTIVE_3BRANCH_AND_4ARM_AUDIT.md)** | Unified single-process `552B/748.49B` Verify + Direct AR escalation (`0 B` extra RAM, `0%` unverified fallback, `MID_TOPK=0, CACHE_BONUS=0.0, M_DEMAND=256`): **`16/16 (100%)` Standard-16** (rescued `MMLU_ML`), **`4/8 (50%, GPQA 3/4, R>=100%)` Controlled 5-Arm Hard Audit** at **`13.1–15.2 tok/s` AR** (`~3×` vs Strict Full-Expert AR `4.90 tok/s`). |
| **V5** | **[`V5: 2.78T Parallel Crossword B512 + 仮hidden`](docs/versions/V5_2.78T_CROSSWORD_B512.md)** | Pure 2.78T **仮hidden** vertical shortcuts (**`1.68–2.23 tok/s`**, **`-51.4%` MoE**, **`-64.2%` RDMA/tok**, **5/5** fault-gated) + Edge-Seeded `B128/B512` Parallel Crossword (**`7.06 draft / 8.77 total tok/s`**, `17.5×` vs S1) + OpenAI SSE proxy (`Swap = 0 B`). |
| **V4** | **[`V4: 100GbE RoCEv2 RDMA v4 (2.78T) & GB10 NVFP4+DFlash2`](docs/versions/V4_RDMA_2.78T_AND_GB10_NVFP4.md)** | `O_DIRECT` + 88 GiB Tier-2 DRAM (`4.36–6.8 GB/s`, `95.6%` hidden), Tier-1 GCLOCK (`1.06 tok/s` exact), RoCE Oracle (`6.70 tok/s`), real-input SVD negative result, **and** Single-GB10 Qwen4 `ALL_NVFP4 + DFlash2` (**`122.8` avg / `152.0 tok/s` peak**, `8/8` exact). |
| **V3** | **[`V3: Tree-SoT, Multi-V100 3-Replica DP, GB10 ALL4BIT & R859`](docs/versions/V3_PARALLEL_SOT_MULTI_V100_GB10.md)** | Quiet 6× V100 3-Replica DP (`105.7 tok/s` `B=1`, **`304.5 tok/s`** 1-user Tree-SoT, **`747.6 tok/s`** `C=128`), Single-GB10 `ALL4BIT` (`100.1 tok/s` `B=1` / `421.7` `C=32`), and `R859c` Multi-Slot CUDA Graphs (`15.16` EN avg / `18.56` peak on 510B). |
| **V2** | **[`V2: Discrete Lossless FP8-Down (R851c) & 560B Orchestra`](docs/versions/V2_DISCRETE_FP8_AND_MULTIMODEL_ORCHESTRA.md)** | 2× RTX 3090 + 128 GiB DDR4 + NVMe RAID0 lossless 12 KB FP8-down (**`15.77 avg / 18.58 peak tok/s`**, `9/9` exact) + 560B `LingSante-3.1` (`5.88–6.64 avg / 7.24 peak`) + `SIGUSR1/2` Elastic Arena + `1.91×` (`2.35×` max) `KISN-CS` compressed debate. |
| **V1** | **[`V1: Single-Node GB10 8 KB NVMe & 11-GPU Heterogeneous MoE`](docs/versions/V1_SINGLE_NODE_UMA_AND_HETEROGENEOUS_MOE.md)** | 510B `DeepSeek-V4.1-Flash` on 1× GB10 (**`14.59 avg / 16.63 peak tok/s`**, `99.3%` Segmented CUDA Graphs, `0.068 ms` 197B Engram Direct, `Swap = 0 B`) and 2× RTX 3090 + 9× V100 (`20.05–25.05 tok/s` `B=1` / `66.54` conc, `~10 KB/tok` P2P). |

<details>
<summary><b>🖼️ View Legacy V1–V4 All-Platform Overview & v2 Architecture Poster</b></summary>

![KISNnoichigeki Verified All-Platform Benchmark Overview](docs/KISNnoichigeki_Benchmark_Overview.png)

![KISNnoichigeki v2 Architecture Poster](docs/KISNnoichigeki_v2_Poster.jpg)

</details>

---

## Documentation & Code Map / 論文・技術解説・コード案内

| Resource | Contents / 内容 |
|---|---|
| **[`benchmarks/kisn-v6-kit/`](benchmarks/kisn-v6-kit/README.md)** | **🆕 V6.1 Universal Engine & Install Kit (10 core files + 12 verified JSONs)** — `kisn_v6_installer.py` (hardware probe + local-LLM JSON planner + reviewable `install_kisn_v6.sh`), CUDA `unit_gpu_v6_h64vq_lru.cu`, **Apple Silicon Metal E2E `unit_metal_v6_h64vq_lru.mm` + `extract_ds41_spine_gguf.py` + `serve_engram_rows_v6.py` + `patch_v61_metal_e2e.py`**, `kisn_v6_self_crossword.cpp`, `convert_h64vq_v6.py`, `serve_h64vq_pack_v6.py`, and chart generator. |
| **[`docs/V4_2.78T_TECHNICAL_DEEP_DIVE.md`](docs/V4_2.78T_TECHNICAL_DEEP_DIVE.md)** | **V4/V5 Technical Code Deep Dive & Honest Novelty Assessment (🇯🇵/🇺🇸)** — File-by-file walkthrough of `RDMA v4`, Tier-1 GCLOCK, vertical 仮hidden shortcut (`llama-graph.cpp` fix), `kimi_crossword_b128`, and novelty positioning. |
| **[`paper/KISNnoichigeki_v4_2.78T_Paper.md`](paper/KISNnoichigeki_v4_2.78T_Paper.md)** ([LaTeX](paper/latex_v4/main.tex)) | **V4/V5 2.78T Technical Paper** — `RDMA v4`, Tier-1 working-set cliff, vertical 仮hidden shortcuts (`S0`–`S3`), `B128/B512` Crossword (`CW00`–`CW04`), RoCE Oracle, and real-input SVD negative result. |
| **[`paper/KISNnoichigeki.pdf`](paper/KISNnoichigeki.pdf)** ([LaTeX](paper/latex/) · [Markdown](paper/KISNnoichigeki_Paper.md)) | **V1–V3 16-Page Technical Preprint PDF** — GB10 8 KB DMA, `nsys` rooflines, narrow-interconnect multi-GPU, discrete lossless FP8-down, Elastic Arena + `KISN-CS`, `R855`–`R858` companion study, and 10 negative results. |
| **[`benchmarks/kimi-k31-2.78t-rdma-link/`](benchmarks/kimi-k31-2.78t-rdma-link/README.md)** | **V4/V5 2.78T Code Suite (13 files)** — `RDMA v4` server, Tier-1 GCLOCK hook, vertical 仮hidden patch, `kimi_crossword_b128.cpp`, `serve_kimi_v5_crossword_proxy.py`, and SVD probe. |
| **[`benchmarks/gb10-qwen4-35b/`](benchmarks/gb10-qwen4-35b/V4_NVFP4_DFLASH2.md)** & **[`benchmarks/multi-v100-qwen4-35b/`](benchmarks/multi-v100-qwen4-35b/README.md)** ([🇯🇵](benchmarks/multi-v100-qwen4-35b/README_JA.md)) | **Turnkey Single-GB10 (`SM_121a` NVFP4+DFlash2) & Multi-V100 (`SM_70` 3-Replica DP)** build, quantize, launch, and benchmark packages. |
| **[`docs/CORE_TECHNOLOGY.md`](docs/CORE_TECHNOLOGY.md)** | Explicit separation of KISNnoichigeki original core technologies vs. adopted upstream foundations (`llama.cpp`, `io_uring`, GCLOCK, MTP, SoT, OCP MXFP4/FP8). |
| **[`docs/CASE_STUDIES_AND_BENCHMARKS.md`](docs/CASE_STUDIES_AND_BENCHMARKS.md)** | Complete V1–V3 verified benchmark tables across 6 platforms plus negative ablations (`R847`–`R856`). |
| **[`docs/CODE_GUIDE.md`](docs/CODE_GUIDE.md)** & **[`docs/REPRODUCTION_GB10.md`](docs/REPRODUCTION_GB10.md)** | Newcomer-friendly codebase map, glossary, unit tests, and GB10 reproduction steps. |

---

## Repository Structure / リポジトリ構成

- [`docs/versions/`](docs/versions/) — Dedicated **V6, V5, V4, V3, V2, V1** release & architecture pages.
- [`benchmarks/kisn-v6-kit/`](benchmarks/kisn-v6-kit/README.md) — **🆕 V6** Model-agnostic 2-bit Self-Drafter + Exact-MXFP4 Verifier (CUDA + Apple Silicon Metal), resource-selecting local-LLM Install Kit, verified JSON logs, and comparison chart generator.
- [`benchmarks/kimi-k31-2.78t-rdma-link/`](benchmarks/kimi-k31-2.78t-rdma-link/README.md) — **V4/V5** 2.78T `Kimi-K3.1-Pro` 100GbE RoCEv2 streaming, vertical 仮hidden shortcut, and `B128/B512` Crossword suite.
- [`benchmarks/gb10-qwen4-35b/`](benchmarks/gb10-qwen4-35b/README.md) & [`benchmarks/multi-v100-qwen4-35b/`](benchmarks/multi-v100-qwen4-35b/README.md) — **V3/V4** Single-GB10 (`SM_121a`) and Multi-V100 (`SM_70`) turnkey packages.
- [`paper/`](paper/) — **V4/V5** 2.78T paper (`KISNnoichigeki_v4_2.78T_Paper.md` + `latex_v4/`) and **V1–V3** 16-page preprint (`KISNnoichigeki.pdf` + `latex/`).
- [`patches/gb10/`](patches/gb10/), [`patches/v2_discrete/`](patches/v2_discrete/), [`patches/multimodel/`](patches/multimodel/), [`patches/multi_gpu/`](patches/multi_gpu/) — **V1–V3** kernel & router patches (`R777`–`R859`).
- [`scripts/`](scripts/) — Build/serve scripts, live telemetry visualizer (`kisn_visualizer.py`), and DSpark distillation tools.

---

## Development Provenance & Acknowledgements / 開発体制と謝辞

This entire software system was built **100% through vibe coding** — under the human author's architectural direction, hardware constraints, experimental hypotheses, and strict correctness/quality verification — in collaboration with three generations of AI coding agents:

1. **OpenAI Codex**: Authored the majority of the foundational V1 system — Strata host/CPU/GPU offloading, heterogeneous multi-GPU placement and cold-weight caching, early unit-level SVD streaming kernels, Engram Direct foundations, and extensive experimental harnesses.
2. **Anthropic Claude**: Contributed intermediate architecture exploration, multi-GPU pipeline refinement, debugging, and optimization iterations.
3. **Google DeepMind Antigravity (Gemini)**: Carried out V1–V5 integration, profiling, and release phases — GB10 8 KB zero-copy DMA (`R846a`), discrete 3-tier lossless FP8-down (`R851c`), 560B `LingSante-3.1` & Elastic `KISN-CS` debate (`R853`–`R854`), 3-tier Tree-SoT + 3-replica quiet V100 DP (`R855`–`R858`), `R859` Multi-Slot Graphs, GB10 `ALL_NVFP4 + DFlash2`, **2.78T `RDMA v4` (`O_DIRECT` + Tier-2 DRAM)**, **Vertical 仮hidden Shortcuts**, **`B128/B512` Parallel Crossword**, papers, and open-source packaging.
4. **Upstream Open-Source Community**: Built upon [`llama.cpp` / `ggml`](https://github.com/ggml-org/llama.cpp), Linux `io_uring`, `rdma-core` (`libibverbs`), Open WebUI, and evaluated on open-weights **Kimi-K3.1-Pro (2.78T)**, **DeepSeek-V4.1-Flash-1017 (510B)**, **LingSante-3.1-flash-MXFP4 (560B)**, and **Qwen4-35B-A3B**.

---

## License

MIT License — see [`LICENSE`](LICENSE).
