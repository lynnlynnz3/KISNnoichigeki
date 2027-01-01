# Legacy Archive (KISNnoichigeki V1–V7)

This folder preserves historical V1–V7 experiments, papers/references, benchmark logs, and pre-V8 `llama.cpp` patches so external links and Zenodo preprint references (`DOI: 10.5281/zenodo.25402880`) remain intact while keeping the repository root focused on current flagship engines.

> **Looking for the current engines?** Go back to the [Repository Root](../README.md):
> - **V9 (Current Flagship)**: [`../ds41-v9-tieq1-gb10/`](../ds41-v9-tieq1-gb10/README.md) — Pure `TIEQ1` (`1.531 bpw`) + `TXDR-TIEQ1` + Reduced-Matrix `PM6_Sim`
> - **V8.1 (`Synapse-Direct`)**: [`../ds41-mxfp4-lossless-gb10/`](../ds41-mxfp4-lossless-gb10/README.md) — Unmodified 4-bit MXFP4 + `'ASCH'` + SSD/RoCEv2
> - **Kimi-K3.1-Pro (2.78T)**: [`../kimi-k31-pro-gb10/`](../kimi-k31-pro-gb10/README.md)

## Archived Contents
| Folder | Historical Scope |
|---|---|
| [`docs/`](docs/LEGACY_V1_V7_README_EN.md) | Pre-V8 main READMEs (`LEGACY_V1_V7_README_{EN,JA}.md`), V6 series notes (`V6_SERIES.md`, `V6_6_*`), methodology & historical posters |
| [`ds41-trellis-v2/`](ds41-trellis-v2/README.md) | Pre-V8 `ECC-KTR4` trellis quantization experiments |
| [`kisn-matrix-automaton/`](kisn-matrix-automaton/README.md) | Unified tensor-automaton prototype |
| [`kisn-visual-ep/`](kisn-visual-ep/README.md) | Multi-V100 Wan 2.2 / visual expert-parallel experiments |
| [`patches/`](patches/) | Historical V2–V6 `llama.cpp` patches (not required by V8.1 or V9) |
| [`benchmarks/`](benchmarks/) | Historical V5–V6 benchmark artifacts (`kisn-v6-kit`, `v51-hard-4arm`, `sm121-mxfp4-ptx`, etc.) |
| [`scripts/`](scripts/) | Historical pre-V8 helper scripts |
