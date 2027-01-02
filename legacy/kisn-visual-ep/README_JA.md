# KISN-Visual-EP — 異種マルチ GPU FP16 画像・動画生成 汎用推論エンジン

[🇬🇧 English](README.md) · [KISNnoichigeki トップへ戻る](../../README_JA.md)

**`kisn-visual-ep`** は、中古 V100 や RTX 3090 を混載した手元のマルチ GPU マシン（例：**`6× Tesla V100 16GB (OCuLink) + 2× RTX 3090 24GB = 144 GiB VRAM`, 実測 `662–676 TFLOPS` FP16 Tensor Core**）で、大型画像・動画生成モデル（`HunyuanImage-3.0` 80B MoE / `Wan 2.2` 27B 動画 MoE / `FLUX.1` 12B）を **純 FP16・VRAM 全常駐（ゼロオフロード）** で高速実行するための MIT オープンソース汎用エンジンです。

### 各種アプリ向けの共通エンジン構成
- **OpenAI Images / Video 互換 HTTP API サーバー**（`/v1/images/generations`, `/v1/videos/generations`, `/v1/engine/topology`, `/v1/engine/configure`）— Open WebUI・独自アプリ・別 PC からそのまま利用可能
- **ComfyUI カスタムノード**（`comfyui_kisn_visual_ep/`）— GPU 番号・プリセット（`auto / max_speed / balanced_vram / low_vram / custom`）・精度（`auto / fp16 / bf16`）を画面から選択可能（ローカル実行・リモート HTTP 接続の両対応）
- **自動認識＆ユーザー構成選択** — 起動時に PCI バス順で全 GPU・空き VRAM・ECC 異常を自動検出し、`sm_70` (V100) が含まれる場合は自動的にネイティブ FP16 Tensor Core＋融合 CUTLASS `EFFICIENT_ATTENTION` へ切り替え

### 実機 動画生成実証：`Wan 2.2` 27B MoE を **`6× Tesla V100 16GB` のみ**（RTX 3090 ゼロ・`31–37°C` 静音）で実行

![6x V100 16GB のみで生成した Wan 2.2 27B 実動画フレーム](samples/keyframe_start_f000.png)

*Orchestra の `6× V100 16GB`（`PCI 0,1,2,3,6,7`, `96 GiB VRAM`, **DiT CPU オフロード完全ゼロ**, RTX 3090 `PCI 4,8` は `0% / 29–32°C` の完全停止状態）上の `:18500` HTTP API から実際に生成した MP4 動画：[MP4 動画 (`385 KB`, 832×480, 33f, 24 steps)](samples/shinkansen_v100x6_480p_33f.mp4) · [中間フレーム](samples/keyframe_middle_f016.png) · [終端フレーム](samples/keyframe_end_f032.png) · [生メトリクス JSON](samples/metrics_v100x6_480p_33f.json)*
- **実モデル**：`Wan-AI/Wan2.2-T2V-A14B-Diffusers`（High-Noise 14B + Low-Noise 14B の両エキスパートを純 FP16 で 6 枚の V100 へ各 `10.1–12.1 GiB` 完全常駐 + 融合 CUTLASS `EFFICIENT_ATTENTION` + 2-way ロックステップ CFG 並列）。
- **実測**：総時間 `491.47 秒`（`denoise 410.75 秒`, `VAE 22.27 秒`）、`NaN=0`、V100 温度 **`31–37°C`**。

### Orchestra 実機 8-GPU ベンチマーク結果（`PCI GPU 5 = 0 MiB`, Gate-1 全 4/4 PASS `cos = 1.000000`）

| モデル（純 FP16・ゼロオフロード） | 並列プラン | 実測 1 層レイテンシ | 推定生成時間 | 公開 RTX 5090 (32 GB + DRAM) 比較 | 生ログ |
|---|---|---:|---:|---:|---|
| **HunyuanImage-3.0** (80B MoE, 64 experts) | **EP=8** (`8 exp/GPU`) | **`62.39 ms`** | **8-step Distil: `15.97 秒`**<br/>**20-step CFG: `79.85 秒`** | 5090 4-bit 8-step (`30–56 秒`) を **純 FP16 で `1.9–3.5×` 上回る** / 20-step **`2.25×`** | [`hunyuan_8gpu.json`](benchmarks/bench_visual_ep_hunyuan_8gpu.json) |
| **Wan 2.2** (27B 動画 MoE, 720p/81f, 40s) | **CFG=2 × PP=4** (`CP=1`) | **`203.38 ms`** (3090, `1.86×`)<br/>`470.51 ms` (V100, `1.60×`) | **`400.3 秒` (6.7 分)**〜`926.1 秒` (15.4 分) | 5090 32GB+DRAM (`18–25 分`) 比 **`1.30×–3.00×`**（オフロード完全ゼロ） | [`wan22_3090.json`](benchmarks/bench_visual_ep_wan22_cfg2_3090.json) · [`wan22_v100.json`](benchmarks/bench_visual_ep_wan22_cfg2_v100.json) |
| **FLUX.1-dev** (12B DiT, 1024², 28s) | **CFG=2 × DP=4** | **`19.54 ms`** (`1.70×`) | **`10.4 秒`** (1 枚)<br/>**`約 3.8 秒/枚`** (4 並列バッチ) | 5090 32GB (`5.5–7.0 秒/枚`) 比 バッチ **`1.7×`** | [`flux_3090.json`](benchmarks/bench_visual_ep_flux_cfg2_3090.json) |

### 使い方
```bash
# GPU 自動認識 & 全プリセットのプレビュー
CUDA_DEVICE_ORDER=PCI_BUS_ID python3 -m kisn_visual_ep topology --model hunyuan_image_3_80b_moe

# 実機 FP16 ベンチマーク実行
CUDA_DEVICE_ORDER=PCI_BUS_ID python3 -m kisn_visual_ep bench --model hunyuan_image_3_80b_moe --preset auto

# 実モデル Wan 2.2 27B を 6× V100 のみで事前ロードして HTTP エンジン起動
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,6,7 \
  python3 -m kisn_visual_ep serve --host 0.0.0.0 --port 18500 --dtype fp16 \
  --checkpoint-dir /path/to/Wan2.2-T2V-A14B-Diffusers --preload
```
