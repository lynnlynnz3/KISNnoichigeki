# KISNnoichigeki V6 Install Kit — Model-Agnostic 2-bit Self-Drafter + Exact-MXFP4 Verifier

**日本語 / English** — 1 つのバイナリで **DeepSeek-V4.1 (552B)**・**LingSante-3.1-flash (560B)**・その他任意の 64 次元整合 MoE モデルを、**DGX Spark (GB10 UMA)** から **単一 RTX 3090 / 4090 / 5090 (24–32 GB PCIe)** まで、`64K〜256K（最大 1M）` コンテキスト・**`Swap = 0 B`** で動かすための自己完結インストールキットです。

---

## 1. 30 秒クイックスタート（GitHub ユーザー向け安全設計）

`kisn_v6_installer.py` は **勝手にコマンドを実行しません**。
お使いのマシン（GPU / VRAM / RAM / NVMe / CUDA / GCC）を自動診断し、**使用してよいリソースと希望条件**（自然文または CLI 指定、軽量ローカル LLM ガイド対応）から **レビュー可能なインストールスクリプト `install_kisn_v6.sh`** を生成します。

```bash
# 1) 対話ウィザードでリソース選択（軽量ローカル LLM があれば自動接続、無くても完全オフライン動作）
python3 kisn_v6_installer.py --interactive --emit-bundle --install-dir ./my-kisn-v6

# 例: ワンライナー自然文指定（RTX 3090 単体・GPU 9 のみ・RAM 76 GiB・256K・無劣化・静音）
python3 kisn_v6_installer.py \
  --request "LingSante 560B を GPU 9 だけ・RAM 76GB まで・256K・無劣化・夜間静音で入れたい" \
  --emit-bundle --install-dir ./my-kisn-v6

# 例: 自分の軽量ローカル LLM (Qwen3-4B / Qwen2.5-3B 等) を対話ガイドに使う
python3 kisn_v6_installer.py \
  --llm-url http://127.0.0.1:8080/v1 --llm-model qwen3-4b \
  --interactive --emit-bundle --install-dir ./my-kisn-v6

# 2) 生成された設計図とスクリプトを目視確認してから実行
cat ./my-kisn-v6/install_plan.json
cat ./my-kisn-v6/install_kisn_v6.sh
bash ./my-kisn-v6/install_kisn_v6.sh
```

> **安全設計の原則（LLM に生コマンドを撃たせない）**：
> 軽量ローカル LLM の役割は、ユーザーの要望を厳格な型付き JSON スキーマ（`selected_gpu_ids`, `max_ram_gib`, `target_ctx_tokens`, `kv_quant`, `verify_mode`, `max_gpu_temp_c`）へ翻訳するだけです。物理バリデータが VRAM 超過・`Swap > 0`・GCC/NVCC 不整合（例：GCC 15 → `-ccbin g++-13` 自動切替）を検証したうえで、検証済みテンプレートからスクリプトを出力します。

---

## 2. アーキテクチャ概要（初めて読む人向けの全体像）

```mermaid
flowchart LR
    P["User Prompt (64K-256K+ ctx)"] --> S["Single Process Spine (VRAM ~5-7 GiB)"]
    S --> D["Step A: H64-VQ 2-bit Self-Drafter<br/>(CLOCK-LRU RAM Pool, 0 B SSD)"]
    D -->|"K Draft Tokens (Same Brain!)"| V["Step B: Parallel Batch-Union Verifier<br/>(2-Bank io_uring + Freq-Filtered Exact Cache)"]
    V -->|"M = -1: 100% Exact MXFP4"| L["Strict Lossless Output"]
    V -->|"M = 256: Top-256 Exact Residual"| H["Hybrid Fast Output (1/17-1/37 SSD)"]
    D -->|"M = 0: Pure Drafter"| U["Zero-SSD High-Speed Output"]
```

### モード選択ガイド（用途に合わせて 1 画面から選択）

| モード (`--mode`) | 想定シーン | 実測性能 (`Swap = 0 B`) |
|---|---|---|
| **`pure_h64vq`** *(既定・常用)* | **1 台完結で速く静かに常用**（日常チャット・コード・要約） | **1× GB10 (`1.5875 BPW` Full-RAM, `n_ctx=4096`): `22.12` dec / `16.44` Std-16 E2E / `22.68` pk tok/s**（Std-16 `16/16`, MoE SSD ゼロ, [生 JSON](results/v6_gb10_fullram_22tps_std16.json)）。`n_ctx=65536` `76G` LRU で実入力 **`4.5K / 18.3K / 36.7K / 61.2K` Needle `4/4 PASS`**（`48.91–83.55` prefill / `4.82–9.66` dec tok/s, `Swap=0 B`, [生 JSON](results/v6_gb10_kv_rollback_and_filled64k.json)） |
| **`hybrid_m256`** *(高効率・高精度)* | **NVMe 読込を 9 割削減しつつ E2E 高速化＆高精度維持**（活性上位 256 ニューロンを 4-bit Exact MXFP4 置換） | **`SM_121a` TC=1: `3.64` gen / `2.70` E2E (`+22.2%` vs Exact AR, `17.9 GiB` = `-88.6%` NVMe)** · **FP32 TC=0: `4.70` gen / `3.49` E2E (`+63.8%` vs Exact AR, `14.2 GiB` = `-90.8%` NVMe)** |
| **`strict_lossless`** *(厳密検証)* | **元の 4-bit MXFP4 重みによる厳密 Top-1 検証**（`Exact-weight` + `Strict greedy`） | `SM_121a` TC=1 (Near-Exact, `cos=0.999105`): `3.25` gen (`4.94` pk) / `2.11` E2E · FP32 Scalar TC=0: `2.19` gen / `1.41` E2E（`2/3` 問で `182/182` bit-exact） |
| **`external_drafter`** *(2 台最速)* | **手元に Mac (MLX) 等のエッジ端末があり、DGX Spark の Authoritative 552B MXFP4 へ問い合わせる** | **Warm `35.4` agg (`36.5` avg / `40.4` pk) tok/s E2E**（`4/4` 正解、552B 検証最大 `236.9 tok/s`, 1GbE LAN OK, [生 JSON](results/v6_m1max_gb10_link_bench.json)） |
| **`metal_mac_drafter`** *(🆕 V6.1 64 GB Mac 552B E2E)* | **64 GB Apple Silicon 単体で 552B をネイティブ推論、または Authoritative GB10 と同一頭脳リンク** | **M1 Max 64 GB 全モデル 552B E2E：`5/5 PASS`・Warm `6.14` agg dec (`5.42` E2E, `jp 7.70`, `pk 8.78`)・起動 `4.6–7.2 s`**（[生 JSON](results/v61_metal_ds41_e2e_34g_bench.json)）。GB10 連携時は Warm `4.22` agg / `5.60` pk・`4/4` 0-wrinkle・検証ピーク **`267.4 tok/s`**（[生 JSON](results/v61_same_brain_mac_metal_gb10_link.json)） |

### V6 の 6 つの柱
1. **モデル非依存バイナリ（Model-Agnostic）**：`KISNH64V` バイナリヘッダから `n_experts, n_ff, n_embd, group_size, mode` を自動読取。再コンパイルなしで 552B DeepSeek と 560B LingSante の両方を同一バイナリで実行します。
2. **同一頭脳 2-bit 自己ドラフター（H64-VQ Self-Drafter）**：外部ドラフター（別モデル・別 PC・トークナイザ変換）不要。同じ 552B/560B の 2-bit Hadamard 回転 VQ 版がドラフトするため、厳密 Top-1 採択率が **`71〜98%`** に達します。
3. **2-Bank ダブルバッファ ＋ 頻度フィルタ付き Exact-MXFP4 ホットキャッシュ**：`io_uring`（非対応環境は 16 スレッド `pread` 自動切替）と GPU 演算を 2 バンク交互で完全オーバーラップ。さらにバッチ検証時（`T >= 4`）の低頻度末尾 Expert によるホットキャッシュ破壊（スラッシング）を頻度フィルタ（`tc>=16` は `ec>=3`, `tc>=4` は `ec>=2` のみ昇格）で防ぎます。
4. **Blackwell `SM_121a` ネイティブ FP4 Tensor Core (`kind::mxf8f6f4` PTX) 自動合流**：DGX Spark / ThinkStation PGX (`SM_121a`) 上では Exact-MXFP4 検証カーネルが自動で FP4 Tensor Core へ切り替わり、**単層 `T=16` 実測 `74.719 ms → 2.302 ms`（`32.45×` 高速化、`cos = 0.999105`）** を達成（RTX 3090 `SM_86` / V100 `SM_70` 等は自動でスカラー Exact 経路へフォールバック、`LLAMA_UNIT_GPU_TC_EXACT=0` でいつでも FP32 ビット一致モードへ切替可）。
5. **UMA（GB10）＆ 離散 PCIe（RTX 3090/4090/5090）＆ Apple Silicon Metal 対応**：`LLAMA_UNIT_GPU_DISCRETE=1` で `cudaHostRegisterMapped` ゼロコピー PCIe 参照、`unit_metal_v6_h64vq_lru.mm` で Apple Silicon ゼロコピー UMA に対応。
6. **超長文標準（`64K` 既定・`256K〜1M` 対応）**：MLA / ハイブリッド SSM 圧縮 KV を活かし、24 GB VRAM の RTX 3090 でも `128K〜256K` を `Swap = 0 B` で確保できます。

> *運用メモ: 著者の環境では ThinkStation PGX に外部ファンを使用しています。その他の環境での高効率な GPU 運用の熱的影響は未検証のため、環境次第で `--quiet` オプションをご利用ください。*

---

## 3. コンテキスト長と実測 KV キャッシュ消費量

| モデル | ネイティブ設計上限 | 実測 KV (`FP16`) | `64K` 時 | `256K` 時 | 推奨設定 (`Swap = 0 B`) |
|---|---:|---:|---:|---:|---|
| **DeepSeek-V4.1 (552B)** *(MLA+CSA)* | `1,048,576` (1M) | `45.0 MiB / 1K` | `2.81 GiB` | `11.25 GiB` | GB10 / 3090 とも `64K〜256K`（`q8_0` KV なら 3090 `512K`、GB10 `1M` まで物理可能） |
| **LingSante-3.1-flash (560B)** *(60/72 層 SSM)* | `262,144` (256K) | `13.5 MiB / 1K` | `0.84 GiB` | `3.38 GiB` | **GB10 / RTX 3090 ともネイティブ満額 `256K` 余裕** |
| **LingSante-3.1-air-VL (125B)** *(35/42 層 SSM)* | `131,072` (128K) | `7.9 MiB / 1K` | `0.49 GiB` | *(128K=0.98G)* | **ネイティブ満額 `128K` 余裕** |

---

## 4. 新人プログラマー向けファイル案内（読む順番）

| 順番 | ファイル | 責務（何をするファイルか） |
|---:|---|---|
| 1 | `kisn_v6_installer.py` | ハードウェア診断・リソース選択・軽量 LLM 対話・`install_kisn_v6.sh` 生成器 |
| 2 | `convert_h64vq_v6.py` | 任意の 8 KiB MXFP4 パックから `KISNH64V` 2-bit パックを生成（`--quiet` 静音モード付き） |
| 3 | `serve_h64vq_pack_v6.py` | （任意）別マシンの RAM/NVMe から 100GbE / LAN 経由で Expert をオンデマンド配信 |
| 4 | `unit_gpu_v6_h64vq_lru.cu` | V6 中核 CUDA エンジン（GB10 UMA / RTX 3090–5090 PCIe・2-Bank 転送・頻度フィルタ付き Exact キャッシュ） |
| 5 | `unit_metal_v6_h64vq_lru.mm` | V6.1 Apple Silicon Metal エンジン（単体自己検証＋`ggml-metal` 全モデル E2E `GGML_OP_UNIT_MOE` 統合・`F_NOCACHE` 8並列 NVMe CLOCK-LRU） |
| 6 | `extract_ds41_spine_gguf.py` | **🆕 V6.1** 44 分割 335 GiB GGUF から `5.70 GiB` の Spine 専用単一 GGUF と SHA-256 指紋付き Engram マニフェストを無劣化抽出 |
| 7 | `serve_engram_rows_v6.py` | **🆕 V6.1** GB10 側 SSD から 84 B/行の Engram テーブルを TCP 並列 `pread` 配信（常駐 RAM `< 15 MiB`・GPU 非使用） |
| 8 | `patch_v61_metal_e2e.py` | **🆕 V6.1** `ggml-metal`・`llama-graph.cpp`・`deepseek41.cpp` へ Metal E2E＋リモート Engram＋Spine 専用読込を冪等適用 |
| 9 | `kisn_v6_self_crossword.cpp` | 単一プロセス Self-Crossword / Strict Lossless 検証ドライバ（既定 `64K` ctx・全ラウンド保存・KV ロールバック自己検証付） |
| 10 | `plot_v6_ecosystem_comparison.py` | 実測 JSON のみから SVG / PNG グラフを描画（推測値・補間値ゼロ） |

---

## 5. 正しさの検証手順（速度計測の前に必ず実行）

```bash
# 1) CUDA 単体 bit-exact 退去・再読込テスト（diff=0.00e+00 かつ ev > 0 なら PASS）
LLAMA_UNIT_GPU_H64_VQ_DIR=/path/to/h64vq-pack ./test_v6_standalone 4

# 1b) Apple Silicon Metal 単体検証（DeepSeek 552B & LingSante 560B 両形状 + F_NOCACHE NVMe）
clang++ -std=c++17 -O3 -Wall -Wextra -DKISN_V6_METAL_STANDALONE_TEST \
  -framework Foundation -framework Metal \
  unit_metal_v6_h64vq_lru.mm -o ./test_v6_metal_lru && ./test_v6_metal_lru --json metal_bench.json

# 1c) V6.1 Apple Silicon 64 GB 全モデル 552B E2E 構築手順（DGX Spark + Mac）
#   [GB10 側] 5.70 GiB Spine 専用 GGUF 抽出 & Zero-RAM Engram 行サーバ起動（< 15 MiB RAM・GPU 非使用）
python3 extract_ds41_spine_gguf.py --src-dir /path/to/ds41-44shards --out-gguf ds41_spine_only.gguf --out-manifest ds41_engram_manifest.json
python3 serve_engram_rows_v6.py --manifest ds41_engram_manifest.json --host 0.0.0.0 --port 19897

#   [Mac 側] ggml-metal へ V6.1 パッチ適用 → ビルド → OpenAI 互換 llama-server 起動（4.6–7.2 s 起動！）
python3 patch_v61_metal_e2e.py --llama-src ./llama.cpp --metal-src ./unit_metal_v6_h64vq_lru.mm
cmake -S ./llama.cpp -B ./build-v61-metal -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build ./build-v61-metal --target llama-server -j
LLAMA_SPINE_ONLY_LAZY=1 LLAMA_UNIT_GPU=1 LLAMA_UNIT_GPU_PREFILL=1 LLAMA_UNIT_GPU_OVERLAP_SHEXP=0 \
  LLAMA_UNIT_GPU_H64_VQ_DIR=./h64vq-ds41 LLAMA_UNIT_GPU_H64_RAM_GB=34 \
  LLAMA_ENGRAM_DIRECT=1 LLAMA_ENGRAM_CACHE_MB=256 LLAMA_ENGRAM_REMOTE_HOST=<GB10_LAN_OR_TAILSCALE_IP>:19897 \
  ./build-v61-metal/bin/llama-server -m ./ds41_spine_only.gguf -c 4096 -ngl 99 --port 18409 --reasoning off --no-cache-prompt -np 1

#   ※ macOS Sequoia 運用注意 (Local Network Privacy):
#     SSH 経由で `nohup ... &` により切り離した未署名 `llama-server` は、親 SSH 終了後に macOS により
#     LAN ソケット権限が失効して `errno=65 (No route to host)` になる場合があります。
#     Mac ローカル端末 / `tmux` / `screen` 上で起動するか、`ssh -L 127.0.0.1:19897:127.0.0.1:19897` で
#     `LLAMA_ENGRAM_REMOTE_HOST=127.0.0.1:19897` を利用してください。

# 2) Swap=0 B & 温度ゲート確認
bash ./my-kisn-v6/self_test_v6.sh

# 3) KV ロールバック fail-closed 自己検証 + Cold-Start M=-1/M=256 回帰テスト
#    (CHECK_KV_ROLLBACK <n_adv> <draft_m>:<verifier_m> <prompt>)
echo -e "CHECK_KV_ROLLBACK\t16\t0:0\tCompute 17*23." | ./kisn_v6_self_crossword_ds41 -m /path/to/model.gguf -c 65536

# 4) Exact-weight / Hybrid / Pure 速度＆一致チェック（AR residual_m=-1 と SELF_CROSSWORD を比較）
python3 bench_v6_gb10_full.py --mode speedup --ctx 65536
```

### 用語ミニ辞典
- **H64-VQ**：64 次元 Hadamard 回転後に 4 次元ベクトル量子化（2.00-bit / 1.50-bit）を行い、GPU の L1 ルックアップテーブルから FP16 復号する手法。Tensor Core 非搭載の古い GPU（V100 等）でも高速動作します。
- **Self-Crossword**：別の小型モデルではなく「同じモデルの 2-bit 圧縮版」が K トークンを先読みし、元の 4-bit Exact MXFP4 重みで一括並列検証する仕組み。
- **Batch-Union Weight-Reuse**：複数トークン（または同一問題の複数推論経路）が同じ Expert を選んだとき、タイル単位（Gate/Up `kGuTileM=4`・Down `kDnTileM=8`）で重み読込と H64-VQ の FP16 LUT 復号結果そのものを複数トークン間で再利用する最適化。
- **2-Bank ダブルバッファ**：2 つの 128 MiB 領域を交互に使い、GPU がバンク A を計算している裏で NVMe (`io_uring`) がバンク B へ次の重みを先読みする並列化手法。
