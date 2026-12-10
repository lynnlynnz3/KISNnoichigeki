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
| **`external_drafter`** *(2 台最速)* | **手元に Mac (MLX) 等の別機があり最高速を出したい** | **Cold `13.4` (`19.9` pk) / Warm `36.5` (`40.4` pk) tok/s E2E**（552B 検証最大 `236.9 tok/s`, 1GbE LAN OK） |
| **`metal_mac_drafter`** *(外出先 Mac＋自宅 Spark)* | **外出先の 64 GB Mac で自己ドラフト＋自宅 GB10 で遠隔検算** | **M1 Max 64 GB 実測：552B 2-bit 全40層 `18.2 ms` (`54.8 tok/s` FFN / `160.1 GB/s`, 95%-hit NVMe `22.8 tok/s`), 560B `15.6 ms` (`64.3 tok/s` FFN)**（M1 Pro 16 GB でも `34.6 ms` / `28.9 tok/s` FFN）、**Tailscale 推奨**（Web 公開は Cloudflare Zero Trust 併用） |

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
| 5 | `unit_metal_v6_h64vq_lru.mm` | V6 Apple Silicon Metal エンジン（`MTLResourceStorageModeShared` ゼロコピー UMA・`KISNH64V` 完全互換） |
| 6 | `kisn_v6_self_crossword.cpp` | 単一プロセス Self-Crossword / Strict Lossless 検証ドライバ（既定 `64K` ctx・全ラウンド保存） |
| 7 | `plot_v6_speedup_charts.py` / `plot_v6_ecosystem_comparison.py` | 実測 JSON のみから SVG / PNG グラフを描画（推測値・補間値ゼロ） |

---

## 5. 正しさの検証手順（速度計測の前に必ず実行）

```bash
# 1) CUDA 単体 bit-exact 退去・再読込テスト（diff=0.00e+00 かつ ev > 0 なら PASS）
LLAMA_UNIT_GPU_H64_VQ_DIR=/path/to/h64vq-pack ./test_v6_standalone 4

# 1b) Apple Silicon Metal 単体検証（DeepSeek 552B & LingSante 560B 両形状 + F_NOCACHE NVMe）
clang++ -std=c++17 -O3 -Wall -Wextra -DKISN_V6_METAL_STANDALONE_TEST \
  -framework Foundation -framework Metal \
  unit_metal_v6_h64vq_lru.mm -o ./test_v6_metal_lru && ./test_v6_metal_lru --json metal_bench.json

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
