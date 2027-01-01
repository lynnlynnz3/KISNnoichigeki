# KISNnoichigeki V9.2 — Orchestra マルチ GPU 版 `Kimi-K3.1-Pro`（`2.78T` MoE）

[🇺🇸 English](README.md) · [⬆️ リポジトリトップ](../README_JA.md) · 📊 **[生ベンチマーク JSON（3090 コプロセッサ 8 問）](benchmarks/kimi_v9_3090_coproc_8prompt.json)**

異種混合 **12 GPU Orchestra サーバ（`10× Tesla V100-SXM2-16GB` ＋ `2× RTX 3090-24GB` = `208 GiB` VRAM, ホスト DDR4 `128 GB`, `Swap = 0 B`）** で、**`Kimi-K3.1-Pro`（総パラメータ `2.78T`：`92` MoE 層 × `896` エキスパート = `82,432` 体、`2.7227T` MoE ＋ `~57B` Spine）** を稼働させる MIT オープンソースの CUDA（`sm_70`＋`sm_86` デュアル fatbin・`AVX2/FMA/F16C`）＋ C++17 推論エンジンです。

1. **2× RTX 3090 NVLink Spine TP2（`36.05 GiB` VRAM, `V7 Turbo = 13`）**：全 93 層の Spine を常駐（`calibrated_v8`: NVFP4＋INT8＋MXFP8＋BF16、DSA Fast MLA、Coalesced INT8、3-Stream OOO）。
2. **10× Tesla V100 専用 MoE（`138.89 GiB` VRAM, `16,043 / 82,432` Hot Expert = `19.5%`）**：`H64-SQ2` ＋ `V8MB` Candidate-D Mixed-Bit ホットオーバーレイ（上位 `1,024` ニューロン 4-bit ＋ 下位 `1,136` ニューロン 2-bit を既存の `9,295,872 B/exp` 枠へ追加 VRAM 0 B で収容＝**`2.251 bpw`**）、2D `(layer, expert) -> gpu` LUT、FP16 活性化 DMA、`Async Hit||Miss` オーバーラップ（`KIMI_V69_ASYNC_HIT_MISS=1`）、V100 GPU 5 `DSpark` INT8 投機融合を搭載。
3. **異種混合 2× RTX 3090 `STATE-2` Full-SQ4 コプロセッサ ＋ 確率閾値ゼロ `PM6_Sim` オートマトン**：
   - 末尾ユニタリ相似位相変調プローブ（`L84–L92`, `Sub1536_PM6_35`, 確率閾値 0 個、追加 RAM `0 GiB`、`temperature > 0` でも決定論的 `argmax` 対 `argmax` 比較）。
   - 発火時のみ 2× RTX 3090 側の `STATE-2` コプロセッサ（L1 GDDR6X `240` 体 ＋ **ホスト DDR4 Full-SQ4 L2 `5,400` スロット = `88.25 GiB`**）でビット厳密 `Full-SQ4`（`4.250 bpw`）補正を実行し、**V100 側の高速キャッシュを 1 スロットも退避しません（`V100_evictions = 0`）**。
   - **V9.2 カーネル最適化**：
     - **AVX2 1 サイクル `vpshufb` ビットインタリーブ（`pack_sq2_and_fine_to_full_sq4`）**：全 `65,536` 通りの `(sq2, fine)` バイト対で **誤差 0 ビット（Gate-0 完全一致）**・スカラー比 **`10.35×` 高速化**（`35.84 ms → 3.46 ms` / 128 MiB, Threadripper PRO 3945WX）。
     - **Full-SQ4 L2 常時キャッシュ修正**：`full_sq4_mode != 0` の専用コプロセッサ側で NVMe からパックした Full-SQ4 エキスパートを必ず DDR4 L2 へ登録。
     - **高速 Prefill コールド上限（`--prefill-cold-cap --prefill-max-cold-experts 2`）** および **`KIMI_V69_ASYNC_HIT_MISS=1`** を既定有効化。

---

## 1. 実測圧縮率と DGX Spark オンメモリ必要台数（`2.78T` Kimi-K3.1-Pro）

Orchestra 実機ストア（`92` MoE 層 × `896` 体 × `3 × 3,072 × 3,584` ＝ **`2.7227T` MoE パラメータ**）の実測サイズです：

| 階層・表現形式 | 実測容量 | 実効ビット幅 | 元 `NVFP4` (`1,495 GiB`) 比 | `BF16` (`~5.18 TiB`) 比 |
|---|---:|---:|---:|---:|
| 元モデル `BF16`（参考換算） | `~5,176 GiB` | `16.000 bpw` | `3.46×` | `1.00×` |
| 元モデル `nvidia/Kimi-K3.1-Pro-NVFP4`（96 shard） | **`1,494.89 GiB`** | `~4.5 bpw` | `1.00×` | `-71.1%` |
| **Orchestra Base `H64-SQ2` / `V8MB`**（全 92 層） | **`713.65 GiB`** (+ Spine `36.05 GiB`) | **`2.251 bpw`** | **`-52.3%`（約 1/2）** | **`-86.2%`（約 1/7）** |
| **Orchestra 常駐 Hot VRAM（`10× V100`）** | **`138.89 GiB`** (`16,043 / 82,432` = `19.5%`) | `2.251 bpw` (`V8MB` Q4+Q2) | `-90.7%` | `-97.3%` |
| オンデマンド `H64-SQ4` 差分残差（全 92 層） | `633.94 GiB`（`SQ2+Fine = 1,347.59 GiB`） | `4.250 bpw`（完全復元） | `-9.9%` | `-74.0%` |
| *(参考試算)* DS41 同一の純 `TIEQ1` (`1.531 bpw`)＋`EB64` | **`485.3〜497.3 GiB`** (+ Spine `36.05 GiB`) | **`1.531〜1.569 bpw`** | **`-66.7%`（約 1/3）** | **`-90.4%`（約 1/10）** |

**DGX Spark（128 GB UMA・`Swap = 0 B` 安全モデル容量 `~97 GiB/台`）での 100% オンメモリ必要台数**：
- 現行 `H64-SQ2 / V8MB`（Base＋Spine `749.7 GiB`）：**8 台**（Full-SQ4 残差は各機 NVMe に配置して選択的補正）
- 純 `TIEQ1 + EB64` 再圧縮時（`521〜533 GiB`）：**6 台**
- 元モデル `NVFP4` 無圧縮（`1,494.9 GiB`）：**16 台**（BF16 は **54 台**）

---

## 2. Gate-0 / Gate-1 検証結果（Orchestra `10× V100 + 2× RTX 3090`, CUDA 12.8.93）

- **クリーンビルド（`-Wall -Wextra -Werror`）**：全 7 共有ライブラリを約 25 秒・**警告 0 件**でビルド確認。
- **Gate-0 AVX2 網羅検証**：全 `65,536 / 65,536` バイト対で **ビット差分 0**（`scalar = 35.84 ms` vs `avx2 = 3.46 ms` = **`10.35×` 高速化**）。
- **Gate-1 GPU 整合検証（`test_gate1a_v9.py`）**：
  - `Strict Full-SQ4 L01 / L70`：**`bit_diffs = 0`**
  - `Partial Full-SQ4 [1..45]`：**`L01_vs_FullSQ4 = 0, L70_vs_V8MB = 0`**
  - `PM6_Sim プローブ後復元`：**`bit_diffs = 0`**
  - `V8MB キャッシュ非破壊性`：**`bit_diffs = 0`**
  - `RTX 3090 STATE-2 コプロセッサ`：`v100_vs_3090_cos = 1.000000`（単層）、`0.999465`（`L46 K=8`, V100 暖機比 `3.09×〜3.43×` 高速）、`V100_evictions = 0`。

---

## 3. Step 0: 公式 `nvidia/Kimi-K3.1-Pro-NVFP4` `safetensors` → V9.2 ストア & `DSpark` 量子化変換手順

`Kimi-K3.1-Pro` は GGUF 変換不要で、公式 `safetensors` から直接変換します。C++17 OpenMP パッカー（[`src/kimi_v7_pack_converter.cpp`](src/kimi_v7_pack_converter.cpp)）と 96 シャード逐次ストリーミング変換スクリプト（[`scripts/kimi_v7_stream_convert_96shards.py`](scripts/kimi_v7_stream_convert_96shards.py)）を**ハードコードパス 0 件・外部 Python 依存ゼロ（標準ライブラリ＋`curl` のみ）**で本フォルダに同梱しています。

### 必要な公式チェックポイント
1. **2.78T 本体（`safetensors` 全 96 シャード・合計 `1,494.89 GiB`）**：[`nvidia/Kimi-K3.1-Pro-NVFP4`](https://huggingface.co/nvidia/Kimi-K3.1-Pro-NVFP4)（`tiktoken.model`・`config.json`・`model.safetensors.index.json` を同梱）。
2. **公式 5 層 `DSpark` ドラフタ（`2.5B` BF16・約 `4.96 GB`）**：[`Inferact/Kimi-K3.1-Pro-DSpark`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) — `model.safetensors` と `config.json` をそのまま読み込み、起動時に GPU 常駐 `INT8-g128` へ自動量子化します（オフライン変換不要）。

### 3.1 ライブラリ＋`kimi_v7_pack_converter` のビルド
```bash
cd kimi-k31-v9-orchestra
./scripts/build_orchestra_v9.sh
# コンバータ単体のみビルドする場合（x86_64 / ARM64 Linux・CPU OpenMP のみ・GPU 不要）:
# make -j8 build/kimi_v7_pack_converter
```

### 3.2 Tokenizer と公式 `DSpark` ドラフタの取得（約 `5 GB`）
```bash
# 1) Tokenizer（tiktoken.model ほか）を nvidia/Kimi-K3.1-Pro-NVFP4 から取得:
hf download nvidia/Kimi-K3.1-Pro-NVFP4 \
  tiktoken.model config.json tokenizer_config.json model.safetensors.index.json \
  --local-dir /path/to/kimi-k31-pro-tok

# 2) 公式 DSpark ドラフタ（model.safetensors のまま使用・変換不要）:
hf download Inferact/Kimi-K3.1-Pro-DSpark \
  --local-dir /path/to/kimi-k31-pro-dspark
```

### 3.3 公式 96 シャード `NVFP4` → `KIMI_STORE_DIR` 一括ストリーミング変換（出力計約 `1.42 TiB`）

`kimi_v7_stream_convert_96shards.py` は **1 シャード（約 `16.2 GiB`）ずつ逐次処理**します。各シャード前に空きディスク安全下限（`--min-free-gb`, 既定 `150 GiB`）を確認し、無劣化 `spine/*.safetensors`（約 `67.6 GiB`, SHA256 検証済）を抽出、続いて `build/kimi_v7_pack_converter` で `moe/layer_{01..92}_h64sq2.bin`（`713.65 GiB`, `KISNV7S2`）＋ `moe/layer_{01..92}_h64sq4_fine.bin`（`633.94 GiB`, `KISNV7R2`）を生成し、層内 SiTU-GLU MoE 出力コサイン検証（`Hybrid Top-256 >= 0.90`, `W1 SQ4 >= 0.990`）と `checkpoint.json` の fsync 後に一時生シャードを自動削除します（`3 TiB` 不要、**約 `1.65 TiB` の空き NVMe** で完走・途中再開可能）。

```bash
# 任意: ダウンロード前に全 96 シャードの容量推移を事前シミュレーション
python3 ./scripts/kimi_v7_stream_convert_96shards.py \
  --out-root /path/to/kimi-k31-v7-store \
  --dry-run

# 方法 A: Hugging Face から 1 シャードずつ逐次ダウンロード→変換→検証→一時削除（中断再開対応）
python3 ./scripts/kimi_v7_stream_convert_96shards.py \
  --out-root /path/to/kimi-k31-v7-store \
  --threads 16

# 方法 B: ダウンロード済みローカル nvidia/Kimi-K3.1-Pro-NVFP4 ディレクトリからオフライン変換
# （--reuse-dir 内の元シャードは絶対に削除しません）
python3 ./scripts/kimi_v7_stream_convert_96shards.py \
  --out-root /path/to/kimi-k31-v7-store \
  --reuse-dir /path/to/hf-kimi-k31-pro-nvfp4 \
  --threads 16
```

### 生成されるストア構成とランタイム契約

| パス・ファイル | 容量 | フォーマット | 生成元 |
|---|---:|---|---|
| `KIMI_STORE_DIR/spine/global_spine.safetensors` ＋ `layer_{00..92}_spine.safetensors` | 約 `67.6 GiB` | 元 `safetensors` ビット無劣化抽出 *（起動時に `calibrated_v8`＝VRAM `36.05 GiB` へ自動量子化）* | `kimi_v7_stream_convert_96shards.py` |
| `KIMI_STORE_DIR/moe/layer_{01..92}_h64sq2.bin` | **`713.65 GiB`** | `KISNV7S2` Base 2-bit `H64-SQ2`（`9,295,872 B/exp`, `2.251 bpw`） | `kimi_v7_pack_converter` |
| `KIMI_STORE_DIR/moe/layer_{01..92}_h64sq4_fine.bin` | **`633.94 GiB`** | `KISNV7R2` Nested 2-bit 残差（`8,257,536 B/exp`, 合算 `4.250 bpw` `Full-SQ4`） | `kimi_v7_pack_converter` |
| `KIMI_TOK_MODEL`（`tiktoken.model`） | `2.7 MiB` | 公式 Kimi-K3 Tokenizer | `nvidia/Kimi-K3.1-Pro-NVFP4` |
| `KIMI_DSPARK_DIR`（`model.safetensors` ＋ `config.json`） | 約 `4.96 GiB` | 公式 BF16 `DSpark` *（起動時に GPU `INT8-g128` へ自動常駐）* | `Inferact/Kimi-K3.1-Pro-DSpark` |
| *(任意)* `KIMI_V8MB_DIR`（`layer_{01..92}_v8mb.bin`） | 約 `57.3 GiB` | `V8M1` Candidate-D Mixed-Bit ホットオーバーレイ *（未指定でも純 `H64-SQ2`＋`Full-SQ4` で動作）* | 任意のホット層拡張 |

*（補足：`--include-vision` を付けると Vision Tower シャードも `spine/vision_*.safetensors` へ抽出されます。一部シャードのみで動作確認する場合は `--only-shards 94,1,2,3` を指定できます。）*

---

## 4. ビルドと実行方法（ハードコードパス 0 件・モデル重み非同梱）

```bash
# 1. 全 7 共有ライブラリ＋kimi_v7_pack_converter のクリーンビルド（sm_70 + sm_86 + AVX2/FMA/F16C）＋ Gate-0 検証
cd kimi-k31-v9-orchestra
./scripts/build_orchestra_v9.sh
# 単一アーキテクチャ指定の例:
# make -j8 CUDA_ARCH=sm_86 EXTRA_ARCH="" all

# 2. マルチ GPU Kimi-K3.1-Pro V9.2 HTTP サーバ起動（OpenAI 互換 :18460, Swap=0 B）
#    （KIMI_V8MB_DIR は任意。省略時は KIMI_STORE_DIR の H64-SQ2 + Full-SQ4 でそのまま動作）
KIMI_STORE_DIR=/path/to/kimi-k31-v7-store \
KIMI_TOK_MODEL=/path/to/kimi-k31-pro-tok/tiktoken.model \
KIMI_DSPARK_DIR=/path/to/kimi-k31-pro-dspark \
./scripts/run_kimi_v9_orchestra.sh

# 3. 疎通・Swap=0 B 確認
./scripts/test_smoke.sh 18460
```

---

## 5. NVIDIA DGX Spark 複数台オンメモリ分散モード（Pipeline Parallel, 2〜16 台対応）

本フォルダの全 7 ライブラリは **ARM64 DGX Spark GB10（`sm_121a`, CUDA 13.0, 警告 0 件）** でもそのままクリーンビルドできます：

```bash
# DGX Spark GB10（ARM64 sm_121a）向けネイティブビルド
make -j8 CUDA_ARCH=sm_121a EXTRA_ARCH="" HOST_SIMD="" all
```

`Kimi-K3.1-Pro` は **全 93 層・`kAttnResBlockSize = 12`** のため、**DGX Spark 8 台（ConnectX-7 200GbE）** で分割すると **全ノード境界が `AttnRes` 12 層ブロック境界に厳密一致**（`[12, 12, 12, 12, 12, 12, 12, 9]` 層、`~80–97 GiB/台`、**100% オンメモリ・`Swap = 0 B`・通常経路 SSD I/O ゼロ**）し、さらに **Rank 7 が `L84–L92` を単独保持** するため `PM6_Sim` 末尾プローブもネットワーク往復ゼロでローカル完結します：

```bash
# 8 ノード AttnRes-12 パイプライン並列 Gate-1 検証（単一プロセス 93 層と 0.0e+00 完全一致）:
python3 ./scripts/test_pp_cluster_gate1.py

# 各 DGX Spark（RANK=0..7, ConnectX-7 200GbE）での起動例:
WORLD_SIZE=8 RANK=0 \
PEERS="10.0.0.1:19500,10.0.0.2:19500,10.0.0.3:19500,10.0.0.4:19500,10.0.0.5:19500,10.0.0.6:19500,10.0.0.7:19500,10.0.0.8:19500" \
KIMI_STORE_DIR=/path/to/kimi-k31-v7-store \
./scripts/run_kimi_pp_spark_cluster.sh
```

- **Gate-1 実機検証済み（`test_pp_cluster_gate1.py`）**：独立 8 プロセス（`L0..L92`, `TCP_NODELAY` `KPP1` バイナリ通信）で `prefill_diff = 0.0e+00`・`tree_diff = 0.0e+00`・`state2_diff = 0.0e+00`（`OP_STEP` / `OP_COMMIT` / `OP_ROLLBACK` / `OP_RESET` / `FLAG_FULL_SQ4` すべてビット完全一致、7 ホップ合計中央値 `1.49 ms`＝`212 us/hop`）。

> **ライセンス・精度契約**：MIT ライセンスの独自ソースおよびスクリプトのみを収録し、モデル重みは一切再配布しません。選択的 `PM6_Sim` オートマトン（`--corr-automaton`）は発火トークンに対してビット厳密な `Full-SQ4`（`4.250 bpw`）補正を V100 キャッシュ非破壊で適用します。
