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

## 3. ビルドと実行方法（ハードコードパス 0 件・モデル重み非同梱）

```bash
# 1. 全 7 共有ライブラリのクリーンビルド（sm_70 + sm_86 + AVX2/FMA/F16C）＋ Gate-0 検証
cd kimi-k31-v9-orchestra
./scripts/build_orchestra_v9.sh
# 単一アーキテクチャ指定の例:
# make -j8 CUDA_ARCH=sm_86 EXTRA_ARCH="" all

# 2. マルチ GPU Kimi-K3.1-Pro V9.2 HTTP サーバ起動（OpenAI 互換 :18460, Swap=0 B）
KIMI_STORE_DIR=/path/to/kimi-k31-v7-store \
KIMI_TOK_MODEL=/path/to/tiktoken.model \
KIMI_DSPARK_DIR=/path/to/kimi-k31-pro-dspark \
KIMI_V8MB_DIR=/path/to/kimi-k31-v8-candD-overlay \
./scripts/run_kimi_v9_orchestra.sh

# 3. 疎通・Swap=0 B 確認
./scripts/test_smoke.sh 18460
```

---

## 4. NVIDIA DGX Spark 複数台オンメモリ分散モード（Pipeline Parallel, 2〜16 台対応）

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
