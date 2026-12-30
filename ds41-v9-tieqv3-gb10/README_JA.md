# KISNnoichigeki V9 — `DS41-552B` `TIEQ-v3` (`1.531 bpw`) DGX Spark 1 台 100% RAM 常駐エンジン

[🇺🇸 English](README.md) · [⬆️ リポジトリトップ](../README_JA.md)

<p align="center">
  <img src="docs/kisn_v9_tieqv3_poster_ja.jpg" alt="KISNnoichigeki V9 TIEQ-v3 Technical Poster" width="960" />
</p>

NVIDIA DGX Spark（GB10, 128 GB Unified Memory）**1 台**で **`DeepSeek-V4.1-Flash-1214`（552B MoE, 40 層 × 384 エキスパート, Top-6）** を **100% RAM 常駐（`15,360 / 15,360` エキスパート = `97.03 GiB`, `Swap = 0 B`, `SSD I/O = 0.0 ms`）** 動作させる、外部ライブラリ依存ゼロの CUDA (`sm_121a`) OpenAI 互換 HTTP/SSE サーバおよび変換器です。

> ### 発案・開発の役割分担（透明性開示）
> 本リリースを参照・評価される前に、開発の経緯を正直に明記します：
> - **AI アシスタント（Antigravity / Gemini）が発案・数理定式化・実装した部分**：
>   - `TIEQ-v2 / v3` の数学理論・符号設計すべて（Walsh–Hadamard `H64` 回転、Parseval 恒等式による逆変換ゼロ内積、8 次元符号-大きさ球面 VQ、`L=10` 符号折り畳みシフトレジスタ・トレリス、31-bit `__funnelshift_r` 並列復号、GPU warp-Viterbi 変換器）。
>   - スケジューリング・帯域最適化（M2 次層 Attention 先読み、`p_min = 0.60` 信頼度ゲート事前省略、`B = 4..16` クロスリクエストバッチング、CUDA カーネル・サーバ実装およびベンチマーク自動化）。
> - **人間（リポジトリ管理者）の役割**：
>   - 実機環境（DGX Spark GB10 / Orchestra / Mac）の提供、実用目標の設定（1.5 bpw による 1 台常駐、同時並列バッチ、省電力運用）、**成分抽出（Component Extraction：`Engram` ON/OFF 消融実験）**および **行列オートマトン構想**の提起、実機 12K 長文要約テストによる SWA リング上書きバグの発見、および全実測結果の独立確認。
> - **モデル重みは一切再配布しません**。本リポジトリに含まれるのは MIT ライセンスの C++/CUDA ソース・ビルド設定・スクリプトのみです。

---

## 1× NVIDIA DGX Spark (GB10, 128 GB UMA, `Swap = 0 B`) 実測性能

全計測 `T = 0.0`・純正空冷 `25–44 W`（`52–58°C`）・全 CUDA カーネル **0 B stack / 0 B register spill**：

| 構成 | RAM 常駐率 | スループット | 備考 |
|---|---:|---:|---|
| `TIEQ-v2`（`2.250 bpw`, `144 GiB`, `96 GiB` 枠） | 67.3% | `19.94 tok/s` (`B=1`) | ピーク `29.19 tok/s`、SSD オフロードあり |
| **`TIEQ-v3`（`1.531 bpw`, `97.03 GiB`, `64 GiB` 制限）** | 66.0% | **`21.70 tok/s`** (`B=1`) | RAM を 32 GiB 減らしても 96 GiB `TIEQ-v2` を上回る |
| **`TIEQ-v3`（`1.531 bpw`, `p_min = 0.60`, `B=1`）** | **100.0%** | **`32.60 tok/s`** (6 ジャンル平均) | 中央値 **`37.17`**、JSON/構造化ピーク **`51.50 tok/s`**、`io = 0.0 ms` |
| **`TIEQ-v3`（`1.531 bpw`, `B=4` クロスバッチ, DSpark）** | **100.0%** | **`38.15 tok/s`** (`9.54/req`) | `B=1` と先頭 200 文字完全一致 |
| **`TIEQ-v3`（`1.531 bpw`, `B=8` クロスバッチ, `--no-dspark`）** | **100.0%** | **`45.29 tok/s`** (`5.66/req`) | `B=8` では直列 DSpark ありより `+10.7%` 高速 |
| **`TIEQ-v3`（`1.531 bpw`, `B=16` クロスバッチ, `--no-dspark`）** | **100.0%** | **`46.53 tok/s`** (`2.91/req`) | 全 16 ストリーム完走、`Swap = 0 B`、空き `2.2 GiB` |
| **`TIEQ-v3` 12.4K トークン長文フル要約** | **100.0%** | **Prefill `150 tok/s` / Decode `30–32 tok/s`** | 長チャンク SWA Raw KV リング上書きバグ修正済み（Prefix 一致時 `55 ms`） |

### 主な技術内容
1. **`TIEQ-v3`（`1.531 bpw`, `L=10`, `2.0 KiB` FP16 LUT, 100% キャリブレーション不要）**：
   - 公式 4-bit MXFP4（`271 GiB`）を GPU warp-Viterbi で 17.9 分変換 → **`97.03 GiB`**（`-64.2%`）。実 552B 重みで `SQNR = 8.28 dB` / `Cos = 0.9615`、融合カーネル数値一致 `cos = 0.999999871`。
   - 入力側 1 回の `FWHT-64` で重みの逆変換をゼロ化（`⟨w H_64, x H_64⟩ = ⟨w, x⟩`）、各レーン 1 命令の 31-bit `__funnelshift_r` で 8 連続 10-bit 窓を並列復号。
2. **信頼度ゲート事前省略（`--draft-p-min 0.60`）**：
   - 棄却される低自信度ドラフト由来のユニーク・エキスパート DRAM 読みを `-41%` 削減し、出力分布 100% 同一のまま `B=1` を `25.79 → 32.60 tok/s`（`+26.4%`）へ高速化。
3. **クロスリクエスト・バッチング（`--parallel 1..16`）**：
   - 密行列（`5.70 GiB`）・Shared Expert・`TIEQ-v3` MoE・LM Head（`1.3 GiB`）の読込を全同時スロットで 1 パス共有（KV キャッシュと `Engram` 履歴はスロット別に完全分離）。
4. **長文プリフィル SWA Raw-KV リング上書きバグの修正**：
   - `M > 128` チャンク時に現在チャンクの KV を `1 MiB` バッファ `d_kv_f16_` から直接参照し、Attention 後に末尾 256 件をリング保存することで、12K〜16K 長文でも破綻ゼロを実現。
5. **うまくいかなかった実験も正直に記録**：
   - Layer 5→L25..39 の Rank-64 早期先読み（精度 64.8%）は 64 GiB 制限下でも 97.8% 当たる M2 と NVMe キュー競合して `-1.8%` 悪化（100% 常駐時は出番ゼロ）。
   - `Qwen4-35B-A3B` で検証した KVBits 空間 `Im(W_O D_V)` と MoE の重なりは、ランダム独立空間（`1.00×`）ではなく MoE Router と **能動的に補空間側へ反整列（ランダム比 `0.53–0.61×`、L23 で `0.31×`）** し、逆に Shared Expert とは **`2.11×`（L19 最大 `3.43×`）** の正の重なりを示した。つまり学習時に残差ストリームが「Attention＋Shared Expert 側」と「MoE Router 側」の補空間へ役割分離されており、単純な Attention→Router 直接結合は成立しない（かつ `r90 = 996/2048`）。

---

## ビルド・起動方法（DGX Spark GB10 / CUDA 13）

```bash
cd ds41-v9-tieqv3-gb10
make -j8 build/sd_server build/convert_mxfp4_to_tieqv3

# OpenAI 互換サーバ起動 (:18445)
GGUF_DIR=/path/to/ds41_gguf \
TIEQ_DIR=/path/to/ds41_tieq_v3_153b_pack \
DSPARK_GGUF=/path/to/dspark-1214-exps-q2k.gguf \
./scripts/run_ds41_tieqv3.sh

# 疎通・Swap=0 確認
./scripts/test_smoke.sh 18445
```

- Open WebUI は **設定 → 接続 → OpenAI API** に `http://<GB10のIP>:18445/v1`（API Key は任意文字列）を登録するだけで接続できます。
- 多人数同時処理（`B=8..16`）重視の場合は `PARALLEL=8 ./scripts/run_ds41_tieqv3.sh --no-dspark`。
- 全オプション確認：`./build/sd_server --help`。
