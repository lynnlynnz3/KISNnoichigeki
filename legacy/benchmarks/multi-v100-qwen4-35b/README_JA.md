# 🇯🇵 複数 Tesla V100 ユーザー向け Qwen4-35B-A3B 爆速構築ガイド（16 GB / 32 GB・PCIe / OCuLink 対応）

**[English Version (`README.md`)](README.md)** | **[コア技術と外部技術の整理 (`CORE_TECHNOLOGY.md`)](../../docs/CORE_TECHNOLOGY.md)** | **[全ケーススタディ (`CASE_STUDIES_AND_BENCHMARKS.md`)](../../docs/CASE_STUDIES_AND_BENCHMARKS.md)**

研究室や中古サーバ・自宅ラボで **Tesla V100（16 GB / 32 GB, Volta `SM_70`）を複数枚お持ちの方向け** に、**Qwen4-35B-A3B** を「静音・PCIe Gen3 x4 / OCuLink 接続のまま」爆速で動かすための完全再現パッケージです。

> **実測ハイライト（静穏 V100-SXM2 16 GB のみ使用・35〜42℃・RTX 3090 等なし）**
> - **2× V100（16 GB）** 単発チャット：`MXFP4_MOE + MTP-Q8` → **`105.7 tok/s` avg（Code `110.2 tok/s`）**
> - **6× V100（16 GB = 2枚 × 3レプリカ並列）** 1ユーザー並列解説（`kisn-parallel-sot`）：**`272.4〜304.5 tok/s`**（5,043トークン＝約2.5万字が **16.8秒**！）
> - **7× V100（16 GB）** 大量同時バッチ（`C=128`）：**`747.6 tok/s`**（FP16 でも `688.2 tok/s`）

> **技術的な立ち位置（誠実な補足）**：
> 本パッケージで使う **Data Parallelism（複数レプリカ並列）** は AlpaServe / DistServe / vLLM・SGLang 等のクラウド定番手法、**Skeleton-of-Thought（SoT）** は Ning et al. (2023/ICLR 2024) の先行研究、推論カーネルは upstream [`llama.cpp`](https://github.com/ggml-org/llama.cpp) です。本ページの価値は、これらを **中古マルチ V100＋ハイブリッド DeltaNet MoE（Qwen4）** へ適用した際に実際に踏む **4つの現場ボトルネック** をすべてプロファイルで潰し、コピペで動く構成にまとめた点にあります。

---

## 1. なぜ今あらためて「中古 V100 複数枚」が強いのか？

- **圧倒的な HBM2 メモリ帯域**：2017 年製の V100 でも **1枚あたり `900 GB/s` の HBM2** を持ちます（2枚で `1,800 GB/s`、6枚で `5,400 GB/s`）。これは最新のデスクトップ UMA 機（LPDDR5X `273 GB/s`）の **6.6〜20倍** のメモリ帯域です。
- **Volta Tensor Core 融合 MoE カーネルが現役で効く**：upstream `llama.cpp` を `-DCMAKE_CUDA_ARCHITECTURES=70` でビルドすると、`mmf.cu`（Volta Tensor Core `volta_mma`）と `fattn-mma-f16`（FlashAttention）が有効になり、**CUDA Graph がフル稼働（`graph reallocs = 0`）** します。
- **`MXFP4_MOE` 化で 1レプリカが `23.0 GiB` に収まる**：FP16 だと 77.5 GiB（16 GB V100 が 5〜7枚必要）だった Qwen4-35B が、`MXFP4_MOE`（MoE 4bit、Attention/DeltaNet/Shared/Output はすべて `Q8_0` 保持）なら **GPU 重み約 `19.5 GiB`（MTP-Q8＋`-np 8` 込み実測 `23.0 GiB`）** まで縮みます。

---

## 2. 手持ちの V100 枚数別：おすすめ構成早見表

| お持ちの V100 構成 | おすすめ起動パターン（`REPLICA_GPU_GROUPS`） | 1レプリカの枚数・通信 | 単発 (`B=1`) 目安 | 1ユーザー並列 (`SoT`) 目安 |
|---|---|---|---:|---:|
| **16 GB × 2枚** | `"0,1"`（1レプリカ） | 2枚（PCIe 1ホップ） | **105.7 tok/s**（実測） | ~130–145 tok/s |
| **16 GB × 4枚** | `"0,1;2,3"`（2レプリカ） | 2枚 × 2 | **105.7 tok/s**（実測） | 約 190–220 tok/s |
| **16 GB × 6枚** | **`"0,1;2,3;5,7"`（3レプリカ）** | 2枚 × 3 | **100.7–105.7 tok/s**（実測） | **272.4–304.5 tok/s**（実測） |
| **16 GB × 7枚（バッチ重視）** | 単一サーバ `-np 128`（MTP OFF） | 7枚（大量同時処理） | 82.8 tok/s（AR 実測） | `C=128`: **747.6 tok/s**（実測） |
| **32 GB × 2枚** | `"0;1"`（2レプリカ） | **1枚完結（ホップ 0回！）** | 約 115–135 tok/s 圏内 | 約 220–270 tok/s 圏内 |
| **32 GB × 4枚** | **`"0;1;2;3"`（4レプリカ）** | **1枚完結 × 4（ホップ 0回！）** | 約 115–135 tok/s 圏内 | 約 420–550 tok/s 圏内 |

※ **16 GB V100 × 6枚での実測リソース**：各 GPU VRAM `10.9〜12.7 GiB / 16 GiB`（空き 3.3〜5.1 GiB）、温度 `35〜42℃`、ホスト RAM 実消費は **たった `6.8 GiB`**（次項の `mmap` 共有効果）。

---

## 2.5 実測ベンチマーク一覧（静穏 Tesla V100-SXM2 16 GB のみ・RTX 3090 未使用）

### A. FP16（7× V100）vs MXFP4_MOE（2× / 4× / 7× V100）単発・バッチ比較
（全構成 `temp=0`、`enable_thinking=False`、品質ゲート `17*23=391`・`water→水` 検証済み）

| 構成 | 使用 V100 枚数 | 品質 (`391`/`水`) | `B=1` 平均速度 | EN / Code / JP | `C=128` 合計速度 | 備考 |
|---|---:|:---:|---:|---|---:|---|
| FP16 Pure AR (`R855`/`R856`) | 7枚 | PASS | 59.4–61.4 tok/s | — | — | `16.3 ms/step`、PCIe 6ホップ |
| FP16 + MTP `n_max=3` (`R855`) | 7枚 | PASS | 77.21 tok/s | 80.3 / 79.9 / 71.4 | — | FP16 単発ベスト（`n=4`: 71.2 / `n=6`: 59.2） |
| FP16 `C=128` (`R852c`) | 7枚 | PASS | — | — | 688.2 tok/s | デコード単体 `704.3`（`-ctxcp 0 -cram 0` で 4.39×） |
| FP16 `B=128` 1-user Jacobi（`R856` 陰性対照） | 7枚 | — | **6.13–6.15 tok/s** | (`W=16`: 21.92) | — | 256 Expert 拡散で `170.5 ms/回`・受理 `1.06 tok/回` |
| **`MXFP4_MOE` Pure AR (`R857`)** | **2枚 (`0,1`)** | **PASS** | **90.67 tok/s** | 90.8 / 90.9 / 90.3 | — | PCIe 1ホップのみ（7枚 FP16 AR 比 **+48%**） |
| **🏆 `MXFP4_MOE` + MTP-Q8 `n=3` (`R857`)** | **2枚 (`0,1`)** | **PASS** | **105.70 tok/s** | **106.3 / 110.2 / 100.5** | — | **3.5倍少ない枚数で 7枚 FP16 MTP 比 +37%** |
| `MXFP4_MOE` + MTP-Q8 `n=3` (`R857`) | 4枚 (`0,1,2,3`) | PASS | 100.66 tok/s | 101.2 / 104.3 / 96.5 | — | ホップ増で 2枚よりわずかに低下 |
| `MXFP4_MOE` Pure AR / MTP-Q8 (`R857`) | 7枚 | PASS | 82.81 / 101.49 tok/s | 100.6 / 105.9 / 98.0 | — | 単発は 2枚構成が最速 |
| **🏆 `MXFP4_MOE` `C=128` (`R857`)** | **7枚** | **PASS** | — | — | **747.6 tok/s** | `16,384 tok` / `21.92 s`（FP16 比 **+8.6%**） |

### B. 1ユーザー並列解説（`kisn-parallel-sot`）：1プロセス（7枚 FP16）vs 3レプリカ並列（6枚 MXFP4）

| タスク | 実行構成 | 生成トークン | 壁時計時間（計画込み） | **1ユーザー実効速度** | 並列フェーズ速度 | 品質・負荷分散 |
|---|---|---:|---:|---:|---:|---|
| 日本語 1K 解説（6〜7並列） | 1プロセス 7× V100 FP16 (`-np 8/32`, MTP) | 1,534–1,545 tok | 12.37–12.41 s | 124.0–124.8 tok/s | 142.4–146.5 tok/s | 文末切れ `0` |
| 英語 1K 解説（6並列・SSE） | 1プロセス 7× V100 FP16 (`-np 8`, MTP) | 1,278 tok | 9.03 s（TTFT 0.86 s） | 141.55 tok/s | ~156 tok/s | `direct` ゲート `391` PASS |
| 長文 JP/EN 4K（16並列 Tree-SoT） | 1プロセス 7× V100 FP16 (`-np 32`, MTP) | 5,463–5,810 tok | 39.90–44.16 s（plan 2.2–2.6s） | 131.6–136.9 tok/s | 140.0–144.9 tok/s | 1プロセス内 MTP 直列ドラフトで `~145` 頭打ち |
| **🏆 `B=1` 単発コード (`v2.3`)** | **3レプリカ `2× V100` MXFP4+MTP-Q8** | **384 tok** | **3.81 s** | **100.73 tok/s** | — | `gate='391'` PASS |
| **🏆 日本語 1K 解説（6並列・`v2.3`）** | **3レプリカ `2× V100` MXFP4+MTP-Q8** | **1,516 tok** | **5.57 s**（plan 1.06 s） | **272.37 tok/s** | **336.55 tok/s** | 旧1プロセス比 **2.20倍** |
| **🏆 英語 1K 解説（6並列・`v2.3`）** | **3レプリカ `2× V100` MXFP4+MTP-Q8** | **1,527 tok** | **5.02 s**（plan 0.63 s） | **304.46 tok/s** | **348.42 tok/s** | **1ユーザー壁時計 300 tok/s 突破！** |
| **🏆 英語 4K 設計書（16並列・`v2.3`）** | **3レプリカ `2× V100` MXFP4+MTP-Q8** | **5,043 tok**（約2.5万字） | **16.81 s**（plan 1.30 s） | **300.04 tok/s** | **325.21 tok/s** | 自然EOS **`15/16`**・LB分散 `13/12/12`・エラー `0` |

---

## 3. マルチ V100 ユーザーが必ず踏む 4 つの落とし穴と対策

1. **【最重要】DeltaNet ハイブリッド層のチェックポイントスラッシング（4.39倍の速度差！）**
   - Qwen4-35B は 41層中 31層が線形状態更新層（Gated DeltaNet）です。`llama-server` の既定値（`--ctx-checkpoints 32 --cache-ram 8192`）のままだと、大量の D2H コピー（実測 19.1 GB）が発生して激重になります。
   - **対策（必須フラグ）**：必ず **`-ctxcp 0 -cram 0 --no-cache-idle-slots -bs`** を付けてください（本パッケージの起動スクリプトには組み込み済み）。
2. **「全枚数を1つに繋ぐ」より「収まる最小枚数 × 複数レプリカ」の方が圧倒的に速い**
   - PCIe Gen3 x4 や OCuLink 環境で 7枚を 1つの `-sm layer` パイプラインに繋ぐと、1トークンごとに 6回 PCIe 転送が走ります。同じ `MXFP4_MOE` でも **7枚 (`101.5 tok/s`) より 2枚 (`105.7 tok/s`) の方が単発でも速い** ことが実測で出ています。
   - さらに `llama-server` 1プロセス内では `draft-mtp` がスロットごとに直列動作して `~145 tok/s` で頭打ちになりますが、**独立 3レプリカ** に分けることで **3倍の壁突破（`304.5 tok/s`）** が起きます。
3. **3レプリカ立ててもホスト RAM を3倍食わないコツ（`mmap` 共有）**
   - `Qwen4-35B-A3B-MXFP4_MOE.gguf`（40 GiB）のうち約 `20.7 GiB` は CPU 側で参照する PLE 3-gram テーブルです。
   - `-lm none` を**付けず**に既定の `mmap`（＋ GPU 側だけ先行ロードする `-lzm off`）で起動すると、Linux の読み取り専用ページキャッシュ上で **3レプリカ全員が同じ `20.7 GiB` を1つだけ共有** するため、ホスト RAM 消費が激減します。
4. **他 GPU（RTX 3090 等）混在環境での静音運用**
   - `export CUDA_DEVICE_ORDER=PCI_BUS_ID` を必ず指定し、`REPLICA_GPU_GROUPS` に V100 の PCI Bus 順番号だけを指定してください（`nvidia-smi` の番号と完全一致させ、爆音 GPU や不調スロットを確実に回避できます）。

---

## 4. そのまま動く 4 ステップ構築手順

### Step 1：Volta `SM_70` 専用ビルド（`llama-server` & `llama-quantize`）
```bash
WORKDIR=$PWD/v100-qwen4-work bash build_v100_sm70.sh
```

### Step 2：`MXFP4_MOE`（本体）と `Q8_0`（MTP ドラフト）へ量子化
`Qwen4-35B-A3B-F16.gguf` と `mtp-Qwen4-35B-A3B-F16.gguf` を用意し、以下を実行します（CPU 実行・約 1.5 分）：
```bash
BIN_DIR=$PWD/v100-qwen4-work/build-sm70/bin
LD_LIBRARY_PATH=$BIN_DIR $BIN_DIR/llama-quantize \
  /path/to/Qwen4-35B-A3B-F16.gguf \
  /path/to/Qwen4-35B-A3B-MXFP4_MOE.gguf MXFP4_MOE $(nproc)

LD_LIBRARY_PATH=$BIN_DIR $BIN_DIR/llama-quantize \
  /path/to/mtp-Qwen4-35B-A3B-F16.gguf \
  /path/to/mtp-Qwen4-35B-A3B-Q8_0.gguf Q8_0 $(nproc)
```

### Step 3：マルチレプリカ Data-Parallel クラスタ起動（`:18325`）
```bash
# 例1：16 GB V100 x 6 枚（3レプリカ構成）
MODEL=/path/to/Qwen4-35B-A3B-MXFP4_MOE.gguf \
MTP_MODEL=/path/to/mtp-Qwen4-35B-A3B-Q8_0.gguf \
BIN_DIR=$PWD/v100-qwen4-work/build-sm70/bin \
REPLICA_GPU_GROUPS="0,1;2,3;5,7" \
LB_PORT=18325 \
  bash serve_v100_3replica_dp.sh

# 例2：32 GB V100 x 4 枚（PCIe ホップ 0 回の 4レプリカ構成）
# REPLICA_GPU_GROUPS="0;1;2;3" bash serve_v100_3replica_dp.sh
```

### Step 4：ヘルス確認 ＆ ベンチマーク実行
```bash
# 全レプリカの稼働と分散状況を確認
curl -s http://127.0.0.1:18325/kisn/dp_status

# 品質ゲート（391 / 水）＋ B=1 単発 ＋ 16並列バッチ実測
python3 run_v100_bench.py --base-url http://127.0.0.1:18325 --concurrency 16
```

### （任意）1ユーザーで `272〜304 tok/s` の並列解説（`kisn-parallel-sot`）を使う
1. [`patches/multimodel/kisn_multimodel_router.py`](../../patches/multimodel/kisn_multimodel_router.py) の設定 JSON の上流に `http://127.0.0.1:18325` を登録して `:18306` で起動します。
2. Open WebUI（`:8097`）またはスマホ対応ライブモニタ [`scripts/kisn_visualizer.py`](../../scripts/kisn_visualizer.py)（`:8098`）からモデル **`kisn-parallel-sot`** を選んで質問すると、回答の長さに応じて **短文は即答 (`K=1`, `105 tok/s`)、中文は 6並列 (`272–304 tok/s`)、長文は 16並列 2段階層 Tree-SoT (`300 tok/s`)** へ自動切替されます。

---

## パッケージ同梱ファイル一覧
- [`build_v100_sm70.sh`](build_v100_sm70.sh) — Volta `SM_70` ネイティブ `llama.cpp` ビルドスクリプト
- [`serve_v100_3replica_dp.sh`](serve_v100_3replica_dp.sh) — 16 GB / 32 GB 両対応マルチレプリカ起動＋Least-Inflight ロードバランサ
- [`run_v100_bench.py`](run_v100_bench.py) — 品質ゲート付き `B=1` ＆ バッチ計測クライアント
- [`../../patches/multimodel/kisn_dp_load_balancer.py`](../../patches/multimodel/kisn_dp_load_balancer.py) — 依存ゼロ Python 最小同時負荷バランサ（SSE 透過対応）
- [`../../patches/multimodel/kisn_multimodel_router.py`](../../patches/multimodel/kisn_multimodel_router.py) — 長さ自動切替 3段階 Tree-SoT（`kisn-parallel-sot`）実装
