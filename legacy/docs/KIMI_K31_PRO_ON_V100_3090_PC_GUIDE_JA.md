# `Kimi-K3.1-Pro (2.78T)` を `V100×6 + RTX 3090×2` 単独 PC で動かす完全解説ガイド

← [日本語トップガイド (README_JA.md)](../README_JA.md) · [KTR4 アーキテクチャ完全図解](KTR4_ARCHITECTURE_JA.md) · [圧縮解説スライド (`.pptx`)](Kimi_K31_Pro_2.78T_Compression_Architecture_JA.pptx) · [Kimi 英語詳細](../kimi-k31-pro-gb10/README.md)

このドキュメントは、**データセンター専用の H100 クラスタや 100GbE / InfiniBand を使わず、中古ワークステーション級 GPU を積んだ単独マルチ GPU PC 1 台で、2.78 兆パラメータの超巨大 Sparse MoE モデル `Kimi-K3.1-Pro` を実用稼働させる方法** を、実機検証済みスペック・ハードウェア配線ルール・ビルド手順・チューニングの勘所・トラブル対処まで丸ごと解説した実践ガイドです。

> **ライセンスと重みについての注意**：本リポジトリには **MIT ライセンスの独自コード・ビルドスクリプト・監査用生ベンチマークログのみ** を収録しており、モデル重みは一切再配布していません。`Kimi-K3.1-Pro` 本体およびドラフターの重みは、各配布元ライセンス（`Kimi-K3.1-Pro` License / NVIDIA Open Model Agreement 等）に従って別途ご用意ください。

---

## 1. このスペックの PC で本当に 2.78T が動くのか？（実機スペック一覧）

`Kimi-K3.1-Pro` の総パラメータは **2.78 兆（93 層・92 MoE 層 × 896 エキスパート = 計 82,432 体）** です。
素の `BF16` なら約 **5.56 TB**、公式の `NVFP4`（4-bit）でも約 **1.4 TB** あり、通常は H100 80GB が 18〜70 枚以上必要になります。

しかし本リポジトリの **5 層非対称圧縮 ＋ 3 階層メモリ階層 ＋ C++ 93 層シングルループ** を使うと、次の **単独マルチ GPU PC 1 台（100GbE 不要）** で全 93 層を安定稼働できます。

### 実機検証済みマシン構成（Orchestra 実機）と兄弟構成

| 構成項目 | 実機検証済み構成（144 GiB 単独 PC） | 上位互換構成（176 GiB 単独 PC） |
|---|---|---|
| **GPU（Spine＋ドラフタ担当）** | **`2× RTX 3090 24GB`** (`sm_86`, 計 48 GiB GDDR6X, NVLink `NV4` 接続) | `2× RTX 3090 24GB` (`sm_86`, 計 48 GiB) |
| **GPU（Spine 末尾＋MoE EP 担当）** | **`6× Tesla V100 16GB`** (`sm_70`, 計 96 GiB HBM2) | `4× Tesla V100 32GB` または `8× Tesla V100 16GB` (`128 GiB HBM2`) |
| **合計 VRAM / 合計帯域** | **`144 GiB`** / 実効合計帯域 **`7.27 TB/s`** | **`176 GiB`** / `5.47–9.07 TB/s` |
| **ホスト DRAM（第 2 層キャッシュ）** | **`128 GB` DDR4**（SQ2 第 2 キャッシュ＋Full-SQ4＋OS Pagecache） | `256 GB〜1 TB`（`768 GB–1 TB` で全 2.78T SQ2 Zero-SSD 化可） |
| **ストレージ（第 3 層）** | **ローカル NVMe SSD 4TB × 2（RAID-0 / 7.3 TB）**<br/>実測並列読込 **`3.96–4.57 GiB/s`** | ローカル NVMe SSD RAID（空き 1.5 TB 以上推奨） |
| **外部ネットワーク** | **100GbE / InfiniBand 完全不要（単独機完結）** | **不要（単独機完結）** |
| **OS / ツールチェーン** | Ubuntu Linux + CUDA 12.4 (`nvcc`) + `g++-13` + Python 3.10+ | 同左（`sm_70;sm_86` 共通バイナリ） |
| **起動ランチャ** | [`run_kimi_ktr4_6xv100_16g_2x3090.sh`](../kimi-k31-pro-gb10/run_kimi_ktr4_6xv100_16g_2x3090.sh) | [`run_kimi_ktr4_4xv100_32g_2x3090.sh`](../kimi-k31-pro-gb10/run_kimi_ktr4_4xv100_32g_2x3090.sh) / [`8xv100`](../kimi-k31-pro-gb10/run_kimi_ktr4_8xv100_16g_2x3090.sh) |

---

## 2. どう収めているのか？ 8 枚の異種 GPU と 3 階層メモリの役割分担

この PC の強みは **「24GB の RTX 3090 が 2 枚」＋「広帯域 HBM2 の V100 が 6 枚」** という **非対称（ヘテロジニアス）構成** にあります。
均等にテンソル並列するのではなく、**モデルの構造（毎トークン必須の Spine vs 1.79% しか動かない MoE）に合わせて 8 枚へ最適配置** するのが最大のポイントです。

![3階層メモリ配置と10GbE疎結合クラスタ図解](kisnnoichigeki_memory_and_cluster_ja.jpg)

### GPU 0〜7 の実測メモリ配置マップ（`144 GiB` 実機ブートログ準拠）

```mermaid
flowchart TB
    subgraph S["Spine パイプライン（93/93 層完全常駐 = 41.66 GiB / C++ c_loop）"]
        direction LR
        G0["GPU 0: RTX 3090 24GB<br/>Spine L00..L30 (14.29 GiB)<br/>+ KDA/DSA KV 状態<br/>+ 余剰 7.88 GiB → MoE EP"]
        G1["GPU 1: RTX 3090 24GB (NV4 P2P)<br/>Spine L31..L61 (14.11 GiB)<br/>+ GPU GQA ドラフタ (15.4×)<br/>+ 余剰 8.28 GiB → MoE EP"]
        G2["GPU 2: Tesla V100 16GB<br/>Spine L62..L92 (13.26 GiB)<br/>+ INT8 LM Head<br/>(空き 1.69 GiB)"]
        G0 -->|"NVLink NV4 P2P DMA"| G1 -->|"高速転送"| G2
    end

    subgraph M["7-GPU Expert-Parallel MoE プール（合計 9,631 体 / 83.38 GiB VRAM 常駐）"]
        direction LR
        MP["GPU 0, 1 の余剰 + GPU 3, 4, 5, 6, 7 (V100 16GB × 5)<br/>重み配分 weights=[1, 1, 3, 3, 3, 3, 3] (auto)<br/>うち V8MB (4-bit 上位1,024 混載): 6,624 / 6,624 体 常駐 (追加 VRAM 0 B!)"]
    end

    subgraph D["第 2 層 Host DRAM (128 GB) + 第 2.5 層 Linux Pagecache (~34 GiB)"]
        DR["SQ2/V8MB 第 2 キャッシュ (5,500 体 = 48.8 GiB)<br/>Full-SQ4 ステージング (2,000 体 = 33.5 GiB)<br/>OS Pagecache 保持 (KIMI_V7_MOE_KEEP_PAGECACHE=1)"]
    end

    subgraph N["第 3 層 ローカル NVMe SSD RAID-0 (7.3 TB / 3.96–4.57 GiB/s)"]
        NV["全 82,432 体 H64-SQ2 (713.6 GiB) + Fine 4-bit パック<br/>(プリフィル・KTR4 危険トークンの上位未 4-bit 体のみ読込)"]
    end

    S <-->|"活性 x_lat [T, 3584] & Top-16 経路"| M
    M <-->|"コールド補完 / KTR4 昇格"| D
    D <-->|"キャッシュミス時のみ並列 pread"| N
```

### なぜ 2.78T が `125 GiB` VRAM へ収まるのか（3 つの圧縮技術）

![Kimi-K3.1-Pro (2.78T) エキスパート圧縮フォーマットの進化](kisnnoichigeki_kimi_v8mb_compression_ja.jpg)

1. **93 層 Spine の「保護付き」混合精度（`balanced = 41.66 GiB`）**
   - 毎トークン必ず通る Spine 全体のうち、精度への影響が極めて大きい `Layer 0` / `Layer 92` / `.q_a_proj.` / `.kv_a_proj*` / `.kv_b_proj.` / `.o_proj.` / MoE Router (`gate`) は **ネイティブ `MXFP8` (`6.30 GiB`)・`BF16` (`7.96 GiB`) で無劣化保護** し、残りの重みだけを `NVFP4-b16` (`18.93 GiB`)・`INT8-g128` (`8.47 GiB`) へ圧縮します。
2. **MoE 82,432 体の基盤 2-bit 圧縮 `H64-SQ2`（`8.865 MiB / 体`・全体 `713.6 GiB`）**
   - 各エキスパート（`3,072` ニューロン × 3 行列）に 64 要素ブロック高速 Hadamard 回転 (`FWHT-64`) を掛けて外れ値を平坦化し、4 値 Lloyd-Max + `fp16` 係数（`2.25 bpw`、厳密 **`9,295,872 B/体`**）へ圧縮。全 82,432 体でも 1 TB NVMe 1 枚に丸ごと収まります。
3. **追加 VRAM `0 B` の 4-bit 混載 `KISNV8MB` ＋ 選択的 `KTR4` Full-SQ4 復元**
   - 頻出ホット **`6,624 体`**（各層 72 体 × 92 層）は、2-bit SQ2 と **完全に同じ `8.865 MiB` スロット内（`9,293,056 B <= 9,295,872 B`, `static_assert` 保証）** に **上位 1,024 ニューロン = 4-bit / 中位 1,136 ニューロン = 活性校正 2-bit / 下位 912 ニューロン = 0-bit 枝刈り** で収容し、追加 VRAM ゼロで 4-bit 補強します。
   - さらに `<10 µs` の C++ 直積オートマトンが「マージンが狭い・コード構文・数字（`0-9`, `=`）」と判定した危険なトークンだけ、**ルータ重み上位 4 枠内の未 V8MB かつ高寄与（`>= 8%`）エキスパートのみ** を全 3,072 ニューロン 4-bit（Full-SQ4, `16.734 MiB/体`）で外科的再計算します。

---

## 3. ハードウェア配線・OS 事前準備の「絶対チェックリスト」

このクラスの異種マルチ GPU PC では、ソフトウェアを動かす前の **4 つのハードウェア鉄則** を守らないと即 OOM や速度低下が起きます。

### 鉄則 ①：`CUDA_VISIBLE_DEVICES` の先頭 2 枚に必ず `RTX 3090 24GB` を置く
- `CUDA_DEVICE_ORDER=PCI_BUS_ID` を使うと、PCI バス順に番号が振られるため V100 が GPU 0 に来ることがあります。
- **GPU 0 には Spine L00〜L30（`14.29 GiB`）＋ KDA/DSA KV キャッシュが乗るため、16GB V100 を先頭に置くと即 OOM します。**
- 先に `nvidia-smi` で PCI インデックスを確認し、**必ず RTX 3090 の 2 枚を先頭 2 つに並べて指定**してください：

```bash
# PCI 順の GPU 一覧を確認
CUDA_DEVICE_ORDER=PCI_BUS_ID nvidia-smi --query-gpu=index,pci.bus_id,name,memory.total --format=csv

# 例：Orchestra 実機では index 4 と 8 が RTX 3090 24GB、index 5 (22:00.0) は故障 GPU のため除外
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=4,8,0,1,2,3,6,7
```

### 鉄則 ②：ECC エラーや不安定な GPU は必ず除外する
- 中古 V100 を多数積む環境では、1 枚でも ECC / Xid エラーのある GPU が混ざると全 GPU 同期でハングします。
- `nvidia-smi --query-gpu=index,pci.bus_id,ecc.errors.uncorrected.volatile.total --format=csv` で不揮発・揮発の未訂正 ECC エラーを確認し、問題のある GPU は `CUDA_VISIBLE_DEVICES` から完全に外してください（実機 Orchestra では PCI `22:00.0` を常時 `0 MiB` 維持）。

### 鉄則 ③：PCIe V100 では `KIMI_V7_MOE_P2P_REDUCE=0` のまま使う
- 実機 Gate-1B 計測により、PCIe 接続 V100 群では **並列ピン留め D2H (`1.232 ms/層`) の方が PCIe 4:1 P2P リダクション (`1.931 ms/層`) より速い** ことが実証されています。
- したがって **PCIe 構成では `KIMI_V7_MOE_P2P_REDUCE=0`（既定）** を使い（SXM2 NVLink 筐体のみ `1`）、Spine の 3090↔3090 `NV4` P2P DMA だけを自動有効にしてください。

### 鉄則 ④：NVMe RAID-0 とファイル記述子上限、および読み取り専用スナップショット保護
- 変換済み 2.78T ストア（SQ2 `713.6 GiB` + Fine 4-bit 約 `650 GiB` + Spine 約 `80 GiB` + V8MB オーバーレイ約 `58 GiB` ≒ **約 1.5 TB**）は、必ず **ローカル NVMe SSD（推奨：4TB×2 RAID-0）** へ置いてください（SATA SSD / HDD はランダム読込が 10 倍以上遅くなります）。
- ホットエキスパートスナップショット（起動時に全 `6,624` 体の `V8MB` を優先プリウォームする JSON）は、サーバ終了時の自動上書きを防ぐため **`chmod 444`＋親ディレクトリ `chmod 555`** で読み取り専用保護しておくと安全です。

---

## 4. ステップバイステップ導入＆起動手順

### Step 1：リポジトリ取得とビルド環境確認
```bash
git clone https://github.com/lynnlynnz3/KISNnoichigeki.git
cd KISNnoichigeki/kimi-k31-pro-gb10

# CUDA 12.x / g++-13 / Python 3.10+ / NumPy を確認
nvcc --version
g++-13 --version
python3 -c "import numpy; print(numpy.__version__)"
```

### Step 2：5 本のネイティブライブラリを一括ビルド ＋ Gate-1 自己検証
付属のターンキー導入スクリプトを実行すると、**`sm_70` (Tesla V100) ＋ `sm_86` (RTX 3090) のファットバイナリ** を `-Wall -Wextra -Werror` 警告ゼロで自動ビルドし、Gate-1 自己テストを実行します。

```bash
./install_kimi_ktr4_4xv100_32g_2x3090.sh
```

このコマンドで `build-ktr4-v100-3090/` に以下が構築されます：
- `libkimi_v7_fast_engine.so`：93 層 Spine CUDA エンジン（`KIMI_V7_SPINE_FAST_GEMV=1` 対応）
- `libkimi_v7_moe.so`：異種マルチ GPU EP MoE ランタイム（SQ2 / `V8MB` / `lowbit` Full-SQ4 / Host DRAM キャッシュ）
- `libkimi_v7_tp8_loop.so`：C++ 93 層シングルループ（`pipeline_3gpu`）
- `libkimi_v7_automaton_drafter.so`：`<10 µs` C++ 直積オートマトン
- `libkimi_v7_cpu_fastops.so`：OpenMP CPU 高速補助演算
- `kimi_ktr4_server.py`：OpenAI 互換 HTTP/SSE サーバ本体

#### （推奨）GPU 実機 Gate-1 検証（起動前の健全性チェック）
```bash
# 1. Spine T=1 Fast-GEMV Gate-1（3090 / V100 各 17 項目: cos=1.00000000, bit_diffs=0）
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,8,0,1,2,3,6,7 \
  python3 src/test_kimi_v7_spine_fast_gemv_gate1.py \
  --so build-ktr4-v100-3090/libkimi_v7_fast_engine.so --gpu 0

# 2. KTR4 オートマトン CPU Gate-1 (12/12 PASS) & C++ オートマトン Gate-1 (13/13 PASS)
python3 src/test_kimi_ktr4_automaton_ecc.py
KIMI_AUTOMATON_LIB=build-ktr4-v100-3090/libkimi_v7_automaton_drafter.so \
  python3 src/test_kimi_v7_automaton_drafter_cpu.py
```

### Step 3：ローカル資産（変換済みストア・トークナイザ・ドラフタ）のパス準備
変換済みのローカルストアを以下のように配置して環境変数へ渡します（パスは環境に合わせて変更）：

```text
/mnt/nvme0/
├── kimi-k31-v7-store/            # STORE_ROOT (spine/ + moe/layer_01..92_h64sq2.bin + _h64sq4_fine.bin)
├── kimi-k31-pro-tok/
│   └── tiktoken.model            # TOK_MODEL (Kimi-K3.1-Pro 公式 BPE)
├── kimi-k31-pro-dspark/          # DSPARK_DIR (公式 DSpark b=7 または自己蒸留 DFlash2 b=16)
└── kimi-k31-v8-candD-overlay/    # MOE_V8MB_OVERLAY_DIR (任意: layer_01..92_v8mb.bin, 追加 VRAM 0 B)
```

### Step 4：用途別 3 つの起動プリセット（コピペ実行）

#### プリセット A：【推奨・汎用バランス】`Fast-GEMV` + `V8MB` + `lowbit` Full-SQ4 + 数字保護
多領域 QA・コード・算数・日本語会話を 1 台でバランス良く動かす標準設定です（起動約 115〜120 秒）。

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES=4,8,0,1,2,3,6,7 \
HOST=0.0.0.0 PORT=18450 \
STORE_ROOT=/mnt/nvme0/kimi-k31-v7-store \
TOK_MODEL=/mnt/nvme0/kimi-k31-pro-tok/tiktoken.model \
DSPARK_DIR=/mnt/nvme0/kimi-k31-pro-dspark \
HOT_SNAPSHOT=/path/to/readonly/v8mb_snapshot.json \
MOE_V8MB_OVERLAY_DIR=/mnt/nvme0/kimi-k31-v8-candD-overlay \
MOE_DRAM_SQ2_SLOTS=5500 \
MOE_DRAM_FULL_SQ4_SLOTS=2000 \
KIMI_V7_SPINE_FAST_GEMV=1 \
KIMI_V7_MOE_KEEP_PAGECACHE=1 \
KTR4_VERIFY_FINE_M=3072 \
KTR4_FULL_SQ4_TOP_J=4 \
KTR4_FULL_SQ4_SKIP_V8MB=1 \
KTR4_FULL_SQ4_MIN_W_SHARE=0.08 \
KTR4_STRICT_DIGITS=1 \
KTR4_VERIFY_MAX_COLD=0 \
CODE_MAX_COLD=0 \
PREFILL_MAX_COLD=4 \
./run_kimi_ktr4_6xv100_16g_2x3090.sh
```

#### プリセット B：【軽量・会話最速】2-bit SQ2 / `V8MB` 常駐のみ（Full-SQ4 NVMe 検証なし）
日本語チャットやマルチターン対話を最速・低遅延（E2E 約 19〜26 秒 / 4 ターン約 54 秒）で回したい場合の設定です：

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES=4,8,0,1,2,3,6,7 \
HOST=0.0.0.0 PORT=18450 \
STORE_ROOT=/mnt/nvme0/kimi-k31-v7-store \
TOK_MODEL=/mnt/nvme0/kimi-k31-pro-tok/tiktoken.model \
DSPARK_DIR=/mnt/nvme0/kimi-k31-pro-dspark \
MOE_DRAM_SQ2_SLOTS=10000 \
KIMI_V7_SPINE_FAST_GEMV=1 \
KIMI_V7_MOE_KEEP_PAGECACHE=1 \
KTR4_VERIFY_FINE_M=0 \
KTR4_VERIFY_MAX_COLD=0 \
PREFILL_MAX_COLD=4 \
./run_kimi_ktr4_6xv100_16g_2x3090.sh
```

#### プリセット C：`4× V100 32GB + 2× RTX 3090`（176 GiB VRAM）の場合
`run_kimi_ktr4_4xv100_32g_2x3090.sh` を直接呼びます。大容量 RAM 機なら `MOE_DRAM_SQ2_SLOTS=20000`（256GB RAM）／`48000`（512GB RAM）／`70000`（768GB〜1TB RAM で **全 2.78T SQ2 Zero-SSD**）までそのままスケールします。

### Step 5：稼働確認（`/health` と OpenAI 互換 API テスト）
```bash
# 1. 稼働状態・常駐層数・V8MB ロード数・KTR4 統計を確認
curl -s http://127.0.0.1:18450/health | python3 -m json.tool

# 2. OpenAI 互換 API でチャット生成
curl -s http://127.0.0.1:18450/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "kimi-k31-pro-v7",
    "messages": [{"role": "user", "content": "量子コンピュータにおけるショアのアルゴリズムの仕組みを簡潔に教えてください。"}],
    "max_tokens": 256,
    "temperature": 0.0
  }' | python3 -m json.tool
```

ブラウザで `http://<PCのIP>:18450/` を開くと内蔵 WebUI もそのまま使えます。また、別マシンの `DeepSeek-V4.1` とライブ会話させる場合は [`scripts/kimi_ds41_oyako_chat.py`](../scripts/kimi_ds41_oyako_chat.py) が利用できます。

---

## 5. このスペック特有のチューニング勘所（実機から学んだ 6 つの教訓）

実機 `6× V100 16GB + 2× RTX 3090` を徹底的に計測して分かった、**数字に裏付けられた 6 つの勘所** です。

1. **`PREFILL_MAX_COLD` は必ず `4` 以上にする（`0` はチャット専用）**
   - `PREFILL_MAX_COLD=0` にするとスナップショット外の英語・科学・算数・コードでプリフィル時の KV が壊れ、公式 15Q の非コード正答率が **`3/11` へ急落** します。`4` にするだけで **`10/11 (90.9%)`** へ劇的に回復します。
2. **`KIMI_V7_SPINE_FAST_GEMV=1` で真のボトルネック（Spine `77.7%`）を叩く**
   - `T=1, K=16` 実測（`118.02 ms/tok`）では、92 層 MoE は既に **`21.96 ms (18.6%)`** なのに、93 層 Spine が **`91.67 ms (77.7%)`** を消費していました。`Fast-GEMV` により NVFP4 `1.44–1.48×`・MXFP8 `1.59–1.70×` 高速化されます（34/34 Gate-1 `cos=1.00000000`, `det=0`）。
3. **自由日本語では `T=1` Direct-AR 切替（`--ktr4-auto-ar-tau-thresh 2.6`）が圧倒的に速い**
   - `7.27 TB/s` の本 PC では `T=1` が `~118 ms` に対し `T=16` 投機ツリーは `~366 ms`（約 `3.1×`）掛かるため、受諾長 `tau ≈ 1.94` の自由日本語会話では `T=1` の方が速くなります。動的 Direct-AR を有効にすると、日本語会話は高速 `T=1`、定型コード・数式は自動で `T=16`（最大 **`16.2 tok/s`**）へ切り替わります。
4. **KTR4 Full-SQ4 昇格は「上位 `top_j` 枠内フィルタ」＋ `min_w_share=0.08` を使う**
   - `min_w_share=0.05`（平均 `1/16 = 6.25%` 未満）かつ下位順位へ掘り下げる設定だと、上位が V8MB でも下位コールド尾を毎層 `3.85` 体も NVMe から読んでしまい、DRAM キャッシュがスラッシング（`5 s/検証`）します。上位 `top_j=4` 枠内限定＋`min_w_share=0.08` にすることで **7-GPU Gate-1 1 層検証が `50.12 ms → 2.19 ms` (`22.9×` 高速化)** します。
5. **独立 DRAM PC では `KIMI_V7_MOE_KEEP_PAGECACHE=1` ＋ `VERIFY_MAX_COLD=0` を使う**
   - GB10（128 GB UMA）用の `POSIX_FADV_DONTNEED` を Orchestra のような独立 RAM PC で解除すると、空き `~34 GiB` の Linux Pagecache がそのまま第 2.5 キャッシュとして機能します。また `VERIFY_MAX_COLD=0` / `CODE_MAX_COLD=0` により、折角プリウォームした `6,624` 体の `V8MB` がコールド体で VRAM から追い出される連鎖を防げます。
6. **部分 Fine（`m=128`）を疎な検証トークンだけへ混ぜない**
   - 実測で `m=128` 残差は層出力ノルムを `+9.5%` 押し上げるため、通常トークン（`m=0`）と検証トークン（`m=128`）を混在させると KDA/KV 分布ショックで文章が崩れます。通常パスは `V8MB`/SQ2 で均一化し、検証時は Full-SQ4（`m=3072`）または `m=0` を使ってください。

---

## 6. トラブルシューティング（よくある症状と即効チェック）

| 症状 | 原因 | 対処法 |
|---|---|---|
| 起動中に GPU 0 で `CUDA out of memory` | `CUDA_VISIBLE_DEVICES` 先頭に 16GB V100 が割り当たっている | `CUDA_DEVICE_ORDER=PCI_BUS_ID` で先頭 2 枚に必ず `RTX 3090 24GB` を指定する |
| `/health` で `"c_loop": false` になる | `libkimi_v7_tp8_loop.so` が未ビルドまたはパス不一致 | `./install_kimi_ktr4_4xv100_32g_2x3090.sh` を再実行し `ENABLE_C_LOOP=1` を確認 |
| `/health` の `v8mb_runtime_loads` が起動時に `6624` 未満 | 前回終了時にスナップショット JSON が上書きされた | `V8MB` 全 6,624 体を先頭に含むスナップショットを `chmod 555` ディレクトリ＋`chmod 444` で保護する |
| KTR4 検証が 1 回 4〜6 秒も掛かる | `min_w_share` が低すぎる／`VERIFY_MAX_COLD > 0`／`KEEP_PAGECACHE=0` | プリセット A（`TOP_J=4`, `SKIP_V8MB=1`, `MIN_W_SHARE=0.08`, `VERIFY_MAX_COLD=0`, `KEEP_PAGECACHE=1`）を適用 |
| 推論中に GPU 同期で固まる | ECC エラーのある故障 GPU がプールに混入している | `nvidia-smi` で ECC エラーを確認し、該当 PCI ID を `CUDA_VISIBLE_DEVICES` から除外 |

---

## 7. 実機 33 問監査 ＋ 4 ターン対話の最終実測値と誠実な評価範囲

プリセット A（`V8MB 6,624 体` + `Fast-GEMV=1` + Top-4 枠内 `lowbit` Full-SQ4 + `--ktr4-strict-digits` + `KEEP_PAGECACHE=1` + `PREFILL_MAX_COLD=4`）での完走結果（タイムアウト `0` 件）：

| 評価項目（Orchestra `144 GiB` 単独 PC, `T=0.0`） | 修正前 (`top_j=4` 下位掘削・`DONTNEED`) | **4 点修正後（最終実測）** | 監査用生ログ |
|---|---:|---:|---|
| **KTR4 Full-SQ4 平均検証時間** | `6,119 ms` (`H04` `269.1s` タイムアウト) | **`2,008 ms` (`3.05×` 高速化)**（`H04` `40.2s` = `6.7×`） | 下記 JSON 全件 |
| **DRAM Full-SQ4 命中率 / NVMe ミス数** | `43.1%`（`197 体`/検証） | **`76.2%`（`43 体`/検証 = `4.58×` 削減！）** | 下記 JSON 全件 |
| **公式 15Q (`v2` 厳格採点)** | `10/13` 途中中断 | **`12 / 15`（非コード全 `11/11` [100%] PASS！）** | [`eval15q_v2.json`](../kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_eval15q_v2.json) |
| **18Q 未見・監査（4Q / GSM8K / Python）** | — | 監査 `2/4` (`B1/B2` `5.0 tok/s` E2E)・GSM8K `6/10`・Python `1/9` | [`eval18q.json`](../kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_eval18q.json) |
| **4 ターン母娘ライブ対話（対 GB10 DS41）** | — | 母 Kimi `3.37 / 4.21 tok/s` (`36.6s` 温 E2E) / 娘 DS41 **`14.89 / 14.58 tok/s`** | [`fix4_4t.json`](../kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_4t.json) |

- **正直な限界と次の伸びしろ**：
  - 本手順は **適応的混合精度（Adaptive Mixed-Precision）推論** であり、元の `BF16` / `NVFP4` とビット完全一致（Lossless）を保証するものではありません。
  - 非コード知識・算数（`15Q` 非コード **`11/11` [100%]**）と検証速度（**`3.05×` 高速化・NVMe ミス `4.58×` 削減**）は大幅改善した一方、`CODE_MAX_COLD=0`＋`skip_v8mb=1` の条件では Python 専門エキスパートの流入と 912 枝刈り層の 4-bit 復元が抑えられ、実行可能 Python は `1/9`・未見 GSM8K は `6/10`（`SQ2` 時は `2/9`・`7/10`）に留まっています。コード精度を極める場合は `CODE_MAX_COLD=1..2` の併用や `V8MB` コーディングドメイン拡充が次の課題です。
- 関連資料：**[日本語トップガイド (README_JA.md)](../README_JA.md)** · **[KTR4 アーキテクチャ完全図解](KTR4_ARCHITECTURE_JA.md)** · **[Kimi 2.78T 圧縮スライド (`.pptx`)](Kimi_K31_Pro_2.78T_Compression_Architecture_JA.pptx)**
