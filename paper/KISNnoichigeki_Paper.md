# KISNnoichigeki：既存ハードウェア資源を活かす 510 GB スパース MoE のカーネル統合単一ノード・異種マルチ GPU 推論

**KISNnoichigeki: Kernel-Integrated Single-Node Inference for 510 GB Sparse MoE Models on Swap-Free UMA Workstations and Heterogeneous Multi-GPU Systems**

- 作成日：2026-12-07（対象モデル：DeepSeek-V4.1-Flash-1017 公式 MXFP4 版および IQ3 版、実験系 R768〜R850）
- ステータス：全実験確定済み（GB10 単一 UMA：`R846a`・`R847c`・`R849a`、`prof-r846` `nsys` 解析；異種 11-GPU + DRAM：`R781e`・`R850a`・`R850b`；RTX 3090 単体 + DRAM + SSD：`R805`・`R806`）。

---

## 要旨（Abstract）

総パラメータ容量約 510 GB を有する超大規模スパース Mixture-of-Experts（MoE）モデル **DeepSeek-V4.1-Flash-1017**（40 層、384 expert 中 6 expert 活性、中間次元 $H=2304$、隠れ次元 $D=5120$、および 64.5 GB の Engram 埋め込みテーブル）は、従来のデータセンター型推論では均質な高帯域クラスタ（例：8×H100 + NVLink）を前提としてきた。本研究は**「既存リソースの有効活用」**を設計目標とし、公開済み 510 GB モデルを一切再学習せずに実用速度へ引き上げる推論ランタイム **KISNnoichigeki（Kernel-Integrated Single-Node Inference）** を、性質の異なる 2 つのローカル環境それぞれに最適化して設計・実測評価した。

### A. 単一 UMA ワークステーション（Lenovo ThinkStation PGX 1 TB モデル / NVIDIA GB10）

117 GiB 統合メモリ（Swap なし）・内蔵 NVMe 1 基の単一ノード上で、routed expert の計算を FFN ニューロン（ユニット）単位へ分解し、以下 4 点を協調設計した：

1. **Engram Direct（R841）**：64.5 GB の `engram_embd` テーブルに対する CPU グラフノードの逐次ページフォールト（14〜15 ms/token）を、`set_input()` 内の `O_DIRECT + io_uring` 並列リードとアプリ内 2-way キャッシュで置換し、元 mmap との 64 回全バイト一致を維持したまま **0.45〜0.61 ms/token**（約 25〜32 倍高速化）へ圧縮した。
2. **2-phase 共有 Expert オーバーラップと区間 CUDA Graph（R842・R843）**：`GGML_OP_UNIT_MOE` を `BEGIN`／`END` の 2 フェーズに分割して共有 expert（`ffn_shexp`）の GPU 計算と SSD 読み込みを重ね合わせ、`UNIT_MOE` 間の全 GPU 処理を区間ごとに CUDA Graph 化することで、完全ビット同一のままホスト起動オーバーヘッドを **−21.0 ms/token** 削減した。
3. **8,192 B（4 KB × 2 ページ完全整列）MXFP4-down パックとゼロコピー DMA（R844・R846）**：ユニット記録中の `down` 列（FP8、5,121 B）を 32 要素ブロック MXFP4（2,720 B）へ再量子化し、1 レコードを **10,576 B → 8,192 B** に圧縮した。単発 `O_DIRECT` 読込量を平均 14.3 KB → 8.0 KB（**−44%**）、キャッシュ収容数を **+29%** 拡大し、2 MB 巨大ページ GPU アリーナへの直接ゼロコピー DMA（`7.27 µs/read`、固定バッファ＋`memcpy` 比 26% 高速）を実現した。
4. **Router 重み比例の 2 段階 `M_demand` 配分と境界層 Q8_0 維持の混合精度 GGUF（R843・R845・R846a）**：キャッシュヒットは上位 $M=768$ 本すべてを計算しつつ SSD ミスのみ Router 重み比例（$M_{\text{demand}}=256, M_{\min}=64$）で取得し、MLA 圧縮ボトルネック（`attn_kv`, `attn_q_a`）と境界 4 層（`blk.0, 1, 38, 39`）を **Q8_0** に維持・中間 36 層の密行列のみ **Q4_K** 化した。

この結果、ThinkStation PGX（GB10）単体での純 AR 推論速度を初回 R822 の 3.3 tok/s・R837 基準の 6.5〜7.9 tok/s から **R846a で 12 問平均 14.59 tok/s・最高 16.63 tok/s（区間最大 17.86 tok/s）・9/9 全問正解（11/12 自然停止）** へ引き上げ、Nsight Systems 解析で得た純 AR 計算天井（45.16 ms/tok = 22.1 tok/s）の **70〜80%** に到達した。あわせて公式版 DSpark 再蒸留（`R849`: `slot_top1` 27.3% → 58.2%）と GB10 実推論ボトルネック（`R849a`: 1,666 回の区間 Graph 再キャプチャ・SSD リード 3.5 倍増）を定量診断した。

### B. 異種マルチ GPU ＆ 単体ディスクリート GPU PC（Threadripper PRO 3945WX + 混載 GPU）

世代・帯域が異なる既存 GPU を混載したワークステーション PC（RTX 3090 ×2 + Tesla V100 ×9・PCIe Gen3 x4 via OCuLink + DDR4 128 GiB）では、Tensor Parallelism（毎トークン約 80 回の AllReduce）を避けて **層＋Hot Expert 配置（GPU 境界転送 約 10 KB/tok）＋ホスト DRAM コールドキャッシュ** を採用した。さらに `R850` において、`__vsub4 + __dp4a` による **`int4` 対称 SVD スケッチ**（VRAM 半減・`int8 rank=64` エネルギー **98.8%** 保持）と **DRAM 側 Cold Expert のユニット単位 MoE** を統合した。

これにより、従来の `int8 rank=16`（R817）で品質崩壊していた狭小 16 GB V100 環境において品質ゲート（`391` / `水`）を完全回復しつつ、64 ストリーム同時サービングで **61.64 tok/s（R781e 比 +5.3%、品質 PASS）**、128 ストリームで **66.54 tok/s（R781e、品質 PASS）**、単一対話で **20.05〜25.05 tok/s**（100% 3090×2 VRAM DSpark `R850a` で `width_real` **22.80〜23.67 tok/s**）を達成した。また同一 PC 上の **RTX 3090 単体＋55 GB DRAM＋SSD（`R805`）** でも **8.38 tok/s 平均（最高 9.70 tok/s、10/10 全問正解）** を実証した。

> **English Abstract**: Frontier 510 GB sparse Mixture-of-Experts (MoE) models such as official DeepSeek-V4.1-Flash-1017 (40 layers, 384 routed experts, top-6, $H=2304$, $D=5120$, plus a 64.5 GB Engram table) are typically assumed to require homogeneous NVLink datacenter clusters. We present **KISNnoichigeki (Kernel-Integrated Single-Node Inference)**, a systems-for-ML runtime that maximizes existing local and university-lab hardware across two distinct platforms without retraining the base model.
>
> **Single-Node UMA Workstation (Lenovo ThinkStation PGX 1 TB / NVIDIA GB10)**: On a 117 GiB swap-free unified-memory workstation with a single NVMe SSD, KISNnoichigeki decomposes MoE offloading to the FFN neuron (unit) level, co-designing (i) `O_DIRECT + io_uring` parallel Engram loading (`15 ms -> 0.45–0.61 ms/tok`, byte-exact verified), (ii) two-phase shared-expert overlap and segmented CUDA Graphs (`-21.0 ms/tok` host overhead), (iii) 8,192-byte (4 KB × 2 page-aligned) MXFP4-down unit repacking with zero-copy DMA into a 2 MB-hugepage GCLOCK arena (`-44%` read bytes, `+29%` cache slots, 26% faster DMA), and (iv) training-free SVD sketch selection (`__dp4a`) with router-weight-proportional demand fetching ($M=768, M_{\text{demand}}=256$) and boundary-layer `Q8_0` preservation. Pure autoregressive decoding improves from 3.3 tok/s (`R822`) and 6.5–7.9 tok/s (`R837`) to **14.59 tok/s avg / 16.63 tok/s peak (17.86 tok/s window, 9/9 exact)**—reaching 70–80% of the Nsight-measured hardware roofline (22.1 tok/s).
>
> **Heterogeneous Multi-GPU & Discrete-GPU PC (Threadripper PRO 3945WX + Mixed GPUs)**: On a mixed-generation PC (2× RTX 3090 + 9× Tesla V100 over PCIe Gen3 x4 via OCuLink + 128 GiB DDR4), layer + hot-expert placement (~10 KB/tok boundary transfer, avoiding TP AllReduce stalls) combined with `int4` symmetric SVD sketches (`__vsub4 + __dp4a`, 50% VRAM, 98.8% energy) and DRAM cold-expert unit interception reaches **20.05–25.05 tok/s** single-chat and **61.64–66.54 tok/s** multi-user serving with full quality PASS (`R850b` +5.3% over `R781e` at 64 streams), while a single RTX 3090 + DRAM + SSD reaches **8.38 tok/s avg (10/10 exact)**. We also report negative results—including prefetch contention, `FAST_PASS1` atomic contention (`-20.6%`), boundary-layer quantization collapse, and single-node DSpark verification bottlenecks (`R849a`)—to guide v2 discrete-GPU 3-tier NVMe streaming.

---

## 1. はじめに（Introduction）：既存リソースの有効活用

大規模言語モデルのフロンティアは、総パラメータ数を 500 GB 規模へ拡張しつつ、1 トークンあたりの活性化パラメータを抑える超細粒度スパース MoE へと移行している。公式版 **DeepSeek-V4.1-Flash-1017** は 40 層・各層 384 expert（うち 6 expert 活性、共有 expert 1 基）・隠れ次元 $D=5120$・expert 中間次元 $H=2304$ に加え、層 1・層 14 に巨大な n-gram 参照テーブル **Engram**（計 64.5 GB）を備え、重み総量は約 510 GB に達する。

この規模のモデルを実用化する際、現行の主要推論エンジンは均質な最新 GPU クラスタ（例：8×H100 + 900 GB/s NVLink）上の Tensor Parallelism（TP）を前提としている。しかし大学研究室や独立開発者が実際に手元に持つ計算資源は、大きく次の 2 系統に分かれる。

**1) 単一 UMA ワークステーション（Lenovo ThinkStation PGX 1 TB モデル / NVIDIA GB10）**：117 GiB 統合メモリ（Swap なし）と内蔵 NVMe 1 基だけで 510 GB モデルを扱う場合、以下の 3 つの構造的障壁がある：
1. **Expert 単位オフロードの帯域浪費**：1 層で 6 expert 全体（2,304 ニューロン/expert）を読むと 1 トークンあたり数 GB の転送となり、単一 NVMe（実効 5〜6.6 GB/s）では 1〜2 tok/s で頭打ちになる。一方、実際の FFN 活性化では各 expert 内の上位一部のニューロン（ユニット）が出力ノルムの大半を占める。
2. **ストレージ I/O と計算の直列化・ページ境界水増し**：1 ユニットが 4 KB ページ境界を跨ぐ配置（10,576 B）では単発 `O_DIRECT` 読込が平均 14.3 KB に膨らみ、さらに `engram_embd` の mmap ページフォールトと CPU/GPU 同期が毎トークン十数ミリ秒の停止を生む。
3. **カスタムストリーミング演算による CUDA Graph 無効化**：層ごとに CPU の SSD 読み込みを挟むカスタム op（`GGML_OP_UNIT_MOE`）が存在すると、llama.cpp 既存のグラフ全体 CUDA Graph 化が無効になり、毎トークン数千回のカーネル起動オーバーヘッドが発生する。

**2) 異種マルチ GPU ＆ 単体ディスクリート GPU PC（Threadripper PRO 3945WX + 混載 GPU）**：世代・VRAM 容量・PCIe 帯域が異なる既存 GPU の寄せ集め（RTX 3090 ×2 + 旧世代 Tesla V100 ×9・PCIe Gen3 x4 + ホスト DRAM）や、RTX 3090 単体＋DRAM＋SSD では、まったく別のボトルネックが支配的になる：
4. **異種・狭帯域マルチ GPU における TP AllReduce 停滞と狭小 VRAM 制約**：PCIe Gen3 x4 接続の異種 GPU 群に TP を適用すると毎トークン約 80 回の AllReduce が PCIe 帯域を飽和させる。また旧世代 16 GB GPU（V100）では空き VRAM が数百 MB しか残らず、従来の `int8` スケッチでは高品質な rank（32〜64）を常駐できない。

本論文では、これら 2 環境それぞれのボトルネックを段階的に解決した推論ランタイム **KISNnoichigeki**（R768〜R850）の設計、品質・速度・マイクロ秒プロファイルの実測評価、および陰性結果から得られた設計法則を報告する。

---

## 2. 対象モデルと評価環境（Model & Hardware Characterization）

### 2.1 モデル構造（DeepSeek-V4.1-Flash-1017）

| 項目 | 仕様（公式版 `08c8657f`） | 備考 |
|---|---|---|
| 層数 / 隠れ次元 $D$ | 40 層 / 5,120 | Hyper-Connections（$n_{\text{hc}}=4$） |
| Routed Experts | 384 選 6、$H=2,304$ | 元重み MXFP4（32 要素 E8M0 + 4 bit）、計約 349 GiB（R819 FP8-down パック）→ **270 GiB（R844 8 KB MXFP4 パック）** |
| Shared Expert | 各層 1 基（`up/gate/down_shexp`） | 全トークンで常時実行 |
| Attention（MLA） | `attn_q_a`（全層 278 MB）、`attn_kv`（全層 112 MB）、`attn_q_b`、`attn_output_a/b` | 圧縮ボトルネック（`q_a`, `kv`）は容量が極小（計 390 MB） |
| Engram テーブル | 層 1・層 14 各約 3.84 億行 × 256 次元（`Q2_K`、84 B/行） | 合計 **64.5 GB**（CPU mmap 配置） |
| 出力層 `output.weight` | 語彙 129,280 × 5,120（`Q6_K`、543 MB） | 1 トークンあたり 2.55 ms（GB10 実測） |

### 2.2 評価ハードウェアと NVMe 実測特性

#### 2.2.1 単一 UMA ノード（Lenovo ThinkStation PGX 1 TB モデル / NVIDIA GB10）

NVIDIA GB10（Blackwell 世代、CC 12.1a）、統合メモリ **117 GiB 実効（LPDDR5X 実効上限 約 273 GB/s、Swap = 0 B）**、内蔵 NVMe 1 TB（実効 916 GiB）。Swap 不在のため、実行時は常時 `MemAvailable >= 20 GiB` を安全不変条件とした。内蔵 NVMe ランダムリード特性（`O_DIRECT + io_uring`、QD=128）の実測値は次の通りである：

| 読込サイズ | IOPS | 平均レイテンシ | 実効帯域 | 対応フォーマット |
|---:|---:|---:|---:|---|
| 16 KB | 333k IOPS | 385 µs | 5.33 GB/s | R819 従来パック（10,576 B、境界跨ぎ平均 14.3 KB） |
| 12 KB | 402k IOPS | 319 µs | 4.82 GB/s | R819 従来パック（境界整合時） |
| **8 KB** | **468k IOPS** | **274 µs** | **3.74 GB/s** | **R844 8 KB 整列パック（8,192 B = 4 KB × 2）** |

#### 2.2.2 異種マルチ GPU ＆ 単体 GPU PC（Node-B）

**AMD Ryzen Threadripper PRO 3945WX（12 コア / 24 スレッド）＋ GIGABYTE MC62-G41-00（WRX80）＋ DDR4 128 GiB（実効 123 GiB・4/8 スロット）＋ RTX 3090（24 GB, PCIe x16）×2 ＋ Tesla V100-SXM2（16 GB, PCIe Gen3 x4 via OCuLink）×9（合計 VRAM 192 GB）＋ NVMe ×2（RAID0 7.3 TB）**。OS は Ubuntu Linux 6.17（カーネル引数 `pcie_aspm=off pci=pcie_bus_perf iommu=pt`）、熱保護として NVMe 65℃/58℃・GPU 83℃/75℃ の自動 `SIGSTOP`/`SIGCONT` 監視を備える。同一 PC 上で 11-GPU + DRAM 構成と RTX 3090 単体＋55 GB DRAM＋SSD 構成の双方を評価した。

---

## 3. システム設計と最適化手法（System Architecture & Optimizations）

### Part A：単一 UMA ノード向け（ThinkStation PGX / GB10）

#### 3.1 全体実行フロー（2-phase オーバーラップ＋区間 CUDA Graph＋ゼロコピー DMA）

R822 の初期設計では各層で `lookup -> pass 0 -> [CPU I/O 直列待ち] -> pass 1 -> ffn_shexp` と実行し、全グラフの CUDA Graph が無効化されていた。R841〜R846 では以下の並列パイプラインへ再構成した：

```mermaid
flowchart LR
    A["Attention + Router (CUDA Graph 区間)"] --> B["UNIT_MOE BEGIN: quantize_x -> project_dp4a -> score -> topk -> lookup"]
    B --> C["ev_lookup 記録"]
    C --> D["GPU: pass 0 (ヒット上位 M 本) -> ffn_shexp (CUDA Graph 区間)"]
    C --> E["BG CPU スレッド: ev_lookup 同期 -> GCLOCK 割当 -> 8 KB ゼロコピー io_uring DMA"]
    D --> F["UNIT_MOE END: BG I/O 完了待ち -> pass 1 (miss のみ加算)"]
    E --> F
    F --> G["HC Post + 次層 Attention (CUDA Graph 区間)"]
```

#### 3.2 ユニット単位ストリーミングと学習不要 SVD スケッチ選択（R819〜R845）

各 expert の中間ニューロン $u \in \{0,\dots,2303\}$ について、`gate` 行・`up` 行・`down` 列を 1 つの連続レコードへまとめ、頻度順に並べたパックファイル `hot-LL.bin` を構築する。推論時は重みからオフライン計算した低ランク SVD スケッチ（ファイル rank 128、実行時 `rank=64` へ切出し）を用い、GPU 上で `ug_quantize_x` の int8 量子化入力を共有した `__dp4a` 版 `ug_project_dp4a` により

$$
\text{score}(p, u) = \left|\mathrm{SiLU}(\tilde{g}_{p,u}) \cdot \tilde{u}_{p,u}\right|
$$

を高速推定して上位 $M$ 本を選択する。キャッシュ領域（`s.arena`）は `mmap` + `madvise(MADV_HUGEPAGE)`（2 MB ページ）+ `mlock` で確保し、GB10 の UMA 上で GPU がホストメモリを直接参照する。置換には GCLOCK（`ref_max=4`）を用い、高頻度コアユニット 225 万本（`core.bin`）は起動時にピン留めする。

#### 3.3 8 KB ページ完全整列 MXFP4-down パックとゼロコピー DMA（R844・R846）

従来の R819 パックでは 1 ユニットが `gate`（MXFP4, 2,720 B）+ `up`（MXFP4, 2,720 B）+ `down`（FP8 E4M3 5,120 B + 列 scale 1 B + パディング 15 B）= **10,576 B** であり、4 KB ページ境界を跨ぐため平均 3.5 ページ（約 14.3 KB）の I/O と中間バッファからの `memcpy` が必要だった。

R844（`repack_down_mxfp4_r844.py`）では `gate`/`up`（5,440 B）を無改変のまま保持し、`down` 列のみ 32 要素ブロック MXFP4（E8M0 scale 160 B + ggml 並び 4 bit 値 2,560 B = 2,720 B）へ GPU 再量子化し、末尾 32 B の 0 パディングを加えて **1 レコード = 8,192 B（4 KB × 2 ページ完全整列）** とした。

- **精度検証**：オフライン評価で全ユニット相対 L2 誤差は 2.77%（Q4_0 の 8.26% より大幅に高精度）、全 40 層変換時の `mean_rel_l2` は **0.0246〜0.0309**。専用カーネル `ug_down_mxfp4` の CPU 参照一致テスト（`test_down_mxfp4_r844.cu`）は `rel_l2 = 1.960e-7` で合格。
- **I/O・メモリ効果**：パック総容量 **349 GiB → 270 GiB（−79 GiB）**、単発 `O_DIRECT` 読込量 **14.3 KB → 8.0 KB（−44%）**、同一 RAM 容量でのキャッシュ収容数 **+29%**（72 GiB で 879 万スロット）。ファイルオフセット・長さ・`s.arena` スロット先頭のすべてが 4 KB 整数倍となり、単発 miss を **`s.arena` へ直接 `O_DIRECT` DMA** するゼロコピー経路（`7.27 µs/read`、固定バッファ＋`memcpy` 比 26% 高速）を実現した。

#### 3.4 Engram Direct（R841）・2-phase オーバーラップ（R842）・区間 CUDA Graph（R843）

- **Engram Direct（R841、`LLAMA_ENGRAM_DIRECT=1`）**：層 1・層 14 の `engram_embd`（計 64.5 GB）に対し、`set_input()` 時点で確定した行 ID 群を `/proc/self/maps` 経由で `O_DIRECT + io_uring`（QD=64）並列取得し、アプリ内 2-way キャッシュ（256 MB）へ保持する。`LLAMA_ENGRAM_DIRECT_VERIFY=64` にて元 mmap と 64 回全バイト一致を確認し、処理時間を **14〜15 ms → 0.45〜0.61 ms/token**（約 25〜32 倍高速化）へ短縮した。
- **2-phase 共有 Expert オーバーラップ（R842、`LLAMA_UNIT_GPU_OVERLAP_SHEXP=1`）**：共有 expert（`ffn_shexp`）と routed expert の数学的独立性を利用し、`UNIT_MOE_BEGIN`（lookup + pass 0 + BG I/O 起動）→ `ffn_shexp` → `UNIT_MOE_END`（I/O 完了待ち + pass 1 合流）へ展開した。
- **区間 CUDA Graph（R843、`GGML_CUDA_GRAPH_SEGMENTS=1`）**：`ggml-cuda.cu` で `GGML_OP_UNIT_MOE` ノードを境界に非 `UNIT_MOE` 区間を個別にキャプチャ／リプレイし、全ノード属性が 1 バイトでも変化すれば安全フォールバックする。外周ホスト時間は **34.6 ms → 13.6 ms（−21.0 ms/token）** に激減した。

#### 3.5 Router 重み比例 2 段階 `M_demand` と混合精度 GGUF（R843・R845）

- **Router 重み比例 2 段階 `M_demand`（R845、`LLAMA_UNIT_GPU_W_DEMAND=1`）**：キャッシュヒットは上位 $M=768$ 本すべてを計算しつつ、SSD ミスは Router 重み $w_p$ に比例配分する：
  $$
  d_p = \mathrm{clip}\!\left(\mathrm{round}\!\left(k \cdot M_{\text{demand}} \cdot \frac{w_p}{\sum_{j=0}^{k-1} \max(0, w_j)}\right),\; M_{\min},\; M\right)
  $$
  均一 $D=256$（R841b: 7/9）では重要 expert の取りこぼしが生じたが、重み比例＋下限 $M_{\min}=64$ により同じ平均 SSD 読込予算のまま **9/9 全問正解** を回復した。
- **サイズ実測に基づく混合精度 GGUF（R843、`gguf-r843-q4k-mix`）**：`attn_kv`（112 MB）・`attn_q_a`（278 MB）と境界 4 層（`blk.0, 1, 38, 39`）を **Q8_0** に維持し、帯域の 94.4% を占める中間 36 層の大行列 6 種のみ **Q4_K** 化した。

### Part B：異種マルチ GPU PC 向け（Node-B：Threadripper PRO 3945WX + 11 GPU）

#### 3.6 Layer + Hot-Expert 配置・`int4` 対称 SVD スケッチ・DRAM Cold Unit-MoE（R781e・R850）

異種 GPU 混載マシン（2× RTX 3090 + 9× V100 PCIe Gen3 x4 + 123 GiB DRAM）では、TP のように毎層 AllReduce を行うと狭帯域 PCIe で深刻に停滞する。代わりに **層分割＋Hot Expert の VRAM 配置＋Cold Expert の Pinned DRAM 配置** を採用すると、GPU 境界を跨ぐ転送は 1 トークンあたり hidden vector（$5120 \times 2\text{ B} \approx 10\text{ KB}$）の point-to-point 送信のみで済む。この特性は単一ノード内だけでなく、大学研究室等で複数世代の異なる PC／GPU マシンを 10GbE・Thunderbolt・OCuLink で繋ぐ小規模異種クラスタ（2〜16 ノード）へもそのまま拡張可能である。

さらに R850（`unit_moe_r850.cu`）では、16 GB V100 の狭小な空き VRAM（約 283 MB）の制約を打破するため、以下 2 点を opt-in 追加した：

1. **`int4` 対称行量子化 SVD スケッチ（`GGML_CUDA_UNIT_MOE_INT4_SKETCH=1`）**：各行を対称 4 bit 量子化し、8 要素を 4 バイト（下位ニブル 0..3・上位ニブル 4..7、バイアス +8）へパックすることで、`__vsub4` と `__dp4a` の 2 命令で展開・内積する。VRAM を正確に半減しつつ `int8 rank=64` エネルギーの **98.8%** を保持し（`test_unit_moe_int4_r850.cu` で `rel_l2 = 2.336e-7 PASS`）、V100 上で `rank=32, K=768` を常駐可能にした。
2. **DRAM Cold Expert のユニット単位 MoE（`GGML_CUDA_UNIT_MOE_COLD=1`）**：`gen_cold_inv_r850.py` で生成した逆引き表（40 層・各層 66 cold expert）を用い、ホスト DRAM（`CUDA_Host`）上の `ffn_moe_up`/`ffn_moe_gate` に対しても上位 $K=768$ 本のバッチ和集合行のみを読み出して PCIe 転送量を削減した。

---

## 4. 評価手法（Evaluation Methodology）

- **GB10 単一ノード評価**：`eval_mixed.jsonl` の先頭 12 問（GSM8K 5 問・MATH 4 問・日本語自由記述 3 問、うち自動採点 gold 付き 9 問、`temp=0`、`enable_thinking=False`、上限 1,500 token）。R849 蒸留では先頭 36 問（Q0〜Q35）を学習データから完全除外し、評価の独立性を厳守した。
- **異種 11-GPU 評価**：単一ユーザー対話（`1 stream`）と多ユーザー同時並列サービング（`C=4/16/64/128 streams` 合計スループット）を明確に分離し、全構成に決定論的品質ゲート（算数 `17×23 = 391`・和訳 `water -> 水`）を課した。品質ゲート不合格の構成は速度にかかわらず不採用とした。

---

## 5. 実験結果（Experimental Results）

### 5.1 GB10 単体における公式版 MXFP4 推論の段階的進化（12 問統一評価）

| 実験 ID | GGUF 精度 | Pack 形式 | キャッシュ / スロット | $M$ / $M_{\text{demand}}$ / Rank | 主な導入技術 | Gold 正解 | 自然停止 | 平均 `tgen` | 最高 `tgen` | 判定 |
|---|---|---|---:|---|---|---:|---:|---:|---:|---|
| R822 初回 | Q8_0 | FP8 (10.6 KB) | 48 GB (4.54M) | 256 / 256 / 128 | GPU unit op + io_uring | — | — | 3.3〜5.6 | 5.6 | 初期原型 |
| R837 基準 | Q8_0 | FP8 (10.6 KB) | 64 GB (6.05M) | 512 / 512 / 128 | GCLOCK(4) + 2MB hugepage | 9/9 | — | 6.5〜7.9 | 7.9 | ベースライン |
| R840 Q4_0 | 全層 Q4_0 | FP8 (10.6 KB) | 64 GB (6.05M) | 512 / 512 / 128 | attn/shexp 一律 Q4_0 | 9/9 | 9/12 | 7.5〜9.5 | 10.7 | ja 3 問上限 |
| R841a (3 問) | 全層 Q4_0 | FP8 (10.6 KB) | 64 GB (6.05M) | 512 / 512 / 128 | + **Engram Direct** (64 回一致) | 3/3 | 3/3 | 9.18 | 10.40 | 10 tok/s 突破 |
| R841b | 全層 Q4_0 | FP8 (10.6 KB) | 64 GB (6.05M) | 768 / 256 (均一) / 128 | + 2 段階 `M_demand` | 7/9 | 11/12 | 10.86 | 12.84 | 均一 D=256 薄め |
| R842a | 全層 Q4_0 | FP8 (10.6 KB) | 76 GB (7.19M) | 768 / 384 / 64 | + **2-phase shexp 重ね** | 8/9 | 12/12 | 9.79 | 12.12 | GPU wait 24→9 ms |
| R843a (3 問) | 全層 Q4_0 | FP8 (10.6 KB) | 76 GB (7.19M) | 768 / 384 / 64 | + **区間 CUDA Graph** | 3/3 | 3/3 | 12.42 | 13.89 | 外周 −21 ms |
| R845a | `q4k-mix` | FP8 (10.6 KB) | 76 GB (7.19M) | 768 / **256 (重み比例)** / 64 | + `W_DEMAND` + `dp4a` | **9/9** | **11/12** | **11.89** | **13.91** | FP8 最良 |
| R845b | `q4k-mix` | FP8 (10.6 KB) | 72 GB (6.81M) | 640 / 192 (重み比例) / 64 | D=192 限界検証 | 7/9 | 10/12 | 12.62 | 14.43 | 不採用（品質低下） |
| **R846a（最良）** | **`q4k-mix`** | **MXFP4 8 KB** | **72 GB (8.79M)** | **768 / 256 (重み比例) / 64** | + **8 KB 整列 + ゼロコピー DMA** | **9/9** | **11/12** | **14.59** | **16.63** (区間 **17.86**) | **現行最良（基準比 2.0×）** |
| R847a | `q4k-all` | MXFP4 8 KB | 74 GB (9.03M) | 512 / 256 (重み比例) / 64 | 境界 4 層 Q4_K + M=512 | 6/9 | 6/12 | 14.45 | 15.75 | 不採用（品質崩壊） |
| R847b | `q4k-mix` | MXFP4 8 KB | 72 GB (8.79M) | 768 / 256 (重み比例) / 64 | + `ngram-simple` | 7/9 | 11/12 | 13.37 | 15.79 | 不採用（再キャプチャ） |
| R847c | `q4k-mix` | MXFP4 8 KB | 72 GB (8.79M) | 768 / 256 (重み比例) / 64 | + `FAST_PASS1=1` (`atomicAdd`) | 9/9 | 12/12 | 12.10 | 13.98 | ブロック縮約が +20.6% 優位 |
| R848a | `q4k-mix` | MXFP4 8 KB | 76 GB (9.28M) | 640 / 256 (重み比例) / 64 | `DIRECT_ARENA=0` + M=640 | 7/9 | 9/12 | 14.11 | 15.46 | DMA=1 優位実証 |
| R849a | `q4k-mix` | MXFP4 8 KB | 64 GB (7.81M) | 768 / 256 (重み比例) / 64 | + 蒸留済み公式 DSpark (`n_max=2`) | 7/9 | 9/12 | 12.04 | 14.95 | 下記 5.3 節で原因特定 |

### 5.2 `nsys` マイクロ秒粒度プロファイル解析（`prof-r836b` vs `prof-r846`）

GB10 上で `nsys`（`--cuda-graph-trace=node`）により定常デコード 36 トークン（キャッシュ 64 GB）を取得し、全カーネル実行時間および GPU アイドル区間を分解した：

| 内訳項目 | `prof-r836b`（R836 基準） | `prof-r846`（R846a @ 64 GB） | 主な構成要素 |
|---|---:|---:|---|
| `mul_mat_vec_q`（Dense 行列積） | 36.9 ms | **25.73 ms** | Q4_K 中間 36 層 16.39 ms、Q8_0 境界 4 層 4.06 ms、Q8_0 `q_a`/`kv` 2.61 ms、Q6_K `lm_head` 2.55 ms |
| `UNIT_MOE` GPU カーネル群 | ~16.5 ms | **13.33 ms** | `ug_gate_up` 6.05 ms、`ug_down_mxfp4` 3.86 ms、`ug_topk` 0.87 ms、`ug_project_dp4a` 0.82 ms、`ug_score` 0.80 ms、他 0.93 ms |
| その他 GPU 演算 | ~12.6 ms | **6.10 ms** | `mul_mat_vec_f` 2.71 ms、`rms_norm` 1.10 ms、`k_bin_bcast` 0.77 ms、`flash_attn` 0.59 ms、他 0.93 ms |
| **GPU 実稼働 小計（Busy）** | **~66.0 ms** | **45.16 ms** | **純 AR のハードウェア計算上限 = 22.1 tok/s** |
| SSD I/O 完了待ち（未隠蔽分） | ~88.0 ms | **15.84 ms**（72 GB 時は ~12 ms） | `ffn_shexp` 完了後から `ug_gate_up_miss` 開始までの GPU アイドル |
| Engram／グラフ分割・微小隙間・Sampler | ~26.0 ms | **6.38 ms** | Engram BF16 グラフ分割 1.91 ms、微小隙間 3.10 ms、トークン間 Sampler 等 1.37 ms |
| **合計（1 トークンあたり）** | **~180 ms (5.6 tok/s)** | **67.44 ms (14.83 tok/s)** | 72 GB キャッシュ時（R846a Q10）：**60.1 ms (16.63 tok/s)** |

### 5.3 アブレーションと陰性結果（Negative Results）

#### 5.3.1 単一 UMA ノード（ThinkStation PGX / GB10）での陰性結果

1. **単一 NVMe 先読みの逆効果（R826〜R835）**：ルーター予測精度は 1 層先 0.93 あるが、単一 NVMe では先読み I/O が本番 I/O とキュー競合を起こし、先読みなしが最速だった。
2. **`||down||` ノルムによるスケッチ重み付け（R842）**：相対 L2 誤差差が `0.0005` に留まり不採用。
3. **精度下限の境界（R845b・R847a・R848a）**：`D=192`（7/9）、境界 4 層 Q4_K 化＋`M=512`（6/9）、`M=640`（7/9）はいずれも品質を損ねた。**境界 4 層 Q8_0 維持 ＋ $M=768$ ＋ $M_{\text{demand}}=256$（重み比例）** が安全な下限である。
4. **ゼロコピー DMA の優位（R846a vs R848a）**：72 GB 巨大ページ `s.arena` への直接 `O_DIRECT`（`7.27 µs/read`）は固定バッファ＋`memcpy`（`9.16 µs/read`）より **26% 高速**。
5. **Pass 1 における `atomicAdd` 競合（R847c）**：miss 1 本ごとのグローバル `atomicAdd`（`FAST_PASS1=1`）は L2 競合を招き `12.10 tok/s` へ低下。従来のブロック縮約（`R846a`, `14.59 tok/s`）が **+20.6% 高速**。
6. **n-gram 投機デコードの不適合（R847b）**：受理率 26.0%・区間 CUDA Graph 再キャプチャ 451 回により `14.59 -> 13.37 tok/s` へ悪化。
7. **公式版 DSpark 再蒸留と GB10 実推論ボトルネック（R849・R849a）**：`dspark_distill_r849.py` による 7.7 分の単一ノード蒸留（GPU 42.8 GB）で held-out `slot_top1` は **27.3% → 58.2%**、`mean_accepted` は **0.359 → 1.180** へ大幅改善した。しかし GB10 単体での実推論（`R849a`, `n_max=2`, 64 GB キャッシュ）は **12.04 tok/s（最高 14.95 tok/s）** に留まった。プロファイルにより原因を 3 点に完全特定した：(a) draft と verify が交互に走ることで区間 CUDA Graph が **1,666 回再キャプチャ＋6,259 回直接実行**（`R846a` は 73/211 回）された、(b) 3 トークン検証で層あたり SSD リードが **63 → 220 本（3.5 倍）** に増加した、(c) `unit_gpu` カーネルが $T=3$ 間で同一ユニットの LPDDR5X 重み読込を重複排除していない。

#### 5.3.2 異種マルチ GPU PC（Node-B）での陰性結果

8. **CPU-Expert DSpark および低ランク `int8 r=16`（R817）**：11-GPU で DSpark の expert を CPU に逃がすと `14.86 tok/s` と純 AR（`20.05 tok/s`）より遅く、また `int8 r=16, K=256` は 76.59 tok/s に達する一方で品質ゲートに失敗した。
9. **OCuLink 混載環境での 128 ストリーム同時ピーク電力耐性（R850b）**：`R850b` は `1/4/16/64` ストリームで全問 PASS・安定動作したが、128 ストリーム同時処理の連続フル負荷時には特定ポートの V100 で `Xid 79 (GPU has fallen off the bus)` が再現した。異種 OCuLink 構成では電力上限・配線余裕を踏まえた運用並列度設計（例：64 ストリーム以下または電力制限併用）が重要である。

### 5.4 異種 11-GPU + DRAM（Node-B）および RTX 3090 単体 + DRAM + SSD の最終結果

| 構成・実験 ID | ハードウェア | 条件 | 単一チャット (`1 stream`) | 同時並列サービング (合計) | 品質ゲート |
|---|---|---|---:|---:|---|
| R781e / `r817-b1-nodraft` | 異種 11-GPU + DRAM | 純 AR（Hot VRAM + Cold DRAM） | **20.05〜25.05 tok/s** (`C=4`: 30.57) | `C=16 / 64 / 128`: **57.46 / 58.56 / 66.54 tok/s** | **PASS (`391`/`水`)** |
| **R850b-conc（推奨多ユーザー）** | **異種 11-GPU + DRAM** | **`int4 r=32 K=768` VRAM + DRAM Cold Unit-MoE** | **18.93 tok/s** (`C=4`: 30.58) | **`C=16 / 64`: 49.41 / 61.64 tok/s (+5.3% vs R781e)** | **PASS (`391`/`水`)** |
| R850a-vram-d2 | 異種 11-GPU + DRAM | **100% 3090×2 VRAM 常駐 DSpark** (`n_max=2`, `COLD_CACHE=256 MB`) | **22.80〜23.67 tok/s** (`width_real`, 長文 16.31) | `C=4`: 22.19 tok/s | **PASS (`391`/`水`)** |
| R850b-chat-d2 | 異種 11-GPU + DRAM | `int4 r=32 K=768` Unit-MoE + 3090×2 VRAM DSpark | **21.20〜22.61 tok/s** (`width_real`, 長文 16.45) | `C=4`: 22.51 tok/s | **PASS (`391`/`水`)** |
| R817 (比較・不採用) | 異種 11-GPU + DRAM | `int8 r=16 K=256` Hot のみ | — | `C=16 / 64 / 128`: 61.96 / 68.98 / 76.59 tok/s | **FAIL (`r=16` 不足)** |
| **R805（3090 単体最良）** | **RTX 3090 ×1 + 55 GB DRAM + SSD** | CPU 駆動ユニットストリーミング（DSpark なし） | **8.38 tok/s 平均**（最高 **9.70 tok/s**） | — | **10/10 全問正解** |
| R806 | RTX 3090 ×1 + 55 GB DRAM + SSD | ユニットストリーミング + 3090 VRAM DSpark | **4.33 tok/s 平均**（最高 6.9 tok/s） | — | **9/9 全問正解** |

特筆すべき点として、`R850a` では `GGML_CUDA_HOST_COLD_CACHE_MB` が各 3090 上で `gate/up`・`down` 別に確保されていた（計 8 GB）構造を特定し `2048 -> 256 MB` へ縮小することで、7.6 GB の DSpark を 2 枚の RTX 3090 VRAM へ 100% 常駐させた（CPU-expert DSpark 比 **+9.8%**）。また `R850b` では `int4` 対称 SVD スケッチにより V100 上で `rank=32, K=768` を実現し、R817 で崩れた品質を完全回復した上で 64 ストリーム同時サービングにおいて `R781e`（58.56 tok/s）を **+5.3% 上回る 61.64 tok/s** を達成した。

---

## 6. 考察：屋根線分析と異種クラスタへの拡張・v2 展望

### 6.1 単一ノード UMA の物理屋根線と v2 課題
`prof-r846` が示した通り、GB10 単体における純 AR の GPU 実稼働は **45.16 ms/token（22.1 tok/s 天井）** であり、単一 NVMe の未隠蔽末尾遅延（12〜15.8 ms/token）を加えた実効天井に対して `R846a`（14.59〜16.63 tok/s）は **70〜80%** に達している。また `R849a` の診断から、単一ノード投機デコードで純 AR の天井を超えるには **(1) draft 用と verify 用（固定 $T=3$）の 2 スロット区間 CUDA Graph キャッシュ**、および **(2) `ug_gate_up`/`ug_down_mxfp4` のバッチ和集合重複排除** が必須要件であることが明確になった。

### 6.2 異種 GPU・小規模研究室クラスタへの拡張性
層＋Hot Expert 配置における GPU 境界転送量は約 10 KB/token に過ぎない。したがって、均質な NVLink を必要とする TP とは異なり、世代や VRAM 容量の異なる GPU を混載したマシンはもちろん、大学研究室の既存 PC 群を 10GbE や Thunderbolt で連結した 2〜16 ノード環境でも、各ノードのメモリ容量に応じた層／Hot Expert 配置により通信ボトルネックを抑えたまま多ユーザー同時処理スループットを伸ばせる。

### 6.3 次期ロードマップ（KISNnoichigeki v2）
v1 で実証した単一 RTX 3090（`R805`: 8.38 tok/s）は旧世代の CPU 駆動経路であった。**KISNnoichigeki v2** では、GB10 で完成した GPU 直接駆動 8 KB MXFP4-down エンジン・Engram Direct・区間 CUDA Graph をディスクリート GPU（例：RTX 3090 単体 936 GB/s）へ移植し、**VRAM Hot キャッシュ → Pinned Host DRAM キャッシュ → 高速 Gen5 / RAID0 NVMe の 3 階層ストリーミング** として統合する計画である。

---

## 7. 関連研究との比較および新規性の位置づけ（Related Work & Novelty）

本研究は、モデル構造そのものを刷新してゼロから再学習する研究（例：階層型自己回帰アーキテクチャ **PHOTON**［arXiv:2512.20687］等）とは**直交（補完関係）**にあり、**公開済みの 510 GB 既存スパース MoE モデルを一切再学習せず、既存の小メモリ・異種ハードウェアで実用速度へ引き上げる推論ランタイム・ストレージ協調設計（Systems for ML）**に位置づけられる。

| 手法・システム | 対象モデル／学習要否 | オフロード粒度 | 主な対象ハードウェア | 本研究との決定的な違い |
|---|---|---|---|---|
| **PHOTON**（arXiv:2512.20687） | 階層型新構造（フルスクラッチ学習） | モデル構造の変更 | GPU 全載せ想定 | モデル設計側であり、既存 510 GB 重みの SSD 推論とは直交・補完関係 |
| **PowerInfer / PowerInfer-2** | Dense（主に ReLU 系、小型予測器を事前学習） | ニューロン／クラスタ単位 | 単一 GPU / エッジ Flash | ReLU 活性スパース性と事前学習予測器前提。SwiGLU 384-expert MoE にはそのまま適用不可 |
| **MoE-Infinity / Mixtral-Offloading / Fiddler** | 既存 MoE（再学習不要） | **Expert 丸ごと単位** | ホスト RAM ↔ GPU VRAM | Expert 内部の 2,304 ニューロンを全量転送・計算するため、510 GB・単一 NVMe で帯域律速 |
| **Strata** | 既存 MoE（再学習不要） | **Expert 丸ごと単位**（4 KB 整列連続ファイル） | 3 階層（VRAM/RAM/NVMe） | Expert 塊の連続リード＋多層先読みが軸。単一 NVMe の細粒度ユニット単位では先読みが競合 |
| **vLLM / SGLang / DeepEP** | 既存 MoE（データセンター用途） | Tensor / Expert Parallelism | 均質 8×H100 + NVLink | NVLink 900 GB/s 前提。PCIe Gen3 x4 異種マルチ GPU や単一 UMA 機での 510 GB 推論は対象外 |
| **KISNnoichigeki（本研究）** | **公開済み 510 GB MoE（再学習不要）** | **FFN ニューロン（ユニット）単位** | **単一 117 GiB UMA / 単一 3090+SSD / 異種 11-GPU（PCIe Gen3 x4）** | **8 KB ページ整列ゼロコピー DMA・学習不要 SVD（`int4`/`dp4a`）・区間 Graph・異種配置の協調設計** |

---

## 8. 結論（Conclusion）

本研究では、既存ハードウェア資源の有効活用を目標に、510 GB 級の DeepSeek-V4.1-Flash-1017（GB10 では公式 MXFP4 版、Node-B では同一構造の IQ3 量子化版）を再学習なしで実用駆動する推論ランタイム **KISNnoichigeki** を設計・実装し、2 系統のローカル環境で体系的に評価した。

**単一 UMA ワークステーション（Lenovo ThinkStation PGX 1 TB / NVIDIA GB10）** では、ユニット単位ストリーミング・8 KB ページ整列 MXFP4-down ゼロコピー DMA・Engram Direct・2-phase 共有 Expert オーバーラップ・区間 CUDA Graph・境界層 Q8_0 維持の協調設計により、純 AR 速度を **3.3 tok/s → 14.59 tok/s 平均／16.63 tok/s 最高（9/9 正解、物理屋根線の 70〜80%）** まで引き上げた。

**異種マルチ GPU ＆ 単体 GPU PC（Threadripper PRO 3945WX + 2× RTX 3090 + 9× V100 PCIe Gen3 x4 + 128 GiB DDR4）** では、層＋Hot Expert 配置と `int4` 対称 SVD スケッチ＋DRAM Cold Unit-MoE により **単一対話 20.05〜25.05 tok/s・64 ストリーム 61.64 tok/s（`R850b` +5.3%、品質 PASS）・128 ストリーム 66.54 tok/s（`R781e`）** を、また同一 PC 上の **RTX 3090 単体＋55 GB DRAM＋SSD** でも **8.38 tok/s 平均（10/10 正解）** を実証した。

---

## 9. 謝辞（Acknowledgements — Vibe Coding Provenance）

本ソフトウェアシステムは、著者のアーキテクチャ方針・ハードウェア選定・実験仮説および品質検証のもと、**完全に vibe coding によって構築されました**。開発の初期基盤から最終的な最適化・検証・公開に至るまで協働した 3 つの AI コーディングエージェント、ならびに基盤オープンソースプロジェクトに深く感謝いたします：

1. **OpenAI Codex**：本システムの大部分となる初期基盤（Strata ホスト／CPU／GPU オフロード、異種マルチ GPU 配置とコールド重みキャッシュ、初期ユニット単位 SVD ストリーミング、Engram Direct の基礎、ならびに膨大な自動評価基盤）を構築しました。
2. **Anthropic Claude**：開発中盤におけるアーキテクチャ探索、異種マルチ GPU パイプラインの洗練、デバッグおよび最適化の反復に貢献しました。
3. **Google DeepMind Antigravity（Gemini）**：開発終盤の統合最適化・解析・公開フェーズ（GB10 の 8 KB ゼロコピー DMA `R846a`、公式版 DSpark 再蒸留とボトルネック診断 `R849a`、異種 11-GPU 向け `int4` 対称 SVD スケッチ＋DRAM Cold Unit-MoE `R850a`/`R850b`、Open WebUI 対話サーバー統合、技術ポスター・論文執筆、コード可読性整備および公開パッケージング）を担当しました。
4. **オープンソースコミュニティ**：基盤推論エンジン [`llama.cpp` / `ggml`](https://github.com/ggml-org/llama.cpp) の開発者各位、およびオープンウェイトモデル **DeepSeek-V4.1-Flash-1017** の公開に謝意を表します。

---

## 付録 A：主要実装ファイル一覧

初めてソースコードを読む方は [`docs/CODE_GUIDE.md`](../docs/CODE_GUIDE.md) から参照してください。

- Engram Direct `O_DIRECT + io_uring` パッチ：[`patches/gb10/apply_engram_direct_r841.py`](../patches/gb10/apply_engram_direct_r841.py)
- 2-phase 共有 expert オーバーラップ パッチ：[`patches/gb10/apply_overlap_shexp_r842.py`](../patches/gb10/apply_overlap_shexp_r842.py)
- 区間 CUDA Graph キャプチャ＆リプレイ パッチ：[`patches/gb10/apply_segment_graph_r843.py`](../patches/gb10/apply_segment_graph_r843.py)
- 境界層 Q8_0 維持＋Q4_K 混合精度変換：[`patches/gb10/requant_mix_r843.py`](../patches/gb10/requant_mix_r843.py)
- 8 KB 整列 MXFP4-down パック再量子化＆単体テスト：[`patches/gb10/repack_down_mxfp4_r844.py`](../patches/gb10/repack_down_mxfp4_r844.py)・[`patches/gb10/test_down_mxfp4_r844.cu`](../patches/gb10/test_down_mxfp4_r844.cu)
- Router 重み比例 `M_demand`・`dp4a`・8 KB DMA エンジン：[`patches/gb10/apply_r845_wdemand.py`](../patches/gb10/apply_r845_wdemand.py)・[`patches/gb10/unit_gpu_r845.cu`](../patches/gb10/unit_gpu_r845.cu)
- 異種マルチ GPU `int4` 対称 SVD スケッチ＋DRAM Cold Unit-MoE ＆単体テスト：[`patches/multi_gpu/unit_moe_r850.cu`](../patches/multi_gpu/unit_moe_r850.cu)・[`patches/multi_gpu/gen_cold_inv_r850.py`](../patches/multi_gpu/gen_cold_inv_r850.py)・[`patches/multi_gpu/test_unit_moe_int4_r850.cu`](../patches/multi_gpu/test_unit_moe_int4_r850.cu)
- 公式版 DSpark 再蒸留パイプライン：[`scripts/dspark_distill_r849.py`](../scripts/dspark_distill_r849.py)
- 実用チャットサーバー起動スクリプト・Open WebUI プロキシ：[`scripts/serve_gb10_webui.sh`](../scripts/serve_gb10_webui.sh)・[`scripts/serve_multigpu_webui.sh`](../scripts/serve_multigpu_webui.sh)・[`scripts/kisn_webui_proxy.py`](../scripts/kisn_webui_proxy.py)
