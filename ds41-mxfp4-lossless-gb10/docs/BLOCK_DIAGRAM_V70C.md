# 1× DGX Spark GB10 — Pure MXFP4 100% Lossless (`v7.0c` → `20 tok/s`) ブロックダイアグラム

## 1. 全体アーキテクチャ（初回セルフプロファイラ → `'ASCH'` コンパイラ → 推論ランタイム）

```mermaid
flowchart TB
    subgraph BOOT["① 初回起動・オフライン最適化パス（100% ロスレス検証済みのみ採用）"]
        SP["First-Run Self-Profiler (v7.0c)\n- NVMe O_DIRECT 実効帯域測定\n- Fused FP32 カーネル ctas∈{4,8,16,24,32} 掃引\n- スカラー厳密参照と照合 (max_abs_err=1.49e-8)"]
        HW["automaton_hw_profile_v70.json\n(GPU=GB10 sm_121, 151.2 GiB/s @ ctas=16,\n m=2: 122 GiB/s, m>=3 スピル自動除外)"]
        MP["Model Layer Profile\n(DS41 40L / NemoChonk 36L /\n LingSante 68L / Kimi 92L)"]
        COMP["Automaton Scheduler Compiler (4 Passes)\nPass 1: Kernel Dispatch LUT [m=1..32]\nPass 2: 層別不均等枠 + CLOCK init_ref (BOOST/SHRINK)\nPass 3: 空白窓・Rank-64 先読み状態遷移表\nPass 4: 'ASCH' v1 バイナリ出力 (460〜908 B)"]
        ASCH["automaton_schedule.asch\n(492 B 固定長バイナリ)"]
        SP --> HW --> COMP
        MP --> COMP --> ASCH
    end

    subgraph MEM["② 128 GiB 統合メモリ (LPDDR5X UMA, Swap = 0 B)"]
        SPINE["llama.cpp Spine / Attention / SharedExp\n+ DSpark Q2_K ドラフタ (tc=2..6 投機検証)"]
        POOL["Static ExactPool (93.5〜94.5 GiB)\n- 5,205〜5,376 slots × 18 MiB (無改変 MXFP4)\n- 起動時 'HOTM' 上位 3,200 枠プリロード\n- 2-bit CLOCK 保護 (BOOST=3 / NEUTRAL=2 / SHRINK=1)"]
        NVME["内蔵 Gen4 NVMe (271 GiB MXFP4 Pack)\n- 100% Read-Only (O_DIRECT io_uring)\n- 4.5〜4.8 GiB/s 実効読込"]
    end

    subgraph EXEC["③ 1 ステップ実行エンジン (L00 → L39 → Wrap Gap)"]
        CPU["Grace CPU Fast-Group (同期撤廃)\n- top-k IDs を m 別グループ化\n- 32 B/expert FusedExpertJob (Pinned Bank)"]
        AUT["Product Automaton Runtime\n- 'ASCH' 計画を O(1) 参照\n- ライブ wrap_gap / reap(<=5ms) で k を閉ループ制御"]
        HIT["GPU Hit 実行 (Overlap)\n- m=1..2: kernel_mxfp4_expert_fused_v70\n  (FP32 __shfl_sync, ctas=16, 151 GiB/s)\n- m>=3: tc16_v6 (TensorCore 経路)"]
        MISS["Async Hit || Miss パイプライン\n- Hit 演算の裏で io_uring 4本バッチ先読み\n- 完了バッチから即 Fused/TC 起動"]
        GAP["空白窓先読み (L39 → L00 Wrap Gap ~22ms)\n- DSpark ドラフト＋lm_head の裏で\n  pf_ring から次ステップ候補を非同期プリフェッチ"]
    end

    ASCH -->|"O(1) 起動ロード"| AUT
    SPINE -->|"Router top-8 IDs"| CPU
    AUT --> CPU
    CPU -->|"Hit (32B Job)"| HIT
    CPU -->|"Miss (io_uring)"| MISS
    POOL <-->|"Zero-Copy UMA 読込"| HIT
    NVME -->|"O_DIRECT io_uring"| MISS
    MISS -->|"Admit (CLOCK init_ref)"| POOL
    NVME -->|"pf_ring (reap=2.7ms)"| GAP
    GAP -->|"Preload"| POOL
    HIT -->|"d_out (100% Lossless FP32)"| SPINE
    MISS -->|"d_out"| SPINE
```

## 2. 1 ステップ（`tc=4..6`）の時間内訳と `20 tok/s` への次段アップグレード（`v7.1`）

```mermaid
flowchart LR
    subgraph NOW["現状 v7.0c (WARM 平均 9.76 / ピーク 11.97 tok/s)"]
        N1["Wrap Gap\nlm_head+DSpark\n~22 ms"]
        N2["40×Attn+Spine\n~15〜30 ms"]
        N3["GPU Hit/Miss 演算\nFused 151 GiB/s\n~70〜100 ms"]
        N4["同期 Miss NVMe I/O\n(18〜38 misses/step)\n~70〜140 ms ★最大ボトルネック"]
        N1 --> N2 --> N3 --> N4
    end

    subgraph NEXT["次段 v7.1 設計 (目標 18〜20+ tok/s 100% Lossless)"]
        V1["Wrap Gap\n(裏で L00/L01 先読み)\n~20 ms"]
        V2["40×Attn + Lock-Free\nL→L+1 非同期先読み\n(cudaStreamSynchronize 撤廃)"]
        V3["Fused Kernel 200+ GiB/s\n(double-buffered uint4 +\n2-expert/CTA 最適化)\n~55〜70 ms"]
        V4["io_uring_register_buffers\n+ 常駐 I/O ワーカで\nMiss I/O の 60〜80% を隠蔽\n~25〜45 ms"]
        V1 --> V2 --> V3 --> V4
    end
```

## 3. マルチレーン・タイミングチャート（CPU / GPU / NVMe Main / NVMe Gap Prefetch）

```mermaid
sequenceDiagram
    participant CPU as Grace CPU (Fast-Group / Automaton)
    participant GPU as GB10 GPU Stream (LPDDR5X 151→220 GiB/s)
    participant IO as NVMe io_uring (Main Miss Ring)
    participant PF as NVMe pf_ring (Gap Prefetch Ring)

    Note over CPU,PF: === Layer L_i 実行ウィンドウ (1 層あたり ~5〜9 ms) ===
    GPU->>CPU: Attn + SharedExp + Router完了 -> top-8 IDs D2H (★同期点: ids_sync)
    CPU->>CPU: Fast-Group + Hit/Miss 判定 (0.1ms)
    par Hit 演算 || Miss I/O オーバーラップ
        CPU->>GPU: FusedExpertJob (32B) 起動 [m=1..2 Fused / m>=3 TC16]
        CPU->>IO: Miss batch 0 (最大4本, 72MiB) io_uring_submit
    end
    IO-->>CPU: Miss batch 0 完了 (~15ms/4本) ★現状はGPU完了後に待機発生
    par Miss batch 0 演算 || Miss batch 1 先読み
        CPU->>GPU: Miss batch 0 Fused/TC 起動
        CPU->>IO: Miss batch 1 io_uring_submit
    end
    GPU->>GPU: 次層 L_{i+1} Attention + Router 実行

    Note over CPU,PF: === L39 終了 → 次ステップ L00 開始 (Wrap Gap ~22 ms) ===
    par Wrap Gap (lm_head + DSpark Q2_K ドラフト) || 空白窓プリフェッチ
        GPU->>GPU: lm_head + Sampler + DSpark 5トークン生成 (~22 ms)
        CPU->>PF: Automaton 空白窓先読み (wrap_k=2..3 本, 36〜54 MiB)
    end
    PF-->>CPU: L00 入口で reap (実測 2.7 ms, ガード <= 5.0 ms)
```

