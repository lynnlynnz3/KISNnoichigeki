# KISN-SfM-EP — 低通信マルチ V100 (`sm_70`) 並列 Structure-from-Motion エンジン

[🇬🇧 English](README.md) · [⬆️ KISNnoichigeki トップへ戻る](../README_JA.md) · [🎨 `kisn-visual-ep`](../kisn-visual-ep/README_JA.md) · [技術レポート](flashsfm_v100_report.md) · [生ベンチマーク JSON](flashsfm_v100_scaling_20270102.json)

**`kisn-sfm-ep`** は、OCuLink Gen3 x4 (P2P なし・約 `3 GB/s` / GPU) 接続の中古 **Tesla V100-SXM2-16GB (`sm_70`, HBM2 `900 GB/s`, ネイティブ FP64 `7.8 TFLOPS`)** 群で、[FlashSfM](https://github.com/harryzhangzhx/FlashSfM) を低通信・高精度・安全にマルチ GPU 並列実行するための MIT オープンソース汎用エンジンです。

### 主な特徴
- **Volta `sm_70` ネイティブビルド（全カーネルスピル 0 B）**: FlashSfM の全 CUDA カーネルに加え、新規実装した **3D 点分割・ネイティブ FP64 分散 Schur-Complement BA** (`csrc_patch/ba_fp64_dist.cu`) を `sm_70` でスピル完全ゼロでビルド。
- **PCI バス順自動認識＆安全ヘルスフィルタ（GPU 5 常時 0 MiB 保護）**: `CUDA_DEVICE_ORDER=PCI_BUS_ID` で全 GPU を検出し、高温異常カード（例: GPU 5 `0000:41:00.0`）、ECC エラー、バス脱落 (`Xid 79`) カードを自動除外。実行時は **ハードウェア `GPU-UUID` 指定** で `CUDA_VISIBLE_DEVICES` を固定するため、別カード脱落による PCI 番号ズレでも異常 GPU を絶対に触りません。
- **OCuLink 向け低通信 3 ステージ並列設計**:
  1. **Stage 1（画像並列 SIFT）**: 抽出中の GPU 間通信 `0 B`。記述子を `uint8` のまま転送し、`fp16` 比で PCIe 通信量を半減（精度劣化ゼロ）。
  2. **Stage 1.5（分散 $O(N^2)$ 粗投票）**: 上三角タイル行のインタリーブ分割 + `tile=16` で 1 GPU 版とビット一致。
  3. **Stage 2（BFS 局所性分割マッチング＋焦点探索＋5 点 RANSAC）**: 接続グラフ BFS で近接ペアを同一 GPU へ集約し、各 GPU の受信画像率を `34–45%` へ圧縮。焦点探索の通信量は `< 4 KB`。返送は検証済み姿勢 (`60 B/pair`) と GPU 側でスロット済みインライアのみ。
  4. **Stage 3（3D 点インタリーブ分割・ネイティブ FP64 分散 Schur BA）**: V100 の 1:2 FP64 演算器を活かし、下三角パック転送＋ホスト合算 1 本化＋LM 却下/終了時の 0 B スキップを実現。
- **Mac (`192.168.1.7`) ゼロ依存クライアント → Orchestra `4× V100` HTTP サーバ**:
  - Orchestra 側サーバ (`python3 -m kisn_sfm_ep serve`): 既定 `127.0.0.1:18510`、Bearer/`X-Auth-Token` 認証、最大アップロード容量制限、`--idle-release-sec 60` でアイドル時にワーカーを自動終了し、V100 を `36 W @ 1312 MHz` から **`19 W @ 135 MHz` (0 MiB)** へ自動省電力復帰。
  - Mac 側クライアント (`kisn_sfm_client.py`): **Python 3 標準ライブラリのみ（pip 追加ゼロ）** で写真フォルダを送信し、`poses.json` / `transforms.json` / COLMAP `*.txt` + `sparse/0/*.bin` / `metrics.json` を自動展開。

---

### 初学者向けモジュールガイド（読む順番）
1. [`kisn_sfm_ep/topology.py`](kisn_sfm_ep/topology.py): 入口。`nvidia-smi` からの GPU 検出、温度・ECC・バス脱落フィルタ、プリセット (`auto`, `v100_only`, `v100_4`, `max_speed`, `custom`) 計画。
2. [`kisn_sfm_ep/sharding.py`](kisn_sfm_ep/sharding.py): 純 NumPy の BFS 局所性ペア分割（Mac 単体でも実行可能）。
3. [`csrc_patch/ba_fp64_dist.cu`](csrc_patch/ba_fp64_dist.cu) & [`kisn_sfm_ep/distributed_ba.py`](kisn_sfm_ep/distributed_ba.py): Volta FP64 分散 Schur 補行列 BA と通信量計測トラッカー (`CommTracker`)。
4. [`kisn_sfm_ep/engine.py`](kisn_sfm_ep/engine.py): Stage 1〜3 を統合するマルチ GPU FlashSfM パイプライン本体。
5. [`kisn_sfm_ep/server.py`](kisn_sfm_ep/server.py) & [`kisn_sfm_client.py`](kisn_sfm_client.py): アイドル電力解放付き HTTP サーバと Mac 用ゼロ依存クライアント。
6. [`kisn_sfm_ep/benchmark.py`](kisn_sfm_ep/benchmark.py) & [`tests/test_topology_and_sharding.py`](tests/test_topology_and_sharding.py): スケーリング・1× 精度一致・安全検査の自動検証。

---

### Orchestra 実機ベンチマーク結果（`GPU 5 = 0 MiB`, `Swap = 0 B`, `AER = 0`, `最大温度 <= 40°C`）

#### Regime A: Mip-NeRF 360 `garden`（実写 185 枚・`PINHOLE`）

| 構成（クール V100） | SfM 時間 | 倍率 (SfM) | SIFT | Focal | Two-View | BA1+BA2 (FP64) | GPU 間通信 | 登録率 | 再投影誤差 | GT AUC@1/3/5° | 1× 比回転差 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 純正 FlashSfM FP32 (`1×`) | `0.607 s` | — | `0.177 s` | `0.075 s` | `0.043 s` | `0.068 s` (FP32) | `0 MB` | `185/185` | `0.659 px` | `95.46 / 98.49 / 99.09` | — |
| **KISN-SfM-EP FP64 (`1×`)** | `0.630 s` | `1.00×` | `0.176 s` | `0.079 s` | `0.045 s` | `0.106 s` | `0.0 MB` | `185/185` | `0.660 px` | **`96.52 / 98.84 / 99.30`** | `0.0000°` |
| **KISN-SfM-EP FP64 (`2×`)** | `0.546 s` | `1.15×` | `0.089 s` (`1.98×`) | `0.046 s` (`1.73×`) | `0.032 s` (`1.39×`) | `0.100 s` | `253.4 MB` | `185/185` | `0.660 px` | **`96.51 / 98.84 / 99.30`** | **`0.0000°`** |
| **KISN-SfM-EP FP64 (`4×`, 0-3)** | **`0.413 s`** | **`1.53×`** | **`0.048 s` (`3.69×`)** | **`0.027 s` (`2.94×`)** | **`0.021 s` (`2.09×`)** | **`0.087 s` (`1.22×`)** | `371.6 MB` | `185/185` | `0.660 px` | **`96.51 / 98.84 / 99.30`** | **`0.0000°`** |
| **KISN-SfM-EP FP64 (`7×`*)** | `0.412 s` | `1.56×` | **`0.037 s` (`4.76×`)** | **`0.024 s` (`3.12×`)** | `0.050 s` | `0.096 s` | `540.5 MB` | `185/185` | `0.660 px` | **`96.49 / 98.83 / 99.30`** | **`0.0000°`** |

#### Regime B: Tanks & Temples `Courthouse`（大規模実写 1,106 枚・`SIMPLE_RADIAL`・10.9 万 3D 点）

| 構成（Bank 1 V100: `0,1,2,3`） | SfM 時間 | 倍率 (SfM) | SIFT | Vote $O(N^2)$ | Two-View | BA1+BA2 全体 | BA 計算核のみ | 登録率 | 再投影誤差 | GT AUC@1/3/5° | 1× 比回転差 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **KISN-SfM-EP FP64 (`1×`)** | `9.704 s` | `1.00×` | `1.703 s` | `1.532 s` | `0.255 s` | `2.105 s` | `1,829 ms` | `1106/1106` | `0.850 px` | `63.02 / 74.16 / 76.41` | `0.0000°` |
| **KISN-SfM-EP FP64 (`2×`)** | `8.371 s` | `1.16×` | `0.863 s` (`1.97×`) | `0.894 s` (`1.71×`) | `0.187 s` (`1.36×`) | `1.762 s` (`1.19×`) | `923 ms` (`1.98×`) | `1106/1106` | `0.854 px` | `63.70 / 74.39 / 76.54` | `0.0220°` |
| **KISN-SfM-EP FP64 (`4×`)** | **`7.122 s`** | **`1.36×`** | **`0.440 s` (`3.87×`)** | **`0.549 s` (`2.79×`)** | **`0.117 s` (`2.18×`)** | **`1.476 s` (`1.43×`)** | **`502 ms` (`3.65×`)** | `1106/1106` | `0.854 px` | **`74.32 / 86.30 / 88.72`** | `0.0240°` |

#### 実機エンドツーエンド疎通検証（ゼロ依存クライアント → Orchestra `4× V100` HTTP サーバ）
- 認証チェック: 未認証 `/v1/topology` → **`401`**、Bearer 認証 → **`200`**（GPU 5/7/9 を自動除外確認）。
- 実写 `garden` 185 枚 (`185.9 MB`): 初回コールド往復 **`6.30 秒`**、ウォーム再利用往復 **`3.03 秒`**（サーバ SfM 計算 **`0.413 秒`**、`185/185` 登録、`26,510` 3D 点、`0.660 px`、`transforms.json` + COLMAP 10 ファイル展開確認）。
- アイドル解放 (`--idle-release-sec 10`): 12 秒経過後に `worker_alive: false` を実測確認。

### 使い方
```bash
# 1. GPU 自動認識と安全プリセット確認
CUDA_DEVICE_ORDER=PCI_BUS_ID python3 -m kisn_sfm_ep topology

# 2. Orchestra で 4× クール V100 HTTP サーバを起動（アイドル 60 秒で自動省電力解放）
CUDA_DEVICE_ORDER=PCI_BUS_ID python3 -m kisn_sfm_ep serve \
  --host 0.0.0.0 --port 18510 --gpus 0,1,2,3 --preset v100_4 \
  --idle-release-sec 60 --auth-token "$KISN_SFM_AUTH_TOKEN"

# 3. Mac (192.168.1.7) から標準 python3 のみで実行（追加ライブラリ不要）
python3 kisn_sfm_client.py ~/Pictures/my_scene \
  --server http://192.168.100.11:18510 --n-gpus 4 --mode fastest \
  --auth-token "$KISN_SFM_AUTH_TOKEN" --out ./sfm_out
```
