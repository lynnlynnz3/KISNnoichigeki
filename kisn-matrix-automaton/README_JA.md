# KISN 行列埋め込みオートマトン & `kmac` コンパイラ（GPU / FPGA 向け）

[🇬🇧 English](README.md) · 📄 **[論文プレプリント PDF（第2論文）](../paper/KISN_Matrix_Automaton_Preprint.pdf)** · [KISNnoichigeki 日本語ホームへ戻る](../README_JA.md)

**`kisn-matrix-automaton`** は、**人間にも AI にも読み書きしやすい宣言的オートマトン記述言語（`.kma` DSL）** と、それを **人間には読めない 3 層の密な直交回転重み行列バイナリ** へコンパイルする **`kmac` コンパイラ** です（デフォルト ECC-KTR4 で `3,661` パラメータ = **`7.15 KiB` Q8.8**、カスタム 3 段階医療安全ガードで `1,609` パラメータ = **`3.14 KiB` Q8.8 = 36Kb BRAM 1 個**）：

$$h_1 = \text{ReLU}(\tilde{W}_1 x_t + \tilde{b}_1), \qquad h_2 = \text{ReLU}(\tilde{W}_2 h_1 + \tilde{b}_2), \qquad \begin{bmatrix}\tilde{s}_{t+1} \\ g_{\text{harq},t} \\ r_{\text{bias},t}\end{bmatrix} = \tilde{W}_3 h_2 + \tilde{b}_3$$

### ソースは `.kma` で書き、配布・実行は「不透明なモデルバイナリ」で
C 言語を書いて機械語バイナリを配るのと同じように、開発・レビュー・Git diff は読みやすい `.kma` 記述言語（[`examples/ecc_ktr4_default.kma`](examples/ecc_ktr4_default.kma)、[`examples/clinical_dosage_guard.kma`](examples/clinical_dosage_guard.kma)）で行い、`kmac` で **分岐ゼロ・難読化済みの重みバイナリ**（`.npz` / `.safetensors` / FPGA Q8.8 `.mem` ＋ 自動生成 `kisn_kma_dims.h` / `.vh`）へ一発コンパイルします。コンパイラ自身が **全組み合わせ Gate-1（FP32 & FPGA Q8.8 100.00% 一致・200 ステップゼロドリフト）** を自動証明してから出力します。

```bash
# 1. 標準 8 状態 ECC-KTR4 オートマトンをコンパイル（7.15 KiB Q8.8 = 36Kb BRAM 2個）
./kmac compile examples/ecc_ktr4_default.kma -o build/ecc_ktr4

# 2. カスタム 3 段階 HARQ 医療安全ガードをコンパイル（3.14 KiB Q8.8 = 36Kb BRAM 1個）
./kmac compile examples/clinical_dosage_guard.kma -o build/clinical_guard

# 3. 出力バイナリの不透明率・サイズ確認（逆変換鍵 Q_state はバイナリに含まない）
./kmac inspect build/clinical_guard

# 4. 記述言語 vs コンパイル後 FP32 / FPGA Q8.8 のステップ実行比較
./kmac sim examples/clinical_dosage_guard.kma \
  --inputs TEXT,DRUG_TOK,NUMBER,UNIT_TOK,CONTRAINDICATION --margin 0.65
```

### 4 つの技術的ポイント
1. **カーネルから `if/else` 分岐を完全消滅（GPU & FPGA）**：実行時は 3 回の密行列積 + ReLU だけ（`cuda/kisn_matrix_automaton_kernel.cu`：1 CTA、CUDA-Graph 完全対応 / `rtl/kisn_matrix_automaton.sv`：固定 DSP48 MAC 回路）。
2. **「モデル重みバイナリ」としてそのまま配布可能**：Haar ランダム直交行列による状態空間回転（$Q^\top Q = I$）＋ 隠れ層置換 ＋ 正の対角スケーリング（$\text{ReLU}(Dz) = D\,\text{ReLU}(z)$）により、重みの `89〜97%` が連続的な非整数になり人間には読解不能でありながら **数学的に 100.00% 厳密一致**。
3. **自己修復デジタル・アトラクタ（Q8.8 で 200+ ステップ・ドリフトゼロ）**：第 2 層に `clip(2z - 0.5, 0, 1)` を埋め込み、16-bit 固定小数点丸め誤差を毎ステップ `±25%` 耐性で自動吸着。
4. **FPGA 再合成不要の睡眠学習**：FPGA の回路は固定 MAC + MMIO 書き換え可能 BRAM のまま、`sleep_trainer.py` が日中の HARQ 反転ログから重みだけを微調整（F1 `0.8415 → 0.9928`、誤発動 `51 → 0`、状態遷移 100% 保持）して数マイクロ秒で BRAM を差し替え可能。

### 実機検証済み Gate-1（`python3 tests/test_matrix_automaton_gate1.py` — 6/6 PASS）
- **`[PASS 1/6]` 全 3,840 通り網羅テスト**：**FP32 = `100.00%`**、**FPGA Q8.8 = `100.00%`**。
- **`[PASS 2/6]` 204 ステップ連続再帰**：FP32・FPGA Q8.8 ともに **状態ドリフト完全ゼロ**。
- **`[PASS 3/6]` モデルバイナリ＋FPGA BRAM 出力**：`.npz` / `.mem` / C・SV ヘッダ生成確認。
- **`[PASS 4/6]` 睡眠フェーズ微分学習**：F1 **`0.8415 → 0.9928`**、誤発動 **`51 → 0`**、状態遷移 100% 保持。
- **`[PASS 5/6]` `.kma` DSL 標準仕様一致＆ラウンドトリップ**：`ecc_ktr4_default.kma` が 100% 完全一致。
- **`[PASS 6/6]` カスタム 3 段階 `.kma`**（`clinical_dosage_guard.kma`, `13→48→16→9`, **`3.14 KiB` Q8.8**）：FP32 & FPGA Q8.8 `100.0%`、220 ステップゼロドリフト、不正構文エラー検出を確認。

### 実機 NVIDIA DGX Spark (`GB10`, `sm_121a`, CUDA 13.2, `Swap = 0 B`) ベンチマーク
`-Wall -Wextra -Werror` 警告ゼロでビルド・実測（`tests/test_matrix_automaton_gpu.py`、生ログ [`bench_matrix_automaton_dgx_gb10.json`](benchmarks/bench_matrix_automaton_dgx_gb10.json)）：

| `.kma` オートマトン | パラメータ / Q8.8 BRAM | GPU Gate-1 (FP32 & Q8.8) | 固定 1-CTA FP32 | 汎用 `.kma` FP32 | FPGA 互換 Q8.8 GPU | CUDA Graph | 16-Tok 融合ツリー |
|---|---:|---|---:|---:|---:|---:|---:|
| `ecc_ktr4_default` (`17→64→32→13`) | `3,661` (`7.15 KiB`) | **100.0% / 100.0%** (204歩ドリフト 0) | **`5.13 µs`** | `6.24 µs` | `6.15 µs` | **`4.06 µs`** | **`3.07 µs/tok`** |
| `clinical_dosage_guard` (`13→48→16→9`) | `1,609` (`3.14 KiB`) | **100.0% / 100.0%** (204歩ドリフト 0) | — | `4.16 µs` | `5.11 µs` | **`2.91 µs`** | **`1.54 µs/tok`** |

### 本番 552B LLM 統合実証（`DeepSeek-V4.1-Flash` / `1× DGX Spark`, `Swap = 0 B`）
`llama-server` を `LLAMA_KTR4_MATRIX_AUTOMATON=build/ecc_ktr4/kisn_kma_runtime.kmab`（`14.7 KiB` 不透明バイナリ、`Q_state` 鍵はサーバーに一切持たず実行）でライブ稼働させた実測結果（生ログ [`bench_ds41_552b_kma_gpu_dgx.json`](benchmarks/bench_ds41_552b_kma_gpu_dgx.json)）：
- **ライブ生成速度**：**4 問平均 `16.47 tok/s`**（Rust コード **`18.40`**, 医療点滴計算 **`17.88`**, 数学オイラー **`16.70`**, 日本史初回 `12.92`）、**`Swap = 0 B`**。
- **GPU 行列オートマトン駆動の HARQ 修復**：`736` ステップ中 **`32` 回発火（`4.3%`）→ `11` 個の Top-1 トークン誤反転を実修復（修復率 `34.4%`）**、ロールバック失敗 `0`、Exact キャッシュ命中率 `96.5%`、552B 稼働中の純 GPU オートマトン制御時間 **`14.05 µs/step`**。分岐ゼロの 3-GEMM + ReLU だけで `PROSE (0.25,0.00,0.00,0.05)` ↔ `MATH_NUMERIC (0.00,0.10,0.50,0.05)` を自律遷移しながら 552B 推論を制御しました。
