# KISN 行列埋め込みオートマトン（GPU・FPGA 向け）

[🇬🇧 English](README.md) · [KISNnoichigeki トップへ戻る](../README_JA.md)

**`kisn-matrix-automaton`** は、`ECC-KTR4` の決定論的 Product Automaton（構文・数値・反復検知状態遷移＋マージン＆被曝 HARQ ゲート＋4 分野 MoE ルータバイアス）を、**分岐ゼロの 3 層密行列（合計 `3,661` パラメータ＝FPGA Q8.8 でわずか `7.15 KiB`）** へ 100% 厳密コンパイルするコンパイラ・睡眠学習器・CUDA カーネル・合成可能 SystemVerilog RTL の一式です。

### 主な特徴
1. **カーネルから `if/else` が消滅**:
   - **GPU ([kisn_matrix_automaton_kernel.cu](cuda/kisn_matrix_automaton_kernel.cu))**: たった 1 ブロック（64 スレッド・Shared Memory 完結・ワープ分岐ゼロ・CPU 同期ゼロ・CUDA Graph 対応）。
   - **FPGA ([kisn_matrix_automaton.sv](rtl/kisn_matrix_automaton.sv))**: 固定の Q8.8 DSP48 MAC＋ReLU 回路と `7.15 KiB` BRAM（36Kb BRAM 2 ブロック以内）のみ。MMIO 書込ポート経由で重みを差し替えるだけで、**FPGA の再合成ゼロでルール変更・睡眠学習を反映**できます。
2. **通常のモデルバイナリ（`.npz` / `.safetensors` / `.mem`）として配布可能**:
   - 状態空間の直交回転（$Q^\top Q = I$）＋隠れ層置換＋正対角スケーリングにより、外から見ても人間には読めない連続密行列になりつつ、数学的には **100.00% 厳密一致** で動作します。
3. **自己修復デジタルアトラクタ**:
   - 状態空間に `clip(2z - 0.5, 0, 1)` のデジタル修復段を組み込んでいるため、FPGA の 16-bit Q8.8 固定小数点で何百ステップ連続再帰しても **状態ドリフト完全ゼロ** です。

### Gate-1 実証結果（`python3 tests/test_matrix_automaton_gate1.py`）
- **`[PASS 1/4]` 全 3,840 点グリッド検証**: **FP32 = `100.00%`・FPGA Q8.8 = `100.00%` 一致**
- **`[PASS 2/4]` 204 ステップ連続再帰**: **FP32・FPGA Q8.8 とも状態ドリフト 0**
- **`[PASS 3/4]` モデルバイナリ＋FPGA BRAM `.mem` 出力**: `3,661` パラメータ = **`7.15 KiB` (Q8.8)**
- **`[PASS 4/4]` Phase-2 睡眠フェーズ微分可能適応**: HARQ F1 **`0.8415 → 0.9928`**、誤発火 FP **`51 → 0`**（状態遷移 100% 無傷）
