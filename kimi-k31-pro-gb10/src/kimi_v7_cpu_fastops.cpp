// ============================================================================
// KISNnoichigeki V7 — Zero-Copy OpenMP CPU FastOps (`libkimi_v7_cpu_fastops.so`)
// ============================================================================
// 責務 (Responsibility):
//   - Python 推論クライアント (`kimi_v7_inference_proto.py`) の CPU ホットパス
//     (`attn_res_mix` 279 回/round, `rms_norm` 419 回/round) をゼロコピーかつ
//     OpenMP + SIMD で高速実行する C ABI 共有ライブラリを提供する。
//   - `kimi_cpu_attn_res_mix_f32`:
//       `resi_stack` を `np.stack` でコピーせずポインタ配列 (`const float* const*`)
//       から直接読み込み、1 パスで各 `(t, s)` の二乗和と内積を同時計算 → 安定 softmax →
//       重み付き合成をトークン並列実行する。
//   - `kimi_cpu_rms_norm_f32`:
//       任意の `[n_tok, dim]` FP32 連続配列を 2 パス SIMD + OpenMP で RMSNorm する。
//
// 所有権・同期・決定論性 (Ownership / Sync / Determinism):
//   - すべての入出力バッファは呼び出し側が所有し、本ライブラリはヒープ状態を保持しない
//     (完全ステートレス・スレッド安全)。
//   - 各トークン `t` の加算順序 (`d = 0, 4, 8, ...` および `s = 0..n_resi`) が
//     OpenMP スレッド数に依存せず完全固定のため、`bit_diffs == 0` の厳密決定論性を保証する。
//   - `#ifdef _OPENMP` ガードにより、Linux Xeon (`g++ -O3 -march=native -fopenmp -shared -fPIC`)
//     と macOS Clang (`clang++ -std=c++17 -O3 -shared -fPIC`) の双方で警告ゼロビルド可能。
//
// ここでは扱わないこと (Out of Scope):
//   - GPU 線形演算・KV/KDA 状態管理 (`libkimi_v7_fast_engine.so`) および MoE 実行 (`libkimi_v7_moe.so`)。
// ============================================================================

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

// スタック一時領域の安全上限 (Kimi-K3.1: 最大 n_resi+1 = 9, dim = 7168 -> 100% ヒープ確保ゼロ)
constexpr int32_t kMaxStackResiCands     = 64;
constexpr int32_t kMaxStackDimElems      = 16384;
// Pass 2 重み付き合成の L1d キャッシュタイル幅 [float 要素数] (1024 * 4 B = 4 KiB << 32 KiB L1d)
constexpr int32_t kMixTileDims           = 1024;
#ifdef _OPENMP
// OpenMP スレッド起動オーバーヘッドを上回る最小作業量 [float 要素数]
constexpr int64_t kRmsNormOmpMinElems    = 32768;
#endif

// 1 行の二乗和と `score_w` との内積を単一メモリ通過で同時計算する。
// 64 要素ブロック内を 8 レーン独立 `float` 累算 (8 回 FMA/レーン) し、ブロック境界ごとに `double` へ
// 畳み込む 2 段リダクションにより、`-ffast-math` なしでの AVX2 (8x FP32) / NEON (4x FP32) 全幅 SIMD と
// FP64 級精度 (`max_abs < 1e-5`)・完全決定論性 (`bit_diffs == 0`) を同時達成する。
static inline void compute_sq_and_dot_row(
    const float* __restrict__ row,
    const float* __restrict__ score_w,
    int32_t dim,
    double* out_sq_sum,
    double* out_dot) {
    constexpr int32_t kSimdBlockElems = 64;
    double sq_sum = 0.0;
    double dot = 0.0;
    const int32_t dim_blk = dim & ~(kSimdBlockElems - 1);
    int32_t d = 0;
    for (; d < dim_blk; d += kSimdBlockElems) {
        alignas(32) float bsq[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        alignas(32) float bdp[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int32_t b = 0; b < kSimdBlockElems; b += 8) {
            const int32_t base = d + b;
            for (int32_t k = 0; k < 8; ++k) {
                const float x = row[base + k];
                bsq[k] += x * x;
                bdp[k] += x * score_w[base + k];
            }
        }
        sq_sum +=
            ((static_cast<double>(bsq[0]) + static_cast<double>(bsq[1])) +
             (static_cast<double>(bsq[2]) + static_cast<double>(bsq[3]))) +
            ((static_cast<double>(bsq[4]) + static_cast<double>(bsq[5])) +
             (static_cast<double>(bsq[6]) + static_cast<double>(bsq[7])));
        dot +=
            ((static_cast<double>(bdp[0]) + static_cast<double>(bdp[1])) +
             (static_cast<double>(bdp[2]) + static_cast<double>(bdp[3]))) +
            ((static_cast<double>(bdp[4]) + static_cast<double>(bdp[5])) +
             (static_cast<double>(bdp[6]) + static_cast<double>(bdp[7])));
    }
    for (; d < dim; ++d) {
        const double x = static_cast<double>(row[d]);
        sq_sum += x * x;
        dot += x * static_cast<double>(score_w[d]);
    }
    *out_sq_sum = sq_sum;
    *out_dot = dot;
}

static inline double compute_sq_sum_row(const float* __restrict__ row, int32_t dim) {
    constexpr int32_t kSimdBlockElems = 64;
    double sq_sum = 0.0;
    const int32_t dim_blk = dim & ~(kSimdBlockElems - 1);
    int32_t d = 0;
    for (; d < dim_blk; d += kSimdBlockElems) {
        alignas(32) float bsq[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int32_t b = 0; b < kSimdBlockElems; b += 8) {
            const int32_t base = d + b;
            for (int32_t k = 0; k < 8; ++k) {
                const float x = row[base + k];
                bsq[k] += x * x;
            }
        }
        sq_sum +=
            ((static_cast<double>(bsq[0]) + static_cast<double>(bsq[1])) +
             (static_cast<double>(bsq[2]) + static_cast<double>(bsq[3]))) +
            ((static_cast<double>(bsq[4]) + static_cast<double>(bsq[5])) +
             (static_cast<double>(bsq[6]) + static_cast<double>(bsq[7])));
    }
    for (; d < dim; ++d) {
        const double x = static_cast<double>(row[d]);
        sq_sum += x * x;
    }
    return sq_sum;
}

}  // namespace

extern "C" {

// ゼロコピー Cross-Layer Attention Residual Mixing (`kimi-k31.cpp::res_mix` 数値一致)
//   - `resi_ptrs[0..n_resi-1]` および `cur` はすべて C 連続 FP32 `[n_tok, dim]`。
//   - `out` は呼び出し側所有の C 連続 FP32 `[n_tok, dim]` (`out == cur` の in-place 呼び出しも安全)。
//   - 戻り値: `0` = 正常、`-1` = 引数不正。
int32_t kimi_cpu_attn_res_mix_f32(
    const float* cur,
    const float* const* resi_ptrs,
    int32_t n_resi,
    const float* res_norm_w,
    const float* res_proj_w,
    float* out,
    int32_t n_tok,
    int32_t dim,
    float eps) {
    if (!cur || !res_norm_w || !res_proj_w || !out || n_tok <= 0 || dim <= 0 || n_resi < 0) {
        return -1;
    }
    if (n_resi == 0) {
        if (out != cur) {
            std::memcpy(out, cur, static_cast<size_t>(n_tok) * static_cast<size_t>(dim) * sizeof(float));
        }
        return 0;
    }
    if (!resi_ptrs) {
        return -1;
    }

    const int32_t n_cands = n_resi + 1;
    const float* stack_ptrs[kMaxStackResiCands] = {};
    std::vector<const float*> heap_ptrs;
    const float** src_ptrs = stack_ptrs;
    if (n_cands > kMaxStackResiCands) {
        heap_ptrs.resize(static_cast<size_t>(n_cands));
        src_ptrs = heap_ptrs.data();
    }
    for (int32_t s = 0; s < n_resi; ++s) {
        if (!resi_ptrs[s]) return -1;
        src_ptrs[s] = resi_ptrs[s];
    }
    src_ptrs[n_resi] = cur;

    alignas(64) float stack_score_w[kMaxStackDimElems] = {};
    std::vector<float> heap_score_w;
    float* score_w = stack_score_w;
    if (dim > kMaxStackDimElems) {
        heap_score_w.resize(static_cast<size_t>(dim));
        score_w = heap_score_w.data();
    }
    for (int32_t d = 0; d < dim; ++d) {
        score_w[d] = res_norm_w[d] * res_proj_w[d];
    }

    const double inv_dim = 1.0 / static_cast<double>(dim);
    const double eps_d = static_cast<double>(eps);
    const bool alias_cur = (out == cur);

    // `n_tok >= 2` ではトークン単位で OpenMP 並列化し、各コアが `src_ptrs[s][t, :]` を
    // 自身のプライベート L2 キャッシュ (9 × 28 KiB = 252 KiB) 上で Pass 1 -> Pass 2 へ再利用する。
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (n_tok >= 2)
    #endif
    for (int32_t t = 0; t < n_tok; ++t) {
        const size_t row_off = static_cast<size_t>(t) * static_cast<size_t>(dim);
        // Zero-initialize small stack scratch buffers so GCC 14+ `-Werror=maybe-uninitialized`
        // stays clean even when branch analysis cannot prove `n_cands >= 1` across the heap fallback.
        // (小配列をゼロ初期化し、GCC 14 以降の `-Werror=maybe-uninitialized` 誤検知を防ぐ)
        double stack_logits[kMaxStackResiCands] = {};
        float stack_probs[kMaxStackResiCands] = {};
        std::vector<double> heap_logits;
        std::vector<float> heap_probs;
        double* logits = stack_logits;
        float* probs = stack_probs;
        if (n_cands > kMaxStackResiCands) {
            heap_logits.resize(static_cast<size_t>(n_cands));
            heap_probs.resize(static_cast<size_t>(n_cands));
            logits = heap_logits.data();
            probs = heap_probs.data();
        }

        // Pass 1: 各候補 s の RMS 正規化スコアを一括計算
        double max_logit = -1e300;
        for (int32_t s = 0; s < n_cands; ++s) {
            double sq_sum = 0.0;
            double dot = 0.0;
            compute_sq_and_dot_row(src_ptrs[s] + row_off, score_w, dim, &sq_sum, &dot);
            const double rms = std::sqrt(sq_sum * inv_dim + eps_d);
            const double sc = dot / rms;
            logits[s] = sc;
            if (sc > max_logit) {
                max_logit = sc;
            }
        }

        // 数値安定 softmax
        double sum_exp = 0.0;
        for (int32_t s = 0; s < n_cands; ++s) {
            const double ex = std::exp(logits[s] - max_logit);
            logits[s] = ex;
            sum_exp += ex;
        }
        const double inv_sum_exp = 1.0 / sum_exp;
        for (int32_t s = 0; s < n_cands; ++s) {
            probs[s] = static_cast<float>(logits[s] * inv_sum_exp);
        }

        // Pass 2: L1d タイル化重み付き合成 (`out_row[d] = sum_s probs[s] * src_ptrs[s][row_off + d]`)
        // 各 4 KiB タイルを L1d 常駐させたまま全候補 s を固定順加算することで、`dim=7168 (28 KiB)` の
        // L1d 追い出しを排除しつつビット単位の加算順序を 100% 保存する。
        float* __restrict__ out_row = out + row_off;
        if (!alias_cur) {
            const float p0 = probs[0];
            const float* __restrict__ r0 = src_ptrs[0] + row_off;
            for (int32_t d_beg = 0; d_beg < dim; d_beg += kMixTileDims) {
                const int32_t d_end = (d_beg + kMixTileDims < dim) ? (d_beg + kMixTileDims) : dim;
                for (int32_t d = d_beg; d < d_end; ++d) {
                    out_row[d] = p0 * r0[d];
                }
                for (int32_t s = 1; s < n_cands; ++s) {
                    const float ps = probs[s];
                    const float* __restrict__ rs = src_ptrs[s] + row_off;
                    for (int32_t d = d_beg; d < d_end; ++d) {
                        out_row[d] += ps * rs[d];
                    }
                }
            }
        } else {
            // `out == cur` 時の安全経路: 末尾 (`cur`) を先にスケーリングしてから残りを固定順加算
            const float p_last = probs[n_cands - 1];
            for (int32_t d_beg = 0; d_beg < dim; d_beg += kMixTileDims) {
                const int32_t d_end = (d_beg + kMixTileDims < dim) ? (d_beg + kMixTileDims) : dim;
                for (int32_t d = d_beg; d < d_end; ++d) {
                    out_row[d] *= p_last;
                }
                for (int32_t s = 0; s < n_cands - 1; ++s) {
                    const float ps = probs[s];
                    const float* __restrict__ rs = src_ptrs[s] + row_off;
                    for (int32_t d = d_beg; d < d_end; ++d) {
                        out_row[d] += ps * rs[d];
                    }
                }
            }
        }
    }

    return 0;
}

// OpenMP + SIMD 高速 RMSNorm (`[n_tok, dim]` FP32 連続配列、`out == x` の in-place 呼び出しも安全)
//   - 戻り値: `0` = 正常、`-1` = 引数不正。
int32_t kimi_cpu_rms_norm_f32(
    const float* x,
    const float* w,
    float* out,
    int32_t n_tok,
    int32_t dim,
    float eps) {
    if (!x || !w || !out || n_tok <= 0 || dim <= 0) {
        return -1;
    }
    const double inv_dim = 1.0 / static_cast<double>(dim);
    const double eps_d = static_cast<double>(eps);

    #ifdef _OPENMP
    const int64_t total_elems = static_cast<int64_t>(n_tok) * static_cast<int64_t>(dim);
    #pragma omp parallel for schedule(static) if (n_tok >= 2 && total_elems >= kRmsNormOmpMinElems)
    #endif
    for (int32_t t = 0; t < n_tok; ++t) {
        const size_t row_off = static_cast<size_t>(t) * static_cast<size_t>(dim);
        const float* __restrict__ x_row = x + row_off;
        float* __restrict__ out_row = out + row_off;
        const double sq_sum = compute_sq_sum_row(x_row, dim);
        const float inv_rms = static_cast<float>(1.0 / std::sqrt(sq_sum * inv_dim + eps_d));
        for (int32_t d = 0; d < dim; ++d) {
            out_row[d] = (x_row[d] * inv_rms) * w[d];
        }
    }

    return 0;
}

}  // extern "C"
