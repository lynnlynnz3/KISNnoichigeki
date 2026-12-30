// ============================================================================
// sd_early_la.cuh
//
// Route A: Early-Layer (L05 -> L25..39) Rank-64 Matrix Lookahead Predictor
//   - Loads compact 'ER64' asset (~10.1 MiB GPU):
//       U_flat [H, n_tgt * rank] FP16
//       V_all  [n_tgt, E, rank]  FP16
//       b_all  [n_tgt, E]        FP32
//   - Fires once at Layer 5 (20-34 layers ahead!) in ~50 us:
//       1) RMS-normalize d_x_f32 [M, H] -> d_x_h [M, H] FP16
//       2) Single cuBLAS GEMM: Z [M, n_tgt*rank] = X_h @ U_flat
//       3) Fused kernel (n_tgt blocks x 128 thr): score each cold expert
//          (slot_table[tl*E + e] < 0) with max_m sigmoid(z @ V + b) >= thresh,
//          emit top cold (tgt_il, eid) pairs into mapped doorbell!
//   - Automatically zero-cost when 100% resident (skipped by caller).
// ============================================================================
#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace sd_gpu {

constexpr uint32_t kEarlyLaMagic = 0x34365245u; // 'ER64'
constexpr int kEarlyLaMaxEmit    = 24;

struct alignas(64) EarlyLaDoorbell {
    int32_t count;
    int32_t tgt_layer[kEarlyLaMaxEmit];
    int32_t exp_id[kEarlyLaMaxEmit];
    float   score[kEarlyLaMaxEmit];
};

namespace early_la_detail {

__global__ void kernel_early_rmsnorm_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    int M, int H) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const float* row = src + static_cast<size_t>(m) * H;
    __half* out = dst + static_cast<size_t>(m) * H;
    float s = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        const float v = row[i];
        s += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = s;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += sm[w];
        sm[0] = rsqrtf(tot / static_cast<float>(H) + 1e-6f);
    }
    __syncthreads();
    const float inv = sm[0];
    for (int i = tid; i < H; i += blockDim.x) {
        out[i] = __float2half(row[i] * inv);
    }
}

// 1 block per target layer (tl = tgt_begin .. tgt_end-1), 128 threads/block.
// Evaluates all E=384 experts for M<=6 tokens, emits cold misses with prob >= thresh.
__global__ void kernel_early_score_and_collect(
    const float* __restrict__ Z,          // [M, n_tgt * rank] row-major
    const __half* __restrict__ V_all,     // [n_tgt, E, rank]
    const float* __restrict__ b_all,      // [n_tgt, E]
    const int32_t* __restrict__ slot_tbl, // [L * E]
    EarlyLaDoorbell* __restrict__ db,
    int M, int tgt_begin, int n_tgt, int E, int rank, float logit_thresh) {

    const int ti = blockIdx.x;
    if (ti >= n_tgt) return;
    const int tl = tgt_begin + ti;
    const int tid = threadIdx.x;
    const int32_t* layer_slots = slot_tbl + static_cast<size_t>(tl) * E;

    __shared__ float s_z[8 * 64]; // M <= 8, rank <= 64
    const int m_use = (M < 8) ? M : 8;
    for (int i = tid; i < m_use * rank; i += blockDim.x) {
        const int m = i / rank;
        const int r = i - m * rank;
        s_z[m * rank + r] = Z[static_cast<size_t>(m) * (n_tgt * rank) + ti * rank + r];
    }
    __syncthreads();

    for (int e = tid; e < E; e += blockDim.x) {
        if (layer_slots[e] >= 0) continue; // Already resident -> zero wasted I/O!
        const __half* ve = V_all + (static_cast<size_t>(ti) * E + e) * rank;
        const float bias = b_all[static_cast<size_t>(ti) * E + e];
        float max_logit = -1e30f;
        for (int m = 0; m < m_use; ++m) {
            float dot = bias;
            const float* zm = s_z + m * rank;
            for (int r = 0; r < rank; ++r) {
                dot = fmaf(zm[r], __half2float(ve[r]), dot);
            }
            if (dot > max_logit) max_logit = dot;
        }
        if (max_logit >= logit_thresh) {
            const int idx = atomicAdd(&db->count, 1);
            if (idx < kEarlyLaMaxEmit) {
                db->tgt_layer[idx] = tl;
                db->exp_id[idx]    = e;
                db->score[idx]     = 1.0f / (1.0f + __expf(-max_logit));
            }
        }
    }
}

} // namespace early_la_detail

class EarlyLookaheadPredictor {
public:
    EarlyLookaheadPredictor() = default;
    ~EarlyLookaheadPredictor() { destroy(); }

    EarlyLookaheadPredictor(const EarlyLookaheadPredictor&) = delete;
    EarlyLookaheadPredictor& operator=(const EarlyLookaheadPredictor&) = delete;

    void destroy() {
        if (cublas_ != nullptr) { cublasDestroy(cublas_); cublas_ = nullptr; }
        if (ev_done_ != nullptr) { cudaEventDestroy(ev_done_); ev_done_ = nullptr; }
        if (m_db_ != nullptr) { cudaFreeHost(m_db_); m_db_ = nullptr; d_db_ = nullptr; }
        if (d_u_ != nullptr) { cudaFree(d_u_); d_u_ = nullptr; }
        if (d_v_ != nullptr) { cudaFree(d_v_); d_v_ = nullptr; }
        if (d_b_ != nullptr) { cudaFree(d_b_); d_b_ = nullptr; }
        if (d_xh_ != nullptr) { cudaFree(d_xh_); d_xh_ = nullptr; }
        if (d_z_ != nullptr) { cudaFree(d_z_); d_z_ = nullptr; }
        loaded_ = false;
    }

    bool load(const std::string& path, float prob_thresh = 0.72f) {
        destroy();
        FILE* fp = std::fopen(path.c_str(), "rb");
        if (!fp) {
            std::fprintf(stderr, "[sd_early_la] ERROR: cannot open %s\n", path.c_str());
            return false;
        }
        uint32_t hdr[8] = {};
        if (std::fread(hdr, sizeof(uint32_t), 8, fp) != 8 || hdr[0] != kEarlyLaMagic) {
            std::fclose(fp);
            std::fprintf(stderr, "[sd_early_la] ERROR: bad ER64 header in %s\n", path.c_str());
            return false;
        }
        anchor_layer_ = static_cast<int>(hdr[2]);
        tgt_begin_    = static_cast<int>(hdr[3]);
        tgt_end_      = static_cast<int>(hdr[4]);
        H_            = static_cast<int>(hdr[5]);
        E_            = static_cast<int>(hdr[6]);
        rank_         = static_cast<int>(hdr[7]);
        n_tgt_        = tgt_end_ - tgt_begin_;
        prob_thresh_  = prob_thresh;
        logit_thresh_ = std::log(prob_thresh / (1.0f - prob_thresh));

        const size_t u_elems = static_cast<size_t>(H_) * n_tgt_ * rank_;
        const size_t v_elems = static_cast<size_t>(n_tgt_) * E_ * rank_;
        const size_t b_elems = static_cast<size_t>(n_tgt_) * E_;
        std::vector<uint16_t> h_u(u_elems), h_v(v_elems);
        std::vector<float>    h_b(b_elems);
        if (std::fread(h_u.data(), sizeof(uint16_t), u_elems, fp) != u_elems ||
            std::fread(h_v.data(), sizeof(uint16_t), v_elems, fp) != v_elems ||
            std::fread(h_b.data(), sizeof(float),    b_elems, fp) != b_elems) {
            std::fclose(fp);
            std::fprintf(stderr, "[sd_early_la] ERROR: truncated ER64 payload\n");
            return false;
        }
        std::fclose(fp);

        if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS ||
            cudaMalloc(&d_u_, u_elems * sizeof(__half)) != cudaSuccess ||
            cudaMalloc(&d_v_, v_elems * sizeof(__half)) != cudaSuccess ||
            cudaMalloc(&d_b_, b_elems * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_xh_, 8u * static_cast<size_t>(H_) * sizeof(__half)) != cudaSuccess ||
            cudaMalloc(&d_z_, 8u * static_cast<size_t>(n_tgt_) * rank_ * sizeof(float)) != cudaSuccess ||
            cudaHostAlloc(&m_db_, sizeof(EarlyLaDoorbell), cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer(&d_db_, m_db_, 0) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_done_, cudaEventDisableTiming) != cudaSuccess) {
            destroy();
            return false;
        }
        cudaMemcpy(d_u_, h_u.data(), u_elems * sizeof(__half), cudaMemcpyHostToDevice);
        cudaMemcpy(d_v_, h_v.data(), v_elems * sizeof(__half), cudaMemcpyHostToDevice);
        cudaMemcpy(d_b_, h_b.data(), b_elems * sizeof(float), cudaMemcpyHostToDevice);
        loaded_ = true;
        const double mib = static_cast<double>(u_elems * 2 + v_elems * 2 + b_elems * 4) / (1024.0 * 1024.0);
        std::printf("[sd_early_la] Loaded Route-A L%02d -> L%02d..L%02d Rank-%d (%.2f MiB GPU, thresh=%.2f)\n",
                    anchor_layer_, tgt_begin_, tgt_end_ - 1, rank_, mib, prob_thresh_);
        return true;
    }

    bool loaded() const { return loaded_; }
    int  anchor_layer() const { return anchor_layer_; }

    // Predicts cold misses for L25..L39 from anchor layer hidden state d_x_f32 [M, H].
    // Returns number of cold (tgt_il, eid) pairs written to out_pairs (sorted by highest score).
    int predict_cold_misses(
        const float* d_x_f32,
        int M,
        const int32_t* d_slot_table,
        cudaStream_t stream,
        std::vector<std::pair<int, int>>& out_pairs,
        int max_emit = 12) {
        out_pairs.clear();
        if (!loaded_ || M <= 0 || M > 8 || d_slot_table == nullptr) return 0;

        // 1) RMSNorm FP32 -> FP16
        early_la_detail::kernel_early_rmsnorm_f32_to_f16<<<M, 256, 0, stream>>>(d_x_f32, d_xh_, M, H_);

        // 2) Single GEMM: Z[M, N] = X_h[M, H] @ U_flat[H, N]  (row-major -> col-major: Z^T = U^T @ X^T)
        // Row-major U_flat[H, N] is col-major [N, H]; row-major X_h[M, H] is col-major [H, M];
        // output col-major [N, M] == row-major Z[M, N]!
        const int N = n_tgt_ * rank_;
        const float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(cublas_, stream);
        cublasGemmEx(cublas_, CUBLAS_OP_N, CUBLAS_OP_N,
                     N, M, H_,
                     &alpha,
                     d_u_, CUDA_R_16F, N,
                     d_xh_, CUDA_R_16F, H_,
                     &beta,
                     d_z_, CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        // 3) Reset count & score cold experts across all n_tgt late layers
        cudaMemsetAsync(&d_db_->count, 0, sizeof(int32_t), stream);
        early_la_detail::kernel_early_score_and_collect<<<n_tgt_, 128, 0, stream>>>(
            d_z_, d_v_, d_b_, d_slot_table, d_db_, M, tgt_begin_, n_tgt_, E_, rank_, logit_thresh_);
        cudaEventRecord(ev_done_, stream);
        cudaEventSynchronize(ev_done_);

        const int cnt = std::min<int>(m_db_->count, kEarlyLaMaxEmit);
        if (cnt <= 0) return 0;

        struct Cand { int tl; int eid; float sc; };
        std::vector<Cand> cands;
        cands.reserve(static_cast<size_t>(cnt));
        for (int i = 0; i < cnt; ++i) {
            cands.push_back({m_db_->tgt_layer[i], m_db_->exp_id[i], m_db_->score[i]});
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            return a.sc > b.sc;
        });
        const int take = std::min<int>(static_cast<int>(cands.size()), max_emit);
        out_pairs.reserve(static_cast<size_t>(take));
        for (int i = 0; i < take; ++i) {
            out_pairs.emplace_back(cands[static_cast<size_t>(i)].tl, cands[static_cast<size_t>(i)].eid);
        }
        return take;
    }

private:
    bool loaded_ = false;
    int anchor_layer_ = 5;
    int tgt_begin_    = 25;
    int tgt_end_      = 40;
    int n_tgt_        = 15;
    int H_            = 5120;
    int E_            = 384;
    int rank_         = 64;
    float prob_thresh_  = 0.72f;
    float logit_thresh_ = 0.944f;

    cublasHandle_t   cublas_  = nullptr;
    __half*          d_u_     = nullptr;
    __half*          d_v_     = nullptr;
    float*           d_b_     = nullptr;
    __half*          d_xh_    = nullptr;
    float*           d_z_     = nullptr;
    EarlyLaDoorbell* m_db_    = nullptr;
    EarlyLaDoorbell* d_db_    = nullptr;
    cudaEvent_t      ev_done_ = nullptr;
};

} // namespace sd_gpu
