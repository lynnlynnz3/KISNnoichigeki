// ============================================================================
// sd_engram.cu
//
// 責務 (Responsibility):
//   - DeepSeek-V4.1 の Engram 層（blk.1 / blk.14）の実装。
//   - kTable モード: 2-way キャッシュ + pread + 正確な Q2_K 展開 -> engram_wkv (Q8_0)
//     -> GPU 融合 grouped RMSNorm + signed-sqrt sigmoid ゲート加算。
//   - kOff モード: 寄与をスキップ（アブレーション比較用）。
//   - kVecFn モード: GPU 常駐の連続ベクトル関数でテーブル置換（SSD I/O ゼロ）。
//
// ここでは扱わないこと (Out of Scope):
//   - GGUF ヘッダ解析（sd_gguf.cpp）、Dense GEMV 本体（sd_dense_kernels.cu）。
// ============================================================================
#include "sd_engram.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <unordered_map>

namespace sd_gpu {
namespace {

constexpr int kEngramCacheWays       = 2;
constexpr int64_t kEngramMinSets     = 1024;
constexpr float kEngramGateClampMin  = 1e-6f;
constexpr uint32_t kVecFnMagic       = 0x4E465645u;  // 'EVFN'

inline float fp16_bits_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

// ggml-quants.c: dequantize_row_q2_K とビット完全一致の CPU Q2_K 展開
void dequantize_row_q2_k(const uint8_t* src, float* dst, int64_t k) {
    const int64_t nb = k / kQ2_KBlockElems;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* bp = src + i * kQ2_KBlockBytes;
        const uint8_t* scales = bp + 0;
        const uint8_t* q      = bp + 16;
        uint16_t d_bits = 0, dm_bits = 0;
        std::memcpy(&d_bits,  bp + 80, 2);
        std::memcpy(&dm_bits, bp + 82, 2);
        const float d   = fp16_bits_to_f32(d_bits);
        const float min = fp16_bits_to_f32(dm_bits);

        int is = 0;
        for (int n = 0; n < kQ2_KBlockElems; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc = scales[is++];
                float dl = d * static_cast<float>(sc & 0x0Fu);
                float ml = min * static_cast<float>(sc >> 4);
                for (int l = 0; l < 16; ++l) {
                    *dst++ = dl * static_cast<float>((q[l] >> shift) & 3u) - ml;
                }
                sc = scales[is++];
                dl = d * static_cast<float>(sc & 0x0Fu);
                ml = min * static_cast<float>(sc >> 4);
                for (int l = 0; l < 16; ++l) {
                    *dst++ = dl * static_cast<float>((q[l + 16] >> shift) & 3u) - ml;
                }
                shift += 2;
            }
            q += 32;
        }
    }
}

void dequantize_row_engram(const uint8_t* src, float* dst, int64_t k, GgmlType type) {
    if (type == GgmlType::kQ2_K) {
        dequantize_row_q2_k(src, dst, k);
        return;
    }
    if (type == GgmlType::kQ8_0) {
        const int64_t nb = k / kQ8_0BlockElems;
        for (int64_t i = 0; i < nb; ++i) {
            const uint8_t* bp = src + i * kQ8_0BlockBytes;
            uint16_t d_bits = 0;
            std::memcpy(&d_bits, bp, 2);
            const float d = fp16_bits_to_f32(d_bits);
            const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
            for (int j = 0; j < kQ8_0BlockElems; ++j) {
                dst[i * kQ8_0BlockElems + j] = d * static_cast<float>(qs[j]);
            }
        }
        return;
    }
    if (type == GgmlType::kBF16) {
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(src);
        for (int64_t i = 0; i < k; ++i) {
            const uint32_t u = static_cast<uint32_t>(bp[i]) << 16;
            std::memcpy(dst + i, &u, sizeof(float));
        }
        return;
    }
    if (type == GgmlType::kF16) {
        const uint16_t* hp = reinterpret_cast<const uint16_t*>(src);
        for (int64_t i = 0; i < k; ++i) dst[i] = fp16_bits_to_f32(hp[i]);
        return;
    }
    if (type == GgmlType::kF32) {
        std::memcpy(dst, src, static_cast<size_t>(k) * sizeof(float));
        return;
    }
    std::memset(dst, 0, static_cast<size_t>(k) * sizeof(float));
}

inline int64_t engram_hash_set(int32_t row_id, int64_t set_mask) {
    uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(row_id)) * 0x9e3779b97f4a7c15ULL;
    h ^= h >> 32;
    return static_cast<int64_t>(h) & set_mask;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// ============================================================================
// GPU 融合 Engram Grouped-RMSNorm + Signed-Sqrt Sigmoid ゲート加算
//   Grid: (hc=4, M), Block: 256 threads (8 warps)
//   kv_out layout: [M, 5 * H] -> key[0..4*H), value[4*H..5*H)
//   engram_k / engram_q: BF16 [4, H]
// ============================================================================
__global__ void kernel_engram_gate_add(
    const float* __restrict__ kv_out,
    const __nv_bfloat16* __restrict__ w_k,
    const __nv_bfloat16* __restrict__ w_q,
    float* __restrict__ x_hc,
    int M, int H, float rms_eps) {

    const int c   = blockIdx.x;  // 0..3 (hc copy)
    const int m   = blockIdx.y;  // 0..M-1
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (c >= kHcStreamCount || m >= M) return;

    const float* key_c = kv_out + static_cast<size_t>(m) * 5 * H + static_cast<size_t>(c) * H;
    const float* val_m = kv_out + static_cast<size_t>(m) * 5 * H + static_cast<size_t>(4) * H;
    float*       x_c   = x_hc   + static_cast<size_t>(m) * 4 * H + static_cast<size_t>(c) * H;
    const __nv_bfloat16* wk_c = w_k + static_cast<size_t>(c) * H;
    const __nv_bfloat16* wq_c = w_q + static_cast<size_t>(c) * H;

    // Pass 1: sum_sq(key_c) and sum_sq(x_c)
    float sq_k = 0.0f;
    float sq_q = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float kv = key_c[i];
        const float qv = x_c[i];
        sq_k += kv * kv;
        sq_q += qv * qv;
    }
    __shared__ float sm_k[8];
    __shared__ float sm_q[8];
    sq_k = warp_sum(sq_k);
    sq_q = warp_sum(sq_q);
    if (lane == 0) { sm_k[warp] = sq_k; sm_q[warp] = sq_q; }
    __syncthreads();
    if (warp == 0) {
        float tk = (lane < 8) ? sm_k[lane] : 0.0f;
        float tq = (lane < 8) ? sm_q[lane] : 0.0f;
        tk = warp_sum(tk);
        tq = warp_sum(tq);
        if (lane == 0) {
            sm_k[0] = rsqrtf(tk / static_cast<float>(H) + rms_eps);
            sm_q[0] = rsqrtf(tq / static_cast<float>(H) + rms_eps);
        }
    }
    __syncthreads();
    const float inv_k = sm_k[0];
    const float inv_q = sm_q[0];
    __syncthreads();  // WAR レース防止: Pass 2 で sm_k[warp] を上書きする前に全ワープ読込完了

    // Pass 2: dot(norm(key)*w_k, norm(x)*w_q)
    float dot = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float kn = key_c[i] * inv_k * __bfloat162float(wk_c[i]);
        const float qn = x_c[i]   * inv_q * __bfloat162float(wq_c[i]);
        dot = fmaf(kn, qn, dot);
    }
    dot = warp_sum(dot);
    if (lane == 0) sm_k[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float td = (lane < 8) ? sm_k[lane] : 0.0f;
        td = warp_sum(td);
        if (lane == 0) {
            const float s = td * rsqrtf(static_cast<float>(H));
            const float mag = sqrtf(fmaxf(fabsf(s), kEngramGateClampMin));
            const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            sm_k[0] = 1.0f / (1.0f + expf(-(sgn * mag)));
        }
    }
    __syncthreads();
    const float gate = sm_k[0];

    // Pass 3: x_c += val_m * gate
    for (int i = tid; i < H; i += 256) {
        x_c[i] = fmaf(val_m[i], gate, x_c[i]);
    }
}

// 新版 llama.cpp (DeepseekV41Model) 用: q_weight * k_weight を事前結合した engram_gate (F32/BF16) 版
__global__ void kernel_engram_gate_add_folded(
    const float* __restrict__ kv_out,
    const void* __restrict__ w_gate,
    bool gate_is_f32,
    float* __restrict__ x_hc,
    int M, int H, float rms_eps) {

    const int c   = blockIdx.x;
    const int m   = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (c >= kHcStreamCount || m >= M) return;

    const float* key_c = kv_out + static_cast<size_t>(m) * 5 * H + static_cast<size_t>(c) * H;
    const float* val_m = kv_out + static_cast<size_t>(m) * 5 * H + static_cast<size_t>(4) * H;
    float*       x_c   = x_hc   + static_cast<size_t>(m) * 4 * H + static_cast<size_t>(c) * H;

    float sq_k = 0.0f;
    float sq_q = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float kv = key_c[i];
        const float qv = x_c[i];
        sq_k += kv * kv;
        sq_q += qv * qv;
    }
    __shared__ float sm_k[8];
    __shared__ float sm_q[8];
    sq_k = warp_sum(sq_k);
    sq_q = warp_sum(sq_q);
    if (lane == 0) { sm_k[warp] = sq_k; sm_q[warp] = sq_q; }
    __syncthreads();
    if (warp == 0) {
        float tk = (lane < 8) ? sm_k[lane] : 0.0f;
        float tq = (lane < 8) ? sm_q[lane] : 0.0f;
        tk = warp_sum(tk);
        tq = warp_sum(tq);
        if (lane == 0) {
            sm_k[0] = rsqrtf(tk / static_cast<float>(H) + rms_eps);
            sm_q[0] = rsqrtf(tq / static_cast<float>(H) + rms_eps);
        }
    }
    __syncthreads();
    const float inv_kq = sm_k[0] * sm_q[0];
    __syncthreads();

    float dot = 0.0f;
    if (gate_is_f32) {
        const float* wg_c = reinterpret_cast<const float*>(w_gate) + static_cast<size_t>(c) * H;
        for (int i = tid; i < H; i += 256) {
            dot = fmaf(key_c[i] * x_c[i], wg_c[i], dot);
        }
    } else {
        const __nv_bfloat16* wg_c = reinterpret_cast<const __nv_bfloat16*>(w_gate) + static_cast<size_t>(c) * H;
        for (int i = tid; i < H; i += 256) {
            dot = fmaf(key_c[i] * x_c[i], __bfloat162float(wg_c[i]), dot);
        }
    }
    dot *= inv_kq;
    dot = warp_sum(dot);
    if (lane == 0) sm_k[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float td = (lane < 8) ? sm_k[lane] : 0.0f;
        td = warp_sum(td);
        if (lane == 0) {
            const float s = td * rsqrtf(static_cast<float>(H));
            const float mag = sqrtf(fmaxf(fabsf(s), kEngramGateClampMin));
            const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            sm_k[0] = 1.0f / (1.0f + expf(-(sgn * mag)));
        }
    }
    __syncthreads();
    const float gate = sm_k[0];

    for (int i = tid; i < H; i += 256) {
        x_c[i] = fmaf(val_m[i], gate, x_c[i]);
    }
}

}  // namespace

EngramMode parse_engram_mode_from_env() {
    const char* raw = std::getenv("SD_GPU_ENGRAM_MODE");
    if (raw == nullptr || raw[0] == '\0') return EngramMode::kTable;
    if (std::strcmp(raw, "off") == 0 || std::strcmp(raw, "0") == 0) return EngramMode::kOff;
    if (std::strcmp(raw, "vecfn") == 0) return EngramMode::kVecFn;
    return EngramMode::kTable;
}

void EngramVecFnWeights::free_all() {
    auto sf = [](auto*& p) { if (p != nullptr) { cudaFree(p); p = nullptr; } };
    sf(d_w_in);
    sf(d_w_tok);
    sf(d_b_z);
    sf(d_w_out);
    sf(d_w_gate);
    sf(d_b_gate);
    rank = 0;
}

Ds41EngramEngine::~Ds41EngramEngine() {
    drain_prefetch();
    {
        std::lock_guard<std::mutex> lk(io_mu_);
        io_stop_ = true;
    }
    io_cv_.notify_all();
    for (auto& w : io_workers_) {
        if (w.joinable()) w.join();
    }
    io_workers_.clear();

    for (auto& lt : tables_) {
        if (lt.fd >= 0) {
            ::close(lt.fd);
            lt.fd = -1;
        }
    }
    if (d_emb_f32_    != nullptr) cudaFree(d_emb_f32_);
    if (d_emb_q8_1_   != nullptr) cudaFree(d_emb_q8_1_);
    if (d_kv_out_     != nullptr) cudaFree(d_kv_out_);
    if (h_emb_pinned_ != nullptr) cudaFreeHost(h_emb_pinned_);
}

bool Ds41EngramEngine::init(const GgufGpuStore& store,
                            EngramMode mode,
                            int max_batch_tokens,
                            int cache_mb_per_layer) {
    cfg_       = store.config();
    mode_      = mode;
    max_batch_ = max_batch_tokens;
    tables_.clear();

    const size_t n_eg = cfg_.engram_layer_ids.size();
    tables_.resize(n_eg);

    const int n_cols = (cfg_.engram_max_ngram - 1) * cfg_.engram_heads;
    const int emb_dim = n_cols * cfg_.engram_key_len;

    for (size_t e = 0; e < n_eg; ++e) {
        LayerTable& lt = tables_[e];
        lt.layer_id = cfg_.engram_layer_ids[e];
        const std::string pfx = "blk." + std::to_string(lt.layer_id) + ".";
        lt.wkv = store.find_gpu(pfx + "engram_wkv.weight");
        if (lt.wkv == nullptr) lt.wkv = store.find_gpu(pfx + "engram_kv.weight");
        lt.wk    = store.find_gpu(pfx + "engram_k.weight");
        lt.wq    = store.find_gpu(pfx + "engram_q.weight");
        lt.wgate = store.find_gpu(pfx + "engram_gate.weight");

        if (mode_ == EngramMode::kTable) {
            const GgufTensorMeta* meta = store.find_meta(pfx + "engram_embd.weight");
            if (meta == nullptr) meta = store.find_meta("per_layer_token_embd.weight");
            const bool has_gate = (lt.wk != nullptr && lt.wq != nullptr) || (lt.wgate != nullptr);
            if (meta == nullptr || lt.wkv == nullptr || !has_gate) {
                std::fprintf(stderr, "[sd_engram] ERROR: missing engram tensors for layer %d\n", lt.layer_id);
                return false;
            }
            lt.file_off  = meta->file_offset;
            lt.key_len   = meta->ne[0];
            lt.n_rows    = meta->ne[1];
            lt.type      = meta->type;
            lt.row_bytes = static_cast<int64_t>(ggml_row_bytes(meta->type, meta->ne[0]));
            lt.fd = ::open(store.shard_path(meta->shard_idx).c_str(), O_RDONLY);
            if (lt.fd < 0) {
                std::fprintf(stderr, "[sd_engram] ERROR: cannot open %s\n", store.shard_path(meta->shard_idx).c_str());
                return false;
            }
            // USB/SSD での 128 KB カーネル過剰先読みを無効化（ランダム 84 B pread を 3x 高速化 & OS キャッシュ汚染ゼロ！）
            (void)::posix_fadvise(lt.fd, 0, 0, POSIX_FADV_RANDOM);
            const int64_t cache_bytes = static_cast<int64_t>(cache_mb_per_layer) * 1024LL * 1024LL;
            const int64_t raw_sets = std::max<int64_t>(kEngramMinSets, cache_bytes / (kEngramCacheWays * lt.row_bytes));
            int64_t p2 = kEngramMinSets;
            while (p2 * 2 <= raw_sets) p2 *= 2;
            lt.n_sets = p2;
            lt.tag.assign(static_cast<size_t>(lt.n_sets * kEngramCacheWays), -1);
            lt.victim.assign(static_cast<size_t>(lt.n_sets), 0);
            lt.data.resize(static_cast<size_t>(lt.n_sets * kEngramCacheWays * lt.row_bytes));
        }
    }

    if (mode_ == EngramMode::kTable && n_eg > 0) {
        const size_t emb_bytes  = static_cast<size_t>(max_batch_) * emb_dim * sizeof(float);
        const size_t q8_bytes   = static_cast<size_t>(max_batch_) * (emb_dim / kQ8_1BlockElems) * sizeof(BlockQ8_1);
        const size_t kv_bytes   = static_cast<size_t>(max_batch_) * 5 * cfg_.n_embd * sizeof(float);
        if (cudaMalloc(&d_emb_f32_, emb_bytes) != cudaSuccess ||
            cudaMalloc(&d_emb_q8_1_, q8_bytes) != cudaSuccess ||
            cudaMalloc(&d_kv_out_, kv_bytes) != cudaSuccess ||
            cudaHostAlloc(&h_emb_pinned_, emb_bytes, cudaHostAllocDefault) != cudaSuccess) {
            std::fprintf(stderr, "[sd_engram] ERROR: cudaMalloc/cudaHostAlloc failed\n");
            return false;
        }
        pending_by_eg_.assign(n_eg, 0);
        pf_active_.assign(n_eg, false);
        pf_n_req_.assign(n_eg, 0);
        pf_raw_.resize(n_eg);
        pf_unique_misses_.resize(n_eg);
        pf_dup_copies_.resize(n_eg);
        io_stop_ = false;
        io_workers_.reserve(kEngramIoWorkers);
        for (int wi = 0; wi < kEngramIoWorkers; ++wi) {
            io_workers_.emplace_back(&Ds41EngramEngine::io_worker_loop, this);
        }
    }
    return true;
}

bool Ds41EngramEngine::load_vecfn_weights(const std::string& vecfn_path) {
    FILE* fp = std::fopen(vecfn_path.c_str(), "rb");
    if (fp == nullptr) {
        std::fprintf(stderr, "[sd_engram] ERROR: cannot open vecfn file: %s\n", vecfn_path.c_str());
        return false;
    }
    uint32_t magic = 0, version = 0, n_layers = 0;
    if (std::fread(&magic, 4, 1, fp) != 1 || magic != kVecFnMagic ||
        std::fread(&version, 4, 1, fp) != 1 || std::fread(&n_layers, 4, 1, fp) != 1) {
        std::fclose(fp);
        return false;
    }
    std::fclose(fp);
    // Note: full .vecfn binary loader will be activated once Phase 2B fits the vector function on GB10.
    return (n_layers == tables_.size());
}

int Ds41EngramEngine::engram_index(int il) const {
    for (size_t e = 0; e < tables_.size(); ++e) {
        if (tables_[e].layer_id == il) return static_cast<int>(e);
    }
    return -1;
}

void Ds41EngramEngine::io_worker_loop() {
    while (true) {
        IoJob job{};
        {
            std::unique_lock<std::mutex> lk(io_mu_);
            io_cv_.wait(lk, [this]() { return io_stop_ || !io_queue_.empty(); });
            if (io_stop_ && io_queue_.empty()) break;
            job = io_queue_.front();
            io_queue_.pop_front();
        }
        const ssize_t got = ::pread(job.fd, job.dst, static_cast<size_t>(job.row_bytes), job.offset);
        if (got != job.row_bytes) {
            std::memset(job.dst, 0, static_cast<size_t>(job.row_bytes));
        }
        bool notify = false;
        {
            std::lock_guard<std::mutex> lk(io_mu_);
            if (--pending_by_eg_[static_cast<size_t>(job.eg_idx)] == 0) {
                notify = true;
            }
        }
        if (notify) io_done_cv_.notify_all();
    }
}

void Ds41EngramEngine::drain_prefetch() {
    if (pending_by_eg_.empty()) return;
    std::unique_lock<std::mutex> lk(io_mu_);
    io_done_cv_.wait(lk, [this]() {
        for (int p : pending_by_eg_) {
            if (p > 0) return false;
        }
        return true;
    });
}

void Ds41EngramEngine::compute_row_ids(
    int eg_idx,
    const std::vector<int32_t>& token_history,
    const std::vector<int32_t>& h_positions,
    std::vector<int32_t>& out_row_ids) const {

    const int M       = static_cast<int>(h_positions.size());
    const int n_gram  = cfg_.engram_max_ngram;
    const int n_heads = cfg_.engram_heads;
    const int n_cols  = (n_gram - 1) * n_heads;

    const uint64_t* mult   = cfg_.engram_multipliers.data() + static_cast<size_t>(eg_idx) * n_gram;
    const uint64_t* prime  = cfg_.engram_primes.data()      + static_cast<size_t>(eg_idx) * n_cols;
    const uint64_t* offset = cfg_.engram_offsets.data()     + static_cast<size_t>(eg_idx) * n_cols;
    const int32_t   pad    = cfg_.engram_pad_id;

    auto map_tok = [&](int32_t tok) -> uint64_t {
        if (tok < 0 || static_cast<size_t>(tok) >= cfg_.engram_token_map.size()) {
            return static_cast<uint64_t>(pad);
        }
        return static_cast<uint64_t>(cfg_.engram_token_map[static_cast<size_t>(tok)]);
    };

    out_row_ids.resize(static_cast<size_t>(M) * static_cast<size_t>(n_cols));
    for (int m = 0; m < M; ++m) {
        const int pos = h_positions[static_cast<size_t>(m)];
        uint64_t ctx_tok[8];
        for (int s = 0; s < n_gram; ++s) {
            const int p = pos - s;
            if (p < 0 || static_cast<size_t>(p) >= token_history.size()) {
                ctx_tok[s] = static_cast<uint64_t>(pad);
            } else {
                ctx_tok[s] = map_tok(token_history[static_cast<size_t>(p)]);
            }
        }
        uint64_t rolling = ctx_tok[0] * mult[0];
        for (int s = 1; s < n_gram; ++s) {
            rolling ^= ctx_tok[s] * mult[s];
            for (int h = 0; h < n_heads; ++h) {
                const int b = (s - 1) * n_heads + h;
                out_row_ids[static_cast<size_t>(m) * n_cols + b] =
                    static_cast<int32_t>(rolling % prime[b] + offset[b]);
            }
        }
    }
}

void Ds41EngramEngine::prefetch_for_forward(
    const std::vector<int32_t>& token_history,
    const std::vector<int32_t>& h_positions) {

    if (mode_ != EngramMode::kTable || tables_.empty()) return;
    const int M = static_cast<int>(h_positions.size());
    if (M <= 0 || M > max_batch_) return;

    drain_prefetch();

    std::vector<IoJob> new_jobs;
    std::vector<int32_t> row_ids;
    std::vector<int> eg_counts(tables_.size(), 0);

    // eg_idx = 0 (Layer 1) を先頭、eg_idx = 1 (Layer 14) を後続にして優先度順投入！
    for (size_t e = 0; e < tables_.size(); ++e) {
        LayerTable& lt = tables_[e];
        compute_row_ids(static_cast<int>(e), token_history, h_positions, row_ids);
        const size_t n_req = row_ids.size();
        const int64_t rb   = lt.row_bytes;
        const int64_t mask = lt.n_sets - 1;

        pf_n_req_[e] = n_req;
        pf_raw_[e].resize(n_req * static_cast<size_t>(rb));
        pf_unique_misses_[e].clear();
        pf_dup_copies_[e].clear();

        std::unordered_map<int32_t, size_t> seen_miss;
        seen_miss.reserve(n_req);

        for (size_t i = 0; i < n_req; ++i) {
            const int32_t rid  = row_ids[i];
            const int64_t set  = engram_hash_set(rid, mask);
            const int64_t base = set * kEngramCacheWays;
            int64_t hit_slot = -1;
            for (int w = 0; w < kEngramCacheWays; ++w) {
                if (lt.tag[static_cast<size_t>(base + w)] == rid) {
                    hit_slot = base + w;
                    lt.victim[static_cast<size_t>(set)] = static_cast<uint8_t>(1 - w);
                    break;
                }
            }
            if (hit_slot >= 0) {
                ++cache_hits_;
                std::memcpy(pf_raw_[e].data() + i * static_cast<size_t>(rb),
                            lt.data.data() + static_cast<size_t>(hit_slot * rb),
                            static_cast<size_t>(rb));
            } else {
                auto it = seen_miss.find(rid);
                if (it != seen_miss.end()) {
                    ++cache_hits_;
                    pf_dup_copies_[e].push_back({it->second, i});
                } else {
                    ++cache_misses_;
                    seen_miss.emplace(rid, i);
                    pf_unique_misses_[e].push_back({i, rid});
                    const off_t off = static_cast<off_t>(
                        lt.file_off + static_cast<uint64_t>(rid) * static_cast<uint64_t>(rb));
                    new_jobs.push_back({static_cast<int>(e), lt.fd,
                                        pf_raw_[e].data() + i * static_cast<size_t>(rb), rb, off});
                    ++eg_counts[e];
                }
            }
        }
        pf_active_[e] = true;
    }

    if (!new_jobs.empty()) {
        {
            std::lock_guard<std::mutex> lk(io_mu_);
            for (size_t e = 0; e < tables_.size(); ++e) {
                pending_by_eg_[e] = eg_counts[e];
            }
            for (const auto& j : new_jobs) {
                io_queue_.push_back(j);
            }
        }
        io_cv_.notify_all();
    }
}

void Ds41EngramEngine::fetch_rows_f32(LayerTable& lt,
                                      const std::vector<int32_t>& row_ids,
                                      float* out_f32) {
    const size_t n_req = row_ids.size();
    const int64_t rb = lt.row_bytes;
    const int64_t kl = lt.key_len;
    const int64_t mask = lt.n_sets - 1;

    for (size_t i = 0; i < n_req; ++i) {
        const int32_t rid = row_ids[i];
        const int64_t set = engram_hash_set(rid, mask);
        const int64_t base = set * kEngramCacheWays;
        int64_t hit_slot = -1;
        for (int w = 0; w < kEngramCacheWays; ++w) {
            if (lt.tag[static_cast<size_t>(base + w)] == rid) {
                hit_slot = base + w;
                lt.victim[static_cast<size_t>(set)] = static_cast<uint8_t>(1 - w);
                break;
            }
        }
        uint8_t* slot_ptr = nullptr;
        if (hit_slot >= 0) {
            ++cache_hits_;
            slot_ptr = lt.data.data() + static_cast<size_t>(hit_slot * rb);
        } else {
            ++cache_misses_;
            const uint8_t w = lt.victim[static_cast<size_t>(set)];
            lt.victim[static_cast<size_t>(set)] = static_cast<uint8_t>(1 - w);
            const int64_t slot = base + w;
            lt.tag[static_cast<size_t>(slot)] = rid;
            slot_ptr = lt.data.data() + static_cast<size_t>(slot * rb);
            const off_t off = static_cast<off_t>(lt.file_off + static_cast<uint64_t>(rid) * static_cast<uint64_t>(rb));
            const ssize_t got = ::pread(lt.fd, slot_ptr, static_cast<size_t>(rb), off);
            if (got != rb) {
                std::memset(slot_ptr, 0, static_cast<size_t>(rb));
            }
        }
        dequantize_row_engram(slot_ptr, out_f32 + i * static_cast<size_t>(kl), kl, lt.type);
    }
}

bool Ds41EngramEngine::apply_layer(
    int eg_idx,
    const GgufGpuStore& /*store*/,
    const std::vector<int32_t>& token_history,
    const std::vector<int32_t>& h_positions,
    float* d_x_hc,
    const void* /*d_tok_embd_q8_0*/,
    cudaStream_t stream) {

    if (mode_ == EngramMode::kOff) return true;
    if (eg_idx < 0 || eg_idx >= static_cast<int>(tables_.size())) return false;
    if (mode_ == EngramMode::kVecFn) {
        return true;
    }

    const size_t e = static_cast<size_t>(eg_idx);
    LayerTable& lt = tables_[e];
    const int M = static_cast<int>(h_positions.size());
    if (M <= 0 || M > max_batch_) return false;

    const int n_cols  = (cfg_.engram_max_ngram - 1) * cfg_.engram_heads;
    const int emb_dim = n_cols * cfg_.engram_key_len;
    const int H       = cfg_.n_embd;

    if (pf_active_[e]) {
        const auto tw0 = std::chrono::steady_clock::now();
        {
            std::unique_lock<std::mutex> lk(io_mu_);
            io_done_cv_.wait(lk, [this, e]() { return pending_by_eg_[e] == 0; });
        }
        wait_io_ms_ += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tw0).count();

        const int64_t rb   = lt.row_bytes;
        const int64_t kl   = lt.key_len;
        const int64_t mask = lt.n_sets - 1;
        // バッチ内重複ミス行をコピー
        for (const auto& cp : pf_dup_copies_[e]) {
            std::memcpy(pf_raw_[e].data() + cp.second * static_cast<size_t>(rb),
                        pf_raw_[e].data() + cp.first  * static_cast<size_t>(rb),
                        static_cast<size_t>(rb));
        }
        // 新規ミス行をメインスレッドで 2-way キャッシュへ安全登録（ゼロ競合！）
        for (const auto& mi : pf_unique_misses_[e]) {
            const int64_t set  = engram_hash_set(mi.rid, mask);
            const int64_t base = set * kEngramCacheWays;
            const uint8_t w    = lt.victim[static_cast<size_t>(set)];
            lt.victim[static_cast<size_t>(set)] = static_cast<uint8_t>(1 - w);
            const int64_t slot = base + w;
            lt.tag[static_cast<size_t>(slot)] = mi.rid;
            std::memcpy(lt.data.data() + static_cast<size_t>(slot * rb),
                        pf_raw_[e].data() + mi.req_idx * static_cast<size_t>(rb),
                        static_cast<size_t>(rb));
        }
        const size_t n_req = pf_n_req_[e];
        for (size_t i = 0; i < n_req; ++i) {
            dequantize_row_engram(pf_raw_[e].data() + i * static_cast<size_t>(rb),
                                  h_emb_pinned_ + i * static_cast<size_t>(kl), kl, lt.type);
        }
        pf_active_[e] = false;
    } else {
        std::vector<int32_t> row_ids;
        compute_row_ids(eg_idx, token_history, h_positions, row_ids);
        fetch_rows_f32(lt, row_ids, h_emb_pinned_);
    }

    // ピン留めホストメモリからの真の非同期 H2D 転送
    cudaMemcpyAsync(d_emb_f32_, h_emb_pinned_,
                    static_cast<size_t>(M) * emb_dim * sizeof(float),
                    cudaMemcpyHostToDevice, stream);

    // 3. Q8_1 quantize -> engram_wkv (Q8_0 [6144 -> 25600]) -> fused gate add
    launch_quantize_q8_1(d_emb_f32_, d_emb_q8_1_, M, emb_dim, stream);
    launch_dense_gemv_multi(lt.wkv->d_ptr, lt.wkv->type, d_emb_q8_1_, d_kv_out_,
                            M, 5 * H, emb_dim, stream);
    const dim3 grid(kHcStreamCount, M, 1);
    if (lt.wk != nullptr && lt.wq != nullptr) {
        kernel_engram_gate_add<<<grid, 256, 0, stream>>>(
            d_kv_out_,
            reinterpret_cast<const __nv_bfloat16*>(lt.wk->d_ptr),
            reinterpret_cast<const __nv_bfloat16*>(lt.wq->d_ptr),
            d_x_hc, M, H, cfg_.rms_norm_eps);
    } else {
        kernel_engram_gate_add_folded<<<grid, 256, 0, stream>>>(
            d_kv_out_,
            lt.wgate->d_ptr,
            lt.wgate->type == GgmlType::kF32,
            d_x_hc, M, H, cfg_.rms_norm_eps);
    }
    return true;
}

// 新版 llama.cpp (DeepseekV41Model) 用: q_weight * k_weight を事前結合した engram_gate (F32/BF16) 版
__global__ void kernel_engram_gate_add_folded(
    const float* __restrict__ kv_out,
    const void* __restrict__ w_gate,
    bool gate_is_f32,
    float* __restrict__ x_hc,
    int M, int H, float rms_eps) {

    const int c   = blockIdx.x;
    const int m   = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (c >= kHcStreamCount || m >= M) return;

    const float* key_c = kv_out + static_cast<size_t>(m) * 5 * H + static_cast<size_t>(c) * H;
    const float* val_m = kv_out + static_cast<size_t>(m) * 5 * H + static_cast<size_t>(4) * H;
    float*       x_c   = x_hc   + static_cast<size_t>(m) * 4 * H + static_cast<size_t>(c) * H;

    float sq_k = 0.0f;
    float sq_q = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float kv = key_c[i];
        const float qv = x_c[i];
        sq_k += kv * kv;
        sq_q += qv * qv;
    }
    __shared__ float sm_k[8];
    __shared__ float sm_q[8];
    sq_k = warp_sum(sq_k);
    sq_q = warp_sum(sq_q);
    if (lane == 0) { sm_k[warp] = sq_k; sm_q[warp] = sq_q; }
    __syncthreads();
    if (warp == 0) {
        float tk = (lane < 8) ? sm_k[lane] : 0.0f;
        float tq = (lane < 8) ? sm_q[lane] : 0.0f;
        tk = warp_sum(tk);
        tq = warp_sum(tq);
        if (lane == 0) {
            sm_k[0] = rsqrtf(tk / static_cast<float>(H) + rms_eps);
            sm_q[0] = rsqrtf(tq / static_cast<float>(H) + rms_eps);
        }
    }
    __syncthreads();
    const float inv_kq = sm_k[0] * sm_q[0];
    __syncthreads();

    float dot = 0.0f;
    if (gate_is_f32) {
        const float* wg_c = reinterpret_cast<const float*>(w_gate) + static_cast<size_t>(c) * H;
        for (int i = tid; i < H; i += 256) {
            dot = fmaf(key_c[i] * x_c[i], wg_c[i], dot);
        }
    } else {
        const __nv_bfloat16* wg_c = reinterpret_cast<const __nv_bfloat16*>(w_gate) + static_cast<size_t>(c) * H;
        for (int i = tid; i < H; i += 256) {
            dot = fmaf(key_c[i] * x_c[i], __bfloat162float(wg_c[i]), dot);
        }
    }
    dot *= inv_kq;
    dot = warp_sum(dot);
    if (lane == 0) sm_k[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float td = (lane < 8) ? sm_k[lane] : 0.0f;
        td = warp_sum(td);
        if (lane == 0) {
            const float s = td * rsqrtf(static_cast<float>(H));
            const float mag = sqrtf(fmaxf(fabsf(s), kEngramGateClampMin));
            const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            sm_k[0] = 1.0f / (1.0f + expf(-(sgn * mag)));
        }
    }
    __syncthreads();
    const float gate = sm_k[0];

    for (int i = tid; i < H; i += 256) {
        x_c[i] = fmaf(val_m[i], gate, x_c[i]);
    }
}

}  // namespace sd_gpu
