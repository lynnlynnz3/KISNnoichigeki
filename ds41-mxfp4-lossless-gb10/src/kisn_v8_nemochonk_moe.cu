// SPDX-License-Identifier: MIT
// ============================================================================
// KISNnoichigeki V8 — NemoChonk-Flash-422B-A24B (Mistral 5 Flash)
// Generic llama.cpp Drop-In CUDA Engine for 100% Lossless Native MXFP4
// Latent-MoE (1536 -> 7168 -> 1536, relu(16 * tanh(x / 16))^2)
// ============================================================================
// 責務 (Responsibility):
//   - upstream llama.cpp の GGML_OP_KISN_V8_NEMOCHONK_MOE を GPU 上で直接実行し、
//     公式 4-bit MXFP4 ルーテッドエキスパート (36 MoE ブロック x 512 experts x
//     11,698,176 B = 200.81 GiB) を 100% 無改変のまま推論する。
//   - 環境変数でローカル NVMe (O_DIRECT + 並列 pread/io_uring) または
//     Zero-Sudo 100GbE/200GbE RoCEv2 (KISN_V8_ROCE_HOST) を自動選択。
//   - UMA ExactPool (MADV_NOHUGEPAGE, Swap=0 B) + 2nd-chance CLOCK-LRU により、
//     1x DGX Spark (128 GiB) で全 36 層の約 43-47% を RAM 常駐させたまま
//     Hit GPU 計算と Miss I/O を同時実行する。
// ============================================================================

#include "common-context.cuh"
#include "kisn_v8_nemochonk_moe.cuh"
#include "ggml.h"

#ifdef KISN_V8_HAVE_ROCE
#include "kisn_v8_roce_pack_client.hpp"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

// ---- Named Constants (CODING_RULES.md) ----
constexpr int kMaxBlocks             = 128;
constexpr int kMaxExperts            = 1024;
constexpr int kLatentDimDefault      = 1536;    // 48 MXFP4 blocks of 32
constexpr int kHiddenDimDefault      = 7168;    // 224 MXFP4 blocks of 32
constexpr size_t kW1Bytes            = 7168u * 768u;
constexpr size_t kS1Bytes            = 7168u * 48u;
constexpr size_t kW2Bytes            = 1536u * 3584u;
constexpr size_t kS2Bytes            = 1536u * 224u;
constexpr size_t kExpBytes           = kW1Bytes + kS1Bytes + kW2Bytes + kS2Bytes;  // 11,698,176 B (exact 4 KiB multiple)
constexpr int kMaxJobsPerKernelChunk = 64;      // 64 * 7168 * 4 B = 1.75 MiB scratch
constexpr int kIoWorkerThreads       = 8;
constexpr int kRoceVirtualFdBase     = 10000;

struct NemoJob {
    int32_t slot;
    int32_t tok_idx;
    float   weight;
};

__device__ __constant__ float kFp4Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float dev_e8m0_to_f32(uint8_t s) {
    const uint32_t bits = (s == 0u) ? 0x00400000u : (static_cast<uint32_t>(s) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ __half2 dev_cvt_e2m1x2(uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t out;
    asm("{\n.reg .b8 tmp;\ncvt.u8.u32 tmp, %1;\ncvt.rn.f16x2.e2m1x2 %0, tmp;\n}\n"
        : "=r"(out) : "r"(b));
    return *reinterpret_cast<__half2*>(&out);
#else
    return __floats2half2_rn(kFp4Lut[b & 0xFu], kFp4Lut[(b >> 4) & 0xFu]);
#endif
}

// Kernel 1: W1 [7168, 1536] MXFP4 * x[tok, 1536] -> h[job, 7168] = relu(limit * tanh(acc / limit))^2
// Matches upstream llama.cpp build_relu_clamp + ggml_sqr to exact FP32 parity!
__global__ void kernel_kisn_v8_nemochonk_w1_sqrelu(
    const uint8_t* __restrict__ pool_base,
    const NemoJob* __restrict__ jobs,
    int n_jobs,
    const float* __restrict__ d_x,
    float* __restrict__ d_h,
    float relu_clamp) {
    const int job_i = blockIdx.y;
    if (job_i >= n_jobs) return;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wid;
    if (row >= kHiddenDimDefault) return;

    const NemoJob job = jobs[job_i];
    const uint8_t* exp = pool_base + static_cast<size_t>(job.slot) * kExpBytes;
    const uint8_t* w1_row = exp + static_cast<size_t>(row) * 768u;
    const uint8_t* s1_row = exp + kW1Bytes + static_cast<size_t>(row) * 48u;
    const float* x = d_x + static_cast<size_t>(job.tok_idx) * kLatentDimDefault;

    float acc = 0.0f;
    for (int blk = lane; blk < 48; blk += 32) {
        const float sc = dev_e8m0_to_f32(s1_row[blk]);
        const uint4 q = *reinterpret_cast<const uint4*>(w1_row + blk * 16);
        const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
        const float* xb = x + blk * 32;
        float bsum = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = qw[w];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 fp = __half22float2(dev_cvt_e2m1x2((v >> (k * 8)) & 0xFFu));
                const int idx = (w * 4 + k) * 2;
                bsum = fmaf(fp.x, xb[idx], fmaf(fp.y, xb[idx + 1], bsum));
            }
        }
        acc = fmaf(bsum, sc, acc);
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        float r = (relu_clamp > 0.0f) ? (relu_clamp * tanhf(acc / relu_clamp)) : acc;
        r = fmaxf(0.0f, r);
        d_h[static_cast<size_t>(job_i) * kHiddenDimDefault + row] = r * r;
    }
}

// Kernel 2: W2 [1536, 7168] MXFP4 * h[job, 7168] -> atomicAdd d_out[tok, 1536]
__global__ void kernel_kisn_v8_nemochonk_w2_down(
    const uint8_t* __restrict__ pool_base,
    const NemoJob* __restrict__ jobs,
    int n_jobs,
    const float* __restrict__ d_h,
    float* __restrict__ d_out) {
    const int job_i = blockIdx.y;
    if (job_i >= n_jobs) return;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wid;
    if (row >= kLatentDimDefault) return;

    const NemoJob job = jobs[job_i];
    const uint8_t* exp = pool_base + static_cast<size_t>(job.slot) * kExpBytes;
    const uint8_t* w2_row = exp + kW1Bytes + kS1Bytes + static_cast<size_t>(row) * 3584u;
    const uint8_t* s2_row = exp + kW1Bytes + kS1Bytes + kW2Bytes + static_cast<size_t>(row) * 224u;
    const float* h = d_h + static_cast<size_t>(job_i) * kHiddenDimDefault;

    float acc = 0.0f;
    for (int blk = lane; blk < 224; blk += 32) {
        const float sc = dev_e8m0_to_f32(s2_row[blk]);
        const uint4 q = *reinterpret_cast<const uint4*>(w2_row + blk * 16);
        const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
        const float* hb = h + blk * 32;
        float bsum = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = qw[w];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 fp = __half22float2(dev_cvt_e2m1x2((v >> (k * 8)) & 0xFFu));
                const int idx = (w * 4 + k) * 2;
                bsum = fmaf(fp.x, hb[idx], fmaf(fp.y, hb[idx + 1], bsum));
            }
        }
        acc = fmaf(bsum, sc, acc);
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        atomicAdd(&d_out[static_cast<size_t>(job.tok_idx) * kLatentDimDefault + row], acc * job.weight);
    }
}

static bool pread_all_exact(int fd, uint8_t* dst, size_t n, uint64_t off) {
    size_t done = 0;
    while (done < n) {
        ssize_t r = ::pread(fd, dst + done, n - done, static_cast<off_t>(off + done));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(r);
    }
    return true;
}

struct NemoEngineState {
    std::mutex mu;
    bool initialized = false;
    bool use_roce = false;
    int pack_fds[kMaxBlocks];
    int n_valid_layers = 0;

    // UMA ExactPool (MADV_NOHUGEPAGE, Swap=0 B)
    uint8_t* pool_base = nullptr;
    size_t   pool_bytes = 0;
    int32_t  n_slots = 0;
    int32_t  filled = 0;
    int32_t  clock_hand = 0;
    std::vector<int32_t> slot_of;     // [kMaxBlocks * kMaxExperts], -1 = uncached
    std::vector<int32_t> slot_key;    // [n_slots], (il << 12) | eid
    std::vector<uint8_t> slot_ref;    // [n_slots], 0..3 S3-FIFO/CLOCK counter
    std::vector<uint8_t> slot_pinned; // [n_slots]

    // Dedicated GPU scratch buffers (reused across all layers & steps)
    float*   d_h = nullptr;
    NemoJob* d_jobs = nullptr;
    int32_t* h_ids = nullptr;
    float*   h_w   = nullptr;
    size_t   h_cap_elems = 0;

    // Telemetry counters
    uint64_t stat_hits = 0;
    uint64_t stat_misses = 0;
    uint64_t stat_calls = 0;

#ifdef KISN_V8_HAVE_ROCE
    kisn_v8_roce::RocePackClient roce;
#endif

    void ensure_host_scratch(size_t n_elems) {
        if (n_elems <= h_cap_elems) return;
        if (h_ids) cudaFreeHost(h_ids);
        if (h_w) cudaFreeHost(h_w);
        const size_t cap = std::max<size_t>(n_elems, 8192u);
        CUDA_CHECK(cudaHostAlloc(&h_ids, cap * sizeof(int32_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_w,   cap * sizeof(float),   cudaHostAllocDefault));
        h_cap_elems = cap;
    }

    int32_t alloc_or_evict_slot(int il, int eid, bool is_prefill) {
        const int32_t key = (il << 12) | eid;
        int32_t sl = -1;
        if (filled < n_slots) {
            sl = filled++;
        } else {
            const int32_t max_scan = n_slots * 4 + 32;
            for (int32_t step = 0; step < max_scan; ++step) {
                const int32_t cand = clock_hand;
                clock_hand = (clock_hand + 1) % n_slots;
                if (slot_pinned[cand]) continue;
                if (slot_ref[cand] > 0) {
                    slot_ref[cand] -= 1;
                    continue;
                }
                sl = cand;
                break;
            }
            if (sl < 0) {
                // Fallback: force evict first unpinned slot
                for (int32_t cand = 0; cand < n_slots; ++cand) {
                    if (!slot_pinned[cand]) { sl = cand; break; }
                }
            }
            if (sl < 0) return -1;
            const int32_t old_key = slot_key[sl];
            if (old_key >= 0) {
                const int old_il = old_key >> 12;
                const int old_e  = old_key & 0xFFF;
                const size_t old_idx = static_cast<size_t>(old_il) * kMaxExperts + static_cast<size_t>(old_e);
                if (slot_of[old_idx] == sl) slot_of[old_idx] = -1;
            }
        }
        slot_key[sl] = key;
        slot_ref[sl] = is_prefill ? 0u : 1u;  // S3-FIFO: prefill misses do not displace hot working set!
        slot_pinned[sl] = 1u;
        // NOTE: Do NOT publish slot_of[il, eid] until AFTER fetch_experts() completes,
        // so other tokens in the same batch selecting the same missed expert route to miss_jobs!
        return sl;
    }

    void fetch_experts(int il, const std::vector<std::pair<int, int32_t>>& miss_list) {
        if (miss_list.empty()) return;
#ifdef KISN_V8_HAVE_ROCE
        if (use_roce && pack_fds[il] >= kRoceVirtualFdBase) {
            std::vector<kisn_v8_roce::FetchReq> reqs;
            reqs.reserve(miss_list.size());
            for (const auto& kv : miss_list) {
                const int eid = kv.first;
                const int32_t sl = kv.second;
                reqs.push_back({
                    static_cast<uint32_t>(il),
                    static_cast<uint64_t>(eid) * kExpBytes,
                    static_cast<uint32_t>(kExpBytes),
                    pool_base + static_cast<size_t>(sl) * kExpBytes
                });
            }
            if (!roce.fetch_batch(reqs)) {
                std::fprintf(stderr, "[KISN-V8-NEMO] FATAL: RoCEv2 fetch_batch failed (il=%d, n=%zu)\n", il, reqs.size());
                std::abort();
            }
            return;
        }
#endif
        // Parallel O_DIRECT pread across local NVMe queues
        const int fd = pack_fds[il];
        if (fd < 0) {
            std::fprintf(stderr, "[KISN-V8-NEMO] FATAL: missing pack fd for layer il=%d\n", il);
            std::abort();
        }
        const int n_items = static_cast<int>(miss_list.size());
        const int nt = std::min(kIoWorkerThreads, n_items);
        if (nt <= 1) {
            const int eid = miss_list[0].first;
            const int32_t sl = miss_list[0].second;
            if (!pread_all_exact(fd, pool_base + static_cast<size_t>(sl) * kExpBytes,
                                 kExpBytes, static_cast<uint64_t>(eid) * kExpBytes)) {
                std::perror("[KISN-V8-NEMO] pread failed");
                std::abort();
            }
            return;
        }
        std::atomic<int> next_i{0};
        std::atomic<bool> ok{true};
        std::vector<std::thread> ths;
        ths.reserve(static_cast<size_t>(nt));
        for (int t = 0; t < nt; ++t) {
            ths.emplace_back([&]() {
                while (true) {
                    const int i = next_i.fetch_add(1, std::memory_order_relaxed);
                    if (i >= n_items) break;
                    const int eid = miss_list[static_cast<size_t>(i)].first;
                    const int32_t sl = miss_list[static_cast<size_t>(i)].second;
                    if (!pread_all_exact(fd, pool_base + static_cast<size_t>(sl) * kExpBytes,
                                         kExpBytes, static_cast<uint64_t>(eid) * kExpBytes)) {
                        ok.store(false);
                    }
                }
            });
        }
        for (auto& th : ths) th.join();
        if (!ok.load()) {
            std::fprintf(stderr, "[KISN-V8-NEMO] FATAL: parallel O_DIRECT pread failed (il=%d)\n", il);
            std::abort();
        }
    }

    void launch_jobs_chunked(const std::vector<NemoJob>& jobs, const float* d_x, float* d_out,
                             float relu_clamp, cudaStream_t stream) {
        const size_t total = jobs.size();
        for (size_t off = 0; off < total; off += kMaxJobsPerKernelChunk) {
            const int cnt = static_cast<int>(std::min<size_t>(kMaxJobsPerKernelChunk, total - off));
            CUDA_CHECK(cudaMemcpyAsync(d_jobs, jobs.data() + off, static_cast<size_t>(cnt) * sizeof(NemoJob),
                                       cudaMemcpyHostToDevice, stream));
            kernel_kisn_v8_nemochonk_w1_sqrelu<<<dim3(kHiddenDimDefault / 8, cnt), 256, 0, stream>>>(
                pool_base, d_jobs, cnt, d_x, d_h, relu_clamp);
            kernel_kisn_v8_nemochonk_w2_down<<<dim3(kLatentDimDefault / 8, cnt), 256, 0, stream>>>(
                pool_base, d_jobs, cnt, d_h, d_out);
        }
    }

    void ensure_initialized() {
        if (initialized) return;
        for (int i = 0; i < kMaxBlocks; ++i) pack_fds[i] = -1;

        double cache_gb = 80.0;
        if (const char* env_c = std::getenv("KISN_V8_EXACT_CACHE_GB")) {
            cache_gb = std::max(2.0, std::atof(env_c));
        }
        n_slots = static_cast<int32_t>((cache_gb * 1024.0 * 1024.0 * 1024.0) / static_cast<double>(kExpBytes));
        pool_bytes = static_cast<size_t>(n_slots) * kExpBytes;
        void* p = ::mmap(nullptr, pool_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            std::perror("[KISN-V8-NEMO] mmap ExactPool failed");
            std::abort();
        }
        ::madvise(p, pool_bytes, MADV_NOHUGEPAGE);
        pool_base = static_cast<uint8_t*>(p);

        slot_of.assign(static_cast<size_t>(kMaxBlocks) * kMaxExperts, -1);
        slot_key.assign(static_cast<size_t>(n_slots), -1);
        slot_ref.assign(static_cast<size_t>(n_slots), 0u);
        slot_pinned.assign(static_cast<size_t>(n_slots), 0u);

        CUDA_CHECK(cudaMalloc(&d_h, static_cast<size_t>(kMaxJobsPerKernelChunk) * kHiddenDimDefault * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_jobs, static_cast<size_t>(kMaxJobsPerKernelChunk) * sizeof(NemoJob)));
        ensure_host_scratch(8192u);

        const char* roce_host = std::getenv("KISN_V8_ROCE_HOST");
#ifdef KISN_V8_HAVE_ROCE
        if (roce_host && roce_host[0] != '\0') {
            int port = 19422;
            std::string dev = "rocep1s0f1";
            int gid = 4;
            if (const char* ep = std::getenv("KISN_V8_ROCE_PORT")) port = std::atoi(ep);
            if (const char* ed = std::getenv("KISN_V8_ROCE_DEV"))  dev = ed;
            if (const char* eg = std::getenv("KISN_V8_ROCE_GID"))  gid = std::atoi(eg);
            if (!roce.connect(roce_host, port, dev, gid, 12)) {
                std::fprintf(stderr, "[KISN-V8-NEMO] FATAL: RoCEv2 connect failed (%s:%d)\n", roce_host, port);
                std::abort();
            }
            kisn_v8_roce::ProbeReply pr{};
            if (!roce.probe_layers(pr) || pr.n_valid_layers == 0) {
                std::fprintf(stderr, "[KISN-V8-NEMO] FATAL: RoCEv2 probe_layers failed\n");
                std::abort();
            }
            for (int il = 0; il < kMaxBlocks && il < kisn_v8_roce::kMaxLayers; ++il) {
                if (pr.layer_sizes[il] > 0) {
                    pack_fds[il] = kRoceVirtualFdBase + il;
                    ++n_valid_layers;
                }
            }
            use_roce = true;
            std::fprintf(stderr,
                         "[KISN-V8-NEMO] Initialized RoCEv2 (%s:%d | %d MoE layers | Pool=%.2f GiB / %d slots | 0 B local SSD!)\n",
                         roce_host, port, n_valid_layers,
                         static_cast<double>(pool_bytes) / (1024.0 * 1024.0 * 1024.0), n_slots);
        } else
#endif
        {
            (void)roce_host;
            const char* pack_dir = std::getenv("KISN_V8_NEMOCHONK_PACK");
            if (!pack_dir || pack_dir[0] == '\0') {
                std::fprintf(stderr, "[KISN-V8-NEMO] FATAL: set KISN_V8_NEMOCHONK_PACK or KISN_V8_ROCE_HOST!\n");
                std::abort();
            }
            for (int il = 0; il < kMaxBlocks; ++il) {
                char path[1024];
                std::snprintf(path, sizeof(path), "%s/hot-%02d.bin", pack_dir, il);
                int fd = ::open(path, O_RDONLY | O_DIRECT);
                if (fd < 0) fd = ::open(path, O_RDONLY);
                if (fd >= 0) {
                    struct stat st{};
                    if (::fstat(fd, &st) == 0 && st.st_size > 0) {
                        pack_fds[il] = fd;
                        ++n_valid_layers;
                    } else {
                        ::close(fd);
                    }
                }
            }
            if (n_valid_layers == 0) {
                std::fprintf(stderr, "[KISN-V8-NEMO] FATAL: no hot-XX.bin found in %s\n", pack_dir);
                std::abort();
            }
            std::fprintf(stderr,
                         "[KISN-V8-NEMO] Initialized Local O_DIRECT (%s | %d MoE layers | Pool=%.2f GiB / %d slots)\n",
                         pack_dir, n_valid_layers,
                         static_cast<double>(pool_bytes) / (1024.0 * 1024.0 * 1024.0), n_slots);
        }
        initialized = true;
    }

    ~NemoEngineState() {
        for (int i = 0; i < kMaxBlocks; ++i) {
            if (pack_fds[i] >= 0 && pack_fds[i] < kRoceVirtualFdBase) ::close(pack_fds[i]);
        }
        if (pool_base) ::munmap(pool_base, pool_bytes);
        if (d_h) cudaFree(d_h);
        if (d_jobs) cudaFree(d_jobs);
        if (h_ids) cudaFreeHost(h_ids);
        if (h_w) cudaFreeHost(h_w);
    }
};

static NemoEngineState& nemo_state() {
    static NemoEngineState st;
    return st;
}

}  // namespace

void ggml_cuda_op_kisn_v8_nemochonk_moe(ggml_backend_cuda_context& ctx, ggml_tensor* dst) {
    const ggml_tensor* src_x   = dst->src[0];  // [1536, T] F32
    const ggml_tensor* src_ids = dst->src[1];  // [top_k, T] I32
    const ggml_tensor* src_w   = dst->src[2];  // [top_k, T] F32

    const int32_t il         = ggml_get_op_params_i32(dst, 0);
    const int32_t n_ff_exp   = ggml_get_op_params_i32(dst, 1);
    const int32_t n_expert   = ggml_get_op_params_i32(dst, 2);
    const float   relu_clamp = ggml_get_op_params_f32(dst, 3);

    GGML_ASSERT(src_x->ne[0] == kLatentDimDefault);
    GGML_ASSERT(n_ff_exp == kHiddenDimDefault);
    GGML_ASSERT(n_expert <= kMaxExperts);
    GGML_ASSERT(il >= 0 && il < kMaxBlocks);

    const int top_k    = static_cast<int>(src_ids->ne[0]);
    const int n_tokens = static_cast<int>(src_ids->ne[1]);
    const size_t n_pairs = static_cast<size_t>(top_k) * static_cast<size_t>(n_tokens);

    cudaStream_t stream = ctx.stream();
    const float* d_x   = static_cast<const float*>(src_x->data);
    float*       d_out = static_cast<float*>(dst->data);

    CUDA_CHECK(cudaMemsetAsync(d_out, 0, static_cast<size_t>(n_tokens) * kLatentDimDefault * sizeof(float), stream));
    if (n_tokens == 0 || top_k == 0) return;

    NemoEngineState& st = nemo_state();
    std::lock_guard<std::mutex> lk(st.mu);
    st.ensure_initialized();
    st.ensure_host_scratch(n_pairs);

    CUDA_CHECK(cudaMemcpyAsync(st.h_ids, src_ids->data, n_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(st.h_w,   src_w->data,   n_pairs * sizeof(float),   cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const bool is_prefill = (n_tokens > 8);
    std::vector<NemoJob> hit_jobs;
    std::vector<NemoJob> miss_jobs;
    std::vector<std::pair<int, int32_t>> miss_fetches;
    std::vector<int32_t> pinned_slots;
    std::unordered_map<int, int32_t> batch_miss_slot;

    hit_jobs.reserve(n_pairs);
    miss_jobs.reserve(n_pairs);
    pinned_slots.reserve(std::min<size_t>(n_pairs, 512u));

    const size_t layer_off = static_cast<size_t>(il) * kMaxExperts;
    for (int t = 0; t < n_tokens; ++t) {
        for (int k = 0; k < top_k; ++k) {
            const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(top_k) + static_cast<size_t>(k);
            const int eid = st.h_ids[idx];
            const float wt = st.h_w[idx];
            if (eid < 0 || eid >= n_expert || wt == 0.0f) continue;

            int32_t sl = st.slot_of[layer_off + static_cast<size_t>(eid)];
            if (sl >= 0) {
                if (!st.slot_pinned[sl]) {
                    st.slot_pinned[sl] = 1u;
                    pinned_slots.push_back(sl);
                }
                if (st.slot_ref[sl] < 3u) st.slot_ref[sl] += 1u;
                hit_jobs.push_back({sl, t, wt});
                st.stat_hits += 1;
            } else {
                auto it = batch_miss_slot.find(eid);
                if (it != batch_miss_slot.end()) {
                    miss_jobs.push_back({it->second, t, wt});
                } else {
                    int32_t new_sl = st.alloc_or_evict_slot(il, eid, is_prefill);
                    if (new_sl < 0) {
                        std::fprintf(stderr, "[KISN-V8-NEMO] FATAL: ExactPool exhausted (all slots pinned!)\n");
                        std::abort();
                    }
                    pinned_slots.push_back(new_sl);
                    batch_miss_slot[eid] = new_sl;
                    miss_fetches.push_back({eid, new_sl});
                    miss_jobs.push_back({new_sl, t, wt});
                    st.stat_misses += 1;
                }
            }
        }
    }

    // Overlap: launch Hit GPU kernels FIRST, then fetch Miss experts concurrently on CPU/RoCEv2/NVMe!
    if (!hit_jobs.empty()) {
        st.launch_jobs_chunked(hit_jobs, d_x, d_out, relu_clamp, stream);
    }
    if (!miss_fetches.empty()) {
        st.fetch_experts(il, miss_fetches);
        // Ensure CPU writes (O_DIRECT / RoCEv2 memcpy) are globally visible to GB10 UMA GPU before launch
        __sync_synchronize();
        for (const auto& kv : miss_fetches) {
            st.slot_of[layer_off + static_cast<size_t>(kv.first)] = kv.second;
        }
        st.launch_jobs_chunked(miss_jobs, d_x, d_out, relu_clamp, stream);
    }

    // Must wait for GPU to finish reading pinned slots before unpinning them for future layers
    if (!pinned_slots.empty()) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int32_t sl : pinned_slots) st.slot_pinned[sl] = 0u;
    }

    st.stat_calls += 1;
    if ((st.stat_calls % 3600u) == 0u) {
        const uint64_t tot = st.stat_hits + st.stat_misses;
        const double pct = (tot > 0) ? (100.0 * static_cast<double>(st.stat_hits) / static_cast<double>(tot)) : 0.0;
        std::fprintf(stderr, "[KISN-V8-NEMO] calls=%llu hits=%llu misses=%llu hit_rate=%.1f%% pool=%d/%d\n",
                     static_cast<unsigned long long>(st.stat_calls),
                     static_cast<unsigned long long>(st.stat_hits),
                     static_cast<unsigned long long>(st.stat_misses),
                     pct, st.filled, st.n_slots);
    }
}
