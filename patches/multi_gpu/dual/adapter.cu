#include <atomic>
// R633: pin selected CPU-mapped expert tensors in DRAM, then execute independent
// expert rows concurrently on two RTX3090s. The V100 TP path remains unchanged.
// 日本語：3090ごとに複数CUDA streamを使い、独立したexpert行を同時実行する。
// 日本語：routerと結果のtop-k順集約は既存経路に残し、V100 TPの演算順は変えない。
#include <ggml.h>
#include <ggml-backend.h>
#include <cuda_runtime_api.h>
#include <strata/kernels/iq_kernels.hpp>
#include "entry_layout.hpp"
#include "host_pin_r631.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <fcntl.h>
#include <unistd.h>

namespace {
constexpr int kHidden = 5120;
constexpr int kIntermediate = 2304;
constexpr int kMaxTokens = 32;
constexpr int kMaxPicks = 8;
constexpr int kMaxEntries = kMaxTokens * kMaxPicks;
constexpr int kStrataDeviceCount = 2;
constexpr int kComputeStreamCount = 4;
constexpr size_t kMinimumParallelEntries = 2;
constexpr int kModelLayerCount = 40;
constexpr int kIqBlockElements = 256;
constexpr int kIqBlockBytes = 98;
constexpr int kQ8BlockElements = 32;
constexpr int kQ8BlockBytes = 36;
#ifndef Q397_CACHE_SLOTS
#define Q397_CACHE_SLOTS 128
#endif
constexpr int kCacheSlots = Q397_CACHE_SLOTS;
static_assert(kCacheSlots > 0 && kCacheSlots <= 768, "reviewed cache capacity range");
constexpr size_t kDeviceReserveBytes = 512ULL * 1024 * 1024;
constexpr int kStagingBanks = 2;
constexpr size_t kMatrixBytes = size_t(kHidden) * kIntermediate /
    kIqBlockElements * kIqBlockBytes;
constexpr size_t kActivationBytes = size_t(kMaxEntries) * kHidden * sizeof(float);
constexpr size_t kQuantizedBytes = size_t(kMaxEntries) * kHidden /
    kQ8BlockElements * kQ8BlockBytes;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

const std::vector<int>& pinned_layer_ids() {
    static const std::vector<int> layers = [] {
        const char* value = std::getenv("Q397_STRATA_R631_PIN_LAYERS");
        if (!value || !*value) return std::vector<int>{};
        return deepseek_dram_r103::parse_layer_list(value, kModelLayerCount);
    }();
    return layers;
}

void verify_pinned_expert_tensor(const ggml_tensor* weights) {
    const int layer = deepseek_dram_r103::routed_expert_layer(
        weights->name, kModelLayerCount);
    if (layer < 0) return;
    const auto& layers = pinned_layer_ids();
    if (!std::binary_search(layers.begin(), layers.end(), layer)) {
        throw std::runtime_error("R633 Strata layer is absent from the DRAM pin plan");
    }
    if (!weights->buffer || !ggml_backend_buffer_is_host(weights->buffer)) {
        throw std::runtime_error("R633 Strata tensor is not host-backed");
    }
    const char* pin_ready = std::getenv("Q397_STRATA_R631_PIN_READY");
    if (!pin_ready || std::strcmp(pin_ready, "1") != 0) {
        throw std::runtime_error("R633 startup DRAM pin did not complete");
    }
    // 日本語：modelbenchが同じGGUFページをmlock済みであることを、GPU転送前に確認する。
    std::fprintf(stderr, "STRATA_R633_PIN_ACTIVE layer=%d tensor=%s bytes=%zu\n",
        layer, weights->name, ggml_nbytes(weights));
}

struct Slot {
    const char* key = nullptr;
    uint64_t age = 0;
    cudaEvent_t read_done = nullptr;
    cudaEvent_t ready = nullptr;
};

#include "pinned.hpp"
#include "first_use.hpp"
struct Adapter {
    PinnedWeights host;
    FirstUsePool expanded;
    int device = -1;
    std::mutex mutex;
    cudaStream_t copy = nullptr;
    std::array<cudaStream_t, kComputeStreamCount> compute{};
    cudaEvent_t input_ready = nullptr;
    std::array<cudaEvent_t, kComputeStreamCount> compute_done{};
    char* cache = nullptr;
    char* staging = nullptr;
    float* input = nullptr;
    float* output = nullptr;
    float* host_output = nullptr;
    char* quantized = nullptr;
    std::vector<Slot> slots;
    std::array<cudaEvent_t, kStagingBanks> copied{};
    uint64_t clock = 0, hits = 0, misses = 0, calls = 0, parallel_calls = 0;
    FILE* trace = nullptr;
    std::unordered_map<const char*, size_t> trace_ids;

    explicit Adapter(int target_device) : device(target_device), slots(target_device==0 ? 256 : 768) {
        // 日本語：traceには論理weight IDだけを記録し、tensor値やprocess addressは出力しない。
        char trace_variable[64]{};
        std::snprintf(trace_variable, sizeof(trace_variable),
                      "Q397_STRATA_TRACE_R633_CUDA%d", device);
        if (const char* path = std::getenv(trace_variable)) {
            const int descriptor = open(path, O_WRONLY | O_CREAT | O_EXCL, 0600);
            if (descriptor < 0) throw std::runtime_error("cannot create R633 cache trace");
            trace = fdopen(descriptor, "w");
            if (!trace) {
                close(descriptor);
                throw std::runtime_error("cannot open R633 cache trace");
            }
        }
        check(cudaSetDevice(device));
        cudaDeviceProp property{};
        check(cudaGetDeviceProperties(&property, device));
        if (!std::strstr(property.name, "RTX 3090")) {
            throw std::runtime_error("R633 target must be RTX3090 in pinned UUID order");
        }
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        check(cudaMemGetInfo(&free_bytes, &total_bytes));
        // CUDAコンテキスト内の実空きから決定。予約分を削って増やさない。
        const size_t reserved = 2*kActivationBytes+kQuantizedBytes+kDeviceReserveBytes;
        if(free_bytes<=reserved) throw std::runtime_error("no room for staging cache");
        slots.resize(std::min(slots.size(),(free_bytes-reserved)/kMatrixBytes));
        if(slots.size()<size_t(kMaxPicks)) throw std::runtime_error("cannot hold one top-k");
        fprintf(stderr,"HOT_SLOTS device=%d slots=%zu free_bytes=%zu\n",device,slots.size(),free_bytes);
        const size_t required_bytes = slots.size() * kMatrixBytes +
            2 * kActivationBytes + kQuantizedBytes + kDeviceReserveBytes;
        if (free_bytes < required_bytes) {
            throw std::runtime_error("insufficient RTX3090 headroom for R633 buffers");
        }
        check(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking));
        for (auto& stream : compute) {
            check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        }
        check(cudaEventCreateWithFlags(&input_ready, cudaEventDisableTiming));
        for (auto& event : compute_done) {
            check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        }
        check(cudaMalloc(reinterpret_cast<void**>(&cache), slots.size() * kMatrixBytes));
        check(cudaMallocHost(reinterpret_cast<void**>(&staging), kStagingBanks * kMatrixBytes));
        check(cudaMalloc(reinterpret_cast<void**>(&input), kActivationBytes));
        check(cudaMalloc(reinterpret_cast<void**>(&output), kActivationBytes));
        check(cudaMallocHost(reinterpret_cast<void**>(&host_output), kActivationBytes));
        check(cudaMalloc(reinterpret_cast<void**>(&quantized), kQuantizedBytes));
        if (transfer_mode == 2) host.initialize(slots.size());
        for (auto& slot : slots) {
            check(cudaEventCreateWithFlags(&slot.read_done, cudaEventDisableTiming));
            check(cudaEventCreateWithFlags(&slot.ready, cudaEventDisableTiming));
            check(cudaEventRecord(slot.read_done, compute[0]));
        }
        for (auto& event : copied) {
            check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
            check(cudaEventRecord(event, copy));
        }
    }

    ~Adapter() {
        // Calls finish all streams before returning; process exit owns CUDA cleanup.
        std::fprintf(stderr,
            "STRATA_R633 device=%d calls=%llu parallel_calls=%llu hits=%llu misses=%llu weight_h2d_bytes=%llu\n",
            device, (unsigned long long) calls, (unsigned long long) parallel_calls,
            (unsigned long long) hits, (unsigned long long) misses,
            (unsigned long long) (misses * kMatrixBytes));
        if (trace && std::fclose(trace) != 0) {
            std::fprintf(stderr, "STRATA_R633_TRACE_WRITE_FAILED=1\n");
        }
    }

    size_t resident(const char* source, cudaStream_t compute_stream) {
        if (trace) {
            const auto identity = trace_ids.emplace(source, trace_ids.size()).first->second;
            if (std::fprintf(trace, "%llu,%zu\n", (unsigned long long) calls, identity) < 0) {
                throw std::runtime_error("R633 cache trace write failed");
            }
        }
        for (size_t index = 0; index < slots.size(); ++index) {
            if (slots[index].key == source) {
                ++hits;
                slots[index].age = ++clock;
                check(cudaStreamWaitEvent(compute_stream, slots[index].ready, 0));
                return index;
            }
        }
        const size_t index = size_t(std::min_element(slots.begin(), slots.end(),
            [](const Slot& left, const Slot& right) {
                return left.age < right.age;
            }) - slots.begin());
        const size_t bank = misses % kStagingBanks;
        // 日本語：host stagingはDMA完了後だけ再利用する。VRAM slotの上書きは最後のreader完了を待つ。
        ++counts.misses;
        auto stable=transfer_mode == 4 ? expanded.lookup(source) : transfer_mode == 2 ? host.lookup(source) : std::make_pair((const char*)nullptr,(cudaEvent_t)nullptr);
        if(!stable.first) {
            ++counts.staging;
            check(cudaEventSynchronize(copied[bank]));
            std::memcpy(staging+bank*kMatrixBytes,source,kMatrixBytes);
            stable={staging+bank*kMatrixBytes,copied[bank]};
        }
        check(cudaStreamWaitEvent(copy,slots[index].read_done,0));
        upload(cache+index*kMatrixBytes,stable.first,copy,slots[index].ready);
        if (stable.second) check(cudaEventRecord(stable.second,copy));
        check(cudaStreamWaitEvent(compute_stream, slots[index].ready, 0));
        slots[index].key = source;
        slots[index].age = ++clock;
        ++misses;
        return index;
    }

    bool can_parallelize(size_t token_count,
                         const std::array<int32_t, kMaxEntries>& selected,
                         const std::vector<size_t>& entries) const {
        const char* enabled = std::getenv("Q397_STRATA_R633_MULTISTREAM");
        if (!enabled || std::strcmp(enabled, "1") != 0 || token_count != 1 ||
            entries.size() < kMinimumParallelEntries) {
            return false;
        }
        // 日本語：同じVRAM slotを複数streamが同時読取する場合は、最後のreaderを安全に追跡できない。
        // decodeのtop-kが全て別expertであるときだけ並列化し、他の形は従来の直列経路へ戻す。
        std::unordered_set<int32_t> unique_ids;
        unique_ids.reserve(entries.size());
        for (size_t entry : entries) {
            if (!unique_ids.insert(selected[entry]).second) return false;
        }
        return true;
    }

    void execute_entries(ggml_tensor* dst,
                         const deepseek_dram_r103::EntryLayout& layout,
                         const std::array<int32_t, kMaxEntries>& selected,
                         const std::vector<size_t>& entries) {
        std::lock_guard<std::mutex> lock(mutex);
        check(cudaSetDevice(device));
        const auto* weights = dst->src[0];
        const auto* activation = dst->src[1];
        const int width = int(weights->ne[0]);
        const int height = int(weights->ne[1]);
        const size_t qstride = size_t(width) / kQ8BlockElements * kQ8BlockBytes;
        cudaStream_t preparation_stream = compute[0];
        check(cudaMemcpyAsync(input, activation->data,
                              layout.input_rows * width * sizeof(float),
                              cudaMemcpyHostToDevice, preparation_stream));
        strata::kernels::quantize_q8_1_rows(
            input, layout.input_rows, width, quantized, preparation_stream);
        check(cudaGetLastError());

        if (can_parallelize(size_t(dst->src[2]->ne[1]), selected, entries)) {
            // 日本語：top-k expertは別々の出力行を書くため、streamごとに独立実行できる。
            // 入力quantize完了とVRAM重みslotのreader完了をeventで待ち、host同期を行わない。
            check(cudaEventRecord(input_ready, preparation_stream));
            for (auto stream : compute) {
                check(cudaStreamWaitEvent(stream, input_ready, 0));
            }
            for (size_t position = 0; position < entries.size(); ++position) {
                const size_t entry = entries[position];
                const char* key = static_cast<const char*>(weights->data) +
                    selected[entry] * kMatrixBytes;
                const size_t lane = position % kComputeStreamCount;
                const auto stream = compute[lane];
                const size_t slot = resident(key, stream);
                strata::kernels::iq_mmvq(
                    GGML_TYPE_IQ3_XXS, cache + slot * kMatrixBytes,
                    quantized + layout.input_row_for_entry[entry] * qstride,
                    output + entry * size_t(height), width, height, 1, stream);
                check(cudaGetLastError());
                check(cudaEventRecord(slots[slot].read_done, stream));
            }
            for (size_t lane = 0; lane < compute.size(); ++lane) {
                check(cudaEventRecord(compute_done[lane], compute[lane]));
                check(cudaStreamWaitEvent(copy, compute_done[lane], 0));
            }
            check(cudaMemcpyAsync(host_output, output,
                                  layout.output_rows * size_t(height) * sizeof(float),
                                  cudaMemcpyDeviceToHost, copy));
            check(cudaStreamSynchronize(copy));
            ++parallel_calls;
        } else {
            // 日本語：prefill、重複ID、無効化時はこれまでの単一stream経路で数値順を保つ。
            const auto stream = compute[0];
            for (size_t entry : entries) {
                const char* key = static_cast<const char*>(weights->data) +
                    selected[entry] * kMatrixBytes;
                const size_t slot = resident(key, stream);
                strata::kernels::iq_mmvq(
                    GGML_TYPE_IQ3_XXS, cache + slot * kMatrixBytes,
                    quantized + layout.input_row_for_entry[entry] * qstride,
                    output + entry * size_t(height), width, height, 1, stream);
                check(cudaGetLastError());
                check(cudaEventRecord(slots[slot].read_done, stream));
            }
            check(cudaMemcpyAsync(host_output, output,
                                  layout.output_rows * size_t(height) * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
        }
        ++calls;
    }
};

void validate(const ggml_tensor* dst) {
    const auto* weights = dst->src[0];
    const auto* activation = dst->src[1];
    const auto* ids = dst->src[2];
    const bool valid_shape =
        (weights->ne[0] == kHidden && weights->ne[1] == kIntermediate) ||
        (weights->ne[0] == kIntermediate && weights->ne[1] == kHidden);
    if (!valid_shape || activation->type != GGML_TYPE_F32 ||
        dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
        !ggml_is_contiguous(weights) || !ggml_is_contiguous(activation) ||
        ids->nb[0] != sizeof(int32_t) ||
        ids->nb[1] < size_t(ids->ne[0]) * sizeof(int32_t) ||
        !ggml_is_contiguous(dst) || weights->ne[3] != 1 || activation->ne[3] != 1 ||
        ids->ne[2] != 1 || ids->ne[3] != 1 || ids->ne[0] < 1 ||
        ids->ne[0] > kMaxPicks || ids->ne[1] < 1 || ids->ne[1] > kMaxTokens ||
        activation->ne[0] != weights->ne[0] || activation->ne[2] != ids->ne[1] ||
        (activation->ne[1] != 1 && activation->ne[1] != ids->ne[0]) ||
        dst->ne[0] != weights->ne[1] || dst->ne[1] != ids->ne[0] ||
        dst->ne[2] != ids->ne[1] || dst->ne[3] != 1 || !weights->data ||
        !activation->data || !ids->data || !dst->data) {
        for (const auto* tensor : {weights, activation, ids, dst}) {
            std::fprintf(stderr,
                "STRATA_R633_LAYOUT name=%s type=%d ne=%lld,%lld,%lld,%lld "
                "nb=%zu,%zu,%zu,%zu contiguous=%d\n",
                tensor->name, int(tensor->type), (long long)tensor->ne[0],
                (long long)tensor->ne[1], (long long)tensor->ne[2],
                (long long)tensor->ne[3], tensor->nb[0], tensor->nb[1],
                tensor->nb[2], tensor->nb[3], int(ggml_is_contiguous(tensor)));
        }
        throw std::runtime_error("unsupported R633 Strata host tensor layout");
    }
}
} // namespace

extern "C" int q397_strata_host_mmid_r117(ggml_tensor* dst, int worker) {
    const char* enabled = std::getenv("Q397_STRATA_HOST_R631");
    if (!enabled || std::strcmp(enabled, "1") != 0) return 0;
    if (dst->src[0]->type != GGML_TYPE_IQ3_XXS) return 0;
    try {
        validate(dst);
        if (worker == 0) {
            verify_pinned_expert_tensor(dst->src[0]);
            static std::array<std::unique_ptr<Adapter>, kStrataDeviceCount> adapters = [] {
                std::array<std::unique_ptr<Adapter>, kStrataDeviceCount> result;
                for (int device = 0; device < kStrataDeviceCount; ++device) {
                    result[size_t(device)] = std::make_unique<Adapter>(device);
                }
                return result;
            }();
            const auto* weights = dst->src[0];
            const auto* activation = dst->src[1];
            const auto* ids = dst->src[2];
            const auto layout = deepseek_dram_r103::make_entry_layout(
                size_t(ids->ne[1]), size_t(ids->ne[0]), size_t(activation->ne[1]));
            std::array<int32_t, kMaxEntries> selected{};
            for (size_t entry = 0; entry < layout.output_rows; ++entry) {
                const size_t token = entry / size_t(ids->ne[0]);
                const size_t slot = entry % size_t(ids->ne[0]);
                std::memcpy(&selected[entry], static_cast<const char*>(ids->data) +
                            token * ids->nb[1] + slot * ids->nb[0], sizeof(int32_t));
            }
            for (size_t entry = 0; entry < layout.output_rows; ++entry) {
                if (selected[entry] < 0 || selected[entry] >= weights->ne[2]) {
                    throw std::runtime_error("invalid R633 expert ID");
                }
            }
            std::array<std::vector<size_t>, kStrataDeviceCount> assigned_entries;
            std::array<size_t, kMaxEntries> device_for_entry{};
            for (size_t entry = 0; entry < layout.output_rows; ++entry) {
                // 日本語：expert IDの固定ownerでcache局所性を保ち、同じ行を二GPUに重複計算させない。
                const size_t device = size_t(selected[entry]) % kStrataDeviceCount;
                device_for_entry[entry] = device;
                assigned_entries[device].push_back(entry);
            }
            std::array<std::exception_ptr, kStrataDeviceCount> failures{};
            std::array<std::thread, kStrataDeviceCount> workers;
            std::exception_ptr launch_failure;
            try {
                for (int device = 0; device < kStrataDeviceCount; ++device) {
                    if (assigned_entries[size_t(device)].empty()) continue;
                    workers[size_t(device)] = std::thread([&, device] {
                        try {
                            adapters[size_t(device)]->execute_entries(
                                dst, layout, selected, assigned_entries[size_t(device)]);
                        } catch (...) {
                            failures[size_t(device)] = std::current_exception();
                        }
                    });
                }
            } catch (...) {
                launch_failure = std::current_exception();
            }
            for (auto& thread : workers) {
                if (thread.joinable()) thread.join();
            }
            if (launch_failure) std::rethrow_exception(launch_failure);
            for (const auto& failure : failures) {
                if (failure) std::rethrow_exception(failure);
            }
            // 日本語：両3090の完了後にだけ、元のtop-k順へ戻してCPU reductionへ渡す。
            for (size_t entry = 0; entry < layout.output_rows; ++entry) {
                const size_t device = device_for_entry[entry];
                std::memcpy(static_cast<char*>(dst->data) + entry * size_t(dst->nb[1]),
                            adapters[device]->host_output + entry * size_t(dst->ne[0]),
                            size_t(dst->ne[0]) * sizeof(float));
            }
        }
        return 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "STRATA_R633_FATAL=%s\n", error.what());
        std::abort();
    }
}
