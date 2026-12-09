#pragma once

#include "ggml.h"

#include <cstdint>

struct ggml_backend_cuda_context;

// Magic tag placed in ggml_tensor::extra for RDMA-streamed MoE expert tensors.
static constexpr uintptr_t GGML_CUDA_RDMA_EXPS_MAGIC = 0x52444D415F455850ULL;

static inline bool ggml_cuda_rdma_exps_is_placeholder(const ggml_tensor * t) {
    return t != nullptr &&
        reinterpret_cast<uintptr_t>(t->extra) == GGML_CUDA_RDMA_EXPS_MAGIC;
}

// Prepares GPU-resident CLOCK-LRU expert cache slots via 100GbE RoCEv2 RDMA
// from storage-node, populates fake_src0 and fake_ids pointing to the GPU cache
// pool and mapped slot IDs, and returns true on success.
bool ggml_cuda_rdma_exps_prepare(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * dst,
    ggml_tensor & fake_src0_out,
    ggml_tensor & fake_ids_out);
