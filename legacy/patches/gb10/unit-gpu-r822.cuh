// R822: unit-streamed routed experts, all compute on the GPU (see unit-gpu-r822.cu)
#pragma once
#include "common.cuh"

void ggml_cuda_unit_moe(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
