// R817: unit-sparse gate/up for the hot experts of the all-GPU DeepSeek config (see unit-moe-r817.cu)
#pragma once
#include "common.cuh"

bool ggml_cuda_unit_moe_applies(const ggml_tensor * dst);
void ggml_cuda_unit_moe_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
