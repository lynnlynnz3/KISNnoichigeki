# SPDX-License-Identifier: MIT
# KISNnoichigeki V9.2 — Orchestra Multi-GPU Kimi-K3.1-Pro (2.78T MoE) Makefile
# Default target: dual Volta sm_70 (V100) + Ampere sm_86 (RTX 3090) + AVX2/FMA/F16C.
# Override GENCODE or HOST_SIMD for other GPUs / CPUs (e.g., SM_ARCH=sm_89 or HOST_SIMD="").

NVCC       ?= $(shell [ -x /usr/local/cuda/bin/nvcc ] && echo /usr/local/cuda/bin/nvcc || command -v nvcc)
HOST_CXX   ?= $(shell command -v g++-13 || command -v g++-12 || command -v g++)
CUDA_ARCH  ?= sm_70
EXTRA_ARCH ?= sm_86
HOST_SIMD  ?= $(if $(filter x86_64 amd64,$(shell uname -m)),-mavx2 -mfma -mf16c,)
BUILD_DIR  ?= build
SRC_DIR    ?= src

GENCODE    := -gencode arch=compute_$(patsubst sm_%,%,$(CUDA_ARCH)),code=$(CUDA_ARCH)
ifneq ($(strip $(EXTRA_ARCH)),)
GENCODE    += -gencode arch=compute_$(patsubst sm_%,%,$(EXTRA_ARCH)),code=$(EXTRA_ARCH)
endif

NVCC_FLAGS := -O3 -std=c++17 -ccbin $(HOST_CXX) $(GENCODE) --shared -I$(SRC_DIR)
CXX_FLAGS  := -O3 -std=c++17 $(HOST_SIMD) -shared -fPIC -Wall -Wextra -Werror -I$(SRC_DIR)

LIBS := \
	$(BUILD_DIR)/libkimi_v7_v100_spine_tp8.so \
	$(BUILD_DIR)/libkimi_v7_fast_engine.so \
	$(BUILD_DIR)/libkimi_v7_moe.so \
	$(BUILD_DIR)/libkimi_v7_gpu_automaton.so \
	$(BUILD_DIR)/libkimi_v7_tp8_loop.so \
	$(BUILD_DIR)/libkimi_v7_automaton_drafter.so \
	$(BUILD_DIR)/libkimi_v7_cpu_fastops.so

TOOLS := \
	$(BUILD_DIR)/kimi_v7_pack_converter

.PHONY: all clean gate0

all: $(LIBS) $(TOOLS)
	@echo "[kimi-v9-orchestra] Built all 7 shared libraries + kimi_v7_pack_converter cleanly (0 warnings)."

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/libkimi_v7_v100_spine_tp8.so: $(SRC_DIR)/kimi_v7_v100_spine_tp8.cu $(SRC_DIR)/kimi_v7_v100_spine_tp8.h | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -Xcompiler "-fPIC $(HOST_SIMD) -Wall -Wextra -Werror -fopenmp" $< -o $@

$(BUILD_DIR)/libkimi_v7_fast_engine.so: $(SRC_DIR)/kimi_v7_fast_engine.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -Xcompiler "-fPIC $(HOST_SIMD) -Wall -Wextra -Werror -fopenmp" $< -o $@

$(BUILD_DIR)/libkimi_v7_moe.so: $(SRC_DIR)/kimi_v7_moe_runtime.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -Xcompiler "-fPIC $(HOST_SIMD) -Wall -Wextra -Werror -fopenmp" $< -lpthread -o $@

$(BUILD_DIR)/libkimi_v7_gpu_automaton.so: $(SRC_DIR)/kimi_v7_gpu_automaton.cu $(SRC_DIR)/kimi_v7_gpu_automaton.h | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -Xcompiler "-fPIC $(HOST_SIMD) -Wall -Wextra -Werror" $< -o $@

$(BUILD_DIR)/libkimi_v7_tp8_loop.so: $(SRC_DIR)/kimi_v7_tp8_loop.cpp $(SRC_DIR)/kimi_v7_tp8_loop.h | $(BUILD_DIR)
	$(HOST_CXX) $(CXX_FLAGS) -fopenmp $< -ldl -lpthread -o $@

$(BUILD_DIR)/libkimi_v7_automaton_drafter.so: $(SRC_DIR)/kimi_v7_automaton_drafter.cpp $(SRC_DIR)/kimi_v7_automaton_drafter.h | $(BUILD_DIR)
	$(HOST_CXX) $(CXX_FLAGS) $< -o $@

$(BUILD_DIR)/libkimi_v7_cpu_fastops.so: $(SRC_DIR)/kimi_v7_cpu_fastops.cpp | $(BUILD_DIR)
	$(HOST_CXX) $(CXX_FLAGS) -fopenmp $< -o $@

$(BUILD_DIR)/kimi_v7_pack_converter: $(SRC_DIR)/kimi_v7_pack_converter.cpp | $(BUILD_DIR)
	$(HOST_CXX) -O3 -std=c++17 $(HOST_SIMD) -Wall -Wextra -Werror -fopenmp -I$(SRC_DIR) $< -o $@

clean:
	rm -rf $(BUILD_DIR)
