# ==============================================================================
# KISNnoichigeki V9 — Pure TIEQ1 + TXDR-TIEQ1 + PM6_Sim Phase-Modulation Engine
# Target: DeepSeek-V4.1-Flash-1214 (552B MoE) on 1x DGX Spark (GB10 sm_121a)
# ==============================================================================
# Beginner notes / 初心者向けメモ:
#   - SM_ARCH controls target GPU architecture:
#       DGX Spark GB10 = sm_121a (default), RTX 5090 = sm_120, H100 = sm_90, RTX 4090 = sm_89
#   - Example: make -j8 SM_ARCH=sm_90 all
#   - --ptxas-options=-v verifies 0 B stack frame / 0 B register spill on all kernels
#   - Always run build/bench_txdr_tieq1_gate1 to verify 0-error TXDR bit-exactness
# ==============================================================================

NVCC         ?= $(shell command -v nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
CXX          ?= g++
SM_ARCH      ?= sm_121a
COMPUTE_ARCH ?= $(patsubst sm_%,compute_%,$(SM_ARCH))

INCLUDES  := -Iinclude
NVCCFLAGS := -O3 -std=c++17 -gencode arch=$(COMPUTE_ARCH),code=$(SM_ARCH) -use_fast_math \
             --ptxas-options=-v \
             -Xcompiler '-Wall -Wextra -Wno-unused-function -pthread' \
             $(INCLUDES)
LDFLAGS   := -lcudart -lcublas -luring -lpthread

BUILD_DIR := build

.PHONY: all clean server tools gate1

all: server tools gate1

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

server: $(BUILD_DIR)/sd_server $(BUILD_DIR)/tcp_pack_srv_sf

tools: $(BUILD_DIR)/gguf_to_ds41_exact_pack \
       $(BUILD_DIR)/bench_collect_tieq1_calib \
       $(BUILD_DIR)/convert_mxfp4_to_tieq1x3 \
       $(BUILD_DIR)/convert_tieq1x3_ldlq \
       $(BUILD_DIR)/convert_txdr_tieq1 \
       $(BUILD_DIR)/gen_txdr_tieq1_lut

gate1: $(BUILD_DIR)/bench_txdr_tieq1_gate1 $(BUILD_DIR)/bench_sd_gpu_layer

$(BUILD_DIR)/sd_server: src/sd_server.cpp src/sd_dspark.cu src/sd_tokenizer.cpp \
                        src/sd_model.cu src/sd_tieq_moe.cu src/sd_attention.cu \
                        src/sd_engram.cu src/sd_dense_kernels.cu src/sd_gguf.cpp \
                        include/sd_config.hpp include/sd_gguf.hpp include/sd_dense_kernels.cuh \
                        include/sd_attention.cuh include/sd_engram.hpp include/sd_tieq_moe.cuh \
                        include/sd_tieq_svq8_lut.cuh include/sd_tieq_v3_lut.cuh \
                        include/sd_txdr_lut.cuh include/sd_txdr_tieq1_lut.cuh \
                        include/sd_model.hpp include/sd_dspark.cuh include/sd_tokenizer.hpp \
                        | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) \
		src/sd_server.cpp \
		src/sd_dspark.cu \
		src/sd_tokenizer.cpp \
		src/sd_model.cu \
		src/sd_tieq_moe.cu \
		src/sd_attention.cu \
		src/sd_engram.cu \
		src/sd_dense_kernels.cu \
		src/sd_gguf.cpp \
		-o $@ $(LDFLAGS)

$(BUILD_DIR)/tcp_pack_srv_sf: src/tcp_pack_srv_sf.cpp | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -Wall -Wextra -pthread src/tcp_pack_srv_sf.cpp -o $@

$(BUILD_DIR)/gguf_to_ds41_exact_pack: src/gguf_to_ds41_exact_pack.cpp | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -fopenmp -Wall -Wextra src/gguf_to_ds41_exact_pack.cpp -o $@

$(BUILD_DIR)/bench_collect_tieq1_calib: src/bench_collect_tieq1_calib.cu src/sd_tokenizer.cpp \
                                        src/sd_model.cu src/sd_tieq_moe.cu src/sd_attention.cu \
                                        src/sd_engram.cu src/sd_dense_kernels.cu src/sd_gguf.cpp \
                                        include/sd_config.hpp include/sd_gguf.hpp include/sd_dense_kernels.cuh \
                                        include/sd_attention.cuh include/sd_engram.hpp include/sd_tieq_moe.cuh \
                                        include/sd_tieq_svq8_lut.cuh include/sd_tieq_v3_lut.cuh \
                                        include/sd_txdr_lut.cuh include/sd_txdr_tieq1_lut.cuh \
                                        include/sd_model.hpp include/sd_tokenizer.hpp \
                                        | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) \
		src/bench_collect_tieq1_calib.cu \
		src/sd_tokenizer.cpp \
		src/sd_model.cu \
		src/sd_tieq_moe.cu \
		src/sd_attention.cu \
		src/sd_engram.cu \
		src/sd_dense_kernels.cu \
		src/sd_gguf.cpp \
		-o $@ $(LDFLAGS)

$(BUILD_DIR)/convert_mxfp4_to_tieq1x3: src/convert_mxfp4_to_tieq1x3.cu include/sd_tieq_v3_lut.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) src/convert_mxfp4_to_tieq1x3.cu -o $@ $(LDFLAGS)

$(BUILD_DIR)/convert_tieq1x3_ldlq: src/convert_tieq1x3_ldlq.cu include/sd_tieq_v3_lut.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) src/convert_tieq1x3_ldlq.cu -o $@ $(LDFLAGS) -lcusolver

$(BUILD_DIR)/convert_txdr_tieq1: src/convert_txdr_tieq1.cu include/sd_txdr_tieq1_lut.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) src/convert_txdr_tieq1.cu -o $@ $(LDFLAGS)

$(BUILD_DIR)/gen_txdr_tieq1_lut: src/gen_txdr_tieq1_lut.cu | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) src/gen_txdr_tieq1_lut.cu -o $@ $(LDFLAGS)

$(BUILD_DIR)/bench_txdr_tieq1_gate1: src/bench_txdr_tieq1_gate1.cu include/sd_txdr_tieq1_lut.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) src/bench_txdr_tieq1_gate1.cu -o $@ $(LDFLAGS)

$(BUILD_DIR)/bench_sd_gpu_layer: src/bench_sd_gpu_layer.cu src/sd_dense_kernels.cu src/sd_gguf.cpp \
                                 include/sd_config.hpp include/sd_gguf.hpp include/sd_dense_kernels.cuh \
                                 | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) src/bench_sd_gpu_layer.cu src/sd_dense_kernels.cu src/sd_gguf.cpp -o $@ $(LDFLAGS)

clean:
	rm -rf $(BUILD_DIR)
