# ==============================================================================
# Clean-Room GPU-Resident SynapseDirect-TIEQ Engine (engines/sd_gpu_engine)
# ==============================================================================
# 初心者向けメモ / Beginner notes:
#   - 対象 GPU アーキテクチャは SM_ARCH で切り替え可能 (GB10 = sm_121a)
#   - ptxas-options=-v を常に有効にして「スタック 0B / スピル 0B」を可視化する
#   - 最適化フラグ変更時は必ず Gate-1 数値パリティ (bench_sd_gpu_layer) を再検証
# ==============================================================================

NVCC      ?= /usr/local/cuda/bin/nvcc
CXX       ?= g++
SM_ARCH   ?= sm_121a

INCLUDES  := -Iinclude
NVCCFLAGS := -O3 -std=c++17 -gencode arch=compute_121a,code=$(SM_ARCH) -use_fast_math \
             --ptxas-options=-v \
             -Xcompiler '-Wall -Wextra -Wno-unused-function -pthread' \
             $(INCLUDES)
LDFLAGS   := -lcudart -lcublas -luring -lpthread

BUILD_DIR := build

.PHONY: all clean phase1 phase2 server

all: phase1 phase2 server

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

phase1: $(BUILD_DIR)/bench_sd_gpu_layer

phase2: $(BUILD_DIR)/bench_sd_40l_parity

server: $(BUILD_DIR)/sd_server

$(BUILD_DIR)/sd_server: src/sd_server.cpp src/sd_dspark.cu src/sd_tokenizer.cpp \
                        src/sd_model.cu src/sd_tieq_moe.cu src/sd_attention.cu \
                        src/sd_engram.cu src/sd_dense_kernels.cu src/sd_gguf.cpp \
                        include/sd_config.hpp include/sd_gguf.hpp include/sd_dense_kernels.cuh \
                        include/sd_attention.cuh include/sd_engram.hpp include/sd_tieq_moe.cuh \
                        include/sd_tieq_svq8_lut.cuh include/sd_model.hpp \
                        include/sd_dspark.cuh include/sd_tokenizer.hpp \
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

$(BUILD_DIR)/bench_sd_gpu_layer: src/bench_sd_gpu_layer.cu src/sd_dense_kernels.cu src/sd_gguf.cpp \
                                 include/sd_config.hpp include/sd_gguf.hpp include/sd_dense_kernels.cuh \
                                 | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) \
		src/bench_sd_gpu_layer.cu \
		src/sd_dense_kernels.cu \
		src/sd_gguf.cpp \
		-o $@ $(LDFLAGS)

$(BUILD_DIR)/bench_sd_40l_parity: src/bench_sd_40l_parity.cu src/sd_model.cu src/sd_tieq_moe.cu \
                                  src/sd_attention.cu src/sd_engram.cu src/sd_dense_kernels.cu src/sd_gguf.cpp \
                                  include/sd_config.hpp include/sd_gguf.hpp include/sd_dense_kernels.cuh \
                                  include/sd_attention.cuh include/sd_engram.hpp include/sd_tieq_moe.cuh \
                                  include/sd_tieq_svq8_lut.cuh include/sd_model.hpp \
                                  | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) \
		src/bench_sd_40l_parity.cu \
		src/sd_model.cu \
		src/sd_tieq_moe.cu \
		src/sd_attention.cu \
		src/sd_engram.cu \
		src/sd_dense_kernels.cu \
		src/sd_gguf.cpp \
		-o $@ $(LDFLAGS)

$(BUILD_DIR)/bench_sd_spec_lookahead: src/bench_sd_spec_lookahead.cu src/sd_tokenizer.cpp src/sd_model.cu \
                                      src/sd_tieq_moe.cu src/sd_attention.cu src/sd_engram.cu \
                                      src/sd_dense_kernels.cu src/sd_gguf.cpp \
                                      include/sd_config.hpp include/sd_gguf.hpp include/sd_dense_kernels.cuh \
                                      include/sd_attention.cuh include/sd_engram.hpp include/sd_tieq_moe.cuh \
                                      include/sd_tieq_svq8_lut.cuh include/sd_model.hpp include/sd_tokenizer.hpp \
                                      | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) \
		src/bench_sd_spec_lookahead.cu \
		src/sd_tokenizer.cpp \
		src/sd_model.cu \
		src/sd_tieq_moe.cu \
		src/sd_attention.cu \
		src/sd_engram.cu \
		src/sd_dense_kernels.cu \
		src/sd_gguf.cpp \
		-o $@ $(LDFLAGS)

$(BUILD_DIR)/bench_collect_early_trace: src/bench_collect_early_trace.cu src/sd_tokenizer.cpp src/sd_model.cu \
                                        src/sd_tieq_moe.cu src/sd_attention.cu src/sd_engram.cu \
                                        src/sd_dense_kernels.cu src/sd_gguf.cpp \
                                        include/sd_config.hpp include/sd_gguf.hpp include/sd_dense_kernels.cuh \
                                        include/sd_attention.cuh include/sd_engram.hpp include/sd_tieq_moe.cuh \
                                        include/sd_tieq_svq8_lut.cuh include/sd_model.hpp include/sd_tokenizer.hpp \
                                        | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) \
		src/bench_collect_early_trace.cu \
		src/sd_tokenizer.cpp \
		src/sd_model.cu \
		src/sd_tieq_moe.cu \
		src/sd_attention.cu \
		src/sd_engram.cu \
		src/sd_dense_kernels.cu \
		src/sd_gguf.cpp \
		-o $@ $(LDFLAGS)

clean:
	rm -rf $(BUILD_DIR)
