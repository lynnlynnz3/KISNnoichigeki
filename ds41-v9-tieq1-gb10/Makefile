# ==============================================================================
# KISNnoichigeki V9 — Pure TIEQ1 + TXDR-TIEQ1 + PM6_Sim Phase-Modulation Engine
# Target: DeepSeek-V4.1-Flash-1214 (552B MoE) on 1x DGX Spark (GB10 sm_121a)
# ==============================================================================
# Beginner notes / 初心者向けメモ:
#   - SM_ARCH controls target GPU architecture (works on both x86_64 and ARM64 Linux):
#       DGX Spark GB10 = sm_121a (default), RTX 5090 = sm_120, H100 = sm_90,
#       RTX 4090 = sm_89, RTX 3090 = sm_86, V100 = sm_70 (compiles; sm_80+ recommended for runtime BF16)
#   - Example (RTX 3090 / x86_64): make -j8 SM_ARCH=sm_86 all
#   - liburing-dev is auto-detected (HAS_LIBURING=1 when installed, else portable POSIX pread fallback)
#   - --ptxas-options=-v verifies 0 B stack frame / 0 B register spill on TIEQ1/TXDR/PM6_Sim kernels
#   - Always run build/bench_txdr_tieq1_gate1 to verify TXDR residual stats & 0-error TXDR bit-exactness
# ==============================================================================

NVCC         ?= $(shell if [ -x /usr/local/cuda/bin/nvcc ]; then echo /usr/local/cuda/bin/nvcc; else command -v nvcc 2>/dev/null || echo nvcc; fi)
CXX          ?= g++
SM_ARCH      ?= sm_121a
COMPUTE_ARCH ?= $(patsubst sm_%,compute_%,$(SM_ARCH))

# Auto-detect optional liburing-dev (falls back cleanly to portable POSIX pread when absent)
HAS_LIBURING ?= $(shell printf '#include <liburing.h>\nint main(){return 0;}\n' | $(CXX) -x c++ - -luring -o /dev/null 2>/dev/null && echo 1 || echo 0)
ifeq ($(HAS_LIBURING),1)
  URING_CFLAGS := -DSD_HAS_LIBURING=1
  URING_LD     := -luring
else
  URING_CFLAGS := -DSD_HAS_LIBURING=0
  URING_LD     :=
endif

INCLUDES  := -Iinclude
NVCCFLAGS := -O3 -std=c++17 -gencode arch=$(COMPUTE_ARCH),code=$(SM_ARCH) -use_fast_math \
             $(URING_CFLAGS) \
             --ptxas-options=-v \
             -Xcompiler '-Wall -Wextra -Wno-unused-function -pthread' \
             $(INCLUDES)
LDFLAGS   := -lcudart -lcublas $(URING_LD) -lpthread

BUILD_DIR := build

.PHONY: all clean server tools gate1

all: server tools gate1

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

server: $(BUILD_DIR)/sd_server $(BUILD_DIR)/tcp_pack_srv_sf

tools: $(BUILD_DIR)/gguf_to_ds41_exact_pack \
       $(BUILD_DIR)/bench_collect_tieq1_calib \
       $(BUILD_DIR)/convert_mxfp4_to_tieq_v1_e8 \
       $(BUILD_DIR)/convert_mxfp4_to_tieq1x3 \
       $(BUILD_DIR)/convert_tieq1x3_ldlq \
       $(BUILD_DIR)/convert_eb64_bypass \
       $(BUILD_DIR)/convert_txdr_tieq1 \
       $(BUILD_DIR)/gen_txdr_tieq1_lut

gate1: $(BUILD_DIR)/bench_txdr_tieq1_gate1 $(BUILD_DIR)/bench_sd_gpu_layer $(BUILD_DIR)/bench_v9_scientific_audit

$(BUILD_DIR)/sd_server: src/sd_server.cpp src/sd_dspark.cu src/sd_tokenizer.cpp \
                        src/sd_model.cu src/sd_tieq_moe.cu src/sd_attention.cu \
                        src/sd_engram.cu src/sd_dense_kernels.cu src/sd_gguf.cpp \
                        include/sd_config.hpp include/sd_gguf.hpp include/sd_dense_kernels.cuh \
                        include/sd_attention.cuh include/sd_engram.hpp include/sd_tieq_moe.cuh \
                        include/sd_tieq_svq8_lut.cuh include/sd_tieq_v3_lut.cuh \
                        include/sd_tieq_e8_lut.cuh \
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

$(BUILD_DIR)/convert_mxfp4_to_tieq_v1_e8: src/convert_mxfp4_to_tieq_v1_e8.cu include/sd_tieq_e8_lut.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) src/convert_mxfp4_to_tieq_v1_e8.cu -o $@ $(LDFLAGS) -lcusolver

$(BUILD_DIR)/convert_mxfp4_to_tieq1x3: src/convert_mxfp4_to_tieq1x3.cu include/sd_tieq_v3_lut.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) src/convert_mxfp4_to_tieq1x3.cu -o $@ $(LDFLAGS)

$(BUILD_DIR)/convert_tieq1x3_ldlq: src/convert_tieq1x3_ldlq.cu include/sd_tieq_v3_lut.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) src/convert_tieq1x3_ldlq.cu -o $@ $(LDFLAGS) -lcusolver

$(BUILD_DIR)/convert_eb64_bypass: src/convert_eb64_bypass.cu include/sd_tieq_v3_lut.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) src/convert_eb64_bypass.cu -o $@ $(LDFLAGS) -lcusolver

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

$(BUILD_DIR)/bench_v9_scientific_audit: src/bench_v9_scientific_audit.cu src/sd_tokenizer.cpp \
                                        src/sd_model.cu src/sd_tieq_moe.cu src/sd_attention.cu \
                                        src/sd_engram.cu src/sd_dense_kernels.cu src/sd_gguf.cpp \
                                        include/sd_config.hpp include/sd_gguf.hpp include/sd_dense_kernels.cuh \
                                        include/sd_attention.cuh include/sd_engram.hpp include/sd_tieq_moe.cuh \
                                        include/sd_tieq_svq8_lut.cuh include/sd_tieq_v3_lut.cuh \
                                        include/sd_tieq_e8_lut.cuh \
                                        include/sd_txdr_lut.cuh include/sd_txdr_tieq1_lut.cuh \
                                        include/sd_model.hpp include/sd_tokenizer.hpp \
                                        | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) \
		src/bench_v9_scientific_audit.cu \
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
