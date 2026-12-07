// ============================================================================
// KISNnoichigeki — Heterogeneous Multi-GPU Unit-Level MoE Engine (CUDA)
// ============================================================================
// Overview (English):
//   Extends unit-level MoE batch-union execution for heterogeneous multi-GPU +
//   DRAM systems (e.g., 2x RTX 3090 + 9x Tesla V100 16 GB PCIe Gen3 x4 + DRAM)
//   with two opt-in capabilities:
//     1. int4 Symmetric Per-Row SVD Sketch (GGML_CUDA_UNIT_MOE_INT4_SKETCH=1):
//        Packs 8 int4 values into 4 bytes (low nibbles = elems 0..3, high nibbles
//        = elems 4..7, bias +8) and computes dot products in two instructions
//        (__vsub4 + __dp4a). Halves sketch VRAM so 16 GB V100s can run rank=32/64
//        while preserving 98.8% of int8 rank=64 sketch energy.
//     2. DRAM Cold-Expert Unit Interception (GGML_CUDA_UNIT_MOE_COLD=1):
//        Applies the same top-K union neuron selection to pinned host-DRAM cold
//        experts (ffn_moe_up / ffn_moe_gate), cutting PCIe Gen3 x4 traffic.
//
// Responsibilities / Out of Scope:
//   - Owns: per-GPU sketch loading/quantization, batch-union unit planning, and
//     VRAM/DRAM unit-subset GEMV kernels.
//   - Does NOT modify standard mul_mat_id when GGML_CUDA_UNIT_MOE is unset.
//   - Leaves row-major IQ3_XXS ffn_moe_down on exact mul_mat_id (no layout change).
//
// R850（Node-B (11-GPU) 異種 11-GPU + DRAM）：
//   R817（unit_moe_r817.cu）を拡張し、以下 2 点を opt-in で追加する：
//   1. int4 対称行量子化スケッチ（GGML_CUDA_UNIT_MOE_INT4_SKETCH=1）：
//      スケッチの VRAM 消費を正確に 1/2 へ圧縮し、V100（空き ~283 MB）でも
//      rank=16 → rank=32（同一 VRAM）・rank=64（従来比 1/2 VRAM、energy 98.8% 保持）を
//      VRAM 常駐のまま実行可能にする。8 要素を 4 バイト（下位ニブル 0..3 / 上位ニブル 4..7）
//      に詰めることで、__vsub4 + __dp4a の 2 命令でデコード・内積する。
//   2. DRAM 側 cold expert のユニット単位 MoE（GGML_CUDA_UNIT_MOE_COLD=1）：
//      pinned CUDA_Host（ホスト DRAM）上の ffn_moe_up / ffn_moe_gate に対しても
//      上位 K 本の和集合行だけを直接読み出し、PCIe 転送量と計算量を削減する。
//
// 扱わないこと：
//   - GGML_CUDA_UNIT_MOE 未指定時の通常 mul_mat_id 経路の変更。
//   - GGML_CUDA_UNIT_MOE_INT4_SKETCH 未指定時の既存 int8 スケッチ挙動の変更。
//   - ffn_moe_down のレイアウト変換（row-major IQ3_XXS のため既存 mul_mat_id で正確計算）。
//
// 所有権と同期：
//   - g_um[device] は GPU デバイスごとに独立に保持し、初回スケッチ読込時のみ g_um_mutex で直列化する。
//   - hot（VRAM）と cold（DRAM）で last_layer / last_ids / plan を分離し、同層内での誤再利用を防ぐ。
//   - ids の D2H コピー後に cudaStreamSynchronize を行い、host 側プラン生成との競合を防ぐ。
#include "unit-moe-r817.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace {

// モデル固有定数（DeepSeek-V4.1-Flash-1017）
constexpr int      kUmEmbd                 = 5120;
constexpr int      kUmFf                   = 2304;
constexpr int      kUmSketchExperts        = 384;
constexpr int      kUmSketchFileRank       = 128;      // sketch-XX.bin に保存されている元 rank
constexpr int      kUmMaxDevices           = GGML_CUDA_MAX_DEVICES;
constexpr int      kUmMaxLayers            = 64;
constexpr int      kUmSubBlockElems        = 32;
constexpr int      kUmNumSubBlocks         = kUmEmbd / kUmSubBlockElems; // 160
constexpr int      kUmIq3BlockBytes        = 98;       // IQ3_XXS 1 スーパーブロック（256 要素）のバイト数
constexpr int      kUmFfWords              = kUmFf / 32; // 72

// カーネル構成定数
constexpr int      kUmWarpThreads          = 32;
constexpr int      kUmMaxTokPerPass        = 16;
constexpr int      kUmProjectWarps         = 8;
constexpr int      kUmScoreThreads         = 256;
constexpr int      kUmScoreBits            = 31;
constexpr int      kUmRowWarps             = 8;

// 量子化・環境変数既定値
constexpr int      kUmDefaultRank          = 64;
constexpr int      kUmDefaultK             = 256;
constexpr int      kUmDefaultColdK         = 768;
constexpr float    kUmInt8Max              = 127.0f;
constexpr float    kUmInt4Max              = 7.0f;
constexpr int      kUmInt4Bias             = 8;        // signed [-7..7] -> unsigned nibble [1..15]
constexpr uint32_t kUmInt4BiasWord         = 0x08080808u;
constexpr uint32_t kUmInt4LowNibbleMask    = 0x0f0f0f0fu;
constexpr int      kUmInt4GroupElems       = 8;        // 8 要素を 4 バイトへパック
constexpr int      kUmInt4GroupBytes       = 4;
constexpr uint32_t kUmSignBitsMask         = 0x08040201u;

struct um_plan {
    int n_act   = 0;
    int n_pairs = 0;
    const int32_t * expert   = nullptr; // [n_act] hot/cold テンソル内の expert 番号
    const int32_t * tok_off  = nullptr; // [n_act + 1]
    const int32_t * tok_t    = nullptr; // [n_pairs]
    const int32_t * tok_ts   = nullptr; // [n_pairs] token * k + slot
    const int32_t * pair_act = nullptr; // [n_pairs]
};

// 1 層分のスケッチ（VRAM 常駐）。use_int4=false なら int8、true なら 4-bit パック格納。
struct um_sketch {
    int      r        = 0;
    int      n_exp    = 0;
    bool     use_int4 = false;
    uint8_t * vh[2]   = {}; // int8: [n_exp][r][EMBD], int4: [n_exp][r][EMBD/2]
    float   * vh_s[2] = {}; // [n_exp][r]
    uint8_t * us[2]   = {}; // int8: [n_exp][FF][r],   int4: [n_exp][FF][r/2]
    float   * us_s[2] = {}; // [n_exp][FF]
};

struct um_selection_cache {
    int                  last_layer = -1;
    std::vector<int32_t> last_ids;
    um_plan              plan{};
    size_t               cap_act   = 0;
    size_t               cap_pairs = 0;
    size_t               cap_plan  = 0;
    size_t               cap_list  = 0;
    size_t               cap_nu    = 0;
    float    * h        = nullptr;
    uint32_t * bits     = nullptr;
    int32_t  * list     = nullptr;
    int32_t  * n_u      = nullptr;
    int32_t  * plan_buf = nullptr;
};

struct um_device_state {
    um_sketch          sketch_hot[kUmMaxLayers];
    um_sketch          sketch_cold[kUmMaxLayers];
    um_selection_cache sel_hot;
    um_selection_cache sel_cold;

    // 入力 x の量子化スクラッチ（同層 hot/cold 間で共有可）
    size_t   cap_tok = 0;
    size_t   cap_xd  = 0;
    int8_t * xq      = nullptr;
    float  * xd      = nullptr;

    long long calls_hot  = 0;
    long long calls_cold = 0;
};

um_device_state g_um[kUmMaxDevices];
std::mutex      g_um_mutex;

int um_env_int(const char * name, int def) {
    const char * v = getenv(name);
    return v ? atoi(v) : def;
}

bool um_env_flag(const char * name) {
    const char * v = getenv(name);
    return v != nullptr && atoi(v) != 0;
}

struct um_inv_table {
    std::vector<int32_t> data;
    int n_layer = 0;
    int stride  = 0;
};

const um_inv_table & um_load_inv_table(const char * env_name, um_inv_table & cache) {
    if (cache.data.empty()) {
        const char * path = getenv(env_name);
        GGML_ASSERT(path && "required unit-moe inv table env var is not set");
        FILE * f = fopen(path, "rb");
        GGML_ASSERT(f && "failed to open unit-moe inv table file");
        int32_t hdr[2];
        GGML_ASSERT(fread(hdr, sizeof(hdr), 1, f) == 1);
        cache.n_layer = hdr[0];
        cache.stride  = hdr[1];
        cache.data.resize(static_cast<size_t>(cache.n_layer) * static_cast<size_t>(cache.stride));
        GGML_ASSERT(fread(cache.data.data(), sizeof(int32_t), cache.data.size(), f) == cache.data.size());
        fclose(f);
    }
    return cache;
}

const um_inv_table & um_hot_inv() {
    static um_inv_table tbl;
    return um_load_inv_table("GGML_CUDA_UNIT_MOE_HOT_INV", tbl);
}

const um_inv_table & um_cold_inv() {
    static um_inv_table tbl;
    return um_load_inv_table("GGML_CUDA_UNIT_MOE_COLD_INV", tbl);
}

// 1 行の int8 配列（長さ len、8 の倍数）を対称 int4（[-7..7]、バイアス +8）へパックする。
// 8 要素ごと 4 バイトに詰め、下位ニブルに要素 0..3、上位ニブルに要素 4..7 を配置する。
float um_pack_row_int4(const int8_t * src, int len, uint8_t * dst) {
    int amax = 0;
    for (int i = 0; i < len; ++i) {
        const int a = src[i] < 0 ? -static_cast<int>(src[i]) : static_cast<int>(src[i]);
        if (a > amax) {
            amax = a;
        }
    }
    const float scale = amax > 0 ? (static_cast<float>(amax) / kUmInt4Max) : 0.0f;
    const float inv_s = scale > 0.0f ? (1.0f / scale) : 0.0f;
    for (int i = 0; i < len; i += kUmInt4GroupElems) {
        uint8_t * out = dst + (i / 2);
        for (int b = 0; b < kUmInt4GroupBytes; ++b) {
            int q0 = static_cast<int>(lrintf(static_cast<float>(src[i + b]) * inv_s));
            int q1 = static_cast<int>(lrintf(static_cast<float>(src[i + 4 + b]) * inv_s));
            q0 = std::max(-7, std::min(7, q0));
            q1 = std::max(-7, std::min(7, q1));
            out[b] = static_cast<uint8_t>((q0 + kUmInt4Bias) | ((q1 + kUmInt4Bias) << 4));
        }
    }
    return scale;
}

// 1 層分のスケッチ（rank 128 元ファイル）から、指定逆引き表の expert 分だけ切り出して VRAM に載せる。
void um_load_sketch(um_sketch & s, int il, int r, bool is_cold, bool use_int4) {
    const char * dir = getenv("GGML_CUDA_UNIT_MOE_SKETCH_DIR");
    GGML_ASSERT(dir && "GGML_CUDA_UNIT_MOE_SKETCH_DIR is required");
    const um_inv_table & inv = is_cold ? um_cold_inv() : um_hot_inv();
    GGML_ASSERT(il < inv.n_layer);

    std::vector<int> orig_ids;
    for (int h = 0; h < inv.stride && inv.data[static_cast<size_t>(il) * inv.stride + h] >= 0; ++h) {
        orig_ids.push_back(inv.data[static_cast<size_t>(il) * inv.stride + h]);
    }
    const size_t n_exp = orig_ids.size();
    s.r        = r;
    s.n_exp    = static_cast<int>(n_exp);
    s.use_int4 = use_int4;
    if (n_exp == 0) {
        return;
    }

    const size_t E = kUmSketchExperts;
    const size_t R = kUmSketchFileRank;
    const size_t vh_bytes  = E * R * kUmEmbd;
    const size_t vhs_bytes = E * R * sizeof(float);
    const size_t us_bytes  = E * kUmFf * R;
    const size_t uss_bytes = E * kUmFf * sizeof(float);
    const size_t part      = vh_bytes + vhs_bytes + us_bytes + uss_bytes;

    char path[1024];
    snprintf(path, sizeof(path), "%s/sketch-%02d.bin", dir, il);
    FILE * f = fopen(path, "rb");
    GGML_ASSERT(f && "failed to open sketch file");
    std::vector<char> buf(2 * part);
    GGML_ASSERT(fread(buf.data(), 1, buf.size(), f) == buf.size());
    fclose(f);

    const size_t vh_row_bytes = use_int4 ? static_cast<size_t>(kUmEmbd / 2) : static_cast<size_t>(kUmEmbd);
    const size_t us_row_bytes = use_int4 ? static_cast<size_t>(r / 2)       : static_cast<size_t>(r);

    std::vector<uint8_t> vh(n_exp * static_cast<size_t>(r) * vh_row_bytes);
    std::vector<uint8_t> us(n_exp * static_cast<size_t>(kUmFf) * us_row_bytes);
    std::vector<float>   vhs(n_exp * static_cast<size_t>(r));
    std::vector<float>   uss(n_exp * static_cast<size_t>(kUmFf));

    for (int w = 0; w < 2; ++w) {
        const char   * base    = buf.data() + static_cast<size_t>(w) * part;
        const int8_t * src_vh  = reinterpret_cast<const int8_t *>(base);
        const float  * src_vhs = reinterpret_cast<const float  *>(base + vh_bytes);
        const int8_t * src_us  = reinterpret_cast<const int8_t *>(base + vh_bytes + vhs_bytes);
        const float  * src_uss = reinterpret_cast<const float  *>(base + vh_bytes + vhs_bytes + us_bytes);

        for (size_t h = 0; h < n_exp; ++h) {
            const size_t e = static_cast<size_t>(orig_ids[h]);
            for (int ri = 0; ri < r; ++ri) {
                const int8_t * row_src = src_vh + (e * R + static_cast<size_t>(ri)) * kUmEmbd;
                uint8_t      * row_dst = &vh[(h * static_cast<size_t>(r) + static_cast<size_t>(ri)) * vh_row_bytes];
                const float orig_s = src_vhs[e * R + static_cast<size_t>(ri)];
                if (use_int4) {
                    const float q4_s = um_pack_row_int4(row_src, kUmEmbd, row_dst);
                    vhs[h * static_cast<size_t>(r) + static_cast<size_t>(ri)] = orig_s * q4_s;
                } else {
                    memcpy(row_dst, row_src, vh_row_bytes);
                    vhs[h * static_cast<size_t>(r) + static_cast<size_t>(ri)] = orig_s;
                }
            }
            for (int u = 0; u < kUmFf; ++u) {
                const int8_t * row_src = src_us + (e * kUmFf + static_cast<size_t>(u)) * R;
                uint8_t      * row_dst = &us[(h * kUmFf + static_cast<size_t>(u)) * us_row_bytes];
                const float orig_s = src_uss[e * kUmFf + static_cast<size_t>(u)];
                if (use_int4) {
                    const float q4_s = um_pack_row_int4(row_src, r, row_dst);
                    uss[h * kUmFf + static_cast<size_t>(u)] = orig_s * q4_s;
                } else {
                    memcpy(row_dst, row_src, us_row_bytes);
                    uss[h * kUmFf + static_cast<size_t>(u)] = orig_s;
                }
            }
        }
        CUDA_CHECK(cudaMalloc(&s.vh[w], vh.size()));
        CUDA_CHECK(cudaMemcpy(s.vh[w], vh.data(), vh.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&s.us[w], us.size()));
        CUDA_CHECK(cudaMemcpy(s.us[w], us.data(), us.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&s.vh_s[w], vhs.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(s.vh_s[w], vhs.data(), vhs.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&s.us_s[w], uss.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(s.us_s[w], uss.data(), uss.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    const double mb = 2.0 * static_cast<double>(vh.size() + us.size() + (vhs.size() + uss.size()) * sizeof(float)) / 1e6;
    GGML_LOG_INFO("R850: sketch[%s] layer %d dev %d: %zu experts, rank %d (%s), %.1f MB\n",
                  is_cold ? "cold" : "hot", il, ggml_cuda_get_device(), n_exp, r,
                  use_int4 ? "int4" : "int8", mb);
}

bool um_parse_layer(const char * name, const char * prefix, int & il) {
    const size_t n = strlen(prefix);
    if (strncmp(name, prefix, n) != 0) {
        return false;
    }
    il = atoi(name + n);
    return true;
}

__global__ void um_quantize_x(const float * x, int8_t * xq, float * xd) {
    const int t = blockIdx.x;
    const int b = threadIdx.x;
    if (b >= kUmNumSubBlocks) {
        return;
    }
    const float * v = x + static_cast<int64_t>(t) * kUmEmbd + b * kUmSubBlockElems;
    float amax = 0.0f;
    for (int i = 0; i < kUmSubBlockElems; ++i) {
        amax = fmaxf(amax, fabsf(v[i]));
    }
    const float d  = amax / kUmInt8Max;
    const float id = d > 0.0f ? (1.0f / d) : 0.0f;
    for (int i = 0; i < kUmSubBlockElems; ++i) {
        xq[static_cast<int64_t>(t) * kUmEmbd + b * kUmSubBlockElems + i] = static_cast<int8_t>(lrintf(v[i] * id));
    }
    xd[t * kUmNumSubBlocks + b] = d;
}

// int8 スケッチ射影（既存 R817 と同一計算）
__global__ void um_project_int8(const uint8_t * vh0, const uint8_t * vh1, const float * vs0, const float * vs1, int r,
                                const int8_t * xq, const float * xd, um_plan p, float * h) {
    const int a    = blockIdx.x;
    const int w    = blockIdx.y;
    const int ri   = blockIdx.z * kUmProjectWarps + threadIdx.x / kUmWarpThreads;
    const int lane = threadIdx.x % kUmWarpThreads;
    if (ri >= r) {
        return;
    }
    const int64_t e = p.expert[a];
    const int * row = reinterpret_cast<const int *>((w ? vh1 : vh0) + (e * r + ri) * kUmEmbd);
    const float rs  = (w ? vs1 : vs0)[e * r + ri];
    const int t0    = p.tok_off[a];
    const int nt    = p.tok_off[a + 1] - t0;

    for (int c = 0; c < nt; c += kUmMaxTokPerPass) {
        const int cn = min(kUmMaxTokPerPass, nt - c);
        float acc[kUmMaxTokPerPass];
#pragma unroll
        for (int i = 0; i < kUmMaxTokPerPass; ++i) acc[i] = 0.0f;

        for (int sb = lane; sb < kUmNumSubBlocks; sb += kUmWarpThreads) {
            int wv[kUmSubBlockElems / 4];
#pragma unroll
            for (int q = 0; q < kUmSubBlockElems / 4; ++q) {
                wv[q] = row[sb * (kUmSubBlockElems / 4) + q];
            }
#pragma unroll
            for (int i = 0; i < kUmMaxTokPerPass; ++i) {
                if (i >= cn) break;
                const int t = p.tok_t[t0 + c + i];
                const int * x = reinterpret_cast<const int *>(xq + static_cast<int64_t>(t) * kUmEmbd) + sb * (kUmSubBlockElems / 4);
                int si = 0;
#pragma unroll
                for (int q = 0; q < kUmSubBlockElems / 4; ++q) {
                    si = ggml_cuda_dp4a(wv[q], x[q], si);
                }
                acc[i] += xd[t * kUmNumSubBlocks + sb] * static_cast<float>(si);
            }
        }
#pragma unroll
        for (int i = 0; i < kUmMaxTokPerPass; ++i) {
            if (i >= cn) break;
            float v = acc[i];
            for (int o = kUmWarpThreads / 2; o > 0; o /= 2) {
                v += __shfl_xor_sync(0xffffffff, v, o);
            }
            if (lane == 0) {
                h[(static_cast<int64_t>(t0 + c + i) * 2 + w) * r + ri] = v * rs;
            }
        }
    }
}

// R850: int4 パック済みスケッチ射影（32 要素 = 4 個の uint32_t をロードし __vsub4 + __dp4a）
__global__ void um_project_int4(const uint8_t * vh0, const uint8_t * vh1, const float * vs0, const float * vs1, int r,
                                const int8_t * xq, const float * xd, um_plan p, float * h) {
    const int a    = blockIdx.x;
    const int w    = blockIdx.y;
    const int ri   = blockIdx.z * kUmProjectWarps + threadIdx.x / kUmWarpThreads;
    const int lane = threadIdx.x % kUmWarpThreads;
    if (ri >= r) {
        return;
    }
    const int64_t e = p.expert[a];
    const uint32_t * row = reinterpret_cast<const uint32_t *>((w ? vh1 : vh0) + (e * r + ri) * (kUmEmbd / 2));
    const float rs = (w ? vs1 : vs0)[e * r + ri];
    const int t0   = p.tok_off[a];
    const int nt   = p.tok_off[a + 1] - t0;

    for (int c = 0; c < nt; c += kUmMaxTokPerPass) {
        const int cn = min(kUmMaxTokPerPass, nt - c);
        float acc[kUmMaxTokPerPass];
#pragma unroll
        for (int i = 0; i < kUmMaxTokPerPass; ++i) acc[i] = 0.0f;

        for (int sb = lane; sb < kUmNumSubBlocks; sb += kUmWarpThreads) {
            int wv[kUmSubBlockElems / 4];
            // 32 要素 = 4 グループ × 8 要素（4 個の uint32_t）を 8 個の int8x4 へ展開
#pragma unroll
            for (int g = 0; g < kUmSubBlockElems / kUmInt4GroupElems; ++g) {
                const uint32_t pk = row[sb * (kUmSubBlockElems / kUmInt4GroupElems) + g];
                wv[2 * g + 0] = __vsub4(static_cast<int>(pk & kUmInt4LowNibbleMask), static_cast<int>(kUmInt4BiasWord));
                wv[2 * g + 1] = __vsub4(static_cast<int>((pk >> 4) & kUmInt4LowNibbleMask), static_cast<int>(kUmInt4BiasWord));
            }
#pragma unroll
            for (int i = 0; i < kUmMaxTokPerPass; ++i) {
                if (i >= cn) break;
                const int t = p.tok_t[t0 + c + i];
                const int * x = reinterpret_cast<const int *>(xq + static_cast<int64_t>(t) * kUmEmbd) + sb * (kUmSubBlockElems / 4);
                int si = 0;
#pragma unroll
                for (int q = 0; q < kUmSubBlockElems / 4; ++q) {
                    si = ggml_cuda_dp4a(wv[q], x[q], si);
                }
                acc[i] += xd[t * kUmNumSubBlocks + sb] * static_cast<float>(si);
            }
        }
#pragma unroll
        for (int i = 0; i < kUmMaxTokPerPass; ++i) {
            if (i >= cn) break;
            float v = acc[i];
            for (int o = kUmWarpThreads / 2; o > 0; o /= 2) {
                v += __shfl_xor_sync(0xffffffff, v, o);
            }
            if (lane == 0) {
                h[(static_cast<int64_t>(t0 + c + i) * 2 + w) * r + ri] = v * rs;
            }
        }
    }
}

template <bool UseInt4>
__global__ void um_score_topk(const uint8_t * us0, const uint8_t * us1, const float * ss0, const float * ss1, int r,
                              const float * h, um_plan p, int k_top, uint32_t * bits) {
    __shared__ float    hs[2][kUmSketchFileRank];
    __shared__ uint32_t score_bits[kUmFf];
    __shared__ int      count;

    const int j   = blockIdx.x;
    const int a   = p.pair_act[j];
    const int tid = threadIdx.x;
    const int64_t e = p.expert[a];

    for (int i = tid; i < 2 * r; i += kUmScoreThreads) {
        hs[i / r][i % r] = h[static_cast<int64_t>(j) * 2 * r + i];
    }
    __syncthreads();

    for (int u = tid; u < kUmFf; u += kUmScoreThreads) {
        float gv[2];
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            float acc = 0.0f;
            if constexpr (UseInt4) {
                const uint32_t * row = reinterpret_cast<const uint32_t *>((w ? us1 : us0) + (e * kUmFf + u) * (r / 2));
                for (int q = 0; q < r; q += kUmInt4GroupElems) {
                    const uint32_t pk = row[q / kUmInt4GroupElems];
                    const int w0 = __vsub4(static_cast<int>(pk & kUmInt4LowNibbleMask), static_cast<int>(kUmInt4BiasWord));
                    const int w1 = __vsub4(static_cast<int>((pk >> 4) & kUmInt4LowNibbleMask), static_cast<int>(kUmInt4BiasWord));
                    acc += hs[w][q + 0] * static_cast<float>(static_cast<int8_t>(w0))
                         + hs[w][q + 1] * static_cast<float>(static_cast<int8_t>(w0 >> 8))
                         + hs[w][q + 2] * static_cast<float>(static_cast<int8_t>(w0 >> 16))
                         + hs[w][q + 3] * static_cast<float>(static_cast<int8_t>(w0 >> 24))
                         + hs[w][q + 4] * static_cast<float>(static_cast<int8_t>(w1))
                         + hs[w][q + 5] * static_cast<float>(static_cast<int8_t>(w1 >> 8))
                         + hs[w][q + 6] * static_cast<float>(static_cast<int8_t>(w1 >> 16))
                         + hs[w][q + 7] * static_cast<float>(static_cast<int8_t>(w1 >> 24));
                }
            } else {
                const int8_t * row = reinterpret_cast<const int8_t *>((w ? us1 : us0) + (e * kUmFf + u) * r);
                for (int q = 0; q < r; q += 4) {
                    const int v = *reinterpret_cast<const int *>(row + q);
                    acc += hs[w][q + 0] * static_cast<float>(static_cast<int8_t>(v))
                         + hs[w][q + 1] * static_cast<float>(static_cast<int8_t>(v >> 8))
                         + hs[w][q + 2] * static_cast<float>(static_cast<int8_t>(v >> 16))
                         + hs[w][q + 3] * static_cast<float>(static_cast<int8_t>(v >> 24));
                }
            }
            gv[w] = acc * (w ? ss1 : ss0)[e * kUmFf + u];
        }
        score_bits[u] = __float_as_uint(fabsf(gv[0] / (1.0f + __expf(-gv[0])) * gv[1]));
    }

    uint32_t thr = 0;
    for (int b = kUmScoreBits - 1; b >= 0; --b) {
        const uint32_t cand = thr | (1u << b);
        if (tid == 0) {
            count = 0;
        }
        __syncthreads();
        int mine = 0;
        for (int u = tid; u < kUmFf; u += kUmScoreThreads) {
            mine += (score_bits[u] >= cand);
        }
        atomicAdd(&count, mine);
        __syncthreads();
        if (count >= k_top) {
            thr = cand;
        }
        __syncthreads();
    }
    for (int u = tid; u < kUmFf; u += kUmScoreThreads) {
        if (score_bits[u] >= thr) {
            atomicOr(&bits[static_cast<int64_t>(a) * kUmFfWords + u / 32], 1u << (u % 32));
        }
    }
}

__global__ void um_compact(const uint32_t * bits, int32_t * list, int32_t * n_u) {
    __shared__ int off[kUmFfWords + 1];
    const int a  = blockIdx.x;
    const int wi = threadIdx.x;
    const uint32_t word = bits[static_cast<int64_t>(a) * kUmFfWords + wi];
    off[wi + 1] = __popc(word);
    if (wi == 0) {
        off[0] = 0;
    }
    __syncthreads();
    if (wi == 0) {
        for (int i = 1; i <= kUmFfWords; ++i) {
            off[i] += off[i - 1];
        }
    }
    __syncthreads();
    int o = off[wi];
    for (uint32_t m = word; m; m &= m - 1) {
        list[static_cast<int64_t>(a) * kUmFf + o++] = wi * 32 + __ffs(m) - 1;
    }
    if (wi == 0) {
        n_u[a] = off[kUmFfWords];
    }
}

__global__ void um_rows(const char * w0, size_t nb01, size_t nb02, const int8_t * xq, const float * xd, um_plan p,
                        const int32_t * list, const int32_t * n_u, float * dst) {
    const int a    = blockIdx.x;
    const int k    = blockIdx.y * kUmRowWarps + threadIdx.x / kUmWarpThreads;
    const int lane = threadIdx.x % kUmWarpThreads;
    if (blockIdx.y * kUmRowWarps >= n_u[a]) {
        return;
    }
    __shared__ uint32_t grid[256];
    __shared__ uint8_t  ksigns[128];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) grid[i]   = iq3xxs_grid[i];
    for (int i = threadIdx.x; i < 128; i += blockDim.x) ksigns[i] = ksigns_iq2xs[i];
    __syncthreads();
    if (k >= n_u[a]) {
        return;
    }
    const int64_t e = p.expert[a];
    const int64_t u = list[static_cast<int64_t>(a) * kUmFf + k];
    const uint8_t * row = reinterpret_cast<const uint8_t *>(w0 + e * nb02 + u * nb01);
    const int t0 = p.tok_off[a];
    const int nt = p.tok_off[a + 1] - t0;

    for (int c = 0; c < nt; c += kUmMaxTokPerPass) {
        const int cn = min(kUmMaxTokPerPass, nt - c);
        float g[kUmMaxTokPerPass];
#pragma unroll
        for (int i = 0; i < kUmMaxTokPerPass; ++i) g[i] = 0.0f;

        for (int sb = lane; sb < kUmNumSubBlocks; sb += kUmWarpThreads) {
            const int ib   = sb / (QK_K / kUmSubBlockElems);
            const int ib32 = sb % (QK_K / kUmSubBlockElems);
            const uint8_t * blk = row + ib * kUmIq3BlockBytes;
            const uint8_t * qs  = blk + 2 + 8 * ib32;
            uint32_t aux32;
            memcpy(&aux32, blk + 2 + QK_K / 4 + 4 * ib32, sizeof(aux32));
            const float db = __half2float(*reinterpret_cast<const half *>(blk)) * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
            int wq[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t signs = ksigns[(aux32 >> (7 * l)) & 127];
                const int m0 = __vcmpne4(((signs & 0x0f) * 0x01010101u) & kUmSignBitsMask, 0);
                const int m1 = __vcmpne4((((signs >> 4) & 0x0f) * 0x01010101u) & kUmSignBitsMask, 0);
                wq[2 * l + 0] = __vsub4(static_cast<int>(grid[qs[2 * l + 0]]) ^ m0, m0);
                wq[2 * l + 1] = __vsub4(static_cast<int>(grid[qs[2 * l + 1]]) ^ m1, m1);
            }
#pragma unroll
            for (int i = 0; i < kUmMaxTokPerPass; ++i) {
                if (i >= cn) break;
                const int t = p.tok_t[t0 + c + i];
                const int * x = reinterpret_cast<const int *>(xq + static_cast<int64_t>(t) * kUmEmbd) + sb * (kUmSubBlockElems / 4);
                int s = 0;
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    s = ggml_cuda_dp4a(wq[q], x[q], s);
                }
                g[i] += db * xd[t * kUmNumSubBlocks + sb] * static_cast<float>(s);
            }
        }
#pragma unroll
        for (int i = 0; i < kUmMaxTokPerPass; ++i) {
            if (i >= cn) break;
            float v = g[i];
            for (int o = kUmWarpThreads / 2; o > 0; o /= 2) {
                v += __shfl_xor_sync(0xffffffff, v, o);
            }
            if (lane == 0) {
                dst[static_cast<int64_t>(p.tok_ts[t0 + c + i]) * kUmFf + u] = v;
            }
        }
    }
}

template <class T>
void um_grow(T *& ptr, size_t & cap, size_t need) {
    if (need <= cap) {
        return;
    }
    if (ptr != nullptr) {
        CUDA_CHECK(cudaFree(ptr));
    }
    CUDA_CHECK(cudaMalloc(&ptr, need * sizeof(T)));
    cap = need;
}

} // namespace

bool ggml_cuda_unit_moe_applies(const ggml_tensor * dst) {
    static const bool enabled      = um_env_flag("GGML_CUDA_UNIT_MOE");
    static const bool cold_enabled = um_env_flag("GGML_CUDA_UNIT_MOE_COLD");
    if (!enabled || dst->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    int il = -1;
    if (!um_parse_layer(dst->name, "ffn_moe_up-", il) && !um_parse_layer(dst->name, "ffn_moe_gate-", il)) {
        return false;
    }
    if (src0->type != GGML_TYPE_IQ3_XXS || src0->buffer == nullptr) {
        return false;
    }
    const bool is_host = ggml_backend_buffer_is_host(src0->buffer);
    if (is_host && !cold_enabled) {
        return false;
    }
    return src0->ne[0] == kUmEmbd
        && src0->ne[1] == kUmFf
        && src1->type == GGML_TYPE_F32
        && src1->ne[1] == 1
        && ggml_is_contiguous(src1)
        && dst->type == GGML_TYPE_F32
        && ggml_is_contiguous(dst)
        && il >= 0 && il < kUmMaxLayers;
}

void ggml_cuda_unit_moe_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    const int device = ggml_cuda_get_device();
    cudaStream_t stream = ctx.stream();
    um_device_state & st = g_um[device];

    static const int  rank_hot   = um_env_int("GGML_CUDA_UNIT_MOE_RANK", kUmDefaultRank);
    static const int  rank_cold  = um_env_int("GGML_CUDA_UNIT_MOE_COLD_RANK", rank_hot);
    static const int  k_top_hot  = um_env_int("GGML_CUDA_UNIT_MOE_K", kUmDefaultK);
    static const int  k_top_cold = um_env_int("GGML_CUDA_UNIT_MOE_COLD_K", kUmDefaultColdK);
    static const bool use_int4   = um_env_flag("GGML_CUDA_UNIT_MOE_INT4_SKETCH");

    const bool is_cold = ggml_backend_buffer_is_host(src0->buffer);
    const int  rank    = is_cold ? rank_cold : rank_hot;
    const int  k_top   = is_cold ? k_top_cold : k_top_hot;
    GGML_ASSERT(rank > 0 && rank <= kUmSketchFileRank && (use_int4 ? (rank % 8 == 0) : (rank % 4 == 0)));

    int il = -1;
    if (!um_parse_layer(dst->name, "ffn_moe_up-", il)) {
        um_parse_layer(dst->name, "ffn_moe_gate-", il);
    }
    const int n_used       = static_cast<int>(ids->ne[0]);
    const int n_tok        = static_cast<int>(ids->ne[1]);
    const int n_exp_tensor = static_cast<int>(src0->ne[2]);
    GGML_ASSERT(dst->ne[0] == kUmFf && dst->ne[1] == n_used && dst->ne[2] == n_tok);

    um_sketch & sk = is_cold ? st.sketch_cold[il] : st.sketch_hot[il];
    if (sk.n_exp == 0) {
        std::lock_guard<std::mutex> lock(g_um_mutex);
        if (sk.n_exp == 0) {
            um_load_sketch(sk, il, rank, is_cold, use_int4);
        }
    }

    // GPU 上の expert ID を host へ転送して同期し、層内の up/gate 間で選択結果を再利用する。
    std::vector<int32_t> h_ids(static_cast<size_t>(n_used) * static_cast<size_t>(n_tok));
    CUDA_CHECK(cudaMemcpy2DAsync(h_ids.data(), n_used * sizeof(int32_t), ids->data, ids->nb[1],
                                 n_used * sizeof(int32_t), n_tok, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    um_selection_cache & sel = is_cold ? st.sel_cold : st.sel_hot;
    if (is_cold) {
        ++st.calls_cold;
    } else {
        ++st.calls_hot;
    }
    const bool reuse = (sel.last_layer == il && sel.last_ids == h_ids);

    um_grow(st.xq, st.cap_tok, static_cast<size_t>(n_tok) * kUmEmbd);
    um_grow(st.xd, st.cap_xd,  static_cast<size_t>(n_tok) * kUmNumSubBlocks);
    um_quantize_x<<<n_tok, kUmNumSubBlocks, 0, stream>>>(reinterpret_cast<const float *>(src1->data), st.xq, st.xd);

    if (!reuse) {
        std::vector<std::vector<std::pair<int, int>>> by_e(static_cast<size_t>(n_exp_tensor));
        for (int t = 0; t < n_tok; ++t) {
            for (int s = 0; s < n_used; ++s) {
                const int e = h_ids[static_cast<size_t>(t) * n_used + s];
                if (e >= 0 && e < sk.n_exp) {
                    by_e[static_cast<size_t>(e)].push_back({ t, t * n_used + s });
                }
            }
        }
        std::vector<int32_t> expert, tok_off{ 0 }, tok_t, tok_ts, pair_act;
        for (int e = 0; e < n_exp_tensor; ++e) {
            if (by_e[static_cast<size_t>(e)].empty()) {
                continue;
            }
            const int a = static_cast<int>(expert.size());
            expert.push_back(e);
            for (auto [t, ts] : by_e[static_cast<size_t>(e)]) {
                tok_t.push_back(t);
                tok_ts.push_back(ts);
                pair_act.push_back(a);
            }
            tok_off.push_back(static_cast<int32_t>(tok_t.size()));
        }
        const int n_act   = static_cast<int>(expert.size());
        const int n_pairs = static_cast<int>(tok_t.size());
        std::vector<int32_t> packed;
        packed.reserve(static_cast<size_t>(n_act) * 2 + 1 + static_cast<size_t>(n_pairs) * 3);
        for (auto * v : { &expert, &tok_off, &tok_t, &tok_ts, &pair_act }) {
            packed.insert(packed.end(), v->begin(), v->end());
        }
        um_grow(sel.plan_buf, sel.cap_plan, std::max<size_t>(1, packed.size()));
        CUDA_CHECK(cudaMemcpyAsync(sel.plan_buf, packed.data(), packed.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        int32_t * b = sel.plan_buf;
        sel.plan = {
            n_act, n_pairs,
            b,
            b + n_act,
            b + 2 * n_act + 1,
            b + 2 * n_act + 1 + n_pairs,
            b + 2 * n_act + 1 + 2 * n_pairs
        };
        um_grow(sel.h,    sel.cap_pairs, std::max<size_t>(1, static_cast<size_t>(n_pairs) * 2 * rank));
        um_grow(sel.bits, sel.cap_act,   std::max<size_t>(1, static_cast<size_t>(n_act) * kUmFfWords));
        um_grow(sel.list, sel.cap_list,  std::max<size_t>(1, static_cast<size_t>(n_act) * kUmFf));
        um_grow(sel.n_u,  sel.cap_nu,    std::max<size_t>(1, static_cast<size_t>(n_act)));

        if (n_act > 0) {
            CUDA_CHECK(cudaMemsetAsync(sel.bits, 0, static_cast<size_t>(n_act) * kUmFfWords * sizeof(uint32_t), stream));
            const dim3 gp(n_act, 2, (rank + kUmProjectWarps - 1) / kUmProjectWarps);
            if (use_int4) {
                um_project_int4<<<gp, kUmProjectWarps * kUmWarpThreads, 0, stream>>>(
                    sk.vh[0], sk.vh[1], sk.vh_s[0], sk.vh_s[1], rank, st.xq, st.xd, sel.plan, sel.h);
                um_score_topk<true><<<n_pairs, kUmScoreThreads, 0, stream>>>(
                    sk.us[0], sk.us[1], sk.us_s[0], sk.us_s[1], rank, sel.h, sel.plan, k_top, sel.bits);
            } else {
                um_project_int8<<<gp, kUmProjectWarps * kUmWarpThreads, 0, stream>>>(
                    sk.vh[0], sk.vh[1], sk.vh_s[0], sk.vh_s[1], rank, st.xq, st.xd, sel.plan, sel.h);
                um_score_topk<false><<<n_pairs, kUmScoreThreads, 0, stream>>>(
                    sk.us[0], sk.us[1], sk.us_s[0], sk.us_s[1], rank, sel.h, sel.plan, k_top, sel.bits);
            }
            um_compact<<<n_act, kUmFfWords, 0, stream>>>(sel.bits, sel.list, sel.n_u);
        }
        sel.last_layer = il;
        sel.last_ids   = h_ids;
    }

    CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));
    if (sel.plan.n_act > 0) {
        const char * w_ptr = reinterpret_cast<const char *>(src0->data);
        if (is_cold) {
            // pinned CUDA_Host バッファのデバイス参照可能ポインタを取得（UVA 環境では src0->data と同一）。
            void * dev_ptr = nullptr;
            if (cudaHostGetDevicePointer(&dev_ptr, src0->data, 0) == cudaSuccess && dev_ptr != nullptr) {
                w_ptr = reinterpret_cast<const char *>(dev_ptr);
            } else {
                (void) cudaGetLastError();
            }
        }
        const dim3 gr(sel.plan.n_act, kUmFf / kUmRowWarps);
        um_rows<<<gr, kUmRowWarps * kUmWarpThreads, 0, stream>>>(
            w_ptr, src0->nb[1], src0->nb[2], st.xq, st.xd, sel.plan, sel.list, sel.n_u,
            reinterpret_cast<float *>(dst->data));
    }
    CUDA_CHECK(cudaGetLastError());

    static const int report_every = um_env_int("GGML_CUDA_UNIT_MOE_REPORT", 0);
    const long long calls_cur = is_cold ? st.calls_cold : st.calls_hot;
    if (report_every > 0 && calls_cur % report_every == 0 && sel.plan.n_act > 0) {
        std::vector<int32_t> nu(static_cast<size_t>(sel.plan.n_act));
        CUDA_CHECK(cudaMemcpyAsync(nu.data(), sel.n_u, nu.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        long long tot = 0;
        for (int v : nu) tot += v;
        const double avg_u = static_cast<double>(tot) / sel.plan.n_act;
        GGML_LOG_INFO("R850[%s]: dev %d layer %d tok %d act %d union %.0f units (%.1f%%), calls %lld\n",
                      is_cold ? "cold" : "hot", device, il, n_tok, sel.plan.n_act, avg_u, 100.0 * avg_u / kUmFf, calls_cur);
    }
}
