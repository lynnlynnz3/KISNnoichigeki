// ============================================================================
// KISNnoichigeki V7 — Kimi-K3.1-Pro (2.78T) Fast C++ OpenMP NVFP4 -> H64-SQ2 /
// Nested H64-SQ4 / Exact 6,048 B Unit-Pack Converter & Verifier
// ============================================================================
// 責務 (Responsibility):
//   - NVIDIA 公式 `nvidia/Kimi-K3.1-Pro-NVFP4` の単一 MoE 層 safetensors シャード
//     (Layer 1..92, 最大 E=896, D_latent=3584, FF=3072) を mmap で直接読み取り、
//     CPU OpenMP 並列で以下のバイナリパックを生成する:
//       1) Base 2-bit H64-SQ2 パック (`KISNV7S2`, 9,295,872 B/expert):
//          Stage 1 用連続 W1+W3 スコアラー (2,016 B/neuron) +
//          Stage 2 用 64 要素ブロック優先 W2^T 尾 (56 blocks x 55,296 B) +
//          w2 列 L2 ノルム FP16[3072]。
//       2) Fine 2-bit Nested H64-SQ4 Refinement パック (`KISNV7R2`, 8,257,536 B/expert):
//          Base 2-bit ビン内部を 4 分割する下位 2-bit 符号 (2,688 B/neuron, スケール共有)。
//       3) 任意で Exact 6,048 B NVFP4 ユニットパック (`KISNV7N4`, 18,579,456 B/expert)。
//   - 既存 `KISNV7N4` パックの `perm[E, 3072]` を `--match-perm-from` で引き継ぐことで、
//     既存 Layer 1 実験室パック (`kimi_l01_e128_nvfp4_unitpack.bin`) と 1 対 1 ニューロン
//     番号一致を保証できる。指定がない場合は無置換 (`0..3071`) を使用する。
//   - 書き出し完了後、生成ファイルを再読込してヘッダ・バイト長・標本エキスパートの実 SiTU-GLU
//     MoE 出力コサイン類似度 (`Hybrid Top-256` >= 0.90) を厳密検証し、未達時は非ゼロ終了する。
//
// ここでは扱わないこと (Out of Scope):
//   - HTTP ダウンロード、元シャード削除、Spine 抽出 (Python ストリーミング層が担当)。
//   - GPU CUDA カーネルによる推論実行 (`kimi_v7_hybrid_h64_exact_lab.cu` が担当)。
// ============================================================================

#include <fcntl.h>
#include <omp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

// ---- Kimi-K3.1-Pro (2.78T) モデル・量子化定数（単位付き） ----
constexpr int32_t  kLatentDim                 = 3584;
constexpr int32_t  kFfnNeurons                = 3072;
constexpr int32_t  kNvfp4BlockElems           = 16;
constexpr int32_t  kHadamardBlockElems        = 64;
constexpr int32_t  kHadamardBlocksPerVec      = kLatentDim / kHadamardBlockElems;   // 56
constexpr int32_t  kNvfp4BlocksPerVec         = kLatentDim / kNvfp4BlockElems;      // 224
constexpr int32_t  kNvfp4NibblesPerVecBytes   = kLatentDim / 2;                     // 1,792 B
constexpr int32_t  kNvfp4VecRecordBytes       = kNvfp4NibblesPerVecBytes + kNvfp4BlocksPerVec;  // 2,016 B
constexpr int32_t  kNvfp4NeuronRecordBytes    = 3 * kNvfp4VecRecordBytes;           // 6,048 B

// Base 2-bit H64-SQ2 (`KISNV7S2`) レイアウト定数（すべて 16 B 境界整列）
constexpr char     kSq2Magic[8]               = {'K', 'I', 'S', 'N', 'V', '7', 'S', '2'};
constexpr uint32_t kSq2FormatVersion          = 1;
constexpr uint32_t kSq2FlagW2BlockMajor       = 1u;
constexpr size_t   kHeaderBytes               = 64;
constexpr size_t   kSq2BlockCodeBytes         = kHadamardBlockElems / 4;            // 16 B
constexpr size_t   kSq2VecCodeBytes           = kHadamardBlocksPerVec * kSq2BlockCodeBytes;     // 896 B
constexpr size_t   kSq2VecScaleBytes          = kHadamardBlocksPerVec * sizeof(uint16_t);       // 112 B
constexpr size_t   kSq2VecTotalBytes          = kSq2VecCodeBytes + kSq2VecScaleBytes;           // 1,008 B
constexpr size_t   kSq2W13NeuronBytes         = 2 * kSq2VecTotalBytes;                          // 2,016 B
constexpr size_t   kSq2W2ColNormExpertBytes   = static_cast<size_t>(kFfnNeurons) * sizeof(uint16_t); // 6,144 B
constexpr size_t   kSq2W13ExpertBytes         = static_cast<size_t>(kFfnNeurons) * kSq2W13NeuronBytes; // 6,193,152 B
constexpr size_t   kSq2W2BlockCodesBytes      = static_cast<size_t>(kFfnNeurons) * kSq2BlockCodeBytes; // 49,152 B
constexpr size_t   kSq2W2BlockScalesBytes     = static_cast<size_t>(kFfnNeurons) * sizeof(uint16_t);   // 6,144 B
constexpr size_t   kSq2W2BlockStrideBytes     = kSq2W2BlockCodesBytes + kSq2W2BlockScalesBytes;        // 55,296 B
constexpr size_t   kSq2W2ExpertBytes          = kHadamardBlocksPerVec * kSq2W2BlockStrideBytes;        // 3,096,576 B
constexpr size_t   kSq2ExpertStrideBytes      = kSq2W2ColNormExpertBytes + kSq2W13ExpertBytes + kSq2W2ExpertBytes; // 9,295,872 B

// Fine 2-bit Nested H64-SQ4 Refinement (`KISNV7R2`) レイアウト定数
constexpr char     kFineMagic[8]              = {'K', 'I', 'S', 'N', 'V', '7', 'R', '2'};
constexpr uint32_t kFineFormatVersion         = 1;
constexpr size_t   kFineNeuronRecordBytes     = 3 * kSq2VecCodeBytes;               // 2,688 B
constexpr size_t   kFineExpertStrideBytes     = static_cast<size_t>(kFfnNeurons) * kFineNeuronRecordBytes; // 8,257,536 B

// 既存 Exact NVFP4 ユニットパック (`KISNV7N4`) 定数
constexpr char     kNvfp4PackMagic[8]         = {'K', 'I', 'S', 'N', 'V', '7', 'N', '4'};
constexpr uint32_t kNvfp4PackVersion          = 1;

// Kimi-K3.1 SiTU-GLU 定数
constexpr float    kSituBetaGate              = 4.0f;
constexpr float    kSituBetaUp                = 25.0f;

// N(0,1) 2-bit Lloyd-Max 閾値・代表点
constexpr float    kSq2Thresh[3]              = {-0.9815988f, 0.0f, 0.9815988f};
constexpr float    kSq2Levels[4]              = {-1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f};

// 入れ子 2+2 bit (16 値) Lloyd-Max 閾値・代表点（上位 2-bit が厳密に kSq2Thresh に一致）
constexpr float    kNestedSq4SubThresh[4][3]  = {
    {-2.320635f, -1.750085f, -1.331810f},
    {-0.717905f, -0.470415f, -0.232915f},
    { 0.232915f,  0.470415f,  0.717905f},
    { 1.331810f,  1.750085f,  2.320635f},
};
constexpr float    kNestedSq4Levels[16]       = {
    -2.65970f, -1.98157f, -1.51860f, -1.14502f,
    -0.84483f, -0.59098f, -0.34985f, -0.11598f,
     0.11598f,  0.34985f,  0.59098f,  0.84483f,
     1.14502f,  1.51860f,  1.98157f,  2.65970f,
};

// 自己検証の最低合格基準（未達時は異常終了し、元シャード削除を阻止する）
constexpr int32_t  kDefaultVerifyExperts      = 4;
constexpr int32_t  kVerifyProbeTokens         = 16;
constexpr int32_t  kVerifyTopM256             = 256;
constexpr int32_t  kVerifyTopM512             = 512;
constexpr double   kMinVerifyHybrid256Cos     = 0.90;
constexpr double   kMinVerifyWeightSq4Cos     = 0.990;
constexpr int32_t  kDefaultChunkExperts       = 16;

struct __attribute__((packed)) Sq2Header {
    char     magic[8];
    uint32_t version;
    uint32_t layer_idx;
    uint32_t n_experts;
    uint32_t n_ff;
    uint32_t d_latent;
    uint32_t h_block_size;
    uint32_t flags;
    uint64_t expert_stride_bytes;
    uint8_t  reserved[20];
};
static_assert(sizeof(Sq2Header) == kHeaderBytes, "Sq2Header must be 64 bytes");

struct __attribute__((packed)) FineHeader {
    char     magic[8];
    uint32_t version;
    uint32_t layer_idx;
    uint32_t n_experts;
    uint32_t n_ff;
    uint32_t d_latent;
    uint32_t h_block_size;
    uint32_t record_bytes;
    uint64_t expert_stride_bytes;
    uint8_t  reserved[20];
};
static_assert(sizeof(FineHeader) == kHeaderBytes, "FineHeader must be 64 bytes");

struct __attribute__((packed)) Nvfp4PackHeader {
    char     magic[8];
    uint32_t version;
    uint32_t layer_idx;
    uint32_t n_experts;
    uint32_t n_ff;
    uint32_t d_latent;
    uint32_t block_size;
    uint32_t record_bytes;
    uint8_t  reserved[28];
};
static_assert(sizeof(Nvfp4PackHeader) == kHeaderBytes, "Nvfp4PackHeader must be 64 bytes");

struct TensorSpan {
    uint64_t beg = 0;
    uint64_t end = 0;
};

// ---- 正確な IEEE-754 FP32 <-> FP16 変換（丸め最近傍偶数、CPU/CUDA 一致） ----
static inline uint16_t float_to_fp16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp  = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x7FFFFFu;
    if (exp == 255u) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu);  // saturate to FP16 max (65504.0)
    }
    if (new_exp <= 0) {
        if (new_exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t m = (mant | 0x800000u) >> (14 - new_exp);
        return static_cast<uint16_t>(sign | ((m + 1u) >> 1));
    }
    const uint32_t round_bit = (mant >> 12) & 1u;
    const uint32_t sticky = (mant & 0xFFFu) != 0u ? 1u : 0u;
    uint32_t h = sign | (static_cast<uint32_t>(new_exp) << 10) | (mant >> 13);
    if (round_bit && (sticky || (h & 1u))) {
        ++h;
    }
    return static_cast<uint16_t>(h);
}

static inline float fp16_to_float(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            float v = std::ldexp(static_cast<float>(mant), -24);
            return sign ? -v : v;
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

static inline float decode_fp8_e4m3fn(uint8_t b) {
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const int exp = (b >> 3) & 0x0F;
    const int mant = b & 0x07;
    if (exp == 0) {
        return sign * (static_cast<float>(mant) * 0.125f) * 0.015625f;
    }
    if (exp == 15 && mant == 7) {
        return 0.0f;
    }
    return sign * std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
}

static inline float decode_fp4_e2m1(int nib) {
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kLut[nib & 0x0F];
}

static inline float eval_situ_glu(float g, float u) {
    const float g_clamped = std::min(std::max(g, -40.0f), 40.0f);
    const float sig_g = 1.0f / (1.0f + std::exp(-g_clamped));
    const float g_act = (kSituBetaGate * std::tanh(g / kSituBetaGate)) * sig_g;
    const float u_act = kSituBetaUp * std::tanh(u / kSituBetaUp);
    return g_act * u_act;
}

// 64 要素ブロック正規直交 Walsh-Hadamard 変換 (in-place, H64 @ H64 = I)
static inline void fwht64_inplace(float v[kHadamardBlockElems]) {
    for (int len = 1; len < kHadamardBlockElems; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < kHadamardBlockElems; i += step) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < kHadamardBlockElems; ++i) {
        v[i] *= 0.125f;  // 1 / sqrt(64)
    }
}

// 軽量 safetensors JSON ヘッダ解析器: 必要なテンソルの data_offsets=[beg, end] を抽出する
static bool parse_safetensors_offsets(
    const char* json_str,
    size_t json_len,
    std::unordered_map<std::string, TensorSpan>& out_map) {
    size_t pos = 0;
    auto skip_ws = [&]() {
        while (pos < json_len && (json_str[pos] == ' ' || json_str[pos] == '\n' ||
                                  json_str[pos] == '\r' || json_str[pos] == '\t')) {
            ++pos;
        }
    };
    auto parse_string = [&](std::string& out) -> bool {
        skip_ws();
        if (pos >= json_len || json_str[pos] != '"') return false;
        ++pos;
        const size_t start = pos;
        while (pos < json_len && json_str[pos] != '"') {
            if (json_str[pos] == '\\') ++pos;
            ++pos;
        }
        if (pos >= json_len) return false;
        out.assign(json_str + start, pos - start);
        ++pos;
        return true;
    };
    auto parse_u64 = [&](uint64_t& val) -> bool {
        skip_ws();
        if (pos >= json_len || json_str[pos] < '0' || json_str[pos] > '9') return false;
        uint64_t v = 0;
        while (pos < json_len && json_str[pos] >= '0' && json_str[pos] <= '9') {
            v = v * 10u + static_cast<uint64_t>(json_str[pos] - '0');
            ++pos;
        }
        val = v;
        return true;
    };
    auto skip_value = [&](auto&& self) -> bool {
        skip_ws();
        if (pos >= json_len) return false;
        const char c = json_str[pos];
        if (c == '"') {
            std::string dummy;
            return parse_string(dummy);
        }
        if (c == '{') {
            ++pos;
            skip_ws();
            if (pos < json_len && json_str[pos] == '}') { ++pos; return true; }
            while (pos < json_len) {
                std::string k;
                if (!parse_string(k)) return false;
                skip_ws();
                if (pos >= json_len || json_str[pos] != ':') return false;
                ++pos;
                if (!self(self)) return false;
                skip_ws();
                if (pos < json_len && json_str[pos] == ',') { ++pos; continue; }
                if (pos < json_len && json_str[pos] == '}') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++pos;
            skip_ws();
            if (pos < json_len && json_str[pos] == ']') { ++pos; return true; }
            while (pos < json_len) {
                if (!self(self)) return false;
                skip_ws();
                if (pos < json_len && json_str[pos] == ',') { ++pos; continue; }
                if (pos < json_len && json_str[pos] == ']') { ++pos; return true; }
                return false;
            }
            return false;
        }
        while (pos < json_len && json_str[pos] != ',' && json_str[pos] != '}' &&
               json_str[pos] != ']' && json_str[pos] != ' ' && json_str[pos] != '\n') {
            ++pos;
        }
        return true;
    };

    skip_ws();
    if (pos >= json_len || json_str[pos] != '{') return false;
    ++pos;
    out_map.reserve(12000);
    while (pos < json_len) {
        skip_ws();
        if (pos < json_len && json_str[pos] == '}') return true;
        std::string key;
        if (!parse_string(key)) return false;
        skip_ws();
        if (pos >= json_len || json_str[pos] != ':') return false;
        ++pos;
        skip_ws();
        if (key == "__metadata__") {
            if (!skip_value(skip_value)) return false;
        } else {
            if (pos >= json_len || json_str[pos] != '{') return false;
            ++pos;
            TensorSpan span{};
            bool has_offsets = false;
            while (pos < json_len) {
                skip_ws();
                if (pos < json_len && json_str[pos] == '}') { ++pos; break; }
                std::string field;
                if (!parse_string(field)) return false;
                skip_ws();
                if (pos >= json_len || json_str[pos] != ':') return false;
                ++pos;
                if (field == "data_offsets") {
                    skip_ws();
                    if (pos >= json_len || json_str[pos] != '[') return false;
                    ++pos;
                    if (!parse_u64(span.beg)) return false;
                    skip_ws();
                    if (pos >= json_len || json_str[pos] != ',') return false;
                    ++pos;
                    if (!parse_u64(span.end)) return false;
                    skip_ws();
                    if (pos >= json_len || json_str[pos] != ']') return false;
                    ++pos;
                    has_offsets = true;
                } else {
                    if (!skip_value(skip_value)) return false;
                }
                skip_ws();
                if (pos < json_len && json_str[pos] == ',') { ++pos; continue; }
            }
            if (has_offsets) {
                out_map.emplace(std::move(key), span);
            }
        }
        skip_ws();
        if (pos < json_len && json_str[pos] == ',') { ++pos; continue; }
        if (pos < json_len && json_str[pos] == '}') return true;
    }
    return false;
}

static bool write_all(int fd, const void* buf, size_t n_bytes) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < n_bytes) {
        const ssize_t w = ::write(fd, p + done, std::min<size_t>(64ULL * 1024 * 1024, n_bytes - done));
        if (w <= 0) return false;
        done += static_cast<size_t>(w);
    }
    return true;
}

static bool pread_all(int fd, void* buf, size_t n_bytes, off_t offset) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < n_bytes) {
        const ssize_t r = ::pread(fd, p + done, std::min<size_t>(64ULL * 1024 * 1024, n_bytes - done),
                                  offset + static_cast<off_t>(done));
        if (r <= 0) return false;
        done += static_cast<size_t>(r);
    }
    return true;
}

// 1 行 (D=3584) を H64 回転して 2-bit Base (`codes[896]` + FP16 `scales[56]`) と
// 2-bit Fine (`fine[896]`, 任意) へ量子化する。
static inline void quantize_row_h64_sq2_and_fine(
    const float* row_f32,
    uint8_t* out_base_codes,     // [896]
    uint16_t* out_base_scales,   // [56] FP16
    uint8_t* out_fine_codes) {   // [896] or nullptr
    float blk[kHadamardBlockElems];
    for (int b = 0; b < kHadamardBlocksPerVec; ++b) {
        std::memcpy(blk, row_f32 + b * kHadamardBlockElems, sizeof(blk));
        fwht64_inplace(blk);

        float sum_sq = 0.0f;
        for (int i = 0; i < kHadamardBlockElems; ++i) {
            sum_sq += blk[i] * blk[i];
        }
        const float sigma_raw = std::sqrt(sum_sq * (1.0f / static_cast<float>(kHadamardBlockElems)) + 1e-12f);
        const uint16_t sigma_h = float_to_fp16(sigma_raw);
        out_base_scales[b] = sigma_h;
        // 逆量子化時に使う正確な FP16 スケール値で正規化し、量子化境界の整合を保つ
        const float sigma_q = std::max(fp16_to_float(sigma_h), 1e-12f);
        const float inv_sigma = 1.0f / sigma_q;

        uint8_t* bc_dst = out_base_codes + b * kSq2BlockCodeBytes;
        uint8_t* fc_dst = out_fine_codes ? (out_fine_codes + b * kSq2BlockCodeBytes) : nullptr;
        for (int k = 0; k < static_cast<int>(kSq2BlockCodeBytes); ++k) {
            uint8_t base_byte = 0;
            uint8_t fine_byte = 0;
            for (int sub = 0; sub < 4; ++sub) {
                const float z = blk[k * 4 + sub] * inv_sigma;
                uint8_t c2 = 0;
                if (z >= kSq2Thresh[1]) {
                    c2 = (z >= kSq2Thresh[2]) ? 3u : 2u;
                } else {
                    c2 = (z >= kSq2Thresh[0]) ? 1u : 0u;
                }
                base_byte |= static_cast<uint8_t>(c2 << (sub * 2));
                if (fc_dst) {
                    const float* th = kNestedSq4SubThresh[c2];
                    uint8_t f2 = 0;
                    if (z >= th[1]) {
                        f2 = (z >= th[2]) ? 3u : 2u;
                    } else {
                        f2 = (z >= th[0]) ? 1u : 0u;
                    }
                    fine_byte |= static_cast<uint8_t>(f2 << (sub * 2));
                }
            }
            bc_dst[k] = base_byte;
            if (fc_dst) fc_dst[k] = fine_byte;
        }
    }
}

// 1 行 (D=3584) の NVFP4 を exact FP32 展開する (W1 / W3 用)
static inline void decode_nvfp4_row_3584(
    const uint8_t* w_nib_row,    // [1792]
    const uint8_t* w_sc_row,     // [224]
    float scale2,
    const float* fp8_lut,
    float* out_f32) {            // [3584]
    for (int blk = 0; blk < kNvfp4BlocksPerVec; ++blk) {
        const float sc = fp8_lut[w_sc_row[blk]] * scale2;
        const uint8_t* nib = w_nib_row + blk * 8;
        float* dst = out_f32 + blk * 16;
        for (int j = 0; j < 8; ++j) {
            const uint8_t b = nib[j];
            dst[2 * j]     = decode_fp4_e2m1(b & 0x0F) * sc;
            dst[2 * j + 1] = decode_fp4_e2m1(b >> 4) * sc;
        }
    }
}

// W2 ([D=3584, FF=3072], FF 方向 block-16) を一括展開しつつ転置して [FF=3072, D=3584] にする
static void decode_and_transpose_nvfp4_w2(
    const uint8_t* w2_nib,       // [3584, 1536]
    const uint8_t* w2_sc,        // [3584, 192]
    float scale2,
    const float* fp8_lut,
    float* out_w2_t) {           // [3072, 3584]
    constexpr int32_t kW2BlocksPerRow = kFfnNeurons / kNvfp4BlockElems;  // 192
    for (int d = 0; d < kLatentDim; ++d) {
        const uint8_t* nib_row = w2_nib + static_cast<size_t>(d) * (kFfnNeurons / 2);
        const uint8_t* sc_row  = w2_sc  + static_cast<size_t>(d) * kW2BlocksPerRow;
        for (int blk = 0; blk < kW2BlocksPerRow; ++blk) {
            const float sc = fp8_lut[sc_row[blk]] * scale2;
            const uint8_t* nb = nib_row + blk * 8;
            const int u_base = blk * 16;
            for (int j = 0; j < 8; ++j) {
                const uint8_t b = nb[j];
                out_w2_t[static_cast<size_t>(u_base + 2 * j) * kLatentDim + d]     = decode_fp4_e2m1(b & 0x0F) * sc;
                out_w2_t[static_cast<size_t>(u_base + 2 * j + 1) * kLatentDim + d] = decode_fp4_e2m1(b >> 4) * sc;
            }
        }
    }
}

// 検証用: 書き出した SQ2 (および Fine) パックから 1 行を再構成して FP32 配列へ戻す
static void reconstruct_sq2_or_sq4_row(
    const uint8_t* base_codes,
    const uint16_t* base_scales,
    const uint8_t* fine_codes,   // nullptr -> 2-bit SQ2, non-null -> 4-bit Nested SQ4
    float* out_f32) {
    float blk[kHadamardBlockElems];
    for (int b = 0; b < kHadamardBlocksPerVec; ++b) {
        const float sigma = fp16_to_float(base_scales[b]);
        const uint8_t* bc = base_codes + b * kSq2BlockCodeBytes;
        const uint8_t* fc = fine_codes ? (fine_codes + b * kSq2BlockCodeBytes) : nullptr;
        for (int k = 0; k < static_cast<int>(kSq2BlockCodeBytes); ++k) {
            const uint8_t bb = bc[k];
            const uint8_t fb = fc ? fc[k] : 0u;
            for (int sub = 0; sub < 4; ++sub) {
                const int c2 = (bb >> (sub * 2)) & 3;
                if (fc) {
                    const int f2 = (fb >> (sub * 2)) & 3;
                    blk[k * 4 + sub] = kNestedSq4Levels[(c2 << 2) | f2] * sigma;
                } else {
                    blk[k * 4 + sub] = kSq2Levels[c2] * sigma;
                }
            }
        }
        fwht64_inplace(blk);
        std::memcpy(out_f32 + b * kHadamardBlockElems, blk, sizeof(blk));
    }
}

static double vec_cosine(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double x = a[i];
        const double y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    return dot / std::sqrt(std::max(1e-30, na * nb));
}

}  // namespace

int main(int argc, char** argv) {
    std::string shard_path;
    std::string out_sq2_path;
    std::string out_fine_path;
    std::string match_perm_path;
    std::string report_json_path;
    int32_t layer_idx = 1;
    int32_t n_experts = 896;
    int32_t num_threads = 16;
    int32_t verify_experts = kDefaultVerifyExperts;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--shard" && i + 1 < argc) shard_path = argv[++i];
        else if (a == "--layer" && i + 1 < argc) layer_idx = std::atoi(argv[++i]);
        else if (a == "--n-experts" && i + 1 < argc) n_experts = std::atoi(argv[++i]);
        else if (a == "--out-sq2" && i + 1 < argc) out_sq2_path = argv[++i];
        else if (a == "--out-fine" && i + 1 < argc) out_fine_path = argv[++i];
        else if (a == "--match-perm-from" && i + 1 < argc) match_perm_path = argv[++i];
        else if (a == "--threads" && i + 1 < argc) num_threads = std::atoi(argv[++i]);
        else if (a == "--verify-experts" && i + 1 < argc) verify_experts = std::atoi(argv[++i]);
        else if (a == "--report-json" && i + 1 < argc) report_json_path = argv[++i];
    }

    if (shard_path.empty() || out_sq2_path.empty()) {
        std::fprintf(stderr,
                     "Usage: %s --shard <safetensors> --layer <L> --n-experts <E> "
                     "--out-sq2 <KISNV7S2.bin> [--out-fine <KISNV7R2.bin>] "
                     "[--match-perm-from <KISNV7N4.bin>] [--threads 16] [--report-json <out.json>]\n",
                     argv[0]);
        return 1;
    }

    const double t0 = omp_get_wtime();

    // 1) safetensors mmap オープン & ヘッダ解析
    int in_fd = ::open(shard_path.c_str(), O_RDONLY);
    if (in_fd < 0) {
        std::perror("open shard");
        return 1;
    }
    struct stat st{};
    if (::fstat(in_fd, &st) != 0 || st.st_size < 16) {
        std::perror("fstat shard");
        ::close(in_fd);
        return 1;
    }
    const size_t file_size = static_cast<size_t>(st.st_size);
    void* map_ptr = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, in_fd, 0);
    if (map_ptr == MAP_FAILED) {
        std::perror("mmap shard");
        ::close(in_fd);
        return 1;
    }
    const uint8_t* raw = static_cast<const uint8_t*>(map_ptr);
    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, raw, sizeof(hdr_len));
    if (8u + hdr_len >= file_size) {
        std::fprintf(stderr, "[FATAL] Corrupt safetensors header length %llu\n",
                     static_cast<unsigned long long>(hdr_len));
        ::munmap(map_ptr, file_size);
        ::close(in_fd);
        return 1;
    }
    const size_t data_base = 8u + static_cast<size_t>(hdr_len);
    std::unordered_map<std::string, TensorSpan> spans;
    if (!parse_safetensors_offsets(reinterpret_cast<const char*>(raw + 8), static_cast<size_t>(hdr_len), spans)) {
        std::fprintf(stderr, "[FATAL] Failed to parse safetensors JSON header\n");
        ::munmap(map_ptr, file_size);
        ::close(in_fd);
        return 1;
    }

    // キープレフィックス自動検出
    std::string prefix;
    const std::string cands[4] = {
        "language_model.model.layers." + std::to_string(layer_idx) + ".block_sparse_moe.experts",
        "language_model.model.layers." + std::to_string(layer_idx) + ".mlp.experts",
        "model.layers." + std::to_string(layer_idx) + ".block_sparse_moe.experts",
        "model.layers." + std::to_string(layer_idx) + ".mlp.experts",
    };
    for (const auto& c : cands) {
        if (spans.find(c + ".0.w1.weight") != spans.end()) {
            prefix = c;
            break;
        }
    }
    if (prefix.empty()) {
        std::fprintf(stderr, "[FATAL] Could not find expert 0 prefix for layer %d\n", layer_idx);
        ::munmap(map_ptr, file_size);
        ::close(in_fd);
        return 1;
    }

    // 2) ニューロン順序テーブル: 既存 KISNV7N4 から引き継ぐか、無置換 (0..3071)
    std::vector<uint16_t> perm_table(static_cast<size_t>(n_experts) * kFfnNeurons);
    if (!match_perm_path.empty()) {
        int pfd = ::open(match_perm_path.c_str(), O_RDONLY);
        if (pfd < 0) {
            std::perror("open match-perm-from");
            ::munmap(map_ptr, file_size);
            ::close(in_fd);
            return 1;
        }
        Nvfp4PackHeader ph{};
        if (!pread_all(pfd, &ph, sizeof(ph), 0) || std::memcmp(ph.magic, kNvfp4PackMagic, 8) != 0 ||
            ph.version != kNvfp4PackVersion || static_cast<int32_t>(ph.n_experts) < n_experts ||
            ph.n_ff != static_cast<uint32_t>(kFfnNeurons)) {
            std::fprintf(stderr, "[FATAL] Invalid --match-perm-from header (%s)\n", match_perm_path.c_str());
            ::close(pfd);
            ::munmap(map_ptr, file_size);
            ::close(in_fd);
            return 1;
        }
        const off_t perm_off = static_cast<off_t>(sizeof(Nvfp4PackHeader) + static_cast<size_t>(ph.n_experts) * 3 * sizeof(float));
        if (!pread_all(pfd, perm_table.data(), perm_table.size() * sizeof(uint16_t), perm_off)) {
            std::fprintf(stderr, "[FATAL] Failed to read perm table from %s\n", match_perm_path.c_str());
            ::close(pfd);
            ::munmap(map_ptr, file_size);
            ::close(in_fd);
            return 1;
        }
        ::close(pfd);
        std::printf("[CONV] Matched neuron permutation from %s (E=%d)\n", match_perm_path.c_str(), n_experts);
    } else {
        for (int32_t e = 0; e < n_experts; ++e) {
            for (int32_t u = 0; u < kFfnNeurons; ++u) {
                perm_table[static_cast<size_t>(e) * kFfnNeurons + u] = static_cast<uint16_t>(u);
            }
        }
    }

    float fp8_lut[256];
    for (int i = 0; i < 256; ++i) fp8_lut[i] = decode_fp8_e4m3fn(static_cast<uint8_t>(i));

    // 3) 出力ファイル (.tmp) をオープンしヘッダ書き込み（検証 PASS 後に原子的リネーム）
    const std::string sq2_tmp = out_sq2_path + ".tmp";
    const bool write_fine = !out_fine_path.empty();
    const std::string fine_tmp = write_fine ? (out_fine_path + ".tmp") : "";

    int sq2_fd = ::open(sq2_tmp.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (sq2_fd < 0) {
        std::perror("open out-sq2.tmp");
        ::munmap(map_ptr, file_size);
        ::close(in_fd);
        return 1;
    }
    int fine_fd = -1;
    if (write_fine) {
        fine_fd = ::open(fine_tmp.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
        if (fine_fd < 0) {
            std::perror("open out-fine.tmp");
            ::close(sq2_fd);
            ::unlink(sq2_tmp.c_str());
            ::munmap(map_ptr, file_size);
            ::close(in_fd);
            return 1;
        }
    }

    Sq2Header shdr{};
    std::memcpy(shdr.magic, kSq2Magic, 8);
    shdr.version = kSq2FormatVersion;
    shdr.layer_idx = static_cast<uint32_t>(layer_idx);
    shdr.n_experts = static_cast<uint32_t>(n_experts);
    shdr.n_ff = static_cast<uint32_t>(kFfnNeurons);
    shdr.d_latent = static_cast<uint32_t>(kLatentDim);
    shdr.h_block_size = static_cast<uint32_t>(kHadamardBlockElems);
    shdr.flags = kSq2FlagW2BlockMajor;
    shdr.expert_stride_bytes = kSq2ExpertStrideBytes;
    if (!write_all(sq2_fd, &shdr, sizeof(shdr))) {
        std::fprintf(stderr, "[FATAL] Failed writing Sq2Header\n");
        return 2;
    }

    if (write_fine) {
        FineHeader fhdr{};
        std::memcpy(fhdr.magic, kFineMagic, 8);
        fhdr.version = kFineFormatVersion;
        fhdr.layer_idx = static_cast<uint32_t>(layer_idx);
        fhdr.n_experts = static_cast<uint32_t>(n_experts);
        fhdr.n_ff = static_cast<uint32_t>(kFfnNeurons);
        fhdr.d_latent = static_cast<uint32_t>(kLatentDim);
        fhdr.h_block_size = static_cast<uint32_t>(kHadamardBlockElems);
        fhdr.record_bytes = static_cast<uint32_t>(kFineNeuronRecordBytes);
        fhdr.expert_stride_bytes = kFineExpertStrideBytes;
        if (!write_all(fine_fd, &fhdr, sizeof(fhdr))) {
            std::fprintf(stderr, "[FATAL] Failed writing FineHeader\n");
            return 2;
        }
    }

    // 4) チャンク単位 (16 エキスパート = ~300 MiB 作業 RAM) で OpenMP 並列変換＆順次書き出し
    const int32_t chunk_cap = std::min(kDefaultChunkExperts, n_experts);
    std::vector<uint8_t> sq2_chunk_buf(static_cast<size_t>(chunk_cap) * kSq2ExpertStrideBytes);
    std::vector<uint8_t> fine_chunk_buf(write_fine ? (static_cast<size_t>(chunk_cap) * kFineExpertStrideBytes) : 0);

    std::printf("[CONV] Converting Layer %d: E=%d experts (threads=%d, fine=%s)...\n",
                layer_idx, n_experts, num_threads, write_fine ? "ON" : "OFF");
    std::fflush(stdout);

    for (int32_t e_base = 0; e_base < n_experts; e_base += chunk_cap) {
        const int32_t cnt = std::min(chunk_cap, n_experts - e_base);
        int err_flag = 0;

        #pragma omp parallel for num_threads(num_threads) schedule(dynamic, 1)
        for (int32_t ci = 0; ci < cnt; ++ci) {
            const int32_t e = e_base + ci;
            const std::string ep = prefix + "." + std::to_string(e);
            auto get_ptr = [&](const std::string& key, size_t min_bytes) -> const uint8_t* {
                auto it = spans.find(key);
                if (it == spans.end() || (it->second.end - it->second.beg) < min_bytes) return nullptr;
                return raw + data_base + it->second.beg;
            };

            const uint8_t* w1_u8 = get_ptr(ep + ".w1.weight", static_cast<size_t>(kFfnNeurons) * kNvfp4NibblesPerVecBytes);
            const uint8_t* w1_s8 = get_ptr(ep + ".w1.weight_scale", static_cast<size_t>(kFfnNeurons) * kNvfp4BlocksPerVec);
            const uint8_t* w1_s2p = get_ptr(ep + ".w1.weight_scale_2", 4);
            const uint8_t* w3_u8 = get_ptr(ep + ".w3.weight", static_cast<size_t>(kFfnNeurons) * kNvfp4NibblesPerVecBytes);
            const uint8_t* w3_s8 = get_ptr(ep + ".w3.weight_scale", static_cast<size_t>(kFfnNeurons) * kNvfp4BlocksPerVec);
            const uint8_t* w3_s2p = get_ptr(ep + ".w3.weight_scale_2", 4);
            const uint8_t* w2_u8 = get_ptr(ep + ".w2.weight", static_cast<size_t>(kLatentDim) * (kFfnNeurons / 2));
            const uint8_t* w2_s8 = get_ptr(ep + ".w2.weight_scale", static_cast<size_t>(kLatentDim) * (kFfnNeurons / 16));
            const uint8_t* w2_s2p = get_ptr(ep + ".w2.weight_scale_2", 4);
            if (!w1_u8 || !w1_s8 || !w1_s2p || !w3_u8 || !w3_s8 || !w3_s2p || !w2_u8 || !w2_s8 || !w2_s2p) {
                #pragma omp atomic write
                err_flag = 1;
                continue;
            }
            float w1_s2 = 0.0f, w3_s2 = 0.0f, w2_s2 = 0.0f;
            std::memcpy(&w1_s2, w1_s2p, 4);
            std::memcpy(&w3_s2, w3_s2p, 4);
            std::memcpy(&w2_s2, w2_s2p, 4);

            uint8_t* exp_sq2 = sq2_chunk_buf.data() + static_cast<size_t>(ci) * kSq2ExpertStrideBytes;
            uint16_t* dst_col_norm = reinterpret_cast<uint16_t*>(exp_sq2);
            uint8_t* dst_w13 = exp_sq2 + kSq2W2ColNormExpertBytes;
            uint8_t* dst_w2_blk = dst_w13 + kSq2W13ExpertBytes;
            uint8_t* exp_fine = write_fine
                                    ? (fine_chunk_buf.data() + static_cast<size_t>(ci) * kFineExpertStrideBytes)
                                    : nullptr;

            const uint16_t* perm = perm_table.data() + static_cast<size_t>(e) * kFfnNeurons;

            // W2 一括展開＆転置 [3072, 3584] (スレッドローカル 44 MiB)
            std::vector<float> w2_t(static_cast<size_t>(kFfnNeurons) * kLatentDim);
            decode_and_transpose_nvfp4_w2(w2_u8, w2_s8, w2_s2, fp8_lut, w2_t.data());

            float row_buf[kLatentDim];
            uint8_t w2_base_codes_row[kSq2VecCodeBytes];
            uint16_t w2_base_scales_row[kHadamardBlocksPerVec];

            for (int32_t out_u = 0; out_u < kFfnNeurons; ++out_u) {
                const int32_t orig_u = static_cast<int32_t>(perm[out_u]);
                uint8_t* w13_rec = dst_w13 + static_cast<size_t>(out_u) * kSq2W13NeuronBytes;
                uint8_t* fine_rec = exp_fine ? (exp_fine + static_cast<size_t>(out_u) * kFineNeuronRecordBytes) : nullptr;

                // W1 row -> H64-SQ2 + Fine
                decode_nvfp4_row_3584(
                    w1_u8 + static_cast<size_t>(orig_u) * kNvfp4NibblesPerVecBytes,
                    w1_s8 + static_cast<size_t>(orig_u) * kNvfp4BlocksPerVec,
                    w1_s2, fp8_lut, row_buf);
                quantize_row_h64_sq2_and_fine(
                    row_buf,
                    w13_rec + 0,
                    reinterpret_cast<uint16_t*>(w13_rec + kSq2VecCodeBytes),
                    fine_rec ? (fine_rec + 0) : nullptr);

                // W3 row -> H64-SQ2 + Fine
                decode_nvfp4_row_3584(
                    w3_u8 + static_cast<size_t>(orig_u) * kNvfp4NibblesPerVecBytes,
                    w3_s8 + static_cast<size_t>(orig_u) * kNvfp4BlocksPerVec,
                    w3_s2, fp8_lut, row_buf);
                quantize_row_h64_sq2_and_fine(
                    row_buf,
                    w13_rec + kSq2VecTotalBytes,
                    reinterpret_cast<uint16_t*>(w13_rec + kSq2VecTotalBytes + kSq2VecCodeBytes),
                    fine_rec ? (fine_rec + kSq2VecCodeBytes) : nullptr);

                // W2^T row (col of W2) -> L2 norm + H64-SQ2 (block64-major scatter) + Fine (neuron-contiguous)
                const float* w2_row = w2_t.data() + static_cast<size_t>(orig_u) * kLatentDim;
                float n2 = 0.0f;
                for (int d = 0; d < kLatentDim; ++d) n2 += w2_row[d] * w2_row[d];
                dst_col_norm[out_u] = float_to_fp16(std::sqrt(n2));

                quantize_row_h64_sq2_and_fine(
                    w2_row,
                    w2_base_codes_row,
                    w2_base_scales_row,
                    fine_rec ? (fine_rec + 2 * kSq2VecCodeBytes) : nullptr);

                // ブロック優先 W2^T へ散配置 (block b ごとに全 3072 ニューロンが連続)
                for (int b = 0; b < kHadamardBlocksPerVec; ++b) {
                    uint8_t* blk_base = dst_w2_blk + static_cast<size_t>(b) * kSq2W2BlockStrideBytes;
                    std::memcpy(blk_base + static_cast<size_t>(out_u) * kSq2BlockCodeBytes,
                                w2_base_codes_row + static_cast<size_t>(b) * kSq2BlockCodeBytes,
                                kSq2BlockCodeBytes);
                    uint16_t* blk_sc = reinterpret_cast<uint16_t*>(blk_base + kSq2W2BlockCodesBytes);
                    blk_sc[out_u] = w2_base_scales_row[b];
                }
            }
        }

        if (err_flag) {
            std::fprintf(stderr, "[FATAL] Missing tensor(s) in shard around expert %d\n", e_base);
            ::close(sq2_fd);
            ::unlink(sq2_tmp.c_str());
            if (write_fine) { ::close(fine_fd); ::unlink(fine_tmp.c_str()); }
            ::munmap(map_ptr, file_size);
            ::close(in_fd);
            return 3;
        }

        if (!write_all(sq2_fd, sq2_chunk_buf.data(), static_cast<size_t>(cnt) * kSq2ExpertStrideBytes)) {
            std::fprintf(stderr, "[FATAL] Write failed on %s\n", sq2_tmp.c_str());
            return 4;
        }
        if (write_fine && !write_all(fine_fd, fine_chunk_buf.data(), static_cast<size_t>(cnt) * kFineExpertStrideBytes)) {
            std::fprintf(stderr, "[FATAL] Write failed on %s\n", fine_tmp.c_str());
            return 4;
        }

        const int32_t done_e = e_base + cnt;
        if (done_e % 128 == 0 || done_e == n_experts) {
            std::printf("[CONV] Progress: %d/%d experts (%.2fs)\n", done_e, n_experts, omp_get_wtime() - t0);
            std::fflush(stdout);
        }
    }

    ::fsync(sq2_fd);
    if (write_fine) ::fsync(fine_fd);

    // 5) 書き出し後の厳密ファイルサイズ・ディスク再読込コサイン検証（原子的リネーム前）
    const size_t expected_sq2_bytes = kHeaderBytes + static_cast<size_t>(n_experts) * kSq2ExpertStrideBytes;
    const size_t expected_fine_bytes = kHeaderBytes + static_cast<size_t>(n_experts) * kFineExpertStrideBytes;
    struct stat st_sq2{}, st_fine{};
    ::fstat(sq2_fd, &st_sq2);
    if (static_cast<size_t>(st_sq2.st_size) != expected_sq2_bytes) {
        std::fprintf(stderr, "[FATAL] SQ2 size mismatch: got %zu, expected %zu\n",
                     static_cast<size_t>(st_sq2.st_size), expected_sq2_bytes);
        return 5;
    }
    if (write_fine) {
        ::fstat(fine_fd, &st_fine);
        if (static_cast<size_t>(st_fine.st_size) != expected_fine_bytes) {
            std::fprintf(stderr, "[FATAL] Fine size mismatch: got %zu, expected %zu\n",
                         static_cast<size_t>(st_fine.st_size), expected_fine_bytes);
            return 5;
        }
    }

    // 標本エキスパートで実 SiTU-GLU MoE 検証 (再読込データ vs 元 safetensors Exact NVFP4)
    const int32_t n_ver = std::min(verify_experts, n_experts);
    std::vector<float> x_probe(static_cast<size_t>(kVerifyProbeTokens) * kLatentDim);
    uint64_t rng = 0x20261212ULL ^ static_cast<uint64_t>(layer_idx * 1315423911ULL);
    auto next_f = [&]() -> float {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return (static_cast<float>((rng >> 40) & 0xFFFFFFu) / 8388608.0f) - 1.0f;
    };
    for (int t = 0; t < kVerifyProbeTokens; ++t) {
        float sum2 = 0.0f;
        for (int d = 0; d < kLatentDim; ++d) {
            const float v = next_f();
            x_probe[static_cast<size_t>(t) * kLatentDim + d] = v;
            sum2 += v * v;
        }
        const float inv_rms = 1.0f / std::sqrt(sum2 / kLatentDim + 1e-6f);
        for (int d = 0; d < kLatentDim; ++d) x_probe[static_cast<size_t>(t) * kLatentDim + d] *= inv_rms;
    }

    double sum_cos_pure_sq2 = 0.0;
    double sum_cos_hyb256_exact = 0.0;
    double sum_cos_hyb256_sq4 = 0.0;
    double sum_cos_hyb512_sq4 = 0.0;
    double sum_w1_sq4_cos = 0.0;

    std::vector<uint8_t> ver_sq2(kSq2ExpertStrideBytes);
    std::vector<uint8_t> ver_fine(write_fine ? kFineExpertStrideBytes : 0);

    for (int32_t vi = 0; vi < n_ver; ++vi) {
        const int32_t e = (vi * (n_experts / std::max(1, n_ver))) % n_experts;
        if (!pread_all(sq2_fd, ver_sq2.data(), kSq2ExpertStrideBytes,
                       static_cast<off_t>(kHeaderBytes + static_cast<size_t>(e) * kSq2ExpertStrideBytes))) {
            std::fprintf(stderr, "[FATAL] Verify pread failed on sq2 expert %d\n", e);
            return 6;
        }
        if (write_fine && !pread_all(fine_fd, ver_fine.data(), kFineExpertStrideBytes,
                                     static_cast<off_t>(kHeaderBytes + static_cast<size_t>(e) * kFineExpertStrideBytes))) {
            std::fprintf(stderr, "[FATAL] Verify pread failed on fine expert %d\n", e);
            return 6;
        }

        const std::string ep = prefix + "." + std::to_string(e);
        const uint8_t* w1_u8 = raw + data_base + spans[ep + ".w1.weight"].beg;
        const uint8_t* w1_s8 = raw + data_base + spans[ep + ".w1.weight_scale"].beg;
        const uint8_t* w3_u8 = raw + data_base + spans[ep + ".w3.weight"].beg;
        const uint8_t* w3_s8 = raw + data_base + spans[ep + ".w3.weight_scale"].beg;
        const uint8_t* w2_u8 = raw + data_base + spans[ep + ".w2.weight"].beg;
        const uint8_t* w2_s8 = raw + data_base + spans[ep + ".w2.weight_scale"].beg;
        float w1_s2 = 0.0f, w3_s2 = 0.0f, w2_s2 = 0.0f;
        std::memcpy(&w1_s2, raw + data_base + spans[ep + ".w1.weight_scale_2"].beg, 4);
        std::memcpy(&w3_s2, raw + data_base + spans[ep + ".w3.weight_scale_2"].beg, 4);
        std::memcpy(&w2_s2, raw + data_base + spans[ep + ".w2.weight_scale_2"].beg, 4);

        const uint16_t* perm = perm_table.data() + static_cast<size_t>(e) * kFfnNeurons;
        const uint16_t* v_col_norm = reinterpret_cast<const uint16_t*>(ver_sq2.data());
        const uint8_t* v_w13 = ver_sq2.data() + kSq2W2ColNormExpertBytes;
        const uint8_t* v_w2_blk = v_w13 + kSq2W13ExpertBytes;

        std::vector<float> w2_t_ex(static_cast<size_t>(kFfnNeurons) * kLatentDim);
        decode_and_transpose_nvfp4_w2(w2_u8, w2_s8, w2_s2, fp8_lut, w2_t_ex.data());

        // Per-neuron exact / sq2 / sq4 activations across kVerifyProbeTokens
        std::vector<float> act_ex(static_cast<size_t>(kVerifyProbeTokens) * kFfnNeurons);
        std::vector<float> act_sq2(static_cast<size_t>(kVerifyProbeTokens) * kFfnNeurons);
        std::vector<float> act_sq4(static_cast<size_t>(kVerifyProbeTokens) * kFfnNeurons, 0.0f);
        std::vector<float> w2_sq2_t(static_cast<size_t>(kFfnNeurons) * kLatentDim);
        std::vector<float> w2_sq4_t(write_fine ? (static_cast<size_t>(kFfnNeurons) * kLatentDim) : 0);

        double w1_dot = 0.0, w1_na = 0.0, w1_nb = 0.0;

        #pragma omp parallel for num_threads(num_threads) reduction(+:w1_dot, w1_na, w1_nb)
        for (int32_t u = 0; u < kFfnNeurons; ++u) {
            const int32_t orig_u = static_cast<int32_t>(perm[u]);
            float w1_ex[kLatentDim], w3_ex[kLatentDim];
            float w1_q2[kLatentDim], w3_q2[kLatentDim];
            float w1_q4[kLatentDim], w3_q4[kLatentDim];
            decode_nvfp4_row_3584(w1_u8 + static_cast<size_t>(orig_u) * kNvfp4NibblesPerVecBytes,
                                  w1_s8 + static_cast<size_t>(orig_u) * kNvfp4BlocksPerVec, w1_s2, fp8_lut, w1_ex);
            decode_nvfp4_row_3584(w3_u8 + static_cast<size_t>(orig_u) * kNvfp4NibblesPerVecBytes,
                                  w3_s8 + static_cast<size_t>(orig_u) * kNvfp4BlocksPerVec, w3_s2, fp8_lut, w3_ex);

            const uint8_t* w13_r = v_w13 + static_cast<size_t>(u) * kSq2W13NeuronBytes;
            const uint8_t* f_r = write_fine ? (ver_fine.data() + static_cast<size_t>(u) * kFineNeuronRecordBytes) : nullptr;
            reconstruct_sq2_or_sq4_row(w13_r + 0, reinterpret_cast<const uint16_t*>(w13_r + kSq2VecCodeBytes),
                                       nullptr, w1_q2);
            reconstruct_sq2_or_sq4_row(w13_r + kSq2VecTotalBytes,
                                       reinterpret_cast<const uint16_t*>(w13_r + kSq2VecTotalBytes + kSq2VecCodeBytes),
                                       nullptr, w3_q2);
            if (write_fine) {
                reconstruct_sq2_or_sq4_row(w13_r + 0, reinterpret_cast<const uint16_t*>(w13_r + kSq2VecCodeBytes),
                                           f_r + 0, w1_q4);
                reconstruct_sq2_or_sq4_row(w13_r + kSq2VecTotalBytes,
                                           reinterpret_cast<const uint16_t*>(w13_r + kSq2VecTotalBytes + kSq2VecCodeBytes),
                                           f_r + kSq2VecCodeBytes, w3_q4);
                for (int d = 0; d < kLatentDim; ++d) {
                    w1_dot += static_cast<double>(w1_ex[d]) * w1_q4[d];
                    w1_na  += static_cast<double>(w1_ex[d]) * w1_ex[d];
                    w1_nb  += static_cast<double>(w1_q4[d]) * w1_q4[d];
                }
            }

            // Reassemble W2 block-major -> row u
            uint8_t w2_bc[kSq2VecCodeBytes];
            uint16_t w2_bs[kHadamardBlocksPerVec];
            for (int b = 0; b < kHadamardBlocksPerVec; ++b) {
                const uint8_t* bb = v_w2_blk + static_cast<size_t>(b) * kSq2W2BlockStrideBytes;
                std::memcpy(w2_bc + b * kSq2BlockCodeBytes, bb + static_cast<size_t>(u) * kSq2BlockCodeBytes,
                            kSq2BlockCodeBytes);
                w2_bs[b] = reinterpret_cast<const uint16_t*>(bb + kSq2W2BlockCodesBytes)[u];
            }
            reconstruct_sq2_or_sq4_row(w2_bc, w2_bs, nullptr, w2_sq2_t.data() + static_cast<size_t>(u) * kLatentDim);
            if (write_fine) {
                reconstruct_sq2_or_sq4_row(w2_bc, w2_bs, f_r + 2 * kSq2VecCodeBytes,
                                           w2_sq4_t.data() + static_cast<size_t>(u) * kLatentDim);
            }

            for (int t = 0; t < kVerifyProbeTokens; ++t) {
                const float* xt = x_probe.data() + static_cast<size_t>(t) * kLatentDim;
                float ge = 0.0f, ue = 0.0f, g2 = 0.0f, u2 = 0.0f, g4 = 0.0f, u4 = 0.0f;
                for (int d = 0; d < kLatentDim; ++d) {
                    const float xv = xt[d];
                    ge += w1_ex[d] * xv; ue += w3_ex[d] * xv;
                    g2 += w1_q2[d] * xv; u2 += w3_q2[d] * xv;
                    if (write_fine) { g4 += w1_q4[d] * xv; u4 += w3_q4[d] * xv; }
                }
                act_ex[static_cast<size_t>(t) * kFfnNeurons + u]  = eval_situ_glu(ge, ue);
                act_sq2[static_cast<size_t>(t) * kFfnNeurons + u] = eval_situ_glu(g2, u2);
                if (write_fine) act_sq4[static_cast<size_t>(t) * kFfnNeurons + u] = eval_situ_glu(g4, u4);
            }
        }
        if (write_fine) {
            sum_w1_sq4_cos += w1_dot / std::sqrt(std::max(1e-30, w1_na * w1_nb));
        }

        // Token-by-token MoE delta cosine check
        for (int t = 0; t < kVerifyProbeTokens; ++t) {
            std::vector<std::pair<float, int32_t>> scores(kFfnNeurons);
            for (int32_t u = 0; u < kFfnNeurons; ++u) {
                scores[u] = {std::fabs(act_sq2[static_cast<size_t>(t) * kFfnNeurons + u]) * fp16_to_float(v_col_norm[u]), u};
            }
            std::partial_sort(scores.begin(), scores.begin() + kVerifyTopM512, scores.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            std::vector<uint8_t> in256(kFfnNeurons, 0), in512(kFfnNeurons, 0);
            for (int i = 0; i < kVerifyTopM256; ++i) in256[scores[i].second] = 1;
            for (int i = 0; i < kVerifyTopM512; ++i) in512[scores[i].second] = 1;

            std::vector<float> y_ex(kLatentDim, 0.0f), y_q2(kLatentDim, 0.0f),
                y_h256_ex(kLatentDim, 0.0f), y_h256_q4(kLatentDim, 0.0f), y_h512_q4(kLatentDim, 0.0f);
            for (int32_t u = 0; u < kFfnNeurons; ++u) {
                const int32_t orig_u = static_cast<int32_t>(perm[u]);
                const float ae = act_ex[static_cast<size_t>(t) * kFfnNeurons + u];
                const float a2 = act_sq2[static_cast<size_t>(t) * kFfnNeurons + u];
                const float a4 = write_fine ? act_sq4[static_cast<size_t>(t) * kFfnNeurons + u] : 0.0f;
                const float* w2e = w2_t_ex.data() + static_cast<size_t>(orig_u) * kLatentDim;
                const float* w22 = w2_sq2_t.data() + static_cast<size_t>(u) * kLatentDim;
                const float* w24 = write_fine ? (w2_sq4_t.data() + static_cast<size_t>(u) * kLatentDim) : nullptr;
                for (int d = 0; d < kLatentDim; ++d) {
                    const float ve = ae * w2e[d];
                    const float v2 = a2 * w22[d];
                    y_ex[d] += ve;
                    y_q2[d] += v2;
                    y_h256_ex[d] += in256[u] ? ve : v2;
                    if (write_fine) {
                        const float v4 = a4 * w24[d];
                        y_h256_q4[d] += in256[u] ? v4 : v2;
                        y_h512_q4[d] += in512[u] ? v4 : v2;
                    }
                }
            }
            sum_cos_pure_sq2     += vec_cosine(y_ex.data(), y_q2.data(), kLatentDim);
            sum_cos_hyb256_exact += vec_cosine(y_ex.data(), y_h256_ex.data(), kLatentDim);
            if (write_fine) {
                sum_cos_hyb256_sq4 += vec_cosine(y_ex.data(), y_h256_q4.data(), kLatentDim);
                sum_cos_hyb512_sq4 += vec_cosine(y_ex.data(), y_h512_q4.data(), kLatentDim);
            }
        }
    }

    const double denom = static_cast<double>(n_ver * kVerifyProbeTokens);
    const double mean_pure_sq2     = sum_cos_pure_sq2 / denom;
    const double mean_hyb256_exact = sum_cos_hyb256_exact / denom;
    const double mean_hyb256_sq4   = write_fine ? (sum_cos_hyb256_sq4 / denom) : 0.0;
    const double mean_hyb512_sq4   = write_fine ? (sum_cos_hyb512_sq4 / denom) : 0.0;
    const double mean_w1_sq4_cos   = write_fine ? (sum_w1_sq4_cos / n_ver) : 0.0;

    const bool pass_hyb = (mean_hyb256_exact >= kMinVerifyHybrid256Cos) &&
                          (!write_fine || (mean_hyb256_sq4 >= kMinVerifyHybrid256Cos && mean_w1_sq4_cos >= kMinVerifyWeightSq4Cos));

    std::printf("[VERIFY] Layer %d (n_ver=%d experts x %d tokens):\n", layer_idx, n_ver, kVerifyProbeTokens);
    std::printf("  Pure H64-SQ2 MoE delta cos:                 %.6f\n", mean_pure_sq2);
    std::printf("  Hybrid H64-SQ2 + Top-256 Exact NVFP4 cos:   %.6f\n", mean_hyb256_exact);
    if (write_fine) {
        std::printf("  W1 Nested H64-SQ4 weight cos:               %.6f\n", mean_w1_sq4_cos);
        std::printf("  Hybrid H64-SQ2 + Top-256 Nested SQ4 cos:    %.6f\n", mean_hyb256_sq4);
        std::printf("  Hybrid H64-SQ2 + Top-512 Nested SQ4 cos:    %.6f\n", mean_hyb512_sq4);
    }
    std::printf("  Verdict: %s (elapsed %.2fs)\n", pass_hyb ? "PASS" : "FAIL", omp_get_wtime() - t0);

    ::close(sq2_fd);
    if (write_fine) ::close(fine_fd);
    ::munmap(map_ptr, file_size);
    ::close(in_fd);

    if (!pass_hyb) {
        std::fprintf(stderr, "[FATAL] Post-conversion verification FAILED; keeping .tmp aborted!\n");
        ::unlink(sq2_tmp.c_str());
        if (write_fine) ::unlink(fine_tmp.c_str());
        return 7;
    }

    // 6) 全検証 PASS 後にのみ原子的リネームで本番配置
    if (::rename(sq2_tmp.c_str(), out_sq2_path.c_str()) != 0) {
        std::perror("rename sq2");
        return 8;
    }
    if (write_fine && ::rename(fine_tmp.c_str(), out_fine_path.c_str()) != 0) {
        std::perror("rename fine");
        return 8;
    }

    if (!report_json_path.empty()) {
        FILE* fp = std::fopen(report_json_path.c_str(), "w");
        if (fp) {
            std::fprintf(fp,
                         "{\n"
                         "  \"layer\": %d,\n"
                         "  \"n_experts\": %d,\n"
                         "  \"sq2_path\": \"%s\",\n"
                         "  \"sq2_bytes\": %zu,\n"
                         "  \"fine_path\": \"%s\",\n"
                         "  \"fine_bytes\": %zu,\n"
                         "  \"verify_experts\": %d,\n"
                         "  \"pure_sq2_delta_cos\": %.6f,\n"
                         "  \"hybrid_256_exact_nvfp4_delta_cos\": %.6f,\n"
                         "  \"hybrid_256_nested_sq4_delta_cos\": %.6f,\n"
                         "  \"hybrid_512_nested_sq4_delta_cos\": %.6f,\n"
                         "  \"w1_nested_sq4_weight_cos\": %.6f,\n"
                         "  \"elapsed_seconds\": %.2f,\n"
                         "  \"verified\": true\n"
                         "}\n",
                         layer_idx, n_experts, out_sq2_path.c_str(), expected_sq2_bytes,
                         out_fine_path.c_str(), write_fine ? expected_fine_bytes : 0ul,
                         n_ver, mean_pure_sq2, mean_hyb256_exact, mean_hyb256_sq4,
                         mean_hyb512_sq4, mean_w1_sq4_cos, omp_get_wtime() - t0);
            std::fclose(fp);
        }
    }
    return 0;
}
