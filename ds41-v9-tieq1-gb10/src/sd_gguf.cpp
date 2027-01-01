// ============================================================================
// sd_gguf.cpp
//
// 責務 (Responsibility):
//   - マルチシャード GGUF v3 ヘッダの高速パーサと、密テンソル群の
//     256B アライン GPU アリーナへの直接ロードを実装する。
//
// ここでは扱わないこと (Out of Scope):
//   - GPU カーネル実行や推論状態管理（sd_dense_kernels.cu / sd_engine.cu）。
// ============================================================================
#include "sd_gguf.hpp"

#include <cuda_runtime.h>
#include <dirent.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace sd_gpu {
namespace {

constexpr uint32_t kGgufMagicValue     = 0x46554747u;  // "GGUF" little-endian
constexpr size_t   kGpuTensorAlignBytes = 256;         // 16B/128B/256B コアレス境界保証 [bytes]
constexpr size_t   kReadChunkBytes      = 64u * 1024u * 1024u;  // 1 回の pread 上限 [bytes]

enum GgufValType : uint32_t {
    kVtUInt8   = 0,
    kVtInt8    = 1,
    kVtUInt16  = 2,
    kVtInt16   = 3,
    kVtUInt32  = 4,
    kVtInt32   = 5,
    kVtFloat32 = 6,
    kVtBool    = 7,
    kVtString  = 8,
    kVtArray   = 9,
    kVtUInt64  = 10,
    kVtInt64   = 11,
    kVtFloat64 = 12,
};

size_t scalar_size_bytes(uint32_t vt) {
    switch (vt) {
        case kVtUInt8:
        case kVtInt8:
        case kVtBool:    return 1;
        case kVtUInt16:
        case kVtInt16:   return 2;
        case kVtUInt32:
        case kVtInt32:
        case kVtFloat32: return 4;
        case kVtUInt64:
        case kVtInt64:
        case kVtFloat64: return 8;
        default:         return 0;
    }
}

bool read_exact(FILE* fp, void* dst, size_t n_bytes) {
    return std::fread(dst, 1, n_bytes, fp) == n_bytes;
}

bool read_string(FILE* fp, std::string& out) {
    uint64_t len = 0;
    if (!read_exact(fp, &len, sizeof(len))) return false;
    out.resize(static_cast<size_t>(len));
    if (len > 0 && !read_exact(fp, out.data(), static_cast<size_t>(len))) return false;
    return true;
}

bool skip_value(FILE* fp, uint32_t vt) {
    if (vt == kVtString) {
        uint64_t len = 0;
        if (!read_exact(fp, &len, sizeof(len))) return false;
        return ::fseeko(fp, static_cast<off_t>(len), SEEK_CUR) == 0;
    }
    if (vt == kVtArray) {
        uint32_t elem_t = 0;
        uint64_t count  = 0;
        if (!read_exact(fp, &elem_t, sizeof(elem_t))) return false;
        if (!read_exact(fp, &count, sizeof(count))) return false;
        if (elem_t == kVtString) {
            for (uint64_t i = 0; i < count; ++i) {
                uint64_t slen = 0;
                if (!read_exact(fp, &slen, sizeof(slen))) return false;
                if (::fseeko(fp, static_cast<off_t>(slen), SEEK_CUR) != 0) return false;
            }
            return true;
        }
        const size_t esz = scalar_size_bytes(elem_t);
        if (esz == 0) return false;
        return ::fseeko(fp, static_cast<off_t>(count * esz), SEEK_CUR) == 0;
    }
    const size_t sz = scalar_size_bytes(vt);
    if (sz == 0) return false;
    return ::fseeko(fp, static_cast<off_t>(sz), SEEK_CUR) == 0;
}

uint64_t align_up(uint64_t val, uint64_t align) {
    return (val + align - 1u) & ~(align - 1u);
}

bool pread_exact(int fd, void* dst, size_t n_bytes, off_t offset) {
    uint8_t* ptr = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < n_bytes) {
        const size_t chunk = std::min(kReadChunkBytes, n_bytes - done);
        const ssize_t got = ::pread(fd, ptr + done, chunk, offset + static_cast<off_t>(done));
        if (got <= 0) return false;
        done += static_cast<size_t>(got);
    }
    return true;
}

// テンソル名 "blk.<il>." から層番号を取り出す。該当しなければ -1。
int parse_block_layer_index(const std::string& name) {
    if (name.rfind("blk.", 0) != 0) return -1;
    const size_t dot2 = name.find('.', 4);
    if (dot2 == std::string::npos) return -1;
    return std::atoi(name.substr(4, dot2 - 4).c_str());
}

// sd_model / sd_attention / sd_dspark の BF16 カーネルが直接読む軽量射影テンソル。
// arch == "dflash" (DSpark) では ffn_gate_inp.weight は F32 必須のため除外し、
// markov_w1 / markov_w2 のみを BF16 対象とする。
bool should_auto_to_bf16(const std::string& name, const std::string& arch) {
    auto ends_with = [&](const char* suf) -> bool {
        const size_t slen = std::strlen(suf);
        return name.size() >= slen && name.compare(name.size() - slen, slen, suf) == 0;
    };
    if (arch == "dflash") {
        return name == "markov_w1.weight" || name == "markov_w2.weight";
    }
    return ends_with(".ffn_gate_inp.weight") ||
           ends_with(".attn_compressor_kv.weight") ||
           ends_with(".attn_compressor_gate.weight") ||
           ends_with(".indexer.attn_k.weight") ||
           ends_with(".indexer.proj.weight");
}

// sd_model / sd_dspark が直接 float* として読む軽量テンソル群（mHC・Norm・Sinks・Router bias）。
// arch == "dflash" (DSpark) では ffn_gate_inp.weight と conf_proj.weight も F32 必須！
// 非 F32（Q8_0 / BF16 / F16）で格納されていればロード時に自動で F32 展開する。
bool should_auto_to_f32(const std::string& name, const std::string& arch) {
    auto ends_with = [&](const char* suf) -> bool {
        const size_t slen = std::strlen(suf);
        return name.size() >= slen && name.compare(name.size() - slen, slen, suf) == 0;
    };
    if (arch == "dflash" && (ends_with(".ffn_gate_inp.weight") || name == "conf_proj.weight")) {
        return true;
    }
    return ends_with(".hc_attn_fn.weight") ||
           ends_with(".hc_ffn_fn.weight") ||
           ends_with(".hc_attn_base.weight") ||
           ends_with(".hc_ffn_base.weight") ||
           ends_with(".hc_attn_scale.weight") ||
           ends_with(".hc_ffn_scale.weight") ||
           ends_with(".attn_sinks.weight") ||
           ends_with(".exp_probs_b.bias") ||
           ends_with("_norm.weight");
}

inline uint16_t f32_to_bf16_rne(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float fp16_bits_to_f32_host(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

bool dequant_host_to_f32(const uint8_t* src, GgmlType src_type, uint64_t n_elems, std::vector<float>& dst) {
    dst.resize(static_cast<size_t>(n_elems));
    if (src_type == GgmlType::kF32) {
        std::memcpy(dst.data(), src, static_cast<size_t>(n_elems) * sizeof(float));
        return true;
    }
    if (src_type == GgmlType::kBF16) {
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(src);
        for (uint64_t i = 0; i < n_elems; ++i) {
            const uint32_t u = static_cast<uint32_t>(bp[i]) << 16;
            std::memcpy(dst.data() + i, &u, sizeof(float));
        }
        return true;
    }
    if (src_type == GgmlType::kF16) {
        const uint16_t* hp = reinterpret_cast<const uint16_t*>(src);
        for (uint64_t i = 0; i < n_elems; ++i) dst[i] = fp16_bits_to_f32_host(hp[i]);
        return true;
    }
    if (src_type == GgmlType::kQ8_0) {
        const uint64_t nb = n_elems / static_cast<uint64_t>(kQ8_0BlockElems);
        for (uint64_t bi = 0; bi < nb; ++bi) {
            const uint8_t* bp = src + bi * static_cast<uint64_t>(kQ8_0BlockBytes);
            uint16_t d_bits = 0;
            std::memcpy(&d_bits, bp, 2);
            const float d = fp16_bits_to_f32_host(d_bits);
            const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
            for (int j = 0; j < kQ8_0BlockElems; ++j) {
                dst[bi * static_cast<uint64_t>(kQ8_0BlockElems) + static_cast<uint64_t>(j)] =
                    d * static_cast<float>(qs[j]);
            }
        }
        return true;
    }
    return false;
}

uint64_t tensor_num_elems(const GgufTensorMeta& m) {
    uint64_t n = 1;
    for (int d = 0; d < m.n_dims; ++d) n *= static_cast<uint64_t>(m.ne[d]);
    return n;
}

// 補助モデル GGUF (DSpark ドラフタ / 視覚エンコーダ等) を本体シャード群と誤混入しないための判定。
bool is_auxiliary_gguf_arch(const std::string& arch) {
    return arch == "dflash" || arch == "clip" || arch == "mmproj";
}

// GGUF ヘッダの先頭 KV から general.architecture だけを高速に先読みする。
bool peek_gguf_architecture(const std::string& path, std::string& out_arch) {
    out_arch.clear();
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (fp == nullptr) return false;
    uint32_t magic = 0;
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!read_exact(fp, &magic, 4) || !read_exact(fp, &version, 4) ||
        !read_exact(fp, &n_tensors, 8) || !read_exact(fp, &n_kv, 8) ||
        magic != kGgufMagicValue || version < 2u || version > 3u) {
        std::fclose(fp);
        return false;
    }
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt = 0;
        if (!read_string(fp, key) || !read_exact(fp, &vt, 4)) {
            std::fclose(fp);
            return false;
        }
        if (key == "general.architecture" && vt == kVtString) {
            const bool ok = read_string(fp, out_arch);
            std::fclose(fp);
            return ok;
        }
        if (!skip_value(fp, vt)) {
            std::fclose(fp);
            return false;
        }
    }
    std::fclose(fp);
    return true;
}

}  // namespace

GgufGpuStore::~GgufGpuStore() {
    if (d_arena_ != nullptr) {
        cudaFree(d_arena_);
        d_arena_ = nullptr;
    }
}

bool GgufGpuStore::index_directory(const std::string& gguf_dir) {
    DIR* dir = ::opendir(gguf_dir.c_str());
    if (dir == nullptr) {
        std::fprintf(stderr, "[sd_gguf] ERROR: cannot open directory: %s\n", gguf_dir.c_str());
        return false;
    }
    std::vector<std::string> raw_paths;
    shard_paths_.clear();
    meta_map_.clear();
    while (struct dirent* ent = ::readdir(dir)) {
        std::string fname(ent->d_name);
        if (fname.size() > 5 && fname.compare(fname.size() - 5, 5, ".gguf") == 0) {
            raw_paths.push_back(gguf_dir + "/" + fname);
        }
    }
    ::closedir(dir);
    std::sort(raw_paths.begin(), raw_paths.end());
    for (const auto& p : raw_paths) {
        std::string arch;
        if (peek_gguf_architecture(p, arch) && is_auxiliary_gguf_arch(arch)) {
            std::fprintf(stderr,
                         "[sd_gguf] WARN: skipping non-backbone GGUF (arch=%s) in --gguf-dir: %s "
                         "(pass DSpark via --dspark / DSPARK_GGUF instead)\n",
                         arch.c_str(), p.c_str());
            continue;
        }
        shard_paths_.push_back(p);
    }
    if (shard_paths_.empty()) {
        std::fprintf(stderr, "[sd_gguf] ERROR: no backbone .gguf files found in %s\n", gguf_dir.c_str());
        return false;
    }
    for (size_t i = 0; i < shard_paths_.size(); ++i) {
        if (!parse_shard_header(shard_paths_[i], static_cast<int>(i), i == 0)) {
            return false;
        }
    }
    // n_vocab は token_embd.weight の ne[1] からも補完する
    if (config_.n_vocab == 0) {
        if (const GgufTensorMeta* emb = find_meta("token_embd.weight")) {
            config_.n_vocab = static_cast<int>(emb->ne[1]);
        }
    }
    return true;
}

bool GgufGpuStore::index_file(const std::string& gguf_path) {
    shard_paths_.clear();
    meta_map_.clear();
    config_ = ModelConfig{};
    shard_paths_.push_back(gguf_path);
    if (!parse_shard_header(gguf_path, 0, true)) return false;
    const GgufTensorMeta* emb = find_meta("token_embd.weight");
    if (emb != nullptr) {
        config_.n_vocab = static_cast<int>(emb->ne[1]);
    }
    return true;
}

bool GgufGpuStore::parse_shard_header(const std::string& path, int shard_idx, bool read_kv_config) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (fp == nullptr) {
        std::fprintf(stderr, "[sd_gguf] ERROR: cannot open shard: %s\n", path.c_str());
        return false;
    }
    uint32_t magic = 0;
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!read_exact(fp, &magic, 4) || !read_exact(fp, &version, 4) ||
        !read_exact(fp, &n_tensors, 8) || !read_exact(fp, &n_kv, 8)) {
        std::fclose(fp);
        return false;
    }
    if (magic != kGgufMagicValue || version < 2u || version > 3u) {
        std::fprintf(stderr, "[sd_gguf] ERROR: bad GGUF header in %s (magic=0x%x ver=%u)\n",
                     path.c_str(), magic, version);
        std::fclose(fp);
        return false;
    }

    uint64_t alignment = kGgufDefaultAlignBytes;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt = 0;
        if (!read_string(fp, key) || !read_exact(fp, &vt, 4)) {
            std::fclose(fp);
            return false;
        }
        if (key == "general.alignment" && vt == kVtUInt32) {
            uint32_t al = 0;
            if (!read_exact(fp, &al, 4)) { std::fclose(fp); return false; }
            if (al > 0) alignment = al;
            continue;
        }
        if (!read_kv_config) {
            if (!skip_value(fp, vt)) { std::fclose(fp); return false; }
            continue;
        }

        // シャード 0 のみモデルハイパーパラメータを読み取る
        auto read_u32_as_int = [&](int& dst) -> bool {
            uint32_t v = 0;
            if (!read_exact(fp, &v, 4)) return false;
            dst = static_cast<int>(v);
            return true;
        };
        auto read_f32 = [&](float& dst) -> bool {
            return read_exact(fp, &dst, 4);
        };
        auto read_i32_vec = [&](std::vector<int32_t>& dst) -> bool {
            uint32_t et = 0; uint64_t ln = 0;
            if (!read_exact(fp, &et, 4) || !read_exact(fp, &ln, 8)) return false;
            if (et != kVtInt32 && et != kVtUInt32) return false;
            dst.resize(static_cast<size_t>(ln));
            return read_exact(fp, dst.data(), static_cast<size_t>(ln) * 4u);
        };
        auto read_u64_vec = [&](std::vector<uint64_t>& dst) -> bool {
            uint32_t et = 0; uint64_t ln = 0;
            if (!read_exact(fp, &et, 4) || !read_exact(fp, &ln, 8)) return false;
            if (et != kVtUInt64 && et != kVtInt64) return false;
            dst.resize(static_cast<size_t>(ln));
            return read_exact(fp, dst.data(), static_cast<size_t>(ln) * 8u);
        };
        auto read_f32_vec = [&](std::vector<float>& dst) -> bool {
            uint32_t et = 0; uint64_t ln = 0;
            if (!read_exact(fp, &et, 4) || !read_exact(fp, &ln, 8)) return false;
            if (et != kVtFloat32) return false;
            dst.resize(static_cast<size_t>(ln));
            return read_exact(fp, dst.data(), static_cast<size_t>(ln) * 4u);
        };

        auto key_is = [&](const char* suffix) -> bool {
            return (key == std::string("deepseek41.") + suffix) ||
                   (key == std::string("dflash.") + suffix);
        };

        bool handled = true;
        bool ok = true;
        if (key == "general.architecture" && vt == kVtString) ok = read_string(fp, config_.arch);
        else if (key == "general.name" && vt == kVtString) ok = read_string(fp, config_.model_name);
        else if (key_is("block_count") && vt == kVtUInt32) ok = read_u32_as_int(config_.n_layers);
        else if (key_is("embedding_length") && vt == kVtUInt32) ok = read_u32_as_int(config_.n_embd);
        else if (key_is("attention.head_count") && vt == kVtUInt32) ok = read_u32_as_int(config_.n_heads);
        else if (key_is("attention.head_count_kv") && vt == kVtUInt32) ok = read_u32_as_int(config_.n_heads_kv);
        else if (key_is("attention.key_length") && vt == kVtUInt32) ok = read_u32_as_int(config_.head_dim_k);
        else if (key_is("attention.value_length") && vt == kVtUInt32) ok = read_u32_as_int(config_.head_dim_v);
        else if (key_is("attention.q_lora_rank") && vt == kVtUInt32) ok = read_u32_as_int(config_.q_lora_rank);
        else if (key_is("attention.output_group_count") && vt == kVtUInt32) ok = read_u32_as_int(config_.o_group_count);
        else if (key_is("attention.output_lora_rank") && vt == kVtUInt32) ok = read_u32_as_int(config_.o_lora_rank);
        else if (key_is("attention.sliding_window") && vt == kVtUInt32) ok = read_u32_as_int(config_.sliding_window);
        else if (key_is("rope.dimension_count") && vt == kVtUInt32) ok = read_u32_as_int(config_.rope_dim);
        else if (key_is("rope.freq_base") && vt == kVtFloat32) ok = read_f32(config_.rope_freq_base);
        else if (key_is("attention.compress_rope_freq_base") && vt == kVtFloat32) ok = read_f32(config_.comp_rope_base);
        else if (key_is("rope.scaling.factor") && vt == kVtFloat32) ok = read_f32(config_.rope_yarn_factor);
        else if (key_is("rope.scaling.original_context_length") && vt == kVtUInt32) ok = read_u32_as_int(config_.rope_orig_ctx);
        else if (key_is("rope.scaling.yarn_beta_fast") && vt == kVtFloat32) ok = read_f32(config_.rope_beta_fast);
        else if (key_is("rope.scaling.yarn_beta_slow") && vt == kVtFloat32) ok = read_f32(config_.rope_beta_slow);
        else if (key_is("attention.layer_norm_rms_epsilon") && vt == kVtFloat32) ok = read_f32(config_.rms_norm_eps);
        else if (key_is("hyper_connection.count") && vt == kVtUInt32) ok = read_u32_as_int(config_.hc_count);
        else if (key_is("hyper_connection.epsilon") && vt == kVtFloat32) ok = read_f32(config_.hc_eps);
        else if (key_is("hyper_connection.sinkhorn_iterations") && vt == kVtUInt32) ok = read_u32_as_int(config_.hc_sinkhorn_iters);
        else if (key_is("expert_count") && vt == kVtUInt32) ok = read_u32_as_int(config_.n_experts);
        else if (key_is("expert_used_count") && vt == kVtUInt32) ok = read_u32_as_int(config_.n_experts_used);
        else if (key_is("expert_feed_forward_length") && vt == kVtUInt32) ok = read_u32_as_int(config_.n_ff_exp);
        else if (key_is("expert_shared_count") && vt == kVtUInt32) ok = read_u32_as_int(config_.n_shared_experts);
        else if (key_is("expert_gating_func") && vt == kVtUInt32) ok = read_u32_as_int(config_.expert_gating_func);
        else if (key_is("expert_weights_scale") && vt == kVtFloat32) ok = read_f32(config_.expert_weights_scale);
        else if (key_is("expert_weights_norm") && vt == kVtBool) {
            uint8_t b = 0; ok = read_exact(fp, &b, 1); config_.expert_weights_norm = (b != 0);
        } else if (key_is("attention.indexer.head_count") && vt == kVtUInt32) ok = read_u32_as_int(config_.indexer_heads);
        else if (key_is("attention.indexer.key_length") && vt == kVtUInt32) ok = read_u32_as_int(config_.indexer_head_dim);
        else if (key_is("attention.indexer.top_k") && vt == kVtUInt32) ok = read_u32_as_int(config_.indexer_top_k);
        else if (key_is("attention.compress_ratios") && vt == kVtArray) ok = read_i32_vec(config_.compress_ratios);
        else if (key_is("swiglu_clamp_exp") && vt == kVtArray) ok = read_f32_vec(config_.swiglu_clamp_exp);
        else if (key_is("swiglu_clamp_shexp") && vt == kVtArray) ok = read_f32_vec(config_.swiglu_clamp_shexp);
        else if ((key == "deepseek41.engram.layer_ids" || key == "deepseek41.ple.layers") && vt == kVtArray) ok = read_i32_vec(config_.engram_layer_ids);
        else if ((key == "deepseek41.engram.head_count" || key == "deepseek41.ple.heads_per_ngram") && vt == kVtUInt32) ok = read_u32_as_int(config_.engram_heads);
        else if ((key == "deepseek41.engram.key_length" || key == "deepseek41.embedding_length_per_layer_input") && vt == kVtUInt32) ok = read_u32_as_int(config_.engram_key_len);
        else if ((key == "deepseek41.engram.max_ngram_size" || key == "deepseek41.ple.ngram_size") && vt == kVtUInt32) ok = read_u32_as_int(config_.engram_max_ngram);
        else if ((key == "deepseek41.engram.pad_id" || key == "deepseek41.engram.pad_token_id") && (vt == kVtUInt32 || vt == kVtInt32)) ok = read_u32_as_int(config_.engram_pad_id);
        else if ((key == "deepseek41.engram.multipliers" || key == "deepseek41.ple.layer_multipliers") && vt == kVtArray) ok = read_u64_vec(config_.engram_multipliers);
        else if ((key == "deepseek41.engram.primes" || key == "deepseek41.ple.head_vocab_sizes") && vt == kVtArray) ok = read_u64_vec(config_.engram_primes);
        else if ((key == "deepseek41.engram.offsets" || key == "deepseek41.ple.head_offsets") && vt == kVtArray) ok = read_u64_vec(config_.engram_offsets);
        else if (key == "deepseek41.engram.token_map" && vt == kVtArray) ok = read_i32_vec(config_.engram_token_map);
        else if (key == "dflash.block_size" && (vt == kVtUInt32 || vt == kVtInt32)) ok = read_u32_as_int(config_.dflash_block_size);
        else if (key == "dflash.target_layers" && vt == kVtArray) ok = read_i32_vec(config_.dflash_target_layers);
        else if (key == "dflash.sample_from_anchor" && vt == kVtBool) {
            uint8_t b = 0; ok = read_exact(fp, &b, 1); config_.dflash_sample_from_anchor = (b != 0);
        } else if (key == "dflash.has_confidence_head" && vt == kVtBool) {
            uint8_t b = 0; ok = read_exact(fp, &b, 1); config_.dflash_has_confidence_head = (b != 0);
        } else if (key == "tokenizer.ggml.mask_token_id" && (vt == kVtUInt32 || vt == kVtInt32)) {
            ok = read_u32_as_int(config_.dflash_mask_token_id);
        } else handled = false;

        if (!handled) {
            ok = skip_value(fp, vt);
        }
        if (!ok) {
            std::fclose(fp);
            return false;
        }
    }

    std::vector<GgufTensorMeta> shard_metas;
    shard_metas.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t ti = 0; ti < n_tensors; ++ti) {
        GgufTensorMeta m{};
        m.shard_idx = shard_idx;
        uint32_t nd = 0;
        if (!read_string(fp, m.name) || !read_exact(fp, &nd, 4) || nd > 4u) {
            std::fclose(fp);
            return false;
        }
        m.n_dims = static_cast<int>(nd);
        for (uint32_t d = 0; d < nd; ++d) {
            uint64_t dim_val = 1;
            if (!read_exact(fp, &dim_val, 8)) { std::fclose(fp); return false; }
            m.ne[d] = static_cast<int64_t>(dim_val);
        }
        uint32_t tt = 0;
        uint64_t rel_off = 0;
        if (!read_exact(fp, &tt, 4) || !read_exact(fp, &rel_off, 8)) {
            std::fclose(fp);
            return false;
        }
        m.type = static_cast<GgmlType>(tt);
        m.file_offset = rel_off;  // 後で data_start を加算する
        const size_t row_b = ggml_row_bytes(m.type, m.ne[0]);
        const uint64_t n_rows = static_cast<uint64_t>(m.ne[1]) * static_cast<uint64_t>(m.ne[2]) * static_cast<uint64_t>(m.ne[3]);
        m.n_bytes = static_cast<uint64_t>(row_b) * n_rows;
        shard_metas.push_back(std::move(m));
    }

    const off_t cur_pos = ::ftello(fp);
    std::fclose(fp);
    if (cur_pos < 0) return false;
    const uint64_t data_start = align_up(static_cast<uint64_t>(cur_pos), alignment);
    for (auto& m : shard_metas) {
        m.file_offset += data_start;
        meta_map_[m.name] = std::move(m);
    }
    return true;
}

bool GgufGpuStore::load_dense_to_gpu(const std::vector<std::string>& exclude_substrings,
                                     int max_layers_to_load) {
    // 1. ロード対象テンソルを収集し、単一アリーナ内の 256B アライン配置を決定する
    std::vector<const GgufTensorMeta*> selected;
    selected.reserve(meta_map_.size());
    for (const auto& kv : meta_map_) {
        const GgufTensorMeta& m = kv.second;
        bool skip = (m.n_bytes == 0);
        for (const auto& ex : exclude_substrings) {
            if (!ex.empty() && m.name.find(ex) != std::string::npos) {
                skip = true;
                break;
            }
        }
        if (!skip && max_layers_to_load >= 0) {
            const int il = parse_block_layer_index(m.name);
            if (il >= max_layers_to_load) skip = true;
        }
        if (!skip) selected.push_back(&m);
    }
    // シャード順・ファイルオフセット順に並べてシーケンシャル読込を最大化する
    std::sort(selected.begin(), selected.end(), [](const GgufTensorMeta* a, const GgufTensorMeta* b) {
        if (a->shard_idx != b->shard_idx) return a->shard_idx < b->shard_idx;
        return a->file_offset < b->file_offset;
    });

    enum class LoadConv : uint8_t { kNone = 0, kToBf16 = 1, kToF32 = 2 };
    std::vector<size_t>   arena_offsets(selected.size(), 0);
    std::vector<LoadConv> load_conv(selected.size(), LoadConv::kNone);
    std::vector<size_t>   dst_bytes_vec(selected.size(), 0);
    size_t total = 0;
    int n_conv_bf16 = 0;
    int n_conv_f32  = 0;
    for (size_t i = 0; i < selected.size(); ++i) {
        total = static_cast<size_t>(align_up(total, kGpuTensorAlignBytes));
        arena_offsets[i] = total;
        const GgufTensorMeta* m = selected[i];
        const uint64_t n_elems = tensor_num_elems(*m);
        if (m->type != GgmlType::kBF16 && should_auto_to_bf16(m->name, config_.arch) &&
            (m->type == GgmlType::kF32 || m->type == GgmlType::kQ8_0 || m->type == GgmlType::kF16)) {
            load_conv[i] = LoadConv::kToBf16;
            dst_bytes_vec[i] = static_cast<size_t>(n_elems * 2u);
            ++n_conv_bf16;
        } else if (m->type != GgmlType::kF32 && should_auto_to_f32(m->name, config_.arch) &&
                   (m->type == GgmlType::kQ8_0 || m->type == GgmlType::kBF16 || m->type == GgmlType::kF16)) {
            load_conv[i] = LoadConv::kToF32;
            dst_bytes_vec[i] = static_cast<size_t>(n_elems * 4u);
            ++n_conv_f32;
        } else {
            dst_bytes_vec[i] = static_cast<size_t>(m->n_bytes);
        }
        total += dst_bytes_vec[i];
    }
    total = static_cast<size_t>(align_up(total, kGpuTensorAlignBytes));
    if (n_conv_bf16 > 0 || n_conv_f32 > 0) {
        std::fprintf(stderr, "[sd_gguf] Auto-converted GGUF dtypes on load: %d -> BF16, %d -> F32 (total GPU dense=%.2f MiB)\n",
                     n_conv_bf16, n_conv_f32, static_cast<double>(total) / (1024.0 * 1024.0));
    }

    if (d_arena_ != nullptr) {
        cudaFree(d_arena_);
        d_arena_ = nullptr;
    }
    gpu_tensors_.clear();
    arena_bytes_ = 0;

    if (total == 0) return true;
    const cudaError_t alloc_err = cudaMalloc(&d_arena_, total);
    if (alloc_err != cudaSuccess) {
        std::fprintf(stderr, "[sd_gguf] ERROR: cudaMalloc(%.2f MiB) failed: %s\n",
                     static_cast<double>(total) / (1024.0 * 1024.0), cudaGetErrorString(alloc_err));
        return false;
    }
    arena_bytes_ = total;

    // 2. ステージングバッファ経由でシャード単位シーケンシャル読込 → cudaMemcpy(H2D)
    size_t max_tensor_bytes = 0;
    for (const auto* m : selected) {
        max_tensor_bytes = std::max<size_t>(max_tensor_bytes, static_cast<size_t>(m->n_bytes));
    }
    const size_t stage_bytes = std::min<size_t>(max_tensor_bytes, 128u * 1024u * 1024u);
    std::vector<uint8_t> h_stage(stage_bytes);

    int open_shard = -1;
    int fd = -1;
    for (size_t i = 0; i < selected.size(); ++i) {
        const GgufTensorMeta* m = selected[i];
        if (m->shard_idx != open_shard) {
            if (fd >= 0) ::close(fd);
            fd = ::open(shard_paths_[m->shard_idx].c_str(), O_RDONLY);
            if (fd < 0) {
                std::fprintf(stderr, "[sd_gguf] ERROR: open(%s) failed\n", shard_paths_[m->shard_idx].c_str());
                return false;
            }
            open_shard = m->shard_idx;
        }
        uint8_t* dst_gpu = static_cast<uint8_t*>(d_arena_) + arena_offsets[i];
        const LoadConv conv = load_conv[i];
        if (conv != LoadConv::kNone) {
            std::vector<uint8_t> h_raw(static_cast<size_t>(m->n_bytes));
            if (!pread_exact(fd, h_raw.data(), h_raw.size(), static_cast<off_t>(m->file_offset))) {
                std::fprintf(stderr, "[sd_gguf] ERROR: pread failed for %s\n", m->name.c_str());
                ::close(fd);
                return false;
            }
            const uint64_t n_elems = tensor_num_elems(*m);
            std::vector<float> h_f32;
            if (!dequant_host_to_f32(h_raw.data(), m->type, n_elems, h_f32)) {
                std::fprintf(stderr, "[sd_gguf] ERROR: unsupported auto-convert type %u for %s\n",
                             static_cast<unsigned>(m->type), m->name.c_str());
                ::close(fd);
                return false;
            }
            cudaError_t cp_err = cudaSuccess;
            if (conv == LoadConv::kToF32) {
                cp_err = cudaMemcpy(dst_gpu, h_f32.data(), dst_bytes_vec[i], cudaMemcpyHostToDevice);
            } else {
                std::vector<uint16_t> h_bf16(static_cast<size_t>(n_elems));
                for (uint64_t j = 0; j < n_elems; ++j) h_bf16[j] = f32_to_bf16_rne(h_f32[j]);
                cp_err = cudaMemcpy(dst_gpu, h_bf16.data(), dst_bytes_vec[i], cudaMemcpyHostToDevice);
            }
            if (cp_err != cudaSuccess) {
                std::fprintf(stderr, "[sd_gguf] ERROR: cudaMemcpy failed for %s: %s\n",
                             m->name.c_str(), cudaGetErrorString(cp_err));
                ::close(fd);
                return false;
            }
        } else {
            size_t done = 0;
            while (done < static_cast<size_t>(m->n_bytes)) {
                const size_t chunk = std::min(h_stage.size(), static_cast<size_t>(m->n_bytes) - done);
                if (!pread_exact(fd, h_stage.data(), chunk, static_cast<off_t>(m->file_offset + done))) {
                    std::fprintf(stderr, "[sd_gguf] ERROR: pread failed for %s\n", m->name.c_str());
                    ::close(fd);
                    return false;
                }
                const cudaError_t cp_err = cudaMemcpy(dst_gpu + done, h_stage.data(), chunk, cudaMemcpyHostToDevice);
                if (cp_err != cudaSuccess) {
                    std::fprintf(stderr, "[sd_gguf] ERROR: cudaMemcpy failed for %s: %s\n",
                                 m->name.c_str(), cudaGetErrorString(cp_err));
                    ::close(fd);
                    return false;
                }
                done += chunk;
            }
        }
        GpuTensorView view{};
        view.d_ptr   = dst_gpu;
        view.type    = (conv == LoadConv::kToBf16) ? GgmlType::kBF16
                     : (conv == LoadConv::kToF32)  ? GgmlType::kF32
                                                   : m->type;
        view.n_bytes = dst_bytes_vec[i];
        for (int d = 0; d < 4; ++d) view.ne[d] = m->ne[d];
        gpu_tensors_[m->name] = view;
    }
    if (fd >= 0) ::close(fd);
    return true;
}

const GpuTensorView* GgufGpuStore::find_gpu(const std::string& name) const {
    const auto it = gpu_tensors_.find(name);
    return (it != gpu_tensors_.end()) ? &it->second : nullptr;
}

const GgufTensorMeta* GgufGpuStore::find_meta(const std::string& name) const {
    const auto it = meta_map_.find(name);
    return (it != meta_map_.end()) ? &it->second : nullptr;
}

}  // namespace sd_gpu
