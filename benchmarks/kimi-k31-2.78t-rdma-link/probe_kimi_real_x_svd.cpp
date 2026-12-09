// Read-only real-input probe for Kimi-K3.1-Pro blk.1 on storage-node.
// Scans all 14 GGUF shard headers (no_alloc=true) to locate REAL token_embd.weight,
// blk.1.ffn_norm.weight, blk.1.ffn_gate_inp.weight (actual MoE router!), and the ACTUAL
// router-selected top-16 experts from blk.1.ffn_{gate,up,down}_exps.weight, then exports
// them to /tmp/kimi_real_x_probe/ for exact DeepSeek-R828 apples-to-apples SVD testing.

#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr int kNumRealTokens = 32;
constexpr int kTopKExperts = 16;

struct TensorLoc {
    std::string shard_path;
    uint64_t file_offset = 0;
    uint64_t n_bytes = 0;
    ggml_type type = GGML_TYPE_COUNT;
    bool found = false;
};

bool pread_all(int fd, void * dst, uint64_t offset, uint64_t bytes) {
    auto * p = static_cast<uint8_t *>(dst);
    uint64_t done = 0;
    while (done < bytes) {
        const ssize_t r = pread(fd, p + done, bytes - done, static_cast<off_t>(offset + done));
        if (r <= 0) {
            return false;
        }
        done += static_cast<uint64_t>(r);
    }
    return true;
}

void read_slice_f32(
    const std::string & shard_path,
    uint64_t file_offset,
    uint64_t slice_bytes,
    ggml_type ttype,
    int64_t n_elems,
    std::vector<float> & out) {
    const int fd = open(shard_path.c_str(), O_RDONLY);
    if (fd < 0) {
        std::perror("open shard");
        std::exit(1);
    }
    std::vector<uint8_t> raw(slice_bytes);
    if (!pread_all(fd, raw.data(), file_offset, slice_bytes)) {
        std::fprintf(stderr, "pread slice failed\n");
        std::exit(1);
    }
    close(fd);
    out.resize(static_cast<size_t>(n_elems));
    const ggml_type_traits * tr = ggml_get_type_traits(ttype);
    if (ttype == GGML_TYPE_F32) {
        std::memcpy(out.data(), raw.data(), slice_bytes);
    } else if (tr && tr->to_float) {
        tr->to_float(raw.data(), out.data(), n_elems);
    } else {
        std::fprintf(stderr, "No to_float for type %d\n", static_cast<int>(ttype));
        std::exit(1);
    }
}

void read_full_tensor_f32(const TensorLoc & loc, std::vector<float> & out) {
    const ggml_type_traits * tr = ggml_get_type_traits(loc.type);
    const int64_t n_elems = static_cast<int64_t>((loc.n_bytes / tr->type_size) * tr->blck_size);
    read_slice_f32(loc.shard_path, loc.file_offset, loc.n_bytes, loc.type, n_elems, out);
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <shard_dir> <export_dir>\n", argv[0]);
        return 1;
    }
    const std::string shard_dir = argv[1];
    const std::string export_dir = argv[2];
    std::filesystem::create_directories(export_dir);

    std::vector<std::string> shard_paths;
    for (const auto & e : std::filesystem::directory_iterator(shard_dir)) {
        if (e.is_regular_file() && e.path().extension() == ".gguf") {
            shard_paths.push_back(e.path().string());
        }
    }
    std::sort(shard_paths.begin(), shard_paths.end());

    const std::vector<std::string> wanted = {
        "token_embd.weight",
        "blk.1.ffn_norm.weight",
        "blk.1.ffn_gate_inp.weight",
        "blk.1.ffn_gate_exps.weight",
        "blk.1.ffn_up_exps.weight",
        "blk.1.ffn_down_exps.weight",
    };
    std::unordered_map<std::string, TensorLoc> locs;

    for (const auto & sp : shard_paths) {
        gguf_init_params params{};
        params.no_alloc = true;
        params.ctx = nullptr;
        gguf_context * ctx = gguf_init_from_file(sp.c_str(), params);
        if (!ctx) continue;
        const uint64_t data_offset = gguf_get_data_offset(ctx);
        for (const auto & nm : wanted) {
            if (locs[nm].found) continue;
            const int64_t tid = gguf_find_tensor(ctx, nm.c_str());
            if (tid >= 0) {
                TensorLoc tl{};
                tl.shard_path = sp;
                tl.file_offset = data_offset + gguf_get_tensor_offset(ctx, tid);
                tl.n_bytes = gguf_get_tensor_size(ctx, tid);
                tl.type = gguf_get_tensor_type(ctx, tid);
                tl.found = true;
                locs[nm] = tl;
                std::printf("LOCATED %s in %s (type=%d, bytes=%llu)\n",
                            nm.c_str(),
                            std::filesystem::path(sp).filename().c_str(),
                            static_cast<int>(tl.type),
                            static_cast<unsigned long long>(tl.n_bytes));
            }
        }
        gguf_free(ctx);
    }

    for (const auto & nm : wanted) {
        if (!locs[nm].found) {
            std::fprintf(stderr, "Missing required tensor: %s\n", nm.c_str());
            return 1;
        }
    }

    constexpr int64_t kHidden = 3584;
    constexpr int64_t kFfn = 3072;
    constexpr int64_t kExperts = 896;

    std::vector<float> ffn_norm, router_w;
    read_full_tensor_f32(locs["blk.1.ffn_norm.weight"], ffn_norm);
    read_full_tensor_f32(locs["blk.1.ffn_gate_inp.weight"], router_w);
    std::printf("ffn_norm=%zu router_w=%zu\n", ffn_norm.size(), router_w.size());

    const auto & embd_loc = locs["token_embd.weight"];
    const ggml_type_traits * embd_tr = ggml_get_type_traits(embd_loc.type);
    const uint64_t row_bytes = static_cast<uint64_t>((kHidden / embd_tr->blck_size) * embd_tr->type_size);

    std::vector<float> real_xs(static_cast<size_t>(kNumRealTokens) * kHidden);
    std::vector<int> tok_ids;
    for (int i = 0; i < kNumRealTokens; ++i) {
        tok_ids.push_back(500 + i * 3137);
    }

    for (int t = 0; t < kNumRealTokens; ++t) {
        std::vector<float> row;
        read_slice_f32(
            embd_loc.shard_path,
            embd_loc.file_offset + static_cast<uint64_t>(tok_ids[t]) * row_bytes,
            row_bytes,
            embd_loc.type,
            kHidden,
            row);
        double sq = 0.0;
        for (float v : row) sq += static_cast<double>(v) * v;
        const float inv_rms = static_cast<float>(1.0 / std::sqrt(sq / kHidden + 1e-6));
        float * dst = real_xs.data() + static_cast<size_t>(t) * kHidden;
        for (int c = 0; c < kHidden; ++c) {
            dst[c] = row[c] * inv_rms * ffn_norm[c];
        }
    }

    // Route token 0 through REAL Kimi-K3.1-Pro router
    std::vector<std::pair<double, int>> scores;
    scores.reserve(kExperts);
    const float * x0 = real_xs.data();
    for (int e = 0; e < kExperts; ++e) {
        const float * rw = router_w.data() + static_cast<size_t>(e) * kHidden;
        double s = 0.0;
        for (int c = 0; c < kHidden; ++c) s += static_cast<double>(rw[c]) * x0[c];
        scores.emplace_back(s, e);
    }
    std::sort(scores.begin(), scores.end(), [](const auto & a, const auto & b) { return a.first > b.first; });

    std::vector<int> top16;
    std::printf("REAL ROUTER TOP-16 EXPERTS for tok_id=%d: ", tok_ids[0]);
    for (int k = 0; k < kTopKExperts; ++k) {
        top16.push_back(scores[k].second);
        std::printf("%d(%.2f) ", scores[k].second, scores[k].first);
    }
    std::printf("\n");

    {
        std::ofstream fx(export_dir + "/real_xs.f32", std::ios::binary);
        fx.write(reinterpret_cast<const char *>(real_xs.data()), real_xs.size() * sizeof(float));
    }

    const auto & g_loc = locs["blk.1.ffn_gate_exps.weight"];
    const auto & u_loc = locs["blk.1.ffn_up_exps.weight"];
    const auto & d_loc = locs["blk.1.ffn_down_exps.weight"];
    const uint64_t g_exp_bytes = g_loc.n_bytes / kExperts;
    const uint64_t u_exp_bytes = u_loc.n_bytes / kExperts;
    const uint64_t d_exp_bytes = d_loc.n_bytes / kExperts;

    std::ofstream fg(export_dir + "/blk1_top16_gate.f32", std::ios::binary);
    std::ofstream fu(export_dir + "/blk1_top16_up.f32", std::ios::binary);
    std::ofstream fd_out(export_dir + "/blk1_top16_down.f32", std::ios::binary);
    for (int exp_id : top16) {
        std::vector<float> buf;
        read_slice_f32(g_loc.shard_path, g_loc.file_offset + static_cast<uint64_t>(exp_id) * g_exp_bytes, g_exp_bytes, g_loc.type, kHidden * kFfn, buf);
        fg.write(reinterpret_cast<const char *>(buf.data()), buf.size() * sizeof(float));
        read_slice_f32(u_loc.shard_path, u_loc.file_offset + static_cast<uint64_t>(exp_id) * u_exp_bytes, u_exp_bytes, u_loc.type, kHidden * kFfn, buf);
        fu.write(reinterpret_cast<const char *>(buf.data()), buf.size() * sizeof(float));
        read_slice_f32(d_loc.shard_path, d_loc.file_offset + static_cast<uint64_t>(exp_id) * d_exp_bytes, d_exp_bytes, d_loc.type, kHidden * kFfn, buf);
        fd_out.write(reinterpret_cast<const char *>(buf.data()), buf.size() * sizeof(float));
    }

    std::printf("REAL_X_EXPORT_DONE\n");
    return 0;
}
