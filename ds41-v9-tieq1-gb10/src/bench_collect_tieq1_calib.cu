// ============================================================================
// bench_collect_tieq1_calib.cu
//
// Collects 40-layer ground-truth ffn_norm activations (FP16) and Top-6 router
// IDs across 4 balanced domains (EN prose, Code, Math/JSON, JA medical/tech)
// with a strict disjoint train/val split for SynapseDirect-TIEQ1 offline
// neuron permutation (pi_e) and per-expert DP bit allocation.
// ============================================================================
#include "sd_model.hpp"
#include "sd_tokenizer.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

std::string read_file_slice(const std::string& path, size_t max_bytes) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return "";
    std::string out(max_bytes, 0);
    ifs.read(&out[0], static_cast<std::streamsize>(max_bytes));
    out.resize(static_cast<size_t>(ifs.gcount()));
    return out;
}

} // namespace

int main(int argc, char** argv) {
    sd_gpu::Ds41EngineOptions opts;
    opts.tieq_pack_dir  = "";
    opts.tieq_cache_gib = 96.0;
    opts.engram_mode    = sd_gpu::EngramMode::kTable;
    std::string out_path = "./ds41_tieq1_calib40.bin";
    int per_dom_train = 96; // 4 domains x 96 = 384 train tokens
    int per_dom_val   = 32; // 4 domains x 32 = 128 strictly held-out val tokens

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            std::printf(
                "Usage: %s --gguf-dir DIR --pack-dir DIR --out FILE [--cache-gb 96.0] [--per-dom-train 96] [--per-dom-val 32]\n",
                argv[0]);
            return 0;
        } else if (std::strcmp(argv[i], "--gguf-dir") == 0 && i + 1 < argc) opts.gguf_dir = argv[++i];
        else if (std::strcmp(argv[i], "--pack-dir") == 0 && i + 1 < argc) opts.tieq_pack_dir = argv[++i];
        else if (std::strcmp(argv[i], "--cache-gb") == 0 && i + 1 < argc) opts.tieq_cache_gib = std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (std::strcmp(argv[i], "--per-dom-train") == 0 && i + 1 < argc) per_dom_train = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--per-dom-val") == 0 && i + 1 < argc) per_dom_val = std::atoi(argv[++i]);
    }
    if (opts.gguf_dir.empty() || opts.tieq_pack_dir.empty()) {
        std::fprintf(stderr, "Usage: %s --gguf-dir DIR --pack-dir DIR --out FILE [--cache-gb 96.0]\n", argv[0]);
        return 2;
    }

    sd_gpu::Ds41BpeTokenizer tok;
    if (!tok.load_from_gguf(opts.gguf_dir)) {
        std::fprintf(stderr, "Tokenizer load failed\n");
        return 1;
    }
    sd_gpu::Ds41GpuModel model;
    if (!model.init(opts)) {
        std::fprintf(stderr, "Model init failed\n");
        return 1;
    }

    const int H = model.config().n_embd;         // 5120
    const int L = model.config().n_layers;       // 40
    const int K = model.config().n_experts_used; // 6

    // 4 balanced domains: [0] EN prose, [1] Code, [2] Math/JSON, [3] JA medical/tech/history
    std::string wt = read_file_slice("/tmp/wt2_slice_125k.txt", 16000);
    std::string en_train = wt.size() >= 3000 ? wt.substr(0, 3000) :
        "The history of modern computing bridges theoretical logic, electrical engineering, and systems architecture. "
        "From early vacuum tube machines to contemporary heterogeneous unified-memory processors, memory bandwidth "
        "and cache hierarchy design have consistently shaped algorithmic progress across scientific simulation, "
        "signal processing, cryptography, and statistical machine learning.";
    std::string en_val = wt.size() >= 14000 ? wt.substr(11000, 2000) :
        "Oceanic thermohaline circulation redistributes thermal energy across hemispheres through density-driven "
        "currents governed by temperature and salinity gradients. Satellite altimetry and autonomous profiling "
        "floats provide continuous measurements of deep-water formation and mesoscale eddy transport.";

    std::string code_train = read_file_slice("include/sd_tieq_moe.cuh", 4000);
    if (code_train.empty()) {
        code_train = "template <typename T> class RingBuffer { public: bool push(const T& v) { "
                     "size_t next = (head_ + 1) & mask_; if (next == tail_) return false; "
                     "buf_[head_] = v; head_ = next; return true; } };";
    }
    std::string code_val =
        "def dijkstra(graph, start):\n"
        "    import heapq\n"
        "    dist = {start: 0}\n"
        "    pq = [(0, start)]\n"
        "    while pq:\n"
        "        d, u = heapq.heappop(pq)\n"
        "        if d > dist.get(u, float(\"inf\")): continue\n"
        "        for v, w in graph.get(u, []):\n"
        "            nd = d + w\n"
        "            if nd < dist.get(v, float(\"inf\")):\n"
        "                dist[v] = nd\n"
        "                heapq.heappush(pq, (nd, v))\n"
        "    return dist\n";

    std::string math_train =
        "Theorem: There are infinitely many prime numbers. Proof by contradiction: assume there are finitely "
        "many primes p_1, p_2, ..., p_k. Define N = p_1 * p_2 * ... * p_k + 1. Since N > 1, N must have a "
        "prime divisor q. If q were among {p_1, ..., p_k}, then q would divide both N and the product, hence "
        "q divides 1, contradiction. By Cauchy-Schwarz, (sum a_i b_i)^2 <= (sum a_i^2)(sum b_i^2).\n"
        "{\"algorithms\":[{\"name\":\"Quicksort\",\"avg\":\"O(n log n)\",\"worst\":\"O(n^2)\",\"stable\":false},"
        "{\"name\":\"Mergesort\",\"avg\":\"O(n log n)\",\"worst\":\"O(n log n)\",\"stable\":true}]}";
    std::string math_val =
        "Let A be a real symmetric n x n matrix. By the spectral theorem, A = Q Lambda Q^T where Q is orthogonal "
        "and Lambda = diag(lambda_1, ..., lambda_n). The arithmetic-geometric mean inequality implies that the "
        "spectral flatness measure SFM = (prod lambda_i)^(1/n) / ((1/n) sum lambda_i) lies in (0, 1], with "
        "equality if and only if all eigenvalues are equal. {\"status\":\"verified\",\"eps\":1e-6,\"rank\":64}";

    std::string ja_train =
        "量子誤り訂正において表面符号は二次元正方格子上にデータ量子ビットと補助量子ビットを交互に配置し、"
        "隣接する四つのデータ量子ビットに対するX型およびZ型のスタビライザ測定を周期的に繰り返すことで"
        "シンドロームを抽出する。最小重み完全マッチング（MWPM）デコーダを用いることで、閾値約1%の"
        "高い誤り耐性を実現しながら、近接相互作用のみで論理量子ビットを保護できる。\n"
        "慢性心不全患者の在宅訪問診療では、体重増加、下腿浮腫、労作時呼吸困難、起座呼吸、夜間発作性呼吸困難、"
        "頚静脈怒張、湿性ラ音の有無を継続的に評価する。利尿薬の調整や塩分・水分制限の遵守状況、"
        "アドヒアランス、感染や不整脈といった増悪因子の早期発見が再入院予防の鍵となる。";
    std::string ja_val =
        "糖尿病性ケトアシドーシス（DKA）の初期対応では、生理食塩水による迅速な細胞外液補充を最優先とし、"
        "血清カリウム値が3.3 mEq/L未満でないことを確認した上で持続静注インスリンを開始する。"
        "アニオンギャップの閉鎖と血中ケトン体の低下を指標に治療効果を追跡する。"
        "また、高速フーリエ変換（FFT）とWalsh-Hadamard変換（FWHT）はどちらもO(N log N)のバタフライ演算で"
        "実装でき、量子化前の外れ値分散を回転空間で均一化する前処理として極めて有効である。";

    std::vector<std::pair<std::string, uint8_t>> docs = {
        {en_train,   0}, {code_train, 0}, {math_train, 0}, {ja_train, 0},
        {en_val,     1}, {code_val,   1}, {math_val,   1}, {ja_val,   1},
    };

    // Store layer-major: x_f16[L][N_max][H], top6[L][N_max][K]
    std::vector<std::vector<uint16_t>> layer_x(L);
    std::vector<std::vector<int16_t>>  layer_top(L);
    std::vector<uint8_t> splits;

    std::vector<float>   tmp_f32;
    std::vector<int32_t> tmp_top;
    const auto t0 = std::chrono::steady_clock::now();

    for (size_t di = 0; di < docs.size(); ++di) {
        const uint8_t split_id = docs[di].second;
        const int budget = (split_id == 0) ? per_dom_train : per_dom_val;
        std::vector<int32_t> ids = tok.encode(docs[di].first, true);
        if (static_cast<int>(ids.size()) > budget) ids.resize(static_cast<size_t>(budget));
        const int n_doc = static_cast<int>(ids.size());
        std::printf("[CALIB] doc %zu (split=%d) tokens=%d\n", di, int(split_id), n_doc);
        std::fflush(stdout);

        model.reset_sequence();
        const int chunk_sz = 64;
        for (int off = 0; off < n_doc; off += chunk_sz) {
            const int M = std::min(chunk_sz, n_doc - off);
            std::vector<int32_t> sub(ids.begin() + off, ids.begin() + off + M);
            const size_t base_tok = splits.size();
            splits.resize(base_tok + static_cast<size_t>(M), split_id);
            for (int il = 0; il < L; ++il) {
                layer_x[il].resize((base_tok + static_cast<size_t>(M)) * static_cast<size_t>(H), 0);
                layer_top[il].resize((base_tok + static_cast<size_t>(M)) * static_cast<size_t>(K), 0);
            }

            model.set_layer_trace_hooks(
                [&](int il, int m_cur, const float* d_f32, cudaStream_t st) {
                    tmp_f32.resize(static_cast<size_t>(m_cur) * static_cast<size_t>(H));
                    cudaStreamSynchronize(st);
                    cudaMemcpy(tmp_f32.data(), d_f32, tmp_f32.size() * sizeof(float), cudaMemcpyDeviceToHost);
                    for (int m = 0; m < m_cur; ++m) {
                        uint16_t* dst = &layer_x[il][(base_tok + static_cast<size_t>(m)) * static_cast<size_t>(H)];
                        const float* src = &tmp_f32[static_cast<size_t>(m) * static_cast<size_t>(H)];
                        for (int j = 0; j < H; ++j) {
                            __half hv = __float2half(src[j]);
                            std::memcpy(&dst[j], &hv, sizeof(uint16_t));
                        }
                    }
                },
                [&](int il, int m_cur, const int32_t* d_top, cudaStream_t st) {
                    tmp_top.resize(static_cast<size_t>(m_cur) * static_cast<size_t>(K));
                    cudaStreamSynchronize(st);
                    cudaMemcpy(tmp_top.data(), d_top, tmp_top.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
                    for (int m = 0; m < m_cur; ++m) {
                        int16_t* dst = &layer_top[il][(base_tok + static_cast<size_t>(m)) * static_cast<size_t>(K)];
                        for (int ki = 0; ki < K; ++ki) {
                            dst[ki] = static_cast<int16_t>(tmp_top[static_cast<size_t>(m) * static_cast<size_t>(K) + ki]);
                        }
                    }
                });

            if (!model.forward_tokens(sub, off, false, nullptr)) {
                std::fprintf(stderr, "forward_tokens failed at doc=%zu off=%d\n", di, off);
                return 1;
            }
        }
    }

    const int32_t N = static_cast<int32_t>(splits.size());
    int n_tr = 0, n_va = 0;
    for (uint8_t s : splits) { if (s == 0) ++n_tr; else ++n_va; }

    FILE* fp = std::fopen(out_path.c_str(), "wb");
    if (!fp) { std::perror("fopen out"); return 1; }
    int32_t hdr[4] = {L, N, H, K};
    std::fwrite(hdr, sizeof(int32_t), 4, fp);
    std::fwrite(splits.data(), 1, static_cast<size_t>(N), fp);
    for (int il = 0; il < L; ++il) {
        std::fwrite(layer_x[il].data(), sizeof(uint16_t), static_cast<size_t>(N) * static_cast<size_t>(H), fp);
        std::fwrite(layer_top[il].data(), sizeof(int16_t), static_cast<size_t>(N) * static_cast<size_t>(K), fp);
    }
    std::fclose(fp);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[CALIB DONE] N=%d (train=%d, val=%d) L=%d H=%d K=%d -> %s (%.1fs)\n",
                N, n_tr, n_va, L, H, K, out_path.c_str(), sec);
    return 0;
}
