// SPDX-License-Identifier: MIT
// ============================================================================
// KISN KTR3 ハードウェア帯域優先制御 (LLAMA_TRELLIS_BUS_PRIO=1) Gate-1 検証テスト
//
// このファイルの責務 (Responsibility):
//   1. CUDA ハードウェア優先度ストリーム分離 (`p1_prefetch_stream` == least_priority) 検証。
//   2. P0 実ミス発生中の P1 即時プリエンプション (0 B 転送・即棄却) 検証。
//   3. 旧トークン世代 (`step_gen`)・実行済み層 (`target_layer <= current_exec_layer`) 棄却検証。
//   4. 全 LRU スロットがウォーム (`refbit==1`) 時の P1 非汚染譲歩 (`stat_p1_skipped_full`) 検証。
//   5. 実 2 層 KTR3 バイナリに対する Hybrid LRU 実行で、`BUS_PRIO=1`（L0->L1 コールド遷移
//      P1 先読みヒット＋P0 ピンポン同期レス）が `BUS_PRIO=0` とビット完全一致 (max_abs_diff == 0)
//      することを確認する。
//
// ここでは扱わないこと (Out of Scope):
//   - 全 40 層スループット評価 (Gate-1 全合格後に GB10 実機ベンチで行う)。
// ============================================================================

#include "../runtime/kisn_trellis_v3_runtime.cuh"

#include <sys/stat.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kTestHiddenDim = 512;      // [elements] テスト専用小型隠れ次元 (FWHT-512)
constexpr int kTestFfnDim = 512;         // [elements] テスト専用 FFN 次元 (2 blocks x 256)
constexpr int kTestNumBlocks = 2;        // [blocks]
constexpr int kTestNumExperts = 16;      // [experts/layer] LRU 12 スロットより多くし未ピン留め強制
constexpr int kTestTopK = 2;             // [experts/token]
constexpr int kTestNumLayers = 2;        // [layers]
constexpr float kTestSwiGluLimit = 7.0f;

#define TEST_CHECK(cond, msg)                                                           \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::fprintf(stderr, "[GATE-1 BUS-PRIO] FAIL: %s (line %d)\n", msg, __LINE__); \
            std::exit(1);                                                               \
        }                                                                               \
    } while (0)

size_t align128(size_t x) { return (x + 127u) & ~static_cast<size_t>(127u); }

void build_tiny_ktr3_expert(
    int D,
    int M,
    uint8_t mode,
    std::mt19937_64& rng,
    std::vector<uint8_t>& out_bytes) {
    const int n_blocks = M / kisn_trellis::kBlockNeurons;
    const auto lay_gu_b = kisn_trellis::make_matrix_layout(kisn_trellis::kBlockNeurons, D, mode);
    const auto lay_dn_b = kisn_trellis::make_matrix_layout(D, kisn_trellis::kBlockNeurons, mode);

    kisn_trellis::Ktr3ExpertHeader hdr{};
    hdr.n_blocks = static_cast<uint32_t>(n_blocks);
    hdr.active_block_mask_static = (1u << n_blocks) - 1u;
    for (int b = 0; b < kisn_trellis::kMaxBlocksPerExpert; ++b) {
        hdr.w1_off[b] = kisn_trellis::kKtr3PrunedOffset;
        hdr.w3_off[b] = kisn_trellis::kKtr3PrunedOffset;
        hdr.w2_off[b] = kisn_trellis::kKtr3PrunedOffset;
    }

    size_t cur = kisn_trellis::kKtr3ExpertHeaderBytes;
    for (int b = 0; b < n_blocks; ++b) {
        hdr.block_modes[b] = mode;
        hdr.w1_off[b] = static_cast<uint32_t>(cur); cur += lay_gu_b.total_bytes;
        hdr.w3_off[b] = static_cast<uint32_t>(cur); cur += lay_gu_b.total_bytes;
        hdr.w2_off[b] = static_cast<uint32_t>(cur); cur += lay_dn_b.total_bytes;
    }
    const size_t total_sz = align128(cur);
    out_bytes.assign(total_sz, 0u);
    std::memcpy(out_bytes.data(), &hdr, sizeof(hdr));

    std::uniform_real_distribution<float> sc_dist(0.05f, 0.25f);
    std::uniform_int_distribution<uint32_t> wd_dist(0u, 0xFFFFFFFFu);

    auto fill_mat = [&](size_t off, const auto& lay) {
        const size_t n_scales = static_cast<size_t>(lay.n_row_strips) * static_cast<size_t>(lay.n_col_warps) *
                                static_cast<size_t>(kisn_trellis::kWarpSize);
        __half* sc = reinterpret_cast<__half*>(out_bytes.data() + off);
        for (size_t i = 0; i < n_scales; ++i) sc[i] = __float2half(sc_dist(rng));
        const size_t n_words = static_cast<size_t>(lay.n_row_strips) * static_cast<size_t>(lay.n_col_warps) *
                               static_cast<size_t>(lay.words_per_strip) * static_cast<size_t>(kisn_trellis::kWarpSize);
        uint32_t* wd = reinterpret_cast<uint32_t*>(out_bytes.data() + off + lay.words_offset);
        for (size_t i = 0; i < n_words; ++i) wd[i] = wd_dist(rng);
    };
    for (int b = 0; b < n_blocks; ++b) {
        fill_mat(hdr.w1_off[b], lay_gu_b);
        fill_mat(hdr.w3_off[b], lay_gu_b);
        fill_mat(hdr.w2_off[b], lay_dn_b);
    }
}

void write_test_ktr3_dir(const std::string& dir_path, std::mt19937_64& rng) {
    ::mkdir(dir_path.c_str(), 0755);
    for (int il = 0; il < kTestNumLayers; ++il) {
        kisn_trellis_rt::TrellisLayerFileHeaderV3 fhdr{};
        fhdr.magic = kisn_trellis_rt::kTrellisFileMagicV3;
        fhdr.version = kisn_trellis_rt::kTrellisFileVersionV3;
        fhdr.layer_idx = il;
        fhdr.n_experts = kTestNumExperts;
        fhdr.hidden_dim = kTestHiddenDim;
        fhdr.ffn_dim = kTestFfnDim;
        fhdr.block_neurons = kisn_trellis::kBlockNeurons;
        fhdr.n_blocks = kTestNumBlocks;
        fhdr.fwht_in_size = kTestHiddenDim;
        fhdr.fwht_mid_size = kisn_trellis::kBlockNeurons;

        std::vector<std::vector<uint8_t>> payloads(kTestNumExperts);
        uint64_t off = kisn_trellis_rt::kTrellisHeaderBytesV3;
        for (int e = 0; e < kTestNumExperts; ++e) {
            fhdr.expert_pin_flag[e] = static_cast<uint8_t>(255 - e * 15);
            for (int b = 0; b < kTestNumBlocks; ++b) fhdr.block_modes[e][b] = kisn_trellis::kMode2p00Bit;
            build_tiny_ktr3_expert(kTestHiddenDim, kTestFfnDim, kisn_trellis::kMode2p00Bit, rng, payloads[e]);
            fhdr.expert_offsets[e] = off;
            off += payloads[e].size();
        }
        fhdr.expert_offsets[kTestNumExperts] = off;

        std::string fpath = dir_path + "/trellis-L0" + std::to_string(il) + ".bin";
        FILE* fp = std::fopen(fpath.c_str(), "wb");
        TEST_CHECK(fp != nullptr, "fopen test ktr3 bin");
        std::vector<uint8_t> hdr_pad(kisn_trellis_rt::kTrellisHeaderBytesV3, 0u);
        std::memcpy(hdr_pad.data(), &fhdr, sizeof(fhdr));
        TEST_CHECK(std::fwrite(hdr_pad.data(), 1, hdr_pad.size(), fp) == hdr_pad.size(), "write hdr");
        for (int e = 0; e < kTestNumExperts; ++e) {
            TEST_CHECK(std::fwrite(payloads[e].data(), 1, payloads[e].size(), fp) == payloads[e].size(), "write exp");
        }
        std::fclose(fp);
    }
}

}  // namespace

int main() {
    const std::string test_dir = "/tmp/ktr3_gate1_bus_prio_test";
    std::mt19937_64 rng(2026121799ULL);
    write_test_ktr3_dir(test_dir, rng);

    // 強制ハイブリッド LRU 構成 (予算を意図的に小さくし全 16 エキスパートを未ピン留め・LRU 12 スロットとする)
    ::setenv("LLAMA_UNIT_GPU_TRELLIS_DIR", test_dir.c_str(), 1);
    ::setenv("LLAMA_TRELLIS_CACHE_GB", "0.001", 1);
    ::setenv("LLAMA_TRELLIS_NUM_LAYERS", "2", 1);
    ::setenv("LLAMA_TRELLIS_AUTOMATON", "0", 1);
    ::setenv("LLAMA_TRELLIS_BUS_PRIO", "1", 1);
    ::setenv("LLAMA_TRELLIS_BUS_P1_MIN_HITS", "2", 1);

    TEST_CHECK(kisn_trellis_rt::is_enabled(), "runtime enabled");
    auto& gst = kisn_trellis_rt::state();

    cudaStream_t main_st = nullptr;
    int least_p = 0, greatest_p = 0;
    KTR_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least_p, &greatest_p));
    KTR_CUDA_CHECK(cudaStreamCreateWithPriority(&main_st, cudaStreamNonBlocking, greatest_p));

    // 入力バッファ確保
    std::vector<float> h_x(kTestHiddenDim);
    std::normal_distribution<float> x_dist(0.0f, 1.0f);
    for (int i = 0; i < kTestHiddenDim; ++i) h_x[i] = x_dist(rng);
    float *d_x = nullptr, *d_out_ref = nullptr, *d_out_bp = nullptr;
    int32_t* d_ids = nullptr;
    KTR_CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(kTestHiddenDim) * sizeof(float)));
    KTR_CUDA_CHECK(cudaMalloc(&d_out_ref, static_cast<size_t>(kTestTopK) * kTestHiddenDim * sizeof(float)));
    KTR_CUDA_CHECK(cudaMalloc(&d_out_bp, static_cast<size_t>(kTestTopK) * kTestHiddenDim * sizeof(float)));
    KTR_CUDA_CHECK(cudaMalloc(&d_ids, static_cast<size_t>(kTestTopK) * sizeof(int32_t)));
    KTR_CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), static_cast<size_t>(kTestHiddenDim) * sizeof(float), cudaMemcpyHostToDevice));

    // 初回ロード (2 層とも hybrid LRU であることを確認)
    const int32_t ids_l0[kTestTopK] = {12, 13};
    const int32_t ids_l1[kTestTopK] = {14, 15};
    KTR_CUDA_CHECK(cudaMemcpy(d_ids, ids_l0, sizeof(ids_l0), cudaMemcpyHostToDevice));
    kisn_trellis_rt::launch_layer(0, 0, d_x, d_ids, d_out_bp, 1, kTestTopK, kTestSwiGluLimit, main_st);
    KTR_CUDA_CHECK(cudaMemcpy(d_ids, ids_l1, sizeof(ids_l1), cudaMemcpyHostToDevice));
    kisn_trellis_rt::launch_layer(0, 1, d_x, d_ids, d_out_bp, 1, kTestTopK, kTestSwiGluLimit, main_st);
    KTR_CUDA_CHECK(cudaStreamSynchronize(main_st));

    TEST_CHECK(!gst.layers[0].full_resident && !gst.layers[1].full_resident, "hybrid LRU forced on both layers");

    // 検査 1: CUDA ハードウェア優先度ストリーム分離
    int p1_stream_prio = -999;
    KTR_CUDA_CHECK(cudaStreamGetPriority(gst.devs[0].p1_prefetch_stream, &p1_stream_prio));
    TEST_CHECK(p1_stream_prio == least_p, "p1_prefetch_stream must run at least hardware priority");
    std::printf("[GATE-1 BUS-1] CUDA Stream Priority (main=%d <= p1_low=%d): PASS\n", greatest_p, p1_stream_prio);

    // 検査 2: P0 アクティブ中の即時プリエンプション (0 B 転送・即棄却)
    kisn_trellis_rt::drain_p1_worker_for_test();
    const uint64_t pre0 = gst.stat_p1_preempted.load();
    const uint64_t iss0 = gst.stat_p1_issued.load();
    gst.bus_current_exec_layer.store(0, std::memory_order_release);
    const uint64_t gen_now = gst.bus_active_step_gen.load(std::memory_order_acquire);
    {
        kisn_trellis_rt::ScopedP0BusGuard hold_p0(gst.bus_p0_active_count, true);
        kisn_trellis_rt::enqueue_p1_prefetch_hint(0, 1, 8, gen_now);
    }
    kisn_trellis_rt::drain_p1_worker_for_test();
    TEST_CHECK(gst.stat_p1_preempted.load() == pre0 + 1u && gst.stat_p1_issued.load() == iss0,
               "P1 must preempt immediately with 0 issued while P0 active");
    std::printf("[GATE-1 BUS-2] P0 Active Preemption (preempted=+1, issued=+0): PASS\n");

    // 検査 3: 旧トークン世代 (step_gen) & 層遅れ (target_layer <= current_exec_layer) 即棄却
    const uint64_t stale0 = gst.stat_p1_stale.load();
    kisn_trellis_rt::enqueue_p1_prefetch_hint(0, 1, 8, gen_now - 1u);  // 旧世代
    gst.bus_current_exec_layer.store(1, std::memory_order_release);
    kisn_trellis_rt::enqueue_p1_prefetch_hint(0, 1, 9, gen_now);       // 層遅れ (target=1 <= exec=1)
    kisn_trellis_rt::drain_p1_worker_for_test();
    TEST_CHECK(gst.stat_p1_stale.load() >= stale0 + 2u && gst.stat_p1_issued.load() == iss0,
               "Stale step_gen and late target_layer must be rejected");
    std::printf("[GATE-1 BUS-3] Stale-Generation & Late-Layer Rejection (stale=+2, issued=+0): PASS\n");

    // 検査 4: 全 LRU スロットが refbit==1 (ウォーム満杯) のとき P1 は絶対に追い出さず譲歩
    {
        std::lock_guard<std::mutex> lk(gst.layers[1].slot_mu);
        std::fill(gst.layers[1].slot_refbit.begin(), gst.layers[1].slot_refbit.end(), 1u);
    }
    const uint64_t full0 = gst.stat_p1_skipped_full.load();
    gst.bus_current_exec_layer.store(0, std::memory_order_release);
    kisn_trellis_rt::enqueue_p1_prefetch_hint(0, 1, 10, gen_now);
    kisn_trellis_rt::drain_p1_worker_for_test();
    TEST_CHECK(gst.stat_p1_skipped_full.load() == full0 + 1u && gst.stat_p1_issued.load() == iss0,
               "P1 must yield when all LRU slots are warm (refbit==1)");
    std::printf("[GATE-1 BUS-4] LRU Warm Non-Pollution Yield (skipped_full=+1, issued=+0): PASS\n");

    // 検査 5: 層間コールド遷移 (L0:{12,13} -> L1:{14,15}) 学習 + P1 実先読みヒット + BUS_PRIO=0 との完全ビット一致
    // 遷移カウントを min_hits=2 以上へ育てた後、L1 の 14/15 を明示退避 (refbit=0 空きスロット用意) して P1 ヒットを起こす。
    for (int step = 0; step < 3; ++step) {
        KTR_CUDA_CHECK(cudaMemcpy(d_ids, ids_l0, sizeof(ids_l0), cudaMemcpyHostToDevice));
        kisn_trellis_rt::launch_layer(0, 0, d_x, d_ids, d_out_bp, 1, kTestTopK, kTestSwiGluLimit, main_st);
        KTR_CUDA_CHECK(cudaMemcpy(d_ids, ids_l1, sizeof(ids_l1), cudaMemcpyHostToDevice));
        kisn_trellis_rt::launch_layer(0, 1, d_x, d_ids, d_out_bp, 1, kTestTopK, kTestSwiGluLimit, main_st);
    }
    KTR_CUDA_CHECK(cudaStreamSynchronize(main_st));
    kisn_trellis_rt::drain_p1_worker_for_test();

    // L1 の LRU をクリア (refbit=0) して未常駐状態に戻し、L0 実行後の隙間ウィンドウで P1 が L1 を実先読みすることを確認
    {
        std::lock_guard<std::mutex> lk(gst.layers[1].slot_mu);
        std::fill(gst.layers[1].slot_of_expert.begin(), gst.layers[1].slot_of_expert.end(), -1);
        std::fill(gst.layers[1].expert_of_slot.begin(), gst.layers[1].expert_of_slot.end(), -1);
        std::fill(gst.layers[1].slot_refbit.begin(), gst.layers[1].slot_refbit.end(), 0u);
        std::fill(gst.layers[1].slot_p1_ready_pending.begin(), gst.layers[1].slot_p1_ready_pending.end(), 0u);
    }
    const uint64_t iss_before = gst.stat_p1_issued.load();
    const uint64_t hit_before = gst.stat_p1_hits.load();
    KTR_CUDA_CHECK(cudaMemcpy(d_ids, ids_l0, sizeof(ids_l0), cudaMemcpyHostToDevice));
    kisn_trellis_rt::launch_layer(0, 0, d_x, d_ids, d_out_bp, 1, kTestTopK, kTestSwiGluLimit, main_st);
    // 隙間ウィンドウ (Attention 相当) の間に P1 先読み完了を待つ
    kisn_trellis_rt::drain_p1_worker_for_test();
    TEST_CHECK(gst.stat_p1_issued.load() > iss_before, "P1 must issue prefetch for learned L0->L1 cold transition");

    // 続けて L1 を BUS_PRIO=1 で実行 -> P1 ヒット & cudaStreamWaitEvent で消費
    KTR_CUDA_CHECK(cudaMemcpy(d_ids, ids_l1, sizeof(ids_l1), cudaMemcpyHostToDevice));
    kisn_trellis_rt::launch_layer(0, 1, d_x, d_ids, d_out_bp, 1, kTestTopK, kTestSwiGluLimit, main_st);
    KTR_CUDA_CHECK(cudaStreamSynchronize(main_st));
    TEST_CHECK(gst.stat_p1_hits.load() > hit_before, "P0 must hit P1-prefetched slot via cudaStreamWaitEvent");

    std::vector<float> h_out_bp(static_cast<size_t>(kTestTopK) * kTestHiddenDim);
    KTR_CUDA_CHECK(cudaMemcpy(h_out_bp.data(), d_out_bp, h_out_bp.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // BUS_PRIO=0 (従来同期パス) で同一 L1 を実行し、全要素ビット完全一致を検証
    gst.bus_prio_enabled = false;
    {
        std::lock_guard<std::mutex> lk(gst.layers[1].slot_mu);
        std::fill(gst.layers[1].slot_of_expert.begin(), gst.layers[1].slot_of_expert.end(), -1);
        std::fill(gst.layers[1].expert_of_slot.begin(), gst.layers[1].expert_of_slot.end(), -1);
        std::fill(gst.layers[1].slot_refbit.begin(), gst.layers[1].slot_refbit.end(), 0u);
    }
    kisn_trellis_rt::launch_layer(0, 1, d_x, d_ids, d_out_ref, 1, kTestTopK, kTestSwiGluLimit, main_st);
    KTR_CUDA_CHECK(cudaStreamSynchronize(main_st));

    std::vector<float> h_out_ref(static_cast<size_t>(kTestTopK) * kTestHiddenDim);
    KTR_CUDA_CHECK(cudaMemcpy(h_out_ref.data(), d_out_ref, h_out_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));

    float max_abs_diff = 0.0f;
    for (size_t i = 0; i < h_out_ref.size(); ++i) {
        max_abs_diff = std::max(max_abs_diff, std::fabs(h_out_ref[i] - h_out_bp[i]));
    }
    TEST_CHECK(max_abs_diff == 0.0f, "BUS_PRIO=1 output must match BUS_PRIO=0 bitwise identically");
    std::printf("[GATE-1 BUS-5] Online L0->L1 P1 Prefetch Hit (iss=%llu, hit=%llu) + Exact Bitwise Parity (max_diff=%.1e): PASS\n",
                static_cast<unsigned long long>(gst.stat_p1_issued.load()),
                static_cast<unsigned long long>(gst.stat_p1_hits.load()),
                max_abs_diff);

    cudaFree(d_x); cudaFree(d_out_ref); cudaFree(d_out_bp); cudaFree(d_ids);
    cudaStreamDestroy(main_st);
    std::printf("ALL HARDWARE BUS-PRIORITY GATE-1 CHECKS PASSED!\n");
    return 0;
}
