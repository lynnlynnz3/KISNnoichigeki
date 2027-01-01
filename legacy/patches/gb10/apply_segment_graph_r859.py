"""R859（GB10）：R843 の区間 CUDA Graph キャッシュ（単一スロット）を、
トークン数 T や形状ごとに複数スロットを同時保持できるマルチスロット LRU 構成へ拡張するパッチ。

責務：
  - src-r845 等（R843 適用済み）の `ggml/src/ggml-cuda/ggml-cuda.cu` 内にある
    `R843` 区間 CUDA Graph ヘルパーを R859 マルチスロット版へ安全に置き換える。
  - 環境変数 `GGML_CUDA_GRAPH_SEGMENTS_SLOTS`（既定 1 = R843 互換、推奨 8 = 投機デコード向け）
    で 1 `(device, graph_key)` あたりの保持スロット数を opt-in で増やせるようにする。
  - 投機検証で `T=1 / 2 / 3 / 4 / 5` が交互に現れても他スロットのキャプチャ済み CUDA Graph
    を破棄せずリプレイし、再キャプチャと eager フォールバックを事実上 0 にする。
  - `GGML_CUDA_GRAPH_SEGMENTS_DEBUG=1` で初回不一致ノードの詳細を標準エラーへ出力できる。

扱わないこと：
  - `GGML_OP_UNIT_MOE` 内部のカーネル処理（`unit_gpu_r859.cu` が担当）。
  - `GGML_CUDA_GRAPH_SEGMENTS` 未指定時の既存 CUDA Graph 挙動の変更。

使い方: python3 apply_segment_graph_r859.py SRC_DIR
"""
import sys
from pathlib import Path

MARK = ".r859-seg-graph-multislot-patched"

# R843 パッチ開始〜終了までのアンカー（src-r845 の ggml-cuda.cu に完全一致）
ANCHOR_START = "// ============================================================================\n// R843: GGML_OP_UNIT_MOE 間の区間 CUDA Graph キャプチャ＆リプレイ（opt-in）"
ANCHOR_END = "} // namespace\n#endif // USE_CUDA_GRAPH"

R859_HELPER = r"""// ============================================================================
// R859 (extends R843): マルチスロット区間 CUDA Graph キャプチャ＆リプレイ（opt-in）
// 目的：
//   R843 では (device, graph_key) あたり 1 スロットしか保持しなかったため、
//   投機的デコーディング（DSpark / MTP 等）で T=3（検証）と T=1/2（単発・部分採用）が
//   交互に現れるたびに全セグメント（最大 83 グラフ）が破棄・再キャプチャされていた（R849a で 1,632 回）。
//   R859 では (device, graph_key) ごとに最大 kSegGraphMaxSlotsPerKey スロットの LRU バンクを持ち、
//   全計算ノードの形状・ポインタ・op_params から計算した 64bit 構造署名（sig）でスロットを分離する。
// 安全性と所有権：
//   - 各スロットは独自の cudaGraphExec_t 配列を所有し、LRU 追い出しまたは再キャプチャ時のみ破棄する。
//   - リプレイ前には必ず uid 一致かつ sig 一致、または全 node_props の完全バイト一致を検証する。
//     1 バイトでも異なれば古いポインタでリプレイせず、通常非グラフ実行へ安全フォールバックする。
//   - GGML_CUDA_GRAPH_SEGMENTS_SLOTS 未指定時の既定値は 1（R843 と完全互換）。
// ============================================================================
namespace {

constexpr size_t    kSegGraphMaxBanks            = 16;
constexpr size_t    kSegGraphDefaultSlotsPerBank = 1;
constexpr size_t    kSegGraphMaxSlotsPerBank     = 16;
constexpr long long kSegGraphReportInterval      = 200;
constexpr uint64_t  kSegGraphFnvOffset           = 14695981039346656037ull;
constexpr uint64_t  kSegGraphFnvPrime            = 1099511628211ull;

struct ggml_cuda_seg_item {
    int             begin       = 0;
    int             end         = 0;
    bool            is_unit_moe = false;
    cudaGraphExec_t exec        = nullptr;
};

struct ggml_cuda_seg_cache_entry {
    uint64_t                                      uid             = 0;
    uint64_t                                      sig             = 0;
    uint64_t                                      last_used_tick  = 0;
    bool                                          occupied        = false;
    bool                                          warmup_complete = false;
    std::vector<ggml_cuda_graph::node_properties> node_props;
    std::vector<ggml_cuda_seg_item>               segs;

    void destroy_segs() {
        for (auto & seg : segs) {
            if (seg.exec != nullptr) {
                CUDA_CHECK(cudaGraphExecDestroy(seg.exec));
                seg.exec = nullptr;
            }
        }
        segs.clear();
    }
};

struct ggml_cuda_seg_bank {
    std::vector<ggml_cuda_seg_cache_entry> slots;

    void destroy_all() {
        for (auto & slot : slots) {
            slot.destroy_segs();
        }
        slots.clear();
    }
};

struct ggml_cuda_seg_manager {
    std::unordered_map<uint64_t, ggml_cuda_seg_bank> banks;
    std::vector<uint64_t> order;
    uint64_t  tick     = 0;
    long long replays  = 0;
    long long captures = 0;
    long long direct   = 0;
    long long evicts   = 0;

    ggml_cuda_seg_bank & get_bank(int device, const void * graph_key) {
        const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(device)) << 48) ^
                             reinterpret_cast<uintptr_t>(graph_key);
        auto it = banks.find(key);
        if (it != banks.end()) {
            return it->second;
        }
        if (order.size() >= kSegGraphMaxBanks) {
            const uint64_t oldest = order.front();
            order.erase(order.begin());
            auto oit = banks.find(oldest);
            if (oit != banks.end()) {
                oit->second.destroy_all();
                banks.erase(oit);
            }
        }
        order.push_back(key);
        return banks[key];
    }
};

ggml_cuda_seg_manager & ggml_cuda_seg_mgr() {
    static ggml_cuda_seg_manager * mgr = new ggml_cuda_seg_manager();
    return *mgr;
}

bool ggml_cuda_seg_graph_enabled() {
    static const bool enabled = (getenv("GGML_CUDA_GRAPH_SEGMENTS") != nullptr &&
                                 atoi(getenv("GGML_CUDA_GRAPH_SEGMENTS")) != 0);
    return enabled;
}

size_t ggml_cuda_seg_slots_per_bank() {
    static const size_t slots = []() -> size_t {
        const char * env = getenv("GGML_CUDA_GRAPH_SEGMENTS_SLOTS");
        if (env == nullptr || env[0] == '\0') {
            return kSegGraphDefaultSlotsPerBank;
        }
        const int parsed = atoi(env);
        if (parsed < 1) {
            return kSegGraphDefaultSlotsPerBank;
        }
        if (static_cast<size_t>(parsed) > kSegGraphMaxSlotsPerBank) {
            return kSegGraphMaxSlotsPerBank;
        }
        return static_cast<size_t>(parsed);
    }();
    return slots;
}

bool ggml_cuda_seg_debug_enabled() {
    static const bool debug = (getenv("GGML_CUDA_GRAPH_SEGMENTS_DEBUG") != nullptr &&
                               atoi(getenv("GGML_CUDA_GRAPH_SEGMENTS_DEBUG")) != 0);
    return debug;
}

// UNIT_MOE を 1 個以上含み、かつそれ以外の全ノードが CUDA Graph 互換かを検査する。
bool ggml_cuda_seg_graph_compatible(ggml_cgraph * cgraph) {
    bool has_unit_moe = false;
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (cc < GGML_CUDA_CC_VOLTA) {
        return false;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * node = cgraph->nodes[i];
        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }
        if (node->op == GGML_OP_UNIT_MOE) {
            has_unit_moe = true;
            continue;
        }
        if (node->op == GGML_OP_MUL_MAT_ID && ggml_cuda_mul_mat_id_needs_sync(node, cc)) {
            return false;
        }
    }
    return has_unit_moe;
}

// グラフ全体の構造署名（FNV-1a 64bit）を計算する。
// 同じ T・同じバッファ配置のグラフは同一 sig になり、異なる T のグラフは別スロットへ分離される。
uint64_t ggml_cuda_seg_compute_sig(const ggml_cgraph * cgraph) {
    uint64_t h = kSegGraphFnvOffset;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= kSegGraphFnvPrime;
    };
    mix(static_cast<uint64_t>(cgraph->n_nodes));
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * nd = cgraph->nodes[i];
        mix(static_cast<uint64_t>(nd->op));
        mix(static_cast<uint64_t>(nd->type));
        mix(reinterpret_cast<uintptr_t>(nd->data));
        mix(static_cast<uint64_t>(nd->ne[0]));
        mix(static_cast<uint64_t>(nd->ne[1]));
        mix(static_cast<uint64_t>(nd->ne[2]));
        mix(static_cast<uint64_t>(nd->ne[3]));
        for (int j = 0; j < 2; ++j) {
            if (nd->src[j] != nullptr) {
                mix(reinterpret_cast<uintptr_t>(nd->src[j]->data));
                mix(static_cast<uint64_t>(nd->src[j]->ne[0]));
                mix(static_cast<uint64_t>(nd->src[j]->ne[1]));
            }
        }
    }
    return h;
}

// 既存 ggml_cuda_graph_update_required と同一の基準で全ノードの完全一致を検証し、必要なら更新する。
bool ggml_cuda_seg_props_changed(ggml_cuda_seg_cache_entry & entry, ggml_cgraph * cgraph, uint64_t sig) {
    if (entry.occupied &&
        entry.sig == sig &&
        cgraph->uid != 0 &&
        cgraph->uid == entry.uid &&
        static_cast<int>(entry.node_props.size()) == cgraph->n_nodes) {
        return false;
    }
    bool changed = (!entry.occupied || entry.sig != sig);
    entry.uid = cgraph->uid;
    entry.sig = sig;
    entry.occupied = true;
    if (static_cast<int>(entry.node_props.size()) != cgraph->n_nodes) {
        changed = true;
        entry.node_props.resize(static_cast<size_t>(cgraph->n_nodes));
    }
    int first_diff_node = -1;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_graph::node_properties prop = {};
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                prop.node_src_data_ptrs[j] = cgraph->nodes[i]->src[j]->data;
                memcpy(prop.node_src_ne[j], cgraph->nodes[i]->src[j]->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], cgraph->nodes[i]->src[j]->nb, sizeof(prop.node_src_nb[j]));
            }
        }
        if (changed || memcmp(&entry.node_props[static_cast<size_t>(i)], &prop, sizeof(prop)) != 0) {
            if (!changed && first_diff_node < 0) {
                first_diff_node = i;
            }
            entry.node_props[static_cast<size_t>(i)] = prop;
            changed = true;
        }
    }
    if (changed && first_diff_node >= 0 && ggml_cuda_seg_debug_enabled()) {
        const ggml_tensor * nd = cgraph->nodes[first_diff_node];
        std::fprintf(stderr, "R859 seg-graph debug: props diff at node=%d/%d op=%s ne=(%lld,%lld,%lld) data=%p sig=%016llx\n",
                     first_diff_node, cgraph->n_nodes, ggml_op_name(nd->op),
                     (long long) nd->ne[0], (long long) nd->ne[1], (long long) nd->ne[2],
                     nd->data, (unsigned long long) sig);
    }
    return changed;
}

// バンク内から sig が一致するスロットを探す。無ければ空きスロットまたは最古 LRU スロットを確保して返す。
ggml_cuda_seg_cache_entry & ggml_cuda_seg_select_slot(ggml_cuda_seg_manager & mgr,
                                                      ggml_cuda_seg_bank & bank,
                                                      uint64_t sig) {
    const size_t max_slots = ggml_cuda_seg_slots_per_bank();
    if (bank.slots.size() < max_slots) {
        // 先に既存スロットから sig 一致を探す
        for (auto & slot : bank.slots) {
            if (slot.occupied && slot.sig == sig) {
                slot.last_used_tick = ++mgr.tick;
                return slot;
            }
        }
        bank.slots.emplace_back();
        auto & created = bank.slots.back();
        created.last_used_tick = ++mgr.tick;
        return created;
    }
    size_t lru_idx = 0;
    for (size_t i = 0; i < bank.slots.size(); ++i) {
        if (bank.slots[i].occupied && bank.slots[i].sig == sig) {
            bank.slots[i].last_used_tick = ++mgr.tick;
            return bank.slots[i];
        }
        if (!bank.slots[i].occupied) {
            bank.slots[i].last_used_tick = ++mgr.tick;
            return bank.slots[i];
        }
        if (bank.slots[i].last_used_tick < bank.slots[lru_idx].last_used_tick) {
            lru_idx = i;
        }
    }
    // 満杯時は最古スロットを追い出す（他 T の現役スロットは保護される）
    auto & victim = bank.slots[lru_idx];
    if (!victim.segs.empty()) {
        ++mgr.evicts;
    }
    victim.destroy_segs();
    victim.occupied = false;
    victim.warmup_complete = false;
    victim.last_used_tick = ++mgr.tick;
    return victim;
}

// 区間 CUDA Graph 実行を試みる。実行を完了したら true、通常パスへフォールバックすべきなら false を返す。
bool ggml_cuda_seg_graph_try_compute(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const void * graph_key) {
    if (!ggml_cuda_seg_graph_enabled()) {
        return false;
    }
    if (!cuda_ctx->stream_context().concurrent_events.empty()) {
        return false;
    }
    if (!ggml_cuda_seg_graph_compatible(cgraph)) {
        return false;
    }

    auto & mgr  = ggml_cuda_seg_mgr();
    auto & bank = mgr.get_bank(cuda_ctx->device, graph_key);
    const uint64_t sig = ggml_cuda_seg_compute_sig(cgraph);
    auto & entry = ggml_cuda_seg_select_slot(mgr, bank, sig);
    const bool changed = ggml_cuda_seg_props_changed(entry, cgraph, sig);

    if (changed) {
        // このスロットの初回観測、または同一 sig 下でのノード変化。古いセグメントを破棄して 1 回通常実行でウォームアップする
        entry.destroy_segs();
        entry.warmup_complete = false;
        ++mgr.direct;
        return false;
    }
    if (!entry.warmup_complete) {
        // 同一 sig・完全一致 node_props を 2 回観測できたのでキャプチャへ進む
        entry.warmup_complete = true;
    }

    cudaStream_t st = cuda_ctx->stream();

    // 1. 既存セグメントがあればリプレイ（CPU launch を 40-80 回の cudaGraphLaunch に圧縮）
    if (!entry.segs.empty()) {
        for (const auto & seg : entry.segs) {
            if (seg.is_unit_moe) {
                bool ok = ggml_cuda_compute_forward(*cuda_ctx, cgraph->nodes[seg.begin]);
                GGML_ASSERT(ok);
            } else if (seg.exec != nullptr) {
                CUDA_CHECK(cudaGraphLaunch(seg.exec, st));
            }
        }
        ++mgr.replays;
        if (mgr.replays % kSegGraphReportInterval == 0) {
            std::fprintf(stderr, "R859 seg-graph: replays=%lld captures=%lld direct=%lld evicts=%lld segs=%zu slots=%zu/%zu\n",
                         mgr.replays, mgr.captures, mgr.direct, mgr.evicts,
                         entry.segs.size(), bank.slots.size(), ggml_cuda_seg_slots_per_bank());
        }
        return true;
    }

    // 2. 初回キャプチャ＋実行：UNIT_MOE で区切った各非 UNIT_MOE 区間を個別にキャプチャして即実行する
    entry.destroy_segs();
    int seg_start = 0;
    auto push_non_moe_seg = [&](int a, int b) {
        if (a >= b) {
            return;
        }
        bool has_compute = false;
        for (int idx = a; idx < b; ++idx) {
            ggml_tensor * nd = cgraph->nodes[idx];
            if (!ggml_cuda_is_view_or_noop(nd) && (nd->flags & GGML_TENSOR_FLAG_COMPUTE) != 0) {
                has_compute = true;
                break;
            }
        }
        if (!has_compute) {
            return;
        }
        entry.segs.push_back({ a, b, false, nullptr });
    };

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * nd = cgraph->nodes[i];
        if (!ggml_cuda_is_view_or_noop(nd) && (nd->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && nd->op == GGML_OP_UNIT_MOE) {
            push_non_moe_seg(seg_start, i);
            entry.segs.push_back({ i, i + 1, true, nullptr });
            seg_start = i + 1;
        }
    }
    push_non_moe_seg(seg_start, cgraph->n_nodes);

    size_t n_graphs = 0;
    for (auto & seg : entry.segs) {
        if (seg.is_unit_moe) {
            bool ok = ggml_cuda_compute_forward(*cuda_ctx, cgraph->nodes[seg.begin]);
            GGML_ASSERT(ok);
            continue;
        }
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
        }
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        for (int i = seg.begin; i < seg.end; ++i) {
            ggml_tensor * node = cgraph->nodes[i];
            if (ggml_cuda_is_view_or_noop(node)) {
                continue;
            }
            if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                continue;
            }
            int nodes_to_skip = ggml_cuda_try_fuse(cuda_ctx, cgraph, i);
            if (nodes_to_skip != 0) {
                GGML_ASSERT(i + nodes_to_skip < seg.end && "R859: fusion crossed UNIT_MOE boundary");
                i += nodes_to_skip;
                continue;
            }
            bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
            if (!ok) {
                GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
            }
            GGML_ASSERT(ok);
        }
        cudaGraph_t captured = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(st, &captured));
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        }
        CUDA_CHECK(cudaGraphInstantiate(&seg.exec, captured, NULL, NULL, 0));
        CUDA_CHECK(cudaGraphDestroy(captured));
        CUDA_CHECK(cudaGraphLaunch(seg.exec, st));
        ++n_graphs;
    }

    ++mgr.captures;
    std::fprintf(stderr, "R859 seg-graph: captured %zu CUDA graphs (total segs=%zu, cgraph n_nodes=%d, uid=%zu, sig=%016llx, bank_slots=%zu/%zu)\n",
                 n_graphs, entry.segs.size(), cgraph->n_nodes, static_cast<size_t>(cgraph->uid),
                 (unsigned long long) sig, bank.slots.size(), ggml_cuda_seg_slots_per_bank());
    return true;
}

} // namespace
#endif // USE_CUDA_GRAPH"""


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {sys.argv[0]} SRC_DIR")
    src = Path(sys.argv[1])
    mark = src / MARK
    if mark.exists():
        print("already patched (R859 multi-slot seg-graph)")
        return
    target = src / "ggml/src/ggml-cuda/ggml-cuda.cu"
    text = target.read_text(encoding="utf-8")
    start_idx = text.find(ANCHOR_START)
    assert start_idx >= 0, f"R843 start anchor not found in {target}"
    end_idx = text.find(ANCHOR_END, start_idx)
    assert end_idx >= 0, f"R843 end anchor not found in {target}"
    end_idx += len(ANCHOR_END)
    updated = text[:start_idx] + R859_HELPER + text[end_idx:]
    target.write_text(updated, encoding="utf-8")
    mark.write_text("r859-seg-graph-multislot\n", encoding="utf-8")
    print(f"patched {target} (replaced R843 seg-graph with R859 multi-slot cache)")


if __name__ == "__main__":
    main()
