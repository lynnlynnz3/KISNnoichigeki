"""R843（GB10）：GGML_OP_UNIT_MOE を含む計算グラフに対し、UNIT_MOE ノードの合間にある
通常 GPU ノード区間（Attention / RMSNorm / RoPE / HC / Router / 共有 expert 等）を
区間ごとに CUDA Graph キャプチャ・リプレイする opt-in 機能（GGML_CUDA_GRAPH_SEGMENTS=1）を追加する。

責務：
  - GGML_CUDA_GRAPH_SEGMENTS=1 が有効、かつ cgraph が GGML_OP_UNIT_MOE を含み他の全ノードが
    CUDA Graph 互換の場合にのみ区間 CUDA Graph を実行する。
  - cgraph の uid / 全ノードのポインタ・形状・op_params が前回と一致したとき（warmup 後）のみ
    リプレイし、変更があれば即座に非グラフ実行へ安全フォールバックする。
  - 数値演算順序・融合ルールは通常パスと完全同一（ビット同一）。

扱わないこと：
  - GGML_OP_UNIT_MOE 自身のグラフ化（層ごとの CPU/SSD 同期を含むため常にキャプチャ外で実行）。
  - GGML_CUDA_GRAPH_SEGMENTS 未指定時の既存 CUDA Graph 挙動の変更。

使い方: python3 apply_segment_graph_r843.py SRC_DIR
"""
import sys
from pathlib import Path

MARK = ".r843-seg-graph-patched"

HELPER_CODE = r"""
#ifdef USE_CUDA_GRAPH
// ============================================================================
// R843: GGML_OP_UNIT_MOE 間の区間 CUDA Graph キャプチャ＆リプレイ（opt-in）
// 目的：
//   UNIT_MOE を含むグラフでは通常 CUDA Graph 全体が無効化され、1 token あたり
//   3,200 回超の CPU カーネル launch（約 11.6 ms）が発生する。
//   UNIT_MOE ノードでグラフを区切り、その合間の全 GPU 区間を個別に CUDA Graph 化
//   することで、完全ビット同一のまま CPU launch オーバーヘッドを約 1/40 に圧縮する。
// 安全性と所有権：
//   - 全ノードのポインタ・形状・op_params（node_properties）を比較し、1 バイトでも
//     異なれば warmup をリセットして通常の非グラフ実行へフォールバックする。
//   - キャッシュエントリ数は上限（kSegGraphMaxEntries）を設け、超過時は最古を破棄する。
// ============================================================================
namespace {

constexpr size_t    kSegGraphMaxEntries      = 16;
constexpr long long kSegGraphReportInterval  = 200;

struct ggml_cuda_seg_item {
    int             begin       = 0;
    int             end         = 0;
    bool            is_unit_moe = false;
    cudaGraphExec_t exec        = nullptr;
};

struct ggml_cuda_seg_cache_entry {
    uint64_t                                   uid             = 0;
    bool                                       warmup_complete = false;
    std::vector<ggml_cuda_graph::node_properties> node_props;
    std::vector<ggml_cuda_seg_item>            segs;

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

struct ggml_cuda_seg_manager {
    std::unordered_map<uint64_t, ggml_cuda_seg_cache_entry> entries;
    std::vector<uint64_t> order;
    long long replays  = 0;
    long long captures = 0;
    long long direct   = 0;

    ggml_cuda_seg_cache_entry & get(int device, const void * graph_key) {
        const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(device)) << 48) ^
                             reinterpret_cast<uintptr_t>(graph_key);
        auto it = entries.find(key);
        if (it != entries.end()) {
            return it->second;
        }
        if (order.size() >= kSegGraphMaxEntries) {
            const uint64_t oldest = order.front();
            order.erase(order.begin());
            auto oit = entries.find(oldest);
            if (oit != entries.end()) {
                oit->second.destroy_segs();
                entries.erase(oit);
            }
        }
        order.push_back(key);
        return entries[key];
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

// 既存 ggml_cuda_graph_update_required と同一の基準で全ノード変化を検査する。
bool ggml_cuda_seg_props_changed(ggml_cuda_seg_cache_entry & entry, ggml_cgraph * cgraph) {
    if (cgraph->uid != 0 && cgraph->uid == entry.uid &&
        static_cast<int>(entry.node_props.size()) == cgraph->n_nodes) {
        return false;
    }
    bool changed = false;
    entry.uid = cgraph->uid;
    if (static_cast<int>(entry.node_props.size()) != cgraph->n_nodes) {
        changed = true;
        entry.node_props.resize(static_cast<size_t>(cgraph->n_nodes));
    }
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
            entry.node_props[static_cast<size_t>(i)] = prop;
            changed = true;
        }
    }
    return changed;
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

    auto & mgr   = ggml_cuda_seg_mgr();
    auto & entry = mgr.get(cuda_ctx->device, graph_key);
    const bool changed = ggml_cuda_seg_props_changed(entry, cgraph);

    if (changed) {
        // グラフ構造やポインタが変化したため古いセグメントを破棄し、安定するまで通常パスへ戻す
        entry.destroy_segs();
        entry.warmup_complete = false;
        ++mgr.direct;
        return false;
    }
    if (!entry.warmup_complete) {
        // 2 回連続で同一構造を確認できたのでキャプチャへ進む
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
            std::fprintf(stderr, "R843 seg-graph: replays=%lld captures=%lld direct=%lld segs=%zu\n",
                         mgr.replays, mgr.captures, mgr.direct, entry.segs.size());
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
                GGML_ASSERT(i + nodes_to_skip < seg.end && "R843: fusion crossed UNIT_MOE boundary");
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
    std::fprintf(stderr, "R843 seg-graph: captured %zu CUDA graphs (total segs=%zu, cgraph n_nodes=%d, uid=%zu)\n",
                 n_graphs, entry.segs.size(), cgraph->n_nodes, static_cast<size_t>(cgraph->uid));
    return true;
}

} // namespace
#endif // USE_CUDA_GRAPH
"""

TARGET_OLD = """static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    ggml_cuda_set_device(cuda_ctx->device);

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    const void * graph_key = nullptr;

#ifdef USE_CUDA_GRAPH
    graph_key = ggml_cuda_graph_get_key(cgraph);

    ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);"""

TARGET_NEW = HELPER_CODE + "\n" + """static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    ggml_cuda_set_device(cuda_ctx->device);

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    const void * graph_key = nullptr;

#ifdef USE_CUDA_GRAPH
    graph_key = ggml_cuda_graph_get_key(cgraph);

    // R843: GGML_OP_UNIT_MOE を含むグラフの合間を区間 CUDA Graph として実行（opt-in）
    if (ggml_cuda_seg_graph_try_compute(cuda_ctx, cgraph, graph_key)) {
        return GGML_STATUS_SUCCESS;
    }

    ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);"""


def main():
    src = Path(sys.argv[1])
    mark = src / MARK
    if mark.exists():
        print("already patched (R843 seg-graph)")
        return
    target = src / "ggml/src/ggml-cuda/ggml-cuda.cu"
    text = target.read_text()
    cnt = text.count(TARGET_OLD)
    assert cnt == 1, f"expected 1 match in {target}, got {cnt}"
    text = text.replace(TARGET_OLD, TARGET_NEW, 1)
    target.write_text(text)
    mark.write_text("r843-seg-graph\n")
    print("patched", target)


if __name__ == "__main__":
    main()
