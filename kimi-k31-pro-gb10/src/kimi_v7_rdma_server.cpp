// ============================================================================
// SPDX-License-Identifier: MIT
// KISNnoichigeki V7 — Full V7 NVMe -> 100GbE RoCEv2 RDMA Streaming Server
// ============================================================================
// 責務 (Responsibility):
//   - Remote NVMe storage host 上で起動し、全 SQ2 / Fine / Spine ファイルを
//     起動時に 1 回だけ read-only FD として事前オープンして保持する (`pread` スレッド安全)。
//   - クライアント接続ごとに TCP 制御路で `RdmaEndpoint` (40 B) を交換し、
//     `-DKIMI_V7_ENABLE_RDMA` かつ非 `--tcp-only` 時は RC QP (`INIT -> RTR -> RTS`) を確立。
//   - 各バッチ要求に対し:
//       1) 全アイテムのファイル範囲・ステージング範囲・重複 `dst_offset` を厳密検査
//       2) スレッドプール (または OpenMP) で並列 `pread` してサーバ MR へ格納
//       3) 連続 `dst_offset` レンジを自動コアレスし、`<= 16 MiB` チャンクで
//          `IBV_WR_RDMA_WRITE` をクライアント MR へ直接プッシュ (TCP-only 時は TCP 送出)
//       4) `BatchDone` (32 B: `status`, `total_bytes`, `pread_ns`, `rdma_ns`) を返却
//   - クライアント切断後もサーバを落とさず次セッションをクリーン再接続受理する。
//
// ビルド例:
//   - Remote Linux host (RoCEv2):
//       g++ -O3 -std=c++17 -Wall -Wextra -Werror -DKIMI_V7_ENABLE_RDMA -fopenmp
//           scripts/r870_v6_universal_engine/kimi_v7_rdma_server.cpp -o /tmp/kimi_v7_rdma_server -libverbs -lpthread
//   - Mac CPU (TCP-only Gate-1 検証):
//       clang++ -O2 -std=c++17 -Wall -Wextra -Werror
//           scripts/r870_v6_universal_engine/kimi_v7_rdma_server.cpp -o /tmp/kimi_v7_rdma_server -lpthread
// ============================================================================

#include "kimi_v7_rdma_proto.h"

#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdlib>
#include <fcntl.h>
#include <sys/stat.h>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using namespace kimi_v7::rdma;

constexpr int32_t kDefaultServerThreads = 16;
constexpr int     kListenBacklog        = 8;

struct OpenedFileEntry {
    int      fd   = -1;
    uint64_t size = 0;
};

struct CoalescedSpan {
    uint64_t offset = 0;
    uint64_t bytes  = 0;
};

struct ServerConfig {
    std::string store_root   = "./build";
    std::string host         = "0.0.0.0";
    uint16_t    port         = kDefaultRdmaControlPort;
    std::string dev_name     = "rocep97s0f0";
    int32_t     gid_index    = kDefaultRdmaGidIndex;
    int32_t     threads      = kDefaultServerThreads;
    uint32_t    staging_mib  = kDefaultStagingMib;
    bool        tcp_only     = false;
    int32_t     max_sessions = 0;  // 0 = 無制限, >0 = テスト向け指定セッション数でクリーン終了
};

std::atomic<bool> g_stop_requested{false};

void handle_signal(int /*sig*/) {
    g_stop_requested.store(true);
}

class PreopenedFileTable {
public:
    PreopenedFileTable() : entries_(kRdmaMaxFileSlots) {}

    ~PreopenedFileTable() { close_all(); }

    PreopenedFileTable(const PreopenedFileTable&) = delete;
    PreopenedFileTable& operator=(const PreopenedFileTable&) = delete;

    size_t open_store(const std::string& store_root) {
        close_all();
        size_t opened = 0;
        for (uint32_t kind = 0; kind < kRdmaFileKindCount; ++kind) {
            const uint32_t beg_l = (kind == kRdmaFileKindSq2 || kind == kRdmaFileKindFine) ? 1u : 0u;
            const uint32_t end_l = (kind == kRdmaFileKindGlobalSpine) ? 1u : kKimiNumLayersTotal;
            for (uint32_t il = beg_l; il < end_l; ++il) {
                const std::string path = resolve_rdma_file_path(store_root, il, kind);
                if (path.empty()) continue;
                const int fd = open(path.c_str(), O_RDONLY);
                if (fd < 0) continue;
                struct stat st{};
                if (fstat(fd, &st) != 0 || st.st_size < 0) {
                    close(fd);
                    continue;
                }
                const int32_t slot = rdma_file_slot_index(make_rdma_file_id(il, kind));
                if (slot >= 0 && static_cast<size_t>(slot) < entries_.size()) {
                    entries_[static_cast<size_t>(slot)].fd = fd;
                    entries_[static_cast<size_t>(slot)].size = static_cast<uint64_t>(st.st_size);
                    ++opened;
                } else {
                    close(fd);
                }
            }
        }
        return opened;
    }

    const OpenedFileEntry* lookup(uint32_t file_id) const {
        const int32_t slot = rdma_file_slot_index(file_id);
        if (slot < 0 || static_cast<size_t>(slot) >= entries_.size()) return nullptr;
        const OpenedFileEntry& e = entries_[static_cast<size_t>(slot)];
        return (e.fd >= 0) ? &e : nullptr;
    }

    void close_all() {
        for (OpenedFileEntry& e : entries_) {
            if (e.fd >= 0) {
                close(e.fd);
                e.fd = -1;
                e.size = 0;
            }
        }
    }

private:
    std::vector<OpenedFileEntry> entries_;
};

// 全要求アイテムの境界検査 + `dst_offset` 重複禁止検査 + 連続スパン自動コアレス
int32_t validate_and_coalesce_batch(
    const PreopenedFileTable& files,
    const std::vector<BatchItem>& items,
    uint64_t max_staging_bytes,
    std::vector<CoalescedSpan>& out_spans,
    uint64_t& out_total_bytes) {
    out_spans.clear();
    out_total_bytes = 0;
    if (items.empty() || items.size() > kMaxBatchItemsPerRequest) {
        return kRdmaErrInvalidArg;
    }

    std::vector<CoalescedSpan> raw_spans;
    raw_spans.reserve(items.size());
    for (const BatchItem& it : items) {
        const OpenedFileEntry* fe = files.lookup(it.file_id);
        if (!fe) return kRdmaErrUnknownFile;
        if (!range_within_limit(it.file_offset, it.bytes, fe->size)) {
            return kRdmaErrFileOutOfBounds;
        }
        if (!range_within_limit(it.dst_offset, it.bytes, max_staging_bytes)) {
            return kRdmaErrStagingOutOfBounds;
        }
        out_total_bytes += it.bytes;
        if (it.bytes > 0) {
            raw_spans.push_back(CoalescedSpan{it.dst_offset, it.bytes});
        }
    }

    std::sort(raw_spans.begin(), raw_spans.end(),
              [](const CoalescedSpan& a, const CoalescedSpan& b) {
                  return (a.offset != b.offset) ? (a.offset < b.offset) : (a.bytes < b.bytes);
              });

    for (const CoalescedSpan& sp : raw_spans) {
        if (!out_spans.empty()) {
            CoalescedSpan& prev = out_spans.back();
            const uint64_t prev_end = prev.offset + prev.bytes;
            if (sp.offset < prev_end) {
                return kRdmaErrOverlapDstOffset;
            }
            if (sp.offset == prev_end) {
                prev.bytes += sp.bytes;
                continue;
            }
        }
        out_spans.push_back(sp);
    }
    return kRdmaStatusOk;
}

// 並列 `pread` 実行 (OpenMP 利用可能時は OpenMP、非利用時は std::thread 並列)
bool parallel_pread_items(
    const PreopenedFileTable& files,
    const std::vector<BatchItem>& items,
    uint8_t* staging_buf,
    int32_t num_threads) {
    const size_t n = items.size();
    if (n == 0) return true;
    std::atomic<bool> ok{true};

    const size_t eff_threads = static_cast<size_t>(
        std::max<int32_t>(1, std::min<int32_t>(num_threads, static_cast<int32_t>(n))));

#ifdef _OPENMP
    #pragma omp parallel for num_threads(static_cast<int>(eff_threads)) schedule(dynamic, 4)
    for (size_t i = 0; i < n; ++i) {
        if (!ok.load(std::memory_order_relaxed)) continue;
        const BatchItem& it = items[i];
        if (it.bytes == 0) continue;
        const OpenedFileEntry* fe = files.lookup(it.file_id);
        if (!fe || !pread_all_bytes(fe->fd, staging_buf + it.dst_offset, static_cast<size_t>(it.bytes), it.file_offset)) {
            ok.store(false, std::memory_order_relaxed);
        }
    }
#else
    if (eff_threads <= 1 || n <= 2) {
        for (size_t i = 0; i < n; ++i) {
            const BatchItem& it = items[i];
            if (it.bytes == 0) continue;
            const OpenedFileEntry* fe = files.lookup(it.file_id);
            if (!fe || !pread_all_bytes(fe->fd, staging_buf + it.dst_offset, static_cast<size_t>(it.bytes), it.file_offset)) {
                return false;
            }
        }
        return true;
    }
    std::atomic<size_t> next_idx{0};
    std::vector<std::thread> workers;
    workers.reserve(eff_threads);
    for (size_t t = 0; t < eff_threads; ++t) {
        workers.emplace_back([&]() {
            for (;;) {
                if (!ok.load(std::memory_order_relaxed)) break;
                const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (idx >= n) break;
                const BatchItem& it = items[idx];
                if (it.bytes == 0) continue;
                const OpenedFileEntry* fe = files.lookup(it.file_id);
                if (!fe || !pread_all_bytes(fe->fd, staging_buf + it.dst_offset, static_cast<size_t>(it.bytes), it.file_offset)) {
                    ok.store(false, std::memory_order_relaxed);
                    break;
                }
            }
        });
    }
    for (std::thread& w : workers) w.join();
#endif
    return ok.load(std::memory_order_acquire);
}

#ifdef KIMI_V7_ENABLE_RDMA
bool push_spans_via_rdma_write(
    RdmaTransportCtx& rdma_ctx,
    const RdmaEndpoint& remote_ep,
    const uint8_t* local_buf,
    const std::vector<CoalescedSpan>& spans,
    std::string* err_out) {
    if (spans.empty()) return true;

    // 16 MiB チャンクへ展開した総 WR 数を確定 (末尾 WR は必ず signaled)
    std::vector<CoalescedSpan> chunks;
    chunks.reserve(spans.size() + 16);
    for (const CoalescedSpan& sp : spans) {
        uint64_t off = sp.offset;
        uint64_t rem = sp.bytes;
        while (rem > 0) {
            const uint64_t chunk_len = std::min<uint64_t>(rem, kRdmaMaxChunkBytes);
            chunks.push_back(CoalescedSpan{off, chunk_len});
            off += chunk_len;
            rem -= chunk_len;
        }
    }

    uint32_t unsignaled_since_poll = 0;
    for (size_t i = 0; i < chunks.size(); ++i) {
        const CoalescedSpan& ch = chunks[i];
        const bool is_last = (i + 1 == chunks.size());
        const bool need_signal = is_last || (unsignaled_since_poll + 1 >= kRdmaMaxInflightWrs);

        ibv_sge sge{};
        sge.addr   = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(local_buf + ch.offset));
        sge.length = static_cast<uint32_t>(ch.bytes);
        sge.lkey   = rdma_ctx.mr->lkey;

        ibv_send_wr wr{};
        wr.wr_id                 = static_cast<uint64_t>(i + 1);
        wr.sg_list               = &sge;
        wr.num_sge               = 1;
        wr.opcode                = IBV_WR_RDMA_WRITE;
        wr.send_flags            = need_signal ? static_cast<unsigned int>(IBV_SEND_SIGNALED) : 0u;
        wr.wr.rdma.remote_addr   = remote_ep.address + ch.offset;
        wr.wr.rdma.rkey          = remote_ep.rkey;

        ibv_send_wr* bad_wr = nullptr;
        if (ibv_post_send(rdma_ctx.qp, &wr, &bad_wr) != 0) {
            if (err_out) *err_out = "ibv_post_send(IBV_WR_RDMA_WRITE) failed at chunk " + std::to_string(i);
            return false;
        }
        if (need_signal) {
            if (!rdma_ctx.poll_one_completion(err_out)) {
                return false;
            }
            unsignaled_since_poll = 0;
        } else {
            ++unsignaled_since_poll;
        }
    }
    return true;
}
#endif

void serve_client_session(
    int client_fd,
    const ServerConfig& cfg,
    const PreopenedFileTable& files,
    StagingBuffer& staging) {
    (void)set_tcp_socket_options(client_fd);

    const bool use_rdma = !cfg.tcp_only;
#ifndef KIMI_V7_ENABLE_RDMA
    if (use_rdma) {
        std::fprintf(stderr, "[RDMA-SERVER][ERR] Built without KIMI_V7_ENABLE_RDMA; pass --tcp-only\n");
        return;
    }
#endif

    RdmaEndpoint local_ep{};
    RdmaEndpoint remote_ep{};
#ifdef KIMI_V7_ENABLE_RDMA
    RdmaTransportCtx rdma_ctx;
    if (use_rdma) {
        std::string rdma_err;
        if (!rdma_ctx.init(cfg.dev_name, cfg.gid_index, staging.ptr, staging.bytes, &rdma_err)) {
            std::fprintf(stderr, "[RDMA-SERVER][ERR] RDMA init failed: %s\n", rdma_err.c_str());
            return;
        }
        local_ep = rdma_ctx.make_local_endpoint(kDefaultRdmaPsnBase, staging.ptr, staging.bytes);
    } else
#endif
    {
        local_ep.qpn     = 0u;
        local_ep.psn     = 0u;
        local_ep.address = 0u;
        local_ep.rkey    = 0u;
        local_ep.bytes   = static_cast<uint32_t>(staging.bytes);
    }

    // 1) TCP ハンドシェイク: RdmaEndpoint 相互交換 (Server -> Client, Client -> Server)
    if (!send_all_bytes(client_fd, &local_ep, sizeof(local_ep)) ||
        !recv_all_bytes(client_fd, &remote_ep, sizeof(remote_ep))) {
        std::fprintf(stderr, "[RDMA-SERVER][WARN] Client disconnected during endpoint exchange\n");
        return;
    }

    const bool remote_is_rdma = (remote_ep.qpn != 0u && remote_ep.rkey != 0u);
    if (remote_is_rdma != use_rdma) {
        std::fprintf(stderr, "[RDMA-SERVER][ERR] Transport mode mismatch: server=%s client=%s\n",
                     use_rdma ? "RDMA" : "TCP-ONLY", remote_is_rdma ? "RDMA" : "TCP-ONLY");
        const uint8_t nack = 0u;
        (void)send_all_bytes(client_fd, &nack, sizeof(nack));
        return;
    }

#ifdef KIMI_V7_ENABLE_RDMA
    if (use_rdma) {
        std::string rts_err;
        if (!rdma_ctx.transition_to_rts(kDefaultRdmaPsnBase, remote_ep, &rts_err)) {
            std::fprintf(stderr, "[RDMA-SERVER][ERR] QP transition failed: %s\n", rts_err.c_str());
            const uint8_t nack = 0u;
            (void)send_all_bytes(client_fd, &nack, sizeof(nack));
            return;
        }
    }
#endif

    // 2) ACK 同期 (`uint8_t ack = 1`)
    const uint8_t ack_tx = 1u;
    uint8_t ack_rx = 0u;
    if (!send_all_bytes(client_fd, &ack_tx, sizeof(ack_tx)) ||
        !recv_all_bytes(client_fd, &ack_rx, sizeof(ack_rx)) || ack_rx != 1u) {
        std::fprintf(stderr, "[RDMA-SERVER][WARN] Client handshake ACK failed\n");
        return;
    }

    const uint64_t effective_staging_bytes = std::min<uint64_t>(
        static_cast<uint64_t>(staging.bytes), static_cast<uint64_t>(remote_ep.bytes));
    std::printf("[RDMA-SERVER] Session established (%s, eff_staging=%llu MiB)\n",
                use_rdma ? "RoCEv2-RDMA" : "TCP-ONLY",
                static_cast<unsigned long long>(effective_staging_bytes / kBytesPerMib));
    std::fflush(stdout);

    std::vector<BatchItem> items;
    std::vector<CoalescedSpan> spans;
    uint64_t batches_served = 0;

    // 3) バッチ要求ループ (`count == 0` で正常終了)
    while (!g_stop_requested.load(std::memory_order_relaxed)) {
        BatchHeader hdr{};
        if (!recv_all_bytes(client_fd, &hdr, sizeof(hdr))) {
            break;
        }
        if (hdr.count == 0u) {
            break;
        }

        BatchDone done{};
        done.batch_id = hdr.batch_id;
        if (hdr.count > kMaxBatchItemsPerRequest) {
            done.status = kRdmaErrInvalidArg;
            (void)send_all_bytes(client_fd, &done, sizeof(done));
            break;  // ストリーム同期喪失防止のため異常過大 count は即切断
        }

        items.resize(hdr.count);
        if (!recv_all_bytes(client_fd, items.data(), items.size() * sizeof(BatchItem))) {
            break;
        }

        uint64_t total_bytes = 0;
        const int32_t v_rc = validate_and_coalesce_batch(
            files, items, effective_staging_bytes, spans, total_bytes);
        if (v_rc != kRdmaStatusOk) {
            done.status = v_rc;
            if (!send_all_bytes(client_fd, &done, sizeof(done))) break;
            continue;
        }

        // 並列 pread
        const uint64_t t_pre0 = monotonic_now_ns();
        const bool pread_ok = parallel_pread_items(files, items, staging.ptr, cfg.threads);
        const uint64_t t_pre1 = monotonic_now_ns();
        done.pread_ns = t_pre1 - t_pre0;

        if (!pread_ok) {
            done.status = kRdmaErrPreadFailed;
            if (!send_all_bytes(client_fd, &done, sizeof(done))) break;
            continue;
        }

        const uint64_t t_tx0 = monotonic_now_ns();
        if (use_rdma) {
#ifdef KIMI_V7_ENABLE_RDMA
            std::string wr_err;
            if (!push_spans_via_rdma_write(rdma_ctx, remote_ep, staging.ptr, spans, &wr_err)) {
                std::fprintf(stderr, "[RDMA-SERVER][ERR] batch %u: %s\n", hdr.batch_id, wr_err.c_str());
                done.status = kRdmaErrRdmaWriteFailed;
                (void)send_all_bytes(client_fd, &done, sizeof(done));
                break;
            }
#endif
            done.rdma_ns = monotonic_now_ns() - t_tx0;
            done.status = kRdmaStatusOk;
            done.total_bytes = total_bytes;
            if (!send_all_bytes(client_fd, &done, sizeof(done))) break;
        } else {
            // TCP-ONLY モード: BatchDone (status=0) に続いて要求順で厳密ペイロードを送出
            done.status = kRdmaStatusOk;
            done.total_bytes = total_bytes;
            done.rdma_ns = 0;
            if (!send_all_bytes(client_fd, &done, sizeof(done))) break;
            bool tx_ok = true;
            for (const BatchItem& it : items) {
                if (it.bytes == 0) continue;
                if (!send_all_bytes(client_fd, staging.ptr + it.dst_offset, static_cast<size_t>(it.bytes))) {
                    tx_ok = false;
                    break;
                }
            }
            if (!tx_ok) break;
        }
        ++batches_served;
    }

    std::printf("[RDMA-SERVER] Session closed (batches_served=%llu)\n",
                static_cast<unsigned long long>(batches_served));
    std::fflush(stdout);
}

bool parse_args(int argc, char** argv, ServerConfig& cfg) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next_val = [&](std::string& dst) -> bool {
            if (i + 1 >= argc) return false;
            dst = argv[++i];
            return true;
        };
        std::string v;
        if (arg == "--store-root") {
            if (!next_val(cfg.store_root)) return false;
        } else if (arg == "--host") {
            if (!next_val(cfg.host)) return false;
        } else if (arg == "--port") {
            if (!next_val(v)) return false;
            cfg.port = static_cast<uint16_t>(std::atoi(v.c_str()));
        } else if (arg == "--dev") {
            if (!next_val(cfg.dev_name)) return false;
        } else if (arg == "--gid") {
            if (!next_val(v)) return false;
            cfg.gid_index = std::atoi(v.c_str());
        } else if (arg == "--threads") {
            if (!next_val(v)) return false;
            cfg.threads = std::max(1, std::atoi(v.c_str()));
        } else if (arg == "--staging-mib") {
            if (!next_val(v)) return false;
            cfg.staging_mib = static_cast<uint32_t>(std::max(1, std::atoi(v.c_str())));
        } else if (arg == "--tcp-only") {
            cfg.tcp_only = true;
        } else if (arg == "--max-sessions") {
            if (!next_val(v)) return false;
            cfg.max_sessions = std::max(0, std::atoi(v.c_str()));
        } else if (arg == "--help" || arg == "-h") {
            std::printf(
                "Usage: kimi_v7_rdma_server [--store-root PATH] [--host 0.0.0.0] [--port 19890]\n"
                "  [--dev rocep97s0f0] [--gid 3] [--threads 16] [--staging-mib 256] [--tcp-only] [--max-sessions 0]\n");
            std::exit(0);
        } else {
            std::fprintf(stderr, "[RDMA-SERVER][ERR] Unknown option: %s\n", arg.c_str());
            return false;
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    ServerConfig cfg{};
    if (!parse_args(argc, argv, cfg)) {
        return 2;
    }

    std::signal(SIGPIPE, SIG_IGN);
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

#ifndef KIMI_V7_ENABLE_RDMA
    if (!cfg.tcp_only) {
        std::fprintf(stderr, "[RDMA-SERVER][WARN] Compiled without KIMI_V7_ENABLE_RDMA; forcing --tcp-only\n");
        cfg.tcp_only = true;
    }
#endif

    PreopenedFileTable files;
    const size_t n_opened = files.open_store(cfg.store_root);
    if (n_opened == 0) {
        std::fprintf(stderr, "[RDMA-SERVER][ERR] No SQ2/Fine/Spine files found under: %s\n", cfg.store_root.c_str());
        return 1;
    }

    StagingBuffer staging;
    const size_t staging_bytes = static_cast<size_t>(cfg.staging_mib) * static_cast<size_t>(kBytesPerMib);
    if (!staging.allocate(staging_bytes)) {
        std::fprintf(stderr, "[RDMA-SERVER][ERR] Failed to allocate %u MiB staging buffer\n", cfg.staging_mib);
        return 1;
    }

    const int listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd < 0) {
        std::perror("[RDMA-SERVER] socket");
        return 1;
    }
    int reuse = 1;
    (void)setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg.port);
    if (inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) != 1) {
        std::fprintf(stderr, "[RDMA-SERVER][ERR] Invalid bind host IPv4: %s\n", cfg.host.c_str());
        close(listen_fd);
        return 1;
    }
    if (bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::perror("[RDMA-SERVER] bind");
        close(listen_fd);
        return 1;
    }
    if (listen(listen_fd, kListenBacklog) != 0) {
        std::perror("[RDMA-SERVER] listen");
        close(listen_fd);
        return 1;
    }

    std::printf(
        "[RDMA-SERVER] Ready on %s:%u | mode=%s dev=%s gid=%d | opened_files=%zu | staging=%u MiB | threads=%d\n",
        cfg.host.c_str(), static_cast<unsigned>(cfg.port),
        cfg.tcp_only ? "TCP-ONLY" : "RoCEv2-RDMA",
        cfg.dev_name.c_str(), cfg.gid_index, n_opened, cfg.staging_mib, cfg.threads);
    std::fflush(stdout);

    int32_t sessions_done = 0;
    while (!g_stop_requested.load(std::memory_order_relaxed)) {
        sockaddr_in peer{};
        socklen_t peer_len = sizeof(peer);
        const int client_fd = accept(listen_fd, reinterpret_cast<sockaddr*>(&peer), &peer_len);
        if (client_fd < 0) {
            if (errno == EINTR) continue;
            std::perror("[RDMA-SERVER] accept");
            break;
        }
        serve_client_session(client_fd, cfg, files, staging);
        close(client_fd);
        ++sessions_done;
        if (cfg.max_sessions > 0 && sessions_done >= cfg.max_sessions) {
            break;
        }
    }

    close(listen_fd);
    std::printf("[RDMA-SERVER] Clean shutdown (sessions=%d)\n", sessions_done);
    return 0;
}
