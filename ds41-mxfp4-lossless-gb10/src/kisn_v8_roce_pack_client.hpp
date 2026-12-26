// SPDX-License-Identifier: MIT
// ============================================================================
// KISNnoichigeki V8 — Zero-Sudo 100GbE/200GbE RoCEv2 Exact-Pack Client (Header-Only)
// ============================================================================
// 責務 (Responsibility):
//   - Orchestra 等の `kisn_v8_roce_pack_server` へ TCP 制御路＋RoCEv2 RC QP で接続し、
//     クライアント側の小さな専用ステージング MR（240 MiB: ExactPool 自体はピン留め
//     しないため GB10 の LPDDR5X GPU 帯域 152 GiB/s を一切劣化させない！）へ
//     ゼロコピー RDMA_WRITE で最大 12 本の MXFP4 エキスパートを一括受信する。
//   - `fetch_batch()` は受信完了後、各スロットの指定先 `dst_ptrs[i]` へ並列 memcpy する。
// ============================================================================
#pragma once

#include <arpa/inet.h>
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace kisn_v8_roce {

constexpr uint32_t kMagicHandshake = 0x384F524Bu;  // "KRO8"
constexpr uint32_t kMagicBatch     = 0x424F524Bu;  // "KROB"
constexpr uint32_t kMagicProbe     = 0x504F524Bu;  // "KROP"
constexpr int kMaxLayers           = 128;
constexpr size_t kStageSlotBytes   = 20u * 1024u * 1024u;
constexpr int kMaxStageSlots       = 12;

struct alignas(8) RdmaHandshake {
    uint32_t magic;
    uint32_t qpn;
    uint32_t psn;
    uint32_t rkey;
    uint64_t raddr;
    uint64_t mr_bytes;
    uint8_t  gid[16];
};

struct alignas(8) BatchHeader {
    uint32_t magic;
    uint32_t count;
    uint32_t layer_id;
    uint32_t seq_id;
};

struct alignas(8) BatchItem {
    uint64_t file_off;
    uint64_t client_raddr;
    uint32_t length;
    uint32_t layer_id;
};

struct alignas(8) BatchReply {
    uint32_t magic;
    uint32_t seq_id;
    uint32_t status;
    uint32_t count;
};

struct alignas(8) ProbeReply {
    uint32_t magic;
    uint32_t n_valid_layers;
    uint64_t layer_sizes[kMaxLayers];
};

struct FetchReq {
    uint32_t layer_id;
    uint64_t file_off;
    uint32_t length;
    void*    dst;
};

class RocePackClient {
public:
    RocePackClient() = default;
    ~RocePackClient() { close(); }
    RocePackClient(const RocePackClient&) = delete;
    RocePackClient& operator=(const RocePackClient&) = delete;

    bool connect(const std::string& host, int port, const std::string& dev_name, int gid_idx, int n_slots = kMaxStageSlots) {
        close();
        n_slots_ = std::max(1, std::min(kMaxStageSlots, n_slots));
        int num = 0;
        ibv_device** list = ibv_get_device_list(&num);
        if (!list) return false;
        ibv_device* dev = nullptr;
        for (int i = 0; i < num; ++i) {
            if (dev_name == ibv_get_device_name(list[i])) {
                dev = list[i];
                break;
            }
        }
        if (!dev) {
            ibv_free_device_list(list);
            std::fprintf(stderr, "[ROCE-CLI] RDMA device not found: %s\n", dev_name.c_str());
            return false;
        }
        ctx_ = ibv_open_device(dev);
        ibv_free_device_list(list);
        if (!ctx_) return false;
        if (ibv_query_gid(ctx_, 1, gid_idx, &local_gid_) != 0) { close(); return false; }
        pd_ = ibv_alloc_pd(ctx_);
        cq_ = pd_ ? ibv_create_cq(ctx_, 64, nullptr, nullptr, 0) : nullptr;
        if (!cq_) { close(); return false; }

        stage_bytes_ = static_cast<size_t>(n_slots_) * kStageSlotBytes;
        if (posix_memalign(reinterpret_cast<void**>(&stage_), 4096, stage_bytes_) != 0) { close(); return false; }
        std::memset(stage_, 0, stage_bytes_);
        mr_ = ibv_reg_mr(pd_, stage_, stage_bytes_, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        if (!mr_) { close(); return false; }

        ibv_qp_init_attr qia{};
        qia.send_cq = cq_;
        qia.recv_cq = cq_;
        qia.qp_type = IBV_QPT_RC;
        qia.cap.max_send_wr = 32;
        qia.cap.max_recv_wr = 32;
        qia.cap.max_send_sge = 1;
        qia.cap.max_recv_sge = 1;
        qp_ = ibv_create_qp(pd_, &qia);
        if (!qp_) { close(); return false; }

        ibv_qp_attr init_a{};
        init_a.qp_state = IBV_QPS_INIT;
        init_a.pkey_index = 0;
        init_a.port_num = 1;
        init_a.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
        if (ibv_modify_qp(qp_, &init_a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
            close(); return false;
        }

        sock_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (sock_ < 0) { close(); return false; }
        int one = 1;
        ::setsockopt(sock_, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
        if (::connect(sock_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            std::fprintf(stderr, "[ROCE-CLI] TCP connect %s:%d failed errno=%d\n", host.c_str(), port, errno);
            close(); return false;
        }

        RdmaHandshake srv_hs{};
        RdmaHandshake cli_hs{};
        cli_hs.magic = kMagicHandshake;
        cli_hs.qpn = qp_->qp_num;
        cli_hs.psn = local_psn_;
        cli_hs.rkey = mr_->rkey;
        cli_hs.raddr = reinterpret_cast<uintptr_t>(stage_);
        cli_hs.mr_bytes = stage_bytes_;
        std::memcpy(cli_hs.gid, local_gid_.raw, 16);

        if (!recv_all(sock_, &srv_hs, sizeof(srv_hs)) ||
            srv_hs.magic != kMagicHandshake ||
            !send_all(sock_, &cli_hs, sizeof(cli_hs))) {
            close(); return false;
        }

        ibv_qp_attr rtr{};
        rtr.qp_state = IBV_QPS_RTR;
        rtr.path_mtu = IBV_MTU_4096;
        rtr.dest_qp_num = srv_hs.qpn;
        rtr.rq_psn = srv_hs.psn;
        rtr.max_dest_rd_atomic = 16;
        rtr.min_rnr_timer = 12;
        rtr.ah_attr.is_global = 1;
        rtr.ah_attr.port_num = 1;
        rtr.ah_attr.grh.hop_limit = 64;
        rtr.ah_attr.grh.sgid_index = static_cast<uint8_t>(gid_idx);
        std::memcpy(rtr.ah_attr.grh.dgid.raw, srv_hs.gid, 16);
        if (ibv_modify_qp(qp_, &rtr,
                          IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                              IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
            close(); return false;
        }

        ibv_qp_attr rts{};
        rts.qp_state = IBV_QPS_RTS;
        rts.timeout = 14;
        rts.retry_cnt = 7;
        rts.rnr_retry = 7;
        rts.sq_psn = local_psn_;
        rts.max_rd_atomic = 16;
        if (ibv_modify_qp(qp_, &rts,
                          IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                              IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
            close(); return false;
        }
        ready_ = true;
        return true;
    }

    bool probe_layers(ProbeReply& out) {
        if (!ready_) return false;
        BatchHeader hdr{kMagicProbe, 0, 0, ++seq_};
        if (!send_all(sock_, &hdr, sizeof(hdr))) return false;
        if (!recv_all(sock_, &out, sizeof(out)) || out.magic != kMagicProbe) return false;
        return true;
    }

    bool fetch_batch(const std::vector<FetchReq>& reqs) {
        if (!ready_) return false;
        size_t pos = 0;
        while (pos < reqs.size()) {
            const size_t n = std::min<size_t>(static_cast<size_t>(n_slots_), reqs.size() - pos);
            BatchHeader hdr{kMagicBatch, static_cast<uint32_t>(n), 0xFFFFFFFFu, ++seq_};
            std::vector<BatchItem> items(n);
            for (size_t i = 0; i < n; ++i) {
                const auto& r = reqs[pos + i];
                if (r.length > kStageSlotBytes) return false;
                items[i].file_off = r.file_off;
                items[i].client_raddr = reinterpret_cast<uintptr_t>(stage_ + i * kStageSlotBytes);
                items[i].length = r.length;
                items[i].layer_id = r.layer_id;
            }
            if (!send_all(sock_, &hdr, sizeof(hdr)) ||
                !send_all(sock_, items.data(), items.size() * sizeof(BatchItem))) {
                return false;
            }
            BatchReply rep{};
            if (!recv_all(sock_, &rep, sizeof(rep)) || rep.magic != kMagicBatch || rep.status != 0u || rep.count != n) {
                return false;
            }
            if (n >= 2) {
                const size_t nt = std::min<size_t>(4u, n);
                std::vector<std::thread> cp;
                cp.reserve(nt);
                for (size_t t = 0; t < nt; ++t) {
                    cp.emplace_back([&, t]() {
                        for (size_t i = t; i < n; i += nt) {
                            const auto& r = reqs[pos + i];
                            if (r.dst != nullptr) {
                                std::memcpy(r.dst, stage_ + i * kStageSlotBytes, r.length);
                            }
                        }
                    });
                }
                for (auto& th : cp) th.join();
            } else {
                const auto& r = reqs[pos];
                if (r.dst != nullptr) {
                    std::memcpy(r.dst, stage_, r.length);
                }
            }
            pos += n;
        }
        return true;
    }

    bool is_ready() const { return ready_; }

    void close() {
        ready_ = false;
        if (sock_ >= 0) { ::close(sock_); sock_ = -1; }
        if (qp_) { ibv_destroy_qp(qp_); qp_ = nullptr; }
        if (mr_) { ibv_dereg_mr(mr_); mr_ = nullptr; }
        if (cq_) { ibv_destroy_cq(cq_); cq_ = nullptr; }
        if (pd_) { ibv_dealloc_pd(pd_); pd_ = nullptr; }
        if (ctx_) { ibv_close_device(ctx_); ctx_ = nullptr; }
        if (stage_) { std::free(stage_); stage_ = nullptr; }
    }

private:
    static bool send_all(int fd, const void* buf, size_t n) {
        const uint8_t* p = static_cast<const uint8_t*>(buf);
        size_t done = 0;
        while (done < n) {
            ssize_t w = ::send(fd, p + done, n - done, MSG_NOSIGNAL);
            if (w <= 0) {
                if (w < 0 && errno == EINTR) continue;
                return false;
            }
            done += static_cast<size_t>(w);
        }
        return true;
    }

    static bool recv_all(int fd, void* buf, size_t n) {
        uint8_t* p = static_cast<uint8_t*>(buf);
        size_t done = 0;
        while (done < n) {
            ssize_t r = ::recv(fd, p + done, n - done, 0);
            if (r <= 0) {
                if (r < 0 && errno == EINTR) continue;
                return false;
            }
            done += static_cast<size_t>(r);
        }
        return true;
    }

    int sock_ = -1;
    ibv_context* ctx_ = nullptr;
    ibv_pd* pd_ = nullptr;
    ibv_cq* cq_ = nullptr;
    ibv_qp* qp_ = nullptr;
    ibv_mr* mr_ = nullptr;
    uint8_t* stage_ = nullptr;
    size_t stage_bytes_ = 0;
    int n_slots_ = kMaxStageSlots;
    ibv_gid local_gid_{};
    uint32_t local_psn_ = 0x54321u;
    uint32_t seq_ = 0;
    bool ready_ = false;
};

}  // namespace kisn_v8_roce
