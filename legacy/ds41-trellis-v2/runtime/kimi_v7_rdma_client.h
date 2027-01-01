// ============================================================================
// SPDX-License-Identifier: MIT
// KISNnoichigeki V7 — 100GbE RoCEv2 RDMA Client Library (C++17 + C ABI)
// ============================================================================
// 責務 (Responsibility):
//   - Remote storage host の `kimi_v7_rdma_server` へ TCP 制御路で接続し、RoCEv2 RC QP
//     (`IBV_QPT_RC`, `IBV_MTU_4096`, `gid_index=3`) または `--tcp-only` を確立する。
//   - クライアント側 256 MiB ステージング MR へ、1 回のバッチ呼出 (`fetch_batch`) で
//     複数の SQ2 / Fine / Spine レンジをゼロコピー RDMA Write 受信する。
//   - 後続の `kimi_v7_moe_runtime.cu` 統合時に ibverbs コードを重複させないよう、
//     クリーンな C++17 クラス `KimiV7RdmaClient` と `extern "C"` ラッパを提供する。
//
// ここでは扱わないこと (Out of Scope):
//   - CUDA ランタイム呼出（`cudaHostRegister` 等のピン留めは呼出側 CUDA 層が任意適用）。
// ============================================================================
#pragma once

#include "kimi_v7_rdma_proto.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace kimi_v7 {
namespace rdma {

class KimiV7RdmaClient {
public:
    KimiV7RdmaClient() = default;
    ~KimiV7RdmaClient() { disconnect(); }

    KimiV7RdmaClient(const KimiV7RdmaClient&) = delete;
    KimiV7RdmaClient& operator=(const KimiV7RdmaClient&) = delete;

    bool connect_server(
        const std::string& host,
        uint16_t port,
        const std::string& dev_name,
        int32_t gid_index,
        uint32_t staging_mib,
        bool tcp_only,
        std::string* err_out = nullptr) {
        disconnect();

#ifndef KIMI_V7_ENABLE_RDMA
        if (!tcp_only) {
            if (err_out) *err_out = "Built without KIMI_V7_ENABLE_RDMA; pass tcp_only=true";
            return false;
        }
#endif
        use_rdma_ = !tcp_only;
        const size_t staging_bytes = static_cast<size_t>(std::max<uint32_t>(1u, staging_mib)) *
                                     static_cast<size_t>(kBytesPerMib);
        if (!staging_.allocate(staging_bytes)) {
            if (err_out) *err_out = "Failed to allocate client staging buffer";
            return false;
        }

        sock_fd_ = socket(AF_INET, SOCK_STREAM, 0);
        if (sock_fd_ < 0) {
            if (err_out) *err_out = "socket() failed";
            disconnect();
            return false;
        }
        (void)set_tcp_socket_options(sock_fd_);

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
            if (err_out) *err_out = "Invalid IPv4 host address: " + host;
            disconnect();
            return false;
        }
        if (connect(sock_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            if (err_out) *err_out = "connect() failed to " + host + ":" + std::to_string(port);
            disconnect();
            return false;
        }

        RdmaEndpoint local_ep{};
#ifdef KIMI_V7_ENABLE_RDMA
        if (use_rdma_) {
            if (!rdma_ctx_.init(dev_name, gid_index, staging_.ptr, staging_.bytes, err_out)) {
                disconnect();
                return false;
            }
            local_ep = rdma_ctx_.make_local_endpoint(kDefaultRdmaPsnBase + 1u, staging_.ptr, staging_.bytes);
        } else
#else
        (void)dev_name;
        (void)gid_index;
#endif
        {
            local_ep.qpn     = 0u;
            local_ep.psn     = 0u;
            local_ep.address = 0u;
            local_ep.rkey    = 0u;
            local_ep.bytes   = static_cast<uint32_t>(staging_.bytes);
        }

        // 1) Server -> Client, Client -> Server の順で RdmaEndpoint (40 B) を交換
        if (!recv_all_bytes(sock_fd_, &remote_ep_, sizeof(remote_ep_)) ||
            !send_all_bytes(sock_fd_, &local_ep, sizeof(local_ep))) {
            if (err_out) *err_out = "Endpoint exchange failed over TCP";
            disconnect();
            return false;
        }

        const bool server_is_rdma = (remote_ep_.qpn != 0u && remote_ep_.rkey != 0u);
        if (server_is_rdma != use_rdma_) {
            if (err_out) *err_out = "Server/client RDMA mode mismatch";
            disconnect();
            return false;
        }

#ifdef KIMI_V7_ENABLE_RDMA
        if (use_rdma_) {
            if (!rdma_ctx_.transition_to_rts(kDefaultRdmaPsnBase + 1u, remote_ep_, err_out)) {
                disconnect();
                return false;
            }
        }
#endif

        // 2) ACK 同期 (`uint8_t ack = 1`)
        uint8_t ack_rx = 0u;
        const uint8_t ack_tx = 1u;
        if (!recv_all_bytes(sock_fd_, &ack_rx, sizeof(ack_rx)) || ack_rx != 1u ||
            !send_all_bytes(sock_fd_, &ack_tx, sizeof(ack_tx))) {
            if (err_out) *err_out = "Handshake ACK failed";
            disconnect();
            return false;
        }

        effective_staging_bytes_ = std::min<uint64_t>(
            static_cast<uint64_t>(staging_.bytes), static_cast<uint64_t>(remote_ep_.bytes));
        connected_ = true;
        return true;
    }

    void disconnect() {
        if (sock_fd_ >= 0) {
            if (connected_) {
                BatchHeader eof_hdr{0u, 0u};
                (void)send_all_bytes(sock_fd_, &eof_hdr, sizeof(eof_hdr));
            }
            close(sock_fd_);
            sock_fd_ = -1;
        }
        connected_ = false;
#ifdef KIMI_V7_ENABLE_RDMA
        rdma_ctx_.destroy();
#endif
        staging_.release();
        effective_staging_bytes_ = 0;
    }

    bool is_connected() const { return connected_; }
    bool is_rdma_mode() const { return use_rdma_; }
    uint8_t* staging_ptr() { return staging_.ptr; }
    const uint8_t* staging_ptr() const { return staging_.ptr; }
    size_t staging_bytes() const { return static_cast<size_t>(effective_staging_bytes_); }

    int32_t fetch_batch(
        const BatchItem* items,
        uint32_t count,
        BatchDone* out_done = nullptr,
        uint64_t* out_wall_ns = nullptr) {
        if (!connected_ || !items || count == 0u || count > kMaxBatchItemsPerRequest) {
            return kRdmaErrInvalidArg;
        }
        // クライアント側事前境界検査 (不正要求でステージング破壊を防止)
        for (uint32_t i = 0; i < count; ++i) {
            if (!range_within_limit(items[i].dst_offset, items[i].bytes, effective_staging_bytes_)) {
                return kRdmaErrStagingOutOfBounds;
            }
        }

        const uint64_t t0 = monotonic_now_ns();
        const uint32_t bid = ++next_batch_id_;
        const BatchHeader hdr{count, bid};
        if (!send_all_bytes(sock_fd_, &hdr, sizeof(hdr)) ||
            !send_all_bytes(sock_fd_, items, static_cast<size_t>(count) * sizeof(BatchItem))) {
            return kRdmaErrTransportIo;
        }

        BatchDone done{};
        if (!recv_all_bytes(sock_fd_, &done, sizeof(done))) {
            return kRdmaErrTransportIo;
        }
        if (done.batch_id != bid) {
            return kRdmaErrProtocolMismatch;
        }
        if (done.status != kRdmaStatusOk) {
            if (out_done) *out_done = done;
            if (out_wall_ns) *out_wall_ns = monotonic_now_ns() - t0;
            return done.status;
        }

        if (!use_rdma_) {
            // TCP-ONLY モード: BatchDone の直後に要求順のペイロードを受信して dst_offset へ配置
            const uint64_t t_rx0 = monotonic_now_ns();
            for (uint32_t i = 0; i < count; ++i) {
                if (items[i].bytes == 0u) continue;
                if (!recv_all_bytes(sock_fd_, staging_.ptr + items[i].dst_offset,
                                    static_cast<size_t>(items[i].bytes))) {
                    return kRdmaErrTransportIo;
                }
            }
            done.rdma_ns = monotonic_now_ns() - t_rx0;
        }

        if (out_done) *out_done = done;
        if (out_wall_ns) *out_wall_ns = monotonic_now_ns() - t0;
        return kRdmaStatusOk;
    }

private:
    int              sock_fd_                 = -1;
    bool             connected_               = false;
    bool             use_rdma_                = false;
    uint32_t         next_batch_id_           = 0u;
    uint64_t         effective_staging_bytes_ = 0u;
    RdmaEndpoint     remote_ep_{};
    StagingBuffer    staging_;
#ifdef KIMI_V7_ENABLE_RDMA
    RdmaTransportCtx rdma_ctx_;
#endif
};

}  // namespace rdma
}  // namespace kimi_v7

// ---- オプトイン C ABI ラッパ (`kimi_v7_moe_runtime.cu` 等からの疎結合呼出用) ----
#ifdef KIMI_V7_RDMA_CLIENT_DEFINE_C_API
extern "C" {

inline void* kimi_v7_rdma_client_create(
    const char* host,
    uint16_t port,
    const char* dev_name,
    int32_t gid_index,
    uint32_t staging_mib,
    int32_t tcp_only) {
    if (!host) return nullptr;
    auto* cli = new kimi_v7::rdma::KimiV7RdmaClient();
    std::string err;
    if (!cli->connect_server(host, port, dev_name ? dev_name : "", gid_index, staging_mib, tcp_only != 0, &err)) {
        std::fprintf(stderr, "[RDMA-CLIENT][ERR] connect failed: %s\n", err.c_str());
        delete cli;
        return nullptr;
    }
    return static_cast<void*>(cli);
}

inline void kimi_v7_rdma_client_destroy(void* handle) {
    if (!handle) return;
    auto* cli = static_cast<kimi_v7::rdma::KimiV7RdmaClient*>(handle);
    cli->disconnect();
    delete cli;
}

inline uint8_t* kimi_v7_rdma_client_staging_ptr(void* handle) {
    if (!handle) return nullptr;
    return static_cast<kimi_v7::rdma::KimiV7RdmaClient*>(handle)->staging_ptr();
}

inline size_t kimi_v7_rdma_client_staging_bytes(void* handle) {
    if (!handle) return 0u;
    return static_cast<kimi_v7::rdma::KimiV7RdmaClient*>(handle)->staging_bytes();
}

inline int32_t kimi_v7_rdma_client_fetch_batch(
    void* handle,
    const kimi_v7::rdma::BatchItem* items,
    uint32_t count,
    kimi_v7::rdma::BatchDone* out_done) {
    if (!handle) return kimi_v7::rdma::kRdmaErrInvalidArg;
    return static_cast<kimi_v7::rdma::KimiV7RdmaClient*>(handle)->fetch_batch(items, count, out_done, nullptr);
}

}  // extern "C"
#endif  // KIMI_V7_RDMA_CLIENT_DEFINE_C_API
