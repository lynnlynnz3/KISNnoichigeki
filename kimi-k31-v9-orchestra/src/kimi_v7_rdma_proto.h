// ============================================================================
// [STRICTLY INTERNAL — DO NOT PUBLISH]
// KISNnoichigeki V7 — 100GbE RoCEv2 RDMA Wire Protocol, File-ID Mapping &
//   Common Transport Helpers (Peer Storage Node <-> Inference Node over 100GbE RoCEv2)
// ============================================================================
// 責務 (Responsibility):
//   - Orchestra (NVMe 1.42 TB 保有側) と GB10 (DGX Spark 推論側) の間で、
//     Full V7 SQ2 / Fine / Spine レンジを RoCEv2 `IBV_WR_RDMA_WRITE`
//     (またはローカル Mac / 検証向け `--tcp-only` フォールバック) で高速転送する
//     厳密パック構造体・ファイル ID 規約・境界検査・TCP 制御路ヘルパを提供する。
//   - すべてのワイヤ構造体は `static_assert(sizeof(...) == ...)` で ABI 不変を保証する。
//
// ここでは扱わないこと (Out of Scope):
//   - CUDA カーネルや MoE 推論ランタイム本体 (`kimi_v7_moe_runtime.cu` が担当)。
//   - 外部インターネット公開・認証・暗号化 (100GbE 直結プライベートリンク専用)。
// ============================================================================
#pragma once

#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <string>
#include <sys/mman.h>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

#ifdef KIMI_V7_ENABLE_RDMA
#include <infiniband/verbs.h>
#endif

namespace kimi_v7 {
namespace rdma {

// ---- ネットワーク・RDMA・ステージング定数（単位付き） ----
constexpr uint16_t kDefaultRdmaControlPort     = 19890;
constexpr int32_t  kDefaultRdmaGidIndex        = 3;       // 実機 RoCEv2 GID index (Orchestra/GB10 共通)
constexpr uint8_t  kDefaultRdmaPortNum         = 1;       // HCA ポート 1
constexpr uint16_t kDefaultRdmaPkeyIndex       = 0;
constexpr uint8_t  kDefaultRdmaHopLimit        = 1;
constexpr uint8_t  kDefaultRdmaMinRnrTimer     = 1;
constexpr uint8_t  kDefaultRdmaTimeout         = 14;
constexpr uint8_t  kDefaultRdmaRetryCnt        = 7;
constexpr uint8_t  kDefaultRdmaRnrRetry        = 7;
constexpr uint8_t  kDefaultRdmaMaxRdAtomic     = 1;
constexpr uint8_t  kDefaultRdmaMaxDestRdAtomic = 1;
constexpr uint32_t kDefaultRdmaPsnBase         = 0x0013579Bu;
constexpr uint32_t kRdmaMaxSendWr              = 512u;
constexpr uint32_t kRdmaMaxRecvWr              = 16u;
constexpr uint32_t kRdmaCqDepth                = 512u;
constexpr uint32_t kRdmaMaxInflightWrs         = 256u;    // 512 枠の半分で確実に CQ ドレイン
constexpr uint64_t kRdmaMaxChunkBytes          = 16ULL * 1024ULL * 1024ULL;  // 16 MiB / WR 上限
constexpr uint32_t kDefaultStagingMib          = 256u;    // 256 MiB ステージング MR
constexpr uint64_t kBytesPerMib                = 1024ULL * 1024ULL;
constexpr uint32_t kMaxBatchItemsPerRequest    = 65536u;  // 1 バッチあたり最大要求レンジ数

// ---- ファイル種別と File-ID マッピング ----
constexpr uint32_t kRdmaFileKindSq2            = 0u;      // <store_root>/moe/layer_XX_h64sq2.bin (1..92)
constexpr uint32_t kRdmaFileKindFine           = 1u;      // <store_root>/moe/layer_XX_h64sq4_fine.bin (1..92)
constexpr uint32_t kRdmaFileKindSpine          = 2u;      // <store_root>/spine/layer_XX_spine.safetensors (0..92)
constexpr uint32_t kRdmaFileKindGlobalSpine    = 3u;      // <store_root>/spine/global_spine.safetensors (0)
constexpr uint32_t kRdmaFileKindCount          = 4u;
constexpr uint32_t kRdmaMaxLayersPerKind       = 128u;
constexpr uint32_t kRdmaMaxFileSlots           = kRdmaFileKindCount * kRdmaMaxLayersPerKind;
constexpr uint32_t kKimiNumLayersTotal         = 93u;     // L0..L92

// ---- エラーコード (負数 = 異常, 0 = 成功) ----
constexpr int32_t kRdmaStatusOk                = 0;
constexpr int32_t kRdmaErrInvalidArg           = -1;
constexpr int32_t kRdmaErrUnknownFile          = -2;
constexpr int32_t kRdmaErrFileOutOfBounds      = -3;
constexpr int32_t kRdmaErrStagingOutOfBounds   = -4;
constexpr int32_t kRdmaErrOverlapDstOffset     = -5;
constexpr int32_t kRdmaErrPreadFailed          = -6;
constexpr int32_t kRdmaErrRdmaWriteFailed      = -7;
constexpr int32_t kRdmaErrTransportIo          = -8;
constexpr int32_t kRdmaErrProtocolMismatch     = -9;

// ---- 厳密パック ワイヤ構造体（GB10 実機実証済みレイアウトと完全互換） ----
#pragma pack(push, 1)
struct RdmaEndpoint {
    uint32_t qpn;       // TCP-only 時は 0
    uint32_t psn;
    uint8_t  gid[16];
    uint64_t address;   // クライアント / サーバ MR ベースアドレス
    uint32_t rkey;      // TCP-only 時は 0
    uint32_t bytes;     // MR 容量 (バイト, 最大 4 GiB - 1)
};

struct BatchHeader {
    uint32_t count;     // 0 = クライアント正常終了通知
    uint32_t batch_id;
};

struct BatchItem {
    uint32_t file_id;
    uint32_t pad;
    uint64_t file_offset;
    uint64_t bytes;
    uint64_t dst_offset;
};

struct BatchDone {
    uint32_t batch_id;
    int32_t  status;
    uint64_t total_bytes;
    uint64_t pread_ns;
    uint64_t rdma_ns;
};
#pragma pack(pop)

static_assert(sizeof(RdmaEndpoint) == 40, "RdmaEndpoint must be exactly 40 bytes");
static_assert(sizeof(BatchHeader)  ==  8, "BatchHeader must be exactly 8 bytes");
static_assert(sizeof(BatchItem)    == 32, "BatchItem must be exactly 32 bytes");
static_assert(sizeof(BatchDone)    == 32, "BatchDone must be exactly 32 bytes");

inline constexpr uint32_t make_rdma_file_id(uint32_t layer_idx, uint32_t file_kind) {
    return ((file_kind & 0xFFFFu) << 16) | (layer_idx & 0xFFFFu);
}

inline constexpr uint32_t rdma_file_id_kind(uint32_t file_id) {
    return (file_id >> 16) & 0xFFFFu;
}

inline constexpr uint32_t rdma_file_id_layer(uint32_t file_id) {
    return file_id & 0xFFFFu;
}

inline constexpr int32_t rdma_file_slot_index(uint32_t file_id) {
    const uint32_t kind  = rdma_file_id_kind(file_id);
    const uint32_t layer = rdma_file_id_layer(file_id);
    if (kind >= kRdmaFileKindCount || layer >= kRdmaMaxLayersPerKind) {
        return -1;
    }
    return static_cast<int32_t>(kind * kRdmaMaxLayersPerKind + layer);
}

inline std::string resolve_rdma_file_path(const std::string& store_root, uint32_t layer_idx, uint32_t file_kind) {
    char buf[64];
    if (file_kind == kRdmaFileKindSq2) {
        std::snprintf(buf, sizeof(buf), "/moe/layer_%02u_h64sq2.bin", layer_idx);
        return store_root + buf;
    }
    if (file_kind == kRdmaFileKindFine) {
        std::snprintf(buf, sizeof(buf), "/moe/layer_%02u_h64sq4_fine.bin", layer_idx);
        return store_root + buf;
    }
    if (file_kind == kRdmaFileKindSpine) {
        std::snprintf(buf, sizeof(buf), "/spine/layer_%02u_spine.safetensors", layer_idx);
        return store_root + buf;
    }
    if (file_kind == kRdmaFileKindGlobalSpine && layer_idx == 0u) {
        return store_root + "/spine/global_spine.safetensors";
    }
    return "";
}

inline uint64_t monotonic_now_ns() {
    using namespace std::chrono;
    return static_cast<uint64_t>(duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
}

inline bool set_tcp_socket_options(int fd) {
    int one = 1;
    if (setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one)) != 0) {
        return false;
    }
#ifdef SO_NOSIGPIPE
    (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    return true;
}

inline bool send_all_bytes(int fd, const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    size_t sent = 0;
    while (sent < len) {
#ifdef MSG_NOSIGNAL
        const ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
#else
        const ssize_t n = send(fd, p + sent, len - sent, 0);
#endif
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

inline bool recv_all_bytes(int fd, void* data, size_t len) {
    auto* p = static_cast<uint8_t*>(data);
    size_t got = 0;
    while (got < len) {
        const ssize_t n = recv(fd, p + got, len - got, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        got += static_cast<size_t>(n);
    }
    return true;
}

inline bool pread_all_bytes(int fd, void* dst, size_t len, uint64_t offset) {
    auto* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < len) {
        const ssize_t n = pread(fd, p + done, len - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

// オーバーフロー安全な範囲検証 (`off + len <= limit`)
inline bool range_within_limit(uint64_t offset, uint64_t length, uint64_t limit) {
    return offset <= limit && length <= (limit - offset);
}

// ページ整列ステージングバッファ (`mmap` MAP_PRIVATE|MAP_ANONYMOUS; ibv_reg_mr 互換)
struct StagingBuffer {
    uint8_t* ptr   = nullptr;
    size_t   bytes = 0;

    bool allocate(size_t n_bytes) {
        release();
        if (n_bytes == 0) return false;
        void* p = mmap(nullptr, n_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return false;
        // 物理ページを初回タッチしてページフォルト揺らぎを排除
        std::memset(p, 0, n_bytes);
        ptr = static_cast<uint8_t*>(p);
        bytes = n_bytes;
        return true;
    }

    void release() {
        if (ptr && bytes > 0) {
            munmap(ptr, bytes);
        }
        ptr = nullptr;
        bytes = 0;
    }

    ~StagingBuffer() { release(); }
    StagingBuffer() = default;
    StagingBuffer(const StagingBuffer&) = delete;
    StagingBuffer& operator=(const StagingBuffer&) = delete;
};

#ifdef KIMI_V7_ENABLE_RDMA
// ============================================================================
// 実機 RoCEv2 (`libibverbs`) コンテキスト — Orchestra / GB10 共通ハンドシェイク
//   - RC QP (`IBV_QPT_RC`), `IBV_MTU_4096`, `port_num = 1`, `pkey_index = 0`,
//     `is_global = 1`, `hop_limit = 1`, `sgid_index = gid_index` (既定 3)。
// ============================================================================
struct RdmaTransportCtx {
    ibv_context* ctx = nullptr;
    ibv_pd*      pd  = nullptr;
    ibv_cq*      cq  = nullptr;
    ibv_qp*      qp  = nullptr;
    ibv_mr*      mr  = nullptr;
    ibv_gid      local_gid{};
    int32_t      gid_index = kDefaultRdmaGidIndex;

    void destroy() {
        if (qp)  { ibv_destroy_qp(qp); qp = nullptr; }
        if (mr)  { ibv_dereg_mr(mr); mr = nullptr; }
        if (cq)  { ibv_destroy_cq(cq); cq = nullptr; }
        if (pd)  { ibv_dealloc_pd(pd); pd = nullptr; }
        if (ctx) { ibv_close_device(ctx); ctx = nullptr; }
    }

    ~RdmaTransportCtx() { destroy(); }
    RdmaTransportCtx() = default;
    RdmaTransportCtx(const RdmaTransportCtx&) = delete;
    RdmaTransportCtx& operator=(const RdmaTransportCtx&) = delete;

    bool init(const std::string& dev_name, int32_t gid_idx, void* buf, size_t buf_bytes, std::string* err_out = nullptr) {
        destroy();
        gid_index = gid_idx;
        int num_devs = 0;
        ibv_device** dev_list = ibv_get_device_list(&num_devs);
        if (!dev_list || num_devs <= 0) {
            if (err_out) *err_out = "ibv_get_device_list returned 0 RDMA devices";
            return false;
        }
        ibv_device* chosen = nullptr;
        for (int i = 0; i < num_devs; ++i) {
            const char* name = ibv_get_device_name(dev_list[i]);
            if (dev_name.empty() || (name && dev_name == name)) {
                chosen = dev_list[i];
                break;
            }
        }
        if (!chosen) {
            if (err_out) *err_out = "Requested RDMA device not found: " + dev_name;
            ibv_free_device_list(dev_list);
            return false;
        }
        ctx = ibv_open_device(chosen);
        ibv_free_device_list(dev_list);
        if (!ctx) {
            if (err_out) *err_out = "ibv_open_device failed for: " + dev_name;
            return false;
        }
        if (ibv_query_gid(ctx, kDefaultRdmaPortNum, gid_index, &local_gid) != 0) {
            if (err_out) *err_out = "ibv_query_gid failed (port=1, gid_index=" + std::to_string(gid_index) + ")";
            destroy();
            return false;
        }
        pd = ibv_alloc_pd(ctx);
        if (!pd) {
            if (err_out) *err_out = "ibv_alloc_pd failed";
            destroy();
            return false;
        }
        cq = ibv_create_cq(ctx, static_cast<int>(kRdmaCqDepth), nullptr, nullptr, 0);
        if (!cq) {
            if (err_out) *err_out = "ibv_create_cq failed";
            destroy();
            return false;
        }
        const int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
        mr = ibv_reg_mr(pd, buf, buf_bytes, access);
        if (!mr) {
            if (err_out) *err_out = "ibv_reg_mr failed (check ulimit -l / memlock)";
            destroy();
            return false;
        }
        ibv_qp_init_attr qp_init{};
        qp_init.send_cq = cq;
        qp_init.recv_cq = cq;
        qp_init.qp_type = IBV_QPT_RC;
        qp_init.sq_sig_all = 0;
        qp_init.cap.max_send_wr = kRdmaMaxSendWr;
        qp_init.cap.max_recv_wr = kRdmaMaxRecvWr;
        qp_init.cap.max_send_sge = 1;
        qp_init.cap.max_recv_sge = 1;
        qp = ibv_create_qp(pd, &qp_init);
        if (!qp) {
            if (err_out) *err_out = "ibv_create_qp failed";
            destroy();
            return false;
        }
        return true;
    }

    RdmaEndpoint make_local_endpoint(uint32_t psn, void* buf, size_t buf_bytes) const {
        RdmaEndpoint ep{};
        ep.qpn = qp ? qp->qp_num : 0u;
        ep.psn = psn;
        std::memcpy(ep.gid, local_gid.raw, sizeof(ep.gid));
        ep.address = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(buf));
        ep.rkey = mr ? mr->rkey : 0u;
        ep.bytes = static_cast<uint32_t>(buf_bytes);
        return ep;
    }

    bool transition_to_rts(uint32_t local_psn, const RdmaEndpoint& remote_ep, std::string* err_out = nullptr) {
        if (!qp) return false;
        // 1) RESET -> INIT
        ibv_qp_attr init_attr{};
        init_attr.qp_state = IBV_QPS_INIT;
        init_attr.pkey_index = kDefaultRdmaPkeyIndex;
        init_attr.port_num = kDefaultRdmaPortNum;
        init_attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
        if (ibv_modify_qp(qp, &init_attr,
                          IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
            if (err_out) *err_out = "ibv_modify_qp(INIT) failed";
            return false;
        }
        // 2) INIT -> RTR
        ibv_qp_attr rtr_attr{};
        rtr_attr.qp_state = IBV_QPS_RTR;
        rtr_attr.path_mtu = IBV_MTU_4096;
        rtr_attr.dest_qp_num = remote_ep.qpn;
        rtr_attr.rq_psn = remote_ep.psn;
        rtr_attr.max_dest_rd_atomic = kDefaultRdmaMaxDestRdAtomic;
        rtr_attr.min_rnr_timer = kDefaultRdmaMinRnrTimer;
        rtr_attr.ah_attr.is_global = 1;
        rtr_attr.ah_attr.port_num = kDefaultRdmaPortNum;
        rtr_attr.ah_attr.grh.hop_limit = kDefaultRdmaHopLimit;
        rtr_attr.ah_attr.grh.sgid_index = static_cast<uint8_t>(gid_index);
        std::memcpy(rtr_attr.ah_attr.grh.dgid.raw, remote_ep.gid, sizeof(remote_ep.gid));
        if (ibv_modify_qp(qp, &rtr_attr,
                          IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                          IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                          IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
            if (err_out) *err_out = "ibv_modify_qp(RTR) failed";
            return false;
        }
        // 3) RTR -> RTS
        ibv_qp_attr rts_attr{};
        rts_attr.qp_state = IBV_QPS_RTS;
        rts_attr.timeout = kDefaultRdmaTimeout;
        rts_attr.retry_cnt = kDefaultRdmaRetryCnt;
        rts_attr.rnr_retry = kDefaultRdmaRnrRetry;
        rts_attr.sq_psn = local_psn;
        rts_attr.max_rd_atomic = kDefaultRdmaMaxRdAtomic;
        if (ibv_modify_qp(qp, &rts_attr,
                          IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                          IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
            if (err_out) *err_out = "ibv_modify_qp(RTS) failed";
            return false;
        }
        return true;
    }

    bool poll_one_completion(std::string* err_out = nullptr) {
        ibv_wc wc{};
        for (;;) {
            const int ne = ibv_poll_cq(cq, 1, &wc);
            if (ne < 0) {
                if (err_out) *err_out = "ibv_poll_cq failed";
                return false;
            }
            if (ne == 0) continue;
            if (wc.status != IBV_WC_SUCCESS) {
                if (err_out) *err_out = "RDMA WC error status=" + std::to_string(static_cast<int>(wc.status));
                return false;
            }
            return true;
        }
    }
};
#endif  // KIMI_V7_ENABLE_RDMA

}  // namespace rdma
}  // namespace kimi_v7
