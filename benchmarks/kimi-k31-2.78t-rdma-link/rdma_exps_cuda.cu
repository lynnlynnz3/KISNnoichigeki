// 100GbE RoCEv2 RDMA GPU-Resident Expert Cache for Kimi-K3.1-Pro on DGX Spark (GB10).
//
// Intercepts GGML_OP_MUL_MAT_ID on placeholder *_exps.weight tensors tagged with
// GGML_CUDA_RDMA_EXPS_MAGIC, maintains a GPU-resident CLOCK-LRU cache of whole
// (up, gate, down) expert triplets in their exact original GGUF quantization
// types (IQ1_S, IQ2_XXS, etc.), fetches cache misses from storage-node over
// 100GbE RoCEv2 RDMA in a single batched RPC per layer, and dispatches back
// into upstream ggml_cuda_mul_mat_id (mmvq / mmq_few / mmq) for bit-exact GPU
// computation.

#include "rdma_exps_cuda.h"
#include "common.cuh"

#include <arpa/inet.h>
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr const char * kDefaultHost = "10.0.0.11";
constexpr uint16_t kDefaultPort = 19880;
constexpr const char * kDefaultDev = "rocep1s0f1";
constexpr int kDefaultGidIndex = 3;
constexpr double kDefaultCacheGb = 64.0;
constexpr uint64_t kDefaultReportInterval = 200;
// R834 GCLOCK の参照カウンタ上限。1 のときは従来の 1-bit CLOCK と完全に同じ動作（opt-in）。
constexpr uint8_t kDefaultGclockMaxRef = 1;
constexpr uint8_t kMaxSupportedGclockRef = 15;
// Prefill スキャン耐性のトークン数しきい値。0 は無効（従来通り）。
// n_tokens >= prefill_scan_tokens のとき、新規 miss を ref=0 で挿入して decode の hot expert 追い出しを防ぐ。
constexpr int64_t kDefaultPrefillScanTokens = 0;
// V5 B128/B512 並列クロスワード用: 1 層あたりの Tier-1 常駐ホット expert 上限（0 は無効）。
// 大規模バッチ (n_tokens >= 16) で上位 K 件だけ ref=gclock_max_ref で保護し、残り cold tail を ref=0 にして
// プール全体の循環スキャン追い出し (0% hit) を防ぐ。
constexpr int32_t kDefaultCrosswordHotPerLayer = 0;
constexpr int64_t kCrosswordMinBatchTokens = 16;
constexpr size_t kCrosswordScratchSafetySlots = 2;
constexpr size_t kStagingBytes = 256ULL * 1024ULL * 1024ULL;
constexpr size_t kInitialMappedIdsCap = 65536;

enum ExpertWhich : int {
    WHICH_UP = 0,
    WHICH_GATE = 1,
    WHICH_DOWN = 2,
    WHICH_COUNT = 3,
};

struct __attribute__((packed)) rdma_endpoint {
    uint32_t qpn;
    uint32_t psn;
    uint8_t gid[16];
    uint64_t address;
    uint32_t rkey;
    uint32_t bytes;
};

struct __attribute__((packed)) batch_header {
    uint32_t count;
    uint32_t batch_id;
};

struct __attribute__((packed)) batch_item {
    uint32_t file_id;
    uint32_t pad;
    uint64_t file_offset;
    uint64_t bytes;
    uint64_t dst_offset;
};

struct __attribute__((packed)) batch_done {
    uint32_t batch_id;
    int32_t status;
    uint64_t total_bytes;
    uint64_t pread_ns;
    uint64_t rdma_ns;
};

static_assert(sizeof(rdma_endpoint) == 40);
static_assert(sizeof(batch_header) == 8);
static_assert(sizeof(batch_item) == 32);
static_assert(sizeof(batch_done) == 32);

struct TensorMeta {
    bool valid = false;
    uint32_t shard_id = 0;
    uint64_t file_offset = 0;
    uint64_t expert_bytes = 0;
    ggml_type type = GGML_TYPE_COUNT;
    int64_t ne0 = 0;
    int64_t ne1 = 0;
    int64_t ne2 = 0;
};

struct LayerTriplet {
    int layer_id = -1;
    int pool_id = -1;
    TensorMeta m[WHICH_COUNT];
};

struct PoolSignature {
    ggml_type type[WHICH_COUNT];
    int64_t ne0[WHICH_COUNT];
    int64_t ne1[WHICH_COUNT];
    uint64_t expert_bytes[WHICH_COUNT];

    bool operator==(const PoolSignature & o) const {
        for (int w = 0; w < WHICH_COUNT; ++w) {
            if (type[w] != o.type[w] || ne0[w] != o.ne0[w] || ne1[w] != o.ne1[w] ||
                expert_bytes[w] != o.expert_bytes[w]) {
                return false;
            }
        }
        return true;
    }
};

struct CachePool {
    PoolSignature sig{};
    int n_layers = 0;
    int64_t max_experts_per_layer = 0;
    size_t n_slots = 0;
    uint64_t triplet_bytes = 0;

    uint8_t * d_buf[WHICH_COUNT] = {nullptr, nullptr, nullptr};

    std::vector<uint64_t> slot_key;
    std::vector<uint8_t> slot_ref;
    std::vector<uint64_t> slot_pin_epoch;
    std::unordered_map<uint64_t, int32_t> key_to_slot;
    size_t clock_hand = 0;
    size_t scratch_hand = 0;
};

struct TensorLookup {
    int layer_id = -1;
    int which = -1;
};

static inline uint64_t make_expert_key(int layer_id, int32_t expert_id) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(layer_id)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(expert_id));
}

static inline uint64_t now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

static bool send_all(int fd, const void * src, size_t n) {
    const auto * p = static_cast<const uint8_t *>(src);
    while (n > 0) {
        const ssize_t w = send(fd, p, n, MSG_NOSIGNAL);
        if (w <= 0) {
            return false;
        }
        p += w;
        n -= static_cast<size_t>(w);
    }
    return true;
}

static bool recv_all(int fd, void * dst, size_t n) {
    auto * p = static_cast<uint8_t *>(dst);
    while (n > 0) {
        const ssize_t r = recv(fd, p, n, MSG_WAITALL);
        if (r <= 0) {
            return false;
        }
        p += r;
        n -= static_cast<size_t>(r);
    }
    return true;
}

struct RdmaExpsEngine {
    std::mutex mu;
    bool initialized = false;

    // RDMA transport state
    int sock_fd = -1;
    ibv_context * ib_ctx = nullptr;
    ibv_pd * ib_pd = nullptr;
    ibv_cq * ib_cq = nullptr;
    ibv_qp * ib_qp = nullptr;
    ibv_mr * ib_mr = nullptr;
    uint8_t * staging = nullptr;
    uint32_t next_batch_id = 1;

    // Manifest and cache pools
    std::unordered_map<std::string, TensorLookup> name_map;
    std::unordered_map<int, LayerTriplet> layers;
    std::vector<CachePool> pools;

    // Reusable host/device buffers for ids remapping
    int32_t * h_ids = nullptr;
    int32_t * h_mapped_ids = nullptr;
    int32_t * d_mapped_ids = nullptr;
    size_t ids_cap = 0;

    // Fast-path triplet coalescing state
    uint64_t step_epoch = 0;
    int last_layer = -1;
    int last_pool_id = -1;
    const void * last_ids_data = nullptr;
    int64_t last_top_k = 0;
    int64_t last_n_tokens = 0;
    size_t last_ids_nb1 = 0;
    uint32_t last_which_mask = 0;

    // Opt-in Tier-1 キャッシュ保護設定 (R834 GCLOCK + Prefill スキャン耐性 + V5 Crossword ホット保持)
    uint8_t gclock_max_ref = kDefaultGclockMaxRef;
    int64_t prefill_scan_tokens = kDefaultPrefillScanTokens;
    int32_t crossword_hot_per_layer = kDefaultCrosswordHotPerLayer;

    // Telemetry
    uint64_t report_interval = kDefaultReportInterval;
    uint64_t total_prepares = 0;
    uint64_t total_fast_hits = 0;
    uint64_t total_expert_lookups = 0;
    uint64_t total_expert_hits = 0;
    uint64_t total_expert_misses = 0;
    uint64_t total_prefill_scan_inserts = 0;
    uint64_t total_rdma_bytes = 0;
    uint64_t total_sync_ns = 0;
    uint64_t total_rdma_rpc_ns = 0;
    uint64_t total_srv_pread_ns = 0;
    uint64_t total_srv_rdma_ns = 0;
    uint64_t total_h2d_ns = 0;

    void ensure_ids_capacity(size_t need) {
        if (need <= ids_cap) {
            return;
        }
        size_t cap = std::max<size_t>(kInitialMappedIdsCap, ids_cap * 2);
        while (cap < need) {
            cap *= 2;
        }
        if (h_ids) {
            CUDA_CHECK(cudaFreeHost(h_ids));
        }
        if (h_mapped_ids) {
            CUDA_CHECK(cudaFreeHost(h_mapped_ids));
        }
        if (d_mapped_ids) {
            CUDA_CHECK(cudaFree(d_mapped_ids));
        }
        CUDA_CHECK(cudaHostAlloc(&h_ids, cap * sizeof(int32_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_mapped_ids, cap * sizeof(int32_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaMalloc(&d_mapped_ids, cap * sizeof(int32_t)));
        ids_cap = cap;
    }

    bool connect_rdma(const std::string & host, uint16_t port, const std::string & dev_name, int gid_index) {
        int n_dev = 0;
        ibv_device ** list = ibv_get_device_list(&n_dev);
        if (!list) {
            std::fprintf(stderr, "KIMI_RDMA: ibv_get_device_list failed\n");
            return false;
        }
        ibv_device * found = nullptr;
        for (int i = 0; i < n_dev; ++i) {
            if (dev_name == ibv_get_device_name(list[i])) {
                found = list[i];
                break;
            }
        }
        if (found) {
            ib_ctx = ibv_open_device(found);
        }
        ibv_free_device_list(list);
        if (!ib_ctx) {
            std::fprintf(stderr, "KIMI_RDMA: failed to open RDMA device '%s'\n", dev_name.c_str());
            return false;
        }
        ib_pd = ibv_alloc_pd(ib_ctx);
        ib_cq = ibv_create_cq(ib_ctx, 256, nullptr, nullptr, 0);
        if (!ib_pd || !ib_cq) {
            std::fprintf(stderr, "KIMI_RDMA: failed to allocate PD/CQ\n");
            return false;
        }

        ibv_gid local_gid{};
        if (ibv_query_gid(ib_ctx, 1, gid_index, &local_gid) != 0) {
            std::perror("KIMI_RDMA ibv_query_gid");
            return false;
        }

        void * buf = mmap(nullptr, kStagingBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (buf == MAP_FAILED) {
            std::perror("KIMI_RDMA mmap staging");
            return false;
        }
        std::memset(buf, 0, kStagingBytes);
        staging = static_cast<uint8_t *>(buf);

        // Register staging buffer with CUDA as pinned host memory for fast H2D copies,
        // and with ibverbs for zero-copy remote RDMA_WRITE from storage-node.
        CUDA_CHECK(cudaHostRegister(staging, kStagingBytes, cudaHostRegisterDefault));
        ib_mr = ibv_reg_mr(
            ib_pd,
            staging,
            kStagingBytes,
            IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE);
        if (!ib_mr) {
            std::perror("KIMI_RDMA ibv_reg_mr");
            return false;
        }

        ibv_qp_init_attr init{};
        init.send_cq = ib_cq;
        init.recv_cq = ib_cq;
        init.qp_type = IBV_QPT_RC;
        init.cap.max_send_wr = 64;
        init.cap.max_recv_wr = 4;
        init.cap.max_send_sge = 1;
        init.cap.max_recv_sge = 1;
        ib_qp = ibv_create_qp(ib_pd, &init);
        if (!ib_qp) {
            std::perror("KIMI_RDMA ibv_create_qp");
            return false;
        }
        const uint32_t local_psn = ib_qp->qp_num & 0x00ffffffU;

        sock_fd = socket(AF_INET, SOCK_STREAM, 0);
        if (sock_fd < 0) {
            std::perror("KIMI_RDMA socket");
            return false;
        }
        int one = 1;
        setsockopt(sock_fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1 ||
            connect(sock_fd, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr)) != 0) {
            std::fprintf(stderr, "KIMI_RDMA: failed to connect to %s:%u (%s)\n",
                         host.c_str(), port, std::strerror(errno));
            return false;
        }

        rdma_endpoint local_ep{};
        local_ep.qpn = ib_qp->qp_num;
        local_ep.psn = local_psn;
        std::memcpy(local_ep.gid, local_gid.raw, 16);
        local_ep.address = reinterpret_cast<uint64_t>(ib_mr->addr);
        local_ep.rkey = ib_mr->rkey;
        local_ep.bytes = static_cast<uint32_t>(kStagingBytes);

        if (!send_all(sock_fd, &local_ep, sizeof(local_ep))) {
            std::fprintf(stderr, "KIMI_RDMA: handshake send failed\n");
            return false;
        }
        rdma_endpoint remote_ep{};
        if (!recv_all(sock_fd, &remote_ep, sizeof(remote_ep))) {
            std::fprintf(stderr, "KIMI_RDMA: handshake recv failed\n");
            return false;
        }

        ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_INIT;
        attr.port_num = 1;
        attr.pkey_index = 0;
        attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
        if (ibv_modify_qp(ib_qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
            std::perror("KIMI_RDMA ibv_modify_qp INIT");
            return false;
        }

        attr = {};
        attr.qp_state = IBV_QPS_RTR;
        attr.path_mtu = IBV_MTU_4096;
        attr.dest_qp_num = remote_ep.qpn;
        attr.rq_psn = remote_ep.psn;
        attr.max_dest_rd_atomic = 1;
        attr.min_rnr_timer = 1;
        attr.ah_attr.is_global = 1;
        std::memcpy(attr.ah_attr.grh.dgid.raw, remote_ep.gid, 16);
        attr.ah_attr.grh.hop_limit = 1;
        attr.ah_attr.grh.sgid_index = gid_index;
        attr.ah_attr.port_num = 1;
        if (ibv_modify_qp(
                ib_qp,
                &attr,
                IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                    IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
            std::perror("KIMI_RDMA ibv_modify_qp RTR");
            return false;
        }

        attr = {};
        attr.qp_state = IBV_QPS_RTS;
        attr.timeout = 14;
        attr.retry_cnt = 7;
        attr.rnr_retry = 7;
        attr.sq_psn = local_psn;
        attr.max_rd_atomic = 1;
        if (ibv_modify_qp(
                ib_qp,
                &attr,
                IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                    IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
            std::perror("KIMI_RDMA ibv_modify_qp RTS");
            return false;
        }

        const uint8_t ack = 1;
        if (!send_all(sock_fd, &ack, 1)) {
            std::fprintf(stderr, "KIMI_RDMA: RTS ack send failed\n");
            return false;
        }
        std::fprintf(
            stderr,
            "KIMI_RDMA: connected to %s:%u dev=%s gid=%d staging=%zu MiB remote_qpn=%u\n",
            host.c_str(),
            port,
            dev_name.c_str(),
            gid_index,
            kStagingBytes / (1024ULL * 1024ULL),
            remote_ep.qpn);
        return true;
    }

    bool load_manifest_and_allocate(const std::string & path, double cache_gb) {
        std::ifstream in(path);
        if (!in.is_open()) {
            std::fprintf(stderr, "KIMI_RDMA: cannot open manifest '%s'\n", path.c_str());
            return false;
        }
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') {
                continue;
            }
            std::istringstream ss(line);
            std::string name, type_name;
            uint32_t shard_id = 0;
            uint64_t file_offset = 0, n_bytes = 0, expert_bytes = 0;
            int type_id = 0;
            int64_t ne0 = 0, ne1 = 0, ne2 = 0;
            if (!(ss >> name >> shard_id >> file_offset >> n_bytes >> type_id >> type_name >> ne0 >> ne1 >> ne2 >> expert_bytes)) {
                continue;
            }

            // Parse "blk.<layer>.ffn_<which>_exps.weight"
            int layer_id = -1;
            int which = -1;
            if (name.rfind("blk.", 0) == 0) {
                const size_t dot2 = name.find('.', 4);
                if (dot2 != std::string::npos) {
                    layer_id = std::atoi(name.substr(4, dot2 - 4).c_str());
                    const std::string rest = name.substr(dot2 + 1);
                    if (rest == "ffn_up_exps.weight") {
                        which = WHICH_UP;
                    } else if (rest == "ffn_gate_exps.weight") {
                        which = WHICH_GATE;
                    } else if (rest == "ffn_down_exps.weight") {
                        which = WHICH_DOWN;
                    }
                }
            }
            if (layer_id < 0 || which < 0) {
                std::fprintf(stderr, "KIMI_RDMA: ignoring unrecognized manifest tensor '%s'\n", name.c_str());
                continue;
            }

            LayerTriplet & lt = layers[layer_id];
            lt.layer_id = layer_id;
            TensorMeta & tm = lt.m[which];
            tm.valid = true;
            tm.shard_id = shard_id;
            tm.file_offset = file_offset;
            tm.expert_bytes = expert_bytes;
            tm.type = static_cast<ggml_type>(type_id);
            tm.ne0 = ne0;
            tm.ne1 = ne1;
            tm.ne2 = ne2;

            name_map[name] = {layer_id, which};
        }

        if (layers.empty()) {
            std::fprintf(stderr, "KIMI_RDMA: manifest '%s' contained no layer triplets\n", path.c_str());
            return false;
        }

        // Group layers into pools by exact triplet signature.
        for (auto & kv : layers) {
            LayerTriplet & lt = kv.second;
            for (int w = 0; w < WHICH_COUNT; ++w) {
                if (!lt.m[w].valid) {
                    std::fprintf(stderr, "KIMI_RDMA: incomplete triplet at layer %d\n", lt.layer_id);
                    return false;
                }
            }
            PoolSignature sig{};
            for (int w = 0; w < WHICH_COUNT; ++w) {
                sig.type[w] = lt.m[w].type;
                sig.ne0[w] = lt.m[w].ne0;
                sig.ne1[w] = lt.m[w].ne1;
                sig.expert_bytes[w] = lt.m[w].expert_bytes;
            }
            int found_pool = -1;
            for (size_t p = 0; p < pools.size(); ++p) {
                if (pools[p].sig == sig) {
                    found_pool = static_cast<int>(p);
                    break;
                }
            }
            if (found_pool < 0) {
                CachePool cp{};
                cp.sig = sig;
                cp.triplet_bytes = sig.expert_bytes[0] + sig.expert_bytes[1] + sig.expert_bytes[2];
                pools.push_back(std::move(cp));
                found_pool = static_cast<int>(pools.size() - 1);
            }
            lt.pool_id = found_pool;
            pools[found_pool].n_layers++;
            pools[found_pool].max_experts_per_layer = std::max(pools[found_pool].max_experts_per_layer, lt.m[0].ne2);
        }

        const uint64_t total_budget = static_cast<uint64_t>(cache_gb * 1024.0 * 1024.0 * 1024.0);
        uint64_t total_layer_weight = 0;
        for (const auto & p : pools) {
            total_layer_weight += static_cast<uint64_t>(p.n_layers) * p.triplet_bytes;
        }

        uint64_t allocated_total = 0;
        for (size_t pi = 0; pi < pools.size(); ++pi) {
            CachePool & p = pools[pi];
            const double share = static_cast<double>(p.n_layers) * static_cast<double>(p.triplet_bytes) /
                                 static_cast<double>(std::max<uint64_t>(1, total_layer_weight));
            const uint64_t pool_budget = static_cast<uint64_t>(share * static_cast<double>(total_budget));
            const size_t min_slots = static_cast<size_t>(std::max<int64_t>(64, p.max_experts_per_layer));
            const size_t max_possible_slots = static_cast<size_t>(p.n_layers) * static_cast<size_t>(p.max_experts_per_layer);
            size_t slots = static_cast<size_t>(pool_budget / std::max<uint64_t>(1, p.triplet_bytes));
            slots = std::max(slots, min_slots);
            slots = std::min(slots, max_possible_slots);
            p.n_slots = slots;

            for (int w = 0; w < WHICH_COUNT; ++w) {
                const size_t bytes = p.n_slots * static_cast<size_t>(p.sig.expert_bytes[w]);
                CUDA_CHECK(cudaMalloc(&p.d_buf[w], bytes));
                allocated_total += bytes;
            }
            p.slot_key.assign(p.n_slots, UINT64_MAX);
            p.slot_ref.assign(p.n_slots, 0);
            p.slot_pin_epoch.assign(p.n_slots, 0);
            p.key_to_slot.reserve(p.n_slots * 2);

            std::fprintf(
                stderr,
                "KIMI_RDMA: pool[%zu] layers=%d types=(%s,%s,%s) slots=%zu (%.2f GiB, %.1f%% of pool layers)\n",
                pi,
                p.n_layers,
                ggml_type_name(p.sig.type[0]),
                ggml_type_name(p.sig.type[1]),
                ggml_type_name(p.sig.type[2]),
                p.n_slots,
                static_cast<double>(p.n_slots * p.triplet_bytes) / (1024.0 * 1024.0 * 1024.0),
                100.0 * static_cast<double>(p.n_slots) / static_cast<double>(max_possible_slots));
        }

        ensure_ids_capacity(kInitialMappedIdsCap);
        std::fprintf(
            stderr,
            "KIMI_RDMA: initialized %zu MoE layers across %zu pools, total GPU cache=%.2f GiB\n",
            layers.size(),
            pools.size(),
            static_cast<double>(allocated_total) / (1024.0 * 1024.0 * 1024.0));
        return true;
    }

    void init_once() {
        if (initialized) {
            return;
        }
        const char * manifest_env = std::getenv("LLAMA_KIMI_RDMA_EXPS");
        if (!manifest_env || manifest_env[0] == '\0') {
            GGML_ABORT("KIMI_RDMA: LLAMA_KIMI_RDMA_EXPS not set");
        }
        const char * host_env = std::getenv("LLAMA_KIMI_RDMA_HOST");
        const char * port_env = std::getenv("LLAMA_KIMI_RDMA_PORT");
        const char * dev_env = std::getenv("LLAMA_KIMI_RDMA_DEV");
        const char * gid_env = std::getenv("LLAMA_KIMI_RDMA_GID");
        const char * cache_env = std::getenv("LLAMA_KIMI_RDMA_CACHE_GB");
        const char * rep_env = std::getenv("LLAMA_KIMI_RDMA_REPORT");
        const char * gclock_env = std::getenv("LLAMA_KIMI_RDMA_GCLOCK_MAX_REF");
        const char * scan_env = std::getenv("LLAMA_KIMI_RDMA_PREFILL_SCAN_TOKENS");
        const char * cw_hot_env = std::getenv("LLAMA_KIMI_RDMA_CROSSWORD_HOT_PER_LAYER");

        const std::string host = (host_env && host_env[0]) ? host_env : kDefaultHost;
        const uint16_t port = (port_env && port_env[0]) ? static_cast<uint16_t>(std::atoi(port_env)) : kDefaultPort;
        const std::string dev = (dev_env && dev_env[0]) ? dev_env : kDefaultDev;
        const int gid = (gid_env && gid_env[0]) ? std::atoi(gid_env) : kDefaultGidIndex;
        const double cache_gb = (cache_env && cache_env[0]) ? std::atof(cache_env) : kDefaultCacheGb;
        if (rep_env && rep_env[0]) {
            report_interval = static_cast<uint64_t>(std::max(1, std::atoi(rep_env)));
        }
        if (gclock_env && gclock_env[0]) {
            const int parsed_ref = std::atoi(gclock_env);
            gclock_max_ref = static_cast<uint8_t>(
                std::clamp(parsed_ref, 1, static_cast<int>(kMaxSupportedGclockRef)));
        }
        if (scan_env && scan_env[0]) {
            prefill_scan_tokens = std::max<int64_t>(0, std::atoll(scan_env));
        }
        if (cw_hot_env && cw_hot_env[0]) {
            crossword_hot_per_layer = std::max<int32_t>(0, std::atoi(cw_hot_env));
        }

        if (!load_manifest_and_allocate(manifest_env, cache_gb)) {
            GGML_ABORT("KIMI_RDMA: failed to load manifest / allocate GPU cache");
        }
        if (!connect_rdma(host, port, dev, gid)) {
            GGML_ABORT("KIMI_RDMA: failed to connect RDMA transport");
        }
        std::fprintf(
            stderr,
            "KIMI_RDMA: cache_policy gclock_max_ref=%u prefill_scan_tokens=%lld crossword_hot_per_layer=%d\n",
            static_cast<unsigned>(gclock_max_ref),
            static_cast<long long>(prefill_scan_tokens),
            crossword_hot_per_layer);
        initialized = true;
    }

    // 指定スロット範囲 [range_begin, range_end) から空き/追い出しスロットを 1 つ確保する。
    // 安全不変条件: slot_pin_epoch[idx] == step_epoch のスロットは現在層の演算が使用中のため絶対に追い出さない。
    // V5 Crossword 分離モードでは Hot 領域 [0, hot_limit) と Cold スクラッチ環 [hot_limit, n_slots) を分離し、
    // Cold ミスが Hot 領域の GCLOCK 参照カウンタを減算・追い出しするのを物理的に防ぐ。
    int32_t allocate_or_evict_slot_range(CachePool & pool, size_t range_begin, size_t range_end, size_t & hand) {
        const size_t span = range_end - range_begin;
        GGML_ASSERT(span > 0 && range_end <= pool.n_slots);
        if (hand < range_begin || hand >= range_end) {
            hand = range_begin;
        }
        const size_t max_probes = span * (static_cast<size_t>(gclock_max_ref) + 2);
        for (size_t probes = 0; probes < max_probes; ++probes) {
            const size_t idx = hand;
            hand = (hand + 1 == range_end) ? range_begin : (hand + 1);
            if (pool.slot_pin_epoch[idx] == step_epoch) {
                continue;
            }
            if (pool.slot_key[idx] == UINT64_MAX) {
                return static_cast<int32_t>(idx);
            }
            if (pool.slot_ref[idx] != 0) {
                pool.slot_ref[idx] -= 1;
                continue;
            }
            pool.key_to_slot.erase(pool.slot_key[idx]);
            pool.slot_key[idx] = UINT64_MAX;
            return static_cast<int32_t>(idx);
        }
        GGML_ABORT("KIMI_RDMA: all %zu cache slots in [%zu, %zu) pinned in single step", span, range_begin, range_end);
    }

    int32_t allocate_or_evict_slot(CachePool & pool) {
        return allocate_or_evict_slot_range(pool, 0, pool.n_slots, pool.clock_hand);
    }

    void fetch_misses_chunked(
        const LayerTriplet & lt,
        const CachePool & pool,
        const std::vector<std::pair<int32_t, int32_t>> & misses,
        cudaStream_t stream) {
        if (misses.empty()) {
            return;
        }
        const size_t max_per_chunk = std::max<size_t>(
            1, static_cast<size_t>(kStagingBytes / std::max<uint64_t>(1, pool.triplet_bytes)));

        std::vector<batch_item> items;
        items.reserve(max_per_chunk * WHICH_COUNT);

        size_t pos = 0;
        while (pos < misses.size()) {
            const size_t take = std::min(max_per_chunk, misses.size() - pos);
            items.clear();

            uint64_t staging_off = 0;
            for (size_t i = 0; i < take; ++i) {
                const int32_t exp_id = misses[pos + i].first;
                for (int w = 0; w < WHICH_COUNT; ++w) {
                    const TensorMeta & tm = lt.m[w];
                    batch_item bi{};
                    bi.file_id = tm.shard_id;
                    bi.pad = 0;
                    bi.file_offset = tm.file_offset + static_cast<uint64_t>(exp_id) * tm.expert_bytes;
                    bi.bytes = tm.expert_bytes;
                    bi.dst_offset = staging_off;
                    items.push_back(bi);
                    staging_off += tm.expert_bytes;
                }
            }

            batch_header hdr{};
            hdr.count = static_cast<uint32_t>(items.size());
            hdr.batch_id = next_batch_id++;

            const uint64_t t_rpc0 = now_ns();
            if (!send_all(sock_fd, &hdr, sizeof(hdr)) ||
                !send_all(sock_fd, items.data(), items.size() * sizeof(batch_item))) {
                GGML_ABORT("KIMI_RDMA: failed sending batch request to storage-node");
            }
            batch_done done{};
            if (!recv_all(sock_fd, &done, sizeof(done)) || done.status != 0 || done.batch_id != hdr.batch_id) {
                GGML_ABORT("KIMI_RDMA: server returned error status=%d batch_id=%u expected=%u",
                           done.status, done.batch_id, hdr.batch_id);
            }
            const uint64_t t_rpc1 = now_ns();

            total_rdma_bytes += done.total_bytes;
            total_rdma_rpc_ns += (t_rpc1 - t_rpc0);
            total_srv_pread_ns += done.pread_ns;
            total_srv_rdma_ns += done.rdma_ns;

            // Async copy landed experts from staging MR into GPU pool slots.
            const uint64_t t_h2d0 = now_ns();
            uint64_t src_off = 0;
            for (size_t i = 0; i < take; ++i) {
                const int32_t slot = misses[pos + i].second;
                for (int w = 0; w < WHICH_COUNT; ++w) {
                    const uint64_t eb = lt.m[w].expert_bytes;
                    CUDA_CHECK(cudaMemcpyAsync(
                        pool.d_buf[w] + static_cast<size_t>(slot) * static_cast<size_t>(eb),
                        staging + src_off,
                        static_cast<size_t>(eb),
                        cudaMemcpyHostToDevice,
                        stream));
                    src_off += eb;
                }
            }
            const uint64_t t_h2d1 = now_ns();
            total_h2d_ns += (t_h2d1 - t_h2d0);

            pos += take;
            if (pos < misses.size()) {
                // Must wait for H2D copies before overwriting staging_mr in the next chunk.
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
        }
    }

    void fill_fake_tensors(
        const CachePool & pool,
        const TensorMeta & tm,
        int which,
        const ggml_tensor * orig_src0,
        const ggml_tensor * orig_ids,
        ggml_tensor & fake_src0_out,
        ggml_tensor & fake_ids_out) const {
        fake_src0_out = *orig_src0;
        fake_src0_out.extra = nullptr;
        fake_src0_out.type = tm.type;
        fake_src0_out.ne[0] = tm.ne0;
        fake_src0_out.ne[1] = tm.ne1;
        fake_src0_out.ne[2] = static_cast<int64_t>(pool.n_slots);
        fake_src0_out.ne[3] = 1;
        fake_src0_out.nb[0] = ggml_type_size(tm.type);
        fake_src0_out.nb[1] = ggml_row_size(tm.type, tm.ne0);
        fake_src0_out.nb[2] = static_cast<size_t>(tm.expert_bytes);
        fake_src0_out.nb[3] = static_cast<size_t>(tm.expert_bytes) * pool.n_slots;
        fake_src0_out.data = pool.d_buf[which];

        fake_ids_out = *orig_ids;
        fake_ids_out.extra = nullptr;
        fake_ids_out.type = GGML_TYPE_I32;
        fake_ids_out.ne[0] = orig_ids->ne[0];
        fake_ids_out.ne[1] = orig_ids->ne[1];
        fake_ids_out.ne[2] = 1;
        fake_ids_out.ne[3] = 1;
        fake_ids_out.nb[0] = sizeof(int32_t);
        fake_ids_out.nb[1] = static_cast<size_t>(orig_ids->ne[0]) * sizeof(int32_t);
        fake_ids_out.nb[2] = fake_ids_out.nb[1] * static_cast<size_t>(orig_ids->ne[1]);
        fake_ids_out.nb[3] = fake_ids_out.nb[2];
        fake_ids_out.data = d_mapped_ids;
    }

    bool prepare(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * dst,
        ggml_tensor & fake_src0_out,
        ggml_tensor & fake_ids_out) {
        std::lock_guard<std::mutex> lock(mu);
        init_once();

        const ggml_tensor * src0 = dst->src[0];
        const ggml_tensor * ids = dst->src[2];
        GGML_ASSERT(ids->type == GGML_TYPE_I32);

        const auto it_name = name_map.find(src0->name);
        if (it_name == name_map.end()) {
            GGML_ABORT("KIMI_RDMA: tensor '%s' missing from manifest", src0->name);
        }
        const int layer_id = it_name->second.layer_id;
        const int which = it_name->second.which;
        const LayerTriplet & lt = layers.at(layer_id);
        CachePool & pool = pools.at(static_cast<size_t>(lt.pool_id));

        const int64_t top_k = ids->ne[0];
        const int64_t n_tokens = ids->ne[1];
        const size_t total_ids = static_cast<size_t>(top_k * n_tokens);
        const uint32_t which_bit = 1U << static_cast<uint32_t>(which);

        // Zero-sync fast path when the first matrix of this layer's triplet already
        // populated the GPU cache and mapped_ids for the exact same ids tensor.
        if (layer_id == last_layer &&
            lt.pool_id == last_pool_id &&
            ids->data == last_ids_data &&
            top_k == last_top_k &&
            n_tokens == last_n_tokens &&
            ids->nb[1] == last_ids_nb1 &&
            (last_which_mask & which_bit) == 0) {
            last_which_mask |= which_bit;
            total_fast_hits++;
            fill_fake_tensors(pool, lt.m[which], which, src0, ids, fake_src0_out, fake_ids_out);
            return true;
        }

        ensure_ids_capacity(total_ids);
        cudaStream_t stream = ctx.stream();

        const uint64_t t_sync0 = now_ns();
        const size_t row_bytes = static_cast<size_t>(top_k) * sizeof(int32_t);
        if (ids->nb[1] == row_bytes || n_tokens == 1) {
            CUDA_CHECK(cudaMemcpyAsync(h_ids, ids->data, total_ids * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        } else {
            CUDA_CHECK(cudaMemcpy2DAsync(
                h_ids, row_bytes, ids->data, ids->nb[1], row_bytes, static_cast<size_t>(n_tokens),
                cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        total_sync_ns += (now_ns() - t_sync0);

        step_epoch++;

        // 大規模 prefill バッチでは 1 層あたり数百 expert を一度きりで走査するため、
        // prefill_scan_tokens > 0 のときは新規 miss を ref=0 で入れて decode の hot expert を保護する。
        const bool is_prefill_scan = (prefill_scan_tokens > 0) && (n_tokens >= prefill_scan_tokens);

        // V5 Crossword バッチ用: プール末尾 n_layer_experts (384) 枠を専用スクラッチ環に分離し、
        // 先頭 [0, hot_limit) に各層の上位 K ホット expert を永久保護する（Cold ミスが Hot を追い出せない構造）。
        const size_t n_layer_experts = static_cast<size_t>(lt.m[0].ne2);
        const bool use_crossword_hot =
            (crossword_hot_per_layer > 0) &&
            (n_tokens >= kCrosswordMinBatchTokens) &&
            (pool.n_layers > 0) &&
            (pool.n_slots > n_layer_experts);
        const size_t hot_limit = use_crossword_hot ? (pool.n_slots - n_layer_experts) : pool.n_slots;
        std::vector<uint8_t> cw_hot_mask;
        if (use_crossword_hot) {
            const size_t raw_safe_hot = hot_limit / static_cast<size_t>(pool.n_layers);
            const size_t max_safe_hot =
                (raw_safe_hot > 1) ? (raw_safe_hot - 1) : raw_safe_hot;
            const size_t keep_k = std::min<size_t>(static_cast<size_t>(crossword_hot_per_layer), max_safe_hot);
            if (keep_k > 0) {
                std::vector<uint32_t> freq(n_layer_experts, 0);
                for (size_t i = 0; i < total_ids; ++i) {
                    const int32_t eid = h_ids[i];
                    if (eid >= 0 && static_cast<size_t>(eid) < n_layer_experts) {
                        freq[static_cast<size_t>(eid)]++;
                    }
                }
                std::vector<std::pair<uint32_t, int32_t>> ranked;
                ranked.reserve(n_layer_experts);
                for (size_t eid = 0; eid < n_layer_experts; ++eid) {
                    if (freq[eid] > 0) {
                        ranked.emplace_back(freq[eid], static_cast<int32_t>(eid));
                    }
                }
                const size_t top_n = std::min(keep_k, ranked.size());
                std::partial_sort(
                    ranked.begin(),
                    ranked.begin() + static_cast<std::ptrdiff_t>(top_n),
                    ranked.end(),
                    [](const std::pair<uint32_t, int32_t> & a, const std::pair<uint32_t, int32_t> & b) {
                        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                    });
                cw_hot_mask.assign(n_layer_experts, 0);
                for (size_t j = 0; j < top_n; ++j) {
                    cw_hot_mask[static_cast<size_t>(ranked[j].second)] = 1;
                }
            }
        }

        // First pass: pin already-cached experts so eviction cannot touch them,
        // and collect deduplicated misses.
        std::vector<int32_t> unique_misses;
        unique_misses.reserve(std::min<size_t>(total_ids, n_layer_experts));

        for (size_t i = 0; i < total_ids; ++i) {
            const int32_t exp_id = h_ids[i];
            GGML_ASSERT(exp_id >= 0 && exp_id < lt.m[0].ne2);
            const uint64_t key = make_expert_key(layer_id, exp_id);
            const auto found = pool.key_to_slot.find(key);
            if (found != pool.key_to_slot.end()) {
                const int32_t slot = found->second;
                if (pool.slot_pin_epoch[slot] != step_epoch) {
                    pool.slot_pin_epoch[slot] = step_epoch;
                    if (!cw_hot_mask.empty()) {
                        if (cw_hot_mask[static_cast<size_t>(exp_id)] != 0) {
                            pool.slot_ref[slot] = gclock_max_ref;
                        } else {
                            pool.slot_ref[slot] = std::max<uint8_t>(1, pool.slot_ref[slot]);
                        }
                    } else if (is_prefill_scan) {
                        // Prefill hit では既存の強い参照値 (2..gclock_max_ref) を落とさず最低 1 を維持する。
                        pool.slot_ref[slot] = std::max<uint8_t>(1, pool.slot_ref[slot]);
                    } else {
                        // Decode hit では GCLOCK 参照カウンタを上限まで加算し、頻出 expert を保護する。
                        const uint8_t next_ref = static_cast<uint8_t>(pool.slot_ref[slot] + 1);
                        pool.slot_ref[slot] = std::min<uint8_t>(gclock_max_ref, next_ref);
                    }
                    total_expert_lookups++;
                    total_expert_hits++;
                }
            } else {
                if (std::find(unique_misses.begin(), unique_misses.end(), exp_id) == unique_misses.end()) {
                    unique_misses.push_back(exp_id);
                }
            }
        }

        // Allocate slots for missed experts (pinned for this step).
        std::vector<std::pair<int32_t, int32_t>> misses_with_slots;
        misses_with_slots.reserve(unique_misses.size());
        for (int32_t exp_id : unique_misses) {
            const bool is_cw_hot = !cw_hot_mask.empty() && (cw_hot_mask[static_cast<size_t>(exp_id)] != 0);
            int32_t slot = -1;
            if (!cw_hot_mask.empty()) {
                if (is_cw_hot) {
                    slot = allocate_or_evict_slot_range(pool, 0, hot_limit, pool.clock_hand);
                } else {
                    slot = allocate_or_evict_slot_range(pool, hot_limit, pool.n_slots, pool.scratch_hand);
                }
            } else {
                slot = allocate_or_evict_slot(pool);
            }
            const uint64_t key = make_expert_key(layer_id, exp_id);
            pool.slot_key[slot] = key;
            if (!cw_hot_mask.empty()) {
                pool.slot_ref[slot] = is_cw_hot ? gclock_max_ref : 0;
            } else {
                pool.slot_ref[slot] = is_prefill_scan ? 0 : 1;
            }
            pool.slot_pin_epoch[slot] = step_epoch;
            pool.key_to_slot[key] = slot;
            misses_with_slots.emplace_back(exp_id, slot);
            total_expert_lookups++;
            total_expert_misses++;
            if (!cw_hot_mask.empty()) {
                if (!is_cw_hot) {
                    total_prefill_scan_inserts++;
                }
            } else if (is_prefill_scan) {
                total_prefill_scan_inserts++;
            }
        }

        // Fetch missed triplets over 100GbE RoCEv2 RDMA and copy into GPU pool slots.
        if (!misses_with_slots.empty()) {
            fetch_misses_chunked(lt, pool, misses_with_slots, stream);
        }

        // Build remapped slot IDs and upload to GPU.
        for (size_t i = 0; i < total_ids; ++i) {
            const uint64_t key = make_expert_key(layer_id, h_ids[i]);
            h_mapped_ids[i] = pool.key_to_slot.at(key);
        }
        CUDA_CHECK(cudaMemcpyAsync(
            d_mapped_ids, h_mapped_ids, total_ids * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        last_layer = layer_id;
        last_pool_id = lt.pool_id;
        last_ids_data = ids->data;
        last_top_k = top_k;
        last_n_tokens = n_tokens;
        last_ids_nb1 = ids->nb[1];
        last_which_mask = which_bit;

        total_prepares++;
        if (total_prepares % report_interval == 0) {
            const double hit_rate = total_expert_lookups > 0
                ? static_cast<double>(total_expert_hits) / static_cast<double>(total_expert_lookups)
                : 0.0;
            const double gb = static_cast<double>(total_rdma_bytes) / 1e9;
            const double rpc_s = static_cast<double>(total_rdma_rpc_ns) / 1e9;
            const double pread_s = static_cast<double>(total_srv_pread_ns) / 1e9;
            const double rdma_s = static_cast<double>(total_srv_rdma_ns) / 1e9;
            const double sync_s = static_cast<double>(total_sync_ns) / 1e9;
            const double h2d_s = static_cast<double>(total_h2d_ns) / 1e9;
            std::fprintf(
                stderr,
                "KIMI_RDMA: prep=%llu fast=%llu lookups=%llu hits=%llu misses=%llu (hit=%.3f scan_ins=%llu) "
                "xfer=%.2f GB rpc=%.2fs (%.2f GB/s) [srv_pread=%.2fs srv_rdma=%.2fs] sync=%.2fs h2d=%.2fs\n",
                static_cast<unsigned long long>(total_prepares),
                static_cast<unsigned long long>(total_fast_hits),
                static_cast<unsigned long long>(total_expert_lookups),
                static_cast<unsigned long long>(total_expert_hits),
                static_cast<unsigned long long>(total_expert_misses),
                hit_rate,
                static_cast<unsigned long long>(total_prefill_scan_inserts),
                gb,
                rpc_s,
                rpc_s > 1e-6 ? gb / rpc_s : 0.0,
                pread_s,
                rdma_s,
                sync_s,
                h2d_s);
        }

        fill_fake_tensors(pool, lt.m[which], which, src0, ids, fake_src0_out, fake_ids_out);
        return true;
    }
};

RdmaExpsEngine & get_engine() {
    static RdmaExpsEngine engine;
    return engine;
}

}  // namespace

bool ggml_cuda_rdma_exps_prepare(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * dst,
    ggml_tensor & fake_src0_out,
    ggml_tensor & fake_ids_out) {
    return get_engine().prepare(ctx, dst, fake_src0_out, fake_ids_out);
}
