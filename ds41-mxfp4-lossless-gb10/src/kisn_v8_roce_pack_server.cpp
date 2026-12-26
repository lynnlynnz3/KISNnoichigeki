// SPDX-License-Identifier: MIT
// ============================================================================
// KISNnoichigeki V8 — Zero-Sudo 100GbE/200GbE RoCEv2 Exact-Pack Server (v8.2)
//   - Persistent 8-thread O_DIRECT worker pool (0 thread-spawn overhead!)
//   - Explicit in-process Tier-2 RAM CLOCK-LRU cache (--dram-cache-gib) in
//     front of O_DIRECT SSD RAID0 (avoids Linux OS pagecache folio thrashing!)
//   - Pipelined 4 MiB RDMA_WRITE directly into client staging MR; miss-path
//     cache insertion overlaps with wire DMA (0 ms added miss latency!)
//   - Supports ALL hot-XX.bin models (DS41-552B / LingSante-560B / NemoChonk-422B)
// ============================================================================
#include <arpa/inet.h>
#include <fcntl.h>
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint32_t kMagicHandshake = 0x384F524Bu;  // "KRO8"
constexpr uint32_t kMagicBatch     = 0x424F524Bu;  // "KROB"
constexpr uint32_t kMagicProbe     = 0x504F524Bu;  // "KROP"
constexpr int kMaxLayers           = 128;
constexpr size_t kStageSlotBytes   = 20u * 1024u * 1024u;
constexpr int kMaxStageSlots       = 12;
constexpr size_t kRdmaChunkBytes   = 4u * 1024u * 1024u;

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

int g_pack_fds[kMaxLayers];
uint64_t g_layer_sizes[kMaxLayers];
int g_n_valid_layers = 0;
std::string g_dev_name = "rocep97s0f0";
int g_gid_index = 3;
int g_io_threads = 8;
bool g_ram_bench_only = false;
bool g_use_pagecache = false;
double g_dram_cache_gib = 0.0;
std::atomic<uint64_t> g_total_bytes{0};
std::atomic<uint64_t> g_total_reqs{0};

// ============================================================================
// Tier-2 In-Process Server RAM CLOCK-LRU Cache (in front of O_DIRECT RAID0)
//   - Avoids Linux OS pagecache folio contention & kswapd thrashing when
//     total model pack (>200 GiB) exceeds server RAM (115 GiB).
//   - Misses read via O_DIRECT, post RDMA_WRITE immediately, and copy into
//     the RAM cache concurrently while wire DMA is in flight (0 ms penalty).
//   - Hits serve directly from Orchestra RAM at full 100GbE wire speed!
// ============================================================================
struct Tier2RamCache {
    struct SlotMeta {
        uint64_t key = 0;
        uint32_t len = 0;
        int32_t  pin_count = 0;
        bool     valid = false;
        bool     ref = false;
    };

    std::mutex mu_;
    uint64_t budget_bytes_ = 0;
    size_t slot_stride_ = 0;
    int32_t n_slots_ = 0;
    int32_t filled_ = 0;
    int32_t clock_hand_ = 0;
    uint8_t* pool_ = nullptr;
    size_t pool_bytes_ = 0;
    std::vector<SlotMeta> slots_;
    std::unordered_map<uint64_t, int32_t> map_;
    std::atomic<uint64_t> hits_{0};
    std::atomic<uint64_t> misses_{0};

    static inline uint64_t make_key(uint32_t layer_id, uint64_t file_off) {
        return (static_cast<uint64_t>(layer_id) << 48) | (file_off & 0x0000FFFFFFFFFFFFull);
    }

    void configure_gib(double gib) {
        budget_bytes_ = (gib > 0.0) ? static_cast<uint64_t>(gib * 1024.0 * 1024.0 * 1024.0) : 0ull;
    }

    bool enabled() const { return budget_bytes_ > 0; }

    bool ensure_init_locked(uint32_t item_len) {
        if (pool_ != nullptr) return true;
        if (budget_bytes_ == 0 || item_len == 0) return false;
        const size_t stride = (static_cast<size_t>(item_len) + 4095u) & ~size_t(4095u);
        const uint64_t cap = budget_bytes_ / stride;
        if (cap < 16) return false;
        const size_t total_bytes = static_cast<size_t>(cap) * stride;
        void* p = ::mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            std::perror("[ROCE-SRV-RAMCACHE] mmap failed");
            budget_bytes_ = 0;
            return false;
        }
        ::madvise(p, total_bytes, MADV_NOHUGEPAGE);
        pool_ = static_cast<uint8_t*>(p);
        pool_bytes_ = total_bytes;
        slot_stride_ = stride;
        n_slots_ = static_cast<int32_t>(cap);
        slots_.assign(static_cast<size_t>(n_slots_), SlotMeta{});
        map_.reserve(static_cast<size_t>(n_slots_) * 2u);
        std::fprintf(stderr,
                     "[ROCE-SRV-RAMCACHE] Initialized Tier-2 CLOCK-LRU RAM cache: %.2f GiB (%d slots x %.2f MiB)\n",
                     static_cast<double>(total_bytes) / (1024.0 * 1024.0 * 1024.0),
                     n_slots_,
                     static_cast<double>(stride) / (1024.0 * 1024.0));
        return true;
    }

    bool try_get(uint32_t layer_id, uint64_t file_off, uint32_t len, uint8_t* dst) {
        if (!enabled()) return false;
        const uint64_t key = make_key(layer_id, file_off);
        int32_t idx = -1;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (pool_ == nullptr) return false;
            auto it = map_.find(key);
            if (it == map_.end()) return false;
            idx = it->second;
            SlotMeta& sm = slots_[static_cast<size_t>(idx)];
            if (!sm.valid || sm.len != len) return false;
            sm.pin_count += 1;
            sm.ref = true;
        }
        std::memcpy(dst, pool_ + static_cast<size_t>(idx) * slot_stride_, len);
        {
            std::lock_guard<std::mutex> lk(mu_);
            slots_[static_cast<size_t>(idx)].pin_count -= 1;
        }
        hits_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    void insert_after_rdma_post(uint32_t layer_id, uint64_t file_off, uint32_t len, const uint8_t* src) {
        if (!enabled()) return;
        misses_.fetch_add(1, std::memory_order_relaxed);
        const uint64_t key = make_key(layer_id, file_off);
        int32_t victim = -1;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!ensure_init_locked(len) || len > slot_stride_) return;
            if (map_.find(key) != map_.end()) return;
            if (filled_ < n_slots_) {
                victim = filled_++;
            } else {
                const int32_t max_scan = n_slots_ * 2 + 16;
                for (int32_t step = 0; step < max_scan; ++step) {
                    int32_t cand = clock_hand_;
                    clock_hand_ = (clock_hand_ + 1) % n_slots_;
                    SlotMeta& sm = slots_[static_cast<size_t>(cand)];
                    if (sm.pin_count > 0) continue;
                    if (sm.ref) {
                        sm.ref = false;
                        continue;
                    }
                    victim = cand;
                    break;
                }
                if (victim < 0) return;
                SlotMeta& old_sm = slots_[static_cast<size_t>(victim)];
                if (old_sm.valid) {
                    auto old_it = map_.find(old_sm.key);
                    if (old_it != map_.end() && old_it->second == victim) {
                        map_.erase(old_it);
                    }
                }
            }
            SlotMeta& vm = slots_[static_cast<size_t>(victim)];
            vm.valid = false;
            vm.ref = true;
            vm.pin_count = 1;
            vm.key = key;
            vm.len = len;
        }
        std::memcpy(pool_ + static_cast<size_t>(victim) * slot_stride_, src, len);
        {
            std::lock_guard<std::mutex> lk(mu_);
            SlotMeta& vm = slots_[static_cast<size_t>(victim)];
            if (map_.find(key) == map_.end()) {
                vm.valid = true;
                vm.ref = false;  // Only promote to ref=true on a Tier-2 hit (prevents boot-preload pollution!)
                map_[key] = victim;
            }
            vm.pin_count -= 1;
        }
    }

    void print_stats(const char* tag) {
        if (!enabled()) return;
        const uint64_t h = hits_.load(std::memory_order_relaxed);
        const uint64_t m = misses_.load(std::memory_order_relaxed);
        const uint64_t tot = h + m;
        const double pct = (tot > 0) ? (100.0 * static_cast<double>(h) / static_cast<double>(tot)) : 0.0;
        std::lock_guard<std::mutex> lk(mu_);
        std::fprintf(stderr,
                     "[ROCE-SRV-RAMCACHE:%s] hits=%llu misses=%llu hit_rate=%.1f%% used=%d/%d slots (%.2f GiB)\n",
                     tag,
                     static_cast<unsigned long long>(h),
                     static_cast<unsigned long long>(m),
                     pct,
                     filled_,
                     n_slots_,
                     (static_cast<double>(filled_) * static_cast<double>(slot_stride_)) / (1024.0 * 1024.0 * 1024.0));
    }

    ~Tier2RamCache() {
        if (pool_) ::munmap(pool_, pool_bytes_);
    }
};

Tier2RamCache g_ram_cache;

bool send_all(int fd, const void* buf, size_t n) {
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

bool recv_all(int fd, void* buf, size_t n) {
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

bool pread_all(int fd, void* buf, size_t n, uint64_t off) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < n) {
        ssize_t r = ::pread(fd, p + done, n - done, static_cast<off_t>(off + done));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(r);
    }
    return true;
}

struct RdmaConn {
    ibv_context* ctx = nullptr;
    ibv_pd* pd = nullptr;
    ibv_cq* cq = nullptr;
    ibv_qp* qp = nullptr;
    ibv_mr* mr = nullptr;
    uint8_t* stage = nullptr;
    size_t stage_bytes = 0;
    ibv_gid local_gid{};
    uint32_t local_psn = 0x12345u;
    uint32_t client_rkey = 0;
    uint64_t client_raddr = 0;
    uint64_t client_mr_bytes = 0;

    bool init(const std::string& dev_name, int gid_idx, int n_slots) {
        int num = 0;
        ibv_device** list = ibv_get_device_list(&num);
        if (!list) return false;
        ibv_device* dev = nullptr;
        for (int i = 0; i < num; ++i) {
            if (dev_name == ibv_get_device_name(list[i])) { dev = list[i]; break; }
        }
        if (!dev) { ibv_free_device_list(list); return false; }
        ctx = ibv_open_device(dev);
        ibv_free_device_list(list);
        if (!ctx || ibv_query_gid(ctx, 1, gid_idx, &local_gid) != 0) return false;
        pd = ibv_alloc_pd(ctx);
        cq = pd ? ibv_create_cq(ctx, 256, nullptr, nullptr, 0) : nullptr;
        if (!cq) return false;
        stage_bytes = static_cast<size_t>(n_slots) * kStageSlotBytes;
        if (posix_memalign(reinterpret_cast<void**>(&stage), 4096, stage_bytes) != 0) return false;
        std::memset(stage, 0, stage_bytes);
        mr = ibv_reg_mr(pd, stage, stage_bytes, IBV_ACCESS_LOCAL_WRITE);
        if (!mr) return false;
        ibv_qp_init_attr qia{};
        qia.send_cq = cq; qia.recv_cq = cq; qia.qp_type = IBV_QPT_RC;
        qia.cap.max_send_wr = 128; qia.cap.max_recv_wr = 16; qia.cap.max_send_sge = 1; qia.cap.max_recv_sge = 1;
        qp = ibv_create_qp(pd, &qia);
        if (!qp) return false;
        ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_INIT; attr.pkey_index = 0; attr.port_num = 1;
        attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
        return ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) == 0;
    }

    bool connect_rtr_rts(const RdmaHandshake& peer, int gid_idx) {
        client_rkey = peer.rkey; client_raddr = peer.raddr; client_mr_bytes = peer.mr_bytes;
        ibv_qp_attr rtr{};
        rtr.qp_state = IBV_QPS_RTR; rtr.path_mtu = IBV_MTU_4096;
        rtr.dest_qp_num = peer.qpn; rtr.rq_psn = peer.psn;
        rtr.max_dest_rd_atomic = 16; rtr.min_rnr_timer = 12;
        rtr.ah_attr.is_global = 1; rtr.ah_attr.port_num = 1;
        rtr.ah_attr.grh.hop_limit = 64; rtr.ah_attr.grh.sgid_index = static_cast<uint8_t>(gid_idx);
        std::memcpy(rtr.ah_attr.grh.dgid.raw, peer.gid, 16);
        if (ibv_modify_qp(qp, &rtr, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                              IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) return false;
        ibv_qp_attr rts{};
        rts.qp_state = IBV_QPS_RTS; rts.timeout = 14; rts.retry_cnt = 7; rts.rnr_retry = 7;
        rts.sq_psn = local_psn; rts.max_rd_atomic = 16;
        return ibv_modify_qp(qp, &rts, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                                 IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) == 0;
    }

    bool post_rdma_write(uint8_t* local_ptr, uint64_t remote_addr, size_t len, bool signaled, uint64_t wr_id) {
        size_t off = 0;
        while (off < len) {
            const size_t chunk = std::min(kRdmaChunkBytes, len - off);
            const bool is_last = (off + chunk >= len);
            ibv_sge sge{};
            sge.addr = reinterpret_cast<uintptr_t>(local_ptr + off);
            sge.length = static_cast<uint32_t>(chunk);
            sge.lkey = mr->lkey;
            ibv_send_wr wr{};
            wr.wr_id = wr_id; wr.sg_list = &sge; wr.num_sge = 1;
            wr.opcode = IBV_WR_RDMA_WRITE;
            wr.send_flags = (signaled && is_last) ? IBV_SEND_SIGNALED : 0;
            wr.wr.rdma.remote_addr = remote_addr + off;
            wr.wr.rdma.rkey = client_rkey;
            ibv_send_wr* bad = nullptr;
            if (ibv_post_send(qp, &wr, &bad) != 0) return false;
            off += chunk;
        }
        return true;
    }

    bool wait_completions(int expected) {
        int done = 0;
        ibv_wc wcs[16];
        while (done < expected) {
            int n = ibv_poll_cq(cq, 16, wcs);
            if (n < 0) return false;
            for (int i = 0; i < n; ++i) {
                if (wcs[i].status != IBV_WC_SUCCESS) return false;
                ++done;
            }
        }
        return true;
    }

    ~RdmaConn() {
        if (qp) ibv_destroy_qp(qp);
        if (mr) ibv_dereg_mr(mr);
        if (cq) ibv_destroy_cq(cq);
        if (pd) ibv_dealloc_pd(pd);
        if (ctx) ibv_close_device(ctx);
        if (stage) std::free(stage);
    }
};

// Persistent per-connection O_DIRECT worker pool (zero thread-creation overhead!)
struct PersistentPool {
    int n_threads = 8;
    std::mutex mu;
    std::condition_variable cv_go;
    std::condition_variable cv_done;
    std::vector<std::thread> workers;
    const BatchItem* cur_items = nullptr;
    int cur_count = 0;
    RdmaConn* cur_conn = nullptr;
    std::mutex* cur_qp_mu = nullptr;
    std::atomic<int> next_idx{0};
    std::atomic<int> posted{0};
    std::atomic<bool> ok{true};
    int remaining = 0;
    uint64_t gen = 0;
    bool stop = false;

    void start(int nt) {
        n_threads = std::max(1, nt);
        workers.reserve(static_cast<size_t>(n_threads));
        for (int t = 0; t < n_threads; ++t) {
            workers.emplace_back([this]() {
                uint64_t seen_gen = 0;
                while (true) {
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_go.wait(lk, [&]() { return stop || gen != seen_gen; });
                        if (stop) return;
                        seen_gen = gen;
                    }
                    while (true) {
                        int i = next_idx.fetch_add(1, std::memory_order_relaxed);
                        if (i >= cur_count) break;
                        const auto& it = cur_items[i];
                        if (it.layer_id >= static_cast<uint32_t>(kMaxLayers) ||
                            g_pack_fds[it.layer_id] < 0 ||
                            it.length == 0 || it.length > kStageSlotBytes ||
                            it.client_raddr < cur_conn->client_raddr ||
                            (it.client_raddr - cur_conn->client_raddr) + it.length > cur_conn->client_mr_bytes) {
                            ok.store(false);
                            continue;
                        }
                        uint8_t* slot_buf = cur_conn->stage + static_cast<size_t>(i) * kStageSlotBytes;
                        bool ram_hit = false;
                        if (!g_ram_bench_only) {
                            ram_hit = g_ram_cache.try_get(it.layer_id, it.file_off, it.length, slot_buf);
                            if (!ram_hit && !pread_all(g_pack_fds[it.layer_id], slot_buf, it.length, it.file_off)) {
                                ok.store(false);
                                continue;
                            }
                        }
                        {
                            std::lock_guard<std::mutex> qlk(*cur_qp_mu);
                            if (!cur_conn->post_rdma_write(slot_buf, it.client_raddr, it.length, true, static_cast<uint64_t>(i))) {
                                ok.store(false);
                                continue;
                            }
                            posted.fetch_add(1, std::memory_order_relaxed);
                        }
                        if (!g_ram_bench_only && !ram_hit && g_ram_cache.enabled()) {
                            g_ram_cache.insert_after_rdma_post(it.layer_id, it.file_off, it.length, slot_buf);
                        }
                        g_total_bytes.fetch_add(it.length, std::memory_order_relaxed);
                    }
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (--remaining == 0) cv_done.notify_one();
                    }
                }
            });
        }
    }

    bool run_batch(const std::vector<BatchItem>& items, RdmaConn& conn, std::mutex& qp_mu) {
        {
            std::lock_guard<std::mutex> lk(mu);
            cur_items = items.data();
            cur_count = static_cast<int>(items.size());
            cur_conn = &conn;
            cur_qp_mu = &qp_mu;
            next_idx.store(0, std::memory_order_relaxed);
            posted.store(0, std::memory_order_relaxed);
            ok.store(true, std::memory_order_relaxed);
            remaining = n_threads;
            ++gen;
        }
        cv_go.notify_all();
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&]() { return remaining == 0; });
        }
        return ok.load() && conn.wait_completions(posted.load());
    }

    ~PersistentPool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_go.notify_all();
        for (auto& th : workers) th.join();
    }
};

void handle_client(int cfd) {
    int one = 1;
    ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    RdmaConn conn;
    if (!conn.init(g_dev_name, g_gid_index, kMaxStageSlots)) { ::close(cfd); return; }

    RdmaHandshake srv_hs{kMagicHandshake, conn.qp->qp_num, conn.local_psn, conn.mr->rkey,
                         reinterpret_cast<uintptr_t>(conn.stage), conn.stage_bytes, {}};
    std::memcpy(srv_hs.gid, conn.local_gid.raw, 16);
    RdmaHandshake cli_hs{};
    if (!send_all(cfd, &srv_hs, sizeof(srv_hs)) ||
        !recv_all(cfd, &cli_hs, sizeof(cli_hs)) ||
        cli_hs.magic != kMagicHandshake ||
        !conn.connect_rtr_rts(cli_hs, g_gid_index)) {
        ::close(cfd); return;
    }

    PersistentPool pool;
    pool.start(g_io_threads);
    std::mutex qp_mu;
    BatchHeader hdr{};
    std::vector<BatchItem> items;

    while (recv_all(cfd, &hdr, sizeof(hdr))) {
        if (hdr.magic == kMagicProbe) {
            ProbeReply pr{kMagicProbe, static_cast<uint32_t>(g_n_valid_layers), {}};
            std::memcpy(pr.layer_sizes, g_layer_sizes, sizeof(g_layer_sizes));
            if (!send_all(cfd, &pr, sizeof(pr))) break;
            continue;
        }
        if (hdr.magic != kMagicBatch || hdr.count == 0 || hdr.count > kMaxStageSlots) break;
        items.resize(hdr.count);
        if (!recv_all(cfd, items.data(), items.size() * sizeof(BatchItem))) break;

        const bool rdma_ok = pool.run_batch(items, conn, qp_mu);
        const uint64_t req_n = g_total_reqs.fetch_add(1, std::memory_order_relaxed) + 1;
        if ((req_n % 1000u) == 0u) g_ram_cache.print_stats("live");
        BatchReply rep{kMagicBatch, hdr.seq_id, rdma_ok ? 0u : 1u, rdma_ok ? hdr.count : 0u};
        if (!send_all(cfd, &rep, sizeof(rep))) break;
    }
    g_ram_cache.print_stats("disconnect");
    ::close(cfd);
}

}  // namespace

int main(int argc, char** argv) {
    std::string pack_dir;
    std::string host = "192.168.100.11";
    int port = 19420;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--pack-dir" && i + 1 < argc) pack_dir = argv[++i];
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (a == "--dev" && i + 1 < argc) g_dev_name = argv[++i];
        else if (a == "--gid" && i + 1 < argc) g_gid_index = std::atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) g_io_threads = std::atoi(argv[++i]);
        else if (a == "--dram-cache-gib" && i + 1 < argc) g_dram_cache_gib = std::atof(argv[++i]);
        else if (a == "--ram-bench") g_ram_bench_only = true;
        else if (a == "--pagecache") g_use_pagecache = true;
    }
    g_ram_cache.configure_gib(g_dram_cache_gib);
    if (pack_dir.empty()) {
        std::fprintf(stderr, "Usage: %s --pack-dir <dir> [--host 192.168.100.11] [--port 19420] [--dev rocep97s0f0] [--gid 3] [--threads 8] [--dram-cache-gib 80]\n", argv[0]);
        return 1;
    }
    for (int il = 0; il < kMaxLayers; ++il) {
        g_pack_fds[il] = -1; g_layer_sizes[il] = 0;
        char buf[1024];
        std::snprintf(buf, sizeof(buf), "%s/hot-%02d.bin", pack_dir.c_str(), il);
        int fd = ::open(buf, g_use_pagecache ? O_RDONLY : (O_RDONLY | O_DIRECT));
        if (fd >= 0) {
            struct stat st{};
            if (::fstat(fd, &st) == 0 && st.st_size > 0) {
                g_pack_fds[il] = fd; g_layer_sizes[il] = static_cast<uint64_t>(st.st_size); ++g_n_valid_layers;
            } else ::close(fd);
        }
    }
    if (g_n_valid_layers == 0) {
        std::fprintf(stderr, "[ROCE-SRV] FATAL: no hot-XX.bin found in %s\n", pack_dir.c_str());
        return 1;
    }
    std::fprintf(stderr, "[ROCE-SRV-v8.2] Opened %d %s layers from %s | %s:%d (dev=%s gid=%d pool=%d dram_cache=%.1fG ram_bench=%d)\n",
                 g_n_valid_layers, g_use_pagecache ? "PAGECACHE" : "O_DIRECT",
                 pack_dir.c_str(), host.c_str(), port, g_dev_name.c_str(), g_gid_index, g_io_threads,
                 g_dram_cache_gib, g_ram_bench_only ? 1 : 0);

    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    int yes = 1;
    ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    sockaddr_in addr{};
    addr.sin_family = AF_INET; addr.sin_port = htons(static_cast<uint16_t>(port));
    inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    if (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(lfd, 16) != 0) {
        std::perror("bind/listen"); return 1;
    }
    while (true) {
        int cfd = ::accept(lfd, nullptr, nullptr);
        if (cfd >= 0) std::thread(handle_client, cfd).detach();
    }
}
