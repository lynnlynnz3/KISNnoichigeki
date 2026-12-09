// 責務: storage-node 上の 100GbE RoCEv2 バッチエキスパート転送サーバー (v3: KISNnoichigeki v4 Giant-Model Link)。
//   GB10 クライアントからのバッチ要求を受け、
//   1. 明示的なスキャン耐性 Tier-2 DRAM キャッシュ (--dram-cache-gb, 2サイズクラス + 2回参照受入フィルタ + 2bit CLOCK)
//   2. 欠損分の常駐スレッドプール並列 pread (2× NVMe RAID0)
//   3. ヒット先行 & チャンク単位の非同期 IBV_WR_RDMA_WRITE パイプライン (--pipeline)
//   により、GB10 側の登録済みステージング領域へビット完全一致で転送する。
// ここでは扱わないこと:
//   モデル計算、GB10 側 Tier-1 キャッシュ置換判断、GGUF フォーマット解析（マニフェスト生成側）。
//
// Wire-protocol compatibility:
//   100% identical TCP/RDMA wire protocol to v1/v2 (batch_header / batch_item / batch_done).
//   All v3 optimizations (--dram-cache-gb, --pipeline, --admit-hits, --pipeline-chunk-items)
//   are strictly opt-in; with default flags the server behaves identically to v2.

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
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint16_t kDefaultPort = 19880;
constexpr const char * kDefaultBindHost = "10.0.0.11";
constexpr const char * kDefaultRdmaDev = "rocep97s0f0";
constexpr int kDefaultGidIndex = 3;
constexpr size_t kStagingBufferBytes = 256ULL * 1024ULL * 1024ULL;
constexpr int kDefaultIoThreadCount = 8;
constexpr uint32_t kMaxItemsPerBatch = 4096;
constexpr uint64_t kReportIntervalBatches = 500;
constexpr int kRdmaCqDepth = 1024;
constexpr uint32_t kRdmaMaxSendWr = 1024;
constexpr uint32_t kRdmaMaxRecvWr = 4;
constexpr uint8_t kRdmaPortNumber = 1;
constexpr uint8_t kRdmaQpTimeout = 14;
constexpr uint8_t kRdmaQpRetryCount = 7;
constexpr uint8_t kRdmaQpRnrRetryCount = 7;
constexpr uint8_t kRdmaMinRnrTimer = 1;
constexpr uint8_t kRdmaHopLimit = 1;
constexpr uint32_t kRdmaPsnMask = 0x00ffffffU;
constexpr int kTcpListenBacklog = 4;
constexpr uint8_t kHandshakeAckExpected = 1;
constexpr double kNanosecondsPerSecond = 1e9;
constexpr double kBytesPerGigabyte = 1e9;
constexpr uint64_t kBytesPerGibibyte = 1024ULL * 1024ULL * 1024ULL;
constexpr double kMinValidDurationSeconds = 1e-6;

// Tier-2 DRAM キャッシュ定数 (Kimi-K3.1-Pro KLX-IQ1_S テンソル実寸に最適化)。
// up/gate = 2,150,400 B (IQ1_S), down = 2,838,528 B (IQ2_XXS) を 96〜98% の充填率で収容する 2 サイズクラス。
constexpr size_t kSmallSlotBytes = 2228224ULL;   // 2.125 MiB (IQ1_S gate/up 用)
constexpr size_t kLargeSlotBytes = 2883584ULL;   // 2.750 MiB (IQ2_XXS down 用)
constexpr double kSmallBucketMemoryFraction = 0.60;
constexpr uint8_t kClockMaxRefCount = 3;
constexpr uint8_t kDefaultAdmitHitsThreshold = 2;
constexpr uint8_t kMaxTouchCount = 255;

// パイプライン RDMA 投稿定数。
// SQ 深さ (1024) に対して未完了シグナル数を 16 以下に抑えることで SQ/CQ 溢れを構造的に防ぐ。
constexpr size_t kDefaultPipelineChunkItems = 24;
constexpr uint32_t kSignalIntervalWr = 16;
constexpr uint32_t kMaxInFlightSignaledWr = 16;

// O_DIRECT 読み出し用定数 (4 KiB 境界アラインメント)。
constexpr size_t kDirectAlignBytes = 4096ULL;
constexpr size_t kDirectScratchBytes = 4ULL * 1024ULL * 1024ULL;
constexpr size_t kDefaultScanBatchThreshold = 96;
constexpr size_t kPageStrideBytes = 4096ULL;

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

struct shard_file {
    std::string path;
    int fd = -1;         // Buffered O_RDONLY (fallback for EOF tail / non-O_DIRECT mode)
    int fd_direct = -1;  // O_RDONLY | O_DIRECT (zero OS page cache pollution when --o-direct is enabled)
    uint64_t size = 0;
};

struct ItemKey {
    uint32_t file_id = 0;
    uint64_t file_offset = 0;
    uint64_t bytes = 0;

    bool operator==(const ItemKey & other) const {
        return file_id == other.file_id && file_offset == other.file_offset && bytes == other.bytes;
    }
};

struct ItemKeyHash {
    size_t operator()(const ItemKey & k) const noexcept {
        uint64_t h = static_cast<uint64_t>(k.file_id) * 0x9e3779b97f4a7c15ULL;
        h ^= k.file_offset + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= k.bytes + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return static_cast<size_t>(h);
    }
};

struct RdmaRange {
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

struct WorkerTask {
    bool is_hit = false;
    uint32_t file_id = 0;
    uint64_t file_offset = 0;
    uint64_t bytes = 0;
    uint64_t dst_offset = 0;
    const uint8_t * hit_src = nullptr;
    uint8_t * admit_dst = nullptr;
    int admit_bucket = -1;
    size_t admit_slot = 0;
    ItemKey key{};
};

uint64_t now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

bool send_all(int fd, const void * src, size_t n) {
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

bool recv_all(int fd, void * dst, size_t n) {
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

bool pread_all(int fd, uint8_t * dst, uint64_t offset, uint64_t bytes) {
    uint64_t done = 0;
    while (done < bytes) {
        const ssize_t r = pread(fd, dst + done, bytes - done, static_cast<off_t>(offset + done));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) {
                continue;
            }
            return false;
        }
        done += static_cast<uint64_t>(r);
    }
    return true;
}

// 任意の非アライン (offset, bytes) を O_DIRECT で安全に読み出す。
// アライン前後の余白をワーカー専有の 4 KiB アライン済みスクラッチ領域へ読み込み、
// 正確に [head_pad .. head_pad + bytes) だけを dst へコピーするためビット完全一致を保証する。
bool pread_shard_item(
    const shard_file & shard,
    uint8_t * scratch_aligned,
    uint8_t * dst,
    uint64_t offset,
    uint64_t bytes,
    bool use_direct) {
    if (!use_direct || shard.fd_direct < 0 || scratch_aligned == nullptr) {
        return pread_all(shard.fd, dst, offset, bytes);
    }
    const uint64_t aligned_off = offset & ~(kDirectAlignBytes - 1ULL);
    const uint64_t head_pad = offset - aligned_off;
    const uint64_t aligned_len =
        ((head_pad + bytes + kDirectAlignBytes - 1ULL) / kDirectAlignBytes) * kDirectAlignBytes;
    if (aligned_len > kDirectScratchBytes || aligned_off + aligned_len > shard.size) {
        // EOF 末尾や 4 MiB 超テンソルのみ通常のバッファ付き fd へ安全フォールバック
        return pread_all(shard.fd, dst, offset, bytes);
    }
    if (!pread_all(shard.fd_direct, scratch_aligned, aligned_off, aligned_len)) {
        return false;
    }
    std::memcpy(dst, scratch_aligned + head_pad, bytes);
    return true;
}

// 隣接する (dst_offset, bytes) 区間を結合し、IBV_WR_RDMA_WRITE 発行回数を最小化する。
std::vector<RdmaRange> coalesce_rdma_ranges(std::vector<RdmaRange> ranges) {
    if (ranges.size() <= 1) {
        return ranges;
    }
    std::sort(ranges.begin(), ranges.end(), [](const RdmaRange & a, const RdmaRange & b) {
        return a.offset < b.offset;
    });
    std::vector<RdmaRange> merged;
    merged.reserve(ranges.size());
    for (const auto & r : ranges) {
        if (r.bytes == 0) {
            continue;
        }
        if (!merged.empty() && merged.back().offset + merged.back().bytes == r.offset) {
            merged.back().bytes += r.bytes;
        } else {
            merged.push_back(r);
        }
    }
    return merged;
}

// スキャン耐性 Tier-2 ホスト DRAM キャッシュ (2サイズクラス + 参照回数フィルタ + 2bit CLOCK)。
// 所有権とスレッド安全性:
//   - メタデータ (key_to_slot_, slot_pin_epoch_, clock_hand_, touch_counts_) は単一の接続スレッドのみが
//     ワーカー実行前後に更新する。
//   - バッチ開始時に全ヒットスロットへ batch_epoch_ を刻印してピン留めするため、同一バッチ内のミス受入が
//     ヒット読み込み中のスロットを上書きすることは絶対に起きない。
//   - 新規受入スロットは I/O 成功後に commit_admitted_slot() で初めて key_to_slot_ へ公開する。
class Tier2DramCache {
public:
    Tier2DramCache(uint64_t total_budget_bytes, uint8_t admit_hits_threshold)
        : admit_hits_threshold_(std::max<uint8_t>(1, admit_hits_threshold)) {
        if (total_budget_bytes == 0) {
            return;
        }
        const uint64_t small_budget =
            static_cast<uint64_t>(static_cast<double>(total_budget_bytes) * kSmallBucketMemoryFraction);
        const uint64_t large_budget = total_budget_bytes - small_budget;
        init_bucket(buckets_[0], small_budget, kSmallSlotBytes);
        init_bucket(buckets_[1], large_budget, kLargeSlotBytes);
        enabled_ = (buckets_[0].capacity > 0 || buckets_[1].capacity > 0);
    }

    ~Tier2DramCache() {
        for (auto & b : buckets_) {
            if (b.arena) {
                munmap(b.arena, b.arena_bytes);
                b.arena = nullptr;
            }
        }
    }

    Tier2DramCache(const Tier2DramCache &) = delete;
    Tier2DramCache & operator=(const Tier2DramCache &) = delete;

    bool enabled() const { return enabled_; }
    size_t small_capacity() const { return buckets_[0].capacity; }
    size_t large_capacity() const { return buckets_[1].capacity; }

    // 起動時に全ページを並列で 1 回タッチして実メモリを確保する。
    // 推論中にページフォールトやカーネルのメモリ圧縮ストールが発生するのを防ぐ。
    void prefault_parallel(int thread_count) {
        if (!enabled_) {
            return;
        }
        const int n = std::max(1, thread_count);
        for (auto & b : buckets_) {
            if (!b.arena || b.arena_bytes == 0) {
                continue;
            }
            std::vector<std::thread> workers;
            workers.reserve(static_cast<size_t>(n));
            const size_t chunk = (b.arena_bytes + static_cast<size_t>(n) - 1ULL) / static_cast<size_t>(n);
            for (int t = 0; t < n; ++t) {
                const size_t begin = static_cast<size_t>(t) * chunk;
                const size_t end = std::min(b.arena_bytes, begin + chunk);
                if (begin >= end) {
                    continue;
                }
                workers.emplace_back([ptr = b.arena, begin, end]() {
                    for (size_t off = begin; off < end; off += kPageStrideBytes) {
                        ptr[off] = 0;
                    }
                });
            }
            for (auto & w : workers) {
                w.join();
            }
        }
    }

    void begin_batch() {
        batch_epoch_++;
    }

    // ヒット時はスロットを現バッチでピン留めして読み出し元ポインタを返す。ミス時は nullptr。
    const uint8_t * lookup_and_pin(const ItemKey & key) {
        if (!enabled_) {
            return nullptr;
        }
        const int bidx = select_bucket(key.bytes);
        if (bidx < 0) {
            return nullptr;
        }
        Bucket & b = buckets_[bidx];
        const auto it = b.key_to_slot.find(key);
        if (it == b.key_to_slot.end()) {
            return nullptr;
        }
        const size_t slot = it->second;
        b.slot_pin_epoch[slot] = batch_epoch_;
        if (b.slot_ref[slot] < kClockMaxRefCount) {
            b.slot_ref[slot]++;
        }
        return b.arena + slot * b.slot_bytes;
    }

    // ミス項目に対して受入スロットを予約する。
    // is_scan_batch=false (通常の decode ステップ) では 1 回目から即受入して素早く温め、
    // is_scan_batch=true (巨大な prefill スキャン) のみ admit_hits_threshold_ でホット追い出しを防ぐ。
    uint8_t * reserve_slot_for_miss(const ItemKey & key, bool is_scan_batch, int & out_bucket, size_t & out_slot) {
        out_bucket = -1;
        out_slot = 0;
        if (!enabled_) {
            return nullptr;
        }
        const int bidx = select_bucket(key.bytes);
        if (bidx < 0) {
            return nullptr;
        }
        Bucket & b = buckets_[bidx];
        if (b.capacity == 0) {
            return nullptr;
        }

        // 参照回数を記録 (満杯時のスキャン耐性フィルタ用)
        uint8_t & touches = b.touch_counts[key];
        if (touches < kMaxTouchCount) {
            touches++;
        }

        // 1. 未使用スロットがあれば即割り当て (ウォームアップ期)
        if (b.used_slots < b.capacity) {
            const size_t slot = b.used_slots++;
            b.slot_pin_epoch[slot] = batch_epoch_;
            b.slot_valid[slot] = false;
            b.slot_ref[slot] = 1;
            out_bucket = bidx;
            out_slot = slot;
            return b.arena + slot * b.slot_bytes;
        }

        // 2. 満杯時: 巨大スキャンバッチのみ 1 回限りの冷たい項目によるホット追い出しを防ぐ
        const uint8_t req_hits = is_scan_batch ? admit_hits_threshold_ : 1;
        if (touches < req_hits) {
            return nullptr;
        }

        // 3. 2bit CLOCK により現バッチ未ピン留めの冷たいスロットを探索して追い出す
        const size_t max_scans = b.capacity * (static_cast<size_t>(kClockMaxRefCount) + 2ULL);
        for (size_t step = 0; step < max_scans; ++step) {
            const size_t slot = b.clock_hand;
            b.clock_hand = (b.clock_hand + 1) % b.capacity;
            if (b.slot_pin_epoch[slot] == batch_epoch_) {
                continue;
            }
            if (b.slot_ref[slot] > 0) {
                b.slot_ref[slot]--;
                continue;
            }
            if (b.slot_valid[slot]) {
                b.key_to_slot.erase(b.slot_key[slot]);
                b.slot_valid[slot] = false;
            }
            b.slot_pin_epoch[slot] = batch_epoch_;
            b.slot_ref[slot] = 1;
            out_bucket = bidx;
            out_slot = slot;
            return b.arena + slot * b.slot_bytes;
        }
        return nullptr;
    }

    // pread + キャッシュ書き込みが成功した後にスロットを可視化する。
    void commit_admitted_slot(int bidx, size_t slot, const ItemKey & key) {
        if (bidx < 0 || bidx >= 2) {
            return;
        }
        Bucket & b = buckets_[bidx];
        // 同一バッチ内で重複キーが万一来た場合に古い登録を残さない
        const auto existing = b.key_to_slot.find(key);
        if (existing != b.key_to_slot.end()) {
            b.slot_valid[existing->second] = false;
        }
        b.slot_key[slot] = key;
        b.slot_valid[slot] = true;
        b.slot_ref[slot] = 1;
        b.key_to_slot[key] = slot;
    }

private:
    struct Bucket {
        uint8_t * arena = nullptr;
        size_t arena_bytes = 0;
        size_t slot_bytes = 0;
        size_t capacity = 0;
        size_t used_slots = 0;
        size_t clock_hand = 0;
        std::vector<ItemKey> slot_key;
        std::vector<bool> slot_valid;
        std::vector<uint8_t> slot_ref;
        std::vector<uint64_t> slot_pin_epoch;
        std::unordered_map<ItemKey, size_t, ItemKeyHash> key_to_slot;
        std::unordered_map<ItemKey, uint8_t, ItemKeyHash> touch_counts;
    };

    static int select_bucket(uint64_t bytes) {
        if (bytes == 0 || bytes > kLargeSlotBytes) {
            return -1;
        }
        return (bytes <= kSmallSlotBytes) ? 0 : 1;
    }

    static void init_bucket(Bucket & b, uint64_t budget_bytes, size_t slot_bytes) {
        const size_t cap = static_cast<size_t>(budget_bytes / slot_bytes);
        if (cap == 0) {
            return;
        }
        const size_t bytes = cap * slot_bytes;
        void * p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            std::perror("mmap Tier2DramCache bucket");
            return;
        }
        // NOTE: MADV_HUGEPAGE は 80 GiB 級確保時に Linux kswapd / THP コンパクション遅延を
        // 誘発したため使用せず、通常 4 KiB ページを起動時 prefault_parallel() で確定確保する。
        b.arena = static_cast<uint8_t *>(p);
        b.arena_bytes = bytes;
        b.slot_bytes = slot_bytes;
        b.capacity = cap;
        b.slot_key.resize(cap);
        b.slot_valid.assign(cap, false);
        b.slot_ref.assign(cap, 0);
        b.slot_pin_epoch.assign(cap, 0);
        b.key_to_slot.reserve(cap * 2);
        b.touch_counts.reserve(cap * 4);
    }

    Bucket buckets_[2];
    uint8_t admit_hits_threshold_ = kDefaultAdmitHitsThreshold;
    uint64_t batch_epoch_ = 0;
    bool enabled_ = false;
};

struct rdma_ctx {
    ibv_context * ctx = nullptr;
    ibv_pd * pd = nullptr;
    ibv_cq * cq = nullptr;
    ibv_qp * qp = nullptr;
    ibv_mr * mr = nullptr;
    uint8_t * staging = nullptr;
    ibv_gid gid{};
    uint32_t psn = 0;
    int gid_index = kDefaultGidIndex;
    uint8_t port = 1;

    void destroy_qp() {
        if (qp) {
            ibv_destroy_qp(qp);
            qp = nullptr;
        }
    }

    void close_all() {
        destroy_qp();
        if (mr) {
            ibv_dereg_mr(mr);
            mr = nullptr;
        }
        if (staging) {
            munmap(staging, kStagingBufferBytes);
            staging = nullptr;
        }
        if (cq) {
            ibv_destroy_cq(cq);
            cq = nullptr;
        }
        if (pd) {
            ibv_dealloc_pd(pd);
            pd = nullptr;
        }
        if (ctx) {
            ibv_close_device(ctx);
            ctx = nullptr;
        }
    }
};

bool rdma_init_device(rdma_ctx & r, const std::string & dev_name, int gid_index) {
    int n_dev = 0;
    ibv_device ** list = ibv_get_device_list(&n_dev);
    if (!list) {
        std::perror("ibv_get_device_list");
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
        r.ctx = ibv_open_device(found);
    }
    ibv_free_device_list(list);
    if (!r.ctx) {
        std::fprintf(stderr, "RDMA device '%s' not found or open failed\n", dev_name.c_str());
        return false;
    }
    r.gid_index = gid_index;
    r.port = kRdmaPortNumber;
    r.pd = ibv_alloc_pd(r.ctx);
    r.cq = ibv_create_cq(r.ctx, kRdmaCqDepth, nullptr, nullptr, 0);
    if (!r.pd || !r.cq) {
        std::fprintf(stderr, "Failed to allocate RDMA PD or CQ\n");
        return false;
    }
    if (ibv_query_gid(r.ctx, r.port, gid_index, &r.gid) != 0) {
        std::perror("ibv_query_gid");
        return false;
    }

    void * buf = mmap(nullptr, kStagingBufferBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (buf == MAP_FAILED) {
        std::perror("mmap staging");
        return false;
    }
    std::memset(buf, 0, kStagingBufferBytes);
    r.staging = static_cast<uint8_t *>(buf);
    r.mr = ibv_reg_mr(
        r.pd,
        r.staging,
        kStagingBufferBytes,
        IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE);
    if (!r.mr) {
        std::perror("ibv_reg_mr");
        return false;
    }
    return true;
}

bool rdma_create_and_activate_qp(rdma_ctx & r, const rdma_endpoint & remote, rdma_endpoint & local_out) {
    r.destroy_qp();
    ibv_qp_init_attr init{};
    init.send_cq = r.cq;
    init.recv_cq = r.cq;
    init.qp_type = IBV_QPT_RC;
    init.cap.max_send_wr = kRdmaMaxSendWr;
    init.cap.max_recv_wr = kRdmaMaxRecvWr;
    init.cap.max_send_sge = 1;
    init.cap.max_recv_sge = 1;
    r.qp = ibv_create_qp(r.pd, &init);
    if (!r.qp) {
        std::perror("ibv_create_qp");
        return false;
    }
    r.psn = r.qp->qp_num & kRdmaPsnMask;

    local_out = {};
    local_out.qpn = r.qp->qp_num;
    local_out.psn = r.psn;
    std::memcpy(local_out.gid, r.gid.raw, 16);
    local_out.address = reinterpret_cast<uint64_t>(r.mr->addr);
    local_out.rkey = r.mr->rkey;
    local_out.bytes = static_cast<uint32_t>(kStagingBufferBytes);

    ibv_qp_attr attr{};
    attr.qp_state = IBV_QPS_INIT;
    attr.port_num = r.port;
    attr.pkey_index = 0;
    attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
    if (ibv_modify_qp(r.qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
        std::perror("ibv_modify_qp INIT");
        return false;
    }

    attr = {};
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = IBV_MTU_4096;
    attr.dest_qp_num = remote.qpn;
    attr.rq_psn = remote.psn;
    attr.max_dest_rd_atomic = 1;
    attr.min_rnr_timer = kRdmaMinRnrTimer;
    attr.ah_attr.is_global = 1;
    std::memcpy(attr.ah_attr.grh.dgid.raw, remote.gid, 16);
    attr.ah_attr.grh.hop_limit = kRdmaHopLimit;
    attr.ah_attr.grh.sgid_index = r.gid_index;
    attr.ah_attr.port_num = r.port;
    if (ibv_modify_qp(
            r.qp,
            &attr,
            IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
        std::perror("ibv_modify_qp RTR");
        return false;
    }

    attr = {};
    attr.qp_state = IBV_QPS_RTS;
    attr.timeout = kRdmaQpTimeout;
    attr.retry_cnt = kRdmaQpRetryCount;
    attr.rnr_retry = kRdmaQpRnrRetryCount;
    attr.sq_psn = r.psn;
    attr.max_rd_atomic = 1;
    if (ibv_modify_qp(
            r.qp,
            &attr,
            IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
        std::perror("ibv_modify_qp RTS");
        return false;
    }
    return true;
}

// 非同期 RDMA パイプライン送信ヘルパー。
// RC QP の順序保証を利用し、複数チャンクを順次 ibv_post_send したあと
// drain_all() で全シグナル完了を確認することで、batch_done 返却時のバイト完全一致を保証する。
class RdmaBatchSender {
public:
    RdmaBatchSender(rdma_ctx & r, const rdma_endpoint & remote, uint64_t base_wr_id)
        : r_(r), remote_(remote), next_wr_id_(base_wr_id) {}

    bool post_ranges(const std::vector<RdmaRange> & ranges, bool force_signal_last) {
        for (size_t i = 0; i < ranges.size(); ++i) {
            const auto & seg = ranges[i];
            if (seg.bytes == 0) {
                continue;
            }
            const bool is_last = (i + 1 == ranges.size());
            const bool signal =
                (force_signal_last && is_last) || (unsignaled_count_ + 1 >= kSignalIntervalWr);
            if (!post_one(seg.offset, seg.bytes, signal)) {
                return false;
            }
            if (in_flight_signaled_ >= kMaxInFlightSignaledWr) {
                if (!poll_one()) {
                    return false;
                }
            }
        }
        return true;
    }

    bool drain_all() {
        // 最後の WR が未シグナルなら 0-byte RDMA_WRITE シグナルで RC QP 上の先行全書き込み完了を保証する。
        if (unsignaled_count_ > 0) {
            if (!post_one(0, 0, true)) {
                return false;
            }
        }
        while (in_flight_signaled_ > 0) {
            if (!poll_one()) {
                return false;
            }
        }
        return true;
    }

private:
    bool post_one(uint64_t offset, uint64_t bytes, bool signal) {
        ibv_sge sge{};
        sge.addr = reinterpret_cast<uint64_t>(r_.staging + offset);
        sge.length = static_cast<uint32_t>(bytes);
        sge.lkey = r_.mr->lkey;

        ibv_send_wr wr{};
        wr.wr_id = next_wr_id_++;
        wr.sg_list = bytes > 0 ? &sge : nullptr;
        wr.num_sge = bytes > 0 ? 1 : 0;
        wr.opcode = IBV_WR_RDMA_WRITE;
        wr.send_flags = signal ? IBV_SEND_SIGNALED : 0;
        wr.wr.rdma.remote_addr = remote_.address + offset;
        wr.wr.rdma.rkey = remote_.rkey;

        ibv_send_wr * bad_wr = nullptr;
        if (ibv_post_send(r_.qp, &wr, &bad_wr) != 0) {
            std::perror("ibv_post_send");
            return false;
        }
        if (signal) {
            unsignaled_count_ = 0;
            in_flight_signaled_++;
        } else {
            unsignaled_count_++;
        }
        return true;
    }

    bool poll_one() {
        for (;;) {
            ibv_wc wc{};
            const int n = ibv_poll_cq(r_.cq, 1, &wc);
            if (n < 0) {
                std::perror("ibv_poll_cq");
                return false;
            }
            if (n == 0) {
                continue;
            }
            if (wc.status != IBV_WC_SUCCESS) {
                std::fprintf(
                    stderr,
                    "RDMA write failed: wr_id=%llu status=%s vendor=%u\n",
                    static_cast<unsigned long long>(wc.wr_id),
                    ibv_wc_status_str(wc.status),
                    wc.vendor_err);
                return false;
            }
            if (in_flight_signaled_ > 0) {
                in_flight_signaled_--;
            }
            return true;
        }
    }

    rdma_ctx & r_;
    const rdma_endpoint & remote_;
    uint64_t next_wr_id_ = 1;
    uint32_t unsignaled_count_ = 0;
    uint32_t in_flight_signaled_ = 0;
};

// 常駐 I/O・コピーワーカープール。
// ヒット時の DRAM->staging 高速 memcpy と、ミス時の並列 pread (+ キャッシュ受入コピー) の両方を担う。
class IoWorkerPool {
public:
    explicit IoWorkerPool(int thread_count, bool use_direct) : use_direct_(use_direct) {
        if (use_direct_) {
            main_scratch_ = alloc_direct_scratch();
        }
        const int n = std::max(1, thread_count);
        if (n <= 1) {
            return;
        }
        threads_.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            threads_.emplace_back([this]() { worker_loop(); });
        }
    }

    ~IoWorkerPool() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        cv_start_.notify_all();
        for (auto & th : threads_) {
            if (th.joinable()) {
                th.join();
            }
        }
        if (main_scratch_) {
            std::free(main_scratch_);
            main_scratch_ = nullptr;
        }
    }

    IoWorkerPool(const IoWorkerPool &) = delete;
    IoWorkerPool & operator=(const IoWorkerPool &) = delete;

    // tasks[begin_idx .. end_idx) を並列実行し、全件成功時のみ true を返す。
    bool run_range(
        const std::vector<shard_file> & shards,
        const std::vector<WorkerTask> & tasks,
        size_t begin_idx,
        size_t end_idx,
        uint8_t * dst_base) {
        if (begin_idx >= end_idx) {
            return true;
        }
        if (threads_.empty() || (end_idx - begin_idx) <= 1) {
            for (size_t i = begin_idx; i < end_idx; ++i) {
                if (!execute_one(shards, tasks[i], dst_base, main_scratch_, use_direct_)) {
                    return false;
                }
            }
            return true;
        }

        {
            std::lock_guard<std::mutex> lock(mu_);
            shards_ptr_ = &shards;
            tasks_ptr_ = &tasks;
            begin_idx_ = begin_idx;
            end_idx_ = end_idx;
            dst_base_ = dst_base;
            next_idx_.store(begin_idx, std::memory_order_relaxed);
            io_ok_.store(true, std::memory_order_relaxed);
            done_workers_ = 0;
            generation_++;
        }
        cv_start_.notify_all();

        std::unique_lock<std::mutex> lock(mu_);
        cv_done_.wait(lock, [this]() { return done_workers_ == threads_.size(); });
        return io_ok_.load(std::memory_order_relaxed);
    }

private:
    static uint8_t * alloc_direct_scratch() {
        void * ptr = nullptr;
        if (posix_memalign(&ptr, kDirectAlignBytes, kDirectScratchBytes) != 0) {
            std::fprintf(stderr, "Failed to allocate %zu B O_DIRECT scratch buffer\n", kDirectScratchBytes);
            std::exit(1);
        }
        return static_cast<uint8_t *>(ptr);
    }

    static bool execute_one(
        const std::vector<shard_file> & shards,
        const WorkerTask & t,
        uint8_t * dst_base,
        uint8_t * scratch_aligned,
        bool use_direct) {
        uint8_t * staging_dst = dst_base + t.dst_offset;
        if (t.is_hit) {
            std::memcpy(staging_dst, t.hit_src, t.bytes);
            return true;
        }
        if (!pread_shard_item(shards[t.file_id], scratch_aligned, staging_dst, t.file_offset, t.bytes, use_direct)) {
            return false;
        }
        if (t.admit_dst != nullptr) {
            std::memcpy(t.admit_dst, staging_dst, t.bytes);
        }
        return true;
    }

    void worker_loop() {
        uint8_t * scratch = use_direct_ ? alloc_direct_scratch() : nullptr;
        uint64_t seen_gen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_start_.wait(lock, [this, seen_gen]() { return stop_ || generation_ != seen_gen; });
                if (stop_) {
                    break;
                }
                seen_gen = generation_;
            }

            const auto & shards = *shards_ptr_;
            const auto & tasks = *tasks_ptr_;
            const size_t end_idx = end_idx_;
            uint8_t * dst_base = dst_base_;

            for (;;) {
                const size_t idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
                if (idx >= end_idx) {
                    break;
                }
                if (!execute_one(shards, tasks[idx], dst_base, scratch, use_direct_)) {
                    io_ok_.store(false, std::memory_order_relaxed);
                }
            }

            {
                std::lock_guard<std::mutex> lock(mu_);
                done_workers_++;
                if (done_workers_ == threads_.size()) {
                    cv_done_.notify_one();
                }
            }
        }
        if (scratch) {
            std::free(scratch);
        }
    }

    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::vector<std::thread> threads_;
    const std::vector<shard_file> * shards_ptr_ = nullptr;
    const std::vector<WorkerTask> * tasks_ptr_ = nullptr;
    size_t begin_idx_ = 0;
    size_t end_idx_ = 0;
    uint8_t * dst_base_ = nullptr;
    uint8_t * main_scratch_ = nullptr;
    bool use_direct_ = false;
    std::atomic<size_t> next_idx_{0};
    std::atomic<bool> io_ok_{true};
    uint64_t generation_ = 0;
    size_t done_workers_ = 0;
    bool stop_ = false;
};

std::vector<shard_file> open_shards(const std::string & dir, bool fadv_random, bool o_direct) {
    std::vector<std::string> paths;
    for (const auto & entry : std::filesystem::directory_iterator(dir)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        if (entry.path().extension() == ".gguf") {
            paths.push_back(entry.path().string());
        }
    }
    std::sort(paths.begin(), paths.end());
    std::vector<shard_file> out;
    out.reserve(paths.size());
    for (const auto & p : paths) {
        const int fd = open(p.c_str(), O_RDONLY);
        if (fd < 0) {
            std::fprintf(stderr, "Failed to open shard %s: %s\n", p.c_str(), std::strerror(errno));
            std::exit(1);
        }
        int fd_direct = -1;
        if (o_direct) {
            fd_direct = open(p.c_str(), O_RDONLY | O_DIRECT);
            if (fd_direct < 0) {
                std::fprintf(stderr, "Warning: O_DIRECT open failed for %s (%s), falling back to buffered\n",
                             p.c_str(), std::strerror(errno));
            }
        }
        struct stat st{};
        if (fstat(fd, &st) != 0) {
            std::perror("fstat");
            std::exit(1);
        }
        if (fadv_random) {
            if (posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM) != 0) {
                std::fprintf(stderr, "Warning: posix_fadvise(RANDOM) failed for %s\n", p.c_str());
            }
        }
        out.push_back({p, fd, fd_direct, static_cast<uint64_t>(st.st_size)});
    }
    return out;
}

// 起動前単体テスト (--self-test):
// Tier-2 キャッシュのビット一致・スキャン耐性 (2回参照フィルタ)・同一バッチ内ピン留め・RDMA 範囲結合を検証する。
bool run_self_test() {
    // 1. Range coalescing test
    {
        const auto merged = coalesce_rdma_ranges({{200, 100}, {0, 100}, {100, 100}, {500, 50}});
        if (merged.size() != 2 || merged[0].offset != 0 || merged[0].bytes != 300 ||
            merged[1].offset != 500 || merged[1].bytes != 50) {
            std::fprintf(stderr, "SELF_TEST_FAIL: coalesce_rdma_ranges mismatch\n");
            return false;
        }
    }

    // 2. Scan-resistant 2-hit admission + same-batch pinning safety test
    {
        // Budget sized for exactly 2 small slots (~4.46 MiB small, ~3.0 MiB large -> ~7.5 MiB total)
        constexpr uint64_t kTinyBudgetBytes = 8ULL * 1024ULL * 1024ULL;
        Tier2DramCache cache(kTinyBudgetBytes, /*admit_hits_threshold=*/2);
        if (!cache.enabled() || cache.small_capacity() < 2) {
            std::fprintf(stderr, "SELF_TEST_FAIL: unexpected small_capacity=%zu\n", cache.small_capacity());
            return false;
        }
        const size_t cap = cache.small_capacity();

        // Fill all small slots with hot items (keys 0..cap-1) and verify byte payloads
        cache.begin_batch();
        for (size_t i = 0; i < cap; ++i) {
            const ItemKey k{0, i * 4096ULL, 4096ULL};
            int b = -1;
            size_t slot = 0;
            uint8_t * dst = cache.reserve_slot_for_miss(k, /*is_scan_batch=*/false, b, slot);
            if (!dst) {
                std::fprintf(stderr, "SELF_TEST_FAIL: warmup slot reservation failed at %zu\n", i);
                return false;
            }
            std::memset(dst, static_cast<int>(0xA0 + i), 4096ULL);
            cache.commit_admitted_slot(b, slot, k);
        }

        // One-shot cold prefill scan (is_scan_batch=true) MUST NOT evict any hot key
        cache.begin_batch();
        for (size_t i = 0; i < 10; ++i) {
            const ItemKey cold{1, i * 4096ULL, 4096ULL};
            int b = -1;
            size_t slot = 0;
            uint8_t * dst = cache.reserve_slot_for_miss(cold, /*is_scan_batch=*/true, b, slot);
            if (dst != nullptr) {
                std::fprintf(stderr, "SELF_TEST_FAIL: 1-hit cold scan evicted hot entry\n");
                return false;
            }
        }
        for (size_t i = 0; i < cap; ++i) {
            const ItemKey k{0, i * 4096ULL, 4096ULL};
            const uint8_t * p = cache.lookup_and_pin(k);
            if (!p || p[0] != static_cast<uint8_t>(0xA0 + i) || p[4095] != static_cast<uint8_t>(0xA0 + i)) {
                std::fprintf(stderr, "SELF_TEST_FAIL: hot key %zu corrupted or evicted by 1-hit scan\n", i);
                return false;
            }
        }

        // Same-batch pinning invariant: when ALL slots are pinned as hits in this batch,
        // even a 2-hit miss MUST NOT evict any pinned hit slot!
        cache.begin_batch();
        for (size_t i = 0; i < cap; ++i) {
            const ItemKey k{0, i * 4096ULL, 4096ULL};
            if (cache.lookup_and_pin(k) == nullptr) {
                std::fprintf(stderr, "SELF_TEST_FAIL: expected hit during pin test\n");
                return false;
            }
        }
        const ItemKey promoted_cold{1, 0, 4096ULL};
        int b = -1;
        size_t slot = 0;
        if (cache.reserve_slot_for_miss(promoted_cold, /*is_scan_batch=*/true, b, slot) != nullptr) {
            std::fprintf(stderr, "SELF_TEST_FAIL: evicted a pinned slot within the same batch!\n");
            return false;
        }

        // Next batch (no longer pinned): 2nd+ touch key SHOULD now be admitted
        cache.begin_batch();
        uint8_t * dst = cache.reserve_slot_for_miss(promoted_cold, /*is_scan_batch=*/true, b, slot);
        if (dst == nullptr) {
            std::fprintf(stderr, "SELF_TEST_FAIL: eligible 2-hit key failed to admit when unpinned\n");
            return false;
        }
        std::memset(dst, 0x5A, 4096ULL);
        cache.commit_admitted_slot(b, slot, promoted_cold);
        cache.begin_batch();
        const uint8_t * verify = cache.lookup_and_pin(promoted_cold);
        if (!verify || verify[0] != 0x5A || verify[4095] != 0x5A) {
            std::fprintf(stderr, "SELF_TEST_FAIL: admitted payload mismatch\n");
            return false;
        }
    }

    // 3. O_DIRECT unaligned offset + length bit-exact read test (on /mnt/nvme0 or /tmp)
    {
        const std::string tmp_path = "/mnt/nvme0/.kimi_v4_selftest.tmp";
        constexpr size_t kFileBytes = 65536ULL;
        std::vector<uint8_t> golden(kFileBytes);
        for (size_t i = 0; i < kFileBytes; ++i) {
            golden[i] = static_cast<uint8_t>((i * 37U + 13U) & 0xFFU);
        }
        const int wfd = open(tmp_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
        if (wfd >= 0) {
            const ssize_t wr = write(wfd, golden.data(), golden.size());
            close(wfd);
            if (wr == static_cast<ssize_t>(golden.size())) {
                shard_file sf{};
                sf.path = tmp_path;
                sf.fd = open(tmp_path.c_str(), O_RDONLY);
                sf.fd_direct = open(tmp_path.c_str(), O_RDONLY | O_DIRECT);
                sf.size = kFileBytes;
                void * scratch = nullptr;
                if (posix_memalign(&scratch, kDirectAlignBytes, kDirectScratchBytes) != 0) {
                    return false;
                }
                constexpr uint64_t kUnalignedOff = 1235ULL;
                constexpr uint64_t kUnalignedLen = 19873ULL;
                std::vector<uint8_t> got(kUnalignedLen, 0);
                const bool ok = pread_shard_item(
                    sf, static_cast<uint8_t *>(scratch), got.data(), kUnalignedOff, kUnalignedLen, true);
                std::free(scratch);
                if (sf.fd >= 0) close(sf.fd);
                if (sf.fd_direct >= 0) close(sf.fd_direct);
                unlink(tmp_path.c_str());
                if (!ok || std::memcmp(got.data(), golden.data() + kUnalignedOff, kUnalignedLen) != 0) {
                    std::fprintf(stderr, "SELF_TEST_FAIL: O_DIRECT unaligned read mismatch\n");
                    return false;
                }
            } else {
                unlink(tmp_path.c_str());
            }
        }
    }

    std::fprintf(stderr, "KIMI_RDMA_V4_SELF_TEST_PASS\n");
    return true;
}

struct ServerConfig {
    std::string dir;
    std::string bind_host = kDefaultBindHost;
    uint16_t port = kDefaultPort;
    std::string dev_name = kDefaultRdmaDev;
    int gid_index = kDefaultGidIndex;
    int io_threads = kDefaultIoThreadCount;
    bool fadv_random = false;
    bool o_direct = false;
    bool sort_items = false;
    uint64_t dram_cache_gb = 0;
    uint8_t admit_hits = kDefaultAdmitHitsThreshold;
    size_t scan_batch_threshold = kDefaultScanBatchThreshold;
    bool pipeline = false;
    size_t pipeline_chunk_items = kDefaultPipelineChunkItems;
    bool self_test = false;
};

void serve_connection(
    int conn_fd,
    rdma_ctx & r,
    const std::vector<shard_file> & shards,
    IoWorkerPool & pool,
    Tier2DramCache & t2_cache,
    const ServerConfig & cfg) {
    int one = 1;
    setsockopt(conn_fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    rdma_endpoint remote{};
    if (!recv_all(conn_fd, &remote, sizeof(remote))) {
        std::fprintf(stderr, "Client disconnected during handshake\n");
        return;
    }
    rdma_endpoint local{};
    if (!rdma_create_and_activate_qp(r, remote, local)) {
        return;
    }
    if (!send_all(conn_fd, &local, sizeof(local))) {
        std::fprintf(stderr, "Failed sending local RDMA endpoint\n");
        return;
    }

    uint8_t ack = 0;
    if (!recv_all(conn_fd, &ack, 1) || ack != kHandshakeAckExpected) {
        std::fprintf(stderr, "Client disconnected or bad RTS ack=%u\n", static_cast<unsigned>(ack));
        return;
    }
    std::fprintf(
        stderr,
        "RDMA_CLIENT_CONNECTED remote_qpn=%u remote_bytes=%u MiB dram_cache_gb=%llu pipeline=%d\n",
        remote.qpn,
        remote.bytes / (1024U * 1024U),
        static_cast<unsigned long long>(cfg.dram_cache_gb),
        cfg.pipeline ? 1 : 0);

    std::vector<batch_item> items;
    std::vector<WorkerTask> hit_tasks;
    std::vector<WorkerTask> miss_tasks;
    uint64_t total_batches = 0;
    uint64_t total_bytes_all = 0;
    uint64_t total_io_ns = 0;
    uint64_t total_rdma_tail_ns = 0;
    uint64_t total_t2_hits = 0;
    uint64_t total_t2_misses = 0;
    uint64_t total_t2_hit_bytes = 0;
    uint64_t total_t2_miss_bytes = 0;
    uint64_t wr_id_counter = 1;

    for (;;) {
        batch_header hdr{};
        if (!recv_all(conn_fd, &hdr, sizeof(hdr))) {
            break;
        }
        if (hdr.count == 0 || hdr.count > kMaxItemsPerBatch) {
            std::fprintf(stderr, "Invalid batch count=%u\n", hdr.count);
            break;
        }
        items.resize(hdr.count);
        if (!recv_all(conn_fd, items.data(), hdr.count * sizeof(batch_item))) {
            break;
        }

        uint64_t max_end = 0;
        bool valid = true;
        for (const auto & it : items) {
            if (it.file_id >= shards.size() ||
                it.file_offset + it.bytes > shards[it.file_id].size ||
                it.dst_offset + it.bytes > kStagingBufferBytes ||
                it.dst_offset + it.bytes > remote.bytes) {
                valid = false;
                break;
            }
            max_end = std::max(max_end, it.dst_offset + it.bytes);
        }

        batch_done done{};
        done.batch_id = hdr.batch_id;
        done.total_bytes = max_end;
        if (!valid) {
            done.status = -EINVAL;
            send_all(conn_fd, &done, sizeof(done));
            continue;
        }

        const uint64_t t_batch0 = now_ns();
        hit_tasks.clear();
        miss_tasks.clear();

        // Phase 1: Tier-2 ヒット検索＆ピン留め (全ヒットを先にピン留めしてからミス受入を判定する)
        t2_cache.begin_batch();
        for (const auto & it : items) {
            const ItemKey key{it.file_id, it.file_offset, it.bytes};
            const uint8_t * hit_ptr = t2_cache.lookup_and_pin(key);
            if (hit_ptr != nullptr) {
                WorkerTask t{};
                t.is_hit = true;
                t.bytes = it.bytes;
                t.dst_offset = it.dst_offset;
                t.hit_src = hit_ptr;
                t.key = key;
                hit_tasks.push_back(t);
                total_t2_hits++;
                total_t2_hit_bytes += it.bytes;
            } else {
                WorkerTask t{};
                t.is_hit = false;
                t.file_id = it.file_id;
                t.file_offset = it.file_offset;
                t.bytes = it.bytes;
                t.dst_offset = it.dst_offset;
                t.key = key;
                miss_tasks.push_back(t);
                total_t2_misses++;
                total_t2_miss_bytes += it.bytes;
            }
        }

        // ミス項目のみ (file_id, file_offset) 昇順にソートし、NVMe RAID0 のシークを最小化
        if (cfg.sort_items && miss_tasks.size() > 1) {
            std::sort(miss_tasks.begin(), miss_tasks.end(), [](const WorkerTask & a, const WorkerTask & b) {
                if (a.file_id != b.file_id) {
                    return a.file_id < b.file_id;
                }
                return a.file_offset < b.file_offset;
            });
        }

        // Phase 2: ミス項目に対する Tier-2 スロット予約 (ヒットは既にピン留め済みなので競合しない)
        // decode バッチ (items.size() <= scan_batch_threshold) は 1 回目から即受入し、
        // 巨大 prefill スキャン時のみ 2 回参照フィルタでホット項目を守る。
        if (t2_cache.enabled()) {
            const bool is_scan_batch = (items.size() > cfg.scan_batch_threshold);
            for (auto & mt : miss_tasks) {
                int bidx = -1;
                size_t slot = 0;
                uint8_t * dst = t2_cache.reserve_slot_for_miss(mt.key, is_scan_batch, bidx, slot);
                if (dst != nullptr) {
                    mt.admit_dst = dst;
                    mt.admit_bucket = bidx;
                    mt.admit_slot = slot;
                }
            }
        }

        bool io_ok = true;
        bool rdma_ok = true;
        uint64_t t_io_done = t_batch0;
        uint64_t t_rdma_done = t_batch0;

        if (!cfg.pipeline) {
            // 非パイプライン経路 (v2 互換 + Tier-2 キャッシュ利用)
            if (!hit_tasks.empty()) {
                io_ok = pool.run_range(shards, hit_tasks, 0, hit_tasks.size(), r.staging);
            }
            if (io_ok && !miss_tasks.empty()) {
                io_ok = pool.run_range(shards, miss_tasks, 0, miss_tasks.size(), r.staging);
            }
            t_io_done = now_ns();
            if (io_ok && max_end > 0) {
                RdmaBatchSender sender(r, remote, wr_id_counter);
                rdma_ok = sender.post_ranges({{0, max_end}}, true) && sender.drain_all();
                wr_id_counter += 2;
            }
            t_rdma_done = now_ns();
        } else {
            // パイプライン経路:
            //   1. Tier-2 ヒット群を並列 memcpy して即座に非同期 RDMA_WRITE 投稿 (12.2 GB/s 開始)
            //   2. 100GbE 転送の裏で NVMe ミス群をチャンク並列 pread -> 完了チャンクから順次 RDMA_WRITE 投稿
            //   3. 最終完了バリア (drain_all) で全書き込み完了を確認
            RdmaBatchSender sender(r, remote, wr_id_counter);
            const size_t chunk_n = std::max<size_t>(1, cfg.pipeline_chunk_items);

            if (!hit_tasks.empty()) {
                io_ok = pool.run_range(shards, hit_tasks, 0, hit_tasks.size(), r.staging);
                if (io_ok) {
                    std::vector<RdmaRange> hit_ranges;
                    hit_ranges.reserve(hit_tasks.size());
                    for (const auto & ht : hit_tasks) {
                        hit_ranges.push_back({ht.dst_offset, ht.bytes});
                    }
                    rdma_ok = sender.post_ranges(coalesce_rdma_ranges(std::move(hit_ranges)), miss_tasks.empty());
                }
            }

            if (io_ok && rdma_ok && !miss_tasks.empty()) {
                for (size_t start = 0; start < miss_tasks.size(); start += chunk_n) {
                    const size_t end = std::min(miss_tasks.size(), start + chunk_n);
                    const bool is_last_chunk = (end == miss_tasks.size());
                    if (!pool.run_range(shards, miss_tasks, start, end, r.staging)) {
                        io_ok = false;
                        break;
                    }
                    std::vector<RdmaRange> chunk_ranges;
                    chunk_ranges.reserve(end - start);
                    for (size_t i = start; i < end; ++i) {
                        chunk_ranges.push_back({miss_tasks[i].dst_offset, miss_tasks[i].bytes});
                    }
                    if (!sender.post_ranges(coalesce_rdma_ranges(std::move(chunk_ranges)), is_last_chunk)) {
                        rdma_ok = false;
                        break;
                    }
                }
            }

            t_io_done = now_ns();
            if (io_ok && rdma_ok) {
                rdma_ok = sender.drain_all();
            }
            t_rdma_done = now_ns();
            wr_id_counter += static_cast<uint64_t>(items.size()) + 4ULL;
        }

        // I/O 成功時のみ新規受入スロットを公開 (失敗時は不完全データをキャッシュへ残さない)
        if (io_ok && t2_cache.enabled()) {
            for (const auto & mt : miss_tasks) {
                if (mt.admit_dst != nullptr) {
                    t2_cache.commit_admitted_slot(mt.admit_bucket, mt.admit_slot, mt.key);
                }
            }
        }

        done.status = (io_ok && rdma_ok) ? 0 : -EIO;
        done.pread_ns = t_io_done - t_batch0;
        done.rdma_ns = t_rdma_done - t_io_done;
        if (!send_all(conn_fd, &done, sizeof(done))) {
            break;
        }

        total_batches++;
        total_bytes_all += max_end;
        total_io_ns += done.pread_ns;
        total_rdma_tail_ns += done.rdma_ns;
        if (total_batches % kReportIntervalBatches == 0) {
            const double gb = static_cast<double>(total_bytes_all) / kBytesPerGigabyte;
            const double io_s = static_cast<double>(total_io_ns) / kNanosecondsPerSecond;
            const double tail_s = static_cast<double>(total_rdma_tail_ns) / kNanosecondsPerSecond;
            const double wall_s = io_s + tail_s;
            const uint64_t lookups = total_t2_hits + total_t2_misses;
            const double hit_rate = lookups > 0 ? static_cast<double>(total_t2_hits) / static_cast<double>(lookups) : 0.0;
            std::fprintf(
                stderr,
                "RDMA_SRV_V3 batches=%llu total=%.2f GB eff=%.2f GB/s "
                "(io+overlap=%.2fs rdma_tail=%.2fs) t2_hit=%.3f (%.2f/%.2f GB)\n",
                static_cast<unsigned long long>(total_batches),
                gb,
                wall_s > kMinValidDurationSeconds ? gb / wall_s : 0.0,
                io_s,
                tail_s,
                hit_rate,
                static_cast<double>(total_t2_hit_bytes) / kBytesPerGigabyte,
                static_cast<double>(total_t2_hit_bytes + total_t2_miss_bytes) / kBytesPerGigabyte);
        }
    }

    const uint64_t lookups = total_t2_hits + total_t2_misses;
    const double hit_rate = lookups > 0 ? static_cast<double>(total_t2_hits) / static_cast<double>(lookups) : 0.0;
    const double gb = static_cast<double>(total_bytes_all) / kBytesPerGigabyte;
    const double wall_s = static_cast<double>(total_io_ns + total_rdma_tail_ns) / kNanosecondsPerSecond;
    std::fprintf(
        stderr,
        "RDMA_CLIENT_DISCONNECTED batches=%llu total=%.2f GB eff=%.2f GB/s t2_hit=%.3f\n",
        static_cast<unsigned long long>(total_batches),
        gb,
        wall_s > kMinValidDurationSeconds ? gb / wall_s : 0.0,
        hit_rate);
    r.destroy_qp();
}

}  // namespace

int main(int argc, char ** argv) {
    ServerConfig cfg{};

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--dir" && i + 1 < argc) {
            cfg.dir = argv[++i];
        } else if (arg == "--host" && i + 1 < argc) {
            cfg.bind_host = argv[++i];
        } else if (arg == "--port" && i + 1 < argc) {
            cfg.port = static_cast<uint16_t>(std::atoi(argv[++i]));
        } else if (arg == "--dev" && i + 1 < argc) {
            cfg.dev_name = argv[++i];
        } else if (arg == "--gid" && i + 1 < argc) {
            cfg.gid_index = std::atoi(argv[++i]);
        } else if (arg == "--threads" && i + 1 < argc) {
            cfg.io_threads = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--fadv-random") {
            cfg.fadv_random = true;
        } else if (arg == "--o-direct") {
            cfg.o_direct = true;
        } else if (arg == "--sort-items") {
            cfg.sort_items = true;
        } else if (arg == "--dram-cache-gb" && i + 1 < argc) {
            cfg.dram_cache_gb = static_cast<uint64_t>(std::max(0, std::atoi(argv[++i])));
        } else if (arg == "--admit-hits" && i + 1 < argc) {
            cfg.admit_hits = static_cast<uint8_t>(std::max(1, std::atoi(argv[++i])));
        } else if (arg == "--scan-batch-threshold" && i + 1 < argc) {
            cfg.scan_batch_threshold = static_cast<size_t>(std::max(1, std::atoi(argv[++i])));
        } else if (arg == "--pipeline") {
            cfg.pipeline = true;
        } else if (arg == "--pipeline-chunk-items" && i + 1 < argc) {
            cfg.pipeline_chunk_items = static_cast<size_t>(std::max(1, std::atoi(argv[++i])));
        } else if (arg == "--self-test") {
            cfg.self_test = true;
        }
    }

    if (cfg.self_test) {
        return run_self_test() ? 0 : 1;
    }

    if (cfg.dir.empty()) {
        std::fprintf(
            stderr,
            "Usage: %s --dir <gguf_dir> [--host 10.0.0.11] [--port 19880] "
            "[--dev rocep97s0f0] [--gid 3] [--threads 24] [--fadv-random] [--o-direct] [--sort-items] "
            "[--dram-cache-gb 88] [--admit-hits 2] [--scan-batch-threshold 96] "
            "[--pipeline] [--pipeline-chunk-items 16] [--self-test]\n",
            argv[0]);
        return 1;
    }

    const auto shards = open_shards(cfg.dir, cfg.fadv_random, cfg.o_direct);
    if (shards.empty()) {
        std::fprintf(stderr, "No .gguf shards found in %s\n", cfg.dir.c_str());
        return 1;
    }
    uint64_t total_shard_bytes = 0;
    for (const auto & s : shards) {
        total_shard_bytes += s.size;
    }

    rdma_ctx r{};
    if (!rdma_init_device(r, cfg.dev_name, cfg.gid_index)) {
        r.close_all();
        return 1;
    }

    const int listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd < 0) {
        std::perror("socket");
        r.close_all();
        return 1;
    }
    int yes = 1;
    setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg.port);
    if (inet_pton(AF_INET, cfg.bind_host.c_str(), &addr.sin_addr) != 1) {
        std::fprintf(stderr, "Invalid bind host: %s\n", cfg.bind_host.c_str());
        close(listen_fd);
        r.close_all();
        return 1;
    }
    if (bind(listen_fd, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr)) != 0 ||
        listen(listen_fd, kTcpListenBacklog) != 0) {
        std::perror("bind/listen");
        close(listen_fd);
        r.close_all();
        return 1;
    }

    IoWorkerPool pool(cfg.io_threads, cfg.o_direct);
    Tier2DramCache t2_cache(cfg.dram_cache_gb * kBytesPerGibibyte, cfg.admit_hits);
    if (t2_cache.enabled()) {
        const uint64_t tp0 = now_ns();
        t2_cache.prefault_parallel(cfg.io_threads);
        const double pf_s = static_cast<double>(now_ns() - tp0) / kNanosecondsPerSecond;
        std::fprintf(stderr, "Tier2DramCache prefaulted %llu GiB in %.2fs\n",
                     static_cast<unsigned long long>(cfg.dram_cache_gb), pf_s);
    }

    std::fprintf(
        stderr,
        "KIMI_K31_RDMA_SERVER_V4_READY host=%s port=%u dev=%s gid=%d shards=%zu total=%.2f GB "
        "threads=%d o_direct=%d fadv_random=%d sort_items=%d dram_cache_gb=%llu "
        "(small_slots=%zu large_slots=%zu) admit_hits=%u scan_thr=%zu pipeline=%d chunk_items=%zu\n",
        cfg.bind_host.c_str(),
        cfg.port,
        cfg.dev_name.c_str(),
        cfg.gid_index,
        shards.size(),
        static_cast<double>(total_shard_bytes) / kBytesPerGigabyte,
        cfg.io_threads,
        cfg.o_direct ? 1 : 0,
        cfg.fadv_random ? 1 : 0,
        cfg.sort_items ? 1 : 0,
        static_cast<unsigned long long>(cfg.dram_cache_gb),
        t2_cache.small_capacity(),
        t2_cache.large_capacity(),
        static_cast<unsigned>(cfg.admit_hits),
        cfg.scan_batch_threshold,
        cfg.pipeline ? 1 : 0,
        cfg.pipeline_chunk_items);

    for (;;) {
        const int conn_fd = accept(listen_fd, nullptr, nullptr);
        if (conn_fd < 0) {
            if (errno == EINTR) {
                continue;
            }
            std::perror("accept");
            break;
        }
        serve_connection(conn_fd, r, shards, pool, t2_cache, cfg);
        close(conn_fd);
    }

    close(listen_fd);
    r.close_all();
    for (const auto & s : shards) {
        close(s.fd);
        if (s.fd_direct >= 0) {
            close(s.fd_direct);
        }
    }
    return 0;
}
