// 同じモデルが生存する間だけ有効なページ固定DRAMの重み表。GPUごとに1スレッドが操作する。
struct Telemetry {
    std::atomic<unsigned long long> misses{0}, direct{0}, promotions{0}, staging{0};
};
static Telemetry counts;
static int transfer_mode=0;
static std::mutex dma_owner;
static cudaEvent_t last_transfer=nullptr;
struct PinnedWeights {
    struct Entry {
        const char *key=nullptr;
        cudaEvent_t consumed=nullptr;
    };
    char *pool=nullptr;
    size_t capacity=0;
    std::vector<Entry> entries;
    std::unordered_map<const char*,size_t> locations;
    std::unordered_map<const char*,unsigned> frequency;
    void initialize(size_t device_slots) {
        // VRAMの2倍の数の行列を保持する。転送に足りるだけのDRAMを開始時に確保する。
        capacity=2*device_slots;
        check(cudaHostAlloc(reinterpret_cast<void**>(&pool),capacity*kMatrixBytes,cudaHostAllocPortable));
        entries.reserve(capacity);
    }
    std::pair<const char*,cudaEvent_t> lookup(const char *src) {
        const unsigned visits=++frequency[src];
        auto hit=locations.find(src);
        if(hit!=locations.end()) {
            ++counts.direct;
            return {pool+hit->second*kMatrixBytes,entries[hit->second].consumed};
        }
        // 初回のミスでは固定表を汚さない。2回目以降は頻度が低い項目だけを置換する。
        if(visits<2) return {nullptr,nullptr};
        size_t slot=entries.size();
        if(slot==capacity) {
            auto victim=std::min_element(entries.begin(),entries.end(),[&](const Entry &a,const Entry &b){
                return frequency.at(a.key)<frequency.at(b.key);
            });
            if(frequency.at(victim->key)>=visits) return {nullptr,nullptr};
            slot=victim-entries.begin();
            check(cudaEventSynchronize(victim->consumed));
            locations.erase(victim->key);
        } else {
            entries.emplace_back();
            check(cudaEventCreateWithFlags(&entries.back().consumed,cudaEventDisableTiming));
        }
        char *dst=pool+slot*kMatrixBytes;
        std::memcpy(dst,src,kMatrixBytes);
        entries[slot].key=src;
        locations.emplace(src,slot);
        ++counts.promotions;
        return {dst,entries[slot].consumed};
    }
};
// このロックはDMAを投入する順序だけを決める。内積streamは他方のGPUを待たない。
static void upload(char *dst,const char *src,cudaStream_t stream,cudaEvent_t ready) {
    std::unique_lock<std::mutex> guard(dma_owner,std::defer_lock);
    if(transfer_mode==3) {
        guard.lock();
        if(last_transfer) check(cudaStreamWaitEvent(stream,last_transfer,0));
    }
    check(cudaMemcpyAsync(dst,src,kMatrixBytes,cudaMemcpyHostToDevice,stream));
    check(cudaEventRecord(ready,stream));
    if(transfer_mode==3) last_transfer=ready;
}
