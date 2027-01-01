// 読み取り専用のIQ3行列を初回だけページ固定DRAMへ保存する。
// モデル一個を所有する比較プロセス用。保持先はプロセス終了まで再利用されない。
struct FirstUsePool {
    static constexpr size_t kMatricesPerChunk = 16;
    static constexpr size_t kSpillLayers = 7;
    static constexpr size_t kExpertsPerLayer = 384;
    static constexpr size_t kProjections = 3;
    static constexpr size_t kMatrixLimit = kSpillLayers * kExpertsPerLayer * kProjections;

    std::unordered_map<const char*, const char*> stored;
    std::vector<char*> chunks;

    std::pair<const char*,cudaEvent_t> lookup(const char* source) {
        const auto existing = stored.find(source);
        if (existing != stored.end()) {
            ++counts.direct;
            return {existing->second, nullptr};
        }

        // expert番号で担当カードが固定されるので2枚の間で行列は重複しない。
        const size_t index = stored.size();
        if (index >= kMatrixLimit) {
            throw std::runtime_error("unexpected number of immutable expert weights");
        }
        const size_t offset = index % kMatricesPerChunk;
        if (offset == 0) {
            char* chunk = nullptr;
            check(cudaHostAlloc(reinterpret_cast<void**>(&chunk),
                                kMatricesPerChunk * kMatrixBytes, cudaHostAllocPortable));
            chunks.push_back(chunk);
        }
        char* destination = chunks.back() + offset * kMatrixBytes;
        std::memcpy(destination, source, kMatrixBytes);
        stored.emplace(source, destination);
        ++counts.promotions;
        return {destination, nullptr};
    }
};
