"""R777: R772 の「使う cold expert を VRAM へ写す」を、step をまたいで VRAM に残す（LRU のキャッシュ）。

R776（16 本同時、R774 の設定）：cold の VRAM への写しが 1 step 約 2.2 GB（3090 2 枚で 2.8 s / 12.2 s）。
同じ流れの続く step では同じ expert が選ばれやすいはずなので、写した expert を device ごとの固定の領域に残し、次からは写さない。
鍵は host の重みのアドレス（tensor の data + expert 番号 × nb02）。同じ stream で順に使うので、追い出した枠を前の kernel が
まだ読んでいることはない。1 回の行列で使う枠はその回の中では追い出さない。
環境変数 GGML_CUDA_HOST_COLD_CACHE_MB=N（device・行列の大きさごとの領域、MB）のとき（GGML_CUDA_HOST_COLD_STAGE=1 も要る）。
使い方: python3 apply_cold_cache_r777.py SRC_DIR（R774 まで当てた source）
"""
import sys
from pathlib import Path

MARK = ".r777-patched"
REL = "ggml/src/ggml-cuda/ggml-cuda.cu"
CACHE = r'''
// R777: per-device VRAM cache of host cold expert matrices (LRU), used by the R772 staging path.
struct host_cold_cache {
    char *  base       = nullptr;
    size_t  slot_bytes = 0;
    int     n_slots    = 0;
    int64_t clock      = 0;
    std::vector<const char *> key;       // host address of the expert matrix held by each slot
    std::vector<int64_t>      last_use;  // clock of the last call that used the slot
    std::unordered_map<const char *, int> index;
    int64_t hits = 0, misses = 0;
};

static constexpr size_t HOST_COLD_CACHE_MB_BYTES = 1024 * 1024;
static constexpr int64_t HOST_COLD_CACHE_REPORT_EVERY = 100000;

// One cache per (device, matrix size): gate/up and down matrices differ in size. Each gets GGML_CUDA_HOST_COLD_CACHE_MB.
static host_cold_cache * ggml_cuda_host_cold_cache(int device, size_t slot_bytes) {
    static const char * env = getenv("GGML_CUDA_HOST_COLD_CACHE_MB");
    static std::unordered_map<size_t, host_cold_cache> caches[GGML_CUDA_MAX_DEVICES];
    if (env == nullptr) {
        return nullptr;
    }
    host_cold_cache & c = caches[device][slot_bytes];
    if (c.n_slots < 0) {
        return nullptr;   // R777e: allocation failed once; do not retry on every call
    }
    if (c.base == nullptr) {
        const size_t total = (size_t) atoll(env) * HOST_COLD_CACHE_MB_BYTES;
        c.slot_bytes = slot_bytes;
        c.n_slots    = (int) (total / slot_bytes);
        if (c.n_slots <= 0 || cudaMalloc((void **) &c.base, (size_t) c.n_slots * slot_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_WARN("R777: cold cache of %s MB on device %d failed, disabled\n", env, device);
            c.n_slots = -1;
            return nullptr;
        }
        c.key.assign(c.n_slots, nullptr);
        c.last_use.assign(c.n_slots, -1);
        GGML_LOG_INFO("R777: cold cache on device %d: %d slots of %zu bytes\n", device, c.n_slots, slot_bytes);
    }
    if (c.n_slots <= 0) {
        return nullptr;
    }
    return &c;
}

// Returns the VRAM address holding the expert matrix at host address src (copying it on a miss), or nullptr.
static char * ggml_cuda_host_cold_cache_get(host_cold_cache & c, const char * src, size_t nbytes, cudaStream_t stream) {
    auto it = c.index.find(src);
    if (it != c.index.end()) {
        c.last_use[it->second] = c.clock;
        c.hits++;
        return c.base + (size_t) it->second * c.slot_bytes;
    }
    int victim = -1;
    for (int s = 0; s < c.n_slots; s++) {   // least recently used slot not used by this call
        if (c.last_use[s] < c.clock && (victim < 0 || c.last_use[s] < c.last_use[victim])) {
            victim = s;
        }
    }
    if (victim < 0) {
        return nullptr;
    }
    if (c.key[victim] != nullptr) {
        c.index.erase(c.key[victim]);
    }
    c.key[victim] = src;
    c.index[src] = victim;
    c.last_use[victim] = c.clock;
    c.misses++;
    if ((c.hits + c.misses) % HOST_COLD_CACHE_REPORT_EVERY == 0) {
        GGML_LOG_INFO("R777: cold cache hits %lld misses %lld\n", (long long) c.hits, (long long) c.misses);
    }
    char * dst = c.base + (size_t) victim * c.slot_bytes;
    CUDA_CHECK(cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyHostToDevice, stream));
    return dst;
}

static void ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
'''
EDITS = [
    ("\nstatic void ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {\n", CACHE),
    ("    if (stage) {\n"
     "        char * staged_cur = src0_staged.ptr;\n"
     "        for (int64_t i02 = 0; i02 < ne02; ++i02) {\n"
     "            if (tokens_per_expert[i02] == 0) {\n"
     "                continue;\n"
     "            }\n"
     "            CUDA_CHECK(cudaMemcpyAsync(staged_cur, (const char *) src0->data + i02*nb02, nb02, cudaMemcpyHostToDevice, stream));\n",
     "    host_cold_cache * cold_cache = stage ? ggml_cuda_host_cold_cache(ggml_cuda_get_device(), nb02) : nullptr;   // R777\n"
     "    if (cold_cache) {\n"
     "        cold_cache->clock++;\n"
     "    }\n"
     "    if (stage) {\n"
     "        char * staged_cur = src0_staged.ptr;\n"
     "        for (int64_t i02 = 0; i02 < ne02; ++i02) {\n"
     "            if (tokens_per_expert[i02] == 0) {\n"
     "                continue;\n"
     "            }\n"
     "            const char * host_src = (const char *) src0->data + i02*nb02;\n"
     "            char * cached = cold_cache ? ggml_cuda_host_cold_cache_get(*cold_cache, host_src, nb02, stream) : nullptr;\n"
     "            if (cached) {\n"
     "                src0_staged_ptr[i02] = cached;\n"
     "                continue;\n"
     "            }\n"
     "            CUDA_CHECK(cudaMemcpyAsync(staged_cur, host_src, nb02, cudaMemcpyHostToDevice, stream));\n"),
]
root = Path(sys.argv[1])
path = root / REL
text = path.read_text()
for old, new in EDITS:
    if text.count(old) != 1:
        raise SystemExit(f"patch target not unique: {old.strip().splitlines()[0][:70]!r}")
    text = text.replace(old, new)
if "#include <unordered_map>" not in text:
    text = "#include <unordered_map>   // R777\n" + text
path.write_text(text)
(root / MARK).write_text("r777\n")
print("patched", path)
