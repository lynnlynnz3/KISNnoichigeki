// ============================================================================
// [STRICTLY INTERNAL — DO NOT PUBLISH]
// KISNnoichigeki V7 — Wave V7-B (#1): Independent C++ 93-Layer TP8 Single-Loop
// Orchestrator Implementation (`libkimi_v7_tp8_loop.so`)
// ============================================================================
// 責務 (Responsibility):
//   - 1 回の C 呼び出し (`kimi_tp8_loop_run_step`) で Kimi-K3.1-Pro 全 93 層の
//     `begin_step -> [KDA/DSA -> Dense/MoE-Pre -> C++ Router (+ Neural Scout) ->
//     MoE Multi-GPU Forward (T>16 自動サブバッチ分割 + -2 リトライ) -> MoE-Post] -> finalize_hidden`
//     を Python/GIL ゼロ・動的ヒープ確保ゼロ (定常パス)・ピン留めゼロバウンス DMA で完遂する。
//   - `dlsym(RTLD_DEFAULT, "cudaHostRegister")` / `cudaHostUnregister` を用いて
//     CUDA ランタイムへのリンク依存を持たずに DMA バッファを自動ピン留めする。
//
// 所有権・同期・失敗条件 (Ownership / Sync / Failure Invariants):
//   - `KimiTp8LoopContext` は 5 本の 256 B 整列 DMA バッファと層設定テーブル (`r_bias`, パス文字列)
//     を単独所有し、`kimi_tp8_loop_destroy` で裏 I/O ワーカーを完全停止 (`stop + join`) した後、
//     `cudaHostUnregister` -> `std::free` の順で確実に解放する。
//   - 裏 I/O オートマトンワーカーは `bg_preload_enabled != 0 && warm_dram_sq2_layer != nullptr`
//     の時のみ遅延起動される単一常駐 `std::thread` であり、固定長 128 エントリのリングキュー経由で
//     値コピー済みジョブ (`sq2_path`, `exp_ids[]`, `moe_handle`) を非ブロッキング受渡する。
//     メイン GPU スレッドは投入時に一切ブロックせず、`flush_bg_preload` のみ残ジョブ完了を待機する。
//   - `spine_handle` と `moe_handles[]` の所有権は呼び出し側が保持する (本ライブラリは解放しない)。
//   - 同一 `KimiTp8LoopContext` への並列 `kimi_tp8_loop_run_step` 呼出は禁止 (1 リクエスト直列実行前提)。
//   - 配下関数が非 0 を返した時点で即座に中断し、その負エラーコードをそのまま返す。
//
// ここでは扱わないこと (Out of Scope):
//   - CUDA デバイスカーネル・ストリーム管理・KV/KDA 状態所有 (`libkimi_v7_v100_spine_tp8.so` 等が担当)。
//   - LM Head 射影・トークンサンプリング・DSpark ドラフター実行。
// ============================================================================

#include "kimi_v7_tp8_loop.h"

#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace {

// ---- 内部定数（単位付き） ----
constexpr double       kSigmoidClipAbs           = 40.0;        // `kimi_v7_inference_proto.py::sigmoid` と同一クリップ幅
constexpr unsigned int kCudaHostRegisterDefault  = 0u;          // `cudaHostRegisterDefault` ABI 定数
constexpr unsigned int kCuMemHostRegisterPortable = 0x01u;      // `CU_MEMHOSTREGISTER_PORTABLE` / `cudaHostRegisterPortable` (全 GPU 共有ピン留め)
constexpr size_t       kMinDmaPageAlignBytes     = 4096u;       // `cuMemHostRegister_v2` ページ整列最小境界 [bytes]
constexpr int32_t      kOmpSigmoidMinTokens      = 8;           // OpenMP 並列化を開始する最小トークン数 [tokens]
constexpr int32_t      kOmpSigmoidMinTokensFast  = 128;         // FAST_ROUTER 有効時の OpenMP 最小トークン数 [tokens]

// オプトイン: 小バッチ (T < 128) のルータ sigmoid 計算で 24 スレッド OpenMP フォークを回避
// (`KIMI_V7_TP8_LOOP_FAST_ROUTER=1`, 既定 OFF)。各要素の `eval_sigmoid_f32` 演算は完全同一のため 100% ビット一致。
static inline bool tp8_loop_fast_router_enabled() {
    static const int cached = []() -> int {
        const char* v = std::getenv("KIMI_V7_TP8_LOOP_FAST_ROUTER");
        if (!v || !v[0]) return 0;
        return (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
                std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0) ? 1 : 0;
    }();
    return cached != 0;
}
constexpr double       kTp8LoopSpecPoolDepthDecay = 0.15;       // [1/node] 共有プール選出時の浅い投機枝優先減衰率
constexpr int32_t      kErrorInvalidArg          = -1;          // 引数不正エラーコード
constexpr int32_t      kErrorCapacityOverflow    = -2;          // MoE バケット容量超過リトライ契機コード
constexpr int32_t      kErrorLayerUnconfigured   = -3;          // 未登録層指定エラーコード
constexpr int32_t      kErrorMoeUnconfigured     = -4;          // MoE プール未設定エラーコード
constexpr int32_t      kErrorMissingApiFn        = -5;          // 必須関数ポインタ欠落エラーコード
constexpr int32_t      kDefaultBgMaxExpsPerLayer = 5;           // 裏先読み既定上限 [experts/layer]
constexpr float        kDefaultBgMinNeuralMass   = 0.05f;       // 裏先読み既定最小無バイアス質量 [probability mass]
constexpr float        kNeuralLinkWeightEps      = 1e-12f;      // NeuralLink 送信元 L1 正規化ゼロ割防止下限

// `kimi_v7_dspark_export.h::KisnTreeVerifyPlan` (228 B) とのバイナリレイアウト一致をコンパイル時保証
static_assert(sizeof(KimiTp8LoopTreeVerifyPlan) == 228u,
              "KimiTp8LoopTreeVerifyPlan must match KisnTreeVerifyPlan binary layout (228 bytes)");

using CudaHostRegisterFn = int (*)(void* ptr, size_t size, unsigned int flags);
using CudaHostUnregisterFn = int (*)(void* ptr);
using CuMemHostRegisterFn = int32_t (*)(void* ptr, size_t bytesize, unsigned int flags);
using CuMemHostUnregisterFn = int32_t (*)(void* ptr);

// ホスト DMA ピン留め動的解決バックエンド (Runtime API `libcudart` -> Driver API `libcuda.so.1` フォールバック):
//   - `nvcc` は既定で `libcudart_static.a` を静的リンクするため `libcudart.so` がプロセスへ動的ロードされないが、
//     CUDA Driver `libcuda.so.1` はあらゆる CUDA プロセスに必ず常駐する。
//   - 破棄時は登録時と完全対になる `cudaHostUnregister` または `cuMemHostUnregister` を必ず呼ぶ。
struct HostPinApi {
    CudaHostRegisterFn    runtime_reg = nullptr;
    CudaHostUnregisterFn  runtime_unreg = nullptr;
    CuMemHostRegisterFn   driver_reg = nullptr;
    CuMemHostUnregisterFn driver_unreg = nullptr;
    bool                  use_driver_api = false;

    bool register_pinned(void* ptr, size_t bytes) const {
        if (ptr == nullptr || bytes == 0u) return false;
        if (use_driver_api) {
            if (driver_reg == nullptr || driver_unreg == nullptr) return false;
            // 全 10 GPU (Orchestra) および単一 GPU (GB10) 互換のため PORTABLE (0x01) を優先し、失敗時 0 へフォールバック
            if (driver_reg(ptr, bytes, kCuMemHostRegisterPortable) == 0) return true;
            return driver_reg(ptr, bytes, kCudaHostRegisterDefault) == 0;
        }
        if (runtime_reg == nullptr || runtime_unreg == nullptr) return false;
        if (runtime_reg(ptr, bytes, kCuMemHostRegisterPortable) == 0) return true;
        return runtime_reg(ptr, bytes, kCudaHostRegisterDefault) == 0;
    }

    void unregister_pinned(void* ptr) const {
        if (ptr == nullptr) return;
        if (use_driver_api) {
            if (driver_unreg != nullptr) (void)driver_unreg(ptr);
        } else {
            if (runtime_unreg != nullptr) (void)runtime_unreg(ptr);
        }
    }
};

static size_t query_dma_page_align_bytes() {
    const long ps = ::sysconf(_SC_PAGESIZE);
    size_t align = std::max<size_t>(kTp8LoopBufferAlignBytes, kMinDmaPageAlignBytes);
    if (ps > 0) {
        const size_t ps_u = static_cast<size_t>(ps);
        // 2 の冪であることを確認して `posix_memalign` 契約を保証
        if ((ps_u & (ps_u - 1u)) == 0u && ps_u > align) {
            align = ps_u;
        }
    }
    return align;
}

static void try_resolve_cuda_host_register(HostPinApi* out_api) {
    if (out_api == nullptr) return;
    *out_api = HostPinApi{};

    // 1) CUDA Runtime API (`RTLD_DEFAULT` -> ロード済み `libcudart.so.*` の `RTLD_NOLOAD` 探索)
    auto rt_reg = reinterpret_cast<CudaHostRegisterFn>(::dlsym(RTLD_DEFAULT, "cudaHostRegister"));
    auto rt_unreg = reinterpret_cast<CudaHostUnregisterFn>(::dlsym(RTLD_DEFAULT, "cudaHostUnregister"));
    if (rt_reg == nullptr || rt_unreg == nullptr) {
        static const char* const kCudartNames[] = {
            "libcudart.so.12",
            "libcudart.so.13",
            "libcudart.so.11.0",
            "libcudart.so",
        };
        for (const char* lib_name : kCudartNames) {
            void* h = ::dlopen(lib_name, RTLD_LAZY | RTLD_NOLOAD);
            if (h == nullptr) continue;
            auto reg = reinterpret_cast<CudaHostRegisterFn>(::dlsym(h, "cudaHostRegister"));
            auto unreg = reinterpret_cast<CudaHostUnregisterFn>(::dlsym(h, "cudaHostUnregister"));
            ::dlclose(h);
            if (reg != nullptr && unreg != nullptr) {
                rt_reg = reg;
                rt_unreg = unreg;
                break;
            }
        }
    }
    if (rt_reg != nullptr && rt_unreg != nullptr) {
        out_api->runtime_reg = rt_reg;
        out_api->runtime_unreg = rt_unreg;
        out_api->use_driver_api = false;
        return;
    }

    // 2) CUDA Driver API フォールバック (`libcudart_static.a` 静的リンク時でも必ず常駐する `libcuda.so.1`):
    //    `cuMemHostRegister_v2` (フォールバック `cuMemHostRegister`) + `cuMemHostUnregister` を解決する。
    auto resolve_driver_syms = [](void* handle_or_default,
                                  CuMemHostRegisterFn* reg_out,
                                  CuMemHostUnregisterFn* unreg_out) -> bool {
        void* p_reg = ::dlsym(handle_or_default, "cuMemHostRegister_v2");
        if (p_reg == nullptr) {
            p_reg = ::dlsym(handle_or_default, "cuMemHostRegister");
        }
        void* p_unreg = ::dlsym(handle_or_default, "cuMemHostUnregister");
        if (p_reg != nullptr && p_unreg != nullptr) {
            *reg_out = reinterpret_cast<CuMemHostRegisterFn>(p_reg);
            *unreg_out = reinterpret_cast<CuMemHostUnregisterFn>(p_unreg);
            return true;
        }
        return false;
    };

    CuMemHostRegisterFn drv_reg = nullptr;
    CuMemHostUnregisterFn drv_unreg = nullptr;
    if (!resolve_driver_syms(RTLD_DEFAULT, &drv_reg, &drv_unreg)) {
        static const char* const kLibCudaNames[] = {
            "libcuda.so.1",
            "libcuda.so",
        };
        for (const char* lib_name : kLibCudaNames) {
            void* h = ::dlopen(lib_name, RTLD_LAZY | RTLD_NOLOAD);
            if (h == nullptr) continue;
            const bool ok = resolve_driver_syms(h, &drv_reg, &drv_unreg);
            ::dlclose(h);
            if (ok) break;
        }
    }
    if (drv_reg != nullptr && drv_unreg != nullptr) {
        out_api->driver_reg = drv_reg;
        out_api->driver_unreg = drv_unreg;
        out_api->use_driver_api = true;
    }
}

static inline double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// `kimi_v7_inference_proto.py::sigmoid` (`(1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))).astype(np.float32)`)
// と 0 ULP 完全一致するシグモイド変換。
static inline float eval_sigmoid_f32(float x) {
    const double xd = std::fmin(std::fmax(static_cast<double>(x), -kSigmoidClipAbs), kSigmoidClipAbs);
    return static_cast<float>(1.0 / (1.0 + std::exp(-xd)));
}

// オプトイン (`KIMI_V7_TP8_LOOP_FAST_ROUTER=1`) 向け AVX2 8-wide 厳密 float32 sigmoid:
//   - Cody-Waite 2段縮小 + 6次 Taylor/Cephes 多項式により [-40, +40] 全域で ~1 ULP (< 2e-7) 精度。
//   - 824,320 回/step のスカラ `double exp()` を 8 並列 AVX2 で処理し `router` を数 ms 以下へ短縮。
static inline void eval_sigmoid_array_avx2_f32(const float* __restrict__ src, float* __restrict__ dst, int32_t n) {
    int32_t i = 0;
#if defined(__AVX2__)
    const __m256 v_clip_lo = _mm256_set1_ps(-static_cast<float>(kSigmoidClipAbs));
    const __m256 v_clip_hi = _mm256_set1_ps(static_cast<float>(kSigmoidClipAbs));
    const __m256 v_log2e   = _mm256_set1_ps(1.44269504088896341f);
    const __m256 v_ln2_hi  = _mm256_set1_ps(0.693359375f);
    const __m256 v_ln2_lo  = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 v_c6      = _mm256_set1_ps(0.00138888892f);
    const __m256 v_c5      = _mm256_set1_ps(0.00833333377f);
    const __m256 v_c4      = _mm256_set1_ps(0.0416666679f);
    const __m256 v_c3      = _mm256_set1_ps(0.166666672f);
    const __m256 v_c2      = _mm256_set1_ps(0.5f);
    const __m256 v_one     = _mm256_set1_ps(1.0f);
    const __m256 v_neg_z   = _mm256_set1_ps(-0.0f);
    const __m256i v_bias   = _mm256_set1_epi32(127);

    for (; i + 8 <= n; i += 8) {
        __m256 vx = _mm256_loadu_ps(src + i);
        vx = _mm256_min_ps(_mm256_max_ps(vx, v_clip_lo), v_clip_hi);
        const __m256 vt = _mm256_xor_ps(vx, v_neg_z);  // -x in [-40, +40]
        const __m256 vn = _mm256_round_ps(_mm256_mul_ps(vt, v_log2e),
                                          _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256 vr = _mm256_sub_ps(vt, _mm256_mul_ps(vn, v_ln2_hi));
        vr = _mm256_sub_ps(vr, _mm256_mul_ps(vn, v_ln2_lo));
        __m256 vp = _mm256_add_ps(_mm256_mul_ps(v_c6, vr), v_c5);
        vp = _mm256_add_ps(_mm256_mul_ps(vp, vr), v_c4);
        vp = _mm256_add_ps(_mm256_mul_ps(vp, vr), v_c3);
        vp = _mm256_add_ps(_mm256_mul_ps(vp, vr), v_c2);
        vp = _mm256_add_ps(_mm256_mul_ps(vp, vr), v_one);
        vp = _mm256_add_ps(_mm256_mul_ps(vp, vr), v_one);
        const __m256i vni = _mm256_cvtps_epi32(vn);
        const __m256 vpow2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(vni, v_bias), 23));
        const __m256 vexp = _mm256_mul_ps(vp, vpow2);
        const __m256 vsig = _mm256_div_ps(v_one, _mm256_add_ps(v_one, vexp));
        _mm256_storeu_ps(dst + i, vsig);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = eval_sigmoid_f32(src[i]);
    }
}

static inline size_t round_up_align(size_t bytes, size_t align) {
    return ((bytes + align - 1u) / align) * align;
}

// ページ整列 (>= 4 KiB かつ 256 B 倍数) DMA バッファ:
// CUDA Runtime (`cudaHostRegister`) または Driver (`cuMemHostRegister_v2`) でピン留めしゼロバウンス DMA 化する。
struct AlignedPinnedBuffer {
    void*  ptr = nullptr;
    size_t bytes = 0u;
    bool   pinned = false;

    bool allocate(size_t req_bytes, const HostPinApi& pin_api) {
        release(pin_api);
        const size_t align_bytes = query_dma_page_align_bytes();
        const size_t aligned_bytes = round_up_align(req_bytes, align_bytes);
        void* raw = nullptr;
        if (::posix_memalign(&raw, align_bytes, aligned_bytes) != 0 || raw == nullptr) {
            return false;
        }
        std::memset(raw, 0, aligned_bytes);
        ptr = raw;
        bytes = aligned_bytes;
        pinned = pin_api.register_pinned(ptr, bytes);
        return true;
    }

    void release(const HostPinApi& pin_api) {
        if (ptr != nullptr) {
            if (pinned) {
                pin_api.unregister_pinned(ptr);
            }
            std::free(ptr);
            ptr = nullptr;
            bytes = 0u;
            pinned = false;
        }
    }

    float* as_f32() const {
        return static_cast<float*>(ptr);
    }
};

struct LayerEntry {
    bool                 configured = false;
    int32_t              is_dsa = 0;
    int32_t              default_m_active = 0;
    std::vector<float>   r_bias;      // [n_experts] (layer_idx >= 1 のみ)
    std::string          sq2_path;
    std::string          fine_path;
};

// 裏 I/O オートマトンワーカーへ値コピーで渡す 1 層分の DRAM 先読みジョブ (ダングリング参照ゼロ)
struct BgPreloadJob {
    void*   moe_handle = nullptr;
    int32_t layer_idx = 0;
    int32_t n_exps = 0;
    int32_t exp_ids[kTp8LoopBgMaxExpsPerJob] = {};
    char    sq2_path[kTp8LoopBgMaxPathBytes] = {};
};

struct BgScoutCandidate {
    int32_t exp_id = 0;
    int32_t hits = 0;
    double  mass = 0.0;
    float   max_margin = 0.0f;
};

struct NeuralLinkCand {
    int32_t exp_id = 0;
    float   score = 0.0f;
};


// ---- v6.9 Model-Co-Located Rank-64 Lookahead Router Heads ('LV69') & Trace Dumper ----
static constexpr uint32_t kV69LookaheadMagic         = 0x3936564Cu; // 'LV69'
static constexpr int32_t  kV69LookaheadNumMoeLayers  = 92;          // L1..L92
static constexpr int32_t  kV69LookaheadRank          = 64;
static constexpr int32_t  kV69TraceMaxActExps        = 64;
static constexpr int32_t  kV69DefaultLaK             = 4;
static constexpr int32_t  kV69DefaultLaWrapK         = 6;
static constexpr int32_t  kV69DefaultLaLead          = 2;           // L -> L+2 先読みで NVMe 完了余裕を確保
static constexpr int32_t  kV69DefaultGapStepCap      = 24;          // 1 ステップ先読み上限 (RAID 過飽和防止)
static constexpr float    kV69DefaultLaThresh        = 0.25f;

static inline uint16_t v69_f32_to_f16(float x) {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        return static_cast<uint16_t>(sign | (mant >> (14 - exp)));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

static inline float v69_f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t u = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03FFu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

static inline int32_t v69_loop_env_int(const char* name, int32_t def_val) {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return def_val;
    return std::atoi(v);
}

static inline float v69_loop_env_float(const char* name, float def_val) {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return def_val;
    return static_cast<float>(std::atof(v));
}

struct KimiTp8LoopContext {
    KimiTp8LoopSpineApi  spine_api{};
    KimiTp8LoopMoeApi    moe_api{};
    int32_t              n_experts = kTp8LoopNumExpertsTotal;

    // 実行時 `dlsym` 解決済みピン留め登録バックエンド (`libcudart` -> `libcuda.so.1` 自動フォールバック)
    HostPinApi           pin_api{};

    // 再利用ページ整列ピン留め DMA バッファ群 (計 ~2.7–2.9 MiB)
    AlignedPinnedBuffer  h_embed_buf;   // [32, 7168] float
    AlignedPinnedBuffer  h_normed_buf;  // [32, 7168] float
    AlignedPinnedBuffer  r_logits_buf;  // [32, n_experts] float
    AlignedPinnedBuffer  x_lat_buf;     // [32, 3584] float
    AlignedPinnedBuffer  y_lat_buf;     // [32, 3584] float

    // MoE プール構成 (所有権なし: 呼び出し側 `MultiGpuMoePool` が寿命管理)
    void*                moe_handles[kTp8LoopMaxMoeGpus] = {};
    int32_t              n_moe_gpus = 0;
    int32_t              owner_lut[kTp8LoopMaxExperts] = {};
    // 層別 2D 担当 GPU テーブル (`owner_lut_2d[layer_idx * n_experts + e]`): オプトイン。
    // V100 群へ静的 Hot Expert をゼロミス固定し、残り全 Cold/動的ミスを PCIe Gen4x16 の
    // 2x RTX 3090 へ交互ルーティングして細 PCIe への重量 H2D 転送を完全排除する。
    std::vector<int32_t> owner_lut_2d;
    bool                 has_owner_lut_2d = false;
    int32_t              moe_evict_pagecache = 0;
    int32_t              spec_prefetch = 0;

    // 全 93 層の事前登録テーブル + 投機先読み履歴
    LayerEntry           layers[kTp8LoopNumLayersTotal];
    std::vector<int32_t> prev_layer_exps[kTp8LoopNumLayersTotal];

    // ルータ・スクラッチ領域 (コンテキスト再利用によりステップ内ヒープ確保ゼロ)
    float                r_probs_scratch[kTp8LoopMaxStepTokens * kTp8LoopMaxExperts];
    float                sel_scratch[kTp8LoopMaxStepTokens * kTp8LoopMaxExperts];
    float                sel_eff_scratch[kTp8LoopMaxStepTokens * kTp8LoopMaxExperts];
    float                elig_scores_scratch[kTp8LoopMaxStepTokens * kTp8LoopMaxExperts];
    int32_t              exp_ids_scratch[kTp8LoopMaxStepTokens * kTp8LoopMaxActiveK];
    float                route_w_scratch[kTp8LoopMaxStepTokens * kTp8LoopMaxActiveK];
    uint8_t              hot_bitmap_scratch[kTp8LoopMaxExperts];

    // ---- Phase 1 オートマトン型バックグラウンド DRAM 先読み状態 ----
    // メインスレッド専有設定・重複投入防止ビットマップ (`flush_bg_preload` で初期化)
    int32_t              bg_preload_enabled = 0;
    int32_t              bg_max_experts_per_layer = kDefaultBgMaxExpsPerLayer;
    float                bg_min_neural_mass = kDefaultBgMinNeuralMass;
    uint8_t              bg_enqueued_bitmap[kTp8LoopNumLayersTotal * kTp8LoopMaxExperts] = {};
    // Zero-Param 補正オートマトン v2 末尾プローブ退避 & Pass-1 Top-16 層間先読み状態 (オプトイン)
    int32_t              tail_probe_capture_layer = -1;
    KimiTp8SaveProbeFn   tail_probe_save_fn = nullptr;
    int32_t              last_pass1_n_tok = 0;
    int32_t              last_pass1_top16[kTp8LoopNumLayersTotal][kTp8LoopMaxTreeNodes][kTp8LoopMaxActiveK] = {};
    int                  fine_fadvise_fds[kTp8LoopNumLayersTotal] = {};
    BgScoutCandidate     bg_cand_scratch[kTp8LoopMaxExperts] = {};

    // ---- 層間 NeuralLinkAutomaton CSR 先読み状態 (メインスレッド専有・ヒープ確保ゼロ実行) ----
    bool                  nl_csr_loaded = false;
    int32_t               nl_max_lookahead_exps_per_layer = kDefaultBgMaxExpsPerLayer;
    float                 nl_min_weight = 0.0f;
    std::vector<int32_t>  nl_indptr;       // [93 * n_experts + 1]
    std::vector<uint16_t> nl_dst_layers;   // [nnz]
    std::vector<uint16_t> nl_dst_exps;     // [nnz]
    std::vector<float>    nl_weights;      // [nnz]
    uint8_t               nl_step_enqueued_bitmap[kTp8LoopNumLayersTotal * kTp8LoopMaxExperts] = {};
    float                 nl_active_w_scratch[kTp8LoopMaxExperts] = {};
    int32_t               nl_active_ids_scratch[kTp8LoopMaxExperts] = {};
    float                 nl_hop_scores_scratch[kTp8LoopNeuralLinkMaxHops][kTp8LoopMaxExperts] = {};
    int32_t               nl_hop_touched_scratch[kTp8LoopNeuralLinkMaxHops][kTp8LoopMaxExperts] = {};
    uint8_t               nl_dst_hot_scratch[kTp8LoopMaxExperts] = {};
    NeuralLinkCand        nl_cand_scratch[kTp8LoopMaxExperts] = {};

    // `bg_mutex` で保護されるリングキュー・ワーカー状態・累積テレメトリ
    std::mutex              bg_mutex;
    std::condition_variable bg_cv;       // キュー投入・停止通知 (main -> worker)
    std::condition_variable bg_done_cv;  // キュー空＆アイドル通知 (worker -> flush)
    std::vector<std::thread> bg_workers;
    int32_t                 bg_num_workers = 1;
    BgPreloadJob            bg_ring[2048];
    int32_t                 bg_head = 0;
    int32_t                 bg_tail = 0;
    int32_t                 bg_count = 0;
    int32_t                 bg_in_flight_cnt = 0;
    bool                    bg_stop = false;
    bool                    bg_worker_started = false;
    int32_t                 bg_enqueued_exps = 0;
    int32_t                 bg_loaded_exps = 0;
    int32_t                 bg_already_cached_exps = 0;
    double                  bg_worker_busy_ms = 0.0;

    // ---- v6.9 Trace Dumper & Model-Co-Located Rank-64 Lookahead Router ('LV69') ----
    FILE*                   v69_trace_fp = nullptr;
    FILE*                   precision_audit_fp = nullptr;
    uint64_t                precision_audit_step = 0u;
    uint32_t                v69_trace_step_id = 0u;
    bool                    v69_la_ready = false;
    int32_t                 v69_la_k = kV69DefaultLaK;
    int32_t                 v69_la_wrap_k = kV69DefaultLaWrapK;
    int32_t                 v69_la_lead = kV69DefaultLaLead;
    int32_t                 v69_gap_step_cap = kV69DefaultGapStepCap;
    float                   v69_la_thresh = kV69DefaultLaThresh;
    bool                    v69_la_always = false;
    std::vector<float>      v69_la_U;  // [92, 64, 3584] FP32 (CPU SIMD 高速化)
    std::vector<float>      v69_la_V;  // [92, 896, 64] FP32
    std::vector<float>      v69_la_b;  // [92, 896] FP32
    // Synapse-Direct V8.1 フルランク (`SD81`, W_direct = alpha * W_router_{L+k} P_down_L^T + W_ridge)
    // 既存 LV69 (低ランク) に比べ 92 層ホールドアウト P@4 が 40% -> 61.4% へ向上。
    bool                    v69_la_is_sd81 = false;
    std::vector<float>      v69_la_W_full;  // [92, 896, 3584] FP32 (~1.10 GiB RAM, AVX2/OMP 推論)
    uint64_t                v69_la_wrap_enq = 0u;
    uint64_t                v69_la_intra_enq = 0u;
    double                  v69_la_compute_ms = 0.0;
    // v6.9 累積ステップ時間内訳テレメトリ (ボトルネックモデル実測検証用)
    uint64_t                v69_steps_tot = 0u;
    double                  v69_sum_attn_ms = 0.0;
    double                  v69_sum_moe_pre_ms = 0.0;
    double                  v69_sum_moe_post_ms = 0.0;
    double                  v69_sum_router_ms = 0.0;
    double                  v69_sum_moe_fwd_ms = 0.0;
    double                  v69_sum_moe_io_ms = 0.0;
    double                  v69_sum_moe_gpu_ms = 0.0;
    double                  v69_sum_total_ms = 0.0;

    // ---- 投機ツリー検証向け FFN 近似・枝エキスパート共有プール設定 (既定は完全無効) ----
    int32_t                 spec_branch_pool_cap = 0;
    uint8_t                 spec_layer_skip_mask[kTp8LoopNumLayersTotal] = {};

    // ---- 層別 Fine `m_active` 一時上書きスケジュール (Tier-3 / V9 補正用, 既定: 全要素 -1 = 無効) ----
    bool                    has_override_layer_m = false;
    int32_t                 override_layer_m[kTp8LoopNumLayersTotal] = {};

    // ---- V9 部分層 STATE-2 ルーティング範囲ゲート (既定 false = 全層 route_cfg そのまま) ----
    bool                    has_delta_route_range = false;
    int32_t                 delta_route_start_layer = 1;
    int32_t                 delta_route_end_layer = 92;
    float                   delta_outside_cache_bias = 0.0f;
    int32_t                 delta_outside_max_cold = -1;
    int32_t                 delta_outside_k_active = 0;

    // ---- 異種混合 2x RTX 3090 STATE-2 コプロセッサプール (既定 OFF、V100 退避ゼロ) ----
    bool                    state2_pool_active = false;
    int32_t                 state2_pool_n_gpus = 0;
    void*                   state2_pool_handles[kTp8LoopMaxMoeGpus] = {};
    int32_t                 state2_pool_owner_lut[kTp8LoopMaxExperts] = {};
    int32_t                 state2_pool_start_layer = 1;
    int32_t                 state2_pool_end_layer = 92;
};

// ---- 決定論的 Top-K 選出 (降順スコア・同値時は昇順 exp_id で決定論的) ----
// O(n_exp) 単一走査・ヒープ確保ゼロで `k_use <= 16` の上位要素を厳密降順で返す。
static inline void pick_topk_row_f32(
    const float* scores,
    int32_t n_exp,
    int32_t k_use,
    int32_t* out_ids) {
    float top_sc[kTp8LoopMaxActiveK];
    int32_t top_id[kTp8LoopMaxActiveK];
    for (int32_t i = 0; i < k_use; ++i) {
        top_sc[i] = -std::numeric_limits<float>::infinity();
        top_id[i] = std::numeric_limits<int32_t>::max();
    }

    for (int32_t e = 0; e < n_exp; ++e) {
        const float s = scores[e];
        const float last_sc = top_sc[k_use - 1];
        if (s < last_sc || (s == last_sc && e >= top_id[k_use - 1])) {
            continue;
        }
        int32_t pos = k_use - 1;
        while (pos > 0) {
            const float prev_sc = top_sc[pos - 1];
            if (s > prev_sc || (s == prev_sc && e < top_id[pos - 1])) {
                top_sc[pos] = prev_sc;
                top_id[pos] = top_id[pos - 1];
                --pos;
            } else {
                break;
            }
        }
        top_sc[pos] = s;
        top_id[pos] = e;
    }

    for (int32_t i = 0; i < k_use; ++i) {
        out_ids[i] = top_id[i];
    }
}

// マスク付き Top-K 選出 (一時配列コピーなしで `allowed[e] ? scores[e] : kTp8LoopMaskedScoreFloor` から直接選出)
static inline void pick_topk_row_masked_f32(
    const float* scores,
    const uint8_t* allowed_mask,
    int32_t n_exp,
    int32_t k_use,
    int32_t* out_ids) {
    float top_sc[kTp8LoopMaxActiveK];
    int32_t top_id[kTp8LoopMaxActiveK];
    for (int32_t i = 0; i < k_use; ++i) {
        top_sc[i] = -std::numeric_limits<float>::infinity();
        top_id[i] = std::numeric_limits<int32_t>::max();
    }

    for (int32_t e = 0; e < n_exp; ++e) {
        const float s = (allowed_mask[e] != 0u) ? scores[e] : kTp8LoopMaskedScoreFloor;
        const float last_sc = top_sc[k_use - 1];
        if (s < last_sc || (s == last_sc && e >= top_id[k_use - 1])) {
            continue;
        }
        int32_t pos = k_use - 1;
        while (pos > 0) {
            const float prev_sc = top_sc[pos - 1];
            if (s > prev_sc || (s == prev_sc && e < top_id[pos - 1])) {
                top_sc[pos] = prev_sc;
                top_id[pos] = top_id[pos - 1];
                --pos;
            } else {
                break;
            }
        }
        top_sc[pos] = s;
        top_id[pos] = e;
    }

    for (int32_t i = 0; i < k_use; ++i) {
        out_ids[i] = top_id[i];
    }
}

// 1 行分の母標準偏差 (`np.std(row, ddof=0)`) を高精度に算出する
static inline float compute_row_std_f32(const float* row, int32_t n_exp, double* out_mean) {
    double sum = 0.0;
    for (int32_t e = 0; e < n_exp; ++e) {
        sum += static_cast<double>(row[e]);
    }
    const double mean = sum / static_cast<double>(n_exp);
    if (out_mean != nullptr) {
        *out_mean = mean;
    }
    double var_sum = 0.0;
    for (int32_t e = 0; e < n_exp; ++e) {
        const double diff = static_cast<double>(row[e]) - mean;
        var_sum += diff * diff;
    }
    return static_cast<float>(std::sqrt(var_sum / static_cast<double>(n_exp)));
}

// `hot_mask` が 1 のスコア群から上位 `k_use` 番目の値 (`np.partition(hot_scores, -k_use)[-k_use]`) を返す
static inline float compute_hot_kth_score(
    const float* sel_row,
    const uint8_t* hot_mask,
    int32_t n_exp,
    int32_t k_use) {
    float hot_buf[kTp8LoopMaxExperts];
    int32_t cnt = 0;
    for (int32_t e = 0; e < n_exp; ++e) {
        if (hot_mask[e] != 0u) {
            hot_buf[cnt++] = sel_row[e];
        }
    }
    const int32_t kth_pos = cnt - k_use;
    std::nth_element(hot_buf, hot_buf + kth_pos, hot_buf + cnt);
    return hot_buf[kth_pos];
}

// バッチ内 (`t = 0..n_elig-1`) で選ばれたユニーク未常駐エキスパート数が `max_cold_experts` (>0) を
// 超えた場合に、`(-tot_sc, -max_sc, exp_id)` 上位 `max_cold_experts` 件だけを残して再選出する。
// `kimi_v7_fast_proto.py::select_nozo_routed_experts` (L251-265, L284-297) と厳密同一契約。
static void enforce_max_cold_cap_in_place(
    const float* score_mat,
    const uint8_t* hot_mask,
    int32_t n_elig,
    int32_t n_exp,
    int32_t k_use,
    int32_t max_cold_experts,
    int32_t* exp_ids) {
    uint8_t cold_seen[kTp8LoopMaxExperts] = {};
    int32_t cold_chosen[kTp8LoopMaxStepTokens * kTp8LoopMaxActiveK];
    int32_t n_cold = 0;

    for (int32_t t = 0; t < n_elig; ++t) {
        const int32_t* row = exp_ids + t * k_use;
        for (int32_t k = 0; k < k_use; ++k) {
            const int32_t e = row[k];
            if (hot_mask[e] == 0u && cold_seen[e] == 0u) {
                cold_seen[e] = 1u;
                cold_chosen[n_cold++] = e;
            }
        }
    }
    if (n_cold <= max_cold_experts) {
        return;
    }

    struct ColdRankItem {
        float   tot_sc;
        float   max_sc;
        int32_t exp_id;
    };
    ColdRankItem ranked[kTp8LoopMaxStepTokens * kTp8LoopMaxActiveK];
    for (int32_t c = 0; c < n_cold; ++c) {
        const int32_t ce = cold_chosen[c];
        float tot_sc = 0.0f;
        float max_sc = -std::numeric_limits<float>::infinity();
        for (int32_t t = 0; t < n_elig; ++t) {
            const int32_t* row = exp_ids + t * k_use;
            bool hit = false;
            for (int32_t k = 0; k < k_use; ++k) {
                if (row[k] == ce) {
                    hit = true;
                    break;
                }
            }
            if (hit) {
                const float sc = score_mat[static_cast<size_t>(t) * static_cast<size_t>(n_exp) + static_cast<size_t>(ce)];
                tot_sc += sc;
                if (sc > max_sc) {
                    max_sc = sc;
                }
            }
        }
        ranked[c] = ColdRankItem{tot_sc, max_sc, ce};
    }

    std::sort(ranked, ranked + n_cold, [](const ColdRankItem& a, const ColdRankItem& b) {
        if (a.tot_sc != b.tot_sc) return a.tot_sc > b.tot_sc;
        if (a.max_sc != b.max_sc) return a.max_sc > b.max_sc;
        return a.exp_id < b.exp_id;
    });

    uint8_t allowed[kTp8LoopMaxExperts];
    std::memcpy(allowed, hot_mask, static_cast<size_t>(n_exp));
    for (int32_t i = 0; i < max_cold_experts; ++i) {
        allowed[ranked[i].exp_id] = 1u;
    }
    for (int32_t t = 0; t < n_elig; ++t) {
        const float* score_row = score_mat + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
        pick_topk_row_masked_f32(score_row, allowed, n_exp, k_use, exp_ids + t * k_use);
    }
}

// C++ 内蔵 Neural Scout 観測コア (`kimi_v7_neural_scout.py::score_layer_cold_candidates` と数理厳密一致)
// 前提: `sel_mat` は無バイアス選択スコア `r_probs + r_bias` (`[n_tok, n_exp]`) で計算済みであること。
static void scout_observe_layer_from_sel(
    KimiTp8LoopScoutStats* scout,
    int32_t layer_idx,
    const float* r_probs,
    const float* sel_mat,
    const uint8_t* hot_mask,
    int32_t n_tok,
    int32_t n_exp,
    int32_t k_active) {
    if (scout == nullptr || layer_idx < 0 || layer_idx >= kTp8LoopNumLayersTotal || n_tok <= 0 || n_exp <= 0) {
        return;
    }
    const int32_t k_use = std::max<int32_t>(1, std::min<int32_t>(k_active, std::min<int32_t>(n_exp, kTp8LoopMaxActiveK)));
    int32_t hot_count = 0;
    if (hot_mask != nullptr) {
        for (int32_t e = 0; e < n_exp; ++e) {
            if (hot_mask[e] != 0u) ++hot_count;
        }
    }

    const size_t layer_base = static_cast<size_t>(layer_idx) * static_cast<size_t>(kTp8LoopNumExpertsTotal);
    double layer_hot_mass = 0.0;
    double layer_total_mass = 0.0;

    for (int32_t t = 0; t < n_tok; ++t) {
        const float* probs_t = r_probs + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
        const float* sel_t = sel_mat + static_cast<size_t>(t) * static_cast<size_t>(n_exp);

        int32_t top_idx[kTp8LoopMaxActiveK];
        pick_topk_row_f32(sel_t, n_exp, k_use, top_idx);

        float sum_top_p = 0.0f;
        for (int32_t k = 0; k < k_use; ++k) {
            sum_top_p += probs_t[top_idx[k]];
        }
        const float denom = std::max(sum_top_p, kTp8LoopScoutProbDenomEps);

        float norm_w[kTp8LoopMaxActiveK];
        bool any_cold = false;
        for (int32_t k = 0; k < k_use; ++k) {
            const int32_t e = top_idx[k];
            const float nw = probs_t[e] / denom;
            norm_w[k] = nw;
            layer_total_mass += static_cast<double>(nw);
            if (hot_mask != nullptr && hot_mask[e] != 0u) {
                layer_hot_mass += static_cast<double>(nw);
            } else {
                any_cold = true;
            }
        }
        if (!any_cold) {
            continue;
        }

        double row_mean = 0.0;
        const float sel_std = std::max(compute_row_std_f32(sel_t, n_exp, &row_mean), kTp8LoopScoutStdEps);
        float ref_score = 0.0f;
        const bool apply_margin_gate = (hot_mask != nullptr && hot_count >= k_use);
        if (apply_margin_gate) {
            ref_score = compute_hot_kth_score(sel_t, hot_mask, n_exp, k_use);
        } else if (hot_mask != nullptr && hot_count > 0) {
            float min_hot = std::numeric_limits<float>::infinity();
            for (int32_t e = 0; e < n_exp; ++e) {
                if (hot_mask[e] != 0u && sel_t[e] < min_hot) {
                    min_hot = sel_t[e];
                }
            }
            ref_score = min_hot;
        } else {
            ref_score = static_cast<float>(row_mean);
        }

        const float min_margin = scout->min_score_margin;
        for (int32_t k = 0; k < k_use; ++k) {
            const int32_t e = top_idx[k];
            if (hot_mask != nullptr && hot_mask[e] != 0u) {
                continue;
            }
            const float margin = (sel_t[e] - ref_score) / sel_std;
            if (!apply_margin_gate || margin >= min_margin) {
                const size_t slot = layer_base + static_cast<size_t>(e);
                scout->layer_mass[slot] += static_cast<double>(norm_w[k]);
                scout->layer_hits[slot] += 1;
                if (margin > scout->layer_max_margin[slot]) {
                    scout->layer_max_margin[slot] = margin;
                }
            }
        }
    }

    scout->total_hot_mass += layer_hot_mass;
    scout->total_mass += layer_total_mass;
    scout->observed_calls += 1;
}

// `select_nozo_routed_experts` の厳密 C++ 実装 (ヒープ確保ゼロ・スクラッチ共有)
static int32_t select_routed_experts_core(
    const float* r_probs,
    const float* r_bias,
    const uint8_t* hot_mask,
    int32_t n_tok,
    const KimiTp8LoopRouteConfig* cfg,
    float* sel_buf,
    float* sel_eff_buf,
    float* elig_scores_buf,
    int32_t* out_exp_ids,
    float* out_route_w,
    int32_t* out_hot_selected,
    int32_t* out_cold_selected,
    int32_t* out_unique_selected) {
    if (!r_probs || !r_bias || !cfg || !out_exp_ids || !out_route_w) {
        return kErrorInvalidArg;
    }
    const int32_t n_exp = cfg->n_experts;
    if (n_tok <= 0 || n_tok > kTp8LoopMaxStepTokens ||
        n_exp <= 0 || n_exp > kTp8LoopMaxExperts ||
        cfg->k_active <= 0 || cfg->k_active > kTp8LoopMaxActiveK ||
        cfg->k_active > n_exp ||
        cfg->cache_bias < 0.0f ||
        cfg->cold_score_margin < 0.0f) {
        return kErrorInvalidArg;
    }

    const int32_t k_use = std::max<int32_t>(1, std::min<int32_t>(cfg->k_active, kTp8LoopMaxActiveK));

    for (int32_t t = 0; t < n_tok; ++t) {
        const float* p_row = r_probs + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
        float* s_row = sel_buf + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
        for (int32_t e = 0; e < n_exp; ++e) {
            s_row[e] = p_row[e] + r_bias[e];
        }
    }

    const bool has_hot = (hot_mask != nullptr);
    int32_t hot_count = 0;
    if (has_hot) {
        for (int32_t e = 0; e < n_exp; ++e) {
            if (hot_mask[e] != 0u) ++hot_count;
        }
    }

    const bool need_std =
        (cfg->cache_bias > 0.0f || cfg->cold_score_margin > 0.0f) && has_hot && hot_count > 0;
    float sel_std[kTp8LoopMaxStepTokens] = {};
    if (need_std) {
        for (int32_t t = 0; t < n_tok; ++t) {
            const float* s_row = sel_buf + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
            sel_std[t] = compute_row_std_f32(s_row, n_exp, nullptr);
        }
    }

    const float* sel_eff = sel_buf;
    if (cfg->cache_bias > 0.0f && has_hot && hot_count > 0) {
        for (int32_t t = 0; t < n_tok; ++t) {
            const float* s_row = sel_buf + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
            float* eff_row = sel_eff_buf + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
            const float bonus = cfg->cache_bias * sel_std[t];
            for (int32_t e = 0; e < n_exp; ++e) {
                eff_row[e] = (hot_mask[e] != 0u) ? (s_row[e] + bonus) : s_row[e];
            }
        }
        sel_eff = sel_eff_buf;
    }

    const bool cold_guard_active =
        (cfg->allow_cold_cap != 0) &&
        has_hot &&
        (hot_count >= k_use) &&
        (cfg->max_cold_experts >= 0 || cfg->cold_anchor_only != 0 || cfg->cold_score_margin > 0.0f);

    if (cold_guard_active) {
        if (cfg->max_cold_experts == 0) {
            for (int32_t t = 0; t < n_tok; ++t) {
                const float* eff_row = sel_eff + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
                pick_topk_row_masked_f32(eff_row, hot_mask, n_exp, k_use, out_exp_ids + t * k_use);
            }
        } else if ((cfg->cold_anchor_only == 0 || n_tok <= 1) && cfg->cold_score_margin <= 0.0f) {
            for (int32_t t = 0; t < n_tok; ++t) {
                const float* eff_row = sel_eff + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
                pick_topk_row_f32(eff_row, n_exp, k_use, out_exp_ids + t * k_use);
            }
            if (cfg->max_cold_experts > 0) {
                enforce_max_cold_cap_in_place(
                    sel_eff, hot_mask, n_tok, n_exp, k_use, cfg->max_cold_experts, out_exp_ids);
            }
        } else {
            const int32_t elig_end = (cfg->cold_anchor_only != 0 && n_tok > 1) ? 1 : n_tok;
            const size_t elig_elems = static_cast<size_t>(elig_end) * static_cast<size_t>(n_exp);
            std::memcpy(elig_scores_buf, sel_eff, elig_elems * sizeof(float));

            if (cfg->cold_score_margin > 0.0f) {
                const double margin_d = static_cast<double>(cfg->cold_score_margin);
                for (int32_t t = 0; t < elig_end; ++t) {
                    const float* s_row = sel_buf + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
                    float* elig_row = elig_scores_buf + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
                    const float hot_kth = compute_hot_kth_score(s_row, hot_mask, n_exp, k_use);
                    const float min_cold_sel = static_cast<float>(
                        static_cast<double>(hot_kth) + margin_d * static_cast<double>(sel_std[t]));
                    for (int32_t e = 0; e < n_exp; ++e) {
                        if (hot_mask[e] == 0u && s_row[e] < min_cold_sel) {
                            elig_row[e] = kTp8LoopMaskedScoreFloor;
                        }
                    }
                }
            }

            for (int32_t t = 0; t < elig_end; ++t) {
                const float* elig_row = elig_scores_buf + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
                pick_topk_row_f32(elig_row, n_exp, k_use, out_exp_ids + t * k_use);
            }
            if (cfg->max_cold_experts > 0) {
                enforce_max_cold_cap_in_place(
                    elig_scores_buf, hot_mask, elig_end, n_exp, k_use, cfg->max_cold_experts, out_exp_ids);
            }
            for (int32_t t = elig_end; t < n_tok; ++t) {
                const float* eff_row = sel_eff + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
                pick_topk_row_masked_f32(eff_row, hot_mask, n_exp, k_use, out_exp_ids + t * k_use);
            }
        }
    } else {
        for (int32_t t = 0; t < n_tok; ++t) {
            const float* eff_row = sel_eff + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
            pick_topk_row_f32(eff_row, n_exp, k_use, out_exp_ids + t * k_use);
        }
    }

    // 最終重みは必ず無バイアス `r_probs` から算出しトークン毎に総和 1.0 へ正規化
    for (int32_t t = 0; t < n_tok; ++t) {
        const float* p_row = r_probs + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
        const int32_t* id_row = out_exp_ids + t * k_use;
        float* w_row = out_route_w + t * k_use;
        float sum_w = 0.0f;
        for (int32_t k = 0; k < k_use; ++k) {
            const float p = p_row[id_row[k]];
            w_row[k] = p;
            sum_w += p;
        }
        const float denom = sum_w + kTp8LoopRouteNormEps;
        for (int32_t k = 0; k < k_use; ++k) {
            w_row[k] /= denom;
        }
    }

    if (out_hot_selected != nullptr || out_cold_selected != nullptr || out_unique_selected != nullptr) {
        uint8_t seen[kTp8LoopMaxExperts] = {};
        int32_t n_uniq = 0;
        int32_t n_hot = 0;
        const int32_t total_pairs = n_tok * k_use;
        for (int32_t i = 0; i < total_pairs; ++i) {
            const int32_t e = out_exp_ids[i];
            if (e >= 0 && e < n_exp && seen[e] == 0u) {
                seen[e] = 1u;
                ++n_uniq;
                if (has_hot && hot_mask[e] != 0u) {
                    ++n_hot;
                }
            }
        }
        if (out_unique_selected != nullptr) *out_unique_selected = n_uniq;
        if (out_hot_selected != nullptr) *out_hot_selected = n_hot;
        if (out_cold_selected != nullptr) *out_cold_selected = n_uniq - n_hot;
    }

    return 0;
}

// 投機検証ツリー (`n_tok > 1`) の MoE ユニーク選出数を `pool_cap` 以下へ圧縮する。
// 確定アンカー `t=0` の Top-K は 1 ビットも変更せず、投機枝 `t=1..n_tok-1` の選出候補だけを
// 「アンカーの Top-K + 投機枝側の無バイアス確率質量上位 (pool_cap - k_use) 件」の共有プールへ限定する。
static void compress_spec_branch_expert_pool(
    const float* r_probs,
    const float* sel_eff,
    const uint8_t* hot_mask,
    int32_t n_tok,
    int32_t n_exp,
    int32_t k_use,
    int32_t pool_cap,
    int32_t* exp_ids,
    float* route_w,
    int32_t* out_hot_selected,
    int32_t* out_cold_selected,
    int32_t* out_unique_selected) {
    if (n_tok <= 1 || pool_cap < k_use) {
        return;
    }

    uint8_t pool_mask[kTp8LoopMaxExperts] = {};
    int32_t pool_size = 0;
    // 1) 確定アンカー (t == 0) の Top-K は必ず無条件で共有プールへ登録
    for (int32_t k = 0; k < k_use; ++k) {
        const int32_t e = exp_ids[k];
        if (e >= 0 && e < n_exp && pool_mask[e] == 0u) {
            pool_mask[e] = 1u;
            ++pool_size;
        }
    }

    // 2) `pool_cap > k_use` の場合、投機枝 (t >= 1) で既に選ばれた候補から
    //    浅い高採択ノード (t = 1..4) を優先した深さ減衰付き無バイアス確率質量の上位
    //    `(pool_cap - pool_size)` 件を追加許可する (深い低確率枝による重要エキスパート押出しを防止)
    const int32_t extra_slots = pool_cap - pool_size;
    if (extra_slots > 0) {
        double branch_mass[kTp8LoopMaxExperts] = {};
        uint8_t branch_seen[kTp8LoopMaxExperts] = {};
        int32_t cand_exps[kTp8LoopMaxStepTokens * kTp8LoopMaxActiveK];
        int32_t n_cand = 0;
        for (int32_t t = 1; t < n_tok; ++t) {
            const float* p_row = r_probs + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
            const int32_t* id_row = exp_ids + t * k_use;
            const double depth_w = 1.0 / (1.0 + kTp8LoopSpecPoolDepthDecay * static_cast<double>(t));
            for (int32_t k = 0; k < k_use; ++k) {
                const int32_t e = id_row[k];
                if (e < 0 || e >= n_exp || pool_mask[e] != 0u) {
                    continue;
                }
                branch_mass[e] += depth_w * static_cast<double>(p_row[e]);
                if (branch_seen[e] == 0u) {
                    branch_seen[e] = 1u;
                    cand_exps[n_cand++] = e;
                }
            }
        }
        const int32_t pick_n = std::min<int32_t>(extra_slots, n_cand);
        for (int32_t i = 0; i < pick_n; ++i) {
            int32_t best_j = i;
            for (int32_t j = i + 1; j < n_cand; ++j) {
                const int32_t ej = cand_exps[j];
                const int32_t eb = cand_exps[best_j];
                if (branch_mass[ej] > branch_mass[eb] ||
                    (branch_mass[ej] == branch_mass[eb] && ej < eb)) {
                    best_j = j;
                }
            }
            if (best_j != i) {
                std::swap(cand_exps[i], cand_exps[best_j]);
            }
            pool_mask[cand_exps[i]] = 1u;
            ++pool_size;
        }
    }

    // 3) 投機枝 (t = 1..n_tok-1) を共有プール内へ再選出 + 無バイアス `r_probs` で重み再正規化
    for (int32_t t = 1; t < n_tok; ++t) {
        const float* eff_row = sel_eff + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
        const float* p_row = r_probs + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
        int32_t* id_row = exp_ids + t * k_use;
        float* w_row = route_w + t * k_use;
        pick_topk_row_masked_f32(eff_row, pool_mask, n_exp, k_use, id_row);
        float sum_w = 0.0f;
        for (int32_t k = 0; k < k_use; ++k) {
            const float p = p_row[id_row[k]];
            w_row[k] = p;
            sum_w += p;
        }
        const float denom = sum_w + kTp8LoopRouteNormEps;
        for (int32_t k = 0; k < k_use; ++k) {
            w_row[k] /= denom;
        }
    }

    // 4) 圧縮後の実ユニーク数・ホット/コールド統計を再集計
    if (out_hot_selected != nullptr || out_cold_selected != nullptr || out_unique_selected != nullptr) {
        uint8_t seen[kTp8LoopMaxExperts] = {};
        int32_t n_uniq = 0;
        int32_t n_hot = 0;
        const bool has_hot = (hot_mask != nullptr);
        const int32_t total_pairs = n_tok * k_use;
        for (int32_t i = 0; i < total_pairs; ++i) {
            const int32_t e = exp_ids[i];
            if (e >= 0 && e < n_exp && seen[e] == 0u) {
                seen[e] = 1u;
                ++n_uniq;
                if (has_hot && hot_mask[e] != 0u) {
                    ++n_hot;
                }
            }
        }
        if (out_unique_selected != nullptr) *out_unique_selected = n_uniq;
        if (out_hot_selected != nullptr) *out_hot_selected = n_hot;
        if (out_cold_selected != nullptr) *out_cold_selected = n_uniq - n_hot;
    }
}

// 1 サブバッチ (`cur_n <= 16`) の MoE 実行をマルチ GPU または単一 GPU ABI へディスパッチする
static int32_t dispatch_moe_subbatch(
    const KimiTp8LoopContext* ctx,
    int32_t layer_idx,
    const LayerEntry& layer,
    const float* x_lat_sub,
    const int32_t* exp_ids_sub,
    const float* route_w_sub,
    int32_t cur_n,
    int32_t k_use,
    int32_t m_layer,
    float* y_lat_sub,
    double* out_sq2_ms,
    double* out_fine_ms,
    double* out_gpu_ms) {
    const char* sq2_cstr = layer.sq2_path.c_str();
    const char* fine_cstr = layer.fine_path.c_str();

    if (ctx->n_moe_gpus == 1 && ctx->moe_api.single_gpu_forward != nullptr) {
        double st[3] = {0.0, 0.0, 0.0};
        const int32_t rc = ctx->moe_api.single_gpu_forward(
            ctx->moe_handles[0],
            sq2_cstr,
            fine_cstr,
            x_lat_sub,
            exp_ids_sub,
            route_w_sub,
            y_lat_sub,
            cur_n,
            k_use,
            m_layer,
            st);
        if (rc == 0) {
            if (out_sq2_ms) *out_sq2_ms += st[0];
            if (out_fine_ms) *out_fine_ms += st[1];
            if (out_gpu_ms) *out_gpu_ms += st[2];
        }
        return rc;
    }

    if (ctx->moe_api.multi_gpu_forward == nullptr) {
        return kErrorMissingApiFn;
    }
    double max_sq2 = 0.0;
    double max_fine = 0.0;
    double max_gpu = 0.0;
    int32_t tot_uexp = 0;
    const bool use_state2_pool =
        ctx->state2_pool_active &&
        ctx->state2_pool_n_gpus > 0 &&
        layer_idx >= ctx->state2_pool_start_layer &&
        layer_idx <= ctx->state2_pool_end_layer;
    void* const* eff_handles = use_state2_pool ? ctx->state2_pool_handles : ctx->moe_handles;
    const int32_t eff_n_gpus = use_state2_pool ? ctx->state2_pool_n_gpus : ctx->n_moe_gpus;
    const int32_t* eff_owner_lut = use_state2_pool
        ? ctx->state2_pool_owner_lut
        : ((ctx->has_owner_lut_2d && layer_idx >= 0 && layer_idx < kTp8LoopNumLayersTotal &&
            ctx->owner_lut_2d.size() ==
                static_cast<size_t>(kTp8LoopNumLayersTotal) * static_cast<size_t>(ctx->n_experts))
               ? (ctx->owner_lut_2d.data() +
                  static_cast<size_t>(layer_idx) * static_cast<size_t>(ctx->n_experts))
               : ctx->owner_lut);
    const int32_t rc = ctx->moe_api.multi_gpu_forward(
        eff_handles,
        eff_n_gpus,
        eff_owner_lut,
        sq2_cstr,
        fine_cstr,
        x_lat_sub,
        exp_ids_sub,
        route_w_sub,
        cur_n,
        k_use,
        m_layer,
        y_lat_sub,
        &max_sq2,
        &max_fine,
        &max_gpu,
        &tot_uexp);
    if (rc == 0) {
        if (out_sq2_ms) *out_sq2_ms += max_sq2;
        if (out_fine_ms) *out_fine_ms += max_fine;
        if (out_gpu_ms) *out_gpu_ms += max_gpu;
    }
    return rc;
}

// ---- Phase 1 オートマトン型バックグラウンド先読みワーカー実装 ----
// 不変条件:
//   - ワーカーは `warm_dram_sq2_layer` (純 CPU `pread -> HostDramSq2Cache`、CUDA 呼出ゼロ) のみを呼ぶ。
//   - `bg_mutex` を保持したまま I/O や `join()` を実行しない (デッドロック・メインスレッド阻害ゼロ)。
static void bg_preload_worker_loop(KimiTp8LoopContext* ctx) {
    for (;;) {
        BgPreloadJob job{};
        {
            std::unique_lock<std::mutex> lk(ctx->bg_mutex);
            ctx->bg_cv.wait(lk, [ctx]() {
                return ctx->bg_stop || ctx->bg_count > 0;
            });
            if (ctx->bg_stop) {
                break;
            }
            job = ctx->bg_ring[ctx->bg_head];
            ctx->bg_head = (ctx->bg_head + 1) % 2048;
            ctx->bg_count -= 1;
            ctx->bg_in_flight_cnt += 1;
        }

        int32_t loaded_cnt = 0;
        int32_t cached_cnt = 0;
        const double t0 = now_ms();
        if (ctx->moe_api.warm_dram_sq2_layer != nullptr &&
            job.moe_handle != nullptr &&
            job.n_exps > 0) {
            const int32_t rc = ctx->moe_api.warm_dram_sq2_layer(
                job.moe_handle,
                job.sq2_path,
                job.layer_idx,
                job.exp_ids,
                job.n_exps,
                &loaded_cnt,
                &cached_cnt);
            if (rc != 0) {
                // 配下 I/O エラー時も負数加算・カウンタ破壊を防止して継続
                loaded_cnt = std::max<int32_t>(0, loaded_cnt);
                cached_cnt = std::max<int32_t>(0, cached_cnt);
            }
        }
        const double dt_ms = now_ms() - t0;

        {
            std::lock_guard<std::mutex> lk(ctx->bg_mutex);
            ctx->bg_loaded_exps += loaded_cnt;
            ctx->bg_already_cached_exps += cached_cnt;
            ctx->bg_worker_busy_ms += dt_ms;
            ctx->bg_in_flight_cnt -= 1;
            if (ctx->bg_count == 0 && ctx->bg_in_flight_cnt == 0) {
                ctx->bg_done_cv.notify_all();
            }
        }
    }
}

static void start_bg_workers_locked(KimiTp8LoopContext* ctx) {
    if (ctx->bg_worker_started) {
        return;
    }
    int32_t nw = 1;
    if (const char* env_nw = std::getenv("KIMI_V7_BG_WORKERS")) {
        const int v = std::atoi(env_nw);
        if (v >= 1 && v <= 32) {
            nw = static_cast<int32_t>(v);
        }
    }
    ctx->bg_num_workers = nw;
    ctx->bg_stop = false;
    ctx->bg_workers.clear();
    ctx->bg_workers.reserve(static_cast<size_t>(nw));
    for (int32_t wi = 0; wi < nw; ++wi) {
        ctx->bg_workers.emplace_back(bg_preload_worker_loop, ctx);
    }
    ctx->bg_worker_started = true;
}

static void wait_bg_worker_idle(KimiTp8LoopContext* ctx) {
    std::unique_lock<std::mutex> lk(ctx->bg_mutex);
    if (!ctx->bg_worker_started) {
        return;
    }
    ctx->bg_done_cv.wait(lk, [ctx]() {
        return (ctx->bg_count == 0 && ctx->bg_in_flight_cnt == 0) || ctx->bg_stop;
    });
}

static void stop_bg_worker(KimiTp8LoopContext* ctx) {
    std::vector<std::thread> workers_to_join;
    {
        std::lock_guard<std::mutex> lk(ctx->bg_mutex);
        if (!ctx->bg_worker_started) {
            return;
        }
        ctx->bg_stop = true;
        ctx->bg_head = 0;
        ctx->bg_tail = 0;
        ctx->bg_count = 0;
        ctx->bg_cv.notify_all();
        ctx->bg_done_cv.notify_all();
        workers_to_join = std::move(ctx->bg_workers);
        ctx->bg_worker_started = false;
    }
    for (auto& w : workers_to_join) {
        if (w.joinable()) {
            w.join();
        }
    }
}

// `scout_observe_layer_from_sel` 完了直後に、当該層の上位冷エキスパートを非ブロッキングで裏キューへ投入する。
// 失敗条件: キュー満杯やパス長超過時はメインスレッドをブロックせず安全にスキップする。
static void enqueue_layer_bg_preload_candidates(
    KimiTp8LoopContext* ctx,
    const KimiTp8LoopScoutStats* scout,
    int32_t layer_idx,
    const LayerEntry& layer,
    int32_t n_exp) {
    const int32_t max_k = std::min<int32_t>(ctx->bg_max_experts_per_layer, kTp8LoopBgMaxExpsPerJob);
    if (max_k <= 0 || ctx->n_moe_gpus <= 0 || ctx->moe_handles[0] == nullptr) {
        return;
    }
    if (layer.sq2_path.empty() || layer.sq2_path.size() >= kTp8LoopBgMaxPathBytes) {
        return;
    }

    const size_t layer_base =
        static_cast<size_t>(layer_idx) * static_cast<size_t>(kTp8LoopNumExpertsTotal);
    const double min_mass = static_cast<double>(ctx->bg_min_neural_mass);

    int32_t n_qual = 0;
    for (int32_t e = 0; e < n_exp; ++e) {
        const size_t slot = layer_base + static_cast<size_t>(e);
        const int32_t hits = scout->layer_hits[slot];
        if (hits <= 0) continue;
        const double mass = scout->layer_mass[slot];
        if (mass < min_mass) continue;
        BgScoutCandidate& c = ctx->bg_cand_scratch[n_qual++];
        c.exp_id = e;
        c.hits = hits;
        c.mass = mass;
        c.max_margin = scout->layer_max_margin[slot];
    }
    if (n_qual == 0) {
        return;
    }

    auto cand_better = [](const BgScoutCandidate& a, const BgScoutCandidate& b) {
        if (a.mass != b.mass) return a.mass > b.mass;
        if (a.hits != b.hits) return a.hits > b.hits;
        if (a.max_margin != b.max_margin) return a.max_margin > b.max_margin;
        return a.exp_id < b.exp_id;
    };
    const int32_t take_k = std::min<int32_t>(n_qual, max_k);
    if (n_qual > take_k) {
        std::partial_sort(
            ctx->bg_cand_scratch,
            ctx->bg_cand_scratch + take_k,
            ctx->bg_cand_scratch + n_qual,
            cand_better);
    } else {
        std::sort(ctx->bg_cand_scratch, ctx->bg_cand_scratch + n_qual, cand_better);
    }

    BgPreloadJob job{};
    job.moe_handle = ctx->moe_handles[0];
    job.layer_idx = layer_idx;
    job.n_exps = 0;
    for (int32_t i = 0; i < take_k; ++i) {
        const int32_t e = ctx->bg_cand_scratch[i].exp_id;
        const size_t slot = layer_base + static_cast<size_t>(e);
        // マルチチャンク Phase 1 および NeuralLink 先読みで既に投入済みのエキスパートは再投入しない
        if (ctx->bg_enqueued_bitmap[slot] != 0u ||
            (ctx->nl_csr_loaded && ctx->nl_step_enqueued_bitmap[slot] != 0u)) {
            continue;
        }
        job.exp_ids[job.n_exps++] = e;
    }
    if (job.n_exps == 0) {
        return;
    }

    std::memcpy(job.sq2_path, layer.sq2_path.c_str(), layer.sq2_path.size() + 1u);

    int32_t pushed_cnt = 0;
    {
        std::lock_guard<std::mutex> lk(ctx->bg_mutex);
        if (ctx->bg_worker_started && !ctx->bg_stop) {
            if (ctx->bg_num_workers > 1 && job.n_exps > 1) {
                for (int32_t i = 0; i < job.n_exps && ctx->bg_count < 2048; ++i) {
                    BgPreloadJob single{};
                    single.moe_handle = job.moe_handle;
                    single.layer_idx = job.layer_idx;
                    single.n_exps = 1;
                    single.exp_ids[0] = job.exp_ids[i];
                    std::memcpy(single.sq2_path, job.sq2_path, kTp8LoopBgMaxPathBytes);
                    ctx->bg_ring[ctx->bg_tail] = single;
                    ctx->bg_tail = (ctx->bg_tail + 1) % 2048;
                    ctx->bg_count += 1;
                    ctx->bg_enqueued_exps += 1;
                    ctx->bg_enqueued_bitmap[layer_base + static_cast<size_t>(job.exp_ids[i])] = 1u;
                    pushed_cnt += 1;
                }
            } else if (ctx->bg_count < 2048) {
                ctx->bg_ring[ctx->bg_tail] = job;
                ctx->bg_tail = (ctx->bg_tail + 1) % 2048;
                ctx->bg_count += 1;
                ctx->bg_enqueued_exps += job.n_exps;
                for (int32_t i = 0; i < job.n_exps; ++i) {
                    ctx->bg_enqueued_bitmap[layer_base + static_cast<size_t>(job.exp_ids[i])] = 1u;
                }
                pushed_cnt = 1;
            }
        }
    }
    if (pushed_cnt > 1) {
        ctx->bg_cv.notify_all();
    } else if (pushed_cnt == 1) {
        ctx->bg_cv.notify_one();
    }
}

// 層 `src_layer_idx` の活性エキスパート集合 (`exp_ids_scratch`, `route_w_scratch`) から
// 登録済み CSR 遷移グラフを辿り、未来層 `dst_layer ∈ [L+1 .. min(92, L+3)]` の上位冷エキスパートを
// 非ブロッキングで裏 CPU ワーカーへ投入する (`NeuralLinkAutomaton.predict_lookahead_from_layer` と同型)。
// タイミング不変条件: 層 `L` の GPU MoE 実行前に呼ばれるため、層 `L+1` 到達前に DRAM ステージングを開始できる。
static void enqueue_neural_link_lookahead(
    KimiTp8LoopContext* ctx,
    int32_t src_layer_idx,
    int32_t n_tok,
    int32_t k_use,
    int32_t n_exp,
    bool sync_to_scout_bitmap) {
    if (!ctx->nl_csr_loaded ||
        ctx->nl_max_lookahead_exps_per_layer <= 0 ||
        ctx->n_moe_gpus <= 0 ||
        ctx->moe_handles[0] == nullptr ||
        src_layer_idx < 1 ||
        src_layer_idx >= kTp8LoopNumLayersTotal - 1) {
        return;
    }

    // 1) 層 `src_layer_idx` の活性エキスパート重みを集約し L1 正規化 (`sum w_u == 1.0`)
    const int32_t total_pairs = n_tok * k_use;
    int32_t n_act = 0;
    float total_w = 0.0f;
    for (int32_t i = 0; i < total_pairs; ++i) {
        const int32_t u = ctx->exp_ids_scratch[i];
        const float w = ctx->route_w_scratch[i];
        if (u < 0 || u >= n_exp || !(w > 0.0f)) continue;
        if (ctx->nl_active_w_scratch[u] == 0.0f) {
            ctx->nl_active_ids_scratch[n_act++] = u;
        }
        ctx->nl_active_w_scratch[u] += w;
        total_w += w;
    }
    if (n_act == 0 || total_w <= kNeuralLinkWeightEps) {
        for (int32_t i = 0; i < n_act; ++i) {
            ctx->nl_active_w_scratch[ctx->nl_active_ids_scratch[i]] = 0.0f;
        }
        return;
    }
    const float inv_total_w = 1.0f / total_w;

    // 2) CSR 出力辺を走査して `L+1..min(92, L+3)` 各ホップへ重み付き遷移スコアを累積
    const int32_t max_dst_layer =
        std::min<int32_t>(kTp8LoopNumLayersTotal - 1, src_layer_idx + kTp8LoopNeuralLinkMaxHops);
    int32_t n_touched[kTp8LoopNeuralLinkMaxHops] = {};
    const int32_t node_base = src_layer_idx * n_exp;
    const int32_t* indptr = ctx->nl_indptr.data();
    const uint16_t* dst_layers = ctx->nl_dst_layers.data();
    const uint16_t* dst_exps = ctx->nl_dst_exps.data();
    const float* weights = ctx->nl_weights.data();

    for (int32_t i = 0; i < n_act; ++i) {
        const int32_t u = ctx->nl_active_ids_scratch[i];
        const float w_u = ctx->nl_active_w_scratch[u] * inv_total_w;
        ctx->nl_active_w_scratch[u] = 0.0f;

        const int32_t row_id = node_base + u;
        const int32_t beg = indptr[row_id];
        const int32_t end = indptr[row_id + 1];
        for (int32_t ei = beg; ei < end; ++ei) {
            const int32_t dl = static_cast<int32_t>(dst_layers[ei]);
            if (dl <= src_layer_idx || dl > max_dst_layer) continue;
            const int32_t hop = dl - (src_layer_idx + 1);
            const int32_t de = static_cast<int32_t>(dst_exps[ei]);
            const float ew = weights[ei];
            if (de < 0 || de >= n_exp || !(ew > 0.0f)) continue;
            float& sc = ctx->nl_hop_scores_scratch[hop][de];
            if (sc == 0.0f) {
                ctx->nl_hop_touched_scratch[hop][n_touched[hop]++] = de;
            }
            sc += w_u * ew;
        }
    }

    // 3) 各未来層 `dst_l` で常駐ホット除外 + 重複投入除外 + 上位 `max_lookahead_exps_per_layer` を裏投入
    const int32_t max_k = std::min<int32_t>(ctx->nl_max_lookahead_exps_per_layer, kTp8LoopBgMaxExpsPerJob);
    const float min_w = ctx->nl_min_weight;
    auto cand_better = [](const NeuralLinkCand& a, const NeuralLinkCand& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.exp_id < b.exp_id;
    };

    for (int32_t hop = 0; hop < kTp8LoopNeuralLinkMaxHops; ++hop) {
        const int32_t touched_cnt = n_touched[hop];
        if (touched_cnt == 0) continue;
        const int32_t dst_l = src_layer_idx + 1 + hop;
        const LayerEntry* dst_entry =
            (dst_l >= 1 && dst_l < kTp8LoopNumLayersTotal) ? &ctx->layers[dst_l] : nullptr;
        const bool can_enqueue_layer =
            (dst_entry != nullptr &&
             dst_entry->configured &&
             !dst_entry->sq2_path.empty() &&
             dst_entry->sq2_path.size() < kTp8LoopBgMaxPathBytes);

        const uint8_t* dst_hot = nullptr;
        if (can_enqueue_layer && ctx->moe_api.get_layer_hot_bitmap != nullptr) {
            std::memset(ctx->nl_dst_hot_scratch, 0, static_cast<size_t>(n_exp));
            for (int32_t g = 0; g < ctx->n_moe_gpus; ++g) {
                (void)ctx->moe_api.get_layer_hot_bitmap(ctx->moe_handles[g], dst_l, ctx->nl_dst_hot_scratch);
            }
            dst_hot = ctx->nl_dst_hot_scratch;
        }

        const size_t dst_base =
            static_cast<size_t>(dst_l) * static_cast<size_t>(kTp8LoopNumExpertsTotal);
        int32_t n_qual = 0;
        for (int32_t ti = 0; ti < touched_cnt; ++ti) {
            const int32_t de = ctx->nl_hop_touched_scratch[hop][ti];
            const float sc = ctx->nl_hop_scores_scratch[hop][de];
            ctx->nl_hop_scores_scratch[hop][de] = 0.0f;  // O(touched) ゼロクリア
            if (!can_enqueue_layer) continue;
            if (sc < min_w) continue;
            if (dst_hot != nullptr && dst_hot[de] != 0u) continue;
            const size_t slot = dst_base + static_cast<size_t>(de);
            if (ctx->nl_step_enqueued_bitmap[slot] != 0u || ctx->bg_enqueued_bitmap[slot] != 0u) {
                continue;
            }
            ctx->nl_cand_scratch[n_qual++] = NeuralLinkCand{de, sc};
        }
        if (n_qual == 0) continue;

        const int32_t take_k = std::min<int32_t>(n_qual, max_k);
        if (n_qual > take_k) {
            std::partial_sort(
                ctx->nl_cand_scratch,
                ctx->nl_cand_scratch + take_k,
                ctx->nl_cand_scratch + n_qual,
                cand_better);
        } else {
            std::sort(ctx->nl_cand_scratch, ctx->nl_cand_scratch + n_qual, cand_better);
        }

        BgPreloadJob job{};
        job.moe_handle = ctx->moe_handles[0];
        job.layer_idx = dst_l;
        job.n_exps = take_k;
        for (int32_t i = 0; i < take_k; ++i) {
            job.exp_ids[i] = ctx->nl_cand_scratch[i].exp_id;
        }
        std::memcpy(job.sq2_path, dst_entry->sq2_path.c_str(), dst_entry->sq2_path.size() + 1u);

        bool pushed = false;
        {
            std::lock_guard<std::mutex> lk(ctx->bg_mutex);
            if (ctx->bg_worker_started && !ctx->bg_stop && ctx->bg_count < 2048) {
                ctx->bg_ring[ctx->bg_tail] = job;
                ctx->bg_tail = (ctx->bg_tail + 1) % 2048;
                ctx->bg_count += 1;
                ctx->bg_enqueued_exps += job.n_exps;
                pushed = true;
            }
        }
        if (pushed) {
            for (int32_t i = 0; i < job.n_exps; ++i) {
                const size_t slot = dst_base + static_cast<size_t>(job.exp_ids[i]);
                ctx->nl_step_enqueued_bitmap[slot] = 1u;
                if (sync_to_scout_bitmap) {
                    ctx->bg_enqueued_bitmap[slot] = 1u;
                }
            }
            ctx->bg_cv.notify_one();
        }
    }
}

}  // namespace

extern "C" {

void kimi_tp8_loop_destroy(void* handle);

void* kimi_tp8_loop_create(
    const KimiTp8LoopSpineApi* spine_api,
    const KimiTp8LoopMoeApi* moe_api,
    int32_t n_experts) {
    if (spine_api == nullptr || moe_api == nullptr) {
        return nullptr;
    }
    if (spine_api->spine_handle == nullptr ||
        spine_api->begin_step == nullptr ||
        spine_api->kda_layer_step == nullptr ||
        spine_api->dsa_layer_step == nullptr ||
        spine_api->dense_mlp_step == nullptr ||
        spine_api->moe_pre_step == nullptr ||
        spine_api->moe_post_step == nullptr) {
        return nullptr;
    }
    if (moe_api->multi_gpu_forward == nullptr && moe_api->single_gpu_forward == nullptr) {
        return nullptr;
    }
    if (n_experts <= 0 || n_experts > kTp8LoopMaxExperts) {
        return nullptr;
    }

    auto* ctx = new KimiTp8LoopContext();
    ctx->spine_api = *spine_api;
    ctx->moe_api = *moe_api;
    for (int32_t il = 0; il < kTp8LoopNumLayersTotal; ++il) {
        ctx->fine_fadvise_fds[il] = -1;
    }
    ctx->n_experts = n_experts;

    // CUDA ランタイム (`libcudart`) または Driver (`libcuda.so.1` の `cuMemHostRegister_v2`) を動的解決する。
    // `nvcc` の既定静的リンク環境でも `libcuda.so.1` 経由で `pinned_dma=5/5` を確立し、CPU 環境では安全に通常メモリへフォールバック。
    try_resolve_cuda_host_register(&ctx->pin_api);

    const size_t hidden_bytes =
        static_cast<size_t>(kTp8LoopMaxStepTokens) * static_cast<size_t>(kTp8LoopHiddenDim) * sizeof(float);
    const size_t logits_bytes =
        static_cast<size_t>(kTp8LoopMaxStepTokens) * static_cast<size_t>(n_experts) * sizeof(float);
    const size_t latent_bytes =
        static_cast<size_t>(kTp8LoopMaxStepTokens) * static_cast<size_t>(kTp8LoopLatentDim) * sizeof(float);

    if (!ctx->h_embed_buf.allocate(hidden_bytes, ctx->pin_api) ||
        !ctx->h_normed_buf.allocate(hidden_bytes, ctx->pin_api) ||
        !ctx->r_logits_buf.allocate(logits_bytes, ctx->pin_api) ||
        !ctx->x_lat_buf.allocate(latent_bytes, ctx->pin_api) ||
        !ctx->y_lat_buf.allocate(latent_bytes, ctx->pin_api)) {
        kimi_tp8_loop_destroy(static_cast<void*>(ctx));
        return nullptr;
    }

    // v6.9 Pillar 2A: Router + Hidden-State Trace Dumper
    if (const char* alog = std::getenv("KIMI_V7_PRECISION_AUDIT_LOG")) {
        if (alog[0] != 0) {
            ctx->precision_audit_fp = std::fopen(alog, "a");
            if (ctx->precision_audit_fp != nullptr) {
                std::fprintf(stderr, "[KIMI-AUDIT] Opt-in precision audit log enabled: %s\n", alog);
            }
        }
    }
    if (const char* td = std::getenv("KIMI_V69_DUMP_ROUTER_TRACE")) {
        if (td[0] != '\0') {
            ctx->v69_trace_fp = std::fopen(td, "wb");
            if (ctx->v69_trace_fp) {
                std::fprintf(stderr, "[KIMI-V69] Router trace dump enabled -> %s\n", td);
            }
        }
    }
    // v6.9 Pillar 2B: Load Model-Co-Located Rank-64 Lookahead Router Heads ('LV69', 53.1 MiB FP16)
    ctx->v69_la_k = std::max<int32_t>(0, std::min<int32_t>(16, v69_loop_env_int("KIMI_V69_LA_K", kV69DefaultLaK)));
    ctx->v69_la_wrap_k = std::max<int32_t>(0, std::min<int32_t>(16, v69_loop_env_int("KIMI_V69_LA_WRAP_K", kV69DefaultLaWrapK)));
    ctx->v69_la_lead = std::max<int32_t>(1, std::min<int32_t>(3, v69_loop_env_int("KIMI_V69_LA_LEAD", kV69DefaultLaLead)));
    ctx->v69_gap_step_cap = std::max<int32_t>(0, std::min<int32_t>(128, v69_loop_env_int("KIMI_V69_GAP_PF_STEP_CAP", kV69DefaultGapStepCap)));
    ctx->v69_la_thresh = std::max<float>(0.0f, std::min<float>(0.99f, v69_loop_env_float("KIMI_V69_LA_THRESH", kV69DefaultLaThresh)));
    ctx->v69_la_always = (v69_loop_env_int("KIMI_V69_LA_ALWAYS", 0) != 0);
    if (const char* lh = std::getenv("KIMI_V69_LOOKAHEAD_HEADS")) {
        if (lh[0] != '\0') {
            FILE* fp = std::fopen(lh, "rb");
            if (fp) {
                uint32_t hdr[4] = {};
                constexpr uint32_t kSd81Magic = 0x31384453u;  // "SD81"
                const size_t nhdr = std::fread(hdr, sizeof(uint32_t), 4, fp);
                if (nhdr == 4 && hdr[0] == kSd81Magic) {
                    uint32_t hdr2[4] = {};
                    if (std::fread(hdr2, sizeof(uint32_t), 4, fp) == 4 &&
                        static_cast<int32_t>(hdr[2]) == kV69LookaheadNumMoeLayers &&
                        static_cast<int32_t>(hdr[3]) == kTp8LoopLatentDim &&
                        static_cast<int32_t>(hdr2[0]) == kTp8LoopNumExpertsTotal) {
                        const size_t w_n = static_cast<size_t>(kV69LookaheadNumMoeLayers) * kTp8LoopNumExpertsTotal * kTp8LoopLatentDim;
                        const size_t b_n = static_cast<size_t>(kV69LookaheadNumMoeLayers) * kTp8LoopNumExpertsTotal;
                        std::vector<uint16_t> hW(w_n), hB(b_n);
                        if (std::fread(hW.data(), sizeof(uint16_t), w_n, fp) == w_n &&
                            std::fread(hB.data(), sizeof(uint16_t), b_n, fp) == b_n) {
                            ctx->v69_la_W_full.resize(w_n);
                            ctx->v69_la_b.resize(b_n);
                            #pragma omp parallel for schedule(static)
                            for (size_t i = 0; i < w_n; ++i) {
                                ctx->v69_la_W_full[i] = v69_f16_to_f32(hW[i]);
                            }
                            for (size_t i = 0; i < b_n; ++i) {
                                ctx->v69_la_b[i] = v69_f16_to_f32(hB[i]);
                            }
                            ctx->v69_la_is_sd81 = true;
                            ctx->v69_la_ready = true;
                            ctx->bg_preload_enabled = 1;
                            if (ctx->moe_api.warm_dram_sq2_layer != nullptr) {
                                std::lock_guard<std::mutex> lk(ctx->bg_mutex);
                                start_bg_workers_locked(ctx);
                            }
                            std::fprintf(
                                stderr,
                                "[KIMI-SD81] Loaded Full-Rank Synapse-Direct V8.1 Routers (SD81, %.2f MiB FP16 -> %.2f GiB FP32): "
                                "lead=%d k=%d wrap_k=%d cap=%d thresh=%.2f always=%d\n",
                                static_cast<double>(w_n * 2u + b_n * 2u) / (1024.0 * 1024.0),
                                static_cast<double>(w_n * 4u) / (1024.0 * 1024.0 * 1024.0),
                                ctx->v69_la_lead, ctx->v69_la_k, ctx->v69_la_wrap_k,
                                ctx->v69_gap_step_cap, ctx->v69_la_thresh, ctx->v69_la_always ? 1 : 0);
                        }
                    }
                } else if (nhdr == 4 &&
                    hdr[0] == kV69LookaheadMagic &&
                    static_cast<int32_t>(hdr[1]) == kV69LookaheadNumMoeLayers &&
                    static_cast<int32_t>(hdr[2]) == kTp8LoopLatentDim &&
                    static_cast<int32_t>(hdr[3]) == kTp8LoopNumExpertsTotal) {
                    const size_t u_n = static_cast<size_t>(kV69LookaheadNumMoeLayers) * kV69LookaheadRank * kTp8LoopLatentDim;
                    const size_t v_n = static_cast<size_t>(kV69LookaheadNumMoeLayers) * kTp8LoopNumExpertsTotal * kV69LookaheadRank;
                    const size_t b_n = static_cast<size_t>(kV69LookaheadNumMoeLayers) * kTp8LoopNumExpertsTotal;
                    std::vector<uint16_t> hU(u_n), hV(v_n);
                    ctx->v69_la_b.resize(b_n);
                    if (std::fread(hU.data(), sizeof(uint16_t), u_n, fp) == u_n &&
                        std::fread(hV.data(), sizeof(uint16_t), v_n, fp) == v_n &&
                        std::fread(ctx->v69_la_b.data(), sizeof(float), b_n, fp) == b_n) {
                        ctx->v69_la_U.resize(u_n);
                        ctx->v69_la_V.resize(v_n);
                        for (size_t i = 0; i < u_n; ++i) ctx->v69_la_U[i] = v69_f16_to_f32(hU[i]);
                        for (size_t i = 0; i < v_n; ++i) ctx->v69_la_V[i] = v69_f16_to_f32(hV[i]);
                        ctx->v69_la_ready = true;
                        ctx->bg_preload_enabled = 1;
                        if (ctx->moe_api.warm_dram_sq2_layer != nullptr) {
                            std::lock_guard<std::mutex> lk(ctx->bg_mutex);
                            start_bg_workers_locked(ctx);
                        }
                        std::fprintf(
                            stderr,
                            "[KIMI-V69-LA] Loaded Rank-64 Lookahead Router Heads ('LV69', %.2f MiB FP16): "
                            "lead=%d k=%d wrap_k=%d cap=%d thresh=%.2f always=%d\n",
                            static_cast<double>(u_n * 2u + v_n * 2u + b_n * 4u) / (1024.0 * 1024.0),
                            ctx->v69_la_lead, ctx->v69_la_k, ctx->v69_la_wrap_k,
                            ctx->v69_gap_step_cap, ctx->v69_la_thresh, ctx->v69_la_always ? 1 : 0);
                    }
                }
                std::fclose(fp);
            }
        }
    }

    return static_cast<void*>(ctx);
}

void kimi_tp8_loop_destroy(void* handle) {
    if (handle == nullptr) return;
    auto* ctx = static_cast<KimiTp8LoopContext*>(handle);
    // バッファ・コンテキスト解放より先に裏 I/O ワーカーを確実に停止・join する
    stop_bg_worker(ctx);
    if (ctx->precision_audit_fp != nullptr) {
        std::fclose(ctx->precision_audit_fp);
        ctx->precision_audit_fp = nullptr;
    }
    if (ctx->v69_trace_fp != nullptr) {
        std::fclose(ctx->v69_trace_fp);
        ctx->v69_trace_fp = nullptr;
    }
    if (ctx->v69_la_ready) {
        std::fprintf(
            stderr,
            "[KIMI-V69-LA] Summary: wrap_enq=%llu intra_enq=%llu bg_loaded=%d bg_cached=%d la_compute_ms=%.2f bg_busy_ms=%.2f\n",
            static_cast<unsigned long long>(ctx->v69_la_wrap_enq),
            static_cast<unsigned long long>(ctx->v69_la_intra_enq),
            ctx->bg_loaded_exps, ctx->bg_already_cached_exps,
            ctx->v69_la_compute_ms, ctx->bg_worker_busy_ms);
    }
    if (ctx->v69_steps_tot > 0u) {
        const double inv = 1.0 / static_cast<double>(ctx->v69_steps_tot);
        std::fprintf(
            stderr,
            "[KIMI-V69-BREAKDOWN] steps=%llu avg_step_ms=%.2f (attn=%.2f moe_pre=%.2f router=%.2f moe_fwd=%.2f [io=%.2f gpu=%.2f] moe_post=%.2f)\n",
            static_cast<unsigned long long>(ctx->v69_steps_tot),
            ctx->v69_sum_total_ms * inv, ctx->v69_sum_attn_ms * inv, ctx->v69_sum_moe_pre_ms * inv,
            ctx->v69_sum_router_ms * inv, ctx->v69_sum_moe_fwd_ms * inv,
            ctx->v69_sum_moe_io_ms * inv, ctx->v69_sum_moe_gpu_ms * inv, ctx->v69_sum_moe_post_ms * inv);
    }
    ctx->h_embed_buf.release(ctx->pin_api);
    ctx->h_normed_buf.release(ctx->pin_api);
    ctx->r_logits_buf.release(ctx->pin_api);
    ctx->x_lat_buf.release(ctx->pin_api);
    ctx->y_lat_buf.release(ctx->pin_api);
    for (int32_t il = 0; il < kTp8LoopNumLayersTotal; ++il) {
        if (ctx->fine_fadvise_fds[il] >= 0) {
            ::close(ctx->fine_fadvise_fds[il]);
            ctx->fine_fadvise_fds[il] = -1;
        }
    }
    delete ctx;
}

int32_t kimi_tp8_loop_get_info(void* handle, KimiTp8LoopInfo* out_info) {
    if (handle == nullptr || out_info == nullptr) {
        return kErrorInvalidArg;
    }
    const auto* ctx = static_cast<const KimiTp8LoopContext*>(handle);
    int32_t pinned_cnt = 0;
    if (ctx->h_embed_buf.pinned) ++pinned_cnt;
    if (ctx->h_normed_buf.pinned) ++pinned_cnt;
    if (ctx->r_logits_buf.pinned) ++pinned_cnt;
    if (ctx->x_lat_buf.pinned) ++pinned_cnt;
    if (ctx->y_lat_buf.pinned) ++pinned_cnt;

    int32_t cfg_layers = 0;
    for (int32_t il = 0; il < kTp8LoopNumLayersTotal; ++il) {
        if (ctx->layers[il].configured) ++cfg_layers;
    }

    out_info->n_experts = ctx->n_experts;
    out_info->pinned_buffer_count = pinned_cnt;
    out_info->total_buffer_count = 5;
    out_info->n_configured_layers = cfg_layers;
    out_info->n_moe_gpus = ctx->n_moe_gpus;
    out_info->moe_evict_pagecache = ctx->moe_evict_pagecache;
    out_info->spec_prefetch = ctx->spec_prefetch;
    out_info->_reserved_pad = 0;
    out_info->total_dma_bytes = static_cast<int64_t>(
        ctx->h_embed_buf.bytes +
        ctx->h_normed_buf.bytes +
        ctx->r_logits_buf.bytes +
        ctx->x_lat_buf.bytes +
        ctx->y_lat_buf.bytes);
    return 0;
}

int32_t kimi_tp8_loop_get_abi_sizes(KimiTp8LoopAbiSizes* out_sizes) {
    if (out_sizes == nullptr) {
        return kErrorInvalidArg;
    }
    out_sizes->sizeof_tree_verify_plan = static_cast<int64_t>(sizeof(KimiTp8LoopTreeVerifyPlan));
    out_sizes->sizeof_spine_api = static_cast<int64_t>(sizeof(KimiTp8LoopSpineApi));
    out_sizes->sizeof_moe_api = static_cast<int64_t>(sizeof(KimiTp8LoopMoeApi));
    out_sizes->sizeof_route_config = static_cast<int64_t>(sizeof(KimiTp8LoopRouteConfig));
    out_sizes->sizeof_step_stats = static_cast<int64_t>(sizeof(KimiTp8LoopStepStats));
    out_sizes->sizeof_scout_stats = static_cast<int64_t>(sizeof(KimiTp8LoopScoutStats));
    out_sizes->sizeof_info = static_cast<int64_t>(sizeof(KimiTp8LoopInfo));
    return 0;
}

int32_t kimi_tp8_loop_get_pinned_io_ptrs(
    void* handle,
    float** out_h_embed_buf,
    float** out_h_normed_buf) {
    if (handle == nullptr) {
        return kErrorInvalidArg;
    }
    const auto* ctx = static_cast<const KimiTp8LoopContext*>(handle);
    if (out_h_embed_buf != nullptr) *out_h_embed_buf = ctx->h_embed_buf.as_f32();
    if (out_h_normed_buf != nullptr) *out_h_normed_buf = ctx->h_normed_buf.as_f32();
    return 0;
}

int32_t kimi_tp8_loop_configure_moe_pool(
    void* handle,
    void* const* moe_handles,
    int32_t n_moe_gpus,
    const int32_t* owner_lut,
    int32_t n_experts,
    int32_t moe_evict_pagecache,
    int32_t spec_prefetch) {
    if (handle == nullptr || moe_handles == nullptr || owner_lut == nullptr) {
        return kErrorInvalidArg;
    }
    auto* ctx = static_cast<KimiTp8LoopContext*>(handle);
    if (n_moe_gpus <= 0 || n_moe_gpus > kTp8LoopMaxMoeGpus || n_experts != ctx->n_experts) {
        return kErrorInvalidArg;
    }
    for (int32_t g = 0; g < n_moe_gpus; ++g) {
        if (moe_handles[g] == nullptr) {
            return kErrorInvalidArg;
        }
    }
    for (int32_t e = 0; e < n_experts; ++e) {
        if (owner_lut[e] < 0 || owner_lut[e] >= n_moe_gpus) {
            return kErrorInvalidArg;
        }
    }
    // 裏ワーカーが旧 `moe_handles[0]` を実行中であれば安全に完了を待ってから差し替える
    wait_bg_worker_idle(ctx);
    for (int32_t g = 0; g < n_moe_gpus; ++g) {
        ctx->moe_handles[g] = moe_handles[g];
    }
    for (int32_t g = n_moe_gpus; g < kTp8LoopMaxMoeGpus; ++g) {
        ctx->moe_handles[g] = nullptr;
    }
    std::memcpy(ctx->owner_lut, owner_lut, static_cast<size_t>(n_experts) * sizeof(int32_t));
    ctx->n_moe_gpus = n_moe_gpus;
    ctx->moe_evict_pagecache = (moe_evict_pagecache != 0) ? 1 : 0;
    ctx->spec_prefetch = (spec_prefetch != 0) ? 1 : 0;

    // オプトイン 2D (layer, expert) -> gpu テーブル読込 (環境変数 KIMI_V69_OWNER_LUT_2D_PATH)
    ctx->has_owner_lut_2d = false;
    ctx->owner_lut_2d.clear();
    const char* lut2d_env = std::getenv("KIMI_V69_OWNER_LUT_2D_PATH");
    if (lut2d_env != nullptr && lut2d_env[0] != '\0') {
        const size_t want_elems =
            static_cast<size_t>(kTp8LoopNumLayersTotal) * static_cast<size_t>(n_experts);
        FILE* fp = std::fopen(lut2d_env, "rb");
        if (fp != nullptr) {
            std::vector<int32_t> tmp(want_elems);
            const size_t nread = std::fread(tmp.data(), sizeof(int32_t), want_elems, fp);
            std::fclose(fp);
            bool valid = (nread == want_elems);
            for (size_t idx = 0; valid && idx < want_elems; ++idx) {
                if (tmp[idx] < 0 || tmp[idx] >= n_moe_gpus) {
                    valid = false;
                }
            }
            if (valid) {
                ctx->owner_lut_2d = std::move(tmp);
                ctx->has_owner_lut_2d = true;
                std::fprintf(
                    stderr,
                    "[ORCH12-TIER2D] Loaded 2D (layer,expert)->gpu LUT: %s (%dx%d, n_moe_gpus=%d)\n",
                    lut2d_env, kTp8LoopNumLayersTotal, n_experts, n_moe_gpus);
            } else {
                std::fprintf(
                    stderr,
                    "[ORCH12-TIER2D] WARN: invalid 2D LUT %s (nread=%zu/%zu) -> fallback 1D\n",
                    lut2d_env, nread, want_elems);
            }
        }
    }
    return 0;
}

int32_t kimi_tp8_loop_configure_layer(
    void* handle,
    int32_t layer_idx,
    int32_t is_dsa,
    const float* r_bias,
    const char* sq2_path,
    const char* fine_path,
    int32_t default_m_active) {
    if (handle == nullptr || layer_idx < 0 || layer_idx >= kTp8LoopNumLayersTotal || default_m_active < 0) {
        return kErrorInvalidArg;
    }
    auto* ctx = static_cast<KimiTp8LoopContext*>(handle);
    if (layer_idx >= 1) {
        if (r_bias == nullptr || sq2_path == nullptr || sq2_path[0] == '\0') {
            return kErrorInvalidArg;
        }
    }

    LayerEntry& entry = ctx->layers[layer_idx];
    entry.is_dsa = (is_dsa != 0) ? 1 : 0;
    entry.default_m_active = default_m_active;
    if (layer_idx >= 1) {
        entry.r_bias.assign(r_bias, r_bias + ctx->n_experts);
        entry.sq2_path = sq2_path;
        entry.fine_path = (fine_path != nullptr) ? fine_path : "";
    } else {
        entry.r_bias.clear();
        entry.sq2_path.clear();
        entry.fine_path.clear();
    }
    entry.configured = true;
    return 0;
}

int32_t kimi_tp8_loop_reset_prefetch_history(void* handle) {
    if (handle == nullptr) {
        return kErrorInvalidArg;
    }
    auto* ctx = static_cast<KimiTp8LoopContext*>(handle);
    for (int32_t il = 0; il < kTp8LoopNumLayersTotal; ++il) {
        ctx->prev_layer_exps[il].clear();
    }
    return 0;
}

int32_t kimi_tp8_loop_set_scout_bg_preload(
    void* handle,
    int32_t enabled,
    int32_t max_experts_per_layer,
    float min_neural_mass) {
    if (handle == nullptr ||
        max_experts_per_layer < 0 ||
        std::isnan(min_neural_mass) ||
        min_neural_mass < 0.0f) {
        return kErrorInvalidArg;
    }
    auto* ctx = static_cast<KimiTp8LoopContext*>(handle);
    const int32_t eff_enabled = (enabled != 0) ? 1 : 0;
    const int32_t clamped_max = std::min<int32_t>(max_experts_per_layer, kTp8LoopBgMaxExpsPerJob);

    ctx->bg_preload_enabled = eff_enabled;
    ctx->bg_max_experts_per_layer = clamped_max;
    ctx->bg_min_neural_mass = min_neural_mass;

    // `enabled != 0` かつ `warm_dram_sq2_layer != nullptr` の場合のみ常駐ワーカーを遅延起動する
    if (eff_enabled != 0 && ctx->moe_api.warm_dram_sq2_layer != nullptr) {
        std::memset(ctx->bg_enqueued_bitmap, 0, sizeof(ctx->bg_enqueued_bitmap));
        std::lock_guard<std::mutex> lk(ctx->bg_mutex);
        start_bg_workers_locked(ctx);
    }
    return 0;
}

int32_t kimi_tp8_loop_flush_bg_preload(
    void* handle,
    int32_t* out_enqueued,
    int32_t* out_loaded,
    int32_t* out_already_cached,
    double* out_bg_ms) {
    if (handle == nullptr) {
        return kErrorInvalidArg;
    }
    auto* ctx = static_cast<KimiTp8LoopContext*>(handle);
    int32_t enq = 0;
    int32_t ld = 0;
    int32_t cached = 0;
    double bg_ms = 0.0;
    {
        std::unique_lock<std::mutex> lk(ctx->bg_mutex);
        if (ctx->bg_worker_started) {
            ctx->bg_done_cv.wait(lk, [ctx]() {
                return (ctx->bg_count == 0 && ctx->bg_in_flight_cnt == 0) || ctx->bg_stop;
            });
        }
        enq = ctx->bg_enqueued_exps;
        ld = ctx->bg_loaded_exps;
        cached = ctx->bg_already_cached_exps;
        bg_ms = ctx->bg_worker_busy_ms;
        ctx->bg_enqueued_exps = 0;
        ctx->bg_loaded_exps = 0;
        ctx->bg_already_cached_exps = 0;
        ctx->bg_worker_busy_ms = 0.0;
    }
    std::memset(ctx->bg_enqueued_bitmap, 0, sizeof(ctx->bg_enqueued_bitmap));
    if (out_enqueued != nullptr) *out_enqueued = enq;
    if (out_loaded != nullptr) *out_loaded = ld;
    if (out_already_cached != nullptr) *out_already_cached = cached;
    if (out_bg_ms != nullptr) *out_bg_ms = bg_ms;
    return 0;
}

int32_t kimi_tp8_loop_set_neural_link_csr(
    void* handle,
    const int32_t* indptr,
    int32_t indptr_len,
    const int32_t* dst_layers,
    const int32_t* dst_exps,
    const float* weights,
    int32_t nnz,
    int32_t max_lookahead_exps_per_layer,
    float min_weight) {
    if (handle == nullptr ||
        nnz < 0 ||
        max_lookahead_exps_per_layer < 0 ||
        std::isnan(min_weight) ||
        min_weight < 0.0f) {
        return kErrorInvalidArg;
    }
    auto* ctx = static_cast<KimiTp8LoopContext*>(handle);

    // `nnz == 0` または `indptr == nullptr` で CSR 先読みを安全にクリアする
    if (nnz == 0 || indptr == nullptr) {
        ctx->nl_csr_loaded = false;
        ctx->nl_indptr.clear();
        ctx->nl_dst_layers.clear();
        ctx->nl_dst_exps.clear();
        ctx->nl_weights.clear();
        ctx->nl_max_lookahead_exps_per_layer =
            std::min<int32_t>(max_lookahead_exps_per_layer, kTp8LoopBgMaxExpsPerJob);
        ctx->nl_min_weight = min_weight;
        return 0;
    }

    const int32_t expected_indptr_len = kTp8LoopNumLayersTotal * ctx->n_experts + 1;
    if (indptr_len != expected_indptr_len ||
        dst_layers == nullptr ||
        dst_exps == nullptr ||
        weights == nullptr) {
        return kErrorInvalidArg;
    }
    if (indptr[0] != 0 || indptr[indptr_len - 1] != nnz) {
        return kErrorInvalidArg;
    }
    for (int32_t i = 0; i < indptr_len - 1; ++i) {
        if (indptr[i] < 0 || indptr[i] > indptr[i + 1]) {
            return kErrorInvalidArg;
        }
    }

    // 検証済みの一時配列を構築してからスワップするため、不正入力時も既存 CSR を破壊しない
    std::vector<int32_t> new_indptr(indptr, indptr + indptr_len);
    std::vector<uint16_t> new_dst_layers(static_cast<size_t>(nnz));
    std::vector<uint16_t> new_dst_exps(static_cast<size_t>(nnz));
    std::vector<float> new_weights(static_cast<size_t>(nnz));
    for (int32_t i = 0; i < nnz; ++i) {
        const int32_t dl = dst_layers[i];
        const int32_t de = dst_exps[i];
        const float w = weights[i];
        if (dl < 1 || dl >= kTp8LoopNumLayersTotal ||
            de < 0 || de >= ctx->n_experts ||
            !std::isfinite(w) || w < 0.0f) {
            return kErrorInvalidArg;
        }
        new_dst_layers[static_cast<size_t>(i)] = static_cast<uint16_t>(dl);
        new_dst_exps[static_cast<size_t>(i)] = static_cast<uint16_t>(de);
        new_weights[static_cast<size_t>(i)] = w;
    }

    ctx->nl_indptr.swap(new_indptr);
    ctx->nl_dst_layers.swap(new_dst_layers);
    ctx->nl_dst_exps.swap(new_dst_exps);
    ctx->nl_weights.swap(new_weights);
    ctx->nl_max_lookahead_exps_per_layer =
        std::min<int32_t>(max_lookahead_exps_per_layer, kTp8LoopBgMaxExpsPerJob);
    ctx->nl_min_weight = min_weight;
    ctx->nl_csr_loaded = true;

    if (ctx->bg_preload_enabled != 0 && ctx->moe_api.warm_dram_sq2_layer != nullptr) {
        std::lock_guard<std::mutex> lk(ctx->bg_mutex);
        start_bg_workers_locked(ctx);
    }
    return 0;
}

void kimi_tp8_loop_scout_stats_reset(
    KimiTp8LoopScoutStats* scout,
    float min_score_margin,
    int32_t n_experts) {
    if (scout == nullptr) return;
    scout->min_score_margin = (min_score_margin >= 0.0f) ? min_score_margin : 0.0f;
    scout->n_experts = (n_experts > 0 && n_experts <= kTp8LoopMaxExperts) ? n_experts : kTp8LoopNumExpertsTotal;
    scout->total_hot_mass = 0.0;
    scout->total_mass = 0.0;
    scout->observed_calls = 0;
    scout->_reserved_pad = 0;
    constexpr size_t kTotalSlots = static_cast<size_t>(kTp8LoopNumLayersTotal) * static_cast<size_t>(kTp8LoopNumExpertsTotal);
    std::memset(scout->layer_mass, 0, kTotalSlots * sizeof(double));
    std::memset(scout->layer_hits, 0, kTotalSlots * sizeof(int32_t));
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < kTotalSlots; ++i) {
        scout->layer_max_margin[i] = neg_inf;
    }
}

int32_t kimi_tp8_loop_select_routed_experts(
    const float* r_probs,
    const float* r_bias,
    const uint8_t* hot_mask,
    int32_t n_tok,
    const KimiTp8LoopRouteConfig* route_cfg,
    int32_t* out_exp_ids,
    float* out_route_w,
    int32_t* out_hot_selected,
    int32_t* out_cold_selected,
    int32_t* out_unique_selected) {
    if (route_cfg == nullptr || n_tok <= 0 || n_tok > kTp8LoopMaxStepTokens ||
        route_cfg->n_experts <= 0 || route_cfg->n_experts > kTp8LoopMaxExperts) {
        return kErrorInvalidArg;
    }
    const size_t mat_elems = static_cast<size_t>(n_tok) * static_cast<size_t>(route_cfg->n_experts);
    std::vector<float> sel_buf(mat_elems);
    std::vector<float> sel_eff_buf(mat_elems);
    std::vector<float> elig_scores_buf(mat_elems);
    return select_routed_experts_core(
        r_probs,
        r_bias,
        hot_mask,
        n_tok,
        route_cfg,
        sel_buf.data(),
        sel_eff_buf.data(),
        elig_scores_buf.data(),
        out_exp_ids,
        out_route_w,
        out_hot_selected,
        out_cold_selected,
        out_unique_selected);
}

int32_t kimi_tp8_loop_scout_observe_layer(
    KimiTp8LoopScoutStats* scout,
    int32_t layer_idx,
    const float* r_probs,
    const float* r_bias,
    const uint8_t* hot_mask,
    int32_t n_tok,
    int32_t k_active) {
    if (scout == nullptr || r_probs == nullptr || r_bias == nullptr ||
        layer_idx < 0 || layer_idx >= kTp8LoopNumLayersTotal ||
        n_tok <= 0 || n_tok > kTp8LoopMaxStepTokens ||
        k_active <= 0 || k_active > kTp8LoopMaxActiveK) {
        return kErrorInvalidArg;
    }
    const int32_t n_exp = scout->n_experts;
    if (n_exp <= 0 || n_exp > kTp8LoopMaxExperts) {
        return kErrorInvalidArg;
    }
    std::vector<float> sel_mat(static_cast<size_t>(n_tok) * static_cast<size_t>(n_exp));
    for (int32_t t = 0; t < n_tok; ++t) {
        const float* p_row = r_probs + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
        float* s_row = sel_mat.data() + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
        for (int32_t e = 0; e < n_exp; ++e) {
            s_row[e] = p_row[e] + r_bias[e];
        }
    }
    scout_observe_layer_from_sel(scout, layer_idx, r_probs, sel_mat.data(), hot_mask, n_tok, n_exp, k_active);
    return 0;
}

int32_t kimi_tp8_loop_set_spec_ffn_approx(
    void* handle,
    int32_t branch_expert_pool_cap,
    const uint8_t* layer_skip_mask_93) {
    if (!handle || branch_expert_pool_cap < 0) {
        return kErrorInvalidArg;
    }
    auto* ctx = static_cast<KimiTp8LoopContext*>(handle);
    if (branch_expert_pool_cap > ctx->n_experts) {
        branch_expert_pool_cap = ctx->n_experts;
    }
    ctx->spec_branch_pool_cap = branch_expert_pool_cap;
    if (layer_skip_mask_93 != nullptr) {
        for (int32_t il = 0; il < kTp8LoopNumLayersTotal; ++il) {
            ctx->spec_layer_skip_mask[il] = (il >= 1 && layer_skip_mask_93[il] != 0u) ? 1u : 0u;
        }
    } else {
        std::memset(ctx->spec_layer_skip_mask, 0, sizeof(ctx->spec_layer_skip_mask));
    }
    return 0;
}

int32_t kimi_tp8_loop_set_override_layer_m_schedule(
    void* handle,
    const int32_t* layer_m_93) {
    if (!handle) {
        return kErrorInvalidArg;
    }
    auto* ctx = static_cast<KimiTp8LoopContext*>(handle);
    if (layer_m_93 == nullptr) {
        ctx->has_override_layer_m = false;
        for (int32_t il = 0; il < kTp8LoopNumLayersTotal; ++il) {
            ctx->override_layer_m[il] = -1;
        }
        return 0;
    }
    bool any_active = false;
    for (int32_t il = 0; il < kTp8LoopNumLayersTotal; ++il) {
        const int32_t mv = layer_m_93[il];
        ctx->override_layer_m[il] = (mv >= 0) ? mv : -1;
        if (mv >= 0) any_active = true;
    }
    ctx->has_override_layer_m = any_active;
    return 0;
}

int32_t kimi_tp8_loop_set_delta_route_range(
    void* handle,
    int32_t enabled,
    int32_t start_layer,
    int32_t end_layer,
    float outside_cache_bias,
    int32_t outside_max_cold,
    int32_t outside_k_active) {
    if (handle == nullptr) return kErrorInvalidArg;
    auto* ctx = static_cast<KimiTp8LoopContext*>(handle);
    if (enabled == 0) {
        ctx->has_delta_route_range = false;
        ctx->delta_route_start_layer = 1;
        ctx->delta_route_end_layer = kTp8LoopNumLayersTotal - 1;
        ctx->delta_outside_cache_bias = 0.0f;
        ctx->delta_outside_max_cold = -1;
        ctx->delta_outside_k_active = 0;
        return 0;
    }
    ctx->has_delta_route_range = true;
    ctx->delta_route_start_layer = std::max<int32_t>(1, std::min<int32_t>(kTp8LoopNumLayersTotal - 1, start_layer));
    ctx->delta_route_end_layer = std::max<int32_t>(1, std::min<int32_t>(kTp8LoopNumLayersTotal - 1, end_layer));
    ctx->delta_outside_cache_bias = outside_cache_bias;
    ctx->delta_outside_max_cold = outside_max_cold;
    ctx->delta_outside_k_active = std::max<int32_t>(0, std::min<int32_t>(kTp8LoopMaxActiveK, outside_k_active));
    return 0;
}

int32_t kimi_tp8_loop_set_state2_moe_pool(
    void* handle,
    void* const* handles,
    int32_t n_gpus,
    const int32_t* owner_lut,
    int32_t n_experts) {
    if (handle == nullptr) return kErrorInvalidArg;
    auto* ctx = static_cast<KimiTp8LoopContext*>(handle);
    if (handles == nullptr || n_gpus <= 0) {
        ctx->state2_pool_active = false;
        ctx->state2_pool_n_gpus = 0;
        return 0;
    }
    if (n_gpus > kTp8LoopMaxMoeGpus || owner_lut == nullptr || n_experts <= 0 || n_experts > kTp8LoopMaxExperts) {
        return kErrorInvalidArg;
    }
    for (int32_t g = 0; g < n_gpus; ++g) {
        if (handles[g] == nullptr) return kErrorInvalidArg;
        ctx->state2_pool_handles[g] = handles[g];
    }
    for (int32_t e = 0; e < n_experts; ++e) {
        const int32_t ow = owner_lut[e];
        if (ow < 0 || ow >= n_gpus) return kErrorInvalidArg;
        ctx->state2_pool_owner_lut[e] = ow;
    }
    ctx->state2_pool_n_gpus = n_gpus;
    return 0;
}

int32_t kimi_tp8_loop_set_state2_pool_active(
    void* handle,
    int32_t active,
    int32_t start_layer,
    int32_t end_layer) {
    if (handle == nullptr) return kErrorInvalidArg;
    auto* ctx = static_cast<KimiTp8LoopContext*>(handle);
    if (active == 0 || ctx->state2_pool_n_gpus <= 0) {
        ctx->state2_pool_active = false;
        ctx->state2_pool_start_layer = 1;
        ctx->state2_pool_end_layer = kTp8LoopNumLayersTotal - 1;
        return 0;
    }
    ctx->state2_pool_active = true;
    ctx->state2_pool_start_layer = std::max<int32_t>(1, std::min<int32_t>(kTp8LoopNumLayersTotal - 1, start_layer));
    ctx->state2_pool_end_layer = std::max<int32_t>(1, std::min<int32_t>(kTp8LoopNumLayersTotal - 1, end_layer));
    return 0;
}


// v6.9 Model-Co-Located Rank-64 Lookahead Router 推論 + 非ブロッキング DRAM 先読み投入
static void v69_run_lookahead_and_enqueue(
    KimiTp8LoopContext* ctx,
    int32_t src_il,
    int32_t tgt_il,
    const float* x_lat_last,
    int32_t k_budget,
    bool is_wrap,
    int32_t* io_step_enq) {
    if (!ctx->v69_la_ready || k_budget <= 0 || ctx->n_moe_gpus <= 0 ||
        ctx->moe_handles[0] == nullptr || ctx->moe_api.warm_dram_sq2_layer == nullptr) {
        return;
    }
    if (src_il < 1 || src_il > kV69LookaheadNumMoeLayers ||
        tgt_il < 1 || tgt_il >= kTp8LoopNumLayersTotal ||
        !ctx->layers[tgt_il].configured || ctx->layers[tgt_il].sq2_path.empty()) {
        return;
    }
    const double t0 = now_ms();
    const size_t l_idx = static_cast<size_t>(src_il - 1);
    const float* b_l = ctx->v69_la_b.data() + l_idx * kTp8LoopNumExpertsTotal;

    // ターゲット層 `tgt_il` で VRAM 常駐中のエキスパートを除外するための軽量ビットマップ
    uint8_t tgt_hot[kTp8LoopMaxExperts] = {};
    if (ctx->moe_api.get_layer_hot_bitmap != nullptr) {
        for (int32_t g = 0; g < ctx->n_moe_gpus; ++g) {
            (void)ctx->moe_api.get_layer_hot_bitmap(ctx->moe_handles[g], tgt_il, tgt_hot);
        }
    }

    const float logit_thresh = (ctx->v69_la_thresh <= 0.001f)
        ? -1e9f
        : std::log(ctx->v69_la_thresh / (1.0f - ctx->v69_la_thresh));
    struct LaCand { int32_t e; float sc; };
    LaCand cands[kTp8LoopMaxExperts];
    int32_t n_cands = 0;

    if (ctx->v69_la_is_sd81) {
        const float* W_l = ctx->v69_la_W_full.data() +
            l_idx * static_cast<size_t>(kTp8LoopNumExpertsTotal) * static_cast<size_t>(kTp8LoopLatentDim);
        float scores[kTp8LoopNumExpertsTotal];
        #pragma omp parallel for schedule(static)
        for (int32_t e = 0; e < kTp8LoopNumExpertsTotal; ++e) {
            if (tgt_hot[e] != 0u) {
                scores[e] = -1e9f;
                continue;
            }
            const float* w_row = W_l + static_cast<size_t>(e) * static_cast<size_t>(kTp8LoopLatentDim);
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int32_t d = 0; d < kTp8LoopLatentDim; d += 4) {
                a0 += w_row[d + 0] * x_lat_last[d + 0];
                a1 += w_row[d + 1] * x_lat_last[d + 1];
                a2 += w_row[d + 2] * x_lat_last[d + 2];
                a3 += w_row[d + 3] * x_lat_last[d + 3];
            }
            scores[e] = b_l[e] + ((a0 + a1) + (a2 + a3));
        }
        for (int32_t e = 0; e < kTp8LoopNumExpertsTotal; ++e) {
            if (tgt_hot[e] == 0u && scores[e] >= logit_thresh) {
                cands[n_cands++] = {e, scores[e]};
            }
        }
    } else {
        const float* U_l = ctx->v69_la_U.data() + l_idx * kV69LookaheadRank * kTp8LoopLatentDim;
        const float* V_l = ctx->v69_la_V.data() + l_idx * kTp8LoopNumExpertsTotal * kV69LookaheadRank;
        float z[kV69LookaheadRank];
        for (int32_t r = 0; r < kV69LookaheadRank; ++r) {
            const float* u_row = U_l + static_cast<size_t>(r) * kTp8LoopLatentDim;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (int32_t d = 0; d < kTp8LoopLatentDim; d += 4) {
                acc0 += u_row[d + 0] * x_lat_last[d + 0];
                acc1 += u_row[d + 1] * x_lat_last[d + 1];
                acc2 += u_row[d + 2] * x_lat_last[d + 2];
                acc3 += u_row[d + 3] * x_lat_last[d + 3];
            }
            z[r] = (acc0 + acc1) + (acc2 + acc3);
        }
        for (int32_t e = 0; e < kTp8LoopNumExpertsTotal; ++e) {
            if (tgt_hot[e] != 0u) continue;
            const float* v_row = V_l + static_cast<size_t>(e) * kV69LookaheadRank;
            float acc = b_l[e];
            for (int32_t r = 0; r < kV69LookaheadRank; ++r) {
                acc += v_row[r] * z[r];
            }
            if (acc >= logit_thresh) {
                cands[n_cands++] = {e, acc};
            }
        }
    }
    ctx->v69_la_compute_ms += (now_ms() - t0);
    if (n_cands <= 0) return;

    const int32_t take = std::min<int32_t>(k_budget, n_cands);
    std::partial_sort(cands, cands + take, cands + n_cands,
                      [](const LaCand& a, const LaCand& b) { return a.sc > b.sc; });

    BgPreloadJob job{};
    job.moe_handle = ctx->moe_handles[0];
    job.layer_idx = tgt_il;
    const std::string& sp = ctx->layers[tgt_il].sq2_path;
    if (sp.size() >= kTp8LoopBgMaxPathBytes) return;
    std::memcpy(job.sq2_path, sp.c_str(), sp.size() + 1u);
    job.n_exps = take;
    for (int32_t i = 0; i < take; ++i) {
        job.exp_ids[i] = cands[i].e;
    }

    {
        std::lock_guard<std::mutex> lk(ctx->bg_mutex);
        if (ctx->bg_count < 2048) {
            ctx->bg_ring[ctx->bg_tail] = job;
            ctx->bg_tail = (ctx->bg_tail + 1) % 2048;
            ctx->bg_count += 1;
            ctx->bg_enqueued_exps += take;
            ctx->bg_cv.notify_one();
            if (is_wrap) ctx->v69_la_wrap_enq += static_cast<uint64_t>(take);
            else ctx->v69_la_intra_enq += static_cast<uint64_t>(take);
            if (io_step_enq != nullptr) *io_step_enq += take;
        }
    }
}

int32_t kimi_tp8_loop_run_step(
    void* handle,
    const float* h_embed_host,
    int32_t n_tok,
    int32_t anchor_token_id,
    const int32_t* layer_ids,
    int32_t n_layers,
    const KimiTp8LoopTreeVerifyPlan* tree_plan,
    int32_t save_snapshot,
    int32_t export_dsa_layer,
    const int32_t* custom_aux_slots,
    int32_t run_lm_head,
    int32_t last_token_only,
    float* out_h_normed_host,
    const KimiTp8LoopRouteConfig* route_cfg,
    KimiTp8LoopScoutStats* scout_out,
    KimiTp8LoopStepStats* stats_out) {
    if (handle == nullptr || layer_ids == nullptr || route_cfg == nullptr) {
        return kErrorInvalidArg;
    }
    // `h_embed_host == nullptr` は中間層 (例: L55 早期枝刈り後の L56..L92 再開) のみ許可
    if (h_embed_host == nullptr && (n_layers <= 0 || layer_ids[0] <= 0)) {
        return kErrorInvalidArg;
    }
    auto* ctx = static_cast<KimiTp8LoopContext*>(handle);
    if (n_tok <= 0 || n_tok > kTp8LoopMaxStepTokens ||
        n_layers <= 0 || n_layers > kTp8LoopNumLayersTotal ||
        route_cfg->n_experts != ctx->n_experts ||
        route_cfg->k_active <= 0 || route_cfg->k_active > kTp8LoopMaxActiveK ||
        route_cfg->k_active > ctx->n_experts ||
        route_cfg->cache_bias < 0.0f ||
        route_cfg->cold_score_margin < 0.0f) {
        return kErrorInvalidArg;
    }
    if (tree_plan != nullptr) {
        if (tree_plan->n_nodes != n_tok || n_tok > kTp8LoopMaxTreeNodes) {
            return kErrorInvalidArg;
        }
    }
    if (run_lm_head != 0) {
        if (out_h_normed_host == nullptr) {
            return kErrorInvalidArg;
        }
        if (ctx->spine_api.finalize_hidden == nullptr) {
            return kErrorMissingApiFn;
        }
    }

    // 事前層・MoE 構成チェック (途中失敗による Spine KV/KDA 状態の半端更新を防止)
    bool has_any_moe_layer = false;
    for (int32_t idx = 0; idx < n_layers; ++idx) {
        const int32_t il = layer_ids[idx];
        if (il < 0 || il >= kTp8LoopNumLayersTotal || !ctx->layers[il].configured) {
            return kErrorLayerUnconfigured;
        }
        if (custom_aux_slots != nullptr && custom_aux_slots[il] >= 0 &&
            ctx->spine_api.record_aux_hidden_slot == nullptr) {
            return kErrorMissingApiFn;
        }
        if (tree_plan != nullptr) {
            if (ctx->layers[il].is_dsa != 0 && ctx->spine_api.dsa_layer_tree_step == nullptr) {
                return kErrorMissingApiFn;
            }
            if (ctx->layers[il].is_dsa == 0 && ctx->spine_api.kda_layer_tree_step == nullptr) {
                return kErrorMissingApiFn;
            }
        }
        if (il >= 1) {
            has_any_moe_layer = true;
        }
    }
    if (has_any_moe_layer && ctx->n_moe_gpus <= 0) {
        return kErrorMoeUnconfigured;
    }

    const double t_total0 = now_ms();
    const bool do_audit = (ctx->precision_audit_fp != nullptr);
    int32_t audit_cold_blocked_cnt = 0;
    double  audit_cold_blocked_mass = 0.0;
    double  audit_unbiased_top8_mass = 0.0;
    int32_t audit_selected_hot_total = 0;
    int32_t audit_selected_cold_total = 0;
    int32_t audit_sample_l1[8] = {};
    int32_t audit_sample_l46[8] = {};
    int32_t audit_sample_l92[8] = {};
    KimiTp8LoopStepStats st{};

    const int32_t n_exp = ctx->n_experts;
    const int32_t k_use = route_cfg->k_active;
    const bool need_hot_bitmap =
        (route_cfg->cache_bias > 0.0f ||
         route_cfg->max_cold_experts >= 0 ||
         route_cfg->cold_anchor_only != 0 ||
         route_cfg->cold_score_margin > 0.0f ||
         ctx->has_delta_route_range ||
         scout_out != nullptr) &&
        (ctx->moe_api.get_layer_hot_bitmap != nullptr);

    const bool run_nl_lookahead =
        (ctx->bg_preload_enabled != 0 &&
         ctx->nl_csr_loaded &&
         ctx->nl_max_lookahead_exps_per_layer > 0 &&
         ctx->moe_api.warm_dram_sq2_layer != nullptr);
    if (run_nl_lookahead) {
        // ステップ単位の軽量重複投入防止ビットマップを O(83 KiB) 初期化
        std::memset(ctx->nl_step_enqueued_bitmap, 0, sizeof(ctx->nl_step_enqueued_bitmap));
    }

    // 1) ピン留め済み `h_embed_buf` へ入力埋め込みをステージして `begin_step` 実行
    //    (`h_embed_host == nullptr` 時は中間層再開として既存 GPU `d_single_h_cur` を維持)
    int32_t rc = 0;
    if (h_embed_host != nullptr) {
        float* const pinned_embed = ctx->h_embed_buf.as_f32();
        const size_t embed_bytes =
            static_cast<size_t>(n_tok) * static_cast<size_t>(kTp8LoopHiddenDim) * sizeof(float);
        if (h_embed_host != pinned_embed) {
            std::memcpy(pinned_embed, h_embed_host, embed_bytes);
        }
        rc = ctx->spine_api.begin_step(ctx->spine_api.spine_handle, pinned_embed, n_tok, anchor_token_id);
        if (rc != 0) {
            return rc;
        }
    }

    const uint32_t v69_cur_step_id = ctx->v69_trace_step_id++;
    int32_t v69_step_pf_enq = 0;
    float* const pinned_r_logits = ctx->r_logits_buf.as_f32();
    float* const pinned_x_lat = ctx->x_lat_buf.as_f32();
    float* const pinned_y_lat = ctx->y_lat_buf.as_f32();

    // 2) 全層シングルループ (Python 往復ゼロ・ページ可能バウンスゼロ)
    const bool is_pass1_capture =
        (h_embed_host != nullptr && ctx->tail_probe_capture_layer >= 0 &&
         n_tok > 0 && n_tok <= kTp8LoopMaxTreeNodes);
    if (is_pass1_capture) {
        ctx->last_pass1_n_tok = n_tok;
    }
    for (int32_t idx = 0; idx < n_layers; ++idx) {
        const int32_t il = layer_ids[idx];
        const LayerEntry& layer = ctx->layers[il];

        if (is_pass1_capture && il == ctx->tail_probe_capture_layer && ctx->tail_probe_save_fn != nullptr) {
            rc = ctx->tail_probe_save_fn(ctx->spine_api.spine_handle);
            if (rc != 0) return rc;
        }

        if (custom_aux_slots != nullptr && custom_aux_slots[il] >= 0) {
            rc = ctx->spine_api.record_aux_hidden_slot(ctx->spine_api.spine_handle, custom_aux_slots[il]);
            if (rc != 0) return rc;
        }

        if (ctx->spec_prefetch != 0 && il >= 1 && ctx->moe_api.prefetch_hint != nullptr &&
            !ctx->prev_layer_exps[il].empty()) {
            (void)ctx->moe_api.prefetch_hint(
                ctx->moe_handles[0],
                il,
                ctx->prev_layer_exps[il].data(),
                static_cast<int32_t>(ctx->prev_layer_exps[il].size()),
                nullptr,
                0,
                kTp8LoopPrefetchSq2Fadvise);
        }

        // 2A) Attention (KDA / DSA)
        const double t_a0 = now_ms();
        if (layer.is_dsa != 0) {
            const int32_t is_exp = (il == export_dsa_layer) ? 1 : 0;
            if (tree_plan != nullptr) {
                rc = ctx->spine_api.dsa_layer_tree_step(ctx->spine_api.spine_handle, il, tree_plan, is_exp);
            } else {
                rc = ctx->spine_api.dsa_layer_step(ctx->spine_api.spine_handle, il, is_exp, anchor_token_id);
            }
        } else {
            if (tree_plan != nullptr) {
                rc = ctx->spine_api.kda_layer_tree_step(ctx->spine_api.spine_handle, il, tree_plan);
            } else {
                rc = ctx->spine_api.kda_layer_step(ctx->spine_api.spine_handle, il, save_snapshot);
            }
        }
        st.attn_ms += (now_ms() - t_a0);
        if (rc != 0) return rc;

        // 2B) Layer 0 Dense MLP または Layer 1..92 MoE
        if (il == 0) {
            const double t_d0 = now_ms();
            rc = ctx->spine_api.dense_mlp_step(ctx->spine_api.spine_handle, 0);
            st.dense_mlp_ms += (now_ms() - t_d0);
            if (rc != 0) return rc;
            continue;
        }

        // MoE Pre-Step (ピン留め `r_logits_buf` / `x_lat_buf` へ直接 D2H + 1/N Shared Expert 非同期起動)
        const double t_pre0 = now_ms();
        rc = ctx->spine_api.moe_pre_step(
            ctx->spine_api.spine_handle,
            il,
            pinned_r_logits,
            pinned_x_lat,
            /*launch_shared_async=*/1);
        st.moe_pre_ms += (now_ms() - t_pre0);
        if (rc != 0) return rc;

        // 投機検証ツリーかつ層スキップ指定時は Routed MoE FFN を丸ごと省略し、
        // Spine の `shared_experts` のみを加算 (`y_lat = 0` -> `rms_norm(0) = 0`)
        if (tree_plan != nullptr && ctx->spec_layer_skip_mask[il] != 0u) {
            const size_t y_bytes =
                static_cast<size_t>(n_tok) * static_cast<size_t>(kTp8LoopLatentDim) * sizeof(float);
            std::memset(pinned_y_lat, 0, y_bytes);
            const double t_post0 = now_ms();
            rc = ctx->spine_api.moe_post_step(
                ctx->spine_api.spine_handle,
                il,
                pinned_y_lat,
                /*add_cached_shared=*/1);
            st.moe_post_ms += (now_ms() - t_post0);
            if (rc != 0) return rc;
            continue;
        }

        // C++ ルータ + HotBitmap OR 合成 + オプション Neural Scout 観測 (< 5 us/layer)
        const double t_r0 = now_ms();
        const int32_t n_logit_elems = n_tok * n_exp;
        const bool fast_router = tp8_loop_fast_router_enabled();
        if (fast_router && n_tok < kOmpSigmoidMinTokensFast) {
            eval_sigmoid_array_avx2_f32(pinned_r_logits, ctx->r_probs_scratch, n_logit_elems);
        } else {
            const int32_t omp_sig_min_tok = fast_router ? kOmpSigmoidMinTokensFast : kOmpSigmoidMinTokens;
            const bool use_omp_sig = (n_tok >= omp_sig_min_tok);
            (void)use_omp_sig;
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if (use_omp_sig)
#endif
            for (int32_t i = 0; i < n_logit_elems; ++i) {
                ctx->r_probs_scratch[i] = eval_sigmoid_f32(pinned_r_logits[i]);
            }
        }

        const uint8_t* hot_ptr = nullptr;
        if (need_hot_bitmap) {
            std::memset(ctx->hot_bitmap_scratch, 0, static_cast<size_t>(n_exp));
            for (int32_t g = 0; g < ctx->n_moe_gpus; ++g) {
                rc = ctx->moe_api.get_layer_hot_bitmap(ctx->moe_handles[g], il, ctx->hot_bitmap_scratch);
                if (rc != 0) return rc;
            }
            hot_ptr = ctx->hot_bitmap_scratch;
        }

        KimiTp8LoopRouteConfig layer_rcfg_buf{};
        const KimiTp8LoopRouteConfig* eff_route_cfg = route_cfg;
        if (ctx->has_delta_route_range &&
            (il < ctx->delta_route_start_layer || il > ctx->delta_route_end_layer)) {
            layer_rcfg_buf = *route_cfg;
            layer_rcfg_buf.cache_bias = ctx->delta_outside_cache_bias;
            layer_rcfg_buf.max_cold_experts = ctx->delta_outside_max_cold;
            layer_rcfg_buf.allow_cold_cap = 1;
            if (ctx->delta_outside_k_active > 0) {
                layer_rcfg_buf.k_active = ctx->delta_outside_k_active;
            }
            eff_route_cfg = &layer_rcfg_buf;
        }
        const int32_t k_layer = eff_route_cfg->k_active;

        int32_t layer_hot_sel = 0;
        int32_t layer_cold_sel = 0;
        int32_t layer_uniq_sel = 0;
        rc = select_routed_experts_core(
            ctx->r_probs_scratch,
            layer.r_bias.data(),
            hot_ptr,
            n_tok,
            eff_route_cfg,
            ctx->sel_scratch,
            ctx->sel_eff_scratch,
            ctx->elig_scores_scratch,
            ctx->exp_ids_scratch,
            ctx->route_w_scratch,
            &layer_hot_sel,
            &layer_cold_sel,
            &layer_uniq_sel);
        if (rc != 0) return rc;

        // オプトイン投機枝エキスパート共有プール圧縮 (アンカー t=0 は厳密維持・枝 t>=1 のみ共有プールへ収束)
        if (tree_plan != nullptr && n_tok > 1 && ctx->spec_branch_pool_cap >= k_use) {
            const float* eff_ptr =
                (route_cfg->cache_bias > 0.0f && hot_ptr != nullptr) ? ctx->sel_eff_scratch : ctx->sel_scratch;
            compress_spec_branch_expert_pool(
                ctx->r_probs_scratch,
                eff_ptr,
                hot_ptr,
                n_tok,
                n_exp,
                k_use,
                ctx->spec_branch_pool_cap,
                ctx->exp_ids_scratch,
                ctx->route_w_scratch,
                &layer_hot_sel,
                &layer_cold_sel,
                &layer_uniq_sel);
        }

        if (scout_out != nullptr) {
            // `ctx->sel_scratch` は `select_routed_experts_core` が算出した無バイアス `r_probs + r_bias` を再利用
            scout_observe_layer_from_sel(
                scout_out,
                il,
                ctx->r_probs_scratch,
                ctx->sel_scratch,
                hot_ptr,
                n_tok,
                n_exp,
                k_use);
            // Phase 1 オートマトン先読み: 観測直後に上位冷候補を裏 CPU スレッドへ非ブロッキング投入 (1 us 未満)
            if (ctx->bg_preload_enabled != 0 && ctx->moe_api.warm_dram_sq2_layer != nullptr) {
                enqueue_layer_bg_preload_candidates(ctx, scout_out, il, layer, n_exp);
            }
        }
        // 層間 NeuralLink CSR 先読み: 層 `il` の GPU MoE 実行前に `L+1..L+3` 予測冷エキスパートを裏投入!
        if (run_nl_lookahead) {
            enqueue_neural_link_lookahead(ctx, il, n_tok, k_use, n_exp, /*sync_to_scout_bitmap=*/(scout_out != nullptr));
        }

        // v6.9 Pillar 2A: Trace Dumper (実機 x_lat_last FP16 + アクティブエキスパート集合)
        if (ctx->v69_trace_fp != nullptr && il >= 1 && il <= kV69LookaheadNumMoeLayers) {
            uint16_t act_u16[kV69TraceMaxActExps] = {};
            int32_t n_act = 0;
            // 最終トークン優先 + 全ユニーク収集 (最大 64)
            const int32_t last_t_off = (n_tok - 1) * k_use;
            for (int32_t k = 0; k < k_use && n_act < kV69TraceMaxActExps; ++k) {
                const int32_t e = ctx->exp_ids_scratch[last_t_off + k];
                if (e >= 0 && e < kTp8LoopNumExpertsTotal) {
                    act_u16[n_act++] = static_cast<uint16_t>(e);
                }
            }
            uint16_t x_f16[kTp8LoopLatentDim];
            const float* x_last = pinned_x_lat + static_cast<size_t>(n_tok - 1) * kTp8LoopLatentDim;
            for (int32_t d = 0; d < kTp8LoopLatentDim; ++d) {
                x_f16[d] = v69_f32_to_f16(x_last[d]);
            }
            const uint16_t hdr4[4] = {
                static_cast<uint16_t>(il),
                static_cast<uint16_t>(n_tok),
                static_cast<uint16_t>(n_act),
                0u,
            };
            (void)std::fwrite(&v69_cur_step_id, sizeof(uint32_t), 1, ctx->v69_trace_fp);
            (void)std::fwrite(hdr4, sizeof(uint16_t), 4, ctx->v69_trace_fp);
            (void)std::fwrite(act_u16, sizeof(uint16_t), kV69TraceMaxActExps, ctx->v69_trace_fp);
            (void)std::fwrite(x_f16, sizeof(uint16_t), kTp8LoopLatentDim, ctx->v69_trace_fp);
        }

        // v6.9 Pillar 2B: Model-Co-Located Rank-64 Lookahead & Automaton Wrap-Gap Scheduler
        if (ctx->v69_la_ready && il >= 1 && il <= kV69LookaheadNumMoeLayers && scout_out == nullptr && (tree_plan != nullptr || n_tok <= 16)) {
            const float* x_last = pinned_x_lat + static_cast<size_t>(n_tok - 1) * kTp8LoopLatentDim;
            if (il == kV69LookaheadNumMoeLayers && ctx->v69_la_wrap_k > 0) {
                // L92 -> 次ステップ L1 空白窓先読み (LM-head + DFlash2 20-40ms 窓を活用!)
                v69_run_lookahead_and_enqueue(ctx, il, 1, x_last, ctx->v69_la_wrap_k, true, &v69_step_pf_enq);
            } else if (ctx->v69_la_k > 0 && (il + ctx->v69_la_lead) <= kV69LookaheadNumMoeLayers &&
                       v69_step_pf_enq < ctx->v69_gap_step_cap &&
                       (ctx->v69_la_always || layer_cold_sel == 0)) {
                const int32_t rem = ctx->v69_gap_step_cap - v69_step_pf_enq;
                const int32_t k_bud = std::min<int32_t>(ctx->v69_la_k, rem);
                v69_run_lookahead_and_enqueue(ctx, il, il + ctx->v69_la_lead, x_last, k_bud, false, &v69_step_pf_enq);
            }
        }

        if (do_audit && il >= 1 && il < kTp8LoopNumLayersTotal) {
            audit_selected_hot_total += layer_hot_sel;
            audit_selected_cold_total += layer_cold_sel;
            // Anchor token (t=0): compare unbiased top-k vs actually selected top-k
            const int32_t k_rec = std::min<int32_t>(k_use, 8);
            if (il == 1 || il == 46 || il == 92) {
                int32_t* dst_s = (il == 1) ? audit_sample_l1 : ((il == 46) ? audit_sample_l46 : audit_sample_l92);
                for (int32_t kk = 0; kk < k_rec; ++kk) dst_s[kk] = ctx->exp_ids_scratch[kk];
            }
            // Find unbiased top-k on anchor token t=0 from ctx->sel_scratch (r_probs + r_bias)
            int32_t ub_ids[8] = {};
            pick_topk_row_f32(ctx->sel_scratch, n_exp, k_rec, ub_ids);
            for (int32_t kk = 0; kk < k_rec; ++kk) {
                const int32_t ue = ub_ids[kk];
                if (ue < 0 || ue >= n_exp) continue;
                const float prob = ctx->r_probs_scratch[ue];
                audit_unbiased_top8_mass += static_cast<double>(prob);
                bool kept = false;
                for (int32_t j = 0; j < k_rec; ++j) {
                    if (ctx->exp_ids_scratch[j] == ue) { kept = true; break; }
                }
                if (!kept && hot_ptr != nullptr && hot_ptr[ue] == 0u) {
                    ++audit_cold_blocked_cnt;
                    audit_cold_blocked_mass += static_cast<double>(prob);
                }
            }
        }
        if (is_pass1_capture && il >= 1 && il < kTp8LoopNumLayersTotal) {
            for (int32_t t = 0; t < n_tok; ++t) {
                pick_topk_row_f32(
                    ctx->sel_scratch + static_cast<size_t>(t) * static_cast<size_t>(n_exp),
                    n_exp,
                    kTp8LoopMaxActiveK,
                    ctx->last_pass1_top16[il][t]);
            }
        }
        st.total_unique_experts += layer_uniq_sel;
        st.total_hot_experts += layer_hot_sel;
        st.total_cold_experts += layer_cold_sel;

        if (ctx->spec_prefetch != 0) {
            auto& prev_vec = ctx->prev_layer_exps[il];
            prev_vec.assign(ctx->exp_ids_scratch, ctx->exp_ids_scratch + (n_tok * k_use));
            std::sort(prev_vec.begin(), prev_vec.end());
            prev_vec.erase(std::unique(prev_vec.begin(), prev_vec.end()), prev_vec.end());
        }
        st.router_ms += (now_ms() - t_r0);

        // MoE Forward: `T > 16` 自動 16-token サブバッチ分割 + `-2` 容量超過時の安全半減リトライ
        const double t_mf0 = now_ms();
        int32_t m_layer = (route_cfg->m_active_override >= 0)
                              ? route_cfg->m_active_override
                              : layer.default_m_active;
        if (ctx->has_override_layer_m && ctx->override_layer_m[il] >= 0) {
            m_layer = ctx->override_layer_m[il];
        }
        int32_t base_chunk = std::min<int32_t>(n_tok, kTp8LoopMaxMoeSubbatchTokens);
        for (int32_t tok_off = 0; tok_off < n_tok; ) {
            int32_t cur_n = std::min<int32_t>(base_chunk, n_tok - tok_off);
            for (;;) {
                const float* x_sub = pinned_x_lat + static_cast<size_t>(tok_off) * static_cast<size_t>(kTp8LoopLatentDim);
                const int32_t* e_sub = ctx->exp_ids_scratch + tok_off * k_layer;
                const float* w_sub = ctx->route_w_scratch + tok_off * k_layer;
                float* y_sub = pinned_y_lat + static_cast<size_t>(tok_off) * static_cast<size_t>(kTp8LoopLatentDim);

                rc = dispatch_moe_subbatch(
                    ctx,
                    il,
                    layer,
                    x_sub,
                    e_sub,
                    w_sub,
                    cur_n,
                    k_layer,
                    m_layer,
                    y_sub,
                    &st.moe_sq2_io_ms,
                    &st.moe_fine_io_ms,
                    &st.moe_gpu_compute_ms);
                if (rc == 0) {
                    st.moe_total_subbatch_calls += 1;
                    tok_off += cur_n;
                    break;
                }
                if (rc == kErrorCapacityOverflow && cur_n > 1) {
                    // `multi_gpu_forward` は `-2` 返却時に GPU 状態無変更を保証するため半減リトライが安全。
                    // 同一層の残りトークンも縮小済み `base_chunk` を継承し重複 `-2` リトライを回避する。
                    st.moe_subbatch_fallbacks += 1;
                    cur_n = std::max<int32_t>(1, cur_n / 2);
                    base_chunk = cur_n;
                    continue;
                }
                st.moe_fwd_ms += (now_ms() - t_mf0);
                return rc;
            }
        }
        if (ctx->moe_evict_pagecache != 0 && ctx->moe_api.evict_layer_pagecache != nullptr) {
            (void)ctx->moe_api.evict_layer_pagecache(ctx->moe_handles[0], il);
        }
        st.moe_fwd_ms += (now_ms() - t_mf0);

        // MoE Post-Step (ピン留め `y_lat_buf` をそのまま H2D、内部 1 回 RMSNorm + キャッシュ済み Shared 加算)
        const double t_post0 = now_ms();
        rc = ctx->spine_api.moe_post_step(
            ctx->spine_api.spine_handle,
            il,
            pinned_y_lat,
            /*add_cached_shared=*/1);
        st.moe_post_ms += (now_ms() - t_post0);
        if (rc != 0) return rc;
    }

    // 3) 出力最終正規化 (`run_lm_head != 0` のみ)
    if (run_lm_head != 0) {
        const double t_fin0 = now_ms();
        float* const pinned_h_normed = ctx->h_normed_buf.as_f32();
        const int32_t last_only_flag = (last_token_only != 0) ? 1 : 0;
        rc = ctx->spine_api.finalize_hidden(ctx->spine_api.spine_handle, pinned_h_normed, last_only_flag);
        if (rc != 0) {
            st.finalize_ms += (now_ms() - t_fin0);
            return rc;
        }
        const int32_t out_rows = (last_only_flag != 0) ? 1 : n_tok;
        if (out_h_normed_host != pinned_h_normed) {
            const size_t out_bytes =
                static_cast<size_t>(out_rows) * static_cast<size_t>(kTp8LoopHiddenDim) * sizeof(float);
            std::memcpy(out_h_normed_host, pinned_h_normed, out_bytes);
        }
        st.finalize_ms += (now_ms() - t_fin0);
    }

    st.total_ms = now_ms() - t_total0;
    if (do_audit) {
        const uint64_t sid = ctx->precision_audit_step++;
        const double drop_ratio = (audit_unbiased_top8_mass > 1e-9)
                                      ? (audit_cold_blocked_mass / audit_unbiased_top8_mass)
                                      : 0.0;
        std::fprintf(
            ctx->precision_audit_fp,
            "{\"step\":%llu,\"n_tok\":%d,\"is_tree\":%d,\"k_active\":%d,\"max_cold\":%d,\"cache_bias\":%.3f,\"m_override\":%d,"
            "\"sel_hot\":%d,\"sel_cold\":%d,\"anchor_cold_blocked\":%d,\"anchor_dropped_mass_ratio\":%.5f,\"step_ms\":%.2f,\"l1_top2\":[%d,%d],\"l46_top2\":[%d,%d],\"l92_top2\":[%d,%d]}\n",
            static_cast<unsigned long long>(sid),
            n_tok,
            (tree_plan != nullptr) ? 1 : 0,
            k_use,
            route_cfg->max_cold_experts,
            static_cast<double>(route_cfg->cache_bias),
            route_cfg->m_active_override,
            audit_selected_hot_total,
            audit_selected_cold_total,
            audit_cold_blocked_cnt,
            drop_ratio,
            st.total_ms,
            audit_sample_l1[0], audit_sample_l1[1],
            audit_sample_l46[0], audit_sample_l46[1],
            audit_sample_l92[0], audit_sample_l92[1]);
        std::fflush(ctx->precision_audit_fp);
    }
    ctx->v69_steps_tot += 1u;
    ctx->v69_sum_attn_ms += st.attn_ms;
    ctx->v69_sum_moe_pre_ms += st.moe_pre_ms;
    ctx->v69_sum_moe_post_ms += st.moe_post_ms;
    ctx->v69_sum_router_ms += st.router_ms;
    ctx->v69_sum_moe_fwd_ms += st.moe_fwd_ms;
    ctx->v69_sum_moe_io_ms += (st.moe_sq2_io_ms + st.moe_fine_io_ms);
    ctx->v69_sum_moe_gpu_ms += st.moe_gpu_compute_ms;
    ctx->v69_sum_total_ms += st.total_ms;
    if (stats_out != nullptr) {
        *stats_out = st;
    }
    return 0;
}


int32_t kimi_tp8_loop_set_tail_probe_capture_layer(
    void* handle,
    int32_t layer_idx,
    KimiTp8SaveProbeFn save_fn) {
    if (handle == nullptr) return -1;
    auto* ctx = static_cast<KimiTp8LoopContext*>(handle);
    if (layer_idx < 0 || layer_idx >= kTp8LoopNumLayersTotal || save_fn == nullptr) {
        ctx->tail_probe_capture_layer = -1;
        ctx->tail_probe_save_fn = nullptr;
        return 0;
    }
    ctx->tail_probe_capture_layer = layer_idx;
    ctx->tail_probe_save_fn = save_fn;
    return 0;
}

int32_t kimi_tp8_loop_prefetch_full_sq4_token(
    void* handle,
    int32_t tok_idx) {
    if (handle == nullptr) return -1;
    auto* ctx = static_cast<KimiTp8LoopContext*>(handle);
    if (tok_idx < 0 || tok_idx >= ctx->last_pass1_n_tok || tok_idx >= kTp8LoopMaxTreeNodes) {
        return 0;
    }
    constexpr size_t kFineHeaderBytes = 64u;
    constexpr size_t kFineExpertBytes = 3072u * 2688u;  // 8,257,536 B (kimi_v7_moe_runtime.cu と一致)
    int32_t prefetched_layers = 0;
    for (int32_t il = 1; il < kTp8LoopNumLayersTotal; ++il) {
        const LayerEntry& layer = ctx->layers[il];
        if (!layer.configured) continue;
        const int32_t* exps = ctx->last_pass1_top16[il][tok_idx];
        if (ctx->moe_api.prefetch_hint != nullptr && ctx->n_moe_gpus > 0 && ctx->moe_handles[0] != nullptr) {
            (void)ctx->moe_api.prefetch_hint(
                ctx->moe_handles[0], il, exps, kTp8LoopMaxActiveK, nullptr, 0, kTp8LoopPrefetchSq2Fadvise);
        }
        if (!layer.fine_path.empty()) {
            if (ctx->fine_fadvise_fds[il] < 0) {
                ctx->fine_fadvise_fds[il] = ::open(layer.fine_path.c_str(), O_RDONLY);
            }
            const int fd_fine = ctx->fine_fadvise_fds[il];
            if (fd_fine >= 0) {
                for (int32_t k = 0; k < kTp8LoopMaxActiveK; ++k) {
                    const int32_t e = exps[k];
                    if (e >= 0 && e < kTp8LoopNumExpertsTotal) {
                        const off_t off = static_cast<off_t>(kFineHeaderBytes + static_cast<size_t>(e) * kFineExpertBytes);
                        (void)::posix_fadvise(fd_fine, off, static_cast<off_t>(kFineExpertBytes), POSIX_FADV_WILLNEED);
                    }
                }
            }
        }
        ++prefetched_layers;
    }
    return prefetched_layers;
}

}  // extern "C"
