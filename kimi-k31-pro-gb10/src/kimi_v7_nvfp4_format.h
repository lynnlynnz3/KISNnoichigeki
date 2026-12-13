#pragma once
// ============================================================================
// KISNnoichigeki V7 — NVFP4 6,048 B/Neuron Pack Format, Exact SiTU-GLU Math,
// Deterministic CPU Reference, and Host Slot-Cache Index (`KISNV7N4`)
// ============================================================================
// 責務 (Responsibility):
//   - Kimi-K3.1-Pro (2.78T) の 6,048 B/neuron NVFP4 パック (`KISNV7N4`, v1) の
//     バイナリレイアウト定義・検証付きパーサ・オフセット計算を提供する。
//   - OCP FP4 E2M1 / OCP FP8 E4M3fn 復号と厳密 SiTU-GLU (`beta1=4.0, beta2=25.0`) を
//     CUDA デバイス (`nvcc`) と純粋ホスト C++17 (`clang++`/`g++`) の双方で共有する。
//   - 本番 `kimi_v7_moe_runtime.cu` が VRAM ニューロン単位キャッシュの割当に用いる
//     `Nvfp4SlotCacheIndex`（バッチ使用中ピン留め保護付き LRU）と、単体検証用の
//     決定的 CPU 参照フォワード `forward_nvfp4_units_cpu_ref()` を提供する。
//
// 所有権・同期・失敗条件 (Ownership / Sync / Failure Invariants):
//   - 本ヘッダのパーサは `kimi_v7::SharedReadOnlyFdCache` 経由の read-only FD に対し
//     `pread(2)` のみを使用するためスレッド安全・オフセット非依存。
//   - `Nvfp4SlotCacheIndex` は単一 `KimiV7MoeRuntime` が所有し、1 回のバッチ処理中に
//     `begin_batch()` -> 複数回 `lookup_or_allocate_pinned()` の順で使う。
//     `pin_epoch_ == cur_epoch_` のスロットは絶対に LRU 追い出し対象にならないため、
//     同一バッチ内のユニークユニット数が `capacity` 以下であればスロット衝突は起きない。
//   - ヘッダマジック・バージョン・次元・ファイル長が 1 項目でも不整合なら `false` を返し
//     不完全メタデータを出力しない。
//
// ここでは扱わないこと (Out of Scope):
//   - CUDA カーネル起動・VRAM 確保 (`kimi_v7_moe_runtime.cu` が担当)。
//   - safetensors からのリパック変換 (`kimi_v7_nvfp4_repack_and_analyze.py` が担当)。
// ============================================================================

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef __CUDACC__
#define KIMI_V7_HD __host__ __device__
#else
#define KIMI_V7_HD
#endif

namespace kimi_v7 {

// ---- Kimi-K3.1-Pro NVFP4 パック定数（単位付き） ----
constexpr char     kNvfp4PackMagic[8]         = {'K', 'I', 'S', 'N', 'V', '7', 'N', '4'};
constexpr uint32_t kNvfp4ExpectedVersion      = 1u;
constexpr int32_t  kNvfp4LatentDim            = 3584;
constexpr int32_t  kNvfp4FfnNeurons           = 3072;
constexpr int32_t  kNvfp4BlockSizeElems       = 16;
constexpr int32_t  kNvfp4NibblesPerVecBytes   = kNvfp4LatentDim / 2;                    // 1,792 B
constexpr int32_t  kNvfp4ScalesPerVecBytes    = kNvfp4LatentDim / kNvfp4BlockSizeElems; //   224 B
constexpr int32_t  kNvfp4VecRecordBytes       = kNvfp4NibblesPerVecBytes + kNvfp4ScalesPerVecBytes; // 2,016 B
constexpr size_t   kNvfp4NeuronRecordBytes    = static_cast<size_t>(3 * kNvfp4VecRecordBytes);      // 6,048 B

// 1 ニューロンレコード (6,048 B) 内の固定バイトオフセット
constexpr size_t   kNvfp4OffW1NibBytes        = 0u;
constexpr size_t   kNvfp4OffW1ScBytes         = 1792u;
constexpr size_t   kNvfp4OffW3NibBytes        = 2016u;
constexpr size_t   kNvfp4OffW3ScBytes         = 3808u;
constexpr size_t   kNvfp4OffW2NibBytes        = 4032u;
constexpr size_t   kNvfp4OffW2ScBytes         = 5824u;

// Kimi-K3.1-Pro 厳密 SiTU-GLU 定数 (beta1 = 4.0, beta2 = 25.0)
constexpr float    kNvfp4SituBetaGate         = 4.0f;
constexpr float    kNvfp4SituInvBetaGate      = 1.0f / kNvfp4SituBetaGate;
constexpr float    kNvfp4SituBetaUp           = 25.0f;
constexpr float    kNvfp4SituInvBetaUp        = 1.0f / kNvfp4SituBetaUp;
constexpr float    kNvfp4SigmoidClampAbs      = 40.0f;

// 決定的 W_down 分割数 (GPU / CPU 参照の加算順を一致させる定数)
constexpr int32_t  kNvfp4WdownTileDims        = 128;
constexpr int32_t  kNvfp4WdownNumTiles        = kNvfp4LatentDim / kNvfp4WdownTileDims;  // 28
constexpr int32_t  kNvfp4WdownExpertSplits    = 8;

// 既定 / 上限 VRAM NVFP4 ユニットキャッシュ容量 (ユニット数)
constexpr int32_t  kNvfp4DefaultCacheUnits    = 16384; // ~94.5 MiB VRAM (遅延確保)
constexpr int32_t  kNvfp4MinCacheUnits        = 1024;  // ~5.9 MiB VRAM
constexpr int32_t  kNvfp4MaxCacheUnits        = 65536; // ~378.0 MiB VRAM
constexpr size_t   kNvfp4CoalesceMaxGapUnits  = 8u;    // 同一エキスパート内 <= 8 ユニット (48 KiB) 結合
constexpr size_t   kNvfp4CoalesceMaxSpanUnits = 64u;   // 1 pread 最大 64 ユニット (378 KiB)

#pragma pack(push, 1)
struct Nvfp4PackHeader {
    char     magic[8];
    uint32_t version;
    uint32_t layer_idx;
    uint32_t n_experts;
    uint32_t n_ff;
    uint32_t d_latent;
    uint32_t block_size;
    uint32_t record_bytes;
    uint8_t  reserved[28];
};
#pragma pack(pop)

static_assert(sizeof(Nvfp4PackHeader) == 64u, "Nvfp4PackHeader must be exactly 64 bytes");

struct Nvfp4PackMeta {
    uint32_t pack_id = 0u;
    uint32_t layer_idx = 0u;
    uint32_t n_experts = 0u;
    uint32_t n_ff = 0u;
    uint32_t d_latent = 0u;
    uint32_t block_size = 0u;
    uint32_t record_bytes = 0u;
    size_t   data_offset_bytes = 0u;
    size_t   expected_file_min_bytes = 0u;
    // 各エキスパートの第 2 段テンソルスケール [n_experts * 3]: (w1_s2, w3_s2, w2_s2)
    std::vector<float> scales2;
};

// OCP FP8 E4M3fn 復号 (0x7F / 0xFF は NaN として 0.0f に安全クランプ)
KIMI_V7_HD static inline float decode_nvfp4_fp8_e4m3fn(uint8_t b) {
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const int exp = (b >> 3) & 0x0F;
    const int mant = b & 0x07;
    if (exp == 0) {
        return sign * (static_cast<float>(mant) * 0.125f) * 0.015625f;
    }
    if (exp == 15 && mant == 7) {
        return 0.0f;
    }
    const float significand = 1.0f + static_cast<float>(mant) * 0.125f;
    return sign * ldexpf(significand, exp - 7);
}

// OCP FP4 E2M1 復号 (4-bit ニブル -> IEEE-754 FP32)
KIMI_V7_HD static inline float decode_nvfp4_e2m1(int nib) {
    const int idx = nib & 0x0F;
    const int mag = idx & 7;
    const float mag_v = (mag == 0) ? 0.0f
                      : (mag == 1) ? 0.5f
                      : (mag == 2) ? 1.0f
                      : (mag == 3) ? 1.5f
                      : (mag == 4) ? 2.0f
                      : (mag == 5) ? 3.0f
                      : (mag == 6) ? 4.0f
                                   : 6.0f;
    return (idx & 8) ? -mag_v : mag_v;
}

// 厳密 SiTU-GLU (`beta1=4.0, beta2=25.0`): Kimi-K3.1-Pro MoE 活性化関数
KIMI_V7_HD static inline float eval_nvfp4_situ_glu(float g, float u) {
    const float g_clamped = (g < -kNvfp4SigmoidClampAbs) ? -kNvfp4SigmoidClampAbs
                          : ((g > kNvfp4SigmoidClampAbs) ? kNvfp4SigmoidClampAbs : g);
    const float sig_g = 1.0f / (1.0f + expf(-g_clamped));
    const float g_act = (kNvfp4SituBetaGate * tanhf(g * kNvfp4SituInvBetaGate)) * sig_g;
    const float u_act = kNvfp4SituBetaUp * tanhf(u * kNvfp4SituInvBetaUp);
    return g_act * u_act;
}

static inline bool pread_exact_bytes(int fd, void* dst, size_t n_bytes, off_t offset_bytes) {
    auto* p = static_cast<uint8_t*>(dst);
    size_t got = 0u;
    while (got < n_bytes) {
        const ssize_t r = ::pread(fd, p + got, n_bytes - got, offset_bytes + static_cast<off_t>(got));
        if (r <= 0) {
            return false;
        }
        got += static_cast<size_t>(r);
    }
    return true;
}

// `KISNV7N4` ヘッダ + `scales2` を検証付きで読み込む (失敗時は out_meta を変更しない)。
static inline bool parse_nvfp4_pack_meta(int fd, uint32_t assigned_pack_id, Nvfp4PackMeta* out_meta) {
    if (fd < 0 || !out_meta) {
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(Nvfp4PackHeader))) {
        return false;
    }

    Nvfp4PackHeader hdr{};
    if (!pread_exact_bytes(fd, &hdr, sizeof(hdr), 0)) {
        return false;
    }
    if (std::memcmp(hdr.magic, kNvfp4PackMagic, sizeof(kNvfp4PackMagic)) != 0 ||
        hdr.version != kNvfp4ExpectedVersion ||
        hdr.n_experts == 0u ||
        hdr.n_ff == 0u ||
        hdr.n_ff > static_cast<uint32_t>(kNvfp4FfnNeurons) ||
        hdr.d_latent != static_cast<uint32_t>(kNvfp4LatentDim) ||
        hdr.block_size != static_cast<uint32_t>(kNvfp4BlockSizeElems) ||
        hdr.record_bytes != static_cast<uint32_t>(kNvfp4NeuronRecordBytes)) {
        return false;
    }

    const size_t scales2_bytes = static_cast<size_t>(hdr.n_experts) * 3u * sizeof(float);
    const size_t perm_bytes = static_cast<size_t>(hdr.n_experts) * static_cast<size_t>(hdr.n_ff) * sizeof(uint16_t);
    const size_t data_off = sizeof(Nvfp4PackHeader) + scales2_bytes + perm_bytes;
    const size_t payload_bytes =
        static_cast<size_t>(hdr.n_experts) * static_cast<size_t>(hdr.n_ff) * kNvfp4NeuronRecordBytes;
    const size_t min_file_bytes = data_off + payload_bytes;
    if (static_cast<uint64_t>(st.st_size) < static_cast<uint64_t>(min_file_bytes)) {
        return false;
    }

    std::vector<float> scales2(static_cast<size_t>(hdr.n_experts) * 3u, 0.0f);
    if (!pread_exact_bytes(fd, scales2.data(), scales2_bytes, static_cast<off_t>(sizeof(Nvfp4PackHeader)))) {
        return false;
    }

    Nvfp4PackMeta parsed{};
    parsed.pack_id = assigned_pack_id;
    parsed.layer_idx = hdr.layer_idx;
    parsed.n_experts = hdr.n_experts;
    parsed.n_ff = hdr.n_ff;
    parsed.d_latent = hdr.d_latent;
    parsed.block_size = hdr.block_size;
    parsed.record_bytes = hdr.record_bytes;
    parsed.data_offset_bytes = data_off;
    parsed.expected_file_min_bytes = min_file_bytes;
    parsed.scales2 = std::move(scales2);
    *out_meta = std::move(parsed);
    return true;
}

static inline bool compute_nvfp4_neuron_file_offset(
    const Nvfp4PackMeta& meta,
    int32_t expert_id,
    int32_t neuron_id,
    off_t* out_offset_bytes) {
    if (!out_offset_bytes || expert_id < 0 || neuron_id < 0 ||
        static_cast<uint32_t>(expert_id) >= meta.n_experts ||
        static_cast<uint32_t>(neuron_id) >= meta.n_ff) {
        return false;
    }
    const size_t unit_linear =
        static_cast<size_t>(expert_id) * static_cast<size_t>(meta.n_ff) + static_cast<size_t>(neuron_id);
    *out_offset_bytes = static_cast<off_t>(meta.data_offset_bytes + unit_linear * kNvfp4NeuronRecordBytes);
    return true;
}

static inline uint64_t make_nvfp4_unit_cache_key(uint32_t pack_id, int32_t expert_id, int32_t neuron_id) {
    return (static_cast<uint64_t>(pack_id) << 32) |
           (static_cast<uint64_t>(static_cast<uint32_t>(expert_id) & 0xFFFFu) << 16) |
           static_cast<uint64_t>(static_cast<uint32_t>(neuron_id) & 0xFFFFu);
}

// ============================================================================
// VRAM ニューロン単位キャッシュ用 ホスト側 LRU スロット管理器
//   - 固定長配列ベース双方向リスト (malloc/free 断片化ゼロ、O(1) ヒット/退去)。
//   - 各バッチ先頭で `begin_batch()` を呼び、同バッチ内で参照されるスロットには
//     `pin_epoch == cur_epoch` を付与することで、バッチ途中で使用中スロットが
//     追い出されるデータ破壊を完全に防止する。
// ============================================================================
class Nvfp4SlotCacheIndex {
public:
    static constexpr int32_t kInvalidSlot = -1;

    explicit Nvfp4SlotCacheIndex(int32_t capacity = 0) {
        reset_capacity(capacity);
    }

    void reset_capacity(int32_t capacity) {
        capacity_ = std::max<int32_t>(0, capacity);
        key_to_slot_.clear();
        key_to_slot_.reserve(static_cast<size_t>(capacity_) * 2u + 16u);
        nodes_.assign(static_cast<size_t>(capacity_), Node{});
        for (int32_t i = 0; i < capacity_; ++i) {
            nodes_[static_cast<size_t>(i)].slot_id = i;
        }
        head_ = kInvalidSlot;
        tail_ = kInvalidSlot;
        used_count_ = 0;
        cur_epoch_ = 1u;
    }

    void clear() {
        reset_capacity(capacity_);
    }

    // 新バッチ開始時にエポックを進め、前バッチのピン留めを O(1) で解除する。
    void begin_batch() {
        ++cur_epoch_;
        if (cur_epoch_ == 0u) {
            for (auto& nd : nodes_) {
                nd.pin_epoch = 0u;
            }
            cur_epoch_ = 1u;
        }
    }

    // キーを検索し、ヒットなら MRU 移動 + 現バッチピン留めして `*out_is_hit = true`。
    // ミスなら空きスロットまたは未ピン留め LRU スロットを割り当て `*out_is_hit = false`。
    // 全スロットが現バッチでピン留め満杯の場合は kInvalidSlot (-1) を返す。
    int32_t lookup_or_allocate_pinned(uint64_t key, bool* out_is_hit) {
        if (out_is_hit) *out_is_hit = false;
        if (capacity_ <= 0) return kInvalidSlot;

        const auto it = key_to_slot_.find(key);
        if (it != key_to_slot_.end()) {
            const int32_t slot = it->second;
            nodes_[static_cast<size_t>(slot)].pin_epoch = cur_epoch_;
            move_to_front(slot);
            if (out_is_hit) *out_is_hit = true;
            return slot;
        }

        int32_t victim = kInvalidSlot;
        if (used_count_ < capacity_) {
            victim = used_count_;
            ++used_count_;
            attach_to_front(victim);
        } else {
            // LRU 末尾から未ピン留めスロットを探索 (通常 1 ステップで発見)
            int32_t cur = tail_;
            while (cur != kInvalidSlot) {
                if (nodes_[static_cast<size_t>(cur)].pin_epoch != cur_epoch_) {
                    victim = cur;
                    break;
                }
                cur = nodes_[static_cast<size_t>(cur)].prev;
            }
            if (victim == kInvalidSlot) {
                return kInvalidSlot;  // 容量超過 (全スロットが現バッチ使用中)
            }
            if (nodes_[static_cast<size_t>(victim)].occupied) {
                key_to_slot_.erase(nodes_[static_cast<size_t>(victim)].key);
            }
            move_to_front(victim);
        }

        Node& nd = nodes_[static_cast<size_t>(victim)];
        nd.key = key;
        nd.occupied = true;
        nd.pin_epoch = cur_epoch_;
        key_to_slot_.emplace(key, victim);
        return victim;
    }

    int32_t capacity() const { return capacity_; }
    int32_t size() const { return static_cast<int32_t>(key_to_slot_.size()); }

private:
    struct Node {
        int32_t  slot_id = kInvalidSlot;
        int32_t  prev = kInvalidSlot;
        int32_t  next = kInvalidSlot;
        uint64_t key = 0u;
        uint64_t pin_epoch = 0u;
        bool     occupied = false;
    };

    void attach_to_front(int32_t slot) {
        Node& nd = nodes_[static_cast<size_t>(slot)];
        nd.prev = kInvalidSlot;
        nd.next = head_;
        if (head_ != kInvalidSlot) {
            nodes_[static_cast<size_t>(head_)].prev = slot;
        } else {
            tail_ = slot;
        }
        head_ = slot;
    }

    void detach(int32_t slot) {
        Node& nd = nodes_[static_cast<size_t>(slot)];
        if (nd.prev != kInvalidSlot) {
            nodes_[static_cast<size_t>(nd.prev)].next = nd.next;
        } else {
            head_ = nd.next;
        }
        if (nd.next != kInvalidSlot) {
            nodes_[static_cast<size_t>(nd.next)].prev = nd.prev;
        } else {
            tail_ = nd.prev;
        }
        nd.prev = kInvalidSlot;
        nd.next = kInvalidSlot;
    }

    void move_to_front(int32_t slot) {
        if (slot == head_) return;
        detach(slot);
        attach_to_front(slot);
    }

    int32_t capacity_ = 0;
    int32_t head_ = kInvalidSlot;
    int32_t tail_ = kInvalidSlot;
    int32_t used_count_ = 0;
    uint64_t cur_epoch_ = 1u;
    std::vector<Node> nodes_;
    std::unordered_map<uint64_t, int32_t> key_to_slot_;
};

// ============================================================================
// 決定的 CPU 参照実装 (GPU カーネルと同一の split 固定順リダクションで T=1 vs T=K 完全一致)
//   - `unit_records`: [n_slots_cap, 6048] の連続レコードバッファ
//   - `slot_unit_idx`: [n_tokens, k_active, m_active] -> unit_records 内インデックス (<0 はスキップ)
//   - `exp_ids`: [n_tokens, k_active] (<0 はマルチ GPU 非担当スロットとしてスキップ)
//   - `route_w`: [n_tokens, k_active]
//   - `scales2`: [n_experts, 3] (w1_s2, w3_s2, w2_s2)
// ============================================================================
static inline void forward_nvfp4_units_cpu_ref(
    const uint8_t* unit_records,
    const int32_t* slot_unit_idx,
    const float* scales2,
    const float* x_in,
    const int32_t* exp_ids,
    const float* route_w,
    float* y_out,
    int32_t n_tokens,
    int32_t k_active,
    int32_t m_active) {
    float fp8_lut[256];
    for (int i = 0; i < 256; ++i) {
        fp8_lut[i] = decode_nvfp4_fp8_e4m3fn(static_cast<uint8_t>(i));
    }

    const size_t total_act = static_cast<size_t>(n_tokens) * static_cast<size_t>(k_active) * static_cast<size_t>(m_active);
    std::vector<float> acts(total_act, 0.0f);

    // Stage 1: Gate + Up -> exact SiTU-GLU(beta1=4.0, beta2=25.0)
    for (int32_t tok = 0; tok < n_tokens; ++tok) {
        const float* x_tok = x_in + static_cast<size_t>(tok) * kNvfp4LatentDim;
        for (int32_t slot = 0; slot < k_active; ++slot) {
            const int32_t pair_idx = tok * k_active + slot;
            const int32_t e = exp_ids[pair_idx];
            if (e < 0) continue;
            const float s2_w1 = scales2[static_cast<size_t>(e) * 3u + 0u];
            const float s2_w3 = scales2[static_cast<size_t>(e) * 3u + 1u];
            for (int32_t m = 0; m < m_active; ++m) {
                const size_t flat_m = static_cast<size_t>(pair_idx) * static_cast<size_t>(m_active) + static_cast<size_t>(m);
                const int32_t uid = slot_unit_idx[flat_m];
                if (uid < 0) continue;
                const uint8_t* rec = unit_records + static_cast<size_t>(uid) * kNvfp4NeuronRecordBytes;
                const uint8_t* w1_nib = rec + kNvfp4OffW1NibBytes;
                const uint8_t* w1_sc  = rec + kNvfp4OffW1ScBytes;
                const uint8_t* w3_nib = rec + kNvfp4OffW3NibBytes;
                const uint8_t* w3_sc  = rec + kNvfp4OffW3ScBytes;

                float sum_g = 0.0f;
                float sum_u = 0.0f;
                for (int32_t blk = 0; blk < kNvfp4ScalesPerVecBytes; ++blk) {
                    const float sc1 = fp8_lut[w1_sc[blk]];
                    const float sc3 = fp8_lut[w3_sc[blk]];
                    float dot1 = 0.0f;
                    float dot3 = 0.0f;
                    const int32_t base = blk * kNvfp4BlockSizeElems;
                    for (int32_t j = 0; j < 8; ++j) {
                        const uint8_t b1 = w1_nib[blk * 8 + j];
                        const uint8_t b3 = w3_nib[blk * 8 + j];
                        const float x0 = x_tok[base + 2 * j];
                        const float x1 = x_tok[base + 2 * j + 1];
                        dot1 = std::fma(decode_nvfp4_e2m1(b1 & 0x0F), x0, dot1);
                        dot1 = std::fma(decode_nvfp4_e2m1(b1 >> 4), x1, dot1);
                        dot3 = std::fma(decode_nvfp4_e2m1(b3 & 0x0F), x0, dot3);
                        dot3 = std::fma(decode_nvfp4_e2m1(b3 >> 4), x1, dot3);
                    }
                    sum_g = std::fma(dot1, sc1, sum_g);
                    sum_u = std::fma(dot3, sc3, sum_u);
                }
                acts[flat_m] = eval_nvfp4_situ_glu(sum_g * s2_w1, sum_u * s2_w3);
            }
        }
    }

    // Stage 2 + Stage 3: 固定 kNvfp4WdownExpertSplits 分割 -> split=0..7 固定順加算 (FP32 atomicAdd ゼロ)
    const int32_t slots_per_split = (k_active + kNvfp4WdownExpertSplits - 1) / kNvfp4WdownExpertSplits;
    std::vector<float> y_splits(
        static_cast<size_t>(n_tokens) * kNvfp4WdownExpertSplits * kNvfp4LatentDim, 0.0f);

    for (int32_t tok = 0; tok < n_tokens; ++tok) {
        for (int32_t split_id = 0; split_id < kNvfp4WdownExpertSplits; ++split_id) {
            const int32_t s_beg = split_id * slots_per_split;
            const int32_t s_end = std::min(k_active, s_beg + slots_per_split);
            float* dst_split =
                y_splits.data() + (static_cast<size_t>(tok) * kNvfp4WdownExpertSplits + static_cast<size_t>(split_id)) * kNvfp4LatentDim;
            for (int32_t slot = s_beg; slot < s_end; ++slot) {
                const int32_t pair_idx = tok * k_active + slot;
                const int32_t e = exp_ids[pair_idx];
                if (e < 0) continue;
                const float coeff = route_w[pair_idx] * scales2[static_cast<size_t>(e) * 3u + 2u];
                const size_t pair_m_base = static_cast<size_t>(pair_idx) * static_cast<size_t>(m_active);
                for (int32_t d = 0; d < kNvfp4LatentDim; ++d) {
                    const int32_t nib_byte_off = d >> 1;
                    const int32_t nib_shift = (d & 1) << 2;
                    const int32_t blk_idx = d >> 4;
                    float exp_acc = 0.0f;
                    for (int32_t m = 0; m < m_active; ++m) {
                        const int32_t uid = slot_unit_idx[pair_m_base + static_cast<size_t>(m)];
                        if (uid < 0) continue;
                        const uint8_t* rec = unit_records + static_cast<size_t>(uid) * kNvfp4NeuronRecordBytes;
                        const int nib = (rec[kNvfp4OffW2NibBytes + static_cast<size_t>(nib_byte_off)] >> nib_shift) & 0x0F;
                        const float sc = fp8_lut[rec[kNvfp4OffW2ScBytes + static_cast<size_t>(blk_idx)]];
                        exp_acc = std::fma(acts[pair_m_base + static_cast<size_t>(m)] * sc, decode_nvfp4_e2m1(nib), exp_acc);
                    }
                    dst_split[d] = std::fma(exp_acc, coeff, dst_split[d]);
                }
            }
        }
        float* y_tok = y_out + static_cast<size_t>(tok) * kNvfp4LatentDim;
        for (int32_t d = 0; d < kNvfp4LatentDim; ++d) {
            float sum = 0.0f;
            const size_t base = static_cast<size_t>(tok) * kNvfp4WdownExpertSplits * kNvfp4LatentDim + static_cast<size_t>(d);
            for (int32_t s = 0; s < kNvfp4WdownExpertSplits; ++s) {
                sum += y_splits[base + static_cast<size_t>(s) * kNvfp4LatentDim];
            }
            y_tok[d] = sum;
        }
    }
}

}  // namespace kimi_v7
