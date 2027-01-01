#pragma once
// ============================================================================
// sd_tieq_e8_lut.cuh
//
// Shared constants and deterministic codebook builders for faithful Original
// TIEQ v1 (`Q_L * blockdiag(H_64)` + exact DP `{4-bit Lloyd-Max, 2-bit
// Conway-Sloane E_8, 1-bit Sign-Preserving Floor}`, ZERO 512-element Trellis).
//
// Exact per-expert binary layout (`kTieqV1ExpBytes = 6,729,728 B`, exact
// multiple of 4,096 B = 1,643 pages, 96.27 GiB for 15,360 DS41 experts +
// 0.98 GiB INT8 Q_L = 97.25 GiB total = 1.534 bpp effective):
//   - W_gate payload: 2304 x 816 B = 1,880,064 B  (K_gu = 102 block-bits/80 blks = 1.275 bpp)
//   - W_up   payload: 2304 x 816 B = 1,880,064 B  (K_gu = 102 block-bits/80 blks = 1.275 bpp)
//   - W_gate scales:  2304 x  80 B =   184,320 B  (1 B log-uniform u8 per 64-elem block)
//   - W_up   scales:  2304 x  80 B =   184,320 B
//   - W_down payload: 5120 x 472 B = 2,416,640 B  (K_dn =  59 block-bits/36 blks = 1.639 bpp)
//   - W_down scales:  5120 x  36 B =   184,320 B
//   Total: 6,729,728 B/expert (zero padding bytes!).
// ============================================================================
#include <cmath>
#include <cstdint>
#include <vector>

namespace sd_tieq_v1 {

constexpr uint32_t kTieqV1MetaMagic   = 0x31565154u; // "TQV1"
constexpr int      kTieqV1BlockSize   = 64;          // Original TIEQ v1 block-64 H_64
constexpr int      kTieqV1GuBlocks    = 80;          // 5120 / 64
constexpr int      kTieqV1DnBlocks    = 36;          // 2304 / 64
constexpr int      kTieqV1GuBudgetK   = 102;         // 1.2750 bpp payload (8 * 102 = 816 B/row)
constexpr int      kTieqV1DnBudgetK   = 59;          // 1.6389 bpp payload (8 * 59  = 472 B/row)
constexpr size_t   kTieqV1GuRowBytes  = static_cast<size_t>(kTieqV1GuBudgetK) * 8u; // 816 B
constexpr size_t   kTieqV1DnRowBytes  = static_cast<size_t>(kTieqV1DnBudgetK) * 8u; // 472 B

constexpr size_t   kTieqV1GatePayOff  = 0u;
constexpr size_t   kTieqV1UpPayOff    = 2304u * kTieqV1GuRowBytes;                   // 1,880,064
constexpr size_t   kTieqV1GateScOff   = 2u * 2304u * kTieqV1GuRowBytes;             // 3,760,128
constexpr size_t   kTieqV1UpScOff     = kTieqV1GateScOff + 2304u * 80u;             // 3,944,448
constexpr size_t   kTieqV1DownPayOff  = kTieqV1UpScOff   + 2304u * 80u;             // 4,128,768
constexpr size_t   kTieqV1DownScOff   = kTieqV1DownPayOff + 5120u * kTieqV1DnRowBytes; // 6,545,408
constexpr size_t   kTieqV1ExpBytes    = kTieqV1DownScOff  + 5120u * 36u;            // 6,729,728 (1,643 x 4 KiB)

// Exact 16-level N(0,1) Lloyd-Max centroids (d(4) = 0.009497)
constexpr float kTieqV1Lm16Host[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f,
    -0.9423f, -0.6568f, -0.3880f, -0.1284f,
     0.1284f,  0.3880f,  0.6568f,  0.9423f,
     1.2562f,  1.6180f,  2.0690f,  2.7326f
};

// Log-uniform unsigned 8-bit scale: code 0 => 0.0f; code 1..255 => 2^(-18 + (code-1) * 22 / 254)
// Covers [3.81e-6 .. 16.0] with max 3.0% step error and 1-instruction constant-cache decode.
constexpr float kTieqV1ScaleLogMin  = -18.0f;
constexpr float kTieqV1ScaleLogSpan =  22.0f;

inline void build_u8_scale_table(float out_256[256]) {
    out_256[0] = 0.0f;
    for (int i = 1; i < 256; ++i) {
        const double exp2_val = static_cast<double>(kTieqV1ScaleLogMin) +
                                static_cast<double>(i - 1) * (static_cast<double>(kTieqV1ScaleLogSpan) / 254.0);
        out_256[i] = static_cast<float>(std::exp2(exp2_val));
    }
}

// Exact Conway-Sloane E_8 sphere ||q||^2 <= 10 codebook:
//   1 + 240 + 2,160 + 6,720 + 17,520 + 30,240 = 56,881 points (<= 65,536 -> uint16_t index).
// Each point q has 2*q_i in [-6..+6]; packed into 1 uint32_t as 8 biased-8 4-bit nibbles:
//   word = sum_{j=0..7} ((2*q_j + 8) << (4*j)).
// During runtime decode, multiply (nibble - 8) by pre-folded block scale (rms * g_best * 0.5f).
constexpr uint32_t kTieqV1E8Count = 56881u;

inline uint32_t pack_e8_2q_host(const int q2[8]) {
    uint32_t w = 0u;
    for (int j = 0; j < 8; ++j) {
        w |= (static_cast<uint32_t>(q2[j] + 8) & 0x0Fu) << (4 * j);
    }
    return w;
}

inline void build_e8_sphere10_lut(std::vector<uint32_t>& out_packed) {
    out_packed.clear();
    out_packed.reserve(kTieqV1E8Count);

    // 1) D_8: integers a_j in [-3..+3], sum(a_j) even, sum(a_j^2) <= 10  (2*q_j = 2*a_j)
    int a[8];
    auto rec_d8 = [&](auto&& self, int idx, int rem_sq, int parity) -> void {
        if (idx == 7) {
            for (int v = -3; v <= 3; ++v) {
                if (v * v <= rem_sq && (((parity + v) & 1) == 0)) {
                    a[7] = v;
                    int q2[8];
                    for (int j = 0; j < 8; ++j) q2[j] = a[j] * 2;
                    out_packed.push_back(pack_e8_2q_host(q2));
                }
            }
            return;
        }
        for (int v = -3; v <= 3; ++v) {
            const int sq = v * v;
            if (sq <= rem_sq) {
                a[idx] = v;
                self(self, idx + 1, rem_sq - sq, parity + v);
            }
        }
    };
    rec_d8(rec_d8, 0, 10, 0);

    // 2) D_8 + 1/2: odd integers b_j in {-5,-3,-1,1,3,5} (q_j = b_j/2),
    //    sum((b_j - 1)/2) even <=> sum(b_j) % 4 == 0, sum(b_j^2) <= 40
    constexpr int kOdd[6] = {-5, -3, -1, 1, 3, 5};
    int b[8];
    auto rec_h8 = [&](auto&& self, int idx, int rem_sq, int sum_b) -> void {
        if (idx == 7) {
            for (int oi = 0; oi < 6; ++oi) {
                const int v = kOdd[oi];
                if (v * v <= rem_sq && (((sum_b + v) & 3) == 0)) {
                    b[7] = v;
                    out_packed.push_back(pack_e8_2q_host(b));
                }
            }
            return;
        }
        for (int oi = 0; oi < 6; ++oi) {
            const int v = kOdd[oi];
            const int sq = v * v;
            // Remaining (7 - idx) coords each contribute at least 1 to sum(b_j^2)
            if (sq + (7 - idx) <= rem_sq) {
                b[idx] = v;
                self(self, idx + 1, rem_sq - sq, sum_b + v);
            }
        }
    };
    rec_h8(rec_h8, 0, 40, 0);
}

struct TieqV1MetaHeader {
    uint32_t magic;
    uint32_t version;
    int32_t  n_layers;
    int32_t  n_experts;
    int32_t  n_embd;
    int32_t  n_ff;
    int32_t  k_gu;
    int32_t  k_dn;
};

}  // namespace sd_tieq_v1
