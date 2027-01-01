#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Build all 7 Kimi-K3.1-Pro V9.2 CUDA/C++17 libraries cleanly + run Gate-0 AVX2 bit-exact test.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build}"
HOST_CXX="${HOST_CXX:-$(command -v g++-13 || command -v g++-12 || command -v g++)}"
HOST_SIMD="${HOST_SIMD:--mavx2 -mfma -mf16c}"

cd "${ROOT_DIR}"
make -j"$(nproc 2>/dev/null || echo 8)" BUILD_DIR="${BUILD_DIR}" HOST_CXX="${HOST_CXX}" HOST_SIMD="${HOST_SIMD}" all

# Gate-0: Exhaustive 65,536-pair AVX2 vpshufb vs scalar LUT bit-exact verification
if [[ "${HOST_SIMD}" == *"-mavx2"* ]]; then
  TMP_CPP="$(mktemp --suffix=.cpp)"
  TMP_BIN="${TMP_CPP%.cpp}"
  trap 'rm -f "${TMP_CPP}" "${TMP_BIN}"' EXIT
  cat > "${TMP_CPP}" << 'CPP'
#include <immintrin.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

int main() {
    uint16_t sq2_lut[256], fine_lut[256];
    for (uint32_t v = 0u; v < 256u; ++v) {
        uint16_t e0 = (v >> 0) & 3u, e1 = (v >> 2) & 3u, e2 = (v >> 4) & 3u, e3 = (v >> 6) & 3u;
        fine_lut[v] = static_cast<uint16_t>((e0 << 0) | (e1 << 4) | (e2 << 8) | (e3 << 12));
        sq2_lut[v]  = static_cast<uint16_t>(fine_lut[v] << 2);
    }
    constexpr size_t N = 65536;
    std::vector<uint8_t> s(N), f(N), out_ref(N * 2), out_avx(N * 2);
    for (size_t i = 0; i < N; ++i) { s[i] = static_cast<uint8_t>(i & 255); f[i] = static_cast<uint8_t>(i >> 8); }
    auto run_scalar = [&]() {
        auto* d = reinterpret_cast<uint16_t*>(out_ref.data());
        for (size_t i = 0; i < N; ++i) d[i] = static_cast<uint16_t>(sq2_lut[s[i]] | fine_lut[f[i]]);
    };
    auto run_avx2 = [&]() {
        const __m256i lf = _mm256_setr_epi8(
            0x00,0x01,0x02,0x03,0x10,0x11,0x12,0x13,0x20,0x21,0x22,0x23,0x30,0x31,0x32,0x33,
            0x00,0x01,0x02,0x03,0x10,0x11,0x12,0x13,0x20,0x21,0x22,0x23,0x30,0x31,0x32,0x33);
        const __m256i ls = _mm256_slli_epi16(lf, 2);
        const __m256i ml = _mm256_set1_epi8(0x0F);
        for (size_t i = 0; i < N; i += 32) {
            const __m256i sv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s.data() + i));
            const __m256i fv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(f.data() + i));
            const __m256i olo = _mm256_or_si256(_mm256_shuffle_epi8(ls, _mm256_and_si256(sv, ml)),
                                                _mm256_shuffle_epi8(lf, _mm256_and_si256(fv, ml)));
            const __m256i ohi = _mm256_or_si256(_mm256_shuffle_epi8(ls, _mm256_and_si256(_mm256_srli_epi16(sv, 4), ml)),
                                                _mm256_shuffle_epi8(lf, _mm256_and_si256(_mm256_srli_epi16(fv, 4), ml)));
            const __m256i ll = _mm256_unpacklo_epi8(olo, ohi);
            const __m256i hl = _mm256_unpackhi_epi8(olo, ohi);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_avx.data() + i * 2),      _mm256_permute2x128_si256(ll, hl, 0x20));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_avx.data() + i * 2 + 32), _mm256_permute2x128_si256(ll, hl, 0x31));
        }
    };
    run_scalar(); run_avx2();
    int diffs = 0;
    for (size_t i = 0; i < N * 2; ++i) if (out_ref[i] != out_avx[i]) ++diffs;
    if (diffs != 0) { std::fprintf(stderr, "GATE0 FAIL diffs=%d\n", diffs); return 1; }
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 1000; ++r) run_scalar();
    double ms_sc = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    auto t1 = std::chrono::steady_clock::now();
    for (int r = 0; r < 1000; ++r) run_avx2();
    double ms_av = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    std::printf("[GATE0-AVX2] 65536/65536 pairs BIT-EXACT (0 diffs) | scalar=%.2f ms vs avx2=%.2f ms (%.2fx)\n",
                ms_sc, ms_av, ms_sc / ms_av);
    return 0;
}
CPP
  "${HOST_CXX}" -O3 -std=c++17 ${HOST_SIMD} -Wall -Wextra -Werror "${TMP_CPP}" -o "${TMP_BIN}"
  "${TMP_BIN}"
fi
ls -lh "${BUILD_DIR}"/*.so
