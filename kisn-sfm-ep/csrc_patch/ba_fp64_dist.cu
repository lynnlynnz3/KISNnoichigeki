// Native Volta (sm_70) FP64 Track-Sharded Distributed Schur-Complement Bundle Adjustment.
//
// このファイルの責務 / Responsibilities:
//   - Volta Tesla V100 のネイティブ FP64 演算器 (7.8 TFLOPS, FP32 比 1:2) と
//     ハードウェア atomicAdd(double*, double) を用い、3D トラック単位で分割された
//     Schur 補行列 (S_g, rhs_g, diag_g, cost_g) を各 GPU で並列構築する。
//   - 下三角行列のみを連続バッファへパック (`fs_pack_tril_f64`) / 加算展開
//     (`fs_unpack_add_tril_f64`) し、OCuLink Gen3 x4 上の通信量を半減させる。
//   - スレッドローカルなデバイス切替 (`fs_set_device`) を提供し、単一プロセス内の
//     マルチスレッド・マルチ GPU 実行における暗黙のデバイス混在を防ぐ。
//
// ここでは扱わないこと / Out of scope:
//   - GPU 間通信スケジューリングおよび Levenberg-Marquardt 減衰係数更新（Python 側
//     `kisn_sfm_ep/distributed_ba.py` が担当）。
//   - 元の `csrc/ba.cu` の FP32 ABI 変更（既存実験との後方互換を維持する）。

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define FS_CK(expr)                                                                                                    \
  do {                                                                                                                 \
    cudaError_t err_ = (expr);                                                                                         \
    if (err_ != cudaSuccess) {                                                                                         \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__);                       \
      abort();                                                                                                         \
    }                                                                                                                  \
  } while (0)

#define FS_API extern "C" __attribute__((visibility("default")))
#define FS_DEV __device__ __forceinline__

namespace {

// ---------------------------------------------------------------------------
// 名前付き定数 / Named constants
// ---------------------------------------------------------------------------
constexpr int kThreadsPerBlockBA = 128;
constexpr int kThreadsPerBlockPack = 256;
constexpr int kCamDof = 6;
constexpr int kPointDof = 3;
constexpr int kSym3Size = 6;
constexpr int kViStride = 9; // 6 symmetric inv(V) entries + 3 point gradient entries
constexpr int kCameraMatSize = 9;
constexpr double kMinDepthEpsilon = 1e-4;
constexpr double kOutlierRhoMultiplier = 8.0;
constexpr double kTraceDampScale = 1e-6;
constexpr double kTraceDampFloor = 1e-12;
constexpr double kCholDiagFloor = 1e-24;
constexpr double kNormFloor = 1e-30;
constexpr double kRodriguesSmallAngle = 1e-4;

struct M3d {
  double a[kCameraMatSize];
};

struct V3d {
  double x, y, z;
};

FS_DEV V3d v3d(double x, double y, double z) {
  return {x, y, z};
}

FS_DEV V3d operator+(V3d a, V3d b) {
  return {a.x + b.x, a.y + b.y, a.z + b.z};
}

FS_DEV V3d operator-(V3d a, V3d b) {
  return {a.x - b.x, a.y - b.y, a.z - b.z};
}

FS_DEV V3d operator*(double s, V3d a) {
  return {s * a.x, s * a.y, s * a.z};
}

FS_DEV double dot_d(V3d a, V3d b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

FS_DEV V3d cross_d(V3d a, V3d b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

FS_DEV V3d unit_d(V3d a) {
  return (1.0 / sqrt(dot_d(a, a) + kNormFloor)) * a;
}

FS_DEV V3d mul_d(const M3d &m, V3d v) {
  const double *a = m.a;
  return {
      a[0] * v.x + a[1] * v.y + a[2] * v.z,
      a[3] * v.x + a[4] * v.y + a[5] * v.z,
      a[6] * v.x + a[7] * v.y + a[8] * v.z,
  };
}

FS_DEV M3d mul_m3d(const M3d &p, const M3d &q) {
  M3d r;
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      r.a[i * 3 + j] = p.a[i * 3] * q.a[j] + p.a[i * 3 + 1] * q.a[3 + j] + p.a[i * 3 + 2] * q.a[6 + j];
    }
  }
  return r;
}

FS_DEV M3d rodrigues_d(V3d w) {
  const double t2 = dot_d(w, w);
  const double t = sqrt(t2);
  double A, B;
  if (t < kRodriguesSmallAngle) {
    A = 1.0 - t2 / 6.0;
    B = 0.5 - t2 / 24.0;
  } else {
    A = sin(t) / t;
    B = (1.0 - cos(t)) / t2;
  }
  M3d r = {{
      1.0 - B * (w.y * w.y + w.z * w.z),
      B * w.x * w.y - A * w.z,
      B * w.x * w.z + A * w.y,
      B * w.x * w.y + A * w.z,
      1.0 - B * (w.x * w.x + w.z * w.z),
      B * w.y * w.z - A * w.x,
      B * w.x * w.z - A * w.y,
      B * w.y * w.z + A * w.x,
      1.0 - B * (w.x * w.x + w.y * w.y),
  }};
  return r;
}

FS_DEV M3d orthonormal_d(const M3d &m) {
  V3d a = unit_d({m.a[0], m.a[1], m.a[2]});
  V3d b = {m.a[3], m.a[4], m.a[5]};
  b = unit_d(b - dot_d(a, b) * a);
  V3d c = cross_d(a, b);
  return {{a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z}};
}

FS_DEV V3d ld_f32_as_v3d(const float *p, int idx) {
  return {(double)p[idx * 3], (double)p[idx * 3 + 1], (double)p[idx * 3 + 2]};
}

FS_DEV V3d ld_f64_as_v3d(const double *p, int idx) {
  return {p[idx * 3], p[idx * 3 + 1], p[idx * 3 + 2]};
}

FS_DEV M3d ld_f32_as_m3d(const float *p, int idx) {
  M3d m;
  for (int i = 0; i < kCameraMatSize; i++) {
    m.a[i] = (double)p[idx * kCameraMatSize + i];
  }
  return m;
}

FS_DEV void inv3_d(const double *V, double *I) {
  const double a = V[0], b = V[1], c = V[2], d = V[3], e = V[4], f = V[5];
  const double A = d * f - e * e;
  const double B = c * e - b * f;
  const double C = b * e - c * d;
  const double inv_det = 1.0 / (a * A + b * B + c * C);
  I[0] = A * inv_det;
  I[1] = B * inv_det;
  I[2] = C * inv_det;
  I[3] = (a * f - c * c) * inv_det;
  I[4] = (b * c - a * e) * inv_det;
  I[5] = (a * d - b * b) * inv_det;
}

FS_DEV V3d smul_d(const double *I, V3d v) {
  return {
      I[0] * v.x + I[1] * v.y + I[2] * v.z,
      I[1] * v.x + I[3] * v.y + I[4] * v.z,
      I[2] * v.x + I[4] * v.y + I[5] * v.z,
  };
}

// V^{-1} = F F^T となる上三角行列 F を FP64 で計算する。
FS_DEV void factor_d(const double *V, double *F) {
  const double l00 = sqrt(fmax(V[0], kCholDiagFloor));
  const double l10 = V[1] / l00;
  const double l20 = V[2] / l00;
  const double l11 = sqrt(fmax(V[3] - l10 * l10, kCholDiagFloor));
  const double l21 = (V[4] - l20 * l10) / l11;
  const double l22 = sqrt(fmax(V[5] - l20 * l20 - l21 * l21, kCholDiagFloor));
  const double a = 1.0 / l00;
  const double d = 1.0 / l11;
  const double f = 1.0 / l22;
  const double b = -l10 * a * d;
  const double e = -l21 * d * f;
  const double c = (l10 * l21 * d - l20) * a * f;
  F[0] = a;
  F[1] = b;
  F[2] = c;
  F[3] = d;
  F[4] = e;
  F[5] = f;
}

FS_DEV void zrow_d(double *z, V3d w, const double *F) {
  z[0] += w.x * F[0];
  z[1] += w.x * F[1] + w.y * F[3];
  z[2] += w.x * F[2] + w.y * F[4] + w.z * F[5];
}

struct ObsD {
  double r[2];
  double Jc[2][kCamDof];
  double Jp[2][kPointDof];
  double Ji[2][4];
  double w;
  double rho;
  bool ok;
};

struct CamD {
  const float *R;
  const float *c;
  const float *intr;
  const int *ci;
  const float2 *pp;
  int aspect_mode;
  int ni;
};

FS_DEV void ppof_d(const CamD &C, int im, int gi, double &px, double &py) {
  px = (double)C.pp[im].x;
  py = (double)C.pp[im].y;
  if (C.ni == 4) {
    px += (double)C.intr[gi * 4 + 2];
    py += (double)C.intr[gi * 4 + 3];
  }
}

FS_DEV void ba_obs_d(const M3d &R, V3d c, double f, double k_in, int aspect_mode, double ppx, double ppy, float2 xy,
                     V3d X, double s2, ObsD &o) {
  const V3d d = X - c;
  const V3d p = mul_d(R, d);
  o.ok = p.z > kMinDepthEpsilon;
  if (!o.ok) {
    o.w = 0.0;
    o.rho = kOutlierRhoMultiplier * s2;
    for (int i = 0; i < 2; i++) {
      o.r[i] = 0.0;
      for (int j = 0; j < kCamDof; j++)
        o.Jc[i][j] = 0.0;
      for (int j = 0; j < kPointDof; j++)
        o.Jp[i][j] = 0.0;
      for (int j = 0; j < 4; j++)
        o.Ji[i][j] = 0.0;
    }
    return;
  }
  const double as = aspect_mode ? (1.0 + k_in) : 1.0;
  const double k = aspect_mode ? 0.0 : k_in;
  const double iz = 1.0 / p.z;
  const double x = p.x * iz;
  const double y = p.y * iz;
  const double q = x * x + y * y;
  const double dd = 1.0 + k * q;
  o.r[0] = f * dd * x + ppx - (double)xy.x;
  o.r[1] = as * f * dd * y + ppy - (double)xy.y;

  const double a00 = f * (dd + 2.0 * k * x * x);
  const double a01 = f * 2.0 * k * x * y;
  const double a11 = f * (dd + 2.0 * k * y * y);
  const double P[2][3] = {
      {a00 * iz, a01 * iz, -(a00 * x + a01 * y) * iz},
      {as * a01 * iz, as * a11 * iz, -as * (a01 * x + a11 * y) * iz},
  };
  for (int i = 0; i < 2; i++) {
    const double *g = P[i];
    for (int j = 0; j < 3; j++) {
      o.Jp[i][j] = g[0] * R.a[j] + g[1] * R.a[3 + j] + g[2] * R.a[6 + j];
      o.Jc[i][3 + j] = -o.Jp[i][j];
    }
    o.Jc[i][0] = g[2] * p.y - g[1] * p.z;
    o.Jc[i][1] = g[0] * p.z - g[2] * p.x;
    o.Jc[i][2] = g[1] * p.x - g[0] * p.y;
  }
  o.Ji[0][0] = f * dd * x;
  o.Ji[1][0] = as * f * dd * y;
  o.Ji[0][1] = aspect_mode ? 0.0 : f * q * x;
  o.Ji[1][1] = aspect_mode ? f * y : f * q * y;
  o.Ji[0][2] = 1.0;
  o.Ji[1][3] = 1.0;
  o.Ji[0][3] = 0.0;
  o.Ji[1][2] = 0.0;

  const double e = o.r[0] * o.r[0] + o.r[1] * o.r[1];
  o.w = 1.0 / (1.0 + e / s2);
  o.rho = s2 * log(1.0 + e / s2);
}

// 1 スレッド = 1 トラック。各 GPU は割り当てられた nt_local 本のトラックのみを処理し、
// S (下三角), rhs, diag, cost をネイティブ FP64 atomicAdd で安全に累積する。
template <int NI>
__global__ void k_ba_fp64(const int *__restrict__ ptr, const int *__restrict__ oc, const float2 *__restrict__ xy,
                          CamD C, const float *__restrict__ X, int nt, int N, int n, double lam, double s2, double *S,
                          double *rhs, double *diag, double *Wo, double *Vi, double *cost, double *Z, int nd) {
  constexpr int kNw = 18 + 3 * NI;
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nt) {
    return;
  }
  const V3d x = ld_f32_as_v3d(X, t);
  const int a = ptr[t];
  const int b = ptr[t + 1];
  double V[kSym3Size] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  V3d g = {0.0, 0.0, 0.0};
  double cs = 0.0;

  for (int o = a; o < b; o++) {
    const int im = oc[o];
    const int gi = C.ci[im];
    const M3d Rm = ld_f32_as_m3d(C.R, im);
    const V3d cm = ld_f32_as_v3d(C.c, im);
    double ppx, ppy;
    ppof_d(C, im, gi, ppx, ppy);
    ObsD q;
    ba_obs_d(Rm, cm, (double)C.intr[gi * C.ni], (double)C.intr[gi * C.ni + 1], C.aspect_mode, ppx, ppy, xy[o], x, s2, q);

    cs += q.rho;
    const double w = q.w;
    int idx_sym = 0;
    for (int i = 0; i < 3; i++) {
      for (int j = i; j < 3; j++) {
        V[idx_sym++] += w * (q.Jp[0][i] * q.Jp[0][j] + q.Jp[1][i] * q.Jp[1][j]);
      }
    }
    g = g + w * v3d(q.Jp[0][0] * q.r[0] + q.Jp[1][0] * q.r[1], q.Jp[0][1] * q.r[0] + q.Jp[1][1] * q.r[1],
                    q.Jp[0][2] * q.r[0] + q.Jp[1][2] * q.r[1]);

    double *W = Wo + (size_t)o * kNw;
    const int k = im * kCamDof;
    const int z = N * kCamDof + gi * NI;
    for (int i = 0; i < kCamDof; i++) {
      for (int j = 0; j < 3; j++) {
        W[i * 3 + j] = w * (q.Jc[0][i] * q.Jp[0][j] + q.Jc[1][i] * q.Jp[1][j]);
      }
      atomicAdd(&rhs[k + i], -w * (q.Jc[0][i] * q.r[0] + q.Jc[1][i] * q.r[1]));
      for (int j = 0; j <= i; j++) {
        const double v = w * (q.Jc[0][i] * q.Jc[0][j] + q.Jc[1][i] * q.Jc[1][j]);
        atomicAdd(&S[(size_t)(k + i) * n + (k + j)], v);
        if (i == j) {
          atomicAdd(&diag[k + i], v);
        }
      }
      for (int j = 0; j < NI; j++) {
        atomicAdd(&S[(size_t)(z + j) * n + (k + i)], w * (q.Ji[0][j] * q.Jc[0][i] + q.Ji[1][j] * q.Jc[1][i]));
      }
    }
    for (int i = 0; i < NI; i++) {
      for (int j = 0; j < 3; j++) {
        W[18 + i * 3 + j] = w * (q.Ji[0][i] * q.Jp[0][j] + q.Ji[1][i] * q.Jp[1][j]);
      }
      atomicAdd(&rhs[z + i], -w * (q.Ji[0][i] * q.r[0] + q.Ji[1][i] * q.r[1]));
      for (int j = 0; j <= i; j++) {
        const double v = w * (q.Ji[0][i] * q.Ji[0][j] + q.Ji[1][i] * q.Ji[1][j]);
        atomicAdd(&S[(size_t)(z + i) * n + (z + j)], v);
        if (i == j) {
          atomicAdd(&diag[z + i], v);
        }
      }
    }
  }

  atomicAdd(cost, cs);
  const double tr = (V[0] + V[3] + V[5]) * kTraceDampScale + kTraceDampFloor;
  V[0] += V[0] * lam + tr;
  V[3] += V[3] * lam + tr;
  V[5] += V[5] * lam + tr;

  double I[kSym3Size];
  inv3_d(V, I);
  for (int i = 0; i < kSym3Size; i++) {
    Vi[(size_t)t * kViStride + i] = I[i];
  }
  Vi[(size_t)t * kViStride + 6] = g.x;
  Vi[(size_t)t * kViStride + 7] = g.y;
  Vi[(size_t)t * kViStride + 8] = g.z;
  const V3d Ig = smul_d(I, g);

  // 長いトラック (t < nd) は Z を構築して後段の cublasDgemm (S -= Z Z^T) へ渡す。
  // これにより長いトラックでの O(len^2) atomicAdd 競合を回避する。
  if (t < nd) {
    double F[kSym3Size];
    factor_d(V, F);
    for (int o = a; o < b; o++) {
      const int k = oc[o] * kCamDof;
      const int z = N * kCamDof + C.ci[oc[o]] * NI;
      const double *W = Wo + (size_t)o * kNw;
      for (int i = 0; i < kCamDof; i++) {
        const V3d wv = ld_f64_as_v3d(W, i);
        atomicAdd(&rhs[k + i], dot_d(wv, Ig));
        zrow_d(Z + (size_t)(k + i) * 3 * nd + 3 * t, wv, F);
      }
      for (int i = 0; i < NI; i++) {
        const V3d wv = ld_f64_as_v3d(W, kCamDof + i);
        atomicAdd(&rhs[z + i], dot_d(wv, Ig));
        zrow_d(Z + (size_t)(z + i) * 3 * nd + 3 * t, wv, F);
      }
    }
    return;
  }

  // 短いトラック (t >= nd) は直接下三角 S へ Schur 補行列を減算累積する。
  double Yz[NI][3] = {};
  int zi = -1;
  for (int o = a; o < b; o++) {
    const int im = oc[o];
    const int gi = C.ci[im];
    const int k = im * kCamDof;
    const double *W = Wo + (size_t)o * kNw;
    double Y[18];
    for (int i = 0; i < kCamDof; i++) {
      const V3d y = smul_d(I, ld_f64_as_v3d(W, i));
      Y[i * 3] = y.x;
      Y[i * 3 + 1] = y.y;
      Y[i * 3 + 2] = y.z;
      atomicAdd(&rhs[k + i], W[i * 3] * Ig.x + W[i * 3 + 1] * Ig.y + W[i * 3 + 2] * Ig.z);
    }
    for (int p = a; p <= o; p++) {
      const int l = oc[p] * kCamDof;
      const double *U = Wo + (size_t)p * kNw;
      for (int i = 0; i < kCamDof; i++) {
        for (int j = 0; j < (p == o ? i + 1 : kCamDof); j++) {
          atomicAdd(&S[(size_t)(k + i) * n + (l + j)],
                    -(Y[i * 3] * U[j * 3] + Y[i * 3 + 1] * U[j * 3 + 1] + Y[i * 3 + 2] * U[j * 3 + 2]));
        }
      }
    }
    if (zi < 0) {
      zi = gi;
    }
    if (gi == zi) {
      for (int i = 0; i < 3 * NI; i++) {
        Yz[i / 3][i % 3] += W[18 + i];
      }
    }
  }

  // 内部パラメータ枠 (border blocks) の Schur 補行列減算
  for (int o = a; o < b; o++) {
    const int gi = C.ci[oc[o]];
    bool first = true;
    for (int p = a; p < o; p++) {
      if (C.ci[oc[p]] == gi) {
        first = false;
        break;
      }
    }
    if (!first) {
      continue;
    }
    double Q[3 * NI];
    if (gi == zi) {
      for (int i = 0; i < 3 * NI; i++) {
        Q[i] = Yz[i / 3][i % 3];
      }
    } else {
      for (int i = 0; i < 3 * NI; i++) {
        Q[i] = 0.0;
      }
      for (int p = o; p < b; p++) {
        if (C.ci[oc[p]] == gi) {
          for (int i = 0; i < 3 * NI; i++) {
            Q[i] += Wo[(size_t)p * kNw + 18 + i];
          }
        }
      }
    }
    const int z = N * kCamDof + gi * NI;
    V3d y[NI];
    for (int i = 0; i < NI; i++) {
      y[i] = smul_d(I, ld_f64_as_v3d(Q, i));
      atomicAdd(&rhs[z + i], dot_d(y[i], g));
    }
    for (int p = a; p < b; p++) {
      const double *U = Wo + (size_t)p * kNw;
      const int l = oc[p] * kCamDof;
      const int h = N * kCamDof + C.ci[oc[p]] * NI;
      for (int i = 0; i < NI; i++) {
        for (int j = 0; j < kCamDof; j++) {
          atomicAdd(&S[(size_t)(z + i) * n + (l + j)], -dot_d(y[i], ld_f64_as_v3d(U, j)));
        }
        if (h <= z) {
          for (int j = 0; j < (h == z ? i + 1 : NI); j++) {
            atomicAdd(&S[(size_t)(z + i) * n + (h + j)], -dot_d(y[i], ld_f64_as_v3d(U, kCamDof + j)));
          }
        }
      }
    }
  }
}

template <int NI>
__global__ void k_ba_pts_fp64(const int *__restrict__ ptr, const int *__restrict__ oc, const int *__restrict__ ci,
                              int nt, int N, const double *__restrict__ dx, const double *__restrict__ Wo,
                              const double *__restrict__ Vi, const float *__restrict__ X, float *X2) {
  constexpr int kNw = 18 + 3 * NI;
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nt) {
    return;
  }
  V3d g = ld_f64_as_v3d(Vi + (size_t)t * kViStride + 6, 0);
  for (int o = ptr[t]; o < ptr[t + 1]; o++) {
    const double *W = Wo + (size_t)o * kNw;
    const double *d = dx + oc[o] * kCamDof;
    const double *z = dx + N * kCamDof + ci[oc[o]] * NI;
    for (int i = 0; i < kCamDof; i++) {
      g = g + d[i] * ld_f64_as_v3d(W, i);
    }
    for (int i = 0; i < NI; i++) {
      g = g + z[i] * ld_f64_as_v3d(W, kCamDof + i);
    }
  }
  const V3d x = ld_f32_as_v3d(X, t) - smul_d(Vi + (size_t)t * kViStride, g);
  X2[t * 3] = (float)x.x;
  X2[t * 3 + 1] = (float)x.y;
  X2[t * 3 + 2] = (float)x.z;
}

template <int NI>
__global__ void k_ba_cam_fp64(int N, int G, const double *__restrict__ dx, const float *__restrict__ R,
                              const float *__restrict__ c, const float *__restrict__ intr, float *R2, float *c2,
                              float *intr2) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) {
    const double *d = dx + i * kCamDof;
    const M3d Rn = orthonormal_d(mul_m3d(rodrigues_d({d[0], d[1], d[2]}), ld_f32_as_m3d(R, i)));
    for (int k = 0; k < kCameraMatSize; k++) {
      R2[i * kCameraMatSize + k] = (float)Rn.a[k];
    }
    for (int k = 0; k < 3; k++) {
      c2[i * 3 + k] = (float)((double)c[i * 3 + k] + d[3 + k]);
    }
  }
  if (i < G) {
    intr2[i * NI] = (float)((double)intr[i * NI] * exp(dx[N * kCamDof + i * NI]));
    intr2[i * NI + 1] = (float)((double)intr[i * NI + 1] + dx[N * kCamDof + i * NI + 1]);
    for (int k = 2; k < NI; k++) {
      intr2[i * NI + k] = (float)((double)intr[i * NI + k] + dx[N * kCamDof + i * NI + k]);
    }
  }
}

// 下三角行列 S[n, n] の非冗長要素 (row >= col) を連続配列へパックする。
// これにより PCIe 転送量を正確に 50% 削減する。
__global__ void k_pack_tril_f64(const double *__restrict__ S, double *__restrict__ out, int n) {
  const size_t total = (size_t)n * (size_t)(n + 1) / 2;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  // row = floor((sqrt(8*idx + 1) - 1) / 2), 誤差補正あり
  double approx = floor((sqrt(8.0 * (double)idx + 1.0) - 1.0) * 0.5);
  size_t r = (size_t)approx;
  while ((r + 1) * (r + 2) / 2 <= idx) {
    r++;
  }
  while (r * (r + 1) / 2 > idx) {
    r--;
  }
  const size_t c = idx - r * (r + 1) / 2;
  out[idx] = S[r * (size_t)n + c];
}

__global__ void k_unpack_add_tril_f64(const double *__restrict__ packed, double *__restrict__ S, int n) {
  const size_t total = (size_t)n * (size_t)(n + 1) / 2;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  double approx = floor((sqrt(8.0 * (double)idx + 1.0) - 1.0) * 0.5);
  size_t r = (size_t)approx;
  while ((r + 1) * (r + 2) / 2 <= idx) {
    r++;
  }
  while (r * (r + 1) / 2 > idx) {
    r--;
  }
  const size_t c = idx - r * (r + 1) / 2;
  S[r * (size_t)n + c] += packed[idx];
}

__global__ void k_pack_tril_f64_to_f32(const double *__restrict__ S, float *__restrict__ out, int n) {
  const size_t total = (size_t)n * (size_t)(n + 1) / 2;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  double approx = floor((sqrt(8.0 * (double)idx + 1.0) - 1.0) * 0.5);
  size_t r = (size_t)approx;
  while ((r + 1) * (r + 2) / 2 <= idx) {
    r++;
  }
  while (r * (r + 1) / 2 > idx) {
    r--;
  }
  const size_t c = idx - r * (r + 1) / 2;
  out[idx] = (float)S[r * (size_t)n + c];
}

__global__ void k_unpack_add_tril_f32_to_f64(const float *__restrict__ packed, double *__restrict__ S, int n) {
  const size_t total = (size_t)n * (size_t)(n + 1) / 2;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  double approx = floor((sqrt(8.0 * (double)idx + 1.0) - 1.0) * 0.5);
  size_t r = (size_t)approx;
  while ((r + 1) * (r + 2) / 2 <= idx) {
    r++;
  }
  while (r * (r + 1) / 2 > idx) {
    r--;
  }
  const size_t c = idx - r * (r + 1) / 2;
  S[r * (size_t)n + c] += (double)packed[idx];
}

} // namespace

// スレッドローカルな CUDA デバイス設定（マルチスレッド・マルチ GPU 境界で明示的に呼ぶ）。
FS_API void fs_set_device(int device_index) {
  FS_CK(cudaSetDevice(device_index));
}

// ネイティブ FP64 Schur 補行列の部分構築（トラックシャード単位、mode を引数で明示指定）。
FS_API void fs_ba_build_fp64(const int *ptr, const int *oc, const float2 *xy, const float *R, const float *c,
                             const float *intr, const int *ci, const float2 *pp, const float *X, int nt, int N, int n,
                             float lam, float scale, int mode, double *S, double *rhs, double *diag, double *Wo,
                             double *Vi, double *cost, double *Z, int nd) {
  if (nd > 0) {
    FS_CK(cudaMemsetAsync(Z, 0, (size_t)n * 3 * (size_t)nd * sizeof(double)));
  }
  FS_CK(cudaMemsetAsync(S, 0, (size_t)n * (size_t)n * sizeof(double)));
  FS_CK(cudaMemsetAsync(rhs, 0, (size_t)n * sizeof(double)));
  FS_CK(cudaMemsetAsync(diag, 0, (size_t)n * sizeof(double)));
  FS_CK(cudaMemsetAsync(cost, 0, sizeof(double)));
  if (nt <= 0) {
    return;
  }
  CamD cam = {R, c, intr, ci, pp, mode & 1, (mode & 2) ? 4 : 2};
  const int blocks = (nt + kThreadsPerBlockBA - 1) / kThreadsPerBlockBA;
  const double s2 = (double)scale * (double)scale;
  if (cam.ni == 4) {
    k_ba_fp64<4><<<blocks, kThreadsPerBlockBA>>>(ptr, oc, xy, cam, X, nt, N, n, (double)lam, s2, S, rhs, diag, Wo, Vi,
                                                 cost, Z, nd);
  } else {
    k_ba_fp64<2><<<blocks, kThreadsPerBlockBA>>>(ptr, oc, xy, cam, X, nt, N, n, (double)lam, s2, S, rhs, diag, Wo, Vi,
                                                 cost, Z, nd);
  }
}

// 各ワーカー GPU 上の 3D 点シャードを FP64 後退代入で更新する。
FS_API void fs_ba_update_pts_fp64(const int *ptr, const int *oc, const int *ci, int nt, int N, int mode,
                                  const double *dx, const double *Wo, const double *Vi, const float *X, float *X2) {
  if (nt <= 0) {
    return;
  }
  const int blocks = (nt + kThreadsPerBlockBA - 1) / kThreadsPerBlockBA;
  if (mode & 2) {
    k_ba_pts_fp64<4><<<blocks, kThreadsPerBlockBA>>>(ptr, oc, ci, nt, N, dx, Wo, Vi, X, X2);
  } else {
    k_ba_pts_fp64<2><<<blocks, kThreadsPerBlockBA>>>(ptr, oc, ci, nt, N, dx, Wo, Vi, X, X2);
  }
}

// カメラ姿勢・内部パラメータを FP64 で更新する。
FS_API void fs_ba_update_cam_fp64(int N, int G, int mode, const double *dx, const float *R, const float *c,
                                  const float *intr, float *R2, float *c2, float *intr2) {
  const int count = N > G ? N : G;
  if (count <= 0) {
    return;
  }
  const int blocks = (count + kThreadsPerBlockBA - 1) / kThreadsPerBlockBA;
  if (mode & 2) {
    k_ba_cam_fp64<4><<<blocks, kThreadsPerBlockBA>>>(N, G, dx, R, c, intr, R2, c2, intr2);
  } else {
    k_ba_cam_fp64<2><<<blocks, kThreadsPerBlockBA>>>(N, G, dx, R, c, intr, R2, c2, intr2);
  }
}

FS_API void fs_pack_tril_f64(const double *S, double *out, int n) {
  const size_t total = (size_t)n * (size_t)(n + 1) / 2;
  const int blocks = (int)((total + kThreadsPerBlockPack - 1) / kThreadsPerBlockPack);
  k_pack_tril_f64<<<blocks, kThreadsPerBlockPack>>>(S, out, n);
}

FS_API void fs_unpack_add_tril_f64(const double *packed, double *S, int n) {
  const size_t total = (size_t)n * (size_t)(n + 1) / 2;
  const int blocks = (int)((total + kThreadsPerBlockPack - 1) / kThreadsPerBlockPack);
  k_unpack_add_tril_f64<<<blocks, kThreadsPerBlockPack>>>(packed, S, n);
}

FS_API void fs_pack_tril_f64_to_f32(const double *S, float *out, int n) {
  const size_t total = (size_t)n * (size_t)(n + 1) / 2;
  const int blocks = (int)((total + kThreadsPerBlockPack - 1) / kThreadsPerBlockPack);
  k_pack_tril_f64_to_f32<<<blocks, kThreadsPerBlockPack>>>(S, out, n);
}

FS_API void fs_unpack_add_tril_f32_to_f64(const float *packed, double *S, int n) {
  const size_t total = (size_t)n * (size_t)(n + 1) / 2;
  const int blocks = (int)((total + kThreadsPerBlockPack - 1) / kThreadsPerBlockPack);
  k_unpack_add_tril_f32_to_f64<<<blocks, kThreadsPerBlockPack>>>(packed, S, n);
}
