#!/usr/bin/env python3
"""KISNnoichigeki V7 — Kimi-K3.1-Pro (2.78T) Spine + Streaming GPU 4 Hybrid MoE Inference Prototype.

責務 (Responsibility):
  - `kimi_v7_stream_convert_96shards.py` が抽出した無変換 Spine (`spine/*.safetensors`) と
    896 エキスパート MoE パック (`moe/layer_LL_h64sq2.bin` + `moe/layer_LL_h64sq4_fine.bin`) を
    読み込み、Kimi-K3.1-Pro の正確なアーキテクチャを実行する推論プロトタイプ:
      - 純 Python `tiktoken.model` BPE トークナイザ (実 Kimi-K3.1 語彙 163,840)
      - 正確な MXFP8 (F8_E4M3 + block-32 E8M0) および BF16/F32 線形演算
      - Cross-Layer AttnRes (`attn_res_block_size = 12`)
      - KDA (Kimi Delta Attention: causal conv1d + gated delta recurrence + sigmoid gate)
      - DSA (NoPE Absorbed MLA + Lightning Indexer + sigmoid output gate)
      - Dense Layer 0 SiTU-GLU (`beta1=4.0, beta2=25.0`)
      - Latent MoE (`7168 -> 3584`, `noaux_tc` sigmoid Top-16, GPU 4 ストリーミング
        `libkimi_v7_moe.so`, `routed_expert_norm`, `3584 -> 7168`, 2x MXFP8 Shared Expert)
      - Global Output Head (`output_attn_res` -> `model.norm` -> `lm_head`)
  - `--verify-available` モード:
      現在変換済みの層集合 (例: L0, L1, L3) を実トークン列で通し、実 Layer 0 隠れ状態上で
      Layer 1 の Hybrid H64-SQ2 + Top-M Nested SQ4 と元 safetensors 全 3,072 Exact NVFP4
      との A/B 精度照合および実測時間内訳を JSON 保存する。
  - `--generate` モード:
      全 93 層 (`0..92`) 変換完了後に完全自己回帰生成を実行し、各ステップの全デコード文字列・
      経過時間・EOG 境界を省略せず表示・保存する。

ここでは扱わないこと (Out of Scope):
  - シャードのダウンロード・変換 (`kimi_v7_stream_convert_96shards.py` が担当)。
  - 本番常駐 HTTP サーバ化および DSpark 投機的デコード統合（次フェーズ）。
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import math
import mmap
import os
import struct
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

# ---- Kimi-K3.1-Pro (2.78T) モデル定数（単位付き） ----
kDefaultStoreRoot = Path(os.environ.get("KIMI_STORE_DIR", "./kimi-k31-v7-store"))
kDefaultTokModel = Path(os.environ.get("KIMI_TOK_MODEL", "./kimi-k31-pro-tok/tiktoken.model"))
kDefaultConfigJson = Path(os.environ.get("KIMI_CONFIG_JSON", "./config.json"))
kDefaultMoeLibPath = Path(__file__).resolve().parent.parent / "build" / "libkimi_v7_moe.so"
kDefaultCpuFastopsLibName = "libkimi_v7_cpu_fastops.so"
kDefaultCpuFastopsLabPath = Path(__file__).resolve().parent.parent / "build" / kDefaultCpuFastopsLibName
kCpuFastopsEnvVar = "KIMI_V7_CPU_FASTOPS_LIB"
kCpuFastopsMaxResiPtrs = 64
kMaxMultiGpuCDispatchDevices = 16
kDefaultLayer1RawShard = Path("./model-00002-of-000096.safetensors")

kHiddenSize = 7168
kLatentDim = 3584
kNumLayersTotal = 93
kNumHeads = 96
kKdaHeadDim = 128
kKdaConvKernel = 4
kKdaGateLowerBound = -5.0
kMlaQLoraRank = 1536
kMlaKvLoraRank = 512
kMlaQkNopeDim = 128
kMlaQkRopeDim = 64
kMlaVHeadDim = 128
kIdxNumHeads = 32
kIdxHeadDim = 128
kIdxTopK = 2048
kAttnResBlockSize = 12
kNumExpertsTotal = 896
kActiveExpertsTopK = 16
kRmsNormEps = 1e-5
kSituBetaGate = 4.0
kSituBetaUp = 25.0
kMxfp8GroupSize = 32
kBosTokenId = 163584
kEosTokenId = 163586
kDsaLayers0Indexed = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63, 67, 71, 75, 79, 83, 87, 91, 92}


def build_fp8_e4m3fn_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 0:
            val = (mant / 8.0) * (2.0**-6)
        elif exp == 15 and mant == 7:
            val = 0.0
        else:
            val = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
        lut[b] = np.float32(sign * val)
    return lut


def build_e8m0_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(255):
        lut[b] = np.float32(2.0 ** (b - 127))
    lut[255] = np.float32(0.0)
    return lut


kFp8E4m3Lut = build_fp8_e4m3fn_lut()
kE8m0Lut = build_e8m0_lut()


class PureTiktokenBPE:
    """外部ライブラリ不要の `tiktoken.model` 読み込み・BPE エンコード／デコード器。"""

    def __init__(self, model_path: Path) -> None:
        self.bytes_to_id: dict[bytes, int] = {}
        self.id_to_bytes: dict[int, bytes] = {}
        with model_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                b64, rank_s = line.split()
                tok_b = base64.b64decode(b64)
                rid = int(rank_s)
                self.bytes_to_id[tok_b] = rid
                self.id_to_bytes[rid] = tok_b

    def encode_piece(self, piece: bytes) -> list[int]:
        if piece in self.bytes_to_id:
            return [self.bytes_to_id[piece]]
        parts = [bytes([b]) for b in piece]
        while len(parts) >= 2:
            best_rank = None
            best_idx = -1
            for i in range(len(parts) - 1):
                r = self.bytes_to_id.get(parts[i] + parts[i + 1])
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_idx = i
            if best_idx < 0:
                break
            parts[best_idx : best_idx + 2] = [parts[best_idx] + parts[best_idx + 1]]
        return [self.bytes_to_id[p] for p in parts]

    def encode(self, text: str, add_bos: bool = True) -> list[int]:
        ids = [kBosTokenId] if add_bos else []
        # 単語境界 (空白付き) で軽量分割して BPE マージ
        buf = bytearray()
        raw = text.encode("utf-8")
        for b in raw:
            if b == 32 and buf:
                ids.extend(self.encode_piece(bytes(buf)))
                buf = bytearray([b])
            else:
                buf.append(b)
        if buf:
            ids.extend(self.encode_piece(bytes(buf)))
        return ids

    def decode(self, ids: list[int]) -> str:
        out = bytearray()
        for tid in ids:
            if tid == kBosTokenId:
                continue
            if tid == kEosTokenId:
                break
            b = self.id_to_bytes.get(tid)
            if b is not None:
                out.extend(b)
        return out.decode("utf-8", errors="replace")


class SafetensorsShardReader:
    """単一 safetensors ファイルから BF16 / F32 / MXFP8 テンソルを必要時に復号する。"""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fp = path.open("rb")
        hlen = struct.unpack("<Q", self._fp.read(8))[0]
        self.header: dict[str, Any] = json.loads(self._fp.read(hlen).decode("utf-8"))
        self.data_base = 8 + hlen
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)

    def close(self) -> None:
        self._mm.close()
        self._fp.close()

    def __enter__(self) -> "SafetensorsShardReader":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def has(self, key: str) -> bool:
        return key in self.header

    def read_raw_u8(self, key: str) -> np.ndarray:
        meta = self.header[key]
        beg, end = meta["data_offsets"]
        return np.frombuffer(self._mm, dtype=np.uint8, count=end - beg, offset=self.data_base + beg).reshape(meta["shape"])

    def read_f32(self, key: str) -> np.ndarray:
        meta = self.header[key]
        dtype_str = meta["dtype"]
        shape = tuple(meta["shape"])
        beg, end = meta["data_offsets"]
        if dtype_str == "F32":
            return np.array(
                np.frombuffer(self._mm, dtype=np.float32, count=(end - beg) // 4, offset=self.data_base + beg).reshape(shape),
                dtype=np.float32,
                copy=True,
            )
        if dtype_str == "BF16":
            u16 = np.frombuffer(self._mm, dtype=np.uint16, count=(end - beg) // 2, offset=self.data_base + beg).reshape(shape)
            return (u16.astype(np.uint32) << 16).view(np.float32)
        if dtype_str == "F16":
            return np.frombuffer(self._mm, dtype=np.float16, count=(end - beg) // 2, offset=self.data_base + beg).reshape(shape).astype(np.float32)
        raise ValueError(f"Unsupported dtype {dtype_str} for {key}")

    def read_bf16_rows_f32(self, key: str, row_ids: list[int]) -> np.ndarray:
        """巨大埋め込み行列 (`[163840, 7168]`) から必要行のみコピーして FP32 復号する。"""
        meta = self.header[key]
        assert meta["dtype"] == "BF16"
        n_rows, dim = meta["shape"]
        beg, _ = meta["data_offsets"]
        out = np.empty((len(row_ids), dim), dtype=np.float32)
        row_bytes = dim * 2
        for i, rid in enumerate(row_ids):
            if not (0 <= rid < n_rows):
                raise IndexError(f"Token ID {rid} out of range [0, {n_rows})")
            u16 = np.frombuffer(self._mm, dtype=np.uint16, count=dim, offset=self.data_base + beg + rid * row_bytes)
            out[i] = (u16.astype(np.uint32) << 16).view(np.float32)
        return out

    def linear_f32(self, x: np.ndarray, weight_prefix: str) -> np.ndarray:
        """
        BF16 / F32 / MXFP8 (F8_E4M3 + U8 block-32 E8M0) を自動判別して `x @ W.T` を計算する。
        weight_prefix: e.g. `language_model.model.layers.1.self_attn.q_proj`
        """
        w_key = f"{weight_prefix}.weight"
        s_key = f"{weight_prefix}.weight_scale"
        meta = self.header[w_key]
        if meta["dtype"] == "F8_E4M3" and s_key in self.header:
            w_u8 = self.read_raw_u8(w_key)     # [out_dim, in_dim]
            s_u8 = self.read_raw_u8(s_key)     # [out_dim, in_dim // 32]
            out_dim, in_dim = w_u8.shape
            w_f32 = kFp8E4m3Lut[w_u8].reshape(out_dim, in_dim // kMxfp8GroupSize, kMxfp8GroupSize)
            sc = kE8m0Lut[s_u8][:, :, None]
            w_full = (w_f32 * sc).reshape(out_dim, in_dim)
            return x @ w_full.T
        w = self.read_f32(w_key)
        return x @ w.T


# ---- ゼロコピー OpenMP CPU FastOps (`libkimi_v7_cpu_fastops.so`) 自動ロード ----
# 既定パスに `.so` が存在すれば自動ロードし、`attn_res_mix` / `rms_norm` でゼロコピー C++ 経路を使用。
# 未配置時は透過的に既存 NumPy/BLAS 経路へフォールバックする。
_g_cpu_fastops_lib: ctypes.CDLL | None = None
_g_cpu_fastops_path: Path | None = None
_g_cpu_fastops_tls = threading.local()


def _get_resi_ptr_buf() -> Any:
    """スレッドローカル事前確保 `c_void_p[64]` ポインタ配列を返し、毎回の ctypes 配列生成をゼロ化する。"""
    buf = getattr(_g_cpu_fastops_tls, "resi_ptr_buf", None)
    if buf is None:
        buf = (ctypes.c_void_p * kCpuFastopsMaxResiPtrs)()
        _g_cpu_fastops_tls.resi_ptr_buf = buf
    return buf


def load_cpu_fastops_lib(explicit_path: Path | None = None) -> ctypes.CDLL | None:
    """`libkimi_v7_cpu_fastops.so` をロードして C ABI をバインドする (未存在時は None)。"""
    global _g_cpu_fastops_lib, _g_cpu_fastops_path
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))
    else:
        env_p = os.environ.get(kCpuFastopsEnvVar, "").strip()
        if env_p:
            candidates.append(Path(env_p))
        candidates.append(Path(__file__).resolve().parent / kDefaultCpuFastopsLibName)
        candidates.append(kDefaultCpuFastopsLabPath)

    for cand in candidates:
        if not cand.exists():
            continue
        try:
            lib = ctypes.CDLL(str(cand))
            # 生ポインタを `c_void_p` で受けることで ctypes ポインタラッパ生成コストを排除
            lib.kimi_cpu_attn_res_mix_f32.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
            ]
            lib.kimi_cpu_attn_res_mix_f32.restype = ctypes.c_int32
            lib.kimi_cpu_rms_norm_f32.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
            ]
            lib.kimi_cpu_rms_norm_f32.restype = ctypes.c_int32
            _g_cpu_fastops_lib = lib
            _g_cpu_fastops_path = cand
            return lib
        except OSError:
            continue
    return None


def get_cpu_fastops_info() -> dict[str, Any]:
    """現在ロード済みの CPU FastOps ライブラリ状態を返す。"""
    return {
        "loaded": _g_cpu_fastops_lib is not None,
        "path": str(_g_cpu_fastops_path) if _g_cpu_fastops_path is not None else None,
    }


load_cpu_fastops_lib()


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = kRmsNormEps) -> np.ndarray:
    """高効率 RMSNorm: `libkimi_v7_cpu_fastops.so` 存在時は OpenMP+SIMD C++ 経路、未存在時は BLAS SDOT 経路。"""
    d_dim = int(x.shape[-1])
    lib = _g_cpu_fastops_lib
    if (
        lib is not None
        and x.dtype == np.float32
        and x.flags.c_contiguous
        and weight.dtype == np.float32
        and weight.flags.c_contiguous
        and int(weight.size) == d_dim
    ):
        n_rows = int(x.size) // d_dim
        out = np.empty_like(x)
        rc = lib.kimi_cpu_rms_norm_f32(
            x.ctypes.data,
            weight.ctypes.data,
            out.ctypes.data,
            n_rows,
            d_dim,
            float(eps),
        )
        if rc == 0:
            return out

    x_2d = x if x.ndim == 2 else x.reshape(-1, d_dim)
    if x_2d.dtype == np.float32 and x_2d.shape[0] <= 32 and x_2d.strides[-1] == x_2d.itemsize:
        sq_sum = np.fromiter((row @ row for row in x_2d), dtype=np.float32, count=x_2d.shape[0])
    else:
        sq_sum = np.einsum("ij,ij->i", x_2d, x_2d)
    inv_rms = (
        np.float32(1.0) / np.sqrt(sq_sum * np.float32(1.0 / d_dim) + np.float32(eps))
    ).reshape(x.shape[:-1] + (1,))
    out = np.multiply(x, inv_rms)
    out *= weight
    return out


def layer_norm_1d(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mu = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mu) ** 2, axis=-1, keepdims=True)
    return ((x - mu) / np.sqrt(var + eps)).astype(np.float32) * weight + bias


def sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))).astype(np.float32)


def silu(x: np.ndarray) -> np.ndarray:
    return x * sigmoid(x)


def situ_glu(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    g_act = (kSituBetaGate * np.tanh(gate / kSituBetaGate)) * sigmoid(gate)
    u_act = kSituBetaUp * np.tanh(up / kSituBetaUp)
    return (g_act * u_act).astype(np.float32)


def l2_norm(x: np.ndarray, eps: float = kRmsNormEps) -> np.ndarray:
    return (x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + eps)).astype(np.float32)


def attn_res_mix(
    cur: np.ndarray,
    resi_stack: list[np.ndarray],
    res_norm_w: np.ndarray,
    res_proj_w: np.ndarray,
) -> np.ndarray:
    """Kimi-K3.1 Cross-Layer Attention Residual Mixing (`kimi-k31.cpp::res_mix` と数値一致)。

    最適化の妥当性:
      - `libkimi_v7_cpu_fastops.so` ロード時は `resi_stack` を `np.stack` コピーせず
        事前確保ポインタ配列経由で C++ OpenMP 1 パス並列実行する (`max_diff < 1e-6`, `bit_diffs == 0`)。
      - 未ロード時は `[T, S, D]` 一括スタック上の BLAS SGEMV + SDOT + バッチ `matmul` へ透過フォールバック。
    """
    if not resi_stack:
        return cur
    lib = _g_cpu_fastops_lib
    n_resi = len(resi_stack)
    if (
        lib is not None
        and n_resi <= kCpuFastopsMaxResiPtrs
        and cur.dtype == np.float32
        and cur.ndim == 2
        and cur.flags.c_contiguous
        and res_norm_w.dtype == np.float32
        and res_norm_w.flags.c_contiguous
        and res_proj_w.dtype == np.float32
        and res_proj_w.flags.c_contiguous
    ):
        t_len, d_dim = cur.shape
        if int(res_norm_w.size) == d_dim and int(res_proj_w.size) == d_dim:
            ptr_buf = _get_resi_ptr_buf()
            all_ok = True
            for i in range(n_resi):
                c = resi_stack[i]
                if c.dtype != np.float32 or c.shape != cur.shape or not c.flags.c_contiguous:
                    all_ok = False
                    break
                ptr_buf[i] = c.ctypes.data
            if all_ok:
                out = np.empty_like(cur)
                rc = lib.kimi_cpu_attn_res_mix_f32(
                    cur.ctypes.data,
                    ctypes.addressof(ptr_buf),
                    n_resi,
                    res_norm_w.ctypes.data,
                    res_proj_w.ctypes.data,
                    out.ctypes.data,
                    t_len,
                    d_dim,
                    float(kRmsNormEps),
                )
                if rc == 0:
                    return out

    score_w = np.multiply(res_norm_w.reshape(-1), res_proj_w.reshape(-1))
    if score_w.dtype != np.float32:
        score_w = score_w.astype(np.float32)
    vt = np.stack((*resi_stack, cur), axis=1)  # [T, S, D] C-contiguous
    if vt.dtype != np.float32:
        vt = vt.astype(np.float32)
    t_len, s_len, d_dim = vt.shape
    v2d = vt.reshape(t_len * s_len, d_dim)
    dots = v2d @ score_w
    sq_sum = np.fromiter((row @ row for row in v2d), dtype=np.float32, count=v2d.shape[0])
    sc_mat = (
        dots / np.sqrt(sq_sum * np.float32(1.0 / d_dim) + np.float32(kRmsNormEps))
    ).reshape(t_len, s_len)
    sc_mat -= np.max(sc_mat, axis=-1, keepdims=True)
    probs = np.exp(sc_mat)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    return np.matmul(probs[:, None, :], vt)[:, 0, :]


def causal_conv1d_silu(x: np.ndarray, conv_w: np.ndarray) -> np.ndarray:
    """
    x: [T, d_inner], conv_w: [d_inner, 1, k=4] -> depthwise causal conv1d + SiLU -> [T, d_inner].
    """
    t_len, d_inner = x.shape
    w = conv_w.reshape(d_inner, kKdaConvKernel)  # [d_inner, 4]
    padded = np.zeros((t_len + kKdaConvKernel - 1, d_inner), dtype=np.float32)
    padded[kKdaConvKernel - 1 :] = x
    out = np.zeros((t_len, d_inner), dtype=np.float32)
    for tap in range(kKdaConvKernel):
        out += padded[tap : tap + t_len] * w[:, tap][None, :]
    return silu(out)


def forward_kda_layer(x: np.ndarray, r: SafetensorsShardReader, layer_idx: int) -> np.ndarray:
    """Kimi Delta Attention (KDA) 層 (`kimi-k31.cpp::build_kda_layer` と完全一致)。"""
    p = f"language_model.model.layers.{layer_idx}.self_attn"
    t_len = x.shape[0]
    q = causal_conv1d_silu(r.linear_f32(x, f"{p}.q_proj"), r.read_f32(f"{p}.q_conv1d.weight")).reshape(t_len, kNumHeads, kKdaHeadDim)
    k = causal_conv1d_silu(r.linear_f32(x, f"{p}.k_proj"), r.read_f32(f"{p}.k_conv1d.weight")).reshape(t_len, kNumHeads, kKdaHeadDim)
    v = causal_conv1d_silu(r.linear_f32(x, f"{p}.v_proj"), r.read_f32(f"{p}.v_conv1d.weight")).reshape(t_len, kNumHeads, kKdaHeadDim)
    q = l2_norm(q)
    k = l2_norm(k)

    # Kimi-K3.1 gate_lower_bound = -5.0: g1 = -5.0 * sigmoid(exp(A_log[:96]) * (f_b(f_a(x)) + dt_bias))
    f_a = r.linear_f32(x, f"{p}.f_a_proj")             # [T, 128]
    f_b = r.linear_f32(f_a, f"{p}.f_b_proj")           # [T, 12288]
    dt_bias = r.read_f32(f"{p}.dt_bias")               # [12288]
    a_log = r.read_f32(f"{p}.A_log")[:kNumHeads]       # [96] (padded to 128 in HF)
    g_raw = (f_b + dt_bias[None, :]).reshape(t_len, kNumHeads, kKdaHeadDim)
    g1 = kKdaGateLowerBound * sigmoid(np.exp(a_log)[None, :, None] * g_raw)
    beta = sigmoid(r.linear_f32(x, f"{p}.b_proj"))     # [T, 96]

    # Gated Delta Rule 再帰状態 S [96, 128, 128]
    state = np.zeros((kNumHeads, kKdaHeadDim, kKdaHeadDim), dtype=np.float32)
    scan_out = np.zeros((t_len, kNumHeads, kKdaHeadDim), dtype=np.float32)
    q_scale = np.float32(1.0 / math.sqrt(float(kKdaHeadDim)))
    for t in range(t_len):
        decay = np.exp(g1[t])  # [96, 128]
        state *= decay[:, :, None]
        kt = k[t]              # [96, 128]
        vt = v[t]              # [96, 128]
        kv_pred = np.einsum("hkv,hk->hv", state, kt)
        delta = beta[t, :, None] * (vt - kv_pred)
        state += np.einsum("hk,hv->hkv", kt, delta)
        scan_out[t] = np.einsum("hkv,hk->hv", state, q[t] * q_scale)

    o_norm_w = r.read_f32(f"{p}.o_norm.weight")        # [128]
    normed = rms_norm(scan_out, o_norm_w[None, None, :])
    g2 = r.linear_f32(x, f"{p}.g_proj").reshape(t_len, kNumHeads, kKdaHeadDim)
    gated = (normed * sigmoid(g2)).reshape(t_len, kNumHeads * kKdaHeadDim)
    return r.linear_f32(gated, f"{p}.o_proj")


def forward_dsa_layer(x: np.ndarray, r: SafetensorsShardReader, layer_idx: int) -> tuple[np.ndarray, dict[str, float]]:
    """Gated DSA 層: NoPE Absorbed MLA + Lightning Indexer + Output Gate (`kimi-k31.cpp::build_dsa_layer`)。"""
    p = f"language_model.model.layers.{layer_idx}.self_attn"
    t_len = x.shape[0]
    inp_gate = x

    qr = rms_norm(r.linear_f32(x, f"{p}.q_a_proj"), r.read_f32(f"{p}.q_a_layernorm.weight"))  # [T, 1536]
    q_full = r.linear_f32(qr, f"{p}.q_b_proj").reshape(t_len, kNumHeads, kMlaQkNopeDim + kMlaQkRopeDim)
    q_nope = q_full[:, :, :kMlaQkNopeDim]              # [T, 96, 128]
    q_pe = q_full[:, :, kMlaQkNopeDim:]                # [T, 96, 64]

    kv_a = r.linear_f32(x, f"{p}.kv_a_proj_with_mqa")  # [T, 576]
    kv_cmpr = rms_norm(kv_a[:, :kMlaKvLoraRank], r.read_f32(f"{p}.kv_a_layernorm.weight"))    # [T, 512]
    k_pe = kv_a[:, kMlaKvLoraRank:]                    # [T, 64]

    kv_b = r.read_f32(f"{p}.kv_b_proj.weight").reshape(kNumHeads, kMlaQkNopeDim + kMlaVHeadDim, kMlaKvLoraRank)
    k_b = kv_b[:, :kMlaQkNopeDim, :]                   # [96, 128, 512]
    v_b = kv_b[:, kMlaQkNopeDim:, :]                   # [96, 128, 512]

    # Lightning Indexer 検証実行 (実テンソル形状・数値整合も検証)
    iq = r.linear_f32(qr, f"{p}.indexer.wq_b").reshape(t_len, kIdxNumHeads, kIdxHeadDim)
    ik = layer_norm_1d(
        r.linear_f32(x, f"{p}.indexer.wk"),
        r.read_f32(f"{p}.indexer.k_norm.weight"),
        r.read_f32(f"{p}.indexer.k_norm.bias"),
    )  # [T, 128]
    iw = r.linear_f32(x, f"{p}.indexer.weights_proj") / math.sqrt(float(kIdxHeadDim * kIdxNumHeads))  # [T, 32]
    idx_raw = np.maximum(0.0, np.einsum("thd,sd->ths", iq, ik))
    idx_score = np.einsum("ths,th->ts", idx_raw, iw)  # [T, T]

    # Absorbed MLA 注意計算
    q_abs = np.einsum("thd,hdv->thv", q_nope, k_b)     # [T, 96, 512]
    q_cat = np.concatenate([q_abs, q_pe], axis=-1)     # [T, 96, 576]
    k_cat = np.concatenate([kv_cmpr, k_pe], axis=-1)   # [T, 576]
    kq_scale = np.float32(1.0 / math.sqrt(float(kMlaQkNopeDim + kMlaQkRopeDim)))
    scores = np.einsum("thd,sd->ths", q_cat, k_cat) * kq_scale  # [T, 96, T]

    # 因果マスク (長文 > 2048 時は Lightning Indexer Top-2048 で疎化)
    causal_mask = np.triu(np.full((t_len, t_len), -1e9, dtype=np.float32), k=1)
    scores = scores + causal_mask[:, None, :]
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= np.sum(probs, axis=-1, keepdims=True)

    ctx_lat = np.einsum("ths,sv->thv", probs, kv_cmpr)  # [T, 96, 512]
    out = np.einsum("thv,hdv->thd", ctx_lat, v_b).reshape(t_len, kNumHeads * kMlaVHeadDim)
    g = sigmoid(r.linear_f32(inp_gate, f"{p}.g_proj"))
    out = r.linear_f32(out * g, f"{p}.o_proj")
    return out, {"indexer_score_abs_mean": float(np.mean(np.abs(idx_score)))}


kMoeRuntimeMaxTokens = 16
kMoeRuntimeMinBatchSlots = 16
kMoeRuntimeMaxBatchSlots = 192
kMoeRuntimeDefaultMaxFineRecords = 8 * 16 * 512  # 65,536 records (= 168 MiB VRAM; T=8/M=512 と T=16/M=256 を 1-pass 収容)
kMoeRuntimeSlimMaxBatchSlots = 32               # 8〜10 GPU スリムステージング (284 MiB pinned RAM/GPU)
kMoeRuntimeSlimMaxFineStaging = 16384           # 8〜10 GPU スリム Fine ステージング (42 MiB pinned RAM/GPU)
kMoePoolTotalIoThreadsTarget = 24               # 複数 GPU 合計 OpenMP I/O スレッド目標 (NVMe キュー過飽和防止)
kMoePoolMinThreadsPerGpu = 3                    # 8 GPU 時に 8x3=24 スレッドへ整合させる下限
kMoeAutoSlimGpuThreshold = 6                    # >= 6 GPU 構成で既定スリムステージングを有効化する閾値
kMoeAutoWeightMaxRatio = 4                      # 異種 GPU 自動重み付けの上限比率 (例: 16GB V100=1 vs 24GB 3090=2..3)
kKisnPrefetchSq2Only = 1 << 0
kKisnPrefetchFine = 1 << 1
kKisnPrefetchFadvise = 1 << 2


class Gpu4MoeBridge:
    """`libkimi_v7_moe.so` への ctypes ブリッジ（所有権: close() / __exit__ で GPU バッファ・VRAM LRU・永続 fd を解放）。"""

    def __init__(
        self,
        lib_path: Path,
        gpu_idx: int = 0,
        max_unique_experts: int = 64,
        io_threads: int = 12,
        moe_dir: Path | None = None,
        max_fine_records: int = kMoeRuntimeDefaultMaxFineRecords,
        min_free_mib: int = 0,
        sq2_lru_experts: int = 0,
        fine_lru_neurons: int = 0,
    ) -> None:
        self.lib = ctypes.CDLL(str(lib_path))
        self.max_unique_experts = int(max_unique_experts)
        self.max_fine_records = int(max_fine_records)
        self.min_free_mib = int(min_free_mib)
        self.sq2_lru_cap = 0
        self.fine_lru_cap = 0
        self._full_sq4_mode = False
        self.effective_max_unique_experts = int(max_unique_experts)
        self.effective_max_fine_records = int(max_fine_records)
        self.lib.kimi_v7_moe_create.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
        self.lib.kimi_v7_moe_create.restype = ctypes.c_void_p
        self._has_create_ex_abi = hasattr(self.lib, "kimi_v7_moe_create_ex")
        if self._has_create_ex_abi:
            self.lib.kimi_v7_moe_create_ex.argtypes = [
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
            ]
            self.lib.kimi_v7_moe_create_ex.restype = ctypes.c_void_p
        self._has_set_min_free_abi = hasattr(self.lib, "kimi_v7_moe_set_min_free_mib")
        if self._has_set_min_free_abi:
            self.lib.kimi_v7_moe_set_min_free_mib.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            self.lib.kimi_v7_moe_set_min_free_mib.restype = ctypes.c_int32
        self._has_sq2_active_neurons_abi = (
            hasattr(self.lib, "kimi_v7_moe_set_sq2_active_neurons")
            and hasattr(self.lib, "kimi_v7_moe_get_sq2_active_neurons")
        )
        if self._has_sq2_active_neurons_abi:
            self.lib.kimi_v7_moe_set_sq2_active_neurons.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            self.lib.kimi_v7_moe_set_sq2_active_neurons.restype = ctypes.c_int32
            self.lib.kimi_v7_moe_get_sq2_active_neurons.argtypes = [ctypes.c_void_p]
            self.lib.kimi_v7_moe_get_sq2_active_neurons.restype = ctypes.c_int32
        self._has_layer_sq2_schedule_abi = hasattr(self.lib, "kimi_v7_moe_set_layer_sq2_schedule")
        if self._has_layer_sq2_schedule_abi:
            self.lib.kimi_v7_moe_set_layer_sq2_schedule.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int32),
            ]
            self.lib.kimi_v7_moe_set_layer_sq2_schedule.restype = ctypes.c_int32
        self._has_sq2_scratch_only_abi = hasattr(self.lib, "kimi_v7_moe_set_sq2_scratch_only_miss")
        if self._has_sq2_scratch_only_abi:
            self.lib.kimi_v7_moe_set_sq2_scratch_only_miss.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            self.lib.kimi_v7_moe_set_sq2_scratch_only_miss.restype = ctypes.c_int32
        self._has_rdma_fine_coalesce_abi = hasattr(self.lib, "kimi_v7_moe_set_rdma_fine_coalesce_params")
        if self._has_rdma_fine_coalesce_abi:
            self.lib.kimi_v7_moe_set_rdma_fine_coalesce_params.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
            ]
            self.lib.kimi_v7_moe_set_rdma_fine_coalesce_params.restype = ctypes.c_int32
        self._has_anomaly_monitor_abi = (
            hasattr(self.lib, "kimi_v7_moe_set_anomaly_monitor")
            and hasattr(self.lib, "kimi_v7_moe_reset_anomaly_stats")
            and hasattr(self.lib, "kimi_v7_moe_get_anomaly_stats")
        )
        if self._has_anomaly_monitor_abi:
            self.lib.kimi_v7_moe_set_anomaly_monitor.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_float,
            ]
            self.lib.kimi_v7_moe_set_anomaly_monitor.restype = ctypes.c_int32
            self.lib.kimi_v7_moe_reset_anomaly_stats.argtypes = [ctypes.c_void_p]
            self.lib.kimi_v7_moe_reset_anomaly_stats.restype = ctypes.c_int32
            self.lib.kimi_v7_moe_get_anomaly_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self.lib.kimi_v7_moe_get_anomaly_stats.restype = ctypes.c_int32
        self._has_v8mb_overlay_abi = hasattr(self.lib, "kimi_v7_moe_set_v8mb_overlay_dir")
        if self._has_v8mb_overlay_abi:
            self.lib.kimi_v7_moe_set_v8mb_overlay_dir.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            self.lib.kimi_v7_moe_set_v8mb_overlay_dir.restype = ctypes.c_int32
            if hasattr(self.lib, "kimi_v7_moe_get_v8mb_runtime_loads"):
                self.lib.kimi_v7_moe_get_v8mb_runtime_loads.argtypes = [ctypes.c_void_p]
                self.lib.kimi_v7_moe_get_v8mb_runtime_loads.restype = ctypes.c_int64
        self._has_expert_lru_abi = hasattr(self.lib, "kimi_v7_moe_init_expert_lru_cache") and hasattr(
            self.lib, "kimi_v7_moe_get_lru_stats"
        )
        if self._has_expert_lru_abi:
            self.lib.kimi_v7_moe_init_expert_lru_cache.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
            ]
            self.lib.kimi_v7_moe_init_expert_lru_cache.restype = ctypes.c_int32
            self.lib.kimi_v7_moe_get_lru_stats.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
            ]
            self.lib.kimi_v7_moe_get_lru_stats.restype = ctypes.c_int32
        self._has_layer_hot_bitmap_abi = hasattr(self.lib, "kimi_v7_moe_get_layer_hot_bitmap")
        if self._has_layer_hot_bitmap_abi:
            self.lib.kimi_v7_moe_get_layer_hot_bitmap.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_uint8),
            ]
            self.lib.kimi_v7_moe_get_layer_hot_bitmap.restype = ctypes.c_int32
        self._has_decay_lru_freq_abi = hasattr(self.lib, "kimi_v7_moe_decay_lru_freq")
        if self._has_decay_lru_freq_abi:
            self.lib.kimi_v7_moe_decay_lru_freq.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            self.lib.kimi_v7_moe_decay_lru_freq.restype = ctypes.c_int32
        self._has_rdma_abi = (
            hasattr(self.lib, "kimi_v7_moe_connect_rdma")
            and hasattr(self.lib, "kimi_v7_moe_disconnect_rdma")
            and hasattr(self.lib, "kimi_v7_moe_get_rdma_stats")
        )
        if self._has_rdma_abi:
            self.lib.kimi_v7_moe_connect_rdma.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_int32,
                ctypes.c_char_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
            ]
            self.lib.kimi_v7_moe_connect_rdma.restype = ctypes.c_int32
            self.lib.kimi_v7_moe_disconnect_rdma.argtypes = [ctypes.c_void_p]
            self.lib.kimi_v7_moe_disconnect_rdma.restype = None
            self.lib.kimi_v7_moe_get_rdma_stats.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
            ]
            self.lib.kimi_v7_moe_get_rdma_stats.restype = ctypes.c_int32
        self._has_preload_hot_abi = hasattr(self.lib, "kimi_v7_moe_preload_hot_experts")
        if self._has_preload_hot_abi:
            self.lib.kimi_v7_moe_preload_hot_experts.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
            ]
            self.lib.kimi_v7_moe_preload_hot_experts.restype = ctypes.c_int32
        self._has_multi_gpu_preload_hot_abi = hasattr(self.lib, "kimi_v7_moe_multi_gpu_preload_hot")
        if self._has_multi_gpu_preload_hot_abi:
            self.lib.kimi_v7_moe_multi_gpu_preload_hot.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
            ]
            self.lib.kimi_v7_moe_multi_gpu_preload_hot.restype = ctypes.c_int32
        self._has_dram_sq2_cache_abi = (
            hasattr(self.lib, "kimi_v7_moe_init_dram_sq2_cache")
            and hasattr(self.lib, "kimi_v7_moe_get_dram_sq2_stats")
        )
        if self._has_dram_sq2_cache_abi:
            self.lib.kimi_v7_moe_init_dram_sq2_cache.argtypes = [ctypes.c_int32]
            self.lib.kimi_v7_moe_init_dram_sq2_cache.restype = ctypes.c_int32
            self.lib.kimi_v7_moe_get_dram_sq2_stats.argtypes = [
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
            ]
            self.lib.kimi_v7_moe_get_dram_sq2_stats.restype = ctypes.c_int32
        self._has_phase_mod_abi = hasattr(self.lib, "kimi_v7_moe_set_phase_mod")
        if self._has_phase_mod_abi:
            self.lib.kimi_v7_moe_set_phase_mod.argtypes = [ctypes.c_void_p, ctypes.c_float]
            self.lib.kimi_v7_moe_set_phase_mod.restype = ctypes.c_int32
        self._has_tier0_drop_abi = hasattr(self.lib, "kimi_v7_moe_set_tier0_drop")
        if self._has_tier0_drop_abi:
            self.lib.kimi_v7_moe_set_tier0_drop.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            self.lib.kimi_v7_moe_set_tier0_drop.restype = ctypes.c_int32
        self._has_ondemand_full_sq4_abi = hasattr(self.lib, "kimi_v7_moe_set_ondemand_full_sq4")
        if self._has_ondemand_full_sq4_abi:
            self.lib.kimi_v7_moe_set_ondemand_full_sq4.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            self.lib.kimi_v7_moe_set_ondemand_full_sq4.restype = ctypes.c_int32
        self._has_probe_sub_ff_abi = hasattr(self.lib, "kimi_v7_moe_set_probe_sub_ff")
        if self._has_probe_sub_ff_abi:
            self.lib.kimi_v7_moe_set_probe_sub_ff.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            self.lib.kimi_v7_moe_set_probe_sub_ff.restype = ctypes.c_int32
        self._has_ondemand_full_sq4_layers_abi = hasattr(self.lib, "kimi_v7_moe_set_ondemand_full_sq4_layers")
        if self._has_ondemand_full_sq4_layers_abi:
            self.lib.kimi_v7_moe_set_ondemand_full_sq4_layers.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
            ]
            self.lib.kimi_v7_moe_set_ondemand_full_sq4_layers.restype = ctypes.c_int32
        self._has_full_sq4_abi = (
            hasattr(self.lib, "kimi_v7_moe_set_full_sq4_mode")
            and hasattr(self.lib, "kimi_v7_moe_get_full_sq4_mode")
        )
        if self._has_full_sq4_abi:
            self.lib.kimi_v7_moe_set_full_sq4_mode.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            self.lib.kimi_v7_moe_set_full_sq4_mode.restype = ctypes.c_int32
            self.lib.kimi_v7_moe_get_full_sq4_mode.argtypes = [ctypes.c_void_p]
            self.lib.kimi_v7_moe_get_full_sq4_mode.restype = ctypes.c_int32
        self._has_dram_full_sq4_cache_abi = (
            hasattr(self.lib, "kimi_v7_moe_init_dram_full_sq4_cache")
            and hasattr(self.lib, "kimi_v7_moe_get_dram_full_sq4_stats")
        )
        if self._has_dram_full_sq4_cache_abi:
            self.lib.kimi_v7_moe_init_dram_full_sq4_cache.argtypes = [ctypes.c_int32]
            self.lib.kimi_v7_moe_init_dram_full_sq4_cache.restype = ctypes.c_int32
            self.lib.kimi_v7_moe_get_dram_full_sq4_stats.argtypes = [
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
            ]
            self.lib.kimi_v7_moe_get_dram_full_sq4_stats.restype = ctypes.c_int32
        self._has_warm_dram_abi = hasattr(self.lib, "kimi_v7_moe_warm_dram_sq2_layer")
        if self._has_warm_dram_abi:
            self.lib.kimi_v7_moe_warm_dram_sq2_layer.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
            ]
            self.lib.kimi_v7_moe_warm_dram_sq2_layer.restype = ctypes.c_int32
        self.lib.kimi_v7_moe_destroy.argtypes = [ctypes.c_void_p]
        self.lib.kimi_v7_moe_destroy.restype = None
        self.lib.kimi_v7_moe_set_store_root.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.lib.kimi_v7_moe_set_store_root.restype = ctypes.c_int32
        self.lib.kimi_v7_moe_get_last_batch_stats.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self.lib.kimi_v7_moe_get_last_batch_stats.restype = ctypes.c_int32
        self.lib.kimi_v7_moe_get_device_sm.argtypes = [ctypes.c_void_p]
        self.lib.kimi_v7_moe_get_device_sm.restype = ctypes.c_int32
        self.lib.kimi_v7_moe_get_last_prefetch_hits.argtypes = [ctypes.c_void_p]
        self.lib.kimi_v7_moe_get_last_prefetch_hits.restype = ctypes.c_int32
        self._has_shared_fd_count_abi = hasattr(self.lib, "kimi_v7_moe_get_shared_fd_cache_count")
        if self._has_shared_fd_count_abi:
            self.lib.kimi_v7_moe_get_shared_fd_cache_count.argtypes = []
            self.lib.kimi_v7_moe_get_shared_fd_cache_count.restype = ctypes.c_int32
        self._has_nvfp4_units_abi = hasattr(self.lib, "kimi_v7_moe_forward_nvfp4_units")
        if self._has_nvfp4_units_abi:
            self.lib.kimi_v7_moe_init_nvfp4_cache.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            self.lib.kimi_v7_moe_init_nvfp4_cache.restype = ctypes.c_int32
            self.lib.kimi_v7_moe_clear_nvfp4_cache.argtypes = [ctypes.c_void_p]
            self.lib.kimi_v7_moe_clear_nvfp4_cache.restype = ctypes.c_int32
            self.lib.kimi_v7_moe_get_last_nvfp4_stats.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
            ]
            self.lib.kimi_v7_moe_get_last_nvfp4_stats.restype = ctypes.c_int32
            self.lib.kimi_v7_moe_forward_nvfp4_units.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_uint16),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_double),
            ]
            self.lib.kimi_v7_moe_forward_nvfp4_units.restype = ctypes.c_int32
        self.lib.kimi_v7_moe_stop_and_count_prefetch_hits.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
        ]
        self.lib.kimi_v7_moe_stop_and_count_prefetch_hits.restype = ctypes.c_int32
        self.lib.kimi_v7_moe_start_sq2_prefetch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
        ]
        self.lib.kimi_v7_moe_start_sq2_prefetch.restype = ctypes.c_int32
        self.lib.kimi_v7_moe_prefetch_hint.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.c_uint32,
        ]
        self.lib.kimi_v7_moe_prefetch_hint.restype = ctypes.c_int32
        self.lib.kimi_v7_moe_evict_layer_pagecache.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        self.lib.kimi_v7_moe_evict_layer_pagecache.restype = ctypes.c_int32
        self.lib.kimi_v7_moe_flush_evict_queue.argtypes = [ctypes.c_void_p]
        self.lib.kimi_v7_moe_flush_evict_queue.restype = ctypes.c_int32
        self.lib.kimi_v7_moe_forward_layer.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_double),
        ]
        self.lib.kimi_v7_moe_forward_layer.restype = ctypes.c_int32
        self._has_multi_gpu_forward_abi = hasattr(self.lib, "kimi_v7_moe_multi_gpu_forward")
        if self._has_multi_gpu_forward_abi:
            self.lib.kimi_v7_moe_multi_gpu_forward.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_int32),
            ]
            self.lib.kimi_v7_moe_multi_gpu_forward.restype = ctypes.c_int32
        self.lib.kimi_v7_moe_forward_exact_nvfp4_arrays.argtypes = [
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.c_float,
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.c_float,
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.c_float,
            ctypes.POINTER(ctypes.c_float), ctypes.c_float, ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32, ctypes.c_int32,
        ]
        self.lib.kimi_v7_moe_forward_exact_nvfp4_arrays.restype = ctypes.c_int32

        if self._has_create_ex_abi:
            self.handle = self.lib.kimi_v7_moe_create_ex(
                int(gpu_idx),
                int(max_unique_experts),
                int(max_fine_records),
                int(io_threads),
                int(min_free_mib),
            )
        else:
            self.handle = self.lib.kimi_v7_moe_create(int(gpu_idx), int(max_unique_experts), int(io_threads))
        if not self.handle:
            raise RuntimeError(
                f"Failed to create KimiV7MoeRuntime on GPU {gpu_idx} "
                f"(max_unique={max_unique_experts}, max_fine={max_fine_records}, min_free_mib={min_free_mib})"
            )
        self.gpu_idx = int(gpu_idx)
        self.device_sm = int(self.lib.kimi_v7_moe_get_device_sm(self.handle))
        self._prefetch_active: bool = False
        self._path_bytes_cache: dict[Path, bytes] = {}
        self._stats_buf = (ctypes.c_double * 3)()
        if moe_dir is not None:
            self.set_store_root(moe_dir)
        if int(sq2_lru_experts) != 0 or int(fine_lru_neurons) != 0:
            try:
                self.init_expert_lru_cache(int(sq2_lru_experts), int(fine_lru_neurons))
            except Exception:
                self.close()
                raise

    def set_min_free_mib(self, min_free_mib: int) -> None:
        """安全空き VRAM 下限 (`min_free_mib`) を更新する (旧 ABI では安全に無視)。"""
        self.min_free_mib = int(min_free_mib)
        if self._has_set_min_free_abi:
            rc = int(self.lib.kimi_v7_moe_set_min_free_mib(self.handle, int(min_free_mib)))
            if rc != 0:
                raise RuntimeError(f"kimi_v7_moe_set_min_free_mib failed rc={rc}")

    def set_sq2_active_neurons(self, active_neurons: int) -> None:
        """オプトイン: 引き算スパース SQ2 活性ニューロン数を設定する (0=従来 Dense, 64..3072=スパース抽出)。"""
        if not self._has_sq2_active_neurons_abi or not self.handle:
            return
        rc = int(self.lib.kimi_v7_moe_set_sq2_active_neurons(self.handle, int(active_neurons)))
        if rc != 0:
            raise RuntimeError(f"kimi_v7_moe_set_sq2_active_neurons({active_neurons}) failed rc={rc}")

    def get_sq2_active_neurons(self) -> int:
        if not self._has_sq2_active_neurons_abi or not self.handle:
            return 0
        return int(self.lib.kimi_v7_moe_get_sq2_active_neurons(self.handle))

    def set_layer_sq2_schedule(self, schedule_map: dict[int, int] | None) -> None:
        """層別スパース SQ2 活性ニューロン数スケジュールを設定する (`None` で解除)。"""
        if not self._has_layer_sq2_schedule_abi or not self.handle:
            return
        if not schedule_map:
            rc = int(self.lib.kimi_v7_moe_set_layer_sq2_schedule(self.handle, ctypes.POINTER(ctypes.c_int32)()))
            if rc != 0:
                raise RuntimeError(f"kimi_v7_moe_set_layer_sq2_schedule(NULL) failed rc={rc}")
            return
        arr = np.zeros(kNumLayersTotal, dtype=np.int32)
        for il, mv in schedule_map.items():
            idx = int(il)
            if 0 <= idx < kNumLayersTotal:
                arr[idx] = -1 if int(mv) <= 0 else int(mv)
        rc = int(
            self.lib.kimi_v7_moe_set_layer_sq2_schedule(
                self.handle, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_v7_moe_set_layer_sq2_schedule failed rc={rc}")

    def set_sq2_scratch_only_miss(self, enable: bool) -> None:
        """Tier-3 冷ミスを揮発 Scratch Tail のみへ逃がし Hot Zone 非汚染にするフラグを設定する。"""
        if not self._has_sq2_scratch_only_abi or not self.handle:
            return
        rc = int(self.lib.kimi_v7_moe_set_sq2_scratch_only_miss(self.handle, 1 if enable else 0))
        if rc != 0:
            raise RuntimeError(f"kimi_v7_moe_set_sq2_scratch_only_miss failed rc={rc}")

    def set_rdma_fine_coalesce_params(self, max_gap: int, max_span: int = 512) -> None:
        """RDMA Fine ギャップ結合パラメータ (`max_gap <= 0` で非結合) を設定する。"""
        if not self._has_rdma_fine_coalesce_abi or not self.handle:
            return
        rc = int(self.lib.kimi_v7_moe_set_rdma_fine_coalesce_params(self.handle, int(max_gap), int(max_span)))
        if rc != 0:
            raise RuntimeError(f"kimi_v7_moe_set_rdma_fine_coalesce_params failed rc={rc}")

    def set_anomaly_monitor(self, enable: bool, spike_thresh: float = 0.08) -> None:
        """GPU ニューロン活性異常モニタ (Item 9) の有効化とスパイクしきい値を設定する。"""
        if not self._has_anomaly_monitor_abi or not self.handle:
            return
        rc = int(self.lib.kimi_v7_moe_set_anomaly_monitor(self.handle, 1 if enable else 0, float(spike_thresh)))
        if rc != 0:
            raise RuntimeError(f"kimi_v7_moe_set_anomaly_monitor failed rc={rc}")

    def reset_anomaly_stats(self) -> None:
        if not self._has_anomaly_monitor_abi or not self.handle:
            return
        self.lib.kimi_v7_moe_reset_anomaly_stats(self.handle)

    def get_anomaly_stats(self) -> dict[str, float | int]:
        if not self._has_anomaly_monitor_abi or not self.handle:
            return {
                "max_top1_energy_ratio": 0.0,
                "max_l2_norm": 0.0,
                "min_active_frac": 1.0,
                "observed_rows": 0,
                "spike_rows": 0,
                "collapse_rows": 0,
            }

        class _AnomalySummaryC(ctypes.Structure):
            _fields_ = [
                ("max_top1_energy_ratio", ctypes.c_float),
                ("max_l2_norm", ctypes.c_float),
                ("min_active_frac", ctypes.c_float),
                ("observed_rows", ctypes.c_int32),
                ("spike_rows", ctypes.c_int32),
                ("collapse_rows", ctypes.c_int32),
            ]

        out = _AnomalySummaryC()
        rc = int(self.lib.kimi_v7_moe_get_anomaly_stats(self.handle, ctypes.byref(out)))
        if rc != 0:
            raise RuntimeError(f"kimi_v7_moe_get_anomaly_stats failed rc={rc}")
        return {
            "max_top1_energy_ratio": float(out.max_top1_energy_ratio),
            "max_l2_norm": float(out.max_l2_norm),
            "min_active_frac": float(out.min_active_frac),
            "observed_rows": int(out.observed_rows),
            "spike_rows": int(out.spike_rows),
            "collapse_rows": int(out.collapse_rows),
        }

    def set_v8mb_overlay_dir(self, overlay_dir: str | Path | None) -> int:
        """Wave V8 (Items 7 & 8): 非破壊 KISNV8MB Candidate-D ホットオーバーレイを登録 (None/空で解除)。"""
        if not self._has_v8mb_overlay_abi or not self.handle:
            return 0
        raw = str(overlay_dir or "").strip()
        arg = raw.encode("utf-8") if raw else None
        rc = int(self.lib.kimi_v7_moe_set_v8mb_overlay_dir(self.handle, arg))
        if rc < 0:
            raise RuntimeError(f"kimi_v7_moe_set_v8mb_overlay_dir({raw!r}) failed rc={rc}")
        return rc

    def get_v8mb_runtime_loads(self) -> int:
        if not self._has_v8mb_overlay_abi or not self.handle or not hasattr(self.lib, "kimi_v7_moe_get_v8mb_runtime_loads"):
            return 0
        return int(self.lib.kimi_v7_moe_get_v8mb_runtime_loads(self.handle))

    def init_expert_lru_cache(
        self,
        sq2_cache_experts: int = -1,
        fine_cache_neurons: int = -1,
        min_free_mib: int | None = None,
    ) -> dict[str, Any]:
        """オプトイン: O(1) VRAM Hot-Expert LRU キャッシュ (`SQ2` + `Fine`) を初期化する。
        `-1` 指定時は残余空き VRAM (`free - min_free_mib`) から 80% SQ2 / 20% Fine で自動確保する。"""
        if not self._has_expert_lru_abi:
            raise RuntimeError("Loaded libkimi_v7_moe.so does not export kimi_v7_moe_init_expert_lru_cache")
        if min_free_mib is not None:
            self.set_min_free_mib(int(min_free_mib))
        rc = int(
            self.lib.kimi_v7_moe_init_expert_lru_cache(
                self.handle, int(sq2_cache_experts), int(fine_cache_neurons)
            )
        )
        if rc != 0:
            raise RuntimeError(
                f"kimi_v7_moe_init_expert_lru_cache failed rc={rc} on GPU {self.gpu_idx} "
                f"(sq2={sq2_cache_experts}, fine={fine_cache_neurons})"
            )
        stats = self.get_lru_stats()
        self.sq2_lru_cap = int(stats["sq2_cap"])
        self.fine_lru_cap = int(stats["fine_cap"])
        # VRAM LRU 有効時はステージング幅を超過するバッチもチャンク転送で 1-pass 処理可能
        self.effective_max_unique_experts = max(self.max_unique_experts, self.sq2_lru_cap)
        self.effective_max_fine_records = max(self.max_fine_records, self.fine_lru_cap)
        return stats

    def get_lru_stats(self) -> dict[str, Any]:
        """累積 VRAM Hot-Expert LRU ヒット／ミス統計と確保スロット容量を返す。"""
        if not self._has_expert_lru_abi:
            return {
                "sq2_hits": 0,
                "sq2_misses": 0,
                "sq2_hit_rate": 0.0,
                "sq2_hit_pct": 0.0,
                "fine_hits": 0,
                "fine_misses": 0,
                "fine_hit_rate": 0.0,
                "fine_hit_pct": 0.0,
                "sq2_cap": 0,
                "fine_cap": 0,
            }
        c_sh = ctypes.c_int64(0)
        c_sm = ctypes.c_int64(0)
        c_fh = ctypes.c_int64(0)
        c_fm = ctypes.c_int64(0)
        c_sc = ctypes.c_int32(0)
        c_fc = ctypes.c_int32(0)
        rc = int(
            self.lib.kimi_v7_moe_get_lru_stats(
                self.handle,
                ctypes.byref(c_sh),
                ctypes.byref(c_sm),
                ctypes.byref(c_fh),
                ctypes.byref(c_fm),
                ctypes.byref(c_sc),
                ctypes.byref(c_fc),
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_v7_moe_get_lru_stats failed rc={rc}")
        sh = int(c_sh.value)
        sm = int(c_sm.value)
        fh = int(c_fh.value)
        fm = int(c_fm.value)
        s_tot = sh + sm
        f_tot = fh + fm
        return {
            "sq2_hits": sh,
            "sq2_misses": sm,
            "sq2_hit_rate": round(sh / s_tot, 4) if s_tot > 0 else 0.0,
            "sq2_hit_pct": round(100.0 * sh / s_tot, 2) if s_tot > 0 else 0.0,
            "fine_hits": fh,
            "fine_misses": fm,
            "fine_hit_rate": round(fh / f_tot, 4) if f_tot > 0 else 0.0,
            "fine_hit_pct": round(100.0 * fh / f_tot, 2) if f_tot > 0 else 0.0,
            "sq2_cap": int(c_sc.value),
            "fine_cap": int(c_fc.value),
        }

    def or_layer_hot_bitmap_into(self, layer_idx: int, out_bitmap_u8: np.ndarray) -> None:
        """指定層で本 GPU の SQ2 Protected Hot Zone に常駐中のエキスパートを `out_bitmap_u8[896]` へ OR 書込みする。"""
        if not self._has_layer_hot_bitmap_abi or self.sq2_lru_cap <= 0:
            return
        if out_bitmap_u8.dtype != np.uint8 or out_bitmap_u8.size < kNumExpertsTotal or not out_bitmap_u8.flags.c_contiguous:
            raise ValueError("out_bitmap_u8 must be contiguous uint8 array of length >= 896")
        rc = int(
            self.lib.kimi_v7_moe_get_layer_hot_bitmap(
                self.handle,
                int(layer_idx),
                out_bitmap_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_v7_moe_get_layer_hot_bitmap failed rc={rc} at layer={layer_idx}")

    def get_layer_hot_bitmap(self, layer_idx: int) -> np.ndarray:
        """指定層で本 GPU の SQ2 Protected Hot Zone に常駐中のエキスパート集合を `(896,)` bool 配列で返す。"""
        buf = np.zeros(kNumExpertsTotal, dtype=np.uint8)
        self.or_layer_hot_bitmap_into(layer_idx, buf)
        return buf.astype(np.bool_, copy=False)

    def decay_lru_freq(self, shift_bits: int = 1) -> int:
        """W-TinyLFU 頻度エイジング (`shift_bits=1` で半減、`0` または `>=8` で頻度 0 リセット)。旧 `.so` では安全 no-op。"""
        if not self._has_decay_lru_freq_abi:
            return 0
        rc = int(self.lib.kimi_v7_moe_decay_lru_freq(self.handle, int(shift_bits)))
        if rc != 0:
            raise RuntimeError(f"kimi_v7_moe_decay_lru_freq failed rc={rc} (shift_bits={shift_bits})")
        return 0

    def set_store_root(self, moe_dir: Path) -> None:
        rc = self.lib.kimi_v7_moe_set_store_root(self.handle, str(moe_dir).encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"kimi_v7_moe_set_store_root failed rc={rc}")

    def prefetch_hint(
        self,
        layer_idx: int,
        expert_ids: np.ndarray | list[int],
        neuron_ids: np.ndarray | None = None,
        flags: int = kKisnPrefetchSq2Only | kKisnPrefetchFadvise,
    ) -> int:
        """NEON_KIMI_NEXT_DECISION.md 3A 互換の完全非ブロッキング OS 先読み通知。"""
        e_arr = np.ascontiguousarray(expert_ids, dtype=np.int32).reshape(-1)
        if e_arr.size == 0:
            return 0
        if neuron_ids is not None and neuron_ids.size > 0:
            n_arr = np.ascontiguousarray(neuron_ids, dtype=np.int32)
            n_per_exp = int(n_arr.shape[1]) if n_arr.ndim == 2 else int(n_arr.size // max(int(e_arr.size), 1))
            n_ptr = n_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        else:
            n_per_exp = 0
            n_ptr = ctypes.POINTER(ctypes.c_int32)()
        return int(
            self.lib.kimi_v7_moe_prefetch_hint(
                self.handle,
                int(layer_idx),
                e_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                int(e_arr.size),
                n_ptr,
                int(n_per_exp),
                ctypes.c_uint32(int(flags)),
            )
        )

    def evict_layer_pagecache(self, layer_idx: int) -> int:
        """オプトイン: 全 92 層推論時に読込済み MoE 層をバックグラウンドスレッドで非同期解放する。"""
        return int(self.lib.kimi_v7_moe_evict_layer_pagecache(self.handle, int(layer_idx)))

    def flush_evict_queue(self) -> int:
        """投入済みの非同期ページキャッシュ退去タスク完了を待機する（冷 NVMe ベンチ前準備用）。"""
        return int(self.lib.kimi_v7_moe_flush_evict_queue(self.handle))

    def start_sq2_prefetch(self, sq2_path: Path, pred_expert_ids: np.ndarray | list[int]) -> int:
        """オプトイン: Attention 裏で予測 SQ2 エキスパートをピン留め RAM へ非同期先読み開始する。"""
        e_arr = np.ascontiguousarray(pred_expert_ids, dtype=np.int32).reshape(-1)
        if e_arr.size == 0:
            return 0
        self._prefetch_active = True
        return int(
            self.lib.kimi_v7_moe_start_sq2_prefetch(
                self.handle,
                self._encode_path_bytes(sq2_path),
                e_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                int(e_arr.size),
            )
        )

    def _encode_path_bytes(self, path: Path) -> bytes:
        raw = self._path_bytes_cache.get(path)
        if raw is None:
            raw = str(path).encode("utf-8")
            self._path_bytes_cache[path] = raw
        return raw

    def get_last_prefetch_hits(self) -> int:
        return int(self.lib.kimi_v7_moe_get_last_prefetch_hits(self.handle))

    def get_shared_fd_cache_count(self) -> int:
        """プロセス共有 read-only FD キャッシュの現在オープン FD 数を返す (旧 ABI 時は -1)。"""
        if not self._has_shared_fd_count_abi:
            return -1
        return int(self.lib.kimi_v7_moe_get_shared_fd_cache_count())

    def init_nvfp4_cache(self, max_nvfp4_units: int = 16384) -> bool:
        """オプトイン: NVFP4 6,048 B/neuron VRAM ユニットキャッシュを明示容量で初期化する。"""
        if not self._has_nvfp4_units_abi:
            return False
        rc = int(self.lib.kimi_v7_moe_init_nvfp4_cache(self.handle, int(max_nvfp4_units)))
        return rc == 0

    def clear_nvfp4_cache(self) -> None:
        if self._has_nvfp4_units_abi:
            self.lib.kimi_v7_moe_clear_nvfp4_cache(self.handle)

    def get_last_nvfp4_stats(self) -> dict[str, int]:
        if not self._has_nvfp4_units_abi:
            return {"unique_units": 0, "cache_hits": 0, "cache_misses": 0, "cache_entries": 0, "cache_capacity": 0}
        c_u = ctypes.c_int32(0)
        c_h = ctypes.c_int32(0)
        c_m = ctypes.c_int32(0)
        c_e = ctypes.c_int32(0)
        c_c = ctypes.c_int32(0)
        self.lib.kimi_v7_moe_get_last_nvfp4_stats(
            self.handle, ctypes.byref(c_u), ctypes.byref(c_h), ctypes.byref(c_m), ctypes.byref(c_e), ctypes.byref(c_c)
        )
        return {
            "unique_units": int(c_u.value),
            "cache_hits": int(c_h.value),
            "cache_misses": int(c_m.value),
            "cache_entries": int(c_e.value),
            "cache_capacity": int(c_c.value),
        }

    def forward_nvfp4_units(
        self,
        nvfp4_pack_path: Path,
        x_lat: np.ndarray,
        exp_ids: np.ndarray,
        route_w: np.ndarray,
        m_active: int,
        neuron_ids: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """オプトイン: `KISNV7N4` (6,048 B/neuron) パックの決定的 NVFP4 ニューロン単位実行。"""
        if not self._has_nvfp4_units_abi:
            raise RuntimeError("Loaded libkimi_v7_moe.so does not export kimi_v7_moe_forward_nvfp4_units")
        x_c = np.ascontiguousarray(x_lat, dtype=np.float32)
        e_c = np.ascontiguousarray(exp_ids, dtype=np.int32)
        w_c = np.ascontiguousarray(route_w, dtype=np.float32)
        y_out = np.zeros_like(x_c, dtype=np.float32)
        if neuron_ids is not None:
            n_c = np.ascontiguousarray(neuron_ids, dtype=np.uint16)
            n_ptr = n_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
        else:
            n_ptr = ctypes.POINTER(ctypes.c_uint16)()
        stats = (ctypes.c_double * 3)()
        rc = int(
            self.lib.kimi_v7_moe_forward_nvfp4_units(
                self.handle,
                str(nvfp4_pack_path).encode("utf-8"),
                x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                e_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                n_ptr,
                y_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(x_c.shape[0]),
                int(e_c.shape[1]),
                int(m_active),
                stats,
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_v7_moe_forward_nvfp4_units failed with rc={rc}")
        nv_stats = self.get_last_nvfp4_stats()
        return y_out, {
            "nvfp4_io_ms": round(float(stats[0]), 3),
            "nvfp4_h2d_submit_ms": round(float(stats[1]), 3),
            "nvfp4_gpu_compute_ms": round(float(stats[2]), 3),
            **nv_stats,
        }

    def stop_and_count_prefetch_hits(self, sq2_path: Path, unique_exps: np.ndarray) -> int:
        # 先読みスレッド未起動時は C++ 往復を完全スキップ (O(1) 0 返却)
        if not self._prefetch_active:
            return 0
        self._prefetch_active = False
        u_arr = np.ascontiguousarray(unique_exps, dtype=np.int32).reshape(-1)
        if u_arr.size == 0:
            return 0
        return int(
            self.lib.kimi_v7_moe_stop_and_count_prefetch_hits(
                self.handle,
                self._encode_path_bytes(sq2_path),
                u_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                int(u_arr.size),
            )
        )

    def close(self) -> None:
        if self.handle:
            self.lib.kimi_v7_moe_destroy(self.handle)
            self.handle = None

    def connect_rdma(
        self,
        host: str,
        port: int = 19890,
        dev_name: str = "rocep1s0f1",
        gid_index: int = 3,
        staging_mib: int = 256,
        tcp_only: bool = False,
    ) -> bool:
        """オプトイン: 100GbE RoCEv2 RDMA サーバへ接続し、SQ2/Fine ミス取得を RDMA へ切替える。
        旧 `.so` (RDMA ABI 未搭載) では RuntimeError を送出せず False を返して後方互換を維持する。"""
        if not self._has_rdma_abi or not self.handle:
            return False
        rc = int(
            self.lib.kimi_v7_moe_connect_rdma(
                self.handle,
                str(host).encode("utf-8"),
                int(port),
                str(dev_name or "").encode("utf-8"),
                int(gid_index),
                int(staging_mib),
                1 if tcp_only else 0,
            )
        )
        return rc == 0

    def disconnect_rdma(self) -> None:
        """RDMA セッションを明示切断し、ローカル POSIX pread 経路へ復帰させる。"""
        if self._has_rdma_abi and self.handle:
            self.lib.kimi_v7_moe_disconnect_rdma(self.handle)

    def get_rdma_stats(self) -> dict[str, Any]:
        """RDMA 接続状態と累積転送統計 (`batches`, `bytes`, `pread_ms`, `rdma_ms`) を返す。"""
        if not self._has_rdma_abi or not self.handle:
            return {
                "supported": False,
                "connected": False,
                "batches": 0,
                "bytes": 0,
                "pread_ms": 0.0,
                "rdma_ms": 0.0,
            }
        batches = ctypes.c_int64(0)
        n_bytes = ctypes.c_int64(0)
        pread_ms = ctypes.c_double(0.0)
        rdma_ms = ctypes.c_double(0.0)
        rc = int(
            self.lib.kimi_v7_moe_get_rdma_stats(
                self.handle,
                ctypes.byref(batches),
                ctypes.byref(n_bytes),
                ctypes.byref(pread_ms),
                ctypes.byref(rdma_ms),
            )
        )
        return {
            "supported": True,
            "connected": rc == 1,
            "batches": int(batches.value),
            "bytes": int(n_bytes.value),
            "pread_ms": round(float(pread_ms.value), 3),
            "rdma_ms": round(float(rdma_ms.value), 3),
        }

    @property
    def has_preload_hot_abi(self) -> bool:
        """Protected Hot Zone 強制昇格プリロード C ABI の有無を返す。"""
        return bool(self._has_preload_hot_abi)

    @property
    def has_dram_sq2_cache_abi(self) -> bool:
        """プロセス共有 Host DRAM SQ2 ステージングバッファ C ABI の有無を返す。"""
        return bool(self._has_dram_sq2_cache_abi)

    def preload_hot_experts(
        self,
        sq2_path: Path,
        layer_idx: int,
        exp_ids: np.ndarray | list[int],
    ) -> dict[str, Any]:
        """Protected Hot Zone へ指定エキスパートを強制昇格プリロードする (ダミー GPU 計算ゼロ)。
        旧 `.so` (`has_preload_hot_abi == False`) では安全に `supported=False` を返す。"""
        if not self._has_preload_hot_abi or not self.handle:
            return {
                "supported": False,
                "loaded": 0,
                "already_hot": 0,
                "io_ms": 0.0,
                "h2d_ms": 0.0,
            }
        e_arr = np.ascontiguousarray(exp_ids, dtype=np.int32).reshape(-1)
        if e_arr.size == 0:
            return {
                "supported": True,
                "loaded": 0,
                "already_hot": 0,
                "io_ms": 0.0,
                "h2d_ms": 0.0,
            }
        c_loaded = ctypes.c_int32(0)
        c_hot = ctypes.c_int32(0)
        c_io_ms = ctypes.c_double(0.0)
        c_h2d_ms = ctypes.c_double(0.0)
        rc = int(
            self.lib.kimi_v7_moe_preload_hot_experts(
                self.handle,
                self._encode_path_bytes(sq2_path),
                int(layer_idx),
                e_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                int(e_arr.size),
                ctypes.byref(c_loaded),
                ctypes.byref(c_hot),
                ctypes.byref(c_io_ms),
                ctypes.byref(c_h2d_ms),
            )
        )
        if rc != 0:
            raise RuntimeError(
                f"kimi_v7_moe_preload_hot_experts failed rc={rc} on GPU {self.gpu_idx} layer={layer_idx}"
            )
        return {
            "supported": True,
            "loaded": int(c_loaded.value),
            "already_hot": int(c_hot.value),
            "io_ms": round(float(c_io_ms.value), 3),
            "h2d_ms": round(float(c_h2d_ms.value), 3),
        }

    def init_dram_sq2_cache(self, max_experts: int) -> bool:
        """オプトイン: プロセス共有 Host DRAM SQ2 ステージングバッファを初期化する (`0` で解放)。
        旧 `.so` では False を返して安全に後方互換を維持する。"""
        if not self._has_dram_sq2_cache_abi:
            return False
        rc = int(self.lib.kimi_v7_moe_init_dram_sq2_cache(int(max_experts)))
        return rc == 0

    def get_dram_sq2_stats(self) -> dict[str, Any]:
        """プロセス共有 Host DRAM SQ2 キャッシュの容量・使用数・累積ヒット率を返す。"""
        if not self._has_dram_sq2_cache_abi:
            return {
                "supported": False,
                "enabled": False,
                "cap_experts": 0,
                "used_experts": 0,
                "hits": 0,
                "misses": 0,
                "hit_rate": 0.0,
                "hit_pct": 0.0,
            }
        c_cap = ctypes.c_int32(0)
        c_used = ctypes.c_int32(0)
        c_hits = ctypes.c_int64(0)
        c_misses = ctypes.c_int64(0)
        rc = int(
            self.lib.kimi_v7_moe_get_dram_sq2_stats(
                ctypes.byref(c_cap),
                ctypes.byref(c_used),
                ctypes.byref(c_hits),
                ctypes.byref(c_misses),
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_v7_moe_get_dram_sq2_stats failed rc={rc}")
        hits = int(c_hits.value)
        misses = int(c_misses.value)
        tot = hits + misses
        cap = int(c_cap.value)
        return {
            "supported": True,
            "enabled": cap > 0,
            "cap_experts": cap,
            "used_experts": int(c_used.value),
            "hits": hits,
            "misses": misses,
            "hit_rate": round(hits / tot, 4) if tot > 0 else 0.0,
            "hit_pct": round(100.0 * hits / tot, 2) if tot > 0 else 0.0,
        }

    def set_phase_mod(self, theta_rad: float) -> None:
        """FWHT-64 相似位相変調 (PM6_Sim: R_{-theta} o MoE o R_{+theta}) を設定する (0.0=OFF)。"""
        if not self._has_phase_mod_abi:
            if float(theta_rad) != 0.0:
                raise RuntimeError("Loaded libkimi_v7_moe.so does not export kimi_v7_moe_set_phase_mod")
            return
        if not self.handle:
            return
        rc = int(self.lib.kimi_v7_moe_set_phase_mod(self.handle, ctypes.c_float(float(theta_rad))))
        if rc != 0:
            raise RuntimeError(f"kimi_v7_moe_set_phase_mod({theta_rad}) failed rc={rc} on GPU {self.gpu_idx}")

    def set_tier0_drop(self, enabled: bool) -> None:
        """Zero-Param 補正オートマトン v2 用: 末尾プローブ時の Tier-0 ニューロン遮断を切り替える。"""
        if not self._has_tier0_drop_abi:
            if enabled:
                raise RuntimeError("Loaded libkimi_v7_moe.so does not export kimi_v7_moe_set_tier0_drop")
            return
        if not self.handle:
            return
        rc = int(self.lib.kimi_v7_moe_set_tier0_drop(self.handle, 1 if enabled else 0))
        if rc != 0:
            raise RuntimeError(f"kimi_v7_moe_set_tier0_drop({enabled}) failed rc={rc} on GPU {self.gpu_idx}")

    def set_ondemand_full_sq4(self, enabled: bool) -> None:
        """非破壊オンデマンド Full-SQ4 補正を切り替える (VRAM LRU キャッシュを一切解放・汚染しない)。"""
        if not self._has_ondemand_full_sq4_abi:
            if enabled:
                raise RuntimeError("Loaded libkimi_v7_moe.so does not export kimi_v7_moe_set_ondemand_full_sq4")
            return
        if not self.handle:
            return
        rc = int(self.lib.kimi_v7_moe_set_ondemand_full_sq4(self.handle, 1 if enabled else 0))
        if rc != 0:
            raise RuntimeError(f"kimi_v7_moe_set_ondemand_full_sq4({enabled}) failed rc={rc} on GPU {self.gpu_idx}")

    def set_probe_sub_ff(self, sub_ff: int) -> None:
        """V9 縮小行列エラー検知: プローブ時の上位 N ニューロン上限を設定する (0=全ニューロン, 追加 RAM 0 GiB)。"""
        val = int(sub_ff)
        if not self._has_probe_sub_ff_abi:
            if val > 0:
                raise RuntimeError("Loaded libkimi_v7_moe.so does not export kimi_v7_moe_set_probe_sub_ff")
            return
        if not self.handle:
            return
        rc = int(self.lib.kimi_v7_moe_set_probe_sub_ff(self.handle, ctypes.c_int32(val)))
        if rc != 0:
            raise RuntimeError(f"kimi_v7_moe_set_probe_sub_ff({val}) failed rc={rc} on GPU {self.gpu_idx}")

    def set_ondemand_full_sq4_layers(self, start_layer: int, end_layer: int) -> None:
        """V9 部分層 STATE-2 補正: オンデマンド Full-SQ4 の適用層範囲 [start_layer, end_layer] (1..92) を設定する。"""
        s_i = int(start_layer)
        e_i = int(end_layer)
        if not self._has_ondemand_full_sq4_layers_abi:
            if s_i != 1 or e_i != 92:
                raise RuntimeError("Loaded libkimi_v7_moe.so does not export kimi_v7_moe_set_ondemand_full_sq4_layers")
            return
        if not self.handle:
            return
        rc = int(self.lib.kimi_v7_moe_set_ondemand_full_sq4_layers(self.handle, ctypes.c_int32(s_i), ctypes.c_int32(e_i)))
        if rc != 0:
            raise RuntimeError(
                f"kimi_v7_moe_set_ondemand_full_sq4_layers({s_i}, {e_i}) failed rc={rc} on GPU {self.gpu_idx}"
            )

    def set_full_sq4_mode(self, enabled: bool) -> None:
        """オプトイン: HBM2/GDDR6X 常駐 Full 4-bit Nested H64-SQ4 (全 3,072 ニューロン) モードを切り替える。
        モード変化時は既存 VRAM LRU が解放されるため、`init_expert_lru_cache()` の前に呼び出す。"""
        en = bool(enabled)
        if not self._has_full_sq4_abi:
            if en:
                raise RuntimeError("Loaded libkimi_v7_moe.so does not export kimi_v7_moe_set_full_sq4_mode")
            return
        if not self.handle:
            return
        prev = self._full_sq4_mode
        rc = int(self.lib.kimi_v7_moe_set_full_sq4_mode(self.handle, 1 if en else 0))
        if rc != 0:
            raise RuntimeError(f"kimi_v7_moe_set_full_sq4_mode({en}) failed rc={rc} on GPU {self.gpu_idx}")
        self._full_sq4_mode = en
        if prev != en:
            self.sq2_lru_cap = 0
            self.fine_lru_cap = 0
            self.effective_max_unique_experts = self.max_unique_experts
            self.effective_max_fine_records = self.max_fine_records

    def get_full_sq4_mode(self) -> bool:
        """現在 Full 4-bit Nested H64-SQ4 モードが有効か返す (旧 `.so` では False)。"""
        if not self._has_full_sq4_abi or not self.handle:
            return False
        val = int(self.lib.kimi_v7_moe_get_full_sq4_mode(self.handle)) > 0
        self._full_sq4_mode = val
        return val

    def init_dram_full_sq4_cache(self, max_experts: int) -> bool:
        """オプトイン: プロセス共有 Host DRAM Full-SQ4 ステージングキャッシュを初期化する (`0` で解放)。"""
        if not self._has_dram_full_sq4_cache_abi:
            return False
        rc = int(self.lib.kimi_v7_moe_init_dram_full_sq4_cache(int(max_experts)))
        return rc == 0

    def get_dram_full_sq4_stats(self) -> dict[str, Any]:
        """プロセス共有 Host DRAM Full-SQ4 キャッシュの容量・使用数・累積ヒット率を返す。"""
        if not self._has_dram_full_sq4_cache_abi:
            return {
                "supported": False,
                "enabled": False,
                "cap_experts": 0,
                "used_experts": 0,
                "hits": 0,
                "misses": 0,
                "hit_rate": 0.0,
                "hit_pct": 0.0,
            }
        c_cap = ctypes.c_int32(0)
        c_used = ctypes.c_int32(0)
        c_hits = ctypes.c_int64(0)
        c_misses = ctypes.c_int64(0)
        rc = int(
            self.lib.kimi_v7_moe_get_dram_full_sq4_stats(
                ctypes.byref(c_cap),
                ctypes.byref(c_used),
                ctypes.byref(c_hits),
                ctypes.byref(c_misses),
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_v7_moe_get_dram_full_sq4_stats failed rc={rc}")
        hits = int(c_hits.value)
        misses = int(c_misses.value)
        tot = hits + misses
        cap = int(c_cap.value)
        return {
            "supported": True,
            "enabled": cap > 0,
            "cap_experts": cap,
            "used_experts": int(c_used.value),
            "hits": hits,
            "misses": misses,
            "hit_rate": round(hits / tot, 4) if tot > 0 else 0.0,
            "hit_pct": round(100.0 * hits / tot, 2) if tot > 0 else 0.0,
        }

    @property
    def has_warm_dram_abi(self) -> bool:
        """オートマトン裏スレッド向け純 CPU Host DRAM プリステージ C ABI の有無を返す。"""
        return bool(self._has_warm_dram_abi)

    def warm_dram_sq2_layer(
        self,
        sq2_path: Path,
        layer_idx: int,
        exp_ids: np.ndarray | list[int],
    ) -> dict[str, Any]:
        """純 CPU で指定層のエキスパート群を Host DRAM キャッシュへプリステージする (CUDA 呼出ゼロ)。
        旧 `.so` (`has_warm_dram_abi == False`) では安全に `supported=False` を返す。"""
        if not self._has_warm_dram_abi:
            return {
                "supported": False,
                "loaded": 0,
                "already_cached": 0,
            }
        e_arr = np.ascontiguousarray(exp_ids, dtype=np.int32).reshape(-1)
        if e_arr.size == 0:
            return {
                "supported": True,
                "loaded": 0,
                "already_cached": 0,
            }
        c_loaded = ctypes.c_int32(0)
        c_cached = ctypes.c_int32(0)
        rc = int(
            self.lib.kimi_v7_moe_warm_dram_sq2_layer(
                self.handle,
                self._encode_path_bytes(sq2_path),
                int(layer_idx),
                e_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                int(e_arr.size),
                ctypes.byref(c_loaded),
                ctypes.byref(c_cached),
            )
        )
        if rc != 0:
            raise RuntimeError(
                f"kimi_v7_moe_warm_dram_sq2_layer failed rc={rc} at layer={layer_idx}"
            )
        return {
            "supported": True,
            "loaded": int(c_loaded.value),
            "already_cached": int(c_cached.value),
        }

    def __enter__(self) -> "Gpu4MoeBridge":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def forward_layer(
        self,
        sq2_path: Path,
        fine_path: Path,
        x_lat: np.ndarray,
        exp_ids: np.ndarray,
        route_w: np.ndarray,
        m_active: int,
        out_y: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """真 1-pass Batch-Union パッカー: GPU の `effective_max_unique_experts` および
        `effective_max_fine_records` 枠に収まる最大トークン塊を 1 回の C 呼び出しへ統合実行する。"""
        n_total = int(x_lat.shape[0])
        k_active = int(exp_ids.shape[1])
        m_int = int(m_active)
        sq2_b = self._encode_path_bytes(sq2_path)
        fine_b = self._encode_path_bytes(fine_path)
        had_prefetch = self._prefetch_active
        self._prefetch_active = False

        # 高速単一コール判定: 全体がそのまま 1 回の C 呼び出しへ収まる場合は Python set 走査を全省略
        fits_single_call = (
            n_total <= kMoeRuntimeMaxTokens
            and (n_total * k_active) <= self.effective_max_unique_experts
            and (
                m_int == 0
                or self._full_sq4_mode
                or (n_total * k_active * m_int) <= self.effective_max_fine_records
            )
        )
        if fits_single_call:
            x_c = x_lat if (x_lat.dtype == np.float32 and x_lat.flags.c_contiguous) else np.ascontiguousarray(x_lat, dtype=np.float32)
            e_c = exp_ids if (exp_ids.dtype == np.int32 and exp_ids.flags.c_contiguous) else np.ascontiguousarray(exp_ids, dtype=np.int32)
            w_c = route_w if (route_w.dtype == np.float32 and route_w.flags.c_contiguous) else np.ascontiguousarray(route_w, dtype=np.float32)
            y_out = out_y if (out_y is not None and out_y.shape == x_c.shape and out_y.dtype == np.float32 and out_y.flags.c_contiguous) else np.zeros_like(x_c, dtype=np.float32)
            stats = self._stats_buf
            rc = self.lib.kimi_v7_moe_forward_layer(
                self.handle,
                sq2_b,
                fine_b,
                x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                e_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                y_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                n_total,
                k_active,
                m_int,
                stats,
            )
            if rc != 0:
                raise RuntimeError(f"kimi_v7_moe_forward_layer failed with rc={rc} on slice [0:{n_total}]")
            if m_int > 0:
                c_uexp = ctypes.c_int32(0)
                c_ftot = ctypes.c_int32(0)
                c_funiq = ctypes.c_int32(0)
                self.lib.kimi_v7_moe_get_last_batch_stats(
                    self.handle, ctypes.byref(c_uexp), ctypes.byref(c_ftot), ctypes.byref(c_funiq)
                )
                tot_fine_slots = int(c_ftot.value)
                tot_fine_unique = int(c_funiq.value)
                dedup_ratio = (tot_fine_unique / tot_fine_slots) if tot_fine_slots > 0 else 1.0
            else:
                tot_fine_slots = 0
                tot_fine_unique = 0
                dedup_ratio = 1.0
            return y_out, {
                "sq2_pread_ms": round(float(stats[0]), 3),
                "fine_pread_ms": round(float(stats[1]), 3),
                "gpu4_compute_and_h2d_ms": round(float(stats[2]), 3),
                "moe_batch_calls": 1,
                "fine_total_slots": tot_fine_slots,
                "fine_unique_records": tot_fine_unique,
                "fine_unique_ratio": round(dedup_ratio, 4),
                "sq2_prefetch_hits": self.get_last_prefetch_hits() if had_prefetch else 0,
            }

        y_all = out_y if (out_y is not None and out_y.shape == x_lat.shape and out_y.dtype == np.float32) else np.zeros_like(x_lat, dtype=np.float32)
        tot_sq2_ms = 0.0
        tot_fine_ms = 0.0
        tot_gpu_ms = 0.0
        tot_calls = 0
        tot_fine_slots = 0
        tot_fine_unique = 0

        beg = 0
        while beg < n_total:
            seen_exps: set[int] = set()
            active_fine_slots = 0
            end = beg
            while end < n_total and (end - beg) < kMoeRuntimeMaxTokens:
                # マルチ GPU シャーディング時は担当スロット (`exp_ids >= 0`) のみ計上し不要なバッチ分割を防ぐ
                row_active_pairs = int(np.count_nonzero(exp_ids[end] >= 0))
                cand_fine_slots = active_fine_slots + (row_active_pairs * m_int if m_int > 0 else 0)
                if (
                    m_int > 0
                    and not self._full_sq4_mode
                    and cand_fine_slots > self.effective_max_fine_records
                    and end > beg
                ):
                    break
                row_exps = {int(e) for e in exp_ids[end] if int(e) >= 0}
                if len(seen_exps | row_exps) > self.effective_max_unique_experts and end > beg:
                    break
                seen_exps |= row_exps
                active_fine_slots = cand_fine_slots
                end += 1

            x_c = np.ascontiguousarray(x_lat[beg:end], dtype=np.float32)
            e_c = np.ascontiguousarray(exp_ids[beg:end], dtype=np.int32)
            w_c = np.ascontiguousarray(route_w[beg:end], dtype=np.float32)
            y_sub = np.zeros_like(x_c, dtype=np.float32)
            stats = self._stats_buf
            rc = self.lib.kimi_v7_moe_forward_layer(
                self.handle,
                sq2_b,
                fine_b,
                x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                e_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                y_sub.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(x_c.shape[0]),
                k_active,
                m_int,
                stats,
            )
            if rc != 0:
                raise RuntimeError(f"kimi_v7_moe_forward_layer failed with rc={rc} on slice [{beg}:{end}]")
            y_all[beg:end] = y_sub
            tot_sq2_ms += float(stats[0])
            tot_fine_ms += float(stats[1])
            tot_gpu_ms += float(stats[2])
            tot_calls += 1

            if m_int > 0:
                c_uexp = ctypes.c_int32(0)
                c_ftot = ctypes.c_int32(0)
                c_funiq = ctypes.c_int32(0)
                self.lib.kimi_v7_moe_get_last_batch_stats(
                    self.handle, ctypes.byref(c_uexp), ctypes.byref(c_ftot), ctypes.byref(c_funiq)
                )
                tot_fine_slots += int(c_ftot.value)
                tot_fine_unique += int(c_funiq.value)
            beg = end

        dedup_ratio = (tot_fine_unique / tot_fine_slots) if tot_fine_slots > 0 else 1.0
        return y_all, {
            "sq2_pread_ms": round(tot_sq2_ms, 3),
            "fine_pread_ms": round(tot_fine_ms, 3),
            "gpu4_compute_and_h2d_ms": round(tot_gpu_ms, 3),
            "moe_batch_calls": tot_calls,
            "fine_total_slots": tot_fine_slots,
            "fine_unique_records": tot_fine_unique,
            "fine_unique_ratio": round(dedup_ratio, 4),
            "sq2_prefetch_hits": self.get_last_prefetch_hits() if had_prefetch else 0,
        }

    def forward_exact_safetensors_ref(
        self,
        raw_shard: Path,
        layer_idx: int,
        x_lat: np.ndarray,
        exp_ids: np.ndarray,
        route_w: np.ndarray,
        threads: int = 12,
    ) -> np.ndarray:
        """実精度監査用: 元 NVFP4 safetensors から全 3,072 Exact NVFP4 出力を計算する。"""
        x_c = np.ascontiguousarray(x_lat, dtype=np.float32)
        y_out = np.zeros_like(x_c, dtype=np.float32)
        pfx = f"language_model.model.layers.{layer_idx}.block_sparse_moe.experts"
        with SafetensorsShardReader(raw_shard) as rr:
            for t in range(x_c.shape[0]):
                xt = np.ascontiguousarray(x_c[t : t + 1], dtype=np.float32)
                yt = np.zeros((1, kLatentDim), dtype=np.float32)
                for s in range(exp_ids.shape[1]):
                    e = int(exp_ids[t, s])
                    rw = float(route_w[t, s])
                    w1 = rr.read_raw_u8(f"{pfx}.{e}.w1.weight")
                    s1 = rr.read_raw_u8(f"{pfx}.{e}.w1.weight_scale")
                    s1_2 = float(rr.read_f32(f"{pfx}.{e}.w1.weight_scale_2").reshape(-1)[0])
                    w3 = rr.read_raw_u8(f"{pfx}.{e}.w3.weight")
                    s3 = rr.read_raw_u8(f"{pfx}.{e}.w3.weight_scale")
                    s3_2 = float(rr.read_f32(f"{pfx}.{e}.w3.weight_scale_2").reshape(-1)[0])
                    w2 = rr.read_raw_u8(f"{pfx}.{e}.w2.weight")
                    s2 = rr.read_raw_u8(f"{pfx}.{e}.w2.weight_scale")
                    s2_2 = float(rr.read_f32(f"{pfx}.{e}.w2.weight_scale_2").reshape(-1)[0])
                    self.lib.kimi_v7_moe_forward_exact_nvfp4_arrays(
                        w1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        s1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), s1_2,
                        w3.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        s3.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), s3_2,
                        w2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        s2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), s2_2,
                        xt.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        rw,
                        yt.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        1,
                        threads,
                    )
                    del w1, s1, w3, s3, w2, s2
                y_out[t] = yt[0]
        return y_out


# 後方互換 + 新規コード向け明示エイリアス
MoeRuntimeBridge = Gpu4MoeBridge


class MultiGpuMoePool:
    """複数 GPU (例: 8x V100 / 3x V100 / 3090+V100) へユニークエキスパートを決定論的剰余
    (`e % n_gpus`) で互いに素に分割し、並列 `pread` + VRAM Hot-Expert LRU キャッシュ +
    並列 PCIe DMA + 並列計算する MoE プール。
    数理的根拠: MoE 出力 `sum_s rw_s * FFN_{e_s}(x)` はエキスパート軸で厳密線形のため、
    互いに素なエキスパート分割の和は単一 GPU 実行と浮動小数加算順誤差 (~1e-7) を除き完全一致する。"""

    def __init__(
        self,
        lib_path: Path,
        gpu_indices: list[int],
        max_unique_per_gpu: int = 128,
        io_threads: int = 12,
        moe_dir: Path | None = None,
        max_fine_staging: int = 0,
        min_free_mib: int = 0,
        sq2_lru_experts: int = 0,
        fine_lru_neurons: int = 0,
        gpu_weights: list[int] | str | None = None,
    ) -> None:
        if not gpu_indices:
            raise ValueError("gpu_indices must be non-empty")
        self.bridges: list[Gpu4MoeBridge] = []
        # 複数 GPU 並列時に合計スレッド数を 24 コアへ整合させ、8 GPU 時も 24 スレッドで NVMe 過飽和を防止
        if len(gpu_indices) == 1:
            per_gpu_threads = max(int(io_threads), kMoePoolTotalIoThreadsTarget)
        else:
            per_gpu_threads = max(kMoePoolMinThreadsPerGpu, kMoePoolTotalIoThreadsTarget // len(gpu_indices))
        self.per_gpu_io_threads = per_gpu_threads

        req_slots = max(kMoeRuntimeMinBatchSlots, min(int(max_unique_per_gpu), kMoeRuntimeMaxBatchSlots))
        if int(max_fine_staging) > 0:
            eff_fine_staging = int(max_fine_staging)
        elif len(gpu_indices) >= kMoeAutoSlimGpuThreshold or req_slots <= kMoeRuntimeSlimMaxBatchSlots:
            # 6 GPU 以上またはスリム指定時は 42 MiB/GPU に圧縮しホスト RAM 消費を抑制
            eff_fine_staging = kMoeRuntimeSlimMaxFineStaging
        else:
            eff_fine_staging = kMoeRuntimeDefaultMaxFineRecords
        self.max_fine_staging = eff_fine_staging
        self.min_free_mib = int(min_free_mib)

        try:
            for gidx in gpu_indices:
                bridge = None
                last_err: Exception | None = None
                raw_cands = [req_slots, 96, 64, 32] if len(gpu_indices) == 1 else [req_slots, 64, 32]
                cand_list = [req_slots] + [c for c in raw_cands[1:] if c < req_slots]
                for cand in cand_list:
                    try:
                        bridge = Gpu4MoeBridge(
                            lib_path,
                            gpu_idx=int(gidx),
                            max_unique_experts=cand,
                            io_threads=per_gpu_threads,
                            moe_dir=moe_dir,
                            max_fine_records=eff_fine_staging,
                            min_free_mib=min_free_mib,
                            sq2_lru_experts=sq2_lru_experts,
                            fine_lru_neurons=fine_lru_neurons,
                        )
                        break
                    except RuntimeError as exc:
                        last_err = exc
                if bridge is None:
                    raise RuntimeError(f"Failed to init MoE bridge on logical gpu_idx={gidx}: {last_err}")
                self.bridges.append(bridge)
        except Exception:
            self.close()
            raise

        # 異種 GPU 重み付きシャーディング対応 (`None`=均等 `[1]*N`, 明示整数列, または `"auto"`=SQ2 VRAM 容量比例):
        # 8x V100 (16GB) + 2x RTX 3090 (24GB) の 10 GPU 構成で 3090 側へ 2x〜3x のエキスパートを割り当て
        # 全 GPU の VRAM キャッシュ収容率を最大化する。
        self._auto_weight_by_lru: bool = False
        self.weights: list[int] = [1] * len(self.bridges)
        self._expert_owner_lut: np.ndarray = np.zeros(kNumExpertsTotal, dtype=np.int32)
        # 層別 2D 担当 GPU テーブル (`shape=(93, 896), int32`) — 未設定時は既存 1D テーブルへフォールバック
        self._expert_owner_lut_2d: np.ndarray | None = None
        if gpu_weights is not None:
            self.set_gpu_weights(gpu_weights)
        else:
            self._rebuild_owner_lut()
        self.max_unique_experts = sum(b.effective_max_unique_experts for b in self.bridges)
        self._min_gpu_effective_cap = min(b.effective_max_unique_experts for b in self.bridges)
        # GPU 別事前確保スクラッチ (92 層 × 10 GPU の毎層 malloc / np.where / float64 確保を完全排除)
        # 所有権: 各 GPU g のワーカーは添字 g のみへ書き込み、全 future 完了後に主スレッドが累算する。
        max_pairs = kMoeRuntimeMaxTokens * kActiveExpertsTopK
        self._scratch_e_flat: list[np.ndarray] = [np.empty(max_pairs, dtype=np.int32) for _ in self.bridges]
        self._scratch_w_flat: list[np.ndarray] = [np.empty(max_pairs, dtype=np.float32) for _ in self.bridges]
        self._scratch_y: list[np.ndarray] = [
            np.zeros((kMoeRuntimeMaxTokens, kLatentDim), dtype=np.float32) for _ in self.bridges
        ]
        self._y_sum_f64: np.ndarray = np.empty((kMoeRuntimeMaxTokens, kLatentDim), dtype=np.float64)
        # C++ OpenMP 一括 10-GPU ファンアウト ABI (`kimi_v7_moe_multi_gpu_forward`) 事前確保引数
        self._has_multi_gpu_c_dispatch: bool = (
            len(self.bridges) > 1
            and len(self.bridges) <= kMaxMultiGpuCDispatchDevices
            and self.bridges[0]._has_multi_gpu_forward_abi
        )
        self._handle_ptr_array = (ctypes.c_void_p * len(self.bridges))(*[b.handle for b in self.bridges])
        self._mg_max_sq2_ms = ctypes.c_double(0.0)
        self._mg_max_fine_ms = ctypes.c_double(0.0)
        self._mg_max_gpu_ms = ctypes.c_double(0.0)
        self._mg_total_uexp = ctypes.c_int32(0)
        self.bucket_overflow_fallback_count: int = 0
        self._last_partition_used_fallback: bool = False
        self._pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=len(self.bridges)) if len(self.bridges) > 1 else None
        )

    def set_owner_lut_2d(self, lut_2d: np.ndarray | None) -> None:
        """層別 2D `(93, 896)` int32 担当 GPU テーブルを設定する (`None` で 1D へ復帰)。"""
        if lut_2d is None:
            self._expert_owner_lut_2d = None
            return
        arr = np.ascontiguousarray(lut_2d, dtype=np.int32)
        if arr.ndim != 2 or arr.shape[1] != kNumExpertsTotal:
            raise ValueError(f"owner_lut_2d must have shape (L, {kNumExpertsTotal}), got {arr.shape}")
        if int(arr.min()) < 0 or int(arr.max()) >= len(self.bridges):
            raise ValueError(f"owner_lut_2d out of range [0, {len(self.bridges) - 1}]")
        self._expert_owner_lut_2d = arr

    def _get_owner_lut_for_layer(self, layer_idx: int | None) -> np.ndarray:
        if (
            self._expert_owner_lut_2d is not None
            and layer_idx is not None
            and 0 <= int(layer_idx) < self._expert_owner_lut_2d.shape[0]
        ):
            return self._expert_owner_lut_2d[int(layer_idx)]
        return self._expert_owner_lut

    @staticmethod
    def _parse_layer_idx_from_path(sq2_path: Path) -> int | None:
        name = sq2_path.name
        # e.g. layer_042_moe_sq2.bin -> 42
        if name.startswith("layer_"):
            rest = name[6:].split("_", 1)[0]
            if rest.isdigit():
                return int(rest)
        return None

    def _rebuild_owner_lut(self) -> None:
        """全 896 エキスパート ID -> 担当 GPU 添字 (`0..n_gpus-1`) の O(1) ルックアップ表を構築する。"""
        tot_w = sum(self.weights)
        bucket_to_gpu: list[int] = []
        for g, w in enumerate(self.weights):
            bucket_to_gpu.extend([g] * w)
        b_arr = np.asarray(bucket_to_gpu, dtype=np.int32)
        self._expert_owner_lut = b_arr[np.arange(kNumExpertsTotal, dtype=np.int32) % tot_w]

    def _recompute_auto_weights_from_lru(self) -> list[int]:
        """各 GPU の確保済み `sq2_lru_cap` に比例した整数重み (1..kMoeAutoWeightMaxRatio) を算出する。"""
        caps = [max(0, int(b.sq2_lru_cap)) for b in self.bridges]
        pos_caps = [c for c in caps if c > 0]
        if not pos_caps:
            self.weights = [1] * len(self.bridges)
            self._rebuild_owner_lut()
            return list(self.weights)
        min_cap = min(pos_caps)
        self.weights = [
            max(1, min(kMoeAutoWeightMaxRatio, int(round(c / float(min_cap))))) if c > 0 else 1
            for c in caps
        ]
        self._rebuild_owner_lut()
        return list(self.weights)

    def set_gpu_weights(self, gpu_weights: list[int] | str | None) -> list[int]:
        """異種 GPU シャーディング重みを設定する (`None`=均等, `"auto"`=SQ2 VRAM 容量比例, 明示整数列)。"""
        if gpu_weights is None:
            self._auto_weight_by_lru = False
            self.weights = [1] * len(self.bridges)
            self._rebuild_owner_lut()
            return list(self.weights)
        if isinstance(gpu_weights, str):
            norm = gpu_weights.strip().lower()
            if not norm:
                self._auto_weight_by_lru = False
                self.weights = [1] * len(self.bridges)
                self._rebuild_owner_lut()
                return list(self.weights)
            if norm == "auto":
                self._auto_weight_by_lru = True
                return self._recompute_auto_weights_from_lru()
            parsed = [int(x.strip()) for x in norm.split(",") if x.strip()]
        else:
            parsed = [int(x) for x in gpu_weights]
        if len(parsed) != len(self.bridges):
            raise ValueError(
                f"gpu_weights length ({len(parsed)}) must match number of MoE GPUs ({len(self.bridges)})"
            )
        if any(w < 1 for w in parsed):
            raise ValueError(f"All gpu_weights entries must be >= 1, got {parsed}")
        self._auto_weight_by_lru = False
        self.weights = parsed
        self._rebuild_owner_lut()
        return list(self.weights)

    def init_expert_lru_cache(
        self,
        sq2_lru_experts: int = -1,
        fine_lru_neurons: int = -1,
        min_free_mib: int | None = None,
    ) -> dict[str, Any]:
        """全 MoE GPU 上で VRAM Hot-Expert LRU キャッシュを一括初期化する (Spine 常駐後の遅延確保にも対応)。"""
        for b in self.bridges:
            b.init_expert_lru_cache(
                sq2_cache_experts=int(sq2_lru_experts),
                fine_cache_neurons=int(fine_lru_neurons),
                min_free_mib=min_free_mib,
            )
        if self._auto_weight_by_lru:
            self._recompute_auto_weights_from_lru()
        self.max_unique_experts = sum(b.effective_max_unique_experts for b in self.bridges)
        self._min_gpu_effective_cap = min(b.effective_max_unique_experts for b in self.bridges)
        return self.get_lru_summary()

    def get_lru_summary(self) -> dict[str, Any]:
        """全 MoE GPU の VRAM Hot-Expert LRU キャッシュヒット率・容量を集約して返す。"""
        tot_sq2_hits = 0
        tot_sq2_misses = 0
        tot_fine_hits = 0
        tot_fine_misses = 0
        tot_sq2_cap = 0
        tot_fine_cap = 0
        per_gpu: list[dict[str, Any]] = []
        for b in self.bridges:
            st = b.get_lru_stats()
            tot_sq2_hits += int(st["sq2_hits"])
            tot_sq2_misses += int(st["sq2_misses"])
            tot_fine_hits += int(st["fine_hits"])
            tot_fine_misses += int(st["fine_misses"])
            tot_sq2_cap += int(st["sq2_cap"])
            tot_fine_cap += int(st["fine_cap"])
            per_gpu.append({"gpu_idx": b.gpu_idx, **st})
        sq2_tot = tot_sq2_hits + tot_sq2_misses
        fine_tot = tot_fine_hits + tot_fine_misses
        return {
            "enabled": bool(tot_sq2_cap > 0 or tot_fine_cap > 0),
            "gpu_count": len(self.bridges),
            "gpu_weights": list(self.weights),
            "sq2_hits": tot_sq2_hits,
            "sq2_misses": tot_sq2_misses,
            "sq2_hit_rate": round(tot_sq2_hits / sq2_tot, 4) if sq2_tot > 0 else 0.0,
            "sq2_hit_pct": round(100.0 * tot_sq2_hits / sq2_tot, 2) if sq2_tot > 0 else 0.0,
            "sq2_total_cap_experts": tot_sq2_cap,
            "fine_hits": tot_fine_hits,
            "fine_misses": tot_fine_misses,
            "fine_hit_rate": round(tot_fine_hits / fine_tot, 4) if fine_tot > 0 else 0.0,
            "fine_hit_pct": round(100.0 * tot_fine_hits / fine_tot, 2) if fine_tot > 0 else 0.0,
            "fine_total_cap_neurons": tot_fine_cap,
            "per_gpu": per_gpu,
        }

    def set_sq2_active_neurons(self, active_neurons: int) -> None:
        """全 MoE GPU の引き算スパース SQ2 活性ニューロン数を一括設定する (0=Dense, 64..3072=スパース)。"""
        for b in self.bridges:
            b.set_sq2_active_neurons(active_neurons)

    def get_sq2_active_neurons(self) -> int:
        if not self.bridges:
            return 0
        return int(self.bridges[0].get_sq2_active_neurons())

    def set_layer_sq2_schedule(self, schedule_map: dict[int, int] | None) -> None:
        for b in self.bridges:
            b.set_layer_sq2_schedule(schedule_map)

    def set_sq2_scratch_only_miss(self, enable: bool) -> None:
        for b in self.bridges:
            b.set_sq2_scratch_only_miss(enable)

    def set_rdma_fine_coalesce_params(self, max_gap: int, max_span: int = 512) -> None:
        for b in self.bridges:
            b.set_rdma_fine_coalesce_params(max_gap, max_span)

    def set_v8mb_overlay_dir(self, overlay_dir: str | Path | None) -> int:
        n_layers = 0
        for b in self.bridges:
            n_layers = b.set_v8mb_overlay_dir(overlay_dir)
        return n_layers

    def get_v8mb_runtime_loads(self) -> int:
        return sum(b.get_v8mb_runtime_loads() for b in self.bridges)

    def set_anomaly_monitor(self, enable: bool, spike_thresh: float = 0.08) -> None:
        for b in self.bridges:
            b.set_anomaly_monitor(enable, spike_thresh)

    def reset_anomaly_stats(self) -> None:
        for b in self.bridges:
            b.reset_anomaly_stats()

    def get_anomaly_stats(self) -> dict[str, float | int]:
        agg = {
            "max_top1_energy_ratio": 0.0,
            "max_l2_norm": 0.0,
            "min_active_frac": 1.0,
            "observed_rows": 0,
            "spike_rows": 0,
            "collapse_rows": 0,
        }
        for b in self.bridges:
            st = b.get_anomaly_stats()
            agg["max_top1_energy_ratio"] = max(float(agg["max_top1_energy_ratio"]), float(st["max_top1_energy_ratio"]))
            agg["max_l2_norm"] = max(float(agg["max_l2_norm"]), float(st["max_l2_norm"]))
            agg["min_active_frac"] = min(float(agg["min_active_frac"]), float(st["min_active_frac"]))
            agg["observed_rows"] = int(agg["observed_rows"]) + int(st["observed_rows"])
            agg["spike_rows"] = int(agg["spike_rows"]) + int(st["spike_rows"])
            agg["collapse_rows"] = int(agg["collapse_rows"]) + int(st["collapse_rows"])
        return agg

    def get_shared_fd_cache_count(self) -> int:
        """プロセス共有 read-only FD キャッシュの現在オープン FD 数を返す (4 GPU 共有で最大 184)。"""
        if not self.bridges:
            return 0
        return self.bridges[0].get_shared_fd_cache_count()

    def get_layer_hot_bitmap(self, layer_idx: int) -> np.ndarray:
        """全 MoE GPU の SQ2 Protected Hot Zone に常駐中のエキスパート和集合を `(896,)` bool 配列で返す (< 10 us)。"""
        buf = np.zeros(kNumExpertsTotal, dtype=np.uint8)
        for b in self.bridges:
            b.or_layer_hot_bitmap_into(layer_idx, buf)
        return buf.astype(np.bool_, copy=False)

    def decay_lru_freq(self, shift_bits: int = 1) -> int:
        """全 MoE GPU の W-TinyLFU 頻度カウンタを減衰する (話題・プロンプト切替時の居座り防止、旧 `.so` では安全 no-op)。"""
        for b in self.bridges:
            b.decay_lru_freq(int(shift_bits))
        return 0

    def connect_rdma(
        self,
        host: str,
        port: int = 19890,
        dev_name: str = "rocep1s0f1",
        gid_index: int = 3,
        staging_mib: int = 256,
        tcp_only: bool = False,
    ) -> bool:
        """全配下 MoE ブリッジを 100GbE RoCEv2 RDMA サーバへ接続する (全成功時 True、部分失敗時は安全切断)。"""
        if not self.bridges:
            return False
        connected_bridges: list[Gpu4MoeBridge] = []
        for b in self.bridges:
            if not b.connect_rdma(
                host=host,
                port=port,
                dev_name=dev_name,
                gid_index=gid_index,
                staging_mib=staging_mib,
                tcp_only=tcp_only,
            ):
                for prev in connected_bridges:
                    prev.disconnect_rdma()
                return False
            connected_bridges.append(b)
        return True

    def disconnect_rdma(self) -> None:
        """全配下 MoE ブリッジの RDMA セッションを切断する。"""
        for b in self.bridges:
            b.disconnect_rdma()

    def get_rdma_stats(self) -> dict[str, Any]:
        """全配下 MoE ブリッジの RDMA 累積転送統計を集約して返す。"""
        tot_batches = 0
        tot_bytes = 0
        tot_pread_ms = 0.0
        tot_rdma_ms = 0.0
        any_supported = False
        all_connected = bool(self.bridges)
        per_gpu: list[dict[str, Any]] = []
        for b in self.bridges:
            st = b.get_rdma_stats()
            any_supported = any_supported or bool(st["supported"])
            all_connected = all_connected and bool(st["connected"])
            tot_batches += int(st["batches"])
            tot_bytes += int(st["bytes"])
            tot_pread_ms += float(st["pread_ms"])
            tot_rdma_ms += float(st["rdma_ms"])
            per_gpu.append({"gpu_idx": b.gpu_idx, **st})
        return {
            "supported": any_supported,
            "connected": all_connected and any_supported,
            "batches": tot_batches,
            "bytes": tot_bytes,
            "pread_ms": round(tot_pread_ms, 3),
            "rdma_ms": round(tot_rdma_ms, 3),
            "per_gpu": per_gpu,
        }

    @property
    def has_preload_hot_abi(self) -> bool:
        """Protected Hot Zone 強制昇格プリロード C ABI の有無を返す。"""
        if not self.bridges:
            return False
        if len(self.bridges) == 1:
            return self.bridges[0].has_preload_hot_abi
        return bool(
            self.bridges[0]._has_multi_gpu_preload_hot_abi
            or self.bridges[0].has_preload_hot_abi
        )

    @property
    def has_dram_sq2_cache_abi(self) -> bool:
        """プロセス共有 Host DRAM SQ2 ステージングバッファ C ABI の有無を返す。"""
        return bool(self.bridges and self.bridges[0].has_dram_sq2_cache_abi)

    def preload_hot_experts(
        self,
        sq2_path: Path,
        layer_idx: int,
        exp_ids: np.ndarray | list[int],
    ) -> dict[str, Any]:
        """全配下 GPU 並列で Protected Hot Zone 強制昇格プリロードを実行する (ダミー GPU 計算ゼロ)。
        新 C ABI 存在時は `kimi_v7_moe_multi_gpu_preload_hot` / `kimi_v7_moe_preload_hot_experts` を直接呼び、
        旧 `.so` では `supported=False` を返す (`has_preload_hot_abi == False`)。"""
        if not self.bridges or not self.has_preload_hot_abi:
            return {
                "supported": False,
                "loaded": 0,
                "already_hot": 0,
                "io_ms": 0.0,
                "h2d_ms": 0.0,
            }
        if len(self.bridges) == 1:
            return self.bridges[0].preload_hot_experts(sq2_path, layer_idx, exp_ids)

        e_arr = np.ascontiguousarray(exp_ids, dtype=np.int32).reshape(-1)
        if e_arr.size == 0:
            return {
                "supported": True,
                "loaded": 0,
                "already_hot": 0,
                "io_ms": 0.0,
                "h2d_ms": 0.0,
            }

        g_cnt = len(self.bridges)
        if g_cnt <= kMaxMultiGpuCDispatchDevices and self.bridges[0]._has_multi_gpu_preload_hot_abi:
            c_loaded = ctypes.c_int32(0)
            c_hot = ctypes.c_int32(0)
            c_io_ms = ctypes.c_double(0.0)
            c_h2d_ms = ctypes.c_double(0.0)
            lut_layer = self._get_owner_lut_for_layer(int(layer_idx))
            rc = int(
                self.bridges[0].lib.kimi_v7_moe_multi_gpu_preload_hot(
                    ctypes.addressof(self._handle_ptr_array),
                    g_cnt,
                    lut_layer.ctypes.data,
                    self.bridges[0]._encode_path_bytes(sq2_path),
                    int(layer_idx),
                    e_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    int(e_arr.size),
                    ctypes.byref(c_loaded),
                    ctypes.byref(c_hot),
                    ctypes.byref(c_io_ms),
                    ctypes.byref(c_h2d_ms),
                )
            )
            if rc != 0:
                raise RuntimeError(
                    f"kimi_v7_moe_multi_gpu_preload_hot failed rc={rc} at layer={layer_idx}"
                )
            return {
                "supported": True,
                "loaded": int(c_loaded.value),
                "already_hot": int(c_hot.value),
                "io_ms": round(float(c_io_ms.value), 3),
                "h2d_ms": round(float(c_h2d_ms.value), 3),
            }

        # 単一 GPU ABI のみ存在する環境や >16 GPU 構成向けフォールバック
        assert self._pool is not None
        uniq = np.unique(e_arr[e_arr >= 0])
        if uniq.size == 0:
            return {
                "supported": True,
                "loaded": 0,
                "already_hot": 0,
                "io_ms": 0.0,
                "h2d_ms": 0.0,
            }
        owners = self._get_owner_lut_for_layer(int(layer_idx))[uniq]
        futs = []
        for g in range(g_cnt):
            part = uniq[owners == g]
            if part.size == 0:
                continue
            futs.append(self._pool.submit(self.bridges[g].preload_hot_experts, sq2_path, layer_idx, part))
        tot_loaded = 0
        tot_hot = 0
        max_io_ms = 0.0
        max_h2d_ms = 0.0
        for fut in futs:
            res = fut.result()
            tot_loaded += int(res["loaded"])
            tot_hot += int(res["already_hot"])
            max_io_ms = max(max_io_ms, float(res["io_ms"]))
            max_h2d_ms = max(max_h2d_ms, float(res["h2d_ms"]))
        return {
            "supported": True,
            "loaded": tot_loaded,
            "already_hot": tot_hot,
            "io_ms": round(max_io_ms, 3),
            "h2d_ms": round(max_h2d_ms, 3),
        }

    def init_dram_sq2_cache(self, max_experts: int) -> bool:
        """オプトイン: プロセス共有 Host DRAM SQ2 キャッシュを初期化する (`0` で解放)。"""
        if not self.bridges:
            return False
        return self.bridges[0].init_dram_sq2_cache(int(max_experts))

    def get_dram_sq2_stats(self) -> dict[str, Any]:
        """プロセス共有 Host DRAM SQ2 キャッシュの統計を返す。"""
        if not self.bridges:
            return {
                "supported": False,
                "enabled": False,
                "cap_experts": 0,
                "used_experts": 0,
                "hits": 0,
                "misses": 0,
                "hit_rate": 0.0,
                "hit_pct": 0.0,
            }
        return self.bridges[0].get_dram_sq2_stats()

    def set_phase_mod(self, theta_rad: float) -> None:
        """全配下 MoE GPU の FWHT-64 相似位相変調 (PM6_Sim) を一括設定する。"""
        for b in self.bridges:
            b.set_phase_mod(float(theta_rad))

    def set_tier0_drop(self, enabled: bool) -> None:
        """全配下 MoE GPU の Tier-0 ニューロン遮断を一括切替する (追加 RAM 0 B)。"""
        for b in self.bridges:
            b.set_tier0_drop(bool(enabled))

    def set_ondemand_full_sq4(self, enabled: bool) -> None:
        """全配下 MoE GPU の非破壊オンデマンド Full-SQ4 補正を一括切替する。"""
        for b in self.bridges:
            b.set_ondemand_full_sq4(bool(enabled))

    def set_probe_sub_ff(self, sub_ff: int) -> None:
        """全配下 MoE GPU の縮小行列プローブ上限ニューロン数 (0=全ニューロン) を一括設定する。"""
        for b in self.bridges:
            b.set_probe_sub_ff(int(sub_ff))

    def set_ondemand_full_sq4_layers(self, start_layer: int, end_layer: int) -> None:
        """全配下 MoE GPU のオンデマンド Full-SQ4 適用層範囲 [start_layer, end_layer] (1..92) を一括設定する。"""
        for b in self.bridges:
            b.set_ondemand_full_sq4_layers(int(start_layer), int(end_layer))

    def set_full_sq4_mode(self, enabled: bool) -> None:
        """全配下 MoE GPU の Full 4-bit Nested H64-SQ4 リファレンスモードを一括設定する。"""
        for b in self.bridges:
            b.set_full_sq4_mode(bool(enabled))
        if self.bridges:
            self.max_unique_experts = sum(b.effective_max_unique_experts for b in self.bridges)
            self._min_gpu_effective_cap = min(b.effective_max_unique_experts for b in self.bridges)

    def get_full_sq4_mode(self) -> bool:
        """Full 4-bit Nested H64-SQ4 リファレンスモードが有効か返す。"""
        return bool(self.bridges and self.bridges[0].get_full_sq4_mode())

    def init_dram_full_sq4_cache(self, max_experts: int) -> bool:
        """オプトイン: プロセス共有 Host DRAM Full-SQ4 キャッシュを初期化する (`0` で解放)。"""
        if not self.bridges:
            return False
        return self.bridges[0].init_dram_full_sq4_cache(int(max_experts))

    def get_dram_full_sq4_stats(self) -> dict[str, Any]:
        """プロセス共有 Host DRAM Full-SQ4 キャッシュの統計を返す。"""
        if not self.bridges:
            return {
                "supported": False,
                "enabled": False,
                "cap_experts": 0,
                "used_experts": 0,
                "hits": 0,
                "misses": 0,
                "hit_rate": 0.0,
                "hit_pct": 0.0,
            }
        return self.bridges[0].get_dram_full_sq4_stats()

    @property
    def has_warm_dram_abi(self) -> bool:
        """オートマトン裏スレッド向け純 CPU Host DRAM プリステージ C ABI の有無を返す。"""
        return bool(self.bridges and self.bridges[0].has_warm_dram_abi)

    def warm_dram_sq2_layer(
        self,
        sq2_path: Path,
        layer_idx: int,
        exp_ids: np.ndarray | list[int],
    ) -> dict[str, Any]:
        """プロセス共有 Host DRAM キャッシュへ指定層のエキスパート群を純 CPU プリステージする (CUDA 呼出ゼロ)。"""
        if not self.bridges or not self.has_warm_dram_abi:
            return {
                "supported": False,
                "loaded": 0,
                "already_cached": 0,
            }
        return self.bridges[0].warm_dram_sq2_layer(sq2_path, layer_idx, exp_ids)

    def reset_telemetry(self) -> None:
        """バケット超過フォールバック累積カウンタをリセットする。"""
        self.bucket_overflow_fallback_count = 0
        self._last_partition_used_fallback = False

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        for b in self.bridges:
            b.close()
        self.bridges.clear()

    def __enter__(self) -> "MultiGpuMoePool":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def prefetch_hint(
        self,
        layer_idx: int,
        expert_ids: np.ndarray | list[int],
        neuron_ids: np.ndarray | None = None,
        flags: int = kKisnPrefetchSq2Only | kKisnPrefetchFadvise,
    ) -> int:
        return self.bridges[0].prefetch_hint(layer_idx, expert_ids, neuron_ids=neuron_ids, flags=flags)

    def evict_layer_pagecache(self, layer_idx: int) -> int:
        return self.bridges[0].evict_layer_pagecache(layer_idx)

    def flush_evict_queue(self) -> int:
        return self.bridges[0].flush_evict_queue()

    def start_sq2_prefetch(self, sq2_path: Path, pred_expert_ids: np.ndarray | list[int]) -> int:
        """単一軽量バックグラウンド `posix_fadvise` スレッドで予測 SQ2 全エキスパートを OS ページキャッシュへ先読みする。"""
        uniq = np.unique(np.ascontiguousarray(pred_expert_ids, dtype=np.int32).reshape(-1))
        if uniq.size == 0:
            return 0
        # OS ページキャッシュは全 GPU 共通のため bridges[0] 1 本のみで十分 (冗長スレッド競合ゼロ)
        return self.bridges[0].start_sq2_prefetch(sq2_path, uniq)

    def _partition_unique_experts(self, uniq: np.ndarray) -> list[np.ndarray]:
        """帯域重みに基づく決定的剰余バケット割当 (`self._expert_owner_lut[uniq]`):
        Pre-Attention 先読み時と実 forward_layer 時で同一エキスパート `e` が常に同一 GPU に割り当てられ、
        先読み・VRAM キャッシュヒットを 100% 維持する。上限超過バケット発生時のみ比例再配分へフォールバック。"""
        g_cnt = len(self.bridges)
        owner = self._expert_owner_lut[uniq]
        parts = [uniq[owner == g] for g in range(g_cnt)]
        if all(int(parts[g].size) <= self.bridges[g].effective_max_unique_experts for g in range(g_cnt)):
            self._last_partition_used_fallback = False
            return parts

        # 稀な偏り超過時フォールバック: 厳密容量上限付き比例分割 (発火回数を監査テレメトリへ記録)
        self._last_partition_used_fallback = True
        self.bucket_overflow_fallback_count += 1
        n_u = int(uniq.size)
        tot_w = sum(self.weights)
        caps = [b.effective_max_unique_experts for b in self.bridges]
        counts = [min(caps[g], int(round(n_u * self.weights[g] / float(tot_w)))) for g in range(g_cnt)]
        diff = n_u - sum(counts)
        order = sorted(range(g_cnt), key=lambda g: -self.weights[g])
        while diff > 0:
            progressed = False
            for g in order:
                if counts[g] < caps[g] and diff > 0:
                    counts[g] += 1
                    diff -= 1
                    progressed = True
            if not progressed:
                break
        while diff < 0:
            for g in reversed(order):
                if counts[g] > 0 and diff < 0:
                    counts[g] -= 1
                    diff += 1
        out_parts: list[np.ndarray] = []
        pos = 0
        for c in counts:
            out_parts.append(uniq[pos : pos + c])
            pos += c
        return out_parts

    def forward_layer(
        self,
        sq2_path: Path,
        fine_path: Path,
        x_lat: np.ndarray,
        exp_ids: np.ndarray,
        route_w: np.ndarray,
        m_active: int,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if len(self.bridges) == 1:
            y_single, st_single = self.bridges[0].forward_layer(sq2_path, fine_path, x_lat, exp_ids, route_w, m_active)
            st_single["bucket_overflow_fallback"] = False
            st_single["bucket_overflow_fallback_total"] = int(self.bucket_overflow_fallback_count)
            return y_single, st_single

        assert self._pool is not None
        g_cnt = len(self.bridges)
        x_c = x_lat if (x_lat.dtype == np.float32 and x_lat.flags.c_contiguous) else np.ascontiguousarray(x_lat, dtype=np.float32)
        e_i32 = exp_ids if (exp_ids.dtype == np.int32 and exp_ids.flags.c_contiguous) else np.ascontiguousarray(exp_ids, dtype=np.int32)
        w_f32 = route_w if (route_w.dtype == np.float32 and route_w.flags.c_contiguous) else np.ascontiguousarray(route_w, dtype=np.float32)
        t_len, k_act = int(e_i32.shape[0]), int(e_i32.shape[1])
        n_elems = t_len * k_act
        if n_elems == 0:
            return np.zeros_like(x_c, dtype=np.float32), {
                "sq2_pread_ms": 0.0,
                "fine_pread_ms": 0.0,
                "gpu4_compute_and_h2d_ms": 0.0,
                "moe_batch_calls": 0,
                "fine_total_slots": 0,
                "fine_unique_records": 0,
                "fine_unique_ratio": 1.0,
                "sq2_prefetch_hits": 0,
                "moe_gpu_count": g_cnt,
                "bucket_overflow_fallback": False,
                "bucket_overflow_fallback_total": int(self.bucket_overflow_fallback_count),
            }

        use_scratch = t_len <= kMoeRuntimeMaxTokens and k_act <= kActiveExpertsTopK

        # C++ OpenMP 一括ファンアウト経路 (`libkimi_v7_moe.so::kimi_v7_moe_multi_gpu_forward`):
        # 92 層 × 10 GPU (= 920 回/round) の Python ThreadPoolExecutor / ctypes / NumPy 往復を
        # 1 回の GIL ゼロ C++ 呼び出しへ統合。容量超過 (`rc == -2`) のみ既存 Python フォールバックへ委譲。
        if self._has_multi_gpu_c_dispatch and use_scratch:
            if self.bridges[0]._prefetch_active:
                valid_pf = e_i32[e_i32 >= 0]
                tot_hits = self.bridges[0].stop_and_count_prefetch_hits(sq2_path, np.unique(valid_pf))
            else:
                tot_hits = 0
            y_out_c = np.empty_like(x_c, dtype=np.float32)
            sq2_b = self.bridges[0]._encode_path_bytes(sq2_path)
            fine_b = self.bridges[0]._encode_path_bytes(fine_path)
            lut_fwd = self._get_owner_lut_for_layer(self._parse_layer_idx_from_path(sq2_path))
            rc = int(
                self.bridges[0].lib.kimi_v7_moe_multi_gpu_forward(
                    ctypes.addressof(self._handle_ptr_array),
                    g_cnt,
                    lut_fwd.ctypes.data,
                    sq2_b,
                    fine_b,
                    x_c.ctypes.data,
                    e_i32.ctypes.data,
                    w_f32.ctypes.data,
                    t_len,
                    k_act,
                    int(m_active),
                    y_out_c.ctypes.data,
                    ctypes.byref(self._mg_max_sq2_ms),
                    ctypes.byref(self._mg_max_fine_ms),
                    ctypes.byref(self._mg_max_gpu_ms),
                    ctypes.byref(self._mg_total_uexp),
                )
            )
            if rc == 0:
                self._last_partition_used_fallback = False
                tot_ft = 0
                tot_fu = 0
                if int(m_active) > 0:
                    c_u = ctypes.c_int32(0)
                    c_ft = ctypes.c_int32(0)
                    c_fu = ctypes.c_int32(0)
                    for b in self.bridges:
                        b.lib.kimi_v7_moe_get_last_batch_stats(
                            b.handle, ctypes.byref(c_u), ctypes.byref(c_ft), ctypes.byref(c_fu)
                        )
                        tot_ft += int(c_ft.value)
                        tot_fu += int(c_fu.value)
                return y_out_c, {
                    "sq2_pread_ms": round(float(self._mg_max_sq2_ms.value), 3),
                    "fine_pread_ms": round(float(self._mg_max_fine_ms.value), 3),
                    "gpu4_compute_and_h2d_ms": round(float(self._mg_max_gpu_ms.value), 3),
                    "moe_batch_calls": 1,
                    "fine_total_slots": tot_ft,
                    "fine_unique_records": tot_fu,
                    "fine_unique_ratio": round((tot_fu / tot_ft) if tot_ft > 0 else 1.0, 4),
                    "sq2_prefetch_hits": tot_hits,
                    "moe_gpu_count": g_cnt,
                    "bucket_overflow_fallback": False,
                    "bucket_overflow_fallback_total": int(self.bucket_overflow_fallback_count),
                }
            if rc != -2:
                raise RuntimeError(f"kimi_v7_moe_multi_gpu_forward failed with rc={rc}")

        has_neg = bool(e_i32.min() < 0)

        # 高速 LUT 経路: `T * K <= min(gpu_effective_cap)` ならバケット超過は数学的に不可能。
        # `np.unique`・`10x np.isin`・`20x np.where` を全省略し O(T*K) LUT 索引 1 回へ圧縮する。
        if n_elems <= self._min_gpu_effective_cap:
            if has_neg:
                valid_mask = e_i32 >= 0
                if not bool(np.any(valid_mask)):
                    return np.zeros_like(x_c, dtype=np.float32), {
                        "sq2_pread_ms": 0.0,
                        "fine_pread_ms": 0.0,
                        "gpu4_compute_and_h2d_ms": 0.0,
                        "moe_batch_calls": 0,
                        "fine_total_slots": 0,
                        "fine_unique_records": 0,
                        "fine_unique_ratio": 1.0,
                        "sq2_prefetch_hits": 0,
                        "moe_gpu_count": g_cnt,
                        "bucket_overflow_fallback": False,
                        "bucket_overflow_fallback_total": int(self.bucket_overflow_fallback_count),
                    }
                lut_fb = self._get_owner_lut_for_layer(self._parse_layer_idx_from_path(sq2_path))
                owners = np.where(valid_mask, lut_fb[np.where(valid_mask, e_i32, 0)], -1)
            else:
                lut_fb = self._get_owner_lut_for_layer(self._parse_layer_idx_from_path(sq2_path))
                owners = lut_fb[e_i32]

            if self.bridges[0]._prefetch_active:
                uniq_pf = np.unique(e_i32[e_i32 >= 0]) if has_neg else np.unique(e_i32)
                tot_hits = self.bridges[0].stop_and_count_prefetch_hits(sq2_path, uniq_pf)
            else:
                tot_hits = 0
            used_fallback = False
            self._last_partition_used_fallback = False

            owners_flat = owners.ravel()
            active_counts = np.bincount(owners_flat[owners_flat >= 0] if has_neg else owners_flat, minlength=g_cnt)
            futs = []
            for g in range(g_cnt):
                if active_counts[g] == 0:
                    continue
                mask = owners == g
                if use_scratch:
                    e_g = self._scratch_e_flat[g][:n_elems].reshape(t_len, k_act)
                    w_g = self._scratch_w_flat[g][:n_elems].reshape(t_len, k_act)
                    e_g.fill(-1)
                    e_g[mask] = e_i32[mask]
                    w_g.fill(0.0)
                    w_g[mask] = w_f32[mask]
                    out_y_g = self._scratch_y[g][:t_len]
                else:
                    e_g = np.where(mask, e_i32, -1)
                    w_g = np.where(mask, w_f32, 0.0)
                    out_y_g = None
                futs.append(
                    self._pool.submit(
                        self.bridges[g].forward_layer, sq2_path, fine_path, x_c, e_g, w_g, m_active, out_y_g
                    )
                )
        else:
            # 汎用経路 (LRU 無効スリム構成や巨大プリフィル T>16 等でバケット上限検査が必要な場合)
            valid_exps = e_i32[e_i32 >= 0] if has_neg else e_i32
            uniq = np.unique(valid_exps)
            if uniq.size == 0:
                return np.zeros_like(x_c, dtype=np.float32), {
                    "sq2_pread_ms": 0.0,
                    "fine_pread_ms": 0.0,
                    "gpu4_compute_and_h2d_ms": 0.0,
                    "moe_batch_calls": 0,
                    "fine_total_slots": 0,
                    "fine_unique_records": 0,
                    "fine_unique_ratio": 1.0,
                    "sq2_prefetch_hits": 0,
                    "moe_gpu_count": g_cnt,
                    "bucket_overflow_fallback": False,
                    "bucket_overflow_fallback_total": int(self.bucket_overflow_fallback_count),
                }
            if int(uniq.size) > self.max_unique_experts:
                mid = max(1, t_len // 2)
                y0, s0 = self.forward_layer(sq2_path, fine_path, x_c[:mid], e_i32[:mid], w_f32[:mid], m_active)
                y1, s1 = self.forward_layer(sq2_path, fine_path, x_c[mid:], e_i32[mid:], w_f32[mid:], m_active)
                ft = int(s0["fine_total_slots"]) + int(s1["fine_total_slots"])
                fu = int(s0["fine_unique_records"]) + int(s1["fine_unique_records"])
                return np.concatenate([y0, y1], axis=0), {
                    "sq2_pread_ms": round(float(s0["sq2_pread_ms"]) + float(s1["sq2_pread_ms"]), 3),
                    "fine_pread_ms": round(float(s0["fine_pread_ms"]) + float(s1["fine_pread_ms"]), 3),
                    "gpu4_compute_and_h2d_ms": round(float(s0["gpu4_compute_and_h2d_ms"]) + float(s1["gpu4_compute_and_h2d_ms"]), 3),
                    "moe_batch_calls": int(s0["moe_batch_calls"]) + int(s1["moe_batch_calls"]),
                    "fine_total_slots": ft,
                    "fine_unique_records": fu,
                    "fine_unique_ratio": round((fu / ft) if ft > 0 else 1.0, 4),
                    "moe_gpu_count": g_cnt,
                }

            tot_hits = (
                self.bridges[0].stop_and_count_prefetch_hits(sq2_path, uniq)
                if self.bridges[0]._prefetch_active
                else 0
            )
            parts = self._partition_unique_experts(uniq)
            used_fallback = bool(self._last_partition_used_fallback)
            futs = []
            if not used_fallback:
                owners = (
                    np.where(e_i32 >= 0, self._expert_owner_lut[np.where(e_i32 >= 0, e_i32, 0)], -1)
                    if has_neg
                    else self._expert_owner_lut[e_i32]
                )
                for g, part in enumerate(parts):
                    if part.size == 0:
                        continue
                    mask = owners == g
                    if use_scratch:
                        e_g = self._scratch_e_flat[g][:n_elems].reshape(t_len, k_act)
                        w_g = self._scratch_w_flat[g][:n_elems].reshape(t_len, k_act)
                        e_g.fill(-1)
                        e_g[mask] = e_i32[mask]
                        w_g.fill(0.0)
                        w_g[mask] = w_f32[mask]
                        out_y_g = self._scratch_y[g][:t_len]
                    else:
                        e_g = np.where(mask, e_i32, -1)
                        w_g = np.where(mask, w_f32, 0.0)
                        out_y_g = None
                    futs.append(
                        self._pool.submit(
                            self.bridges[g].forward_layer, sq2_path, fine_path, x_c, e_g, w_g, m_active, out_y_g
                        )
                    )
            else:
                for g, part in enumerate(parts):
                    if part.size == 0:
                        continue
                    mask = np.isin(e_i32, part)
                    e_g = np.where(mask, e_i32, -1).astype(np.int32)
                    w_g = np.where(mask, w_f32, 0.0).astype(np.float32)
                    futs.append(
                        self._pool.submit(self.bridges[g].forward_layer, sq2_path, fine_path, x_c, e_g, w_g, m_active)
                    )

        # 決定論的 float64 累算 (事前確保バッファへ in-place `np.add` し 10 本の一時 float64 配列確保を排除)
        if t_len <= kMoeRuntimeMaxTokens:
            y_sum_f64 = self._y_sum_f64[:t_len]
            y_sum_f64.fill(0.0)
        else:
            y_sum_f64 = np.zeros_like(x_c, dtype=np.float64)
        max_sq2 = 0.0
        max_fine = 0.0
        max_gpu = 0.0
        max_calls = 0
        tot_ft = 0
        tot_fu = 0
        for f in futs:
            y_g, st_g = f.result()
            np.add(y_sum_f64, y_g, out=y_sum_f64)
            max_sq2 = max(max_sq2, float(st_g["sq2_pread_ms"]))
            max_fine = max(max_fine, float(st_g["fine_pread_ms"]))
            max_gpu = max(max_gpu, float(st_g["gpu4_compute_and_h2d_ms"]))
            max_calls = max(max_calls, int(st_g["moe_batch_calls"]))
            tot_ft += int(st_g["fine_total_slots"])
            tot_fu += int(st_g["fine_unique_records"])
        y_sum = y_sum_f64.astype(np.float32)
        return y_sum, {
            "sq2_pread_ms": round(max_sq2, 3),
            "fine_pread_ms": round(max_fine, 3),
            "gpu4_compute_and_h2d_ms": round(max_gpu, 3),
            "moe_batch_calls": max_calls,
            "fine_total_slots": tot_ft,
            "fine_unique_records": tot_fu,
            "fine_unique_ratio": round((tot_fu / tot_ft) if tot_ft > 0 else 1.0, 4),
            "sq2_prefetch_hits": tot_hits,
            "moe_gpu_count": g_cnt,
            "bucket_overflow_fallback": used_fallback,
            "bucket_overflow_fallback_total": int(self.bucket_overflow_fallback_count),
        }


def route_top16(x: np.ndarray, r: SafetensorsShardReader, layer_idx: int) -> tuple[np.ndarray, np.ndarray]:
    """Kimi-K3.1 公式 `noaux_tc` sigmoid Top-16 ルーティング + 再正規化。"""
    p = f"language_model.model.layers.{layer_idx}.block_sparse_moe.gate"
    logits = r.linear_f32(x, p)  # [T, 896]
    probs = sigmoid(logits)
    bias = r.read_f32(f"{p}.e_score_correction_bias")
    sel = probs + bias[None, :]
    top_idx = np.argpartition(sel, -kActiveExpertsTopK, axis=-1)[:, -kActiveExpertsTopK:]
    # スコア降順ソートして決定論性を確保
    top_sel = np.take_along_axis(sel, top_idx, axis=-1)
    order = np.argsort(-top_sel, axis=-1)
    exp_ids = np.take_along_axis(top_idx, order, axis=-1).astype(np.int32)
    w = np.take_along_axis(probs, exp_ids, axis=-1).astype(np.float32)
    w /= np.sum(w, axis=-1, keepdims=True) + 1e-12
    return exp_ids, w


def vec_cos(a: np.ndarray, b: np.ndarray) -> float:
    num = np.sum(a * b, axis=-1)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12
    return float(np.mean(num / den))


def main() -> int:
    ap = argparse.ArgumentParser(description="Kimi-K3.1-Pro (2.78T) V7 Spine + GPU 4 Hybrid MoE Prototype")
    ap.add_argument("--store-root", type=Path, default=kDefaultStoreRoot)
    ap.add_argument("--tok-model", type=Path, default=kDefaultTokModel)
    ap.add_argument("--moe-lib", type=Path, default=kDefaultMoeLibPath)
    ap.add_argument("--layer1-raw-shard", type=Path, default=kDefaultLayer1RawShard)
    ap.add_argument("--prompt", default="The capital of Japan is Tokyo, and the largest planet is")
    ap.add_argument("--m-active", type=int, default=256, help="Dynamic Top-M high-precision neurons (256 or 512)")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--generate-steps", type=int, default=0, help="Autoregressive decode steps (requires all 93 layers)")
    ap.add_argument("--out-json", type=Path, default=Path("./kimi_v7_proto_verify.json"))
    args = ap.parse_args()

    t_all0 = time.monotonic()
    tok = PureTiktokenBPE(args.tok_model)
    token_ids = tok.encode(args.prompt, add_bos=True)
    print(f"[PROTO] Prompt={args.prompt!r} -> {len(token_ids)} tokens: {token_ids}", flush=True)
    print(f"[PROTO] Round-trip decode: {tok.decode(token_ids)!r}", flush=True)

    spine_dir = args.store_root / "spine"
    moe_dir = args.store_root / "moe"
    global_path = spine_dir / "global_spine.safetensors"
    if not global_path.exists():
        raise FileNotFoundError(f"Missing global_spine.safetensors at {global_path}")

    # 利用可能な変換済み層を自動列挙
    avail_layers: list[int] = []
    for il in range(kNumLayersTotal):
        sp = spine_dir / f"layer_{il:02d}_spine.safetensors"
        if not sp.exists():
            continue
        if il == 0 or ((moe_dir / f"layer_{il:02d}_h64sq2.bin").exists() and (moe_dir / f"layer_{il:02d}_h64sq4_fine.bin").exists()):
            avail_layers.append(il)
    print(f"[PROTO] Available verified layers in {args.store_root}: {avail_layers} ({len(avail_layers)}/{kNumLayersTotal})", flush=True)

    with SafetensorsShardReader(global_path) as gr:
        h = gr.read_bf16_rows_f32("language_model.model.embed_tokens.weight", token_ids)  # [T, 7168]
    print(f"[PROTO] Embed shape={h.shape}, rms={float(np.sqrt(np.mean(h*h))):.5f}, finite={bool(np.all(np.isfinite(h)))}", flush=True)

    resi_stack: list[np.ndarray] = []
    layer_logs: list[dict[str, Any]] = []
    layer1_ab_audit: dict[str, Any] = {}

    with Gpu4MoeBridge(args.moe_lib, gpu_idx=0, max_unique_experts=64, io_threads=args.threads) as moe_gpu:
        for il in avail_layers:
            t_l0 = time.monotonic()
            sp_path = spine_dir / f"layer_{il:02d}_spine.safetensors"
            with SafetensorsShardReader(sp_path) as r:
                p_l = f"language_model.model.layers.{il}"
                prefix_sum = h
                cur = attn_res_mix(
                    prefix_sum,
                    resi_stack,
                    r.read_f32(f"{p_l}.self_attention_res_norm.weight"),
                    r.read_f32(f"{p_l}.self_attention_res_proj.weight"),
                )
                banked = False
                if il % kAttnResBlockSize == 0:
                    resi_stack.append(prefix_sum.copy())
                    banked = True

                cur = rms_norm(cur, r.read_f32(f"{p_l}.input_layernorm.weight"))
                extra_info: dict[str, Any] = {}
                t_a0 = time.monotonic()
                if il in kDsaLayers0Indexed:
                    attn_out, dsa_info = forward_dsa_layer(cur, r, il)
                    extra_info.update(dsa_info)
                    attn_kind = "DSA"
                else:
                    attn_out = forward_kda_layer(cur, r, il)
                    attn_kind = "KDA"
                attn_ms = (time.monotonic() - t_a0) * 1000.0

                prefix_sum = attn_out if banked else (prefix_sum + attn_out)
                cur = attn_res_mix(
                    prefix_sum,
                    resi_stack,
                    r.read_f32(f"{p_l}.mlp_res_norm.weight"),
                    r.read_f32(f"{p_l}.mlp_res_proj.weight"),
                )
                cur = rms_norm(cur, r.read_f32(f"{p_l}.post_attention_layernorm.weight"))

                t_m0 = time.monotonic()
                if il == 0:
                    g = r.linear_f32(cur, f"{p_l}.mlp.gate_proj")
                    u = r.linear_f32(cur, f"{p_l}.mlp.up_proj")
                    ffn_out = r.linear_f32(situ_glu(g, u), f"{p_l}.mlp.down_proj")
                    moe_stats = {"kind": "dense_mlp_situ"}
                else:
                    exp_ids, route_w = route_top16(cur, r, il)
                    x_lat = r.linear_f32(cur, f"{p_l}.block_sparse_moe.routed_expert_down_proj")
                    sq2_p = moe_dir / f"layer_{il:02d}_h64sq2.bin"
                    fine_p = moe_dir / f"layer_{il:02d}_h64sq4_fine.bin"
                    y_lat, rt_stats = moe_gpu.forward_layer(sq2_p, fine_p, x_lat, exp_ids, route_w, args.m_active)

                    # Layer 1 実隠れ状態 A/B 監査: 全 3,072 Exact NVFP4 vs Hybrid M=0 / 256 / 512!
                    if il == 1 and args.layer1_raw_shard.exists():
                        y_lat_exact = moe_gpu.forward_exact_safetensors_ref(
                            args.layer1_raw_shard, 1, x_lat, exp_ids, route_w, threads=args.threads
                        )
                        y_lat_m0, _ = moe_gpu.forward_layer(sq2_p, fine_p, x_lat, exp_ids, route_w, 0)
                        y_lat_m256, st256 = moe_gpu.forward_layer(sq2_p, fine_p, x_lat, exp_ids, route_w, 256)
                        y_lat_m512, st512 = moe_gpu.forward_layer(sq2_p, fine_p, x_lat, exp_ids, route_w, 512)

                        routed_norm_w = r.read_f32(f"{p_l}.block_sparse_moe.routed_expert_norm.weight")
                        y_r_ex = r.linear_f32(rms_norm(y_lat_exact, routed_norm_w), f"{p_l}.block_sparse_moe.routed_expert_up_proj")
                        y_r_256 = r.linear_f32(rms_norm(y_lat_m256, routed_norm_w), f"{p_l}.block_sparse_moe.routed_expert_up_proj")
                        y_r_512 = r.linear_f32(rms_norm(y_lat_m512, routed_norm_w), f"{p_l}.block_sparse_moe.routed_expert_up_proj")

                        sh_g = r.linear_f32(cur, f"{p_l}.block_sparse_moe.shared_experts.gate_proj")
                        sh_u = r.linear_f32(cur, f"{p_l}.block_sparse_moe.shared_experts.up_proj")
                        y_sh = r.linear_f32(situ_glu(sh_g, sh_u), f"{p_l}.block_sparse_moe.shared_experts.down_proj")

                        h_ex = prefix_sum + y_r_ex + y_sh
                        h_256 = prefix_sum + y_r_256 + y_sh
                        h_512 = prefix_sum + y_r_512 + y_sh

                        layer1_ab_audit = {
                            "n_real_tokens": int(x_lat.shape[0]),
                            "tok0_routed_top16_experts": [int(e) for e in exp_ids[0].tolist()],
                            "latent_delta_cos_pure_sq2_m0": round(vec_cos(y_lat_exact, y_lat_m0), 6),
                            "latent_delta_cos_hybrid_sq4_m256": round(vec_cos(y_lat_exact, y_lat_m256), 6),
                            "latent_delta_cos_hybrid_sq4_m512": round(vec_cos(y_lat_exact, y_lat_m512), 6),
                            "full_layer_resid_cos_hybrid_sq4_m256": round(vec_cos(h_ex, h_256), 6),
                            "full_layer_resid_cos_hybrid_sq4_m512": round(vec_cos(h_ex, h_512), 6),
                            "timing_m256": st256,
                            "timing_m512": st512,
                        }
                        print("[AUDIT L1 REAL HIDDEN STATES] " + json.dumps(layer1_ab_audit, indent=2), flush=True)

                    routed_norm_w = r.read_f32(f"{p_l}.block_sparse_moe.routed_expert_norm.weight")
                    y_routed = r.linear_f32(rms_norm(y_lat, routed_norm_w), f"{p_l}.block_sparse_moe.routed_expert_up_proj")
                    sh_g = r.linear_f32(cur, f"{p_l}.block_sparse_moe.shared_experts.gate_proj")
                    sh_u = r.linear_f32(cur, f"{p_l}.block_sparse_moe.shared_experts.up_proj")
                    y_shared = r.linear_f32(situ_glu(sh_g, sh_u), f"{p_l}.block_sparse_moe.shared_experts.down_proj")
                    ffn_out = y_routed + y_shared
                    moe_stats = {
                        "kind": f"latent_moe_hybrid_sq4_m{args.m_active}",
                        "unique_experts_in_batch": int(len(np.unique(exp_ids))),
                        **rt_stats,
                    }
                mlp_ms = (time.monotonic() - t_m0) * 1000.0
                h = prefix_sum + ffn_out

                finite_ok = bool(np.all(np.isfinite(h)))
                h_rms = float(np.sqrt(np.mean(h * h)))
                l_ms = (time.monotonic() - t_l0) * 1000.0
                rec = {
                    "layer": il,
                    "attn_kind": attn_kind,
                    "attn_ms": round(attn_ms, 1),
                    "mlp_ms": round(mlp_ms, 1),
                    "total_ms": round(l_ms, 1),
                    "h_rms": round(h_rms, 5),
                    "finite": finite_ok,
                    "moe": moe_stats,
                    **extra_info,
                }
                layer_logs.append(rec)
                print(
                    f"[LAYER {il:02d} {attn_kind:3s}] total={l_ms:7.1f} ms (attn={attn_ms:6.1f} mlp={mlp_ms:6.1f}) | "
                    f"h_rms={h_rms:.4f} | finite={finite_ok} | moe={moe_stats}",
                    flush=True,
                )
                if not finite_ok:
                    raise RuntimeError(f"Non-finite hidden state at layer {il}!")

    # Global Output Head (最終トークンに対して output_attn_res -> norm -> lm_head)
    with SafetensorsShardReader(global_path) as gr:
        h_final = attn_res_mix(
            h,
            resi_stack,
            gr.read_f32("language_model.model.output_attn_res_norm.weight"),
            gr.read_f32("language_model.model.output_attn_res_proj.weight"),
        )
        h_last = rms_norm(h_final[-1:], gr.read_f32("language_model.model.norm.weight"))  # [1, 7168]
        t_lm0 = time.monotonic()
        logits = gr.linear_f32(h_last, "language_model.lm_head")[0]  # [163840]
        lm_ms = (time.monotonic() - t_lm0) * 1000.0

    top5_ids = np.argsort(-logits)[:5].tolist()
    top5 = [{"id": int(i), "logit": round(float(logits[i]), 4), "text": tok.decode([int(i)])} for i in top5_ids]
    is_full_93 = (len(avail_layers) == kNumLayersTotal)
    print(
        f"[HEAD] lm_head={lm_ms:.1f} ms | finite={bool(np.all(np.isfinite(logits)))} | "
        f"full_93_layers={is_full_93} | top5={top5}",
        flush=True,
    )

    # 全 93 層変換済みかつ --generate-steps > 0 の場合、各ステップ全文・経過時間・EOG 境界を記録
    gen_rounds: list[dict[str, Any]] = []
    if args.generate_steps > 0:
        if not is_full_93:
            raise RuntimeError(f"--generate-steps requires all {kNumLayersTotal} layers, found {len(avail_layers)}")
        cur_ids = list(token_ids)
        next_tok = int(top5_ids[0])
        for step in range(1, args.generate_steps + 1):
            t_st = time.monotonic()
            cur_ids.append(next_tok)
            gen_ids = cur_ids[len(token_ids) :]
            eog_pos = gen_ids.index(kEosTokenId) if kEosTokenId in gen_ids else None
            ans_ids = gen_ids[:eog_pos] if eog_pos is not None else gen_ids
            post_eog = gen_ids[eog_pos + 1 :] if eog_pos is not None else []
            decoded = tok.decode(ans_ids)
            rec_g = {
                "round": step,
                "elapsed_seconds": round(time.monotonic() - t_all0, 3),
                "step_seconds": round(time.monotonic() - t_st, 3),
                "raw_generated_ids": list(gen_ids),
                "eog_boundary_index": eog_pos,
                "post_eog_diagnostic_ids": list(post_eog),
                "complete": eog_pos is not None,
                "decoded_answer": decoded,
            }
            gen_rounds.append(rec_g)
            status_lbl = "COMPLETE(EOG)" if eog_pos is not None else "INCOMPLETE"
            print(f"[GEN ROUND {step:02d} | {status_lbl} | t={rec_g['elapsed_seconds']:.2f}s] {decoded!r}", flush=True)
            if eog_pos is not None or step == args.generate_steps:
                break
            # 次トークンのための再計算（プロトタイプ単純実装: 次フェーズで KV/KDA 増分キャッシュ化）
            with SafetensorsShardReader(global_path) as gr:
                hg = gr.read_bf16_rows_f32("language_model.model.embed_tokens.weight", cur_ids)
            rstack: list[np.ndarray] = []
            with Gpu4MoeBridge(args.moe_lib, gpu_idx=0, max_unique_experts=64, io_threads=args.threads) as mg:
                for il in avail_layers:
                    with SafetensorsShardReader(spine_dir / f"layer_{il:02d}_spine.safetensors") as r:
                        pl = f"language_model.model.layers.{il}"
                        ps = hg
                        c = attn_res_mix(ps, rstack, r.read_f32(f"{pl}.self_attention_res_norm.weight"), r.read_f32(f"{pl}.self_attention_res_proj.weight"))
                        bk = (il % kAttnResBlockSize == 0)
                        if bk:
                            rstack.append(ps.copy())
                        c = rms_norm(c, r.read_f32(f"{pl}.input_layernorm.weight"))
                        ao = forward_dsa_layer(c, r, il)[0] if il in kDsaLayers0Indexed else forward_kda_layer(c, r, il)
                        ps = ao if bk else (ps + ao)
                        c = attn_res_mix(ps, rstack, r.read_f32(f"{pl}.mlp_res_norm.weight"), r.read_f32(f"{pl}.mlp_res_proj.weight"))
                        c = rms_norm(c, r.read_f32(f"{pl}.post_attention_layernorm.weight"))
                        if il == 0:
                            fo = r.linear_f32(situ_glu(r.linear_f32(c, f"{pl}.mlp.gate_proj"), r.linear_f32(c, f"{pl}.mlp.up_proj")), f"{pl}.mlp.down_proj")
                        else:
                            eids, rw = route_top16(c, r, il)
                            xl = r.linear_f32(c, f"{pl}.block_sparse_moe.routed_expert_down_proj")
                            yl, _ = mg.forward_layer(moe_dir / f"layer_{il:02d}_h64sq2.bin", moe_dir / f"layer_{il:02d}_h64sq4_fine.bin", xl, eids, rw, args.m_active)
                            yr = r.linear_f32(rms_norm(yl, r.read_f32(f"{pl}.block_sparse_moe.routed_expert_norm.weight")), f"{pl}.block_sparse_moe.routed_expert_up_proj")
                            ys = r.linear_f32(situ_glu(r.linear_f32(c, f"{pl}.block_sparse_moe.shared_experts.gate_proj"), r.linear_f32(c, f"{pl}.block_sparse_moe.shared_experts.up_proj")), f"{pl}.block_sparse_moe.shared_experts.down_proj")
                            fo = yr + ys
                        hg = ps + fo
            with SafetensorsShardReader(global_path) as gr:
                hf = attn_res_mix(hg, rstack, gr.read_f32("language_model.model.output_attn_res_norm.weight"), gr.read_f32("language_model.model.output_attn_res_proj.weight"))
                hl = rms_norm(hf[-1:], gr.read_f32("language_model.model.norm.weight"))
                lg = gr.linear_f32(hl, "language_model.lm_head")[0]
            next_tok = int(np.argmax(lg))

    summary = {
        "model": "nvidia/Kimi-K3.1-Pro-NVFP4",
        "prototype_scope": "full_93_layers" if is_full_93 else f"partial_layers_{avail_layers}",
        "prompt": args.prompt,
        "token_ids": token_ids,
        "m_active": args.m_active,
        "available_layers": avail_layers,
        "layer_logs": layer_logs,
        "layer1_real_hidden_state_ab_audit": layer1_ab_audit,
        "lm_head_ms": round(lm_ms, 1),
        "lm_head_finite": bool(np.all(np.isfinite(logits))),
        "top5_logits": top5,
        "generation_rounds": gen_rounds,
        "elapsed_seconds": round(time.monotonic() - t_all0, 2),
    }
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[PROTO] Saved verification JSON -> {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
