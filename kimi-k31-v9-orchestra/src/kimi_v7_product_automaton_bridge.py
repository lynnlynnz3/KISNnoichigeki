#!/usr/bin/env python3
"""
SPDX-License-Identifier: MIT
KISNnoichigeki V7.5 — Python ctypes Bridge for C++ Product Automaton Drafter & Logit Guard.

責務 (Responsibility):
  - `libkimi_v7_automaton_drafter.so` (または `.dylib`) の C ABI を安全にラップし、
    `KimiNozoEngine` から 1 呼び出し `< 0.5 ms` で以下を利用可能にする:
      1. Static + Online Hippocampus Kimi-WFSA (1..6-gram 遷移グラフ / .kwfsa 原子保存・読込)
      2. Dynamic Context-SAM (O(N) 増分キャッシュ付き Blumer Suffix Automaton)
      3. 直積ガードオートマトン (UTF-8 8 状態 DFA ⊗ Anti-Echo DFA ⊗ Cycle-Breaker DFA
         ⊗ Code-Fence Syntax PDA ⊗ Aho-Corasick Policy DFA)
      4. DSpark ニューラル木 + pos+1 確率分布で誘導する融合ツリー構築 (`build_fused_tree`)
         および純オートマトンモード (`KIMI_AUTO_MODE_PURE_AUTOMATON`)
      5. 検証時ロジットへの直積ガード適用 (`mask_tree_logits` / `mask_single_logits_1d`)

ここでは扱わないこと (Out of Scope):
  - DSpark GPU 推論そのもの (`kimi_v7_dspark_bridge.py` が担当)。
  - Static WFSA 用コーパスの収集・蒸留オーケストレーション (`build_kimi_wfsa_corpus.py` が担当)。

所有権・スレッド安全性 (Ownership & Thread Safety):
  - `KimiProductAutomatonEngine` が C++ 側 `KimiAutomatonHandle*` を単独所有する。
  - `close()` または `with` 文終了時に必ず解放する (`__del__` は二重解放防止済み)。
  - 同一インスタンスへのアクセスは呼び出し側 (`KimiNozoEngine.lock`) で直列化する。
"""

from __future__ import annotations

import ctypes
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from kimi_v7_fast_proto import build_tree_verify_plan, kKimiTreeMaxNodes

# ---- C ABI 定数ミラー (kimi_v7_automaton_drafter.h と厳密一致) ----
kAutoMaxTreeNodes: int = 32
kAutoWfsaMaxOrderTokens: int = 6
kAutoDefaultTopKGuardScan: int = 64
kAutoDefaultDsparkRootTopK: int = 32  # WFSA 誘導用に DSpark pos+1 から抽出する上位確率候補数 [tokens]

kAutoGuardUtf8Bit: int = 1 << 0
kAutoGuardAntiEchoBit: int = 1 << 1
kAutoGuardCycleBreakerBit: int = 1 << 2
kAutoGuardSyntaxPdaBit: int = 1 << 3
kAutoGuardPolicyDfaBit: int = 1 << 4
kAutoGuardAllBits: int = (
    kAutoGuardUtf8Bit
    | kAutoGuardAntiEchoBit
    | kAutoGuardCycleBreakerBit
    | kAutoGuardSyntaxPdaBit
    | kAutoGuardPolicyDfaBit
)

kAutoNodeSrcAnchor: int = 0
kAutoNodeSrcDspark: int = 1
kAutoNodeSrcSam: int = 2
kAutoNodeSrcWfsa: int = 3
kAutoNodeSrcConsensus: int = 4

kAutoModePureAutomaton: int = 0
kAutoModeHybridDsparkGuided: int = 1

kDefaultAutoLibSearchNames: tuple[str, ...] = (
    "libkimi_v7_automaton_drafter.so",
    "libkimi_v7_automaton_drafter_mac.dylib",
)


class KimiAutoTreeConfigC(ctypes.Structure):
    _fields_ = [
        ("tree_budget_nodes", ctypes.c_int32),
        ("mode", ctypes.c_int32),
        ("guard_flags", ctypes.c_uint32),
        ("sam_direct_min_match_tokens", ctypes.c_int32),
        ("sam_direct_min_draft_tokens", ctypes.c_int32),
        ("sam_leaf_min_match_tokens", ctypes.c_int32),
        ("wfsa_min_order_tokens", ctypes.c_int32),
        ("max_branch_width", ctypes.c_int32),
        ("max_depth_nodes", ctypes.c_int32),
        ("min_dspark_keep_nodes", ctypes.c_int32),
        ("anti_echo_min_match_tokens", ctypes.c_int32),
        ("cycle_max_period_tokens", ctypes.c_int32),
        ("wfsa_score_weight", ctypes.c_float),
        ("sam_score_bonus", ctypes.c_float),
        ("consensus_score_bonus", ctypes.c_float),
    ]


class KimiAutoTreeResultC(ctypes.Structure):
    _fields_ = [
        ("num_nodes", ctypes.c_int32),
        ("token_ids", ctypes.c_int32 * kAutoMaxTreeNodes),
        ("parent_idx", ctypes.c_int32 * kAutoMaxTreeNodes),
        ("depths", ctypes.c_int32 * kAutoMaxTreeNodes),
        ("node_source", ctypes.c_uint8 * kAutoMaxTreeNodes),
        ("node_strict_mask", ctypes.c_uint8 * kAutoMaxTreeNodes),
        ("node_scores", ctypes.c_float * kAutoMaxTreeNodes),
        ("dspark_nodes_kept", ctypes.c_int32),
        ("sam_nodes_added", ctypes.c_int32),
        ("wfsa_nodes_added", ctypes.c_int32),
        ("consensus_nodes", ctypes.c_int32),
        ("guard_pruned_candidates", ctypes.c_int32),
        ("used_direct_sam", ctypes.c_int32),
        ("build_ms", ctypes.c_double),
    ]


class KimiAutoGuardStatsC(ctypes.Structure):
    _fields_ = [
        ("utf8_masked_nodes", ctypes.c_int32),
        ("anti_echo_banned_tokens", ctypes.c_int32),
        ("cycle_banned_tokens", ctypes.c_int32),
        ("syntax_pda_banned_tokens", ctypes.c_int32),
        ("policy_dfa_banned_tokens", ctypes.c_int32),
        ("mask_ms", ctypes.c_double),
    ]


class KimiAutoWfsaStatsC(ctypes.Structure):
    _fields_ = [
        ("vocab_size", ctypes.c_int32),
        ("max_order_tokens", ctypes.c_int32),
        ("num_states", ctypes.c_int64),
        ("num_transitions", ctypes.c_int64),
        ("total_observed_tokens", ctypes.c_int64),
        ("estimated_ram_bytes", ctypes.c_int64),
    ]


class KimiAutoCrosswordConfigC(ctypes.Structure):
    _fields_ = [
        ("guard_flags", ctypes.c_uint32),
        ("anti_echo_min_match_tokens", ctypes.c_int32),
        ("cycle_max_period_tokens", ctypes.c_int32),
        ("top_k_guard_scan", ctypes.c_int32),
        ("prose_margin", ctypes.c_float),
        ("prose_min_prob_ratio", ctypes.c_float),
        ("code_margin", ctypes.c_float),
        ("code_min_prob_ratio", ctypes.c_float),
        ("protect_first_n_gen_tokens", ctypes.c_int32),
        ("protect_digits_and_units", ctypes.c_int32),
    ]


class KimiAutoVerifyResultC(ctypes.Structure):
    _fields_ = [
        ("num_winner_nodes", ctypes.c_int32),
        ("winner_nodes", ctypes.c_int32 * kAutoMaxTreeNodes),
        ("bonus_token_id", ctypes.c_int32),
        ("strict_accepts", ctypes.c_int32),
        ("crossword_prose_accepts", ctypes.c_int32),
        ("crossword_code_accepts", ctypes.c_int32),
        ("fact_lock_rejects", ctypes.c_int32),
        ("guard_rejects", ctypes.c_int32),
        ("guard_stats", KimiAutoGuardStatsC),
        ("verify_ms", ctypes.c_double),
        ("node_top1_margin", ctypes.c_float * kAutoMaxTreeNodes),
        ("bonus_top1_margin", ctypes.c_float),
    ]


class KimiAutoPrefixStateC(ctypes.Structure):
    """現在生成プレフィックスの直積オートマトン状態スナップショット (`kimi_v7_automaton_drafter.h`)。"""

    _fields_ = [
        ("in_code_fence", ctypes.c_uint8),
        ("quote_mode", ctypes.c_uint8),
        ("in_code_syntax", ctypes.c_uint8),
        ("in_code_prose", ctypes.c_uint8),
        ("bracket_depth", ctypes.c_uint8),
        ("utf8_state", ctypes.c_int8),
        ("_pad", ctypes.c_uint8 * 2),
    ]


def resolve_automaton_lib_path(explicit_path: str | Path | None = None) -> Path:
    """共有ライブラリ `libkimi_v7_automaton_drafter.so` / `.dylib` の実パスを解決する。"""
    if explicit_path:
        p = Path(explicit_path).expanduser()
        if p.is_file():
            return p
        raise FileNotFoundError(f"Automaton drafter library not found: {p}")

    here = Path(__file__).resolve().parent
    candidates: list[Path] = []
    for name in kDefaultAutoLibSearchNames:
        candidates.append(here / name)
        candidates.append(Path.cwd() / name)
        candidates.append(Path(__file__).resolve().parent.parent / "build" / name)
        candidates.append(Path("/tmp") / name)
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "Could not locate libkimi_v7_automaton_drafter.so/.dylib; "
        "build kimi_v7_automaton_drafter.cpp or pass explicit lib_path."
    )


def _configure_c_signatures(lib: ctypes.CDLL) -> None:
    """全 C ABI 関数の引数型・戻り値型を明示設定する (64-bit ポインタ切り詰め防止)。"""
    c_vp = ctypes.c_void_p
    c_i32 = ctypes.c_int32
    c_i64 = ctypes.c_int64
    c_u32 = ctypes.c_uint32
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_f32p = ctypes.POINTER(ctypes.c_float)

    lib.kimi_auto_create.argtypes = [c_i32, c_i32]
    lib.kimi_auto_create.restype = c_vp

    lib.kimi_auto_destroy.argtypes = [c_vp]
    lib.kimi_auto_destroy.restype = None

    lib.kimi_auto_register_vocab_bytes.argtypes = [c_vp, c_u8p, c_i64, c_i32p, c_i32, c_i32p, c_i32]
    lib.kimi_auto_register_vocab_bytes.restype = c_i32

    lib.kimi_auto_policy_clear.argtypes = [c_vp]
    lib.kimi_auto_policy_clear.restype = None

    lib.kimi_auto_policy_add_pattern.argtypes = [c_vp, c_u8p, c_i32]
    lib.kimi_auto_policy_add_pattern.restype = c_i32

    lib.kimi_auto_wfsa_clear.argtypes = [c_vp]
    lib.kimi_auto_wfsa_clear.restype = None

    lib.kimi_auto_wfsa_observe_tokens.argtypes = [c_vp, c_i32p, c_i32, c_u32]
    lib.kimi_auto_wfsa_observe_tokens.restype = c_i64

    lib.kimi_auto_wfsa_save_file.argtypes = [c_vp, ctypes.c_char_p]
    lib.kimi_auto_wfsa_save_file.restype = c_i32

    lib.kimi_auto_wfsa_load_file.argtypes = [c_vp, ctypes.c_char_p, c_i32]
    lib.kimi_auto_wfsa_load_file.restype = c_i32

    lib.kimi_auto_wfsa_get_stats.argtypes = [c_vp, ctypes.POINTER(KimiAutoWfsaStatsC)]
    lib.kimi_auto_wfsa_get_stats.restype = c_i32

    lib.kimi_auto_default_tree_config.argtypes = [ctypes.POINTER(KimiAutoTreeConfigC)]
    lib.kimi_auto_default_tree_config.restype = None

    lib.kimi_auto_build_fused_tree.argtypes = [
        c_vp,
        c_i32p, c_i32,
        c_i32p, c_i32,
        c_i32p, c_i32,
        c_i32,
        c_i32p, c_i32,
        c_i32p, c_i32p, c_f32p, c_i32,
        c_i32p, c_f32p, c_i32,
        ctypes.POINTER(KimiAutoTreeConfigC),
        ctypes.POINTER(KimiAutoTreeResultC),
    ]
    lib.kimi_auto_build_fused_tree.restype = c_i32

    lib.kimi_auto_mask_tree_logits.argtypes = [
        c_vp,
        c_f32p, c_i32, c_i32,
        c_i32p, c_i32p,
        c_i32p, c_i32,
        c_i32p, c_i32,
        c_u32, c_i32, c_i32, c_i32,
        ctypes.POINTER(KimiAutoGuardStatsC),
    ]
    lib.kimi_auto_mask_tree_logits.restype = c_i32

    lib.kimi_auto_default_crossword_config.argtypes = [ctypes.POINTER(KimiAutoCrosswordConfigC)]
    lib.kimi_auto_default_crossword_config.restype = None

    lib.kimi_auto_guard_and_verify_tree.argtypes = [
        c_vp,
        c_f32p, c_i32, c_i32,
        c_i32p, c_i32p, c_u8p,
        c_i32p, c_i32,
        c_i32p, c_i32,
        c_i32p, c_i32,
        ctypes.POINTER(KimiAutoCrosswordConfigC),
        ctypes.POINTER(KimiAutoVerifyResultC),
    ]
    lib.kimi_auto_guard_and_verify_tree.restype = c_i32

    if hasattr(lib, "kimi_auto_query_prefix_state"):
        lib.kimi_auto_query_prefix_state.argtypes = [
            c_vp,
            c_i32p, c_i32,
            c_i32,
            ctypes.POINTER(KimiAutoPrefixStateC),
        ]
        lib.kimi_auto_query_prefix_state.restype = c_i32


def _as_i32_ptr(arr: np.ndarray | None) -> tuple[Any, int]:
    """空配列・None を安全に `(NULL, 0)` へ変換するヘルパ。"""
    if arr is None or arr.size == 0:
        return ctypes.POINTER(ctypes.c_int32)(), 0
    c_arr = np.ascontiguousarray(arr, dtype=np.int32)
    return c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), int(c_arr.size)


def _as_f32_ptr(arr: np.ndarray | None) -> tuple[Any, int]:
    if arr is None or arr.size == 0:
        return ctypes.POINTER(ctypes.c_float)(), 0
    c_arr = np.ascontiguousarray(arr, dtype=np.float32)
    return c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), int(c_arr.size)


class KimiProductAutomatonEngine:
    """Kimi-K3.1-Pro 専用 C++ 直積オートマトン・ドラフター＆ロジットガードの Python ラッパ。"""

    def __init__(
        self,
        *,
        vocab_size: int = 163840,
        wfsa_max_order_tokens: int = kAutoWfsaMaxOrderTokens,
        lib_path: str | Path | None = None,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.wfsa_max_order_tokens = int(wfsa_max_order_tokens)
        self.lib_path = resolve_automaton_lib_path(lib_path)
        self.lib = ctypes.CDLL(str(self.lib_path))
        _configure_c_signatures(self.lib)

        handle = self.lib.kimi_auto_create(self.vocab_size, self.wfsa_max_order_tokens)
        if not handle:
            raise RuntimeError(
                f"kimi_auto_create failed (vocab_size={self.vocab_size}, max_order={self.wfsa_max_order_tokens})"
            )
        self._handle: int | None = int(handle)
        self.vocab_registered: bool = False
        self._gpu_lib: ctypes.CDLL | None = None
        self._gpu_handle: int | None = None
        self._cached_vocab_bytes: np.ndarray | None = None
        self._cached_vocab_offsets: np.ndarray | None = None
        self._cached_special_ids: np.ndarray | None = None
        self._cached_policy_patterns: list[bytes] = []

    def _require_handle(self) -> ctypes.c_void_p:
        if not self._handle:
            raise RuntimeError("KimiProductAutomatonEngine handle is already closed")
        return ctypes.c_void_p(self._handle)

    def close(self) -> None:
        """C++ / CUDA ハンドルを解放する (複数回呼び出し安全)。"""
        if getattr(self, "_gpu_handle", None) and getattr(self, "_gpu_lib", None) is not None:
            self._gpu_lib.kimi_gpu_auto_destroy(ctypes.c_void_p(self._gpu_handle))
            self._gpu_handle = None
        if self._handle:
            self.lib.kimi_auto_destroy(ctypes.c_void_p(self._handle))
            self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> KimiProductAutomatonEngine:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def register_vocab_bytes(
        self,
        id_to_bytes: dict[int, bytes],
        *,
        special_ground_ids: set[int] | frozenset[int] = frozenset(),
    ) -> float:
        """全語彙のバイト列を C++ 側へ 1 回だけ登録し、UTF-8 8 状態遷移表等を構築する。戻り値は所要時間 [ms]。"""
        t0 = time.monotonic()
        chunks: list[bytes] = []
        offsets = np.zeros(self.vocab_size + 1, dtype=np.int32)
        cur_off = 0
        for tid in range(self.vocab_size):
            b = id_to_bytes.get(tid, b"")
            if b:
                chunks.append(b)
                cur_off += len(b)
            offsets[tid + 1] = cur_off

        joined = b"".join(chunks)
        bytes_np = np.frombuffer(joined, dtype=np.uint8)
        bytes_ptr = (
            bytes_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            if bytes_np.size > 0
            else ctypes.POINTER(ctypes.c_uint8)()
        )
        spec_np = np.array(sorted(int(x) for x in special_ground_ids), dtype=np.int32)
        spec_ptr, spec_n = _as_i32_ptr(spec_np)

        rc = int(
            self.lib.kimi_auto_register_vocab_bytes(
                self._require_handle(),
                bytes_ptr,
                ctypes.c_int64(int(bytes_np.size)),
                offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int32(self.vocab_size),
                spec_ptr,
                ctypes.c_int32(spec_n),
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_auto_register_vocab_bytes failed with rc={rc}")
        self._cached_vocab_bytes = bytes_np
        self._cached_vocab_offsets = offsets
        self._cached_special_ids = spec_np
        if self._gpu_handle and self._gpu_lib is not None:
            grc = int(
                self._gpu_lib.kimi_gpu_auto_register_vocab_bytes(
                    ctypes.c_void_p(self._gpu_handle),
                    bytes_ptr,
                    ctypes.c_int64(int(bytes_np.size)),
                    offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    ctypes.c_int32(self.vocab_size),
                    spec_ptr,
                    ctypes.c_int32(spec_n),
                )
            )
            if grc != 0:
                raise RuntimeError(f"kimi_gpu_auto_register_vocab_bytes failed with rc={grc}")
        self.vocab_registered = True
        return (time.monotonic() - t0) * 1000.0

    def clear_policy_patterns(self) -> None:
        self.lib.kimi_auto_policy_clear(self._require_handle())
        self._cached_policy_patterns.clear()
        if self._gpu_handle and self._gpu_lib is not None:
            self._gpu_lib.kimi_gpu_auto_policy_clear(ctypes.c_void_p(self._gpu_handle))

    def add_policy_patterns(self, patterns: Sequence[str | bytes]) -> int:
        """Aho-Corasick ポリシー DFA へ禁止パターンを追加する。"""
        added = 0
        for raw in patterns:
            b = raw.encode("utf-8") if isinstance(raw, str) else bytes(raw)
            if not b:
                continue
            arr = np.frombuffer(b, dtype=np.uint8)
            rc = int(
                self.lib.kimi_auto_policy_add_pattern(
                    self._require_handle(),
                    arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.c_int32(int(arr.size)),
                )
            )
            if rc != 0:
                raise RuntimeError(f"kimi_auto_policy_add_pattern failed for {raw!r} (rc={rc})")
            self._cached_policy_patterns.append(b)
            if self._gpu_handle and self._gpu_lib is not None:
                grc = int(
                    self._gpu_lib.kimi_gpu_auto_policy_add_pattern(
                        ctypes.c_void_p(self._gpu_handle),
                        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        ctypes.c_int32(int(arr.size)),
                    )
                )
                if grc != 0:
                    raise RuntimeError(f"kimi_gpu_auto_policy_add_pattern failed for {raw!r} (rc={grc})")
            added += 1
        return added

    def has_gpu_verifier(self) -> bool:
        return bool(self._gpu_handle and self._gpu_lib is not None)

    def attach_gpu_verifier(
        self,
        gpu_lib_path: str | Path,
        *,
        blocks_per_row: int = 4,
        device_idx: int = -1,
    ) -> dict[str, int]:
        """オプトイン: CUDA GPU 直積オートマトン (`libkimi_v7_gpu_automaton.so`, ~3.15 MiB VRAM) を接続する。

        マルチ GPU (8x V100 TP8 等) では `device_idx` に `lm_head` (`d_logits`) と同一の GPU 番号を指定し、
        クロス GPU ポインタ誤参照を防ぐ。
        """
        glib = ctypes.CDLL(str(Path(gpu_lib_path).expanduser().resolve()))
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        glib.kimi_gpu_auto_create.argtypes = [ctypes.c_int32, ctypes.c_int32]
        glib.kimi_gpu_auto_create.restype = ctypes.c_void_p
        has_create_on_dev = hasattr(glib, "kimi_gpu_auto_create_on_device")
        if has_create_on_dev:
            glib.kimi_gpu_auto_create_on_device.argtypes = [
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
            ]
            glib.kimi_gpu_auto_create_on_device.restype = ctypes.c_void_p
        glib.kimi_gpu_auto_destroy.argtypes = [ctypes.c_void_p]
        glib.kimi_gpu_auto_destroy.restype = None
        glib.kimi_gpu_auto_register_vocab_bytes.argtypes = [
            ctypes.c_void_p, c_u8_p, ctypes.c_int64, c_i32_p, ctypes.c_int32, c_i32_p, ctypes.c_int32,
        ]
        glib.kimi_gpu_auto_register_vocab_bytes.restype = ctypes.c_int32
        glib.kimi_gpu_auto_policy_clear.argtypes = [ctypes.c_void_p]
        glib.kimi_gpu_auto_policy_clear.restype = None
        glib.kimi_gpu_auto_policy_add_pattern.argtypes = [ctypes.c_void_p, c_u8_p, ctypes.c_int32]
        glib.kimi_gpu_auto_policy_add_pattern.restype = ctypes.c_int32
        glib.kimi_gpu_auto_guard_and_verify_tree.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,  # const float* d_logits (GPU pointer)
            ctypes.c_int32,
            ctypes.c_int32,
            c_i32_p,
            c_i32_p,
            c_u8_p,
            c_i32_p,
            ctypes.c_int32,
            c_i32_p,
            ctypes.c_int32,
            c_i32_p,
            ctypes.c_int32,
            ctypes.POINTER(KimiAutoCrosswordConfigC),
            ctypes.c_void_p,  # cudaStream_t
            ctypes.POINTER(KimiAutoVerifyResultC),
        ]
        glib.kimi_gpu_auto_guard_and_verify_tree.restype = ctypes.c_int32

        class _GpuMemInfoC(ctypes.Structure):
            _fields_ = [
                ("vocab_tables_bytes", ctypes.c_int64),
                ("policy_dfa_bytes", ctypes.c_int64),
                ("staging_scratch_bytes", ctypes.c_int64),
                ("total_vram_bytes", ctypes.c_int64),
            ]

        glib.kimi_gpu_auto_get_mem_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(_GpuMemInfoC)]
        glib.kimi_gpu_auto_get_mem_info.restype = ctypes.c_int32

        if has_create_on_dev:
            gh = glib.kimi_gpu_auto_create_on_device(
                ctypes.c_int32(self.vocab_size),
                ctypes.c_int32(int(blocks_per_row)),
                ctypes.c_int32(int(device_idx)),
            )
        else:
            gh = glib.kimi_gpu_auto_create(ctypes.c_int32(self.vocab_size), ctypes.c_int32(int(blocks_per_row)))
        if not gh:
            raise RuntimeError(
                f"kimi_gpu_auto_create failed (vocab_size={self.vocab_size}, device_idx={device_idx})"
            )
        self._gpu_lib = glib
        self._gpu_handle = int(gh)

        # 登録済みの語彙バイト列とポリシーパターンを GPU へ同期
        if self._cached_vocab_bytes is not None and self._cached_vocab_offsets is not None:
            bytes_ptr = (
                self._cached_vocab_bytes.ctypes.data_as(c_u8_p)
                if self._cached_vocab_bytes.size > 0
                else ctypes.POINTER(ctypes.c_uint8)()
            )
            spec_ptr, spec_n = _as_i32_ptr(self._cached_special_ids)
            grc = int(
                glib.kimi_gpu_auto_register_vocab_bytes(
                    ctypes.c_void_p(self._gpu_handle),
                    bytes_ptr,
                    ctypes.c_int64(int(self._cached_vocab_bytes.size)),
                    self._cached_vocab_offsets.ctypes.data_as(c_i32_p),
                    ctypes.c_int32(self.vocab_size),
                    spec_ptr,
                    ctypes.c_int32(spec_n),
                )
            )
            if grc != 0:
                raise RuntimeError(f"kimi_gpu_auto_register_vocab_bytes failed rc={grc}")
        for pat_b in self._cached_policy_patterns:
            arr = np.frombuffer(pat_b, dtype=np.uint8)
            grc = int(
                glib.kimi_gpu_auto_policy_add_pattern(
                    ctypes.c_void_p(self._gpu_handle),
                    arr.ctypes.data_as(c_u8_p),
                    ctypes.c_int32(int(arr.size)),
                )
            )
            if grc != 0:
                raise RuntimeError(f"kimi_gpu_auto_policy_add_pattern failed rc={grc}")

        mi = _GpuMemInfoC()
        glib.kimi_gpu_auto_get_mem_info(ctypes.c_void_p(self._gpu_handle), ctypes.byref(mi))
        return {
            "vocab_tables_bytes": int(mi.vocab_tables_bytes),
            "policy_dfa_bytes": int(mi.policy_dfa_bytes),
            "staging_scratch_bytes": int(mi.staging_scratch_bytes),
            "total_vram_bytes": int(mi.total_vram_bytes),
        }

    def clear_wfsa(self) -> None:
        self.lib.kimi_auto_wfsa_clear(self._require_handle())

    def observe_wfsa_tokens(self, token_ids: Sequence[int], *, weight_increment: int = 1) -> int:
        """トークン列を Kimi-WFSA へオンライン学習 (加算) する (`-1` は文書境界センチネル)。"""
        if len(token_ids) <= 1:
            return 0
        arr = np.ascontiguousarray(token_ids, dtype=np.int32)
        ptr, n = _as_i32_ptr(arr)
        rc = int(
            self.lib.kimi_auto_wfsa_observe_tokens(
                self._require_handle(),
                ptr,
                ctypes.c_int32(n),
                ctypes.c_uint32(max(1, int(weight_increment))),
            )
        )
        if rc < 0:
            raise RuntimeError(f"kimi_auto_wfsa_observe_tokens failed with rc={rc}")
        return rc

    def save_wfsa_atomic(self, file_path: str | Path) -> None:
        """`.kwfsa` バイナリファイルを一時ファイル経由で原子保存する (途中クラッシュ破損防止)。"""
        dst = Path(file_path).expanduser()
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
        rc = int(self.lib.kimi_auto_wfsa_save_file(self._require_handle(), str(tmp).encode("utf-8")))
        if rc != 0:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise OSError(f"kimi_auto_wfsa_save_file failed for {dst} (rc={rc})")
        os.replace(tmp, dst)

    def load_wfsa(self, file_path: str | Path, *, merge: bool = False) -> None:
        """`.kwfsa` バイナリファイルを読み込む (`merge=True` で既存状態へ合算)。"""
        src = Path(file_path).expanduser()
        rc = int(
            self.lib.kimi_auto_wfsa_load_file(
                self._require_handle(),
                str(src).encode("utf-8"),
                ctypes.c_int32(1 if merge else 0),
            )
        )
        if rc != 0:
            raise OSError(f"kimi_auto_wfsa_load_file failed for {src} (rc={rc})")

    def wfsa_stats(self) -> dict[str, int | float]:
        st = KimiAutoWfsaStatsC()
        rc = int(self.lib.kimi_auto_wfsa_get_stats(self._require_handle(), ctypes.byref(st)))
        if rc != 0:
            raise RuntimeError(f"kimi_auto_wfsa_get_stats failed (rc={rc})")
        return {
            "vocab_size": int(st.vocab_size),
            "max_order_tokens": int(st.max_order_tokens),
            "num_states": int(st.num_states),
            "num_transitions": int(st.num_transitions),
            "total_observed_tokens": int(st.total_observed_tokens),
            "estimated_ram_mib": round(float(st.estimated_ram_bytes) / (1024.0 * 1024.0), 3),
        }

    def default_tree_config(self) -> KimiAutoTreeConfigC:
        cfg = KimiAutoTreeConfigC()
        self.lib.kimi_auto_default_tree_config(ctypes.byref(cfg))
        return cfg

    def build_fused_tree_from_arrays(
        self,
        *,
        context_token_ids: Sequence[int],
        generated_len: int,
        session_memory_tokens: Sequence[int] | None = None,
        user_turn_tokens: Sequence[int] | None = None,
        stop_token_ids: Sequence[int] | set[int] | frozenset[int] | None = None,
        dspark_token_ids: Sequence[int] | None = None,
        dspark_parent_idx: Sequence[int] | None = None,
        dspark_cum_logp: Sequence[float] | None = None,
        dspark_root_probs: np.ndarray | None = None,
        dspark_root_top_ids: np.ndarray | Sequence[int] | None = None,
        dspark_root_top_probs: np.ndarray | Sequence[float] | None = None,
        dspark_root_top_k: int = kAutoDefaultDsparkRootTopK,
        config: KimiAutoTreeConfigC | None = None,
    ) -> dict[str, Any]:
        """配列入力から直積オートマトン融合ツリーを構築し `KisnTreeVerifyPlan` 込み辞書を返す。"""
        cfg = config if config is not None else self.default_tree_config()
        cfg.tree_budget_nodes = max(2, min(int(cfg.tree_budget_nodes), kKimiTreeMaxNodes))

        ctx_np = np.ascontiguousarray(context_token_ids, dtype=np.int32)
        sess_np = np.ascontiguousarray(session_memory_tokens, dtype=np.int32) if session_memory_tokens else None
        user_np = np.ascontiguousarray(user_turn_tokens, dtype=np.int32) if user_turn_tokens else None
        stop_np = np.ascontiguousarray(sorted(int(x) for x in stop_token_ids), dtype=np.int32) if stop_token_ids else None

        ds_tok_np = np.ascontiguousarray(dspark_token_ids, dtype=np.int32) if dspark_token_ids else None
        ds_par_np = np.ascontiguousarray(dspark_parent_idx, dtype=np.int32) if dspark_parent_idx else None
        ds_lp_np = np.ascontiguousarray(dspark_cum_logp, dtype=np.float32) if dspark_cum_logp else None
        ds_n = int(ds_tok_np.size) if (ds_tok_np is not None and ds_par_np is not None) else 0

        top_ids_np: np.ndarray | None = None
        top_probs_np: np.ndarray | None = None
        if (
            dspark_root_top_ids is not None
            and dspark_root_top_probs is not None
            and dspark_root_top_k > 0
        ):
            # 疎 Markov 等で既に抽出済みの Top-K があれば 163,840 全語彙 argpartition を完全省略
            raw_ids = np.ascontiguousarray(dspark_root_top_ids, dtype=np.int32).reshape(-1)
            raw_pr = np.ascontiguousarray(dspark_root_top_probs, dtype=np.float32).reshape(-1)
            k_eff = min(int(dspark_root_top_k), int(raw_ids.size), int(raw_pr.size))
            if k_eff > 0:
                top_ids_np = np.ascontiguousarray(raw_ids[:k_eff], dtype=np.int32)
                top_probs_np = np.ascontiguousarray(raw_pr[:k_eff], dtype=np.float32)
        elif dspark_root_probs is not None and dspark_root_probs.size > 0 and dspark_root_top_k > 0:
            p_arr = np.asarray(dspark_root_probs, dtype=np.float32).reshape(-1)
            k_eff = min(int(dspark_root_top_k), int(p_arr.size))
            if k_eff < int(p_arr.size):
                cand_idx = np.argpartition(p_arr, -k_eff)[-k_eff:]
                cand_idx = cand_idx[np.argsort(-p_arr[cand_idx])]
            else:
                cand_idx = np.argsort(-p_arr)
            top_ids_np = np.ascontiguousarray(cand_idx, dtype=np.int32)
            top_probs_np = np.ascontiguousarray(p_arr[cand_idx], dtype=np.float32)

        ctx_ptr, ctx_n = _as_i32_ptr(ctx_np)
        sess_ptr, sess_n = _as_i32_ptr(sess_np)
        user_ptr, user_n = _as_i32_ptr(user_np)
        stop_ptr, stop_n = _as_i32_ptr(stop_np)
        ds_tok_ptr, _ = _as_i32_ptr(ds_tok_np)
        ds_par_ptr, _ = _as_i32_ptr(ds_par_np)
        ds_lp_ptr, _ = _as_f32_ptr(ds_lp_np)
        rt_id_ptr, rt_k = _as_i32_ptr(top_ids_np)
        rt_pr_ptr, _ = _as_f32_ptr(top_probs_np)

        res_c = KimiAutoTreeResultC()
        rc = int(
            self.lib.kimi_auto_build_fused_tree(
                self._require_handle(),
                ctx_ptr, ctypes.c_int32(ctx_n),
                sess_ptr, ctypes.c_int32(sess_n),
                user_ptr, ctypes.c_int32(user_n),
                ctypes.c_int32(max(0, int(generated_len))),
                stop_ptr, ctypes.c_int32(stop_n),
                ds_tok_ptr, ds_par_ptr, ds_lp_ptr, ctypes.c_int32(ds_n),
                rt_id_ptr, rt_pr_ptr, ctypes.c_int32(rt_k),
                ctypes.byref(cfg),
                ctypes.byref(res_c),
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_auto_build_fused_tree failed with rc={rc}")

        n = int(res_c.num_nodes)
        tok_ids = [int(res_c.token_ids[i]) for i in range(n)]
        parents = [int(res_c.parent_idx[i]) for i in range(n)]
        depths = [int(res_c.depths[i]) for i in range(n)]
        sources = [int(res_c.node_source[i]) for i in range(n)]
        strict_mask = [bool(res_c.node_strict_mask[i]) for i in range(n)]
        scores = [float(res_c.node_scores[i]) for i in range(n)]

        plan = build_tree_verify_plan(tok_ids, parents)
        if int(res_c.used_direct_sam) != 0:
            src_label = "automaton_sam_direct"
        elif cfg.mode == kAutoModePureAutomaton:
            src_label = "automaton_pure"
        elif int(res_c.sam_nodes_added) > 0 or int(res_c.wfsa_nodes_added) > 0 or int(res_c.consensus_nodes) > 0:
            src_label = "automaton_dspark_hybrid"
        else:
            src_label = "dspark_guarded"

        return {
            "plan": plan,
            "token_ids": tok_ids,
            "parent_idx": parents,
            "depths": depths,
            "node_source": sources,
            "node_strict_mask": strict_mask,
            "node_scores": scores,
            "dspark_nodes_kept": int(res_c.dspark_nodes_kept),
            "sam_nodes_added": int(res_c.sam_nodes_added),
            "wfsa_nodes_added": int(res_c.wfsa_nodes_added),
            "consensus_nodes": int(res_c.consensus_nodes),
            "guard_pruned_candidates": int(res_c.guard_pruned_candidates),
            "used_direct_sam": bool(res_c.used_direct_sam),
            "sam_extended_nodes": int(res_c.sam_nodes_added) + int(res_c.wfsa_nodes_added),
            "build_ms": round(float(res_c.build_ms), 4),
            "source": src_label,
        }

    def draft_tree(
        self,
        *,
        context_token_ids: Sequence[int],
        anchor_token_id: int,
        pos0: int,
        generated_len: int,
        drafter: Any | None,
        global_reader: Any | None,
        tree_budget: int = kKimiTreeMaxNodes,
        temperature: float = 0.0,
        stop_token_ids: frozenset[int] | set[int] | None = None,
        session_memory_tokens: Sequence[int] | None = None,
        user_turn_tokens: Sequence[int] | None = None,
        pure_automaton: bool = False,
        guard_flags: int = kAutoGuardAllBits,
        wfsa_min_order_tokens: int = 2,
        min_dspark_keep_nodes: int = 8,
        sam_direct_min_draft_tokens: int = 4,
    ) -> dict[str, Any]:
        """`KimiNozoEngine` から直接呼ぶ高水準エントリポイント。

        動作:
          - `temperature > 0.0` (確率的 SpecInfer) の場合は無偏検証のため DSpark 単体木を返す。
          - `pure_automaton=True` の場合は GPU 呼出ゼロ (`< 0.5 ms`) で Static Kimi-WFSA + Dynamic SAM
            直積ツリーを構築する。
          - 通常 (ハイブリッド) 時はまず C++ 側でルート直下 SAM 直接鎖を試行し、該当しなければ
            DSpark の `draft_adaptive_tree` 結果 (木 + `node_draft_probs[0]`) を C++ 直積オートマトンへ
            渡して融合ツリーを構築する。
        """
        eff_budget = max(2, min(int(tree_budget), kKimiTreeMaxNodes))

        if float(temperature) > 0.0 and drafter is not None:
            res = drafter.draft_adaptive_tree(
                int(anchor_token_id),
                pos0=int(pos0),
                global_reader=global_reader,
                tree_budget=eff_budget,
                temperature=float(temperature),
            )
            res["source"] = "dspark"
            res["node_strict_mask"] = [False] * len(res["token_ids"])
            return res

        cfg = self.default_tree_config()
        cfg.tree_budget_nodes = eff_budget
        cfg.guard_flags = int(guard_flags)
        cfg.wfsa_min_order_tokens = max(1, int(wfsa_min_order_tokens))
        cfg.min_dspark_keep_nodes = max(1, min(int(min_dspark_keep_nodes), eff_budget - 1))
        cfg.sam_direct_min_draft_tokens = max(0, int(sam_direct_min_draft_tokens))

        if pure_automaton or drafter is None:
            cfg.mode = kAutoModePureAutomaton
            out = self.build_fused_tree_from_arrays(
                context_token_ids=context_token_ids,
                generated_len=generated_len,
                session_memory_tokens=session_memory_tokens,
                user_turn_tokens=user_turn_tokens,
                stop_token_ids=stop_token_ids,
                config=cfg,
            )
            out["draft_ms"] = out["build_ms"]
            return out

        # まず 0-GPU の SAM 直接鎖が成立するか高速チェック (不成立時のみ DSpark GPU 15ms を呼ぶ)
        if cfg.sam_direct_min_match_tokens > 0 and cfg.sam_direct_min_draft_tokens > 0:
            probe_cfg = self.default_tree_config()
            probe_cfg.tree_budget_nodes = eff_budget
            probe_cfg.mode = kAutoModePureAutomaton
            probe_cfg.guard_flags = int(guard_flags)
            probe_cfg.sam_direct_min_match_tokens = cfg.sam_direct_min_match_tokens
            probe_cfg.sam_direct_min_draft_tokens = cfg.sam_direct_min_draft_tokens
            probe_cfg.sam_leaf_min_match_tokens = 0
            probe_cfg.wfsa_min_order_tokens = 0
            probe_res = self.build_fused_tree_from_arrays(
                context_token_ids=context_token_ids,
                generated_len=generated_len,
                session_memory_tokens=session_memory_tokens,
                user_turn_tokens=user_turn_tokens,
                stop_token_ids=stop_token_ids,
                config=probe_cfg,
            )
            if probe_res["used_direct_sam"]:
                probe_res["draft_ms"] = probe_res["build_ms"]
                return probe_res

        # ハイブリッド: DSpark 1-pass 木と pos+1 確率を取得して C++ 直積オートマトンへ融合
        t_all0 = time.monotonic()
        base_res = drafter.draft_adaptive_tree(
            int(anchor_token_id),
            pos0=int(pos0),
            global_reader=global_reader,
            tree_budget=eff_budget,
        )
        root_probs: np.ndarray | None = None
        root_top_ids = base_res.get("root_top_ids")
        root_top_probs = base_res.get("root_top_probs")
        if root_top_ids is None or root_top_probs is None:
            raw_probs = base_res.get("node_draft_probs")
            if isinstance(raw_probs, dict) and 0 in raw_probs:
                root_probs = np.asarray(raw_probs[0], dtype=np.float32)

        cfg.mode = kAutoModeHybridDsparkGuided
        cfg.sam_direct_min_match_tokens = 0  # 直接鎖は上で確認済み
        fused = self.build_fused_tree_from_arrays(
            context_token_ids=context_token_ids,
            generated_len=generated_len,
            session_memory_tokens=session_memory_tokens,
            user_turn_tokens=user_turn_tokens,
            stop_token_ids=stop_token_ids,
            dspark_token_ids=base_res.get("token_ids"),
            dspark_parent_idx=base_res.get("parent_idx"),
            dspark_cum_logp=base_res.get("cum_scores"),
            dspark_root_probs=root_probs,
            dspark_root_top_ids=root_top_ids,
            dspark_root_top_probs=root_top_probs,
            config=cfg,
        )
        fused["draft_ms"] = round((time.monotonic() - t_all0) * 1000.0, 3)
        fused["dspark_ms"] = float(base_res.get("draft_ms", 0.0))
        if "backbone_ms" in base_res:
            fused["backbone_ms"] = float(base_res["backbone_ms"])
        if "markov_ms" in base_res:
            fused["markov_ms"] = float(base_res["markov_ms"])
        if "markov_calls" in base_res:
            fused["markov_calls"] = int(base_res["markov_calls"])
        return fused

    def query_prefix_state(
        self,
        generated_prefix_tokens: Sequence[int] = (),
        anchor_token_id: int = -1,
    ) -> dict[str, int]:
        """生成済み列 + anchor の現在オートマトン状態 (PROSE / CODE_SYNTAX / CODE_PROSE) を <10us で照会する。"""
        if not hasattr(self.lib, "kimi_auto_query_prefix_state"):
            return {
                "in_code_fence": 0,
                "quote_mode": 0,
                "in_code_syntax": 0,
                "in_code_prose": 0,
                "bracket_depth": 0,
                "utf8_state": 0,
            }
        gen_np = np.ascontiguousarray(generated_prefix_tokens, dtype=np.int32) if generated_prefix_tokens else None
        gen_ptr, gen_n = _as_i32_ptr(gen_np)
        st = KimiAutoPrefixStateC()
        rc = int(
            self.lib.kimi_auto_query_prefix_state(
                self._require_handle(),
                gen_ptr,
                ctypes.c_int32(gen_n),
                ctypes.c_int32(int(anchor_token_id)),
                ctypes.byref(st),
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_auto_query_prefix_state failed with rc={rc}")
        return {
            "in_code_fence": int(st.in_code_fence),
            "quote_mode": int(st.quote_mode),
            "in_code_syntax": int(st.in_code_syntax),
            "in_code_prose": int(st.in_code_prose),
            "bracket_depth": int(st.bracket_depth),
            "utf8_state": int(st.utf8_state),
        }

    def mask_tree_logits(
        self,
        logits_2d: np.ndarray,
        tree_token_ids: Sequence[int],
        tree_parent_idx: Sequence[int],
        *,
        generated_prefix_tokens: Sequence[int] = (),
        user_turn_tokens: Sequence[int] | None = None,
        guard_flags: int = kAutoGuardAllBits,
        anti_echo_min_match_tokens: int = 6,
        cycle_max_period_tokens: int = 16,
        top_k_guard_scan: int = kAutoDefaultTopKGuardScan,
    ) -> tuple[np.ndarray, dict[str, int | float]]:
        """ツリー検証ロジット `[T, V]` へ直積ガードマスクを適用した新規 float32 配列と診断統計を返す。"""
        out = np.ascontiguousarray(logits_2d, dtype=np.float32).copy()
        if out.ndim != 2 or out.shape[0] <= 0 or out.shape[1] <= 0:
            return out, {}
        n_nodes, vocab_n = int(out.shape[0]), int(out.shape[1])

        tok_np = np.ascontiguousarray(tree_token_ids, dtype=np.int32)
        par_np = np.ascontiguousarray(tree_parent_idx, dtype=np.int32)
        gen_np = np.ascontiguousarray(generated_prefix_tokens, dtype=np.int32) if generated_prefix_tokens else None
        usr_np = np.ascontiguousarray(user_turn_tokens, dtype=np.int32) if user_turn_tokens else None

        tok_ptr, _ = _as_i32_ptr(tok_np)
        par_ptr, _ = _as_i32_ptr(par_np)
        gen_ptr, gen_n = _as_i32_ptr(gen_np)
        usr_ptr, usr_n = _as_i32_ptr(usr_np)

        st_c = KimiAutoGuardStatsC()
        rc = int(
            self.lib.kimi_auto_mask_tree_logits(
                self._require_handle(),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int32(n_nodes),
                ctypes.c_int32(vocab_n),
                tok_ptr,
                par_ptr,
                gen_ptr,
                ctypes.c_int32(gen_n),
                usr_ptr,
                ctypes.c_int32(usr_n),
                ctypes.c_uint32(int(guard_flags)),
                ctypes.c_int32(int(anti_echo_min_match_tokens)),
                ctypes.c_int32(int(cycle_max_period_tokens)),
                ctypes.c_int32(int(top_k_guard_scan)),
                ctypes.byref(st_c),
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_auto_mask_tree_logits failed with rc={rc}")
        return out, {
            "utf8_masked_nodes": int(st_c.utf8_masked_nodes),
            "anti_echo_banned_tokens": int(st_c.anti_echo_banned_tokens),
            "cycle_banned_tokens": int(st_c.cycle_banned_tokens),
            "syntax_pda_banned_tokens": int(st_c.syntax_pda_banned_tokens),
            "policy_dfa_banned_tokens": int(st_c.policy_dfa_banned_tokens),
            "mask_ms": round(float(st_c.mask_ms), 4),
        }

    def mask_single_logits_1d(
        self,
        logits_1d: np.ndarray,
        *,
        generated_prefix_tokens: Sequence[int] = (),
        user_turn_tokens: Sequence[int] | None = None,
        guard_flags: int = kAutoGuardUtf8Bit | kAutoGuardPolicyDfaBit,
    ) -> np.ndarray:
        """1 次元ロジット `[V]` (初回プリフィル直後等) へ直積ガードを適用する。"""
        # 仮想ルートトークン (-1: バイト長 0 なので直積状態を変化させない) を通じて 1 ノードとしてマスク
        masked_2d, _ = self.mask_tree_logits(
            np.asarray(logits_1d, dtype=np.float32).reshape(1, -1),
            [-1],
            [-1],
            generated_prefix_tokens=generated_prefix_tokens,
            user_turn_tokens=user_turn_tokens,
            guard_flags=guard_flags,
        )
        return masked_2d[0]

    def guard_and_verify_tree(
        self,
        logits_2d: np.ndarray,
        tree_token_ids: Sequence[int],
        tree_parent_idx: Sequence[int],
        *,
        node_strict_mask: Sequence[bool] | None = None,
        generated_prefix_tokens: Sequence[int] = (),
        user_turn_tokens: Sequence[int] | None = None,
        eog_token_ids: Sequence[int] | set[int] | frozenset[int] = (),
        guard_flags: int = kAutoGuardAllBits,
        prose_margin: float = 0.0,
        prose_min_prob_ratio: float = 0.0,
        code_margin: float = 0.0,
        code_min_prob_ratio: float = 0.0,
        protect_first_n_gen_tokens: int = 0,
        protect_digits_and_units: bool = True,
        anti_echo_min_match_tokens: int = 6,
        cycle_max_period_tokens: int = 16,
        top_k_guard_scan: int = kAutoDefaultTopKGuardScan,
        in_place: bool = False,
    ) -> tuple[list[int], int, dict[str, int | float]]:
        """C++ 直積オートマトン内で「ガードマスク＋状態依存 Crossword 検証」を 1 呼出で完結させる。

        状態依存ルール:
          - `PROSE_BODY` (通常会話): `(prose_margin, prose_min_prob_ratio)` で言い回し揺らぎを採択
          - `CODE_FENCE` (``` 内): `(code_margin, code_min_prob_ratio)` かつ Syntax-PDA 合法辺のみ採択
          - `FACT_LOCK` (数字/単位/℃/数式/通貨/UTF-8 途中/EOG) & `PREFIX_ANCHOR` (冒頭 N トークン): 100% Strict Top-1
        """
        arr = (
            np.ascontiguousarray(logits_2d, dtype=np.float32)
            if in_place
            else np.ascontiguousarray(logits_2d, dtype=np.float32).copy()
        )
        n_nodes, vocab_n = int(arr.shape[0]), int(arr.shape[1])

        tok_np = np.ascontiguousarray(tree_token_ids, dtype=np.int32)
        par_np = np.ascontiguousarray(tree_parent_idx, dtype=np.int32)
        strict_np = (
            np.ascontiguousarray([1 if bool(x) else 0 for x in node_strict_mask], dtype=np.uint8)
            if node_strict_mask is not None
            else None
        )
        gen_np = np.ascontiguousarray(generated_prefix_tokens, dtype=np.int32) if generated_prefix_tokens else None
        usr_np = np.ascontiguousarray(user_turn_tokens, dtype=np.int32) if user_turn_tokens else None
        eog_np = np.ascontiguousarray(sorted(int(x) for x in eog_token_ids), dtype=np.int32) if eog_token_ids else None

        tok_ptr, _ = _as_i32_ptr(tok_np)
        par_ptr, _ = _as_i32_ptr(par_np)
        strict_ptr = (
            strict_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            if strict_np is not None and strict_np.size > 0
            else ctypes.POINTER(ctypes.c_uint8)()
        )
        gen_ptr, gen_n = _as_i32_ptr(gen_np)
        usr_ptr, usr_n = _as_i32_ptr(usr_np)
        eog_ptr, eog_n = _as_i32_ptr(eog_np)

        cfg = KimiAutoCrosswordConfigC()
        self.lib.kimi_auto_default_crossword_config(ctypes.byref(cfg))
        cfg.guard_flags = int(guard_flags)
        cfg.anti_echo_min_match_tokens = int(anti_echo_min_match_tokens)
        cfg.cycle_max_period_tokens = int(cycle_max_period_tokens)
        cfg.top_k_guard_scan = int(top_k_guard_scan)
        cfg.prose_margin = float(prose_margin)
        cfg.prose_min_prob_ratio = float(prose_min_prob_ratio)
        cfg.code_margin = float(code_margin)
        cfg.code_min_prob_ratio = float(code_min_prob_ratio)
        cfg.protect_first_n_gen_tokens = max(0, int(protect_first_n_gen_tokens))
        cfg.protect_digits_and_units = 1 if protect_digits_and_units else 0

        res_c = KimiAutoVerifyResultC()
        rc = int(
            self.lib.kimi_auto_guard_and_verify_tree(
                self._require_handle(),
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int32(n_nodes),
                ctypes.c_int32(vocab_n),
                tok_ptr,
                par_ptr,
                strict_ptr,
                gen_ptr,
                ctypes.c_int32(gen_n),
                usr_ptr,
                ctypes.c_int32(usr_n),
                eog_ptr,
                ctypes.c_int32(eog_n),
                ctypes.byref(cfg),
                ctypes.byref(res_c),
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_auto_guard_and_verify_tree failed with rc={rc}")
        winners = [int(res_c.winner_nodes[i]) for i in range(int(res_c.num_winner_nodes))]
        bonus = int(res_c.bonus_token_id)
        return winners, bonus, {
            "strict_accepts": int(res_c.strict_accepts),
            "crossword_prose_accepts": int(res_c.crossword_prose_accepts),
            "crossword_code_accepts": int(res_c.crossword_code_accepts),
            "fact_lock_rejects": int(res_c.fact_lock_rejects),
            "guard_rejects": int(res_c.guard_rejects),
            "verify_ms": round(float(res_c.verify_ms), 4),
            "mask_ms": round(float(res_c.guard_stats.mask_ms), 4),
            "node_top1_margin": [float(res_c.node_top1_margin[i]) for i in range(int(n_nodes))],
            "bonus_top1_margin": float(res_c.bonus_top1_margin),
        }

    def guard_and_verify_tree_gpu(
        self,
        d_logits_ptr: int,
        cuda_stream_ptr: int,
        num_nodes: int,
        vocab_size: int,
        tree_token_ids: Sequence[int],
        tree_parent_idx: Sequence[int],
        *,
        node_strict_mask: Sequence[bool] | None = None,
        generated_prefix_tokens: Sequence[int] = (),
        user_turn_tokens: Sequence[int] | None = None,
        eog_token_ids: Sequence[int] | set[int] | frozenset[int] = (),
        guard_flags: int = kAutoGuardAllBits,
        prose_margin: float = 0.0,
        prose_min_prob_ratio: float = 0.0,
        code_margin: float = 0.0,
        code_min_prob_ratio: float = 0.0,
        protect_first_n_gen_tokens: int = 0,
        protect_digits_and_units: bool = True,
        anti_echo_min_match_tokens: int = 6,
        cycle_max_period_tokens: int = 16,
        top_k_guard_scan: int = kAutoDefaultTopKGuardScan,
    ) -> tuple[list[int], int, dict[str, int | float]]:
        """GPU VRAM 上の `d_logits_ptr` を 0 B ロジット D2H のまま GPU 直積オートマトンで直接検証する。"""
        if not self._gpu_handle or self._gpu_lib is None:
            raise RuntimeError("GPU verifier is not attached; call attach_gpu_verifier() first")

        tok_np = np.ascontiguousarray(tree_token_ids, dtype=np.int32)
        par_np = np.ascontiguousarray(tree_parent_idx, dtype=np.int32)
        strict_np = (
            np.ascontiguousarray([1 if bool(x) else 0 for x in node_strict_mask], dtype=np.uint8)
            if node_strict_mask is not None
            else None
        )
        gen_np = np.ascontiguousarray(generated_prefix_tokens, dtype=np.int32) if generated_prefix_tokens else None
        usr_np = np.ascontiguousarray(user_turn_tokens, dtype=np.int32) if user_turn_tokens else None
        eog_np = np.ascontiguousarray(sorted(int(x) for x in eog_token_ids), dtype=np.int32) if eog_token_ids else None

        tok_ptr, _ = _as_i32_ptr(tok_np)
        par_ptr, _ = _as_i32_ptr(par_np)
        strict_ptr = (
            strict_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            if strict_np is not None and strict_np.size > 0
            else ctypes.POINTER(ctypes.c_uint8)()
        )
        gen_ptr, gen_n = _as_i32_ptr(gen_np)
        usr_ptr, usr_n = _as_i32_ptr(usr_np)
        eog_ptr, eog_n = _as_i32_ptr(eog_np)

        cfg = KimiAutoCrosswordConfigC()
        self.lib.kimi_auto_default_crossword_config(ctypes.byref(cfg))
        cfg.guard_flags = int(guard_flags)
        cfg.anti_echo_min_match_tokens = int(anti_echo_min_match_tokens)
        cfg.cycle_max_period_tokens = int(cycle_max_period_tokens)
        cfg.top_k_guard_scan = int(top_k_guard_scan)
        cfg.prose_margin = float(prose_margin)
        cfg.prose_min_prob_ratio = float(prose_min_prob_ratio)
        cfg.code_margin = float(code_margin)
        cfg.code_min_prob_ratio = float(code_min_prob_ratio)
        cfg.protect_first_n_gen_tokens = max(0, int(protect_first_n_gen_tokens))
        cfg.protect_digits_and_units = 1 if protect_digits_and_units else 0

        res_c = KimiAutoVerifyResultC()
        rc = int(
            self._gpu_lib.kimi_gpu_auto_guard_and_verify_tree(
                ctypes.c_void_p(self._gpu_handle),
                ctypes.c_void_p(int(d_logits_ptr)),
                ctypes.c_int32(int(num_nodes)),
                ctypes.c_int32(int(vocab_size)),
                tok_ptr,
                par_ptr,
                strict_ptr,
                gen_ptr,
                ctypes.c_int32(gen_n),
                usr_ptr,
                ctypes.c_int32(usr_n),
                eog_ptr,
                ctypes.c_int32(eog_n),
                ctypes.byref(cfg),
                ctypes.c_void_p(int(cuda_stream_ptr)),
                ctypes.byref(res_c),
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_gpu_auto_guard_and_verify_tree failed with rc={rc}")
        winners = [int(res_c.winner_nodes[i]) for i in range(int(res_c.num_winner_nodes))]
        bonus = int(res_c.bonus_token_id)
        return winners, bonus, {
            "strict_accepts": int(res_c.strict_accepts),
            "crossword_prose_accepts": int(res_c.crossword_prose_accepts),
            "crossword_code_accepts": int(res_c.crossword_code_accepts),
            "fact_lock_rejects": int(res_c.fact_lock_rejects),
            "guard_rejects": int(res_c.guard_rejects),
            "verify_ms": round(float(res_c.verify_ms), 4),
            "mask_ms": round(float(res_c.guard_stats.mask_ms), 4),
            "node_top1_margin": [float(res_c.node_top1_margin[i]) for i in range(int(num_nodes))],
            "bonus_top1_margin": float(res_c.bonus_top1_margin),
        }
