#!/usr/bin/env python3
"""Kimi 3.1 Pro Nozo Patch — Zero-Dependency OpenAI-Compatible Local Server & Web Chat UI.

責務 (Responsibility):
  - 起動時に 1 回だけ 93 層常駐 Spine + 10-GPU MoE LRU + 公式 DSpark を VRAM へロードし、
    以降の OpenAI 互換チャット要求 (`POST /v1/chat/completions`, `stream=true/false`) を即応処理する。
  - Python 標準ライブラリ (`http.server.ThreadingHTTPServer`, `json`, `threading` 等) のみで動作し、
    OpenClaw 等のエージェントとブラウザ WebUI (人格プリセット切替・システムプロンプト自由編集・
    任意 `--avatar-path` 配信) の両方からそのまま利用可能にする。
  - 実機 GGUF (`kimi-k31-pro-dspark-q8_0.gguf`) 抽出済みの本物の Kimi-K3.1-Pro 公式テンプレート
    (`<|open|>/<|close|>/<|sep|>/<|end_of_msg|>`) を数値トークン ID で直接組み立て、
    `enable_thinking=False` 即答モード (`<|close|>=163588` 厳密停止・タグ漏出 0) と
    `enable_thinking=True` 思考モード (`reasoning_content` / `content` 厳密分離・タグ漏出 0) を両立する。
  - UTF-8 マルチバイト安全な増分ストリーミング復号 (日本語文字化け 0)、
    穏やかな反復ループ防止 (`repetition_penalty`)、および新会話時の W-TinyLFU 減衰
    (`runner.reset_cache(decay_moe_shift=1)`) を提供する。

ここでは扱わないこと (Out of Scope):
  - 外部ネットワーク認証・TLS 終端・マルチユーザ課金 (ローカル／LAN 実戦運用専用)。
  - 既定アバター画像の同梱 (著作権保護のため画像は同梱せず、`--avatar-path` 明示時のみ配信)。
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import signal
import sys
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlparse

import numpy as np

kScriptDir = Path(__file__).resolve().parent
if str(kScriptDir) not in sys.path:
    sys.path.insert(0, str(kScriptDir))

from kimi_v7_dspark_bridge import (  # noqa: E402
    OfficialDSparkDrafter,
    _maybe_activate_moe_lru,
    compute_round_moe_lru_delta,
    kDefaultDsparkDir,
    kPrefillChunkMaxTokens,
    log_softmax_1d,
    resolve_moe_batch_staging_slots,
    verify_tree_greedy,
    verify_tree_specinfer_stochastic,
)
from kimi_v7_fast_proto import (  # noqa: E402
    KimiV7FastRunner,
    kDefaultFastEngineLibPath,
    kDefaultSpineTp8LibPath,
    kDefaultTp8LoopLibPath,
    kKimiTreeMaxNodes,
    kOfficialDsparkAuxLayerIds,
    kValidTp8SpineQuantProfiles,
    parse_nozo_layer_m_schedule,
)
from kimi_v7_inference_proto import (  # noqa: E402
    PureTiktokenBPE,
    kDefaultMoeLibPath,
    kDefaultStoreRoot,
    kDefaultTokModel,
    kNumExpertsTotal,
    kNumLayersTotal,
)
from kimi_v7_neural_link_automaton import (  # noqa: E402
    NeuralLinkAutomaton,
)
from kimi_v7_neural_scout import (  # noqa: E402
    DecodeNeuralDriftTracker,
    NeuralScoutCollector,
    NeuralScoutConfig,
    NeuralScoutReport,
    StatisticalScoutPrior,
    burst_preload_experts,
    kDefaultScoutMaxExpertsPerLayer,
    kDefaultScoutMaxTotalExperts,
    kDefaultScoutMinNeuralMass,
    kDefaultScoutMinScoreMargin,
    kDefaultScoutPasses,
    kDefaultScoutSkipHotCoveragePct,
    run_neural_scout_and_preload,
)
from kimi_v7_prompt_lookup import (  # noqa: E402
    PromptLookupDrafter,
    draft_with_prompt_lookup_or_dspark,
    kPromptLookupDefaultMinDraftTokens,
    kPromptLookupMinBudgetNodes,
)

# ---- 公式 Kimi-K3.1-Pro GGUF 実測確定 特殊トークン ID 定数 ----
kKimiBosTokenId = 163584       # [BOS]
kKimiEosTokenId = 163585       # [EOS]
kKimiEndOfMsgTokenId = 163586  # <|end_of_msg|>
kKimiOpenTagTokenId = 163587   # <|open|>
kKimiCloseTagTokenId = 163588  # <|close|>
kKimiSepTagTokenId = 163589    # <|sep|>
kKimiEotTokenId = 163593       # [EOT]

# 思考モード (enable_thinking=True) 用の基本 EOG 集合
kKimiBaseEogTokenIds = frozenset({kKimiEosTokenId, kKimiEndOfMsgTokenId, kKimiEotTokenId})
# 即答モード (enable_thinking=False) 用 EOG 集合: 最初の `<|close|>` (163588) でスパッと停止しタグ漏れゼロ
kKimiInstantReplyEogTokenIds = frozenset(
    {kKimiEosTokenId, kKimiEndOfMsgTokenId, kKimiEotTokenId, kKimiCloseTagTokenId}
)
# Crossword 緩和から構造タグトークン全体を保護する集合
kKimiProtectedStructuralTokenIds = frozenset(
    {
        kKimiEosTokenId,
        kKimiEndOfMsgTokenId,
        kKimiEotTokenId,
        kKimiOpenTagTokenId,
        kKimiCloseTagTokenId,
        kKimiSepTagTokenId,
    }
)

# 汎用 `--avatar-path` で許可するローカル画像拡張子 -> MIME タイプ
kAllowedAvatarMimeTypes: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".svg": "image/svg+xml",
}
kMaxAvatarFileBytes = 8 * 1024 * 1024

# ---- サーバ・推論スイートスポット既定値（単位付き） ----
kDefaultModelId = "kimi-3.1-pro-nozo"
kDefaultServerHost = "0.0.0.0"
kDefaultServerPort = 18450
kDefaultMaxTokens = 512
kDefaultMaxCtxLen = 4096
kDefaultRepetitionPenalty = 1.05
kRepetitionPenaltyWindowTokens = 64
kDefaultTopicDecayShiftBits = 1
kMaxRequestBodyBytes = 16 * 1024 * 1024
kSq2ExpertSizeMib = 8.865
kFullSq4ExpertSizeMib = 17547264.0 / (1024.0 * 1024.0)  # 16.734375 MiB/expert (全 3,072 ニューロン 4-bit)
kFineNeuronSizeBytes = 2688
kBytesPerGib = float(1024 ** 3)

# Orchestra 10-GPU 最速・高品質スイートスポット既定値
kDefaultSpineGpuIndices = "0,1,2,3,4,5,6,7,8,9"
kDefaultMoeGpuIndices = "0,1,2,3,4,5,6,7,8,9"
kDefaultMoeGpuWeights = "auto"
kDefaultDsparkGpuIdx = 9
kDefaultMinFreeMib = 384
kDefaultNozoActiveExperts = 8
kDefaultNozoCacheBias = 0.25
kDefaultNozoMaxColdExperts = 1
kDefaultNozoColdScoreMargin = 0.35
kDefaultNozoLayerMSchedule = "all:0"
kDefaultCrosswordMargin = 1.8
kDefaultCrosswordMinProbRatio = 0.12
kDefaultTreeBudget = 16
kMinTreeBudget = kPromptLookupMinBudgetNodes
kMaxTreeBudget = kKimiTreeMaxNodes
kDefaultPromptLookupMinDraftTokens = kPromptLookupDefaultMinDraftTokens
# Part D: プリフィル中の同期コールド読込上限 (`-1` = 無制限、既定後方互換)
kDefaultPrefillMaxColdExperts = -1


def validate_tree_budget(tree_budget: int) -> int:
    """`--tree-budget` が `[kMinTreeBudget, kMaxTreeBudget]` (`2..16`) の範囲内であることを厳密検証する。"""
    val = int(tree_budget)
    if val < kMinTreeBudget or val > kMaxTreeBudget:
        raise ValueError(
            f"--tree-budget must be in [{kMinTreeBudget}, {kMaxTreeBudget}], got {tree_budget}"
        )
    return val

# Wave V7: GB10 + RoCEv2 RDMA / Host DRAM SQ2 キャッシュ既定定数（単位付き・すべてオプトイン OFF）
kDefaultMoeRdmaPort = 19890
kDefaultMoeRdmaDev = "rocep1s0f1"
kDefaultMoeRdmaGidIndex = 3
kDefaultMoeRdmaStagingMib = 256
kValidCliSpineQuantProfiles: tuple[str, ...] = tuple(
    dict.fromkeys((*kValidTp8SpineQuantProfiles, "calibrated_v8", "calibrated_v8_dsa_int8"))
)


def resolve_single_gpu_spine_quant_flags(profile: str) -> dict[str, Any]:
    """単一 GPU (GB10 等) 向け `--spine-quant-profile` を `KimiV7FastRunner` 引数へ写像する。"""
    p = str(profile or "none").strip().lower()
    if p == "calibrated_v8":
        return {"spine_bf16_as_int8": True, "spine_mxfp8_as_nvfp4": True, "spine_quant_profile": "calibrated_v8"}
    if p == "calibrated_v8_dsa_int8":
        return {
            "spine_bf16_as_int8": True,
            "spine_mxfp8_as_nvfp4": True,
            "spine_quant_profile": "calibrated_v8_dsa_int8",
        }
    if p == "maxspeed":
        return {"spine_bf16_as_int8": True, "spine_mxfp8_as_nvfp4": True, "spine_quant_profile": "maxspeed"}
    if p == "balanced":
        return {"spine_bf16_as_int8": True, "spine_mxfp8_as_nvfp4": True, "spine_quant_profile": "balanced"}
    if p == "option_a":
        return {"spine_bf16_as_int8": True, "spine_mxfp8_as_nvfp4": False, "spine_quant_profile": "balanced"}
    if p == "none":
        return {"spine_bf16_as_int8": False, "spine_mxfp8_as_nvfp4": False, "spine_quant_profile": "balanced"}
    raise ValueError(
        f"Unsupported --spine-quant-profile={profile!r}; expected one of {kValidCliSpineQuantProfiles}"
    )

# Wave V6: Hot-Expert Snapshot Prewarm + Exact Multi-Turn Prefix Cache 定数（単位付き）
kHotSnapshotVersion = 1
kNumMoeLayers = kNumLayersTotal - 1  # Layers 1..92 (Layer 0 is dense)
kMoeLatentDim = 3584                 # Kimi-K3.1-Pro MoE latent hidden dimension
kDefaultPrewarmMaxExpertsPerLayer = 120
kPrewarmCapSafetyFraction = 0.90     # SQ2 LRU 総枠の 90% 上限 (起動プレウォームによる追い出しゼロ)
kPrewarmChunkTokens = 16             # `forward_layer` 1 回あたりの最大ダミートークン数 (T <= 16)
kPrewarmExpertsPerToken = 8          # 1 トークンあたり 8 エキスパート (T=16 x K=8 = 最大 128 exp/call)
kPrewarmSeedPrompts: tuple[str, ...] = (
    "日本の首都はどこですか？",
    "Write a Python function is_prime(n).",
)


def _extract_message_text(content: Any) -> str:
    """OpenAI `messages[i].content` (文字列・None・マルチパート配列) を安全にテキストへ正規化する。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
        return "".join(parts)
    return str(content)


def build_kimi_open_tag(
    tok: Any,
    tag: str,
    attrs: list[tuple[str, str]] | None = None,
) -> list[int]:
    """公式 Kimi-K3.1-Pro 開始タグ `[163587] + encode(tag [key="val"...]) + [163589]` を組み立てる。"""
    header = tag
    if attrs:
        attr_str = "".join(f' {k}="{v}"' for k, v in attrs)
        header = f"{tag}{attr_str}"
    return [kKimiOpenTagTokenId] + list(tok.encode(header, add_bos=False)) + [kKimiSepTagTokenId]


def build_kimi_close_tag(tok: Any, tag: str) -> list[int]:
    """公式 Kimi-K3.1-Pro 終了タグ `[163588] + encode(tag) + [163589]` を組み立てる。"""
    return [kKimiCloseTagTokenId] + list(tok.encode(tag, add_bos=False)) + [kKimiSepTagTokenId]


def encode_kimi_chat_messages(
    tok: Any,
    messages: list[dict[str, Any]],
    enable_thinking: bool = False,
) -> list[int]:
    """実機 GGUF 確定の本物の公式 Kimi-K3.1-Pro チャットテンプレートを数値トークン ID で直接組み立てる。

    構造:
      - 先頭: `[163584]` (`[BOS]`)
      - `system` / `user` / `tool`:
          `open_tag('message', [('role', role)]) + encode(content) + close_tag('message') + [163586]`
      - 履歴 `assistant`:
          `open_tag('message', [('role', 'assistant')]) + open_tag('response') + encode(content)
           + close_tag('response') + close_tag('message') + [163586]`
      - 生成プロンプト (`add_generation_prompt=True`):
          - `enable_thinking=False` (既定即答): `open_tag('message', [('role', 'assistant')]) + open_tag('response')`
          - `enable_thinking=True`  (思考有効): `open_tag('message', [('role', 'assistant')]) + open_tag('think')`
    """
    if not isinstance(messages, list) or len(messages) == 0:
        raise ValueError("messages must be a non-empty list")

    ids: list[int] = [kKimiBosTokenId]
    for msg in messages:
        if not isinstance(msg, dict):
            raise ValueError("each message must be a JSON object with 'role' and 'content'")
        raw_role = str(msg.get("role", "user") or "user").strip().lower()
        role = "system" if raw_role == "developer" else (raw_role or "user")
        content_text = _extract_message_text(msg.get("content", ""))

        ids.extend(build_kimi_open_tag(tok, "message", [("role", role)]))
        if role == "assistant":
            ids.extend(build_kimi_open_tag(tok, "response"))
            if content_text:
                ids.extend(tok.encode(content_text, add_bos=False))
            ids.extend(build_kimi_close_tag(tok, "response"))
        else:
            if content_text:
                ids.extend(tok.encode(content_text, add_bos=False))
        ids.extend(build_kimi_close_tag(tok, "message"))
        ids.append(kKimiEndOfMsgTokenId)

    # 末尾の生成プロンプト (`add_generation_prompt=True`)
    ids.extend(build_kimi_open_tag(tok, "message", [("role", "assistant")]))
    if enable_thinking:
        ids.extend(build_kimi_open_tag(tok, "think"))
    else:
        ids.extend(build_kimi_open_tag(tok, "response"))
    return ids


def load_optional_avatar(avatar_path: Path | None) -> tuple[bytes | None, str | None]:
    """`--avatar-path` 明示時のみローカル画像を読み込み `(bytes, mime_type)` を返す (未指定時は `(None, None)`)。"""
    if avatar_path is None:
        return None, None
    resolved = Path(avatar_path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"--avatar-path does not exist or is not a file: {resolved}")
    mime = kAllowedAvatarMimeTypes.get(resolved.suffix.lower())
    if mime is None:
        allowed = ", ".join(sorted(kAllowedAvatarMimeTypes.keys()))
        raise ValueError(f"Unsupported avatar image extension {resolved.suffix!r} (allowed: {allowed})")
    data = resolved.read_bytes()
    if len(data) == 0 or len(data) > kMaxAvatarFileBytes:
        raise ValueError(f"Avatar file size {len(data)} bytes out of allowed range [1, {kMaxAvatarFileBytes}]")
    return data, mime


class Utf8SafeTokenStreamDecoder:
    """UTF-8 マルチバイト境界および `stop` 文字列境界を完全に保護する増分トークン復号器。

    不変条件:
      - 累積 `ans_ids` を毎回 `tok.decode(...)` し、末尾が `\\ufffd` (未完結 UTF-8 バイト列)
        で終わる間はフラッシュを保留するため、日本語 3〜4 バイト文字が 2 トークン以上に分割
        されても SSE 出力へ `\\ufffd` (文字化け) を 1 文字も漏出しない。
      - `stop` 文字列の部分一致接頭辞が末尾に出現した場合も一致確定まで保留し、
        `stop` 文字列本体を一切クライアントへ送信せず厳密境界で停止する。
    """

    def __init__(
        self,
        tok: Any,
        stop_strings: list[str] | None = None,
    ) -> None:
        self.tok = tok
        self.stop_strings: list[str] = [s for s in (stop_strings or []) if isinstance(s, str) and len(s) > 0]
        self.ans_ids: list[int] = []
        self.emitted_chars: int = 0
        self.stopped_by_stop_str: bool = False
        self.matched_stop_str: str | None = None

    def _decode_all(self) -> str:
        if not self.ans_ids:
            return ""
        return str(self.tok.decode(self.ans_ids))

    def push_token(self, token_id: int) -> tuple[str, bool]:
        """通常トークン ID を 1 件追加し `(安全に送信可能な増分文字列, stop文字列一致フラグ)` を返す。"""
        if self.stopped_by_stop_str:
            return "", True
        self.ans_ids.append(int(token_id))
        full_text = self._decode_all()

        # 1) `stop` 文字列の完全一致を最優先検査 (最左一致位置で切断)
        if self.stop_strings:
            earliest_idx: int | None = None
            matched: str | None = None
            for s in self.stop_strings:
                pos = full_text.find(s)
                if pos != -1 and (earliest_idx is None or pos < earliest_idx):
                    earliest_idx = pos
                    matched = s
            if earliest_idx is not None:
                safe_text = full_text[:earliest_idx]
                delta = safe_text[self.emitted_chars :] if earliest_idx > self.emitted_chars else ""
                self.emitted_chars = max(self.emitted_chars, len(safe_text))
                self.stopped_by_stop_str = True
                self.matched_stop_str = matched
                return delta, True

        # 2) 末尾の不完全 UTF-8 (`\ufffd`) を次トークン確定まで保留
        safe_end = len(full_text)
        while safe_end > self.emitted_chars and full_text[safe_end - 1] == "\ufffd":
            safe_end -= 1

        # 3) `stop` 文字列の真接頭辞になり得る末尾も次トークン確定まで保留
        if self.stop_strings and safe_end > self.emitted_chars:
            prefix_text = full_text[:safe_end]
            max_hold = 0
            for s in self.stop_strings:
                max_check = min(len(s) - 1, len(prefix_text))
                for k in range(max_check, 0, -1):
                    if prefix_text.endswith(s[:k]):
                        if k > max_hold:
                            max_hold = k
                        break
            safe_end = max(self.emitted_chars, safe_end - max_hold)

        delta = full_text[self.emitted_chars : safe_end]
        self.emitted_chars = safe_end
        return delta, False

    def flush(self) -> str:
        """生成終了時に保留中の有効テキスト (stop 接頭辞候補含む、末尾 `\\ufffd` は除外) を掃き出す。"""
        if self.stopped_by_stop_str:
            return ""
        full_text = self._decode_all()
        final_text = full_text.rstrip("\ufffd")
        if len(final_text) <= self.emitted_chars:
            return ""
        delta = final_text[self.emitted_chars :]
        self.emitted_chars = len(final_text)
        return delta


class KimiThinkingStreamParser:
    """Kimi-K3.1-Pro 思考モード (`enable_thinking=True`) 用の構造タグ分離パーサ。

    状態遷移:
      - 初期状態 `think` (`open_tag('think')` の直後から開始)
      - `<|close|>think<|sep|>` を検知すると `between_tags` へ遷移し思考テキストを確定フラッシュ
      - `<|open|>response<|sep|>` を検知すると `response` へ遷移し回答本文を `content` へ送出
      - `response` 中に `<|close|>` (163588) を検知した瞬間に即座に回答を確定停止し、
        `<|close|>response<|sep|><|close|>message<|sep|><|end_of_msg|>` のタグ漏出をゼロ化する。
    """

    def __init__(self, tok: Any, stop_strings: list[str] | None = None) -> None:
        self.tok = tok
        self.think_decoder = Utf8SafeTokenStreamDecoder(tok, stop_strings=None)
        self.content_decoder = Utf8SafeTokenStreamDecoder(tok, stop_strings=stop_strings)
        self.state: str = "think"
        self._tag_buf: list[int] = []
        self._closing_from: str = "think"
        self.stopped: bool = False

    def push_token(self, token_id: int) -> tuple[str, str, bool]:
        """トークン ID を 1 件処理し `(reasoning_delta, content_delta, stopped)` を返す。"""
        if self.stopped:
            return "", "", True
        tid = int(token_id)

        if self.state == "think":
            if tid == kKimiCloseTagTokenId:
                r_tail = self.think_decoder.flush()
                self._closing_from = "think"
                self._tag_buf.clear()
                self.state = "in_close_tag"
                return r_tail, "", False
            if tid in (kKimiOpenTagTokenId, kKimiSepTagTokenId):
                return "", "", False
            r_delta, _ = self.think_decoder.push_token(tid)
            return r_delta, "", False

        if self.state == "in_close_tag":
            if tid == kKimiSepTagTokenId:
                tag_name = str(self.tok.decode(self._tag_buf)).strip().lower()
                self._tag_buf.clear()
                if self._closing_from == "response" or tag_name in ("response", "message"):
                    self.stopped = True
                    return "", "", True
                self.state = "between_tags"
                return "", "", False
            if tid == kKimiOpenTagTokenId:
                self._tag_buf.clear()
                self.state = "in_open_tag"
                return "", "", False
            self._tag_buf.append(tid)
            return "", "", False

        if self.state == "between_tags":
            if tid == kKimiOpenTagTokenId:
                self._tag_buf.clear()
                self.state = "in_open_tag"
                return "", "", False
            if tid == kKimiCloseTagTokenId:
                self._closing_from = "response"
                self._tag_buf.clear()
                self.state = "in_close_tag"
                return "", "", False
            if tid == kKimiSepTagTokenId:
                return "", "", False
            # タグ間の空白改行は無視し、実文字が来たら response 本文として安全救済
            piece = str(self.tok.decode([tid]))
            if piece.strip() == "":
                return "", "", False
            self.state = "response"
            c_delta, hit_stop = self.content_decoder.push_token(tid)
            if hit_stop:
                self.stopped = True
            return "", c_delta, hit_stop

        if self.state == "in_open_tag":
            if tid == kKimiSepTagTokenId:
                tag_name = str(self.tok.decode(self._tag_buf)).strip().lower()
                self._tag_buf.clear()
                self.state = "think" if tag_name.startswith("think") else "response"
                return "", "", False
            self._tag_buf.append(tid)
            return "", "", False

        # self.state == "response"
        if tid == kKimiCloseTagTokenId:
            c_tail = self.content_decoder.flush()
            self.stopped = True
            return "", c_tail, True
        if tid in (kKimiOpenTagTokenId, kKimiSepTagTokenId):
            return "", "", False
        c_delta, hit_stop = self.content_decoder.push_token(tid)
        if hit_stop:
            self.stopped = True
        return "", c_delta, hit_stop

    def flush(self) -> tuple[str, str]:
        """生成終了時の保留残余 `(reasoning_tail, content_tail)` を返す。"""
        r_tail = self.think_decoder.flush()
        c_tail = self.content_decoder.flush()
        return r_tail, c_tail


def apply_repetition_penalty(
    logits: np.ndarray,
    recent_ids: list[int],
    penalty: float,
    window: int = kRepetitionPenaltyWindowTokens,
) -> np.ndarray:
    """直近 `window` トークンへ符号考慮 `repetition_penalty` を適用する (`penalty <= 1.0` で完全無効)。"""
    pen = float(penalty)
    if pen <= 1.0 or not recent_ids:
        return logits
    out = np.array(logits, dtype=np.float32, copy=True)
    vocab_size = int(out.shape[-1])
    uniq = sorted({int(t) for t in recent_ids[-max(1, int(window)) :] if 0 <= int(t) < vocab_size})
    if not uniq:
        return out
    idx = np.asarray(uniq, dtype=np.int64)
    if out.ndim == 1:
        vals = out[idx]
        out[idx] = np.where(vals > 0.0, vals / pen, vals * pen)
    else:
        vals = out[:, idx]
        out[:, idx] = np.where(vals > 0.0, vals / pen, vals * pen)
    return out


def apply_tree_repetition_penalty(
    logits_2d: np.ndarray,
    token_ids: list[int],
    parent_idx: list[int],
    base_recent_ids: list[int],
    penalty: float,
    window: int = kRepetitionPenaltyWindowTokens,
) -> np.ndarray:
    """ツリー検証ロジット `[T, V]` の各ノードへ「既生成トークン + ツリー内祖先経路」の反復ペナルティを適用する。"""
    pen = float(penalty)
    if pen <= 1.0:
        return logits_2d
    out = np.array(logits_2d, dtype=np.float32, copy=True)
    n_nodes = int(out.shape[0])
    vocab_size = int(out.shape[1])
    win = max(1, int(window))
    base_tail = [int(t) for t in base_recent_ids[-win:]]
    for u in range(n_nodes):
        anc_toks: list[int] = []
        cur = u
        while cur >= 0:
            anc_toks.append(int(token_ids[cur]))
            cur = int(parent_idx[cur])
        anc_toks.reverse()
        combined = (base_tail + anc_toks)[-win:]
        uniq = sorted({t for t in combined if 0 <= t < vocab_size})
        if uniq:
            idx = np.asarray(uniq, dtype=np.int64)
            vals = out[u, idx]
            out[u, idx] = np.where(vals > 0.0, vals / pen, vals * pen)
    return out


def _parse_int_list(raw: str) -> list[int]:
    if not raw or not raw.strip():
        return []
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _normalize_stop_param(stop: Any) -> list[str]:
    if stop is None:
        return []
    if isinstance(stop, str):
        return [stop] if stop else []
    if isinstance(stop, list):
        return [str(s) for s in stop if isinstance(s, str) and s]
    return []


def compute_effective_prewarm_cap_per_layer(
    requested_max_per_layer: int,
    sq2_total_cap_experts: int,
    num_moe_layers: int = kNumMoeLayers,
) -> int:
    """起動プレウォーム時の 1 層あたり上限を `min(requested, int(sq2_cap * 0.90 / 92))` へ安全制限する。
    LRU 無効 (`sq2_total_cap_experts <= 0`) または要求上限 `<= 0` の場合は `0` を返す。"""
    req = int(requested_max_per_layer)
    cap_total = int(sq2_total_cap_experts)
    if req <= 0 or cap_total <= 0 or num_moe_layers <= 0:
        return 0
    safe_per_layer = int(float(cap_total) * kPrewarmCapSafetyFraction / float(num_moe_layers))
    return max(0, min(req, safe_per_layer))


def collect_hot_experts_snapshot(
    moe: Any,
    num_layers: int = kNumLayersTotal,
) -> dict[str, Any]:
    """全 MoE 層 (`1..92`) の現在 VRAM 常駐ホット SQ2 エキスパート ID を JSON 化可能な辞書へ収集する。"""
    layers_out: dict[str, list[int]] = {}
    total_experts = 0
    has_bitmap = hasattr(moe, "get_layer_hot_bitmap")
    for il in range(1, int(num_layers)):
        if has_bitmap:
            bm = np.asarray(moe.get_layer_hot_bitmap(il))
            exps = [int(e) for e in np.flatnonzero(bm).tolist() if 0 <= int(e) < kNumExpertsTotal]
        else:
            exps = []
        layers_out[str(il)] = exps
        total_experts += len(exps)
    return {
        "version": kHotSnapshotVersion,
        "num_layers": int(num_layers) - 1,
        "total_experts": total_experts,
        "layers": layers_out,
    }


def save_hot_experts_snapshot(path: Path, snapshot: dict[str, Any]) -> None:
    """ホットエキスパートスナップショットを `.tmp` + `fsync` + `os.replace` で原子的に永続化する。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    payload = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))
    with tmp_path.open("w", encoding="utf-8") as fp:
        fp.write(payload)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp_path, path)


def load_hot_experts_snapshot(path: Path) -> dict[str, Any] | None:
    """既存のホットエキスパートスナップショット JSON を安全に読み込む (不在／破損時は None)。"""
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not isinstance(raw.get("layers"), dict):
            print(f"[NOZO-PREWARM][WARN] Invalid snapshot schema at {path}; skipping", flush=True)
            return None
        return raw
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        print(f"[NOZO-PREWARM][WARN] Failed to load snapshot {path}: {exc}; skipping", flush=True)
        return None


def prewarm_hot_experts_from_snapshot(
    runner: Any,
    snapshot: dict[str, Any],
    cap_per_layer: int,
) -> tuple[int, float]:
    """スナップショット内のホット SQ2 エキスパートを 10-GPU `runner.moe.forward_layer(..., m_active=0)` で並列ロードする。

    `T <= 16`, `K = 8` (1 呼出最大 128 エキスパート) へパックして投入し、戻り値 `(loaded_experts, elapsed_s)` を返す。
    """
    cap = int(cap_per_layer)
    if cap <= 0:
        return 0, 0.0
    layers_map = snapshot.get("layers")
    if not isinstance(layers_map, dict):
        return 0, 0.0

    t0 = time.monotonic()
    use_forced_hot_abi = bool(getattr(runner.moe, "has_preload_hot_abi", False)) and hasattr(
        runner.moe, "preload_hot_experts"
    )
    x_buf = None if use_forced_hot_abi else np.zeros((kPrewarmChunkTokens, kMoeLatentDim), dtype=np.float32)
    w_buf = (
        None
        if use_forced_hot_abi
        else np.full(
            (kPrewarmChunkTokens, kPrewarmExpertsPerToken),
            1.0 / float(kPrewarmExpertsPerToken),
            dtype=np.float32,
        )
    )
    max_per_call = kPrewarmChunkTokens * kPrewarmExpertsPerToken
    loaded_total = 0

    for il in range(1, kNumLayersTotal):
        raw_ids = layers_map.get(str(il))
        if not isinstance(raw_ids, list) or not raw_ids:
            continue
        seen: set[int] = set()
        exps: list[int] = []
        for raw_e in raw_ids:
            try:
                eid = int(raw_e)
            except (TypeError, ValueError):
                continue
            if 0 <= eid < kNumExpertsTotal and eid not in seen:
                seen.add(eid)
                exps.append(eid)
                if len(exps) >= cap:
                    break
        if not exps:
            continue

        sq2_path = runner.moe_dir / f"layer_{il:02d}_h64sq2.bin"
        if use_forced_hot_abi:
            # 高速プリロード ABI 経由: ダミー GPU 演算ゼロかつ頻度下限 `kForcedPreloadMinAdmitFreq` で
            # Protected Hot Zone へ確実に常駐させ、初回 `reset_cache(decay=1)` 後の飢餓追い出しを防止する。
            runner.moe.preload_hot_experts(sq2_path, il, exps)
        else:
            assert x_buf is not None and w_buf is not None
            fine_path = runner.moe_dir / f"layer_{il:02d}_h64sq4_fine.bin"
            for off in range(0, len(exps), max_per_call):
                chunk = exps[off : off + max_per_call]
                t_len = (len(chunk) + kPrewarmExpertsPerToken - 1) // kPrewarmExpertsPerToken
                pad_len = t_len * kPrewarmExpertsPerToken
                padded = chunk + [chunk[-1]] * (pad_len - len(chunk))
                exp_ids = np.asarray(padded, dtype=np.int32).reshape(t_len, kPrewarmExpertsPerToken)
                runner.moe.forward_layer(sq2_path, fine_path, x_buf[:t_len], exp_ids, w_buf[:t_len], 0)
        loaded_total += len(exps)

    return loaded_total, time.monotonic() - t0


def prefill_tokens_incremental(
    *,
    runner: Any,
    drafter: Any,
    token_ids: list[int],
    pos_start: int,
    layers: list[int],
    aux_layer_ids: tuple[int, ...],
    chunk_max_tokens: int = kPrefillChunkMaxTokens,
    verify_generation_guard: bool = True,
    allow_cold_cap: bool = False,
    max_cold_override: int | None = None,
    neural_scout_collector: Any = None,
) -> tuple[dict[str, Any], float, int]:
    """任意開始位置 `pos_start >= 0` から増分チャンクプリフィルし、Target `aux_hidden` を DSpark KV へ正確な絶対位置で注入する。

    `pos_start == 0` 時は従来の `prefill_prompt_chunked` と数学的に同一、
    `pos_start > 0` (マルチターン接頭辞 KV/KDA キャッシュ再利用時) は未処理サフィックスのみを
    `pos_start + offset` へ正確に注入する (TP8 / Wave V3 共通)。
    """
    if not token_ids:
        raise ValueError("token_ids must be non-empty for prefill_tokens_incremental")
    if int(pos_start) < 0:
        raise ValueError(f"pos_start must be >= 0, got {pos_start}")
    if int(chunk_max_tokens) <= 0:
        raise ValueError(f"chunk_max_tokens must be >= 1, got {chunk_max_tokens}")

    try:
        fwd_params = inspect.signature(runner.forward_step).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in fwd_params.values())
        supports_cold_cap = "allow_cold_cap" in fwd_params or has_var_kw
        supports_max_cold_override = "max_cold_override" in fwd_params or has_var_kw
        supports_scout_collector = "neural_scout_collector" in fwd_params or has_var_kw
    except (TypeError, ValueError):
        supports_cold_cap = False
        supports_max_cold_override = False
        supports_scout_collector = False

    get_export_fn = getattr(runner, "get_dspark_export_view", None)
    if get_export_fn is None and hasattr(runner, "fast") and runner.fast is not None:
        get_export_fn = getattr(runner.fast, "get_dspark_export", None)
    copy_aux_fn = getattr(runner, "copy_aux_hidden_host", None)
    if copy_aux_fn is None and hasattr(runner, "fast") and runner.fast is not None:
        copy_aux_fn = getattr(runner.fast, "copy_aux_hidden_host", None)

    last_out: dict[str, Any] = {}
    total_inject_ms = 0.0
    n_chunks = 0
    offset = 0
    total_len = len(token_ids)
    base_pos = int(pos_start)
    chunk_lim = int(chunk_max_tokens)
    eff_max_cold = int(max_cold_override) if (max_cold_override is not None and int(max_cold_override) >= 0) else None
    eff_allow_cold_cap = bool(allow_cold_cap) or (eff_max_cold is not None)

    while offset < total_len:
        chunk_ids = token_ids[offset : offset + chunk_lim]
        chunk_len = len(chunk_ids)
        fwd_kwargs: dict[str, Any] = {"aux_layer_ids": aux_layer_ids}
        if supports_cold_cap:
            fwd_kwargs["allow_cold_cap"] = eff_allow_cold_cap
        if eff_max_cold is not None and supports_max_cold_override:
            fwd_kwargs["max_cold_override"] = eff_max_cold
        if neural_scout_collector is not None and supports_scout_collector:
            fwd_kwargs["neural_scout_collector"] = neural_scout_collector
        last_out = runner.forward_step(chunk_ids, layers, **fwd_kwargs)

        gen_before: int | None = None
        if verify_generation_guard and get_export_fn is not None:
            view_pre, _ = get_export_fn()
            gen_before = int(view_pre.kv_generation_id)
        if copy_aux_fn is None:
            raise RuntimeError("runner provides neither copy_aux_hidden_host nor fast.copy_aux_hidden_host")
        chunk_aux = np.stack([copy_aux_fn(i) for i in range(chunk_len)], axis=0)
        if verify_generation_guard and get_export_fn is not None:
            view_check, _ = get_export_fn()
            if int(view_check.kv_generation_id) != gen_before:
                raise RuntimeError(
                    f"Stale generation detected during incremental aux read at pos={base_pos + offset}: "
                    f"before={gen_before}, after={int(view_check.kv_generation_id)}"
                )
        total_inject_ms += float(drafter.inject_target_aux_hidden(chunk_aux, pos_start=base_pos + offset))
        offset += chunk_len
        n_chunks += 1

    return last_out, total_inject_ms, n_chunks


def _parse_layer_int_schedule(spec: str, *, max_val: int = 3072) -> dict[int, int]:
    """層別整数スケジュール文字列 (`'1-8:0,9-75:768,76-92:0'` 等) を `{layer_idx: value}` へ解析する。"""
    raw = str(spec or "").strip()
    if not raw:
        return {}
    out: dict[int, int] = {}
    for seg in raw.split(","):
        seg = seg.strip()
        if not seg:
            continue
        if ":" not in seg:
            raise ValueError(f"Invalid layer schedule segment {seg!r}: expected '<range>:<val>'")
        lhs, rhs = seg.split(":", 1)
        lhs = lhs.strip().lower()
        val = int(rhs.strip())
        if val < 0 or val > int(max_val):
            raise ValueError(f"Layer schedule value {val} out of range [0, {max_val}] in {seg!r}")
        if lhs in ("all", "*"):
            beg, end = 0, kNumLayersTotal - 1
        elif "-" in lhs:
            a_s, b_s = lhs.split("-", 1)
            beg, end = int(a_s.strip()), int(b_s.strip())
        else:
            beg = end = int(lhs)
        if beg < 0 or end >= kNumLayersTotal or beg > end:
            raise ValueError(f"Layer range [{beg}, {end}] out of bounds [0, {kNumLayersTotal - 1}]")
        for il in range(beg, end + 1):
            out[il] = val
    return out


def run_zero_reset_phase0_prefix_preload(
    *,
    runner: Any,
    suffix_ids: list[int],
    config: NeuralScoutConfig,
    statistical_prior: StatisticalScoutPrior | None = None,
    neural_link_automaton: NeuralLinkAutomaton | None = None,
) -> tuple[int, float, dict[int, int]]:
    """マルチターン厳密接頭辞ヒット専用の「KV リセットゼロ Phase-0 先読み」。

    安全不変条件 (Wave V7.3 BUG #1 修正):
      - `runner.reset_cache()` / `drafter.reset_kv()` を一切呼ばない。
      - `suffix_ids` (`prompt_ids[cached_len:]`) に対して統計プライア (`StatisticalScoutPrior`) と
        層間オートマトン (`NeuralLinkAutomaton`) のみで未常駐知識エキスパートを予測し、
        VRAM Protected Hot Zone へ直接バーストプリロードする。
      - これにより `len(suffix_ids) > 16` の実マルチターン会話でも Turn 1 の KDA/DSA/DSpark KV
        キャッシュを 100% 保持したまま、差分サフィックスのみの高速増分プリフィルへ直結できる。
    戻り値:
      - `(preloaded_experts, preload_ms, per_layer_counts)`
    """
    if not suffix_ids or statistical_prior is None:
        return 0, 0.0, {}

    has_hot_fn = hasattr(runner, "moe") and hasattr(runner.moe, "get_layer_hot_bitmap")
    hot_masks = (
        {il: runner.moe.get_layer_hot_bitmap(il) for il in range(1, kNumLayersTotal)}
        if has_hot_fn
        else None
    )
    stat_plan = statistical_prior.predict_cold_experts(
        suffix_ids,
        hot_masks=hot_masks,
        max_experts_per_layer=int(config.max_experts_per_layer),
        max_total_experts=int(config.max_total_experts),
    )
    if (
        neural_link_automaton is not None
        and stat_plan
        and hasattr(neural_link_automaton, "predict_chain_from_seeds")
    ):
        link_plan = neural_link_automaton.predict_chain_from_seeds(
            stat_plan,
            hot_masks=hot_masks,
            max_experts_per_layer=int(config.max_experts_per_layer),
            max_total_experts=int(config.max_total_experts),
        )
        per_lim = max(1, int(config.max_experts_per_layer))
        for il, exps in link_plan.items():
            dst = stat_plan.setdefault(il, [])
            seen_il = set(dst)
            for eid in exps:
                if eid not in seen_il and len(dst) < per_lim:
                    dst.append(eid)
                    seen_il.add(eid)

    if not stat_plan:
        return 0, 0.0, {}

    n_loaded, dt_s = burst_preload_experts(runner, stat_plan, skip_already_hot=True)
    per_layer_counts = {int(il): len(exps) for il, exps in stat_plan.items()}
    return int(n_loaded), float(dt_s) * 1000.0, per_layer_counts


def _parse_corr_delta_layers(spec: str) -> tuple[int, int]:
    """0-based MoE 層範囲文字列 (例: '0-91', '0-59', '15-65') を 1-based MoE 層タプル (1..92) へ変換する。"""
    k_moe_min_0based = 0
    k_moe_max_0based = 91
    raw = str(spec or "0-91").strip()
    if not raw:
        return (1, 92)
    parts = raw.split("-")
    if len(parts) == 1:
        idx = max(k_moe_min_0based, min(k_moe_max_0based, int(parts[0].strip())))
        return (idx + 1, idx + 1)
    s0 = max(k_moe_min_0based, min(k_moe_max_0based, int(parts[0].strip())))
    e0 = max(k_moe_min_0based, min(k_moe_max_0based, int(parts[1].strip())))
    if s0 > e0:
        s0, e0 = e0, s0
    return (s0 + 1, e0 + 1)


class KimiNozoEngine:
    """93 層常駐 Spine + 10-GPU MoE LRU + 公式 DSpark を常駐保持し推論要求を直列実行するエンジン。"""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.model_id = str(args.model_id)
        self.max_ctx_len = int(args.max_ctx_len)
        self.default_max_tokens = int(args.default_max_tokens)
        self.default_repetition_penalty = float(args.repetition_penalty)
        self.decay_moe_shift = int(args.topic_decay_shift) if int(args.topic_decay_shift) >= 0 else None
        self.adaptive_tree = bool(args.adaptive_tree)
        self.tree_budget = validate_tree_budget(int(args.tree_budget))
        self.prompt_lookup_enabled: bool = bool(getattr(args, "prompt_lookup", False))
        self.prompt_lookup_min_draft_tokens: int = max(
            1, int(getattr(args, "prompt_lookup_min_draft", kDefaultPromptLookupMinDraftTokens))
        )
        self.prompt_lookup_drafter = PromptLookupDrafter(
            min_draft_tokens=self.prompt_lookup_min_draft_tokens
        )
        self.total_prompt_lookup_hits: int = 0
        self.total_prompt_lookup_draft_tokens: int = 0
        self.sam_drafter_enabled: bool = bool(getattr(args, "sam_drafter", False))
        self.automaton_drafter_enabled: bool = bool(getattr(args, "automaton_drafter", False))
        self.automaton_pure_enabled: bool = bool(getattr(args, "automaton_pure", False))
        self.automaton_logit_guard_enabled: bool = bool(getattr(args, "automaton_logit_guard", False))
        self.automaton_hippocampus_enabled: bool = bool(getattr(args, "automaton_hippocampus", False))
        raw_auto_lib = str(getattr(args, "automaton_lib", "") or "").strip()
        self.automaton_lib_path: Path | None = Path(raw_auto_lib).expanduser() if raw_auto_lib else None
        raw_gpu_auto_lib = str(getattr(args, "gpu_automaton_lib", "") or "").strip()
        self.gpu_automaton_lib_path: Path | None = Path(raw_gpu_auto_lib).expanduser() if raw_gpu_auto_lib else None
        raw_wfsa_path = str(getattr(args, "automaton_wfsa_path", "") or "").strip()
        self.automaton_wfsa_path: Path | None = Path(raw_wfsa_path).expanduser() if raw_wfsa_path else None
        self.automaton_policy_patterns: list[str] = [
            str(p) for p in (getattr(args, "automaton_policy_pattern", None) or []) if str(p)
        ]
        self._product_automaton: Any | None = None
        self._automaton_hippocampus_dirty: bool = False
        self.spec_branch_pool_cap: int = max(0, int(getattr(args, "spec_branch_pool_cap", 0)))
        self.dspark_sparse_markov_topk: int = max(0, int(getattr(args, "dspark_sparse_markov_topk", 0)))
        self.state_adaptive_routing: bool = bool(getattr(args, "state_adaptive_routing", False))
        self.prose_spec_branch_pool_cap: int = max(0, int(getattr(args, "prose_spec_branch_pool_cap", 0)))
        self.prose_active_experts: int = max(0, int(getattr(args, "prose_active_experts", 0)))
        self.prose_sq2_active_neurons: int = max(0, int(getattr(args, "prose_sq2_active_neurons", 0)))
        self.prose_layer_sq2_schedule: dict[int, int] = _parse_layer_int_schedule(
            str(getattr(args, "prose_layer_sq2_schedule", "") or ""), max_val=3072
        )
        self.code_active_experts: int = max(0, int(getattr(args, "code_active_experts", 0)))
        self.code_cache_bias: float = float(getattr(args, "code_cache_bias", -1.0))
        self.code_max_cold_experts: int = int(getattr(args, "code_max_cold_experts", -2))
        self.fact_reverify_m: int = max(0, int(getattr(args, "fact_reverify_m", 0)))
        self.fact_reverify_layer_m_schedule: dict[int, int] = _parse_layer_int_schedule(
            str(getattr(args, "fact_reverify_layer_m_schedule", "") or ""), max_val=512
        )
        self.fact_reverify_k: int = max(1, int(getattr(args, "fact_reverify_k", 16)))
        self.fact_reverify_max_steps: int = max(0, int(getattr(args, "fact_reverify_max_steps", 16)))
        self.fact_reverify_margin_thresh: float = max(0.0, float(getattr(args, "fact_reverify_margin_thresh", 0.0)))
        # パラメータゼロ・単一変調補正オートマトン v2 + V9 拡張 (オプトイン、既定 OFF):
        #   - 浮動小数点閾値ゼロ・ドラフタ一致スキップ禁止・追加 RAM 0 GiB
        #   - sub_ff: 縮小行列プローブ上限ニューロン数 (0=全ニューロン, 例: 512/1024/1536)
        #   - fine_ff: STATE-2 補正ニューロン数 (0/3072=Strict Full-SQ4, 512/1024=高速階層 Fine SQ4)
        #   - delta_layers: 0-based MoE 層範囲 'start-end' ('0-91' -> MoE L1..L92)
        #   - state2_k: STATE-2 ルーティング top-k (0=Pass-1 と同数に整合, 8/16=明示指定)
        #   - hysteresis: 反転後の粘着 STATE-2 ステップ数 (0=無効, 1=振動抑止)
        self.corr_automaton_enabled: bool = bool(getattr(args, "corr_automaton", False))
        self.corr_automaton_start_layer: int = max(1, min(92, int(getattr(args, "corr_automaton_start_layer", 70))))
        self.corr_automaton_mode: str = str(getattr(args, "corr_automaton_mode", "pm6_single") or "pm6_single").strip().lower()
        self.corr_automaton_theta: float = float(getattr(args, "corr_automaton_theta", 0.60))
        self.corr_automaton_sub_ff: int = max(0, min(3072, int(getattr(args, "corr_automaton_sub_ff", 0))))
        self.corr_automaton_fine_ff: int = max(0, min(3072, int(getattr(args, "corr_automaton_fine_ff", 0))))
        self.corr_automaton_delta_layers: tuple[int, int] = _parse_corr_delta_layers(
            str(getattr(args, "corr_automaton_delta_layers", "0-91") or "0-91")
        )
        self.corr_automaton_state2_k: int = max(0, min(16, int(getattr(args, "corr_automaton_state2_k", 16))))
        self.corr_automaton_state2_max_cold: int = int(getattr(args, "corr_automaton_state2_max_cold", -1))
        self.corr_automaton_hysteresis: int = max(0, min(4, int(getattr(args, "corr_automaton_hysteresis", 0))))
        self.corr_automaton_state2_gpus_spec: str = str(getattr(args, "corr_automaton_state2_gpus", "") or "").strip()
        self.corr_automaton_state2_cache_slots: int = max(0, int(getattr(args, "corr_automaton_state2_cache_slots", 105)))
        self.state2_coproc_pool: Any | None = None
        self.neuron_anomaly_guard: bool = bool(getattr(args, "neuron_anomaly_guard", False))
        self.neuron_anomaly_spike_thresh: float = max(0.01, float(getattr(args, "neuron_anomaly_spike_thresh", 0.08)))
        self.rdma_fine_coalesce_gap: int = int(getattr(args, "rdma_fine_coalesce_gap", 24))
        self.rdma_fine_coalesce_span: int = max(1, int(getattr(args, "rdma_fine_coalesce_span", 512)))
        self.v8mb_overlay_dir: str = str(getattr(args, "v8mb_overlay_dir", "") or "").strip()
        self.disable_gpu_stream_chain: bool = bool(getattr(args, "no_gpu_stream_chain", False))
        self.l55_early_prune_npz: str = str(getattr(args, "l55_early_prune_npz", "") or "").strip()
        self.l55_early_prune_thresh: float = max(0.0, float(getattr(args, "l55_early_prune_thresh", 0.0)))
        self._l55_prune_probe: Any | None = None
        self.utf8_dfa_guard_enabled: bool = bool(getattr(args, "utf8_dfa_guard", False))
        self._utf8_dfa: Any | None = None
        self.external_ar_url: str = str(getattr(args, "external_ar_url", "") or "").strip()
        self.external_ar_max_branch_tokens: int = max(
            1, int(getattr(args, "external_ar_max_branch_tokens", 11))
        )
        self._ext_ar_client: Any | None = None
        self._ext_ar_executor: Any | None = None
        if self.external_ar_url:
            from concurrent.futures import ThreadPoolExecutor
            from kimi_v7_external_ar_drafter import ExternalArDraftClient

            self._ext_ar_client = ExternalArDraftClient(self.external_ar_url)
            self._ext_ar_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kimi-ext-ar")
        self._sam_session_memory_tokens: list[int] = []
        self.p_min = float(args.p_min)
        self.crossword_margin = float(args.crossword_margin)
        self.crossword_min_prob_ratio = float(args.crossword_min_prob_ratio)
        self.crossword_code_margin = float(getattr(args, "crossword_code_margin", -1.0))
        self.crossword_protect_digits = not bool(args.crossword_no_protect_digits)
        self.crossword_protect_first_n_gen = max(0, int(getattr(args, "crossword_protect_first_n_gen", 0)))
        self.avatar_bytes, self.avatar_mime = load_optional_avatar(getattr(args, "avatar_path", None))
        # Wave V6: Hot-Expert Snapshot Prewarm + Exact Multi-Turn Prefix Cache
        raw_snap = str(getattr(args, "hot_experts_snapshot", "") or "").strip()
        self.hot_experts_snapshot_path: Path | None = Path(raw_snap).expanduser() if raw_snap else None
        self.prewarm_max_experts_per_layer: int = int(
            getattr(args, "prewarm_max_experts_per_layer", kDefaultPrewarmMaxExpertsPerLayer)
        )
        self.prewarm_prompts_enabled: bool = bool(getattr(args, "prewarm_prompts", False))
        self.prefix_cache_enabled: bool = bool(getattr(args, "prefix_cache", True))
        self.prefill_cold_cap: bool = bool(getattr(args, "prefill_cold_cap", False))
        self.prefill_max_cold_experts: int = int(
            getattr(args, "prefill_max_cold_experts", kDefaultPrefillMaxColdExperts)
        )
        self.scout_single_pass_prefill: bool = bool(getattr(args, "scout_single_pass_prefill", False))
        # Track 2: Neural Scout Preload (オプトイン — 無バイアス実ニューラルルータによる知識エキスパート予測先読み)
        self.neural_scout_config = NeuralScoutConfig(
            enabled=bool(getattr(args, "neural_scout", False)),
            max_experts_per_layer=int(
                getattr(args, "scout_max_experts_per_layer", kDefaultScoutMaxExpertsPerLayer)
            ),
            min_score_margin=float(getattr(args, "scout_min_margin", kDefaultScoutMinScoreMargin)),
            min_neural_mass=float(getattr(args, "scout_min_mass", kDefaultScoutMinNeuralMass)),
            passes=int(getattr(args, "scout_passes", kDefaultScoutPasses)),
            max_total_experts=int(getattr(args, "scout_max_total_experts", kDefaultScoutMaxTotalExperts)),
            skip_if_hot_coverage_pct=float(
                getattr(args, "scout_skip_hot_pct", kDefaultScoutSkipHotCoveragePct)
            ),
        )
        self.neural_scout_config.validate()
        self.scout_decode_drift_enabled: bool = bool(getattr(args, "scout_decode_drift", False))
        # Wave V7-C: Hybrid Statistical + Neural Scout Prior (オプトイン JSON 永続化)
        raw_stat_path = str(getattr(args, "scout_stats_path", "") or "").strip()
        self.scout_stats_path: Path | None = Path(raw_stat_path).expanduser() if raw_stat_path else None
        self.scout_stat_prior: StatisticalScoutPrior | None = (
            StatisticalScoutPrior.load_json(self.scout_stats_path) if self.scout_stats_path is not None else None
        )
        self._last_saved_stat_updates: int = (
            int(self.scout_stat_prior.total_updates) if self.scout_stat_prior is not None else 0
        )
        self.neural_links_path: Path | None = (
            self.scout_stats_path.with_name(f"{self.scout_stats_path.stem}_links.json")
            if self.scout_stats_path is not None
            else None
        )
        self.neural_link_automaton: NeuralLinkAutomaton | None = (
            NeuralLinkAutomaton.load_json(self.neural_links_path)
            if self.neural_links_path is not None
            else (NeuralLinkAutomaton() if self.neural_scout_config.enabled else None)
        )
        self._last_saved_link_updates: int = (
            int(self.neural_link_automaton.total_observations) if self.neural_link_automaton is not None else 0
        )
        # Wave V7: Single-GPU GB10 Quant / Host DRAM SQ2 Buffer / RoCEv2 RDMA (すべてオプトイン既定 OFF)
        self.single_gpu_spine_quant_profile: str = str(
            getattr(args, "spine_quant_profile", "none") or "none"
        ).strip().lower()
        single_q_flags = resolve_single_gpu_spine_quant_flags(self.single_gpu_spine_quant_profile)
        self.tp8_spine_quant_profile: str = str(
            getattr(args, "tp8_spine_quant_profile", "none") or "none"
        ).strip().lower()
        self.tp8_c_loop_requested: bool = bool(getattr(args, "tp8_c_loop", False))
        self.single_gpu_c_loop_requested: bool = bool(getattr(args, "single_gpu_c_loop", False))
        self.gb10_l2_pin_mib: int = max(0, int(getattr(args, "gb10_l2_pin_mib", 0)))
        self.dram_sq2_slots_requested: int = max(0, int(getattr(args, "moe_dram_sq2_slots", 0)))
        self.dram_sq2_enabled: bool = False
        self.full_sq4_reference: bool = bool(getattr(args, "moe_full_sq4_reference", False))
        self.dram_full_sq4_slots_requested: int = max(0, int(getattr(args, "moe_dram_full_sq4_slots", 0)))
        self.dram_full_sq4_enabled: bool = False
        self.moe_rdma_host: str = str(getattr(args, "moe_rdma_host", "") or "").strip()
        self.rdma_connected: bool = False
        self._cached_ctx_ids: list[int] = []
        self._cached_last_logits: np.ndarray | None = None
        self.prewarm_experts: int = 0
        self.prewarm_seconds: float = 0.0
        self.last_prefix_reused_tokens: int = 0
        self.total_prefix_reused_tokens: int = 0
        self.total_prefix_cache_hits: int = 0
        self.total_scout_runs: int = 0
        self.total_scout_short_circuits: int = 0
        self.total_scout_preloaded_experts: int = 0
        self.last_scout_seconds: float = 0.0
        self.last_scout_preload_seconds: float = 0.0
        self.last_scout_preloaded_experts: int = 0
        self.last_scout_hot_coverage_pct: float = 0.0
        self.lock = threading.Lock()
        self.started_at = time.time()
        self._startup_t0 = time.monotonic()

        # 累計・直近テレメトリ
        self.total_requests: int = 0
        self.last_tok_per_s: float = 0.0
        self.last_elapsed_seconds: float = 0.0
        self.last_completion_tokens: int = 0
        self.last_lru_sq2_hit_pct: float = 0.0
        self.ready: bool = False

        print(f"[NOZO-SERVER] Loading tokenizer: {args.tok_model}", flush=True)
        self.tok = PureTiktokenBPE(args.tok_model)
        if (
            self.automaton_drafter_enabled or self.automaton_logit_guard_enabled
        ) and hasattr(self.tok, "id_to_bytes"):
            from kimi_v7_product_automaton_bridge import KimiProductAutomatonEngine

            vocab_n = max(163840, max(self.tok.id_to_bytes.keys(), default=0) + 1)
            prod_auto = KimiProductAutomatonEngine(
                vocab_size=vocab_n,
                lib_path=self.automaton_lib_path,
            )
            reg_ms = prod_auto.register_vocab_bytes(
                self.tok.id_to_bytes,
                special_ground_ids=kKimiProtectedStructuralTokenIds | kKimiInstantReplyEogTokenIds,
            )
            if self.automaton_wfsa_path is not None and self.automaton_wfsa_path.is_file():
                prod_auto.load_wfsa(self.automaton_wfsa_path, merge=False)
            if self.automaton_policy_patterns:
                prod_auto.add_policy_patterns(self.automaton_policy_patterns)
            gpu_auto_tag = "off"
            if self.gpu_automaton_lib_path is not None and self.gpu_automaton_lib_path.is_file():
                # マルチ GPU TP8 環境では lm_head (d_logits) と同一 GPU へ必ず固定バインドし、
                # V100/RTX3090 の単体 L2 キャッシュ境界 (6 MiB) 収容状況も診断表示する。
                gpu_auto_dev = int(getattr(args, "dspark_gpu_idx", 0))
                gpu_mem = prod_auto.attach_gpu_verifier(
                    self.gpu_automaton_lib_path,
                    blocks_per_row=4,
                    device_idx=gpu_auto_dev,
                )
                gpu_auto_mib = gpu_mem["total_vram_bytes"] / (1024.0 * 1024.0)
                l2_budget_bytes = 6 * 1024 * 1024  # V100 / RTX 3090 単体 L2 境界 [bytes]
                l2_fit_str = "L2<=6MiB OK" if int(gpu_mem["total_vram_bytes"]) <= l2_budget_bytes else "L2>6MiB"
                gpu_auto_tag = f"on (gpu={gpu_auto_dev}, {gpu_auto_mib:.2f} MiB VRAM, {l2_fit_str})"
            wfsa_st = prod_auto.wfsa_stats()
            self._product_automaton = prod_auto
            print(
                f"[NOZO-AUTOMATON] Ready ({prod_auto.lib_path.name}): vocab={vocab_n} ({reg_ms:.1f}ms) | "
                f"wfsa_states={wfsa_st['num_states']} ({wfsa_st['estimated_ram_mib']:.1f} MiB) | "
                f"drafter={'pure' if self.automaton_pure_enabled else ('hybrid' if self.automaton_drafter_enabled else 'off')} | "
                f"logit_guard={'on' if self.automaton_logit_guard_enabled else 'off'} | "
                f"gpu_verifier={gpu_auto_tag} | "
                f"prose_sq2_m={self.prose_sq2_active_neurons} | "
                f"tier3_fact_m={self.fact_reverify_m} (k={self.fact_reverify_k}) | "
                f"hippocampus={'on' if self.automaton_hippocampus_enabled else 'off'} | "
                f"policy_patterns={len(self.automaton_policy_patterns)}",
                flush=True,
            )
        if self.utf8_dfa_guard_enabled and self._product_automaton is None and hasattr(self.tok, "id_to_bytes"):
            from kimi_v7_automaton_drafter import Utf8ByteGuardAutomaton

            t_dfa0 = time.monotonic()
            vocab_n = max(163840, max(self.tok.id_to_bytes.keys(), default=0) + 1)
            self._utf8_dfa = Utf8ByteGuardAutomaton(
                self.tok.id_to_bytes,
                vocab_size=vocab_n,
                special_ground_ids=kKimiProtectedStructuralTokenIds | kKimiInstantReplyEogTokenIds,
            )
            print(
                f"[NOZO-UTF8-DFA] Precomputed 8-state RFC-3629 UTF-8 guard for {vocab_n} tokens in "
                f"{(time.monotonic() - t_dfa0) * 1000.0:.1f}ms",
                flush=True,
            )

        spine_gpus = _parse_int_list(args.spine_gpu_indices)
        moe_gpus = _parse_int_list(args.moe_gpu_indices)
        staging_slots = resolve_moe_batch_staging_slots(
            int(args.moe_batch_staging_slots), moe_gpus if moe_gpus else [int(args.moe_gpu_idx)]
        )
        m_schedule = (
            parse_nozo_layer_m_schedule(args.nozo_layer_m_schedule)
            if str(args.nozo_layer_m_schedule or "").strip()
            else {}
        )

        print(
            f"[NOZO-SERVER] Initializing KimiV7FastRunner (spine_gpus={spine_gpus}, spine_tp8={getattr(args, 'spine_tp8', False)}, "
            f"tp8_qprof={self.tp8_spine_quant_profile}, tp8_c_loop={self.tp8_c_loop_requested}, "
            f"single_qprof={self.single_gpu_spine_quant_profile}, gb10_l2={self.gb10_l2_pin_mib}MiB, "
            f"moe_gpus={moe_gpus}, dspark_gpu={args.dspark_gpu_idx}, resident_spine={args.resident_spine}, "
            f"nozo_k={args.nozo_active_experts}, bias={args.nozo_cache_bias}, "
            f"max_cold={args.nozo_max_cold_experts}, anchor_only={args.nozo_cold_anchor_only}, "
            f"cold_margin={args.nozo_cold_score_margin}, m_sched={args.nozo_layer_m_schedule!r})...",
            flush=True,
        )
        self.runner = KimiV7FastRunner(
            store_root=args.store_root,
            fast_lib_path=args.fast_lib,
            moe_lib_path=args.moe_lib,
            m_active=int(args.m_active),
            max_ctx_len=self.max_ctx_len,
            io_threads=int(args.threads),
            gpu_idx=int(args.spine_gpu_idx),
            moe_gpu_idx=int(args.moe_gpu_idx),
            moe_gpu_indices=moe_gpus if moe_gpus else None,
            dspark_gpu_idx=args.dspark_gpu_idx,
            max_unique_experts=staging_slots,
            resident_lm_head_int8=bool(args.resident_int8),
            overlap_shared_moe=bool(args.overlap_shared_moe),
            spec_prefetch=bool(args.spec_prefetch),
            preattn_prefetch=bool(args.preattn_prefetch),
            moe_evict_pagecache=bool(args.moe_evict_pagecache),
            spine_gpu_indices=spine_gpus if spine_gpus else None,
            resident_spine=bool(args.resident_spine),
            spine_min_free_mib=int(args.spine_min_free_mib),
            moe_min_free_mib=int(args.moe_min_free_mib),
            nozo_active_experts=int(args.nozo_active_experts),
            nozo_cache_bias=float(args.nozo_cache_bias),
            nozo_max_cold_experts_per_layer=int(args.nozo_max_cold_experts),
            nozo_layer_m_schedule=m_schedule,
            nozo_cold_anchor_only=bool(args.nozo_cold_anchor_only),
            nozo_cold_score_margin=float(args.nozo_cold_score_margin),
            spine_bf16_as_int8=bool(single_q_flags["spine_bf16_as_int8"]),
            spine_mxfp8_as_nvfp4=bool(single_q_flags["spine_mxfp8_as_nvfp4"]),
            spine_quant_profile=str(single_q_flags["spine_quant_profile"]),
            gb10_l2_pin_mib=self.gb10_l2_pin_mib,
            spine_tp8=bool(getattr(args, "spine_tp8", False)),
            spine_tp8_lib_path=Path(getattr(args, "spine_tp8_lib", kDefaultSpineTp8LibPath)),
            tp8_spine_quant_profile=self.tp8_spine_quant_profile,
            tp8_c_loop=self.tp8_c_loop_requested,
            tp8_c_loop_lib_path=Path(getattr(args, "tp8_c_loop_lib", kDefaultTp8LoopLibPath)),
            single_gpu_c_loop=self.single_gpu_c_loop_requested,
        )
        try:
            self.avail_layers = self.runner.list_available_layers()
            if len(self.avail_layers) != kNumLayersTotal:
                raise RuntimeError(
                    f"KimiNozoEngine requires all {kNumLayersTotal} layers, found {len(self.avail_layers)}"
                )
            self.drafter = OfficialDSparkDrafter(
                args.dspark_dir,
                self.runner.dspark_fast,
                resident_int8=bool(args.resident_int8),
                sparse_markov_topk=self.dspark_sparse_markov_topk,
            )
            if self.dspark_sparse_markov_topk > 0:
                print(
                    f"[NOZO-DSPARK] Sparse Top-{self.dspark_sparse_markov_topk} CPU INT8 markov_w2 enabled "
                    f"(loaded in {self.drafter.sparse_markov_load_ms:.1f}ms, 80 MiB GPU VRAM freed)",
                    flush=True,
                )
            # Full 4-bit Nested H64-SQ4 リファレンスモードは VRAM LRU 確保前に必ず有効化する
            if self.corr_automaton_enabled:
                print(
                    f"[NOZO-CORR-V2] ZERO-PARAM CORRECTION AUTOMATON v2 ENABLED: "
                    f"L{self.corr_automaton_start_layer:02d}-92 mode={self.corr_automaton_mode} theta={self.corr_automaton_theta:.2f}rad (all-token) "
                    f"-> On-Demand Bit-Exact Full-SQ4 (0 GiB extra RAM, 0 float thresholds!)",
                    flush=True,
                )
            if self.full_sq4_reference:
                if not hasattr(self.runner.moe, "set_full_sq4_mode"):
                    raise RuntimeError(
                        "runner.moe does not support set_full_sq4_mode() required by --moe-full-sq4-reference"
                    )
                self.runner.moe.set_full_sq4_mode(True)
                print(
                    "[NOZO-FULLSQ4] Enabled HBM2/GDDR6X-resident Full 4-bit Nested H64-SQ4 "
                    "(all 3,072 neurons) reference mode",
                    flush=True,
                )
            # Spine + DSpark ピン留め完了後に残余空き VRAM 全体へ MoE LRU + 異種重みを自動展開
            self.moe_lru_init_summary = _maybe_activate_moe_lru(self.runner, args)
            if hasattr(self.runner.moe, "set_rdma_fine_coalesce_params"):
                self.runner.moe.set_rdma_fine_coalesce_params(
                    self.rdma_fine_coalesce_gap, self.rdma_fine_coalesce_span
                )
            if self.neuron_anomaly_guard and hasattr(self.runner.moe, "set_anomaly_monitor"):
                self.runner.moe.set_anomaly_monitor(True, self.neuron_anomaly_spike_thresh)
            if self.v8mb_overlay_dir and hasattr(self.runner.moe, "set_v8mb_overlay_dir"):
                n_v8mb_l = self.runner.moe.set_v8mb_overlay_dir(self.v8mb_overlay_dir)
                print(
                    f"[NOZO-V8MB] Enabled Candidate-D Mixed-Bit hot overlay ({n_v8mb_l} layers from {self.v8mb_overlay_dir})",
                    flush=True,
                )
            if self.disable_gpu_stream_chain:
                self.runner.disable_gpu_stream_chain = True
            if self.l55_early_prune_npz:
                npz_p = Path(self.l55_early_prune_npz).expanduser()
                if npz_p.is_file():
                    from kimi_v8_l55_prune import L55EarlyPruneProbeRuntime

                    self._l55_prune_probe = L55EarlyPruneProbeRuntime(
                        npz_p,
                        thresh_override=self.l55_early_prune_thresh,
                    )
                    print(
                        f"[NOZO-L55-PRUNE] Loaded Item-4 early tree prune probe ({npz_p}, tau={self._l55_prune_probe.tau:.4f})",
                        flush=True,
                    )
            # Wave V7-B (#1): 自動重み再配分後の最新 owner_lut / ハンドルを C++ 93 層ループへ必ず同期
            if hasattr(self.runner, "sync_tp8_c_loop_moe_pool"):
                self.runner.sync_tp8_c_loop_moe_pool()
            # Wave V7.3: C++ 93 層ループが層間ニューラルリンク CSR 受信 API を備えていれば起動時同期
            self._sync_neural_link_csr_to_c_loop_safe()
            # Wave V7.4: オプトイン投機枝エキスパート共有プール圧縮設定を C++ 93 層ループへ適用
            c_loop_init = getattr(self.runner, "_tp8_c_loop", None)
            if (
                c_loop_init is not None
                and self.spec_branch_pool_cap > 0
                and hasattr(c_loop_init, "set_spec_ffn_approx")
            ):
                c_loop_init.set_spec_ffn_approx(branch_expert_pool_cap=self.spec_branch_pool_cap)
                print(
                    f"[NOZO-FFN] Speculative branch expert pool cap enabled: pool_cap={self.spec_branch_pool_cap}",
                    flush=True,
                )
            # Wave V7-C: オプトイン Host DRAM SQ2 キャッシュ初期化
            if self.dram_sq2_slots_requested > 0:
                init_dram_fn = getattr(self.runner.moe, "init_dram_sq2_cache", None)
                if init_dram_fn is not None:
                    self.dram_sq2_enabled = bool(init_dram_fn(self.dram_sq2_slots_requested))
                    print(
                        f"[NOZO-DRAM] Host DRAM SQ2 cache init(slots={self.dram_sq2_slots_requested}) -> "
                        f"enabled={self.dram_sq2_enabled}",
                        flush=True,
                    )
            # オプトイン: Host DRAM Full-SQ4 ステージングキャッシュ初期化 (16.734 MiB/exp)
            if self.dram_full_sq4_slots_requested > 0:
                init_full_dram_fn = getattr(self.runner.moe, "init_dram_full_sq4_cache", None)
                if init_full_dram_fn is not None:
                    self.dram_full_sq4_enabled = bool(init_full_dram_fn(self.dram_full_sq4_slots_requested))
                    print(
                        f"[NOZO-DRAM] Host DRAM Full-SQ4 cache init(slots={self.dram_full_sq4_slots_requested}, "
                        f"{self.dram_full_sq4_slots_requested * kFullSq4ExpertSizeMib / 1024.0:.2f} GiB) -> "
                        f"enabled={self.dram_full_sq4_enabled}",
                        flush=True,
                    )
            # オプトイン: 異種混合 2x RTX 3090 STATE-2 コプロセッサプール (PCIe Gen4 x16, GDDR6X Full-SQ4 L1 LRU, V100 退避 0)
            if self.corr_automaton_state2_gpus_spec and hasattr(self.runner, "attach_state2_coprocessor_pool"):
                s2_gpu_ids = [
                    int(tok.strip())
                    for tok in self.corr_automaton_state2_gpus_spec.split(",")
                    if tok.strip()
                ]
                if s2_gpu_ids:
                    from kimi_v7_inference_proto import MultiGpuMoePool

                    s2_pool = MultiGpuMoePool(
                        Path(args.moe_lib),
                        gpu_indices=s2_gpu_ids,
                        max_unique_per_gpu=16,
                        io_threads=int(getattr(args, "threads", 12)),
                        moe_dir=self.runner.store_root / "moe",
                        max_fine_staging=1024,
                    )
                    s2_pool.set_full_sq4_mode(True)
                    s2_slots = max(16, int(self.corr_automaton_state2_cache_slots))
                    s2_lru = s2_pool.init_expert_lru_cache(
                        sq2_lru_experts=s2_slots,
                        fine_lru_neurons=0,
                        min_free_mib=512,
                    )
                    self.state2_coproc_pool = s2_pool
                    self.runner.attach_state2_coprocessor_pool(s2_pool)
                    print(
                        f"[NOZO-STATE2-COPROC] Dedicated STATE-2 Full-SQ4 Coprocessor READY on GPUs {s2_gpu_ids}: "
                        f"L1_GDDR6X={s2_lru.get('sq2_total_cap_experts', 0)} experts "
                        f"({s2_lru.get('sq2_total_gib', 0.0):.2f} GiB), V100_evictions=0",
                        flush=True,
                    )
            # Wave V7: オプトイン RoCEv2 RDMA 接続 (GB10 -> Orchestra 100GbE; プレウォーム前に確立)
            if self.moe_rdma_host:
                connect_fn = getattr(self.runner.moe, "connect_rdma", None)
                if connect_fn is None:
                    raise RuntimeError("runner.moe does not implement connect_rdma() required by --moe-rdma-host")
                rdma_port = int(getattr(args, "moe_rdma_port", kDefaultMoeRdmaPort))
                rdma_dev = str(getattr(args, "moe_rdma_dev", kDefaultMoeRdmaDev))
                rdma_gid = int(getattr(args, "moe_rdma_gid", kDefaultMoeRdmaGidIndex))
                rdma_stage = int(getattr(args, "moe_rdma_staging_mib", kDefaultMoeRdmaStagingMib))
                rdma_tcp = bool(getattr(args, "moe_rdma_tcp_only", False))
                ok_rdma = bool(
                    connect_fn(
                        host=self.moe_rdma_host,
                        port=rdma_port,
                        dev_name=rdma_dev,
                        gid_index=rdma_gid,
                        staging_mib=rdma_stage,
                        tcp_only=rdma_tcp,
                    )
                )
                if not ok_rdma:
                    raise RuntimeError(
                        f"Failed to connect RDMA to {self.moe_rdma_host}:{rdma_port} "
                        f"(dev={rdma_dev}, gid={rdma_gid}, tcp_only={rdma_tcp})"
                    )
                self.rdma_connected = True
                print(
                    f"[NOZO-RDMA] Connected to {self.moe_rdma_host}:{rdma_port} "
                    f"(dev={rdma_dev}, gid={rdma_gid}, staging={rdma_stage} MiB, tcp_only={rdma_tcp})",
                    flush=True,
                )
            # Wave V6 Move #1: 起動時並列ホットエキスパートプレウォーム (コールドブート 1 tok/s 解消)
            self._run_startup_prewarm()
        except Exception:
            if self.rdma_connected and hasattr(self.runner, "moe") and hasattr(self.runner.moe, "disconnect_rdma"):
                try:
                    self.runner.moe.disconnect_rdma()
                except Exception:
                    pass
                self.rdma_connected = False
            self.runner.close()
            raise

        self.startup_seconds = round(time.monotonic() - self._startup_t0, 2)
        self.ready = True
        print(
            f"[NOZO-SERVER] READY in {self.startup_seconds:.2f}s | model={self.model_id} | "
            f"pinned_layers={len(self.runner._pinned_layers)}/{kNumLayersTotal} | "
            f"sq2_cap={self.moe_lru_init_summary.get('sq2_total_cap_experts', 0)} experts | "
            f"prewarm={self.prewarm_experts} exp ({self.prewarm_seconds:.2f}s) | "
            f"prefix_cache={'on' if self.prefix_cache_enabled else 'off'} | "
            f"neural_scout={'on' if self.neural_scout_config.enabled else 'off'} | "
            f"prompt_lookup={'on' if self.prompt_lookup_enabled else 'off'} | "
            f"tree_budget={self.tree_budget} | "
            f"avatar={'custom' if self.avatar_bytes is not None else 'none'}",
            flush=True,
        )

    def _invalidate_prefix_cache(self) -> None:
        self._cached_ctx_ids = []
        self._cached_last_logits = None

    def _save_hot_snapshot_safe(self) -> None:
        """`hot_experts_snapshot_path` 設定時、現在の全 92 層ホット SQ2 ビットマップを原子保存する。"""
        if self.hot_experts_snapshot_path is None:
            return
        try:
            snap = collect_hot_experts_snapshot(self.runner.moe, num_layers=kNumLayersTotal)
            if int(snap.get("total_experts", 0)) > 0:
                save_hot_experts_snapshot(self.hot_experts_snapshot_path, snap)
        except OSError as exc:
            print(f"[NOZO-PREWARM][WARN] Failed to save hot snapshot {self.hot_experts_snapshot_path}: {exc}", flush=True)

    def _sync_neural_link_csr_to_c_loop_safe(self) -> bool:
        """`runner._tp8_c_loop` が `set_neural_link_csr` を備える場合のみ、最新 CSR 遷移表を防御的に同期する。"""
        runner = getattr(self, "runner", None)
        c_loop = getattr(runner, "_tp8_c_loop", None) if runner is not None else None
        link_auto = getattr(self, "neural_link_automaton", None)
        if c_loop is None or link_auto is None:
            return False
        setter = getattr(c_loop, "set_neural_link_csr", None)
        if setter is None or not hasattr(link_auto, "export_compact_csr"):
            return False
        try:
            csr = link_auto.export_compact_csr()
            if csr.nnz <= 0:
                return False
            # 1 引数 (CompactLinkCsr) / 4 引数 (row_ptr, dst_layer, dst_exp, weight_f32) の両シグネチャへ安全対応
            try:
                pos_params = [
                    p
                    for p in inspect.signature(setter).parameters.values()
                    if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                ]
                has_varargs = any(
                    p.kind == inspect.Parameter.VAR_POSITIONAL for p in inspect.signature(setter).parameters.values()
                )
            except (TypeError, ValueError):
                pos_params = []
                has_varargs = True
            if not has_varargs and len(pos_params) == 1:
                setter(csr)
            else:
                setter(csr.row_ptr, csr.dst_layer, csr.dst_exp, csr.weight_f32)
            return True
        except Exception as exc:
            print(f"[NOZO-SCOUT][WARN] Failed to push neural_link_csr to C++ loop: {exc}", flush=True)
            return False

    def _save_scout_stat_prior_safe(self) -> None:
        """`scout_stats_path` 設定時、学習済み統計プライアと層間ニューラルリンク・オートマトンを原子保存する。"""
        stat_path = getattr(self, "scout_stats_path", None)
        stat_prior = getattr(self, "scout_stat_prior", None)
        if stat_path is not None and stat_prior is not None:
            cur_updates = int(stat_prior.total_updates)
            if cur_updates > int(getattr(self, "_last_saved_stat_updates", 0)):
                try:
                    stat_prior.save_json(stat_path)
                    self._last_saved_stat_updates = cur_updates
                except OSError as exc:
                    print(f"[NOZO-SCOUT][WARN] Failed to save statistical prior {stat_path}: {exc}", flush=True)
        link_path = getattr(self, "neural_links_path", None)
        link_auto = getattr(self, "neural_link_automaton", None)
        if link_auto is not None:
            cur_l_updates = int(link_auto.total_observations)
            if cur_l_updates > int(getattr(self, "_last_saved_link_updates", 0)):
                self._sync_neural_link_csr_to_c_loop_safe()
                if link_path is not None:
                    try:
                        link_auto.save_json(link_path)
                        self._last_saved_link_updates = cur_l_updates
                    except OSError as exc:
                        print(f"[NOZO-SCOUT][WARN] Failed to save neural links {link_path}: {exc}", flush=True)
                else:
                    self._last_saved_link_updates = cur_l_updates

    def _run_startup_prewarm(self) -> None:
        """起動時に既存スナップショットからホット SQ2 エキスパートを 10-GPU 並列プリロードする。
        スナップショット未存在かつ `--prewarm-prompts` 指定時は JP/Python シード 2 本で初回プリウォームし即保存する。"""
        lru_sum = self.runner.moe.get_lru_summary() if hasattr(self.runner, "moe") else {}
        sq2_cap = int(
            lru_sum.get("sq2_total_cap_experts", self.moe_lru_init_summary.get("sq2_total_cap_experts", 0))
        )
        cap_per_layer = compute_effective_prewarm_cap_per_layer(self.prewarm_max_experts_per_layer, sq2_cap)

        if self.hot_experts_snapshot_path is not None:
            snap = load_hot_experts_snapshot(self.hot_experts_snapshot_path)
            if snap is not None:
                n_loaded, dt = prewarm_hot_experts_from_snapshot(self.runner, snap, cap_per_layer)
                self.prewarm_experts = int(n_loaded)
                self.prewarm_seconds = round(float(dt), 2)
                print(
                    f"[NOZO-PREWARM] Loaded {n_loaded} experts across {kNumMoeLayers} layers in {dt:.2f}s "
                    f"(cap_per_layer={cap_per_layer}, sq2_cap={sq2_cap})",
                    flush=True,
                )
                return

        if not self.prewarm_prompts_enabled:
            return

        t0 = time.monotonic()
        for seed_text in kPrewarmSeedPrompts:
            seed_ids = encode_kimi_chat_messages(
                self.tok, [{"role": "user", "content": seed_text}], enable_thinking=False
            )
            self.runner.reset_cache()
            self.drafter.reset_kv()
            prefill_tokens_incremental(
                runner=self.runner,
                drafter=self.drafter,
                token_ids=seed_ids,
                pos_start=0,
                layers=self.avail_layers,
                aux_layer_ids=kOfficialDsparkAuxLayerIds,
                verify_generation_guard=True,
            )
        # シードの KV/KDA 状態をリセットし、最初の実リクエストへ混入しないようクリーン化
        self.runner.reset_cache()
        self.drafter.reset_kv()
        self._invalidate_prefix_cache()
        snap_seed = collect_hot_experts_snapshot(self.runner.moe, num_layers=kNumLayersTotal)
        if self.hot_experts_snapshot_path is not None:
            self._save_hot_snapshot_safe()
        dt = time.monotonic() - t0
        self.prewarm_experts = int(snap_seed.get("total_experts", 0))
        self.prewarm_seconds = round(float(dt), 2)
        print(
            f"[NOZO-PREWARM] Seeded {self.prewarm_experts} experts across {kNumMoeLayers} layers via "
            f"{len(kPrewarmSeedPrompts)} prompts in {dt:.2f}s (sq2_cap={sq2_cap})",
            flush=True,
        )

    def _save_automaton_hippocampus_safe(self) -> None:
        """オンライン海馬学習で更新された Kimi-WFSA を `.kwfsa` へ原子保存する。"""
        prod_auto = getattr(self, "_product_automaton", None)
        wfsa_path = getattr(self, "automaton_wfsa_path", None)
        if (
            prod_auto is None
            or wfsa_path is None
            or not bool(getattr(self, "automaton_hippocampus_enabled", False))
            or not bool(getattr(self, "_automaton_hippocampus_dirty", False))
        ):
            return
        try:
            prod_auto.save_wfsa_atomic(wfsa_path)
            self._automaton_hippocampus_dirty = False
        except OSError as exc:
            print(f"[NOZO-AUTOMATON][WARN] Failed to save Hippocampus WFSA {wfsa_path}: {exc}", flush=True)

    def close(self) -> None:
        self.ready = False
        self._save_scout_stat_prior_safe()
        self._save_automaton_hippocampus_safe()
        if getattr(self, "_product_automaton", None) is not None:
            try:
                self._product_automaton.close()
            except Exception:
                pass
            self._product_automaton = None
        if getattr(self, "_ext_ar_client", None) is not None:
            try:
                self._ext_ar_client.close()
            except Exception:
                pass
            self._ext_ar_client = None
        if getattr(self, "_ext_ar_executor", None) is not None:
            try:
                self._ext_ar_executor.shutdown(wait=False)
            except Exception:
                pass
            self._ext_ar_executor = None
        if getattr(self, "state2_coproc_pool", None) is not None:
            try:
                if hasattr(self, "runner") and self.runner is not None and hasattr(self.runner, "attach_state2_coprocessor_pool"):
                    self.runner.attach_state2_coprocessor_pool(None)
                self.state2_coproc_pool.close()
            except Exception:
                pass
            self.state2_coproc_pool = None
        if hasattr(self, "drafter") and self.drafter is not None:
            self.drafter.close()
        if hasattr(self, "runner") and self.runner is not None:
            if (
                bool(getattr(self, "rdma_connected", False))
                and hasattr(self.runner, "moe")
                and hasattr(self.runner.moe, "disconnect_rdma")
            ):
                try:
                    self.runner.moe.disconnect_rdma()
                except Exception:
                    pass
                self.rdma_connected = False
            self.runner.close()

    def __enter__(self) -> "KimiNozoEngine":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def get_health_dict(self) -> dict[str, Any]:
        """`GET /health` 向けの稼働状況・常駐キャッシュ容量・直近スループット JSON を返す。"""
        lru = self.runner.moe.get_lru_summary() if hasattr(self.runner, "moe") else {}
        sq2_cap = int(lru.get("sq2_total_cap_experts", 0))
        fine_cap = int(lru.get("fine_total_cap_neurons", 0))
        spine_sum = dict(getattr(self.runner, "resident_spine_summary", {}) or {})
        prewarm_experts = int(getattr(self, "prewarm_experts", 0))
        prewarm_seconds = float(getattr(self, "prewarm_seconds", 0.0))
        snap_path = getattr(self, "hot_experts_snapshot_path", None)
        prefix_enabled = bool(getattr(self, "prefix_cache_enabled", True))
        cached_ids = getattr(self, "_cached_ctx_ids", []) or []
        total_pc_hits = int(getattr(self, "total_prefix_cache_hits", 0))
        total_pc_reused = int(getattr(self, "total_prefix_reused_tokens", 0))
        last_pc_reused = int(getattr(self, "last_prefix_reused_tokens", 0))
        scout_cfg = getattr(self, "neural_scout_config", None) or NeuralScoutConfig()
        last_scout_s = round(float(getattr(self, "last_scout_seconds", 0.0)), 3)
        last_scout_pre_s = round(float(getattr(self, "last_scout_preload_seconds", 0.0)), 3)
        last_scout_exp = int(getattr(self, "last_scout_preloaded_experts", 0))
        last_scout_cov = round(float(getattr(self, "last_scout_hot_coverage_pct", 0.0)), 2)
        stat_prior = getattr(self, "scout_stat_prior", None)
        stat_prior_tokens = int(stat_prior.tracked_token_count) if stat_prior is not None else 0
        stat_prior_updates = int(stat_prior.total_updates) if stat_prior is not None else 0
        link_auto = getattr(self, "neural_link_automaton", None)
        link_st = link_auto.get_stats() if (link_auto is not None and hasattr(link_auto, "get_stats")) else {}
        neural_link_edges = int(link_st.get("total_edges", 0))
        neural_link_updates = int(getattr(link_auto, "total_observations", 0)) if link_auto is not None else 0
        is_tp8 = bool(getattr(self.runner, "spine_tp8", False))
        spine_quant_profile = (
            str(getattr(self.runner, "tp8_spine_quant_profile", getattr(self, "tp8_spine_quant_profile", "none")))
            if is_tp8
            else str(getattr(self, "single_gpu_spine_quant_profile", "none"))
        )
        c_loop_active = bool(getattr(self.runner, "_tp8_c_loop", None) is not None)
        dram_sq2_stats = (
            self.runner.moe.get_dram_sq2_stats()
            if hasattr(self.runner, "moe") and hasattr(self.runner.moe, "get_dram_sq2_stats")
            else {"enabled": False, "cap_experts": 0}
        )
        dram_full_sq4_stats = (
            self.runner.moe.get_dram_full_sq4_stats()
            if hasattr(self.runner, "moe") and hasattr(self.runner.moe, "get_dram_full_sq4_stats")
            else {"enabled": False, "cap_experts": 0}
        )
        is_full_sq4_ref = bool(getattr(self, "full_sq4_reference", False))
        eff_expert_mib = kFullSq4ExpertSizeMib if is_full_sq4_ref else kSq2ExpertSizeMib
        rdma_stats = (
            self.runner.moe.get_rdma_stats()
            if hasattr(self.runner, "moe") and hasattr(self.runner.moe, "get_rdma_stats")
            else {"connected": bool(getattr(self, "rdma_connected", False))}
        )
        return {
            "status": "ok" if self.ready else "loading",
            "ready": self.ready,
            "model": self.model_id,
            "has_avatar": bool(self.avatar_bytes is not None),
            "max_ctx_len": self.max_ctx_len,
            "uptime_seconds": round(time.time() - self.started_at, 2),
            "startup_seconds": self.startup_seconds,
            "spine": {
                "mode": (
                    "tp8"
                    if is_tp8
                    else ("resident" if bool(getattr(self.runner, "resident_spine", False)) else "streaming")
                ),
                "quant_profile": spine_quant_profile,
                "c_loop": c_loop_active,
                "gb10_l2_pin_mib": int(getattr(self.runner, "gb10_l2_pin_mib", getattr(self, "gb10_l2_pin_mib", 0))),
                "resident": bool(
                    getattr(self.runner, "resident_spine", False) or is_tp8
                ),
                "pinned_layers": int(spine_sum.get("pinned_layers", 0)),
                "fused_kda_layers": int(spine_sum.get("fused_kda_layers", 0)),
                "fused_dsa_layers": int(spine_sum.get("fused_dsa_layers", 0)),
                "local_dsa_kv_layers": int(spine_sum.get("local_dsa_kv_layers", 0)),
                "fused_moe_spine_layers": int(spine_sum.get("fused_moe_spine_layers", 0)),
                "gpu_count": len(getattr(self.runner, "spine_gpu_indices", [])),
                "gpu_indices": list(getattr(self.runner, "spine_gpu_indices", [])),
                "p2p_pairs_enabled": int(spine_sum.get("p2p_pairs_enabled", 0)),
            },
            "moe_lru": {
                "enabled": bool(lru.get("enabled", False)),
                "full_sq4_reference": is_full_sq4_ref,
                "gpu_count": int(lru.get("gpu_count", 0)),
                "sq2_total_cap_experts": sq2_cap,
                "sq2_total_cap_gib": round(sq2_cap * eff_expert_mib / 1024.0, 2),
                "fine_total_cap_neurons": fine_cap,
                "fine_total_cap_gib": round(fine_cap * kFineNeuronSizeBytes / kBytesPerGib, 2),
                "cum_sq2_hit_pct": float(lru.get("sq2_hit_pct", 0.0)),
                "cum_fine_hit_pct": float(lru.get("fine_hit_pct", 0.0)),
                "prewarm_experts": prewarm_experts,
                "prewarm_seconds": prewarm_seconds,
                "hot_experts_snapshot": str(snap_path) if snap_path else "",
                "dram_sq2": dram_sq2_stats,
                "dram_full_sq4": dram_full_sq4_stats,
                "rdma": rdma_stats,
            },
            "prefix_cache": {
                "enabled": prefix_enabled,
                "cached_tokens": len(cached_ids),
                "total_hits": total_pc_hits,
                "total_reused_tokens": total_pc_reused,
                "last_reused_tokens": last_pc_reused,
            },
            "neural_scout": {
                "enabled": bool(scout_cfg.enabled),
                "max_experts_per_layer": int(scout_cfg.max_experts_per_layer),
                "min_score_margin": float(scout_cfg.min_score_margin),
                "min_neural_mass": float(scout_cfg.min_neural_mass),
                "passes": int(scout_cfg.passes),
                "max_total_experts": int(scout_cfg.max_total_experts),
                "skip_if_hot_coverage_pct": float(scout_cfg.skip_if_hot_coverage_pct),
                "decode_drift_enabled": bool(getattr(self, "scout_decode_drift_enabled", False)),
                "single_pass_prefill": bool(getattr(self, "scout_single_pass_prefill", False)),
                "stat_prior_tokens": stat_prior_tokens,
                "stat_prior_updates": stat_prior_updates,
                "neural_link_edges": neural_link_edges,
                "neural_link_updates": neural_link_updates,
                "total_runs": int(getattr(self, "total_scout_runs", 0)),
                "total_short_circuits": int(getattr(self, "total_scout_short_circuits", 0)),
                "total_preloaded_experts": int(getattr(self, "total_scout_preloaded_experts", 0)),
                "last_scout_seconds": last_scout_s,
                "last_scout_preload_seconds": last_scout_pre_s,
                "last_scout_preloaded_experts": last_scout_exp,
                "last_scout_hot_coverage_pct": last_scout_cov,
            },
            "routing_preset": {
                "nozo_active_experts": int(self.runner.nozo_active_experts),
                "nozo_cache_bias": float(self.runner.nozo_cache_bias),
                "nozo_max_cold_experts": int(self.runner.nozo_max_cold_experts_per_layer),
                "nozo_cold_anchor_only": bool(self.runner.nozo_cold_anchor_only),
                "nozo_cold_score_margin": float(self.runner.nozo_cold_score_margin),
                "crossword_margin": self.crossword_margin,
                "crossword_min_prob_ratio": self.crossword_min_prob_ratio,
                "adaptive_tree": self.adaptive_tree,
                "tree_budget": self.tree_budget,
                "prefill_max_cold_experts": int(
                    getattr(self, "prefill_max_cold_experts", kDefaultPrefillMaxColdExperts)
                ),
                "default_repetition_penalty": self.default_repetition_penalty,
            },
            "prompt_lookup": {
                "enabled": bool(getattr(self, "prompt_lookup_enabled", False)),
                "min_draft_tokens": int(
                    getattr(self, "prompt_lookup_min_draft_tokens", kDefaultPromptLookupMinDraftTokens)
                ),
                "total_hits": int(getattr(self, "total_prompt_lookup_hits", 0)),
                "total_draft_tokens": int(getattr(self, "total_prompt_lookup_draft_tokens", 0)),
            },
            "metrics": {
                "total_requests": self.total_requests,
                "last_tok_per_s": round(self.last_tok_per_s, 3),
                "last_elapsed_seconds": round(self.last_elapsed_seconds, 3),
                "last_completion_tokens": self.last_completion_tokens,
                "last_lru_sq2_hit_pct": round(self.last_lru_sq2_hit_pct, 2),
                "prewarm_experts": prewarm_experts,
                "prewarm_seconds": prewarm_seconds,
                "last_prefix_reused_tokens": last_pc_reused,
                "last_scout_seconds": last_scout_s,
                "last_scout_preload_seconds": last_scout_pre_s,
                "last_scout_preloaded_experts": last_scout_exp,
                "last_scout_hot_coverage_pct": last_scout_cov,
            },
        }

    def _record_scout_report(self, report: NeuralScoutReport) -> None:
        self.total_scout_runs = int(getattr(self, "total_scout_runs", 0)) + 1
        if report.skipped_already_hot or report.reused_scout_prefill:
            self.total_scout_short_circuits = int(getattr(self, "total_scout_short_circuits", 0)) + 1
        self.total_scout_preloaded_experts = (
            int(getattr(self, "total_scout_preloaded_experts", 0)) + int(report.preloaded_experts)
        )
        self.last_scout_seconds = float(report.scout_ms) / 1000.0
        self.last_scout_preload_seconds = float(report.preload_ms) / 1000.0
        self.last_scout_preloaded_experts = int(report.preloaded_experts)
        self.last_scout_hot_coverage_pct = float(report.hot_coverage_before_pct)

    def preload_for_topic(
        self,
        *,
        topic_hint: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        max_experts_per_layer: int | None = None,
        passes: int | None = None,
        fast_phase0_only: bool = False,
    ) -> dict[str, Any]:
        """`POST /v1/nozo/preload` 用: 選択式チップや入力中ヒントから Neural Scout 先読みを実行する。

        責務:
          - `fast_phase0_only=True` (入力中タイピング先読み用):
            93 層ドライ GPU パスと KV リセットを一切行わず、Phase-0 (`StatisticalScoutPrior` +
            `NeuralLinkAutomaton` による VRAM バースト先読み) のみを `< 0.5s` で完了させる。
            アクティブなマルチターン接頭辞 KV キャッシュも破壊しない。
          - `fast_phase0_only=False` (従来挙動):
            `self.lock` 配下で Phase 1 (Neural Scout) + Phase 2 (10-GPU 並列バーストプリロード) のみを
            実行してドメイン知識エキスパートを VRAM SQ2 LRU へ常駐させ、完了後は KV をクリーンリセットする。
        """
        msg_list: list[dict[str, Any]]
        if isinstance(messages, list) and len(messages) > 0:
            msg_list = messages
        elif isinstance(topic_hint, str) and topic_hint.strip():
            msg_list = [{"role": "user", "content": topic_hint.strip()}]
        else:
            raise ValueError("Provide a non-empty 'topic_hint' string or non-empty 'messages' list")

        prompt_ids = encode_kimi_chat_messages(self.tok, msg_list, enable_thinking=False)
        if len(prompt_ids) >= self.max_ctx_len - 4:
            raise ValueError(
                f"Preload prompt length ({len(prompt_ids)} tokens) exceeds max_ctx_len safety limit "
                f"({self.max_ctx_len - 4})"
            )

        base_cfg = getattr(self, "neural_scout_config", None) or NeuralScoutConfig()
        eff_cfg = NeuralScoutConfig(
            enabled=True,
            max_experts_per_layer=(
                int(max_experts_per_layer)
                if max_experts_per_layer is not None
                else int(base_cfg.max_experts_per_layer)
            ),
            min_score_margin=float(base_cfg.min_score_margin),
            min_neural_mass=float(base_cfg.min_neural_mass),
            passes=int(passes) if passes is not None else int(base_cfg.passes),
            max_total_experts=int(base_cfg.max_total_experts),
            skip_if_hot_coverage_pct=float(base_cfg.skip_if_hot_coverage_pct),
        )
        eff_cfg.validate()

        if bool(fast_phase0_only):
            # 入力中先読み: 93 層 GPU パスゼロ・KV/接頭辞キャッシュ無破壊で Phase-0 のみ超高速完了
            with self.lock:
                n_p0_loaded, p0_ms, p0_per_layer = run_zero_reset_phase0_prefix_preload(
                    runner=self.runner,
                    suffix_ids=prompt_ids,
                    config=eff_cfg,
                    statistical_prior=getattr(self, "scout_stat_prior", None),
                    neural_link_automaton=getattr(self, "neural_link_automaton", None),
                )
                p0_report = NeuralScoutReport(
                    scout_ms=0.0,
                    preload_ms=p0_ms,
                    prefill_ms=0.0,
                    predicted_experts=sum(p0_per_layer.values()),
                    preloaded_experts=n_p0_loaded,
                    hot_coverage_before_pct=100.0,
                    hot_coverage_after_pct=100.0,
                    passes_executed=0,
                    per_layer_counts=p0_per_layer,
                    skipped_already_hot=True,
                    reused_scout_prefill=False,
                    rollback_mode="fast_phase0_only",
                    stat_preloaded_experts=n_p0_loaded,
                    stat_preload_ms=p0_ms,
                )
                self._record_scout_report(p0_report)
                if n_p0_loaded > 0:
                    self._save_hot_snapshot_safe()
            return {
                "status": "ok",
                "fast_phase0_only": True,
                "preloaded_experts": int(n_p0_loaded),
                "predicted_experts": int(sum(p0_per_layer.values())),
                "stat_preloaded_experts": int(n_p0_loaded),
                "stat_preload_seconds": round(float(p0_ms) / 1000.0, 3),
                "hot_coverage_before_pct": 100.0,
                "scout_seconds": 0.0,
                "preload_seconds": round(float(p0_ms) / 1000.0, 3),
                "skipped_already_hot": True,
                "passes_executed": 0,
                "layers_with_preloads": len(p0_per_layer),
                "prompt_tokens": len(prompt_ids),
            }

        with self.lock:
            self._invalidate_prefix_cache()
            self.runner.reset_cache(decay_moe_shift=None)
            self.drafter.reset_kv()
            try:
                _, _, _, report = run_neural_scout_and_preload(
                    runner=self.runner,
                    drafter=self.drafter,
                    prompt_ids=prompt_ids,
                    layers=self.avail_layers,
                    aux_layer_ids=kOfficialDsparkAuxLayerIds,
                    config=eff_cfg,
                    pos_start=0,
                    verify_generation_guard=True,
                    skip_final_prefill=True,
                    statistical_prior=getattr(self, "scout_stat_prior", None),
                    neural_link_automaton=getattr(self, "neural_link_automaton", None),
                )
                self._record_scout_report(report)
                self._save_scout_stat_prior_safe()
                if report.preloaded_experts > 0:
                    self._save_hot_snapshot_safe()
            finally:
                # 実ユーザー発話へ向けて KV/KDA/DSpark と接頭辞キャッシュを必ずクリーン状態へ戻す (W-TinyLFU 減衰なし)
                self.runner.reset_cache(decay_moe_shift=None)
                self.drafter.reset_kv()
                self._invalidate_prefix_cache()

        return {
            "status": "ok",
            "fast_phase0_only": False,
            "preloaded_experts": int(report.preloaded_experts),
            "predicted_experts": int(report.predicted_experts),
            "stat_preloaded_experts": int(getattr(report, "stat_preloaded_experts", 0)),
            "stat_preload_seconds": round(float(getattr(report, "stat_preload_ms", 0.0)) / 1000.0, 3),
            "hot_coverage_before_pct": round(float(report.hot_coverage_before_pct), 2),
            "scout_seconds": round(float(report.scout_ms) / 1000.0, 3),
            "preload_seconds": round(float(report.preload_ms) / 1000.0, 3),
            "skipped_already_hot": bool(report.skipped_already_hot),
            "passes_executed": int(report.passes_executed),
            "layers_with_preloads": len(report.per_layer_counts),
            "prompt_tokens": len(prompt_ids),
        }

    def generate_stream(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int | None = None,
        temperature: float = 0.0,
        stop: list[str] | None = None,
        enable_thinking: bool = False,
        repetition_penalty: float | None = None,
        seed: int | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[dict[str, Any]]:
        """1 会話ターンを投機検証ループで増分生成し、UTF-8 安全・構造タグ分離済みのチャンク辞書を yield する。"""
        max_new = max(1, int(max_tokens if max_tokens is not None else self.default_max_tokens))
        temp = max(0.0, float(temperature))
        rep_pen = float(self.default_repetition_penalty if repetition_penalty is None else repetition_penalty)
        stop_list = _normalize_stop_param(stop)
        thinking_mode = bool(enable_thinking)

        prompt_ids = encode_kimi_chat_messages(self.tok, messages, enable_thinking=thinking_mode)
        prompt_tokens = len(prompt_ids)
        last_user_text = ""
        for _msg in reversed(messages):
            if str(_msg.get("role", "")).strip().lower() == "user":
                _c = _msg.get("content", "")
                if isinstance(_c, str):
                    last_user_text = _c
                    break
        user_turn_tokens: list[int] = (
            self.tok.encode(last_user_text, add_bos=False) if last_user_text else []
        )
        if prompt_tokens >= self.max_ctx_len - 4:
            raise ValueError(
                f"Prompt length ({prompt_tokens} tokens) exceeds max_ctx_len safety limit ({self.max_ctx_len - 4})"
            )

        eog_stop_ids = kKimiBaseEogTokenIds if thinking_mode else kKimiInstantReplyEogTokenIds
        # Crossword 緩和から構造タグ (`<|open|>/<|close|>/<|sep|>/<|end_of_msg|>`) を常に保護
        crossword_protect_ids = kKimiProtectedStructuralTokenIds

        think_parser = KimiThinkingStreamParser(self.tok, stop_strings=stop_list) if thinking_mode else None
        plain_decoder = Utf8SafeTokenStreamDecoder(self.tok, stop_strings=stop_list) if not thinking_mode else None

        def _push_decoded(tid: int) -> tuple[str, str, bool]:
            if think_parser is not None:
                return think_parser.push_token(tid)
            assert plain_decoder is not None
            c_delta, hit_stop = plain_decoder.push_token(tid)
            return "", c_delta, hit_stop

        def _flush_decoded() -> tuple[str, str]:
            if think_parser is not None:
                return think_parser.flush()
            assert plain_decoder is not None
            return "", plain_decoder.flush()

        # GPU 推論全体はスレッドセーフに 1 リクエストずつ直列実行する
        with self.lock:
            t_all0 = time.monotonic()
            completed_cleanly = False
            cached_len = len(self._cached_ctx_ids)
            is_exact_prefix_hit = (
                self.prefix_cache_enabled
                and cached_len > 0
                and prompt_tokens > cached_len
                and prompt_ids[:cached_len] == self._cached_ctx_ids
            )
            prefix_reused_tokens = cached_len if is_exact_prefix_hit else 0
            # `committed_ids` は runner と drafter の双方に厳密コミット済みのトークン列 (不変条件: len == n_ctx)
            committed_ids: list[int] = []
            last_raw_logits: np.ndarray | None = None
            scout_cfg = getattr(self, "neural_scout_config", None)
            use_neural_scout = bool(scout_cfg is not None and scout_cfg.enabled)
            scout_seconds = 0.0
            scout_preload_seconds = 0.0
            scout_stat_preload_seconds = 0.0
            scout_bg_flush_seconds = 0.0
            scout_preloaded_experts = 0
            scout_stat_preloaded_experts = 0
            scout_hot_coverage_pct = 0.0
            scout_hot_coverage_after_pct: float | None = None
            scout_reused_prefill = False
            scout_skipped_already_hot = False
            scout_rollback_mode = "none"
            req_prompt_lookup_hits = 0
            req_prompt_lookup_draft_tokens = 0
            stat_prior = getattr(self, "scout_stat_prior", None)
            link_auto = getattr(self, "neural_link_automaton", None)
            drift_tracker: DecodeNeuralDriftTracker | None = (
                DecodeNeuralDriftTracker()
                if bool(getattr(self, "scout_decode_drift_enabled", False))
                else None
            )

            try:
                eff_prefill_max_cold = int(getattr(self, "prefill_max_cold_experts", kDefaultPrefillMaxColdExperts))
                eff_prefill_cold_override = eff_prefill_max_cold if eff_prefill_max_cold >= 0 else None
                eff_prefill_allow_cold_cap = bool(getattr(self, "prefill_cold_cap", False)) or (
                    eff_prefill_cold_override is not None
                )
                use_single_pass_scout = bool(
                    use_neural_scout and getattr(self, "scout_single_pass_prefill", False)
                )

                if is_exact_prefix_hit:
                    # Wave V6 Move #2 + Wave V7.3 BUG #1 修正:
                    # 厳密接頭辞ヒット時は KDA/DSA/DSpark KV を絶対リセットせず、
                    # Neural Scout 有効時も「KV リセットゼロ Phase-0 予測先読み -> 差分サフィックス増分プリフィル」
                    # のみ実行することで、len(suffix_ids) > 16 の実マルチターン会話でも接頭辞キャッシュを 100% 保持する。
                    suffix_ids = prompt_ids[cached_len:]
                    prev_lru = self.runner.moe.get_lru_summary()
                    t_pre0 = time.monotonic()
                    if use_neural_scout and (not use_single_pass_scout) and os.environ.get("KIMI_V7_SCOUT_PREFIX_MULTICHUNK", "1") != "0":
                        assert scout_cfg is not None
                        pre, _, _, scout_report = run_neural_scout_and_preload(
                            runner=self.runner,
                            drafter=self.drafter,
                            prompt_ids=prompt_ids,
                            layers=self.avail_layers,
                            aux_layer_ids=kOfficialDsparkAuxLayerIds,
                            config=scout_cfg,
                            pos_start=cached_len,
                            chunk_max_tokens=32,
                            verify_generation_guard=True,
                            statistical_prior=stat_prior,
                            neural_link_automaton=link_auto,
                        )
                        self._record_scout_report(scout_report)
                        scout_seconds = scout_report.scout_ms / 1000.0
                        scout_preload_seconds = scout_report.preload_ms / 1000.0
                        scout_stat_preload_seconds = scout_report.stat_preload_ms / 1000.0
                        scout_bg_flush_seconds = scout_report.bg_dram_flush_wait_ms / 1000.0
                        scout_preloaded_experts = int(scout_report.preloaded_experts)
                        scout_stat_preloaded_experts = int(scout_report.stat_preloaded_experts)
                        scout_hot_coverage_pct = float(scout_report.hot_coverage_before_pct)
                        scout_hot_coverage_after_pct = scout_report.hot_coverage_after_pct
                        scout_reused_prefill = bool(scout_report.reused_scout_prefill)
                        scout_skipped_already_hot = bool(scout_report.skipped_already_hot)
                        scout_rollback_mode = str(scout_report.rollback_mode)
                        self.total_prefix_cache_hits += 1
                        self.total_prefix_reused_tokens += prefix_reused_tokens
                    elif use_neural_scout:
                        assert scout_cfg is not None
                        n_p0_loaded, p0_ms, p0_per_layer = run_zero_reset_phase0_prefix_preload(
                            runner=self.runner,
                            suffix_ids=suffix_ids,
                            config=scout_cfg,
                            statistical_prior=stat_prior,
                            neural_link_automaton=link_auto,
                        )
                        suffix_collector = NeuralScoutCollector(min_score_margin=scout_cfg.min_score_margin)
                        t_inc0 = time.monotonic()
                        pre, _, _ = prefill_tokens_incremental(
                            runner=self.runner,
                            drafter=self.drafter,
                            token_ids=suffix_ids,
                            pos_start=cached_len,
                            layers=self.avail_layers,
                            aux_layer_ids=kOfficialDsparkAuxLayerIds,
                            verify_generation_guard=True,
                            allow_cold_cap=eff_prefill_allow_cold_cap,
                            max_cold_override=eff_prefill_cold_override,
                            neural_scout_collector=suffix_collector,
                        )
                        inc_ms = (time.monotonic() - t_inc0) * 1000.0
                        obs_cov = float(suffix_collector.hot_coverage_pct) if suffix_collector.observed_calls > 0 else 100.0
                        if suffix_collector.observed_calls > 0:
                            top_masses = suffix_collector.export_layer_top_masses()
                            if top_masses:
                                if stat_prior is not None:
                                    stat_prior.record_observation(suffix_ids, top_masses)
                                if link_auto is not None and hasattr(link_auto, "observe_layer_chain"):
                                    link_auto.observe_layer_chain(top_masses)
                        prefix_report = NeuralScoutReport(
                            scout_ms=0.0,
                            preload_ms=p0_ms,
                            prefill_ms=inc_ms,
                            predicted_experts=sum(p0_per_layer.values()),
                            preloaded_experts=n_p0_loaded,
                            hot_coverage_before_pct=obs_cov,
                            hot_coverage_after_pct=obs_cov,
                            passes_executed=0,
                            per_layer_counts=p0_per_layer,
                            skipped_already_hot=True,
                            reused_scout_prefill=True,
                            rollback_mode="prefix_cache_zero_reset",
                            stat_preloaded_experts=n_p0_loaded,
                            stat_preload_ms=p0_ms,
                        )
                        self._record_scout_report(prefix_report)
                        scout_seconds = 0.0
                        scout_preload_seconds = p0_ms / 1000.0
                        scout_stat_preload_seconds = p0_ms / 1000.0
                        scout_bg_flush_seconds = 0.0
                        scout_preloaded_experts = int(n_p0_loaded)
                        scout_stat_preloaded_experts = int(n_p0_loaded)
                        scout_hot_coverage_pct = obs_cov
                        scout_hot_coverage_after_pct = obs_cov
                        scout_reused_prefill = True
                        scout_skipped_already_hot = True
                        scout_rollback_mode = "prefix_cache_zero_reset"
                        self.total_prefix_cache_hits += 1
                        self.total_prefix_reused_tokens += prefix_reused_tokens
                    else:
                        pre, _, _ = prefill_tokens_incremental(
                            runner=self.runner,
                            drafter=self.drafter,
                            token_ids=suffix_ids,
                            pos_start=cached_len,
                            layers=self.avail_layers,
                            aux_layer_ids=kOfficialDsparkAuxLayerIds,
                            verify_generation_guard=True,
                            allow_cold_cap=eff_prefill_allow_cold_cap,
                            max_cold_override=eff_prefill_cold_override,
                        )
                        self.total_prefix_cache_hits += 1
                        self.total_prefix_reused_tokens += prefix_reused_tokens
                    prefill_seconds = time.monotonic() - t_pre0
                else:
                    # 新会話・接頭辞不一致: KDA/DSA/DSpark 状態を完全リセット + W-TinyLFU 頻度減衰
                    self._invalidate_prefix_cache()
                    self.runner.reset_cache(decay_moe_shift=self.decay_moe_shift)
                    self.drafter.reset_kv()
                    prev_lru = self.runner.moe.get_lru_summary()
                    t_pre0 = time.monotonic()
                    if use_single_pass_scout:
                        # Wave V7.3 Part D (オプトイン 1-Pass 融合プリフィル):
                        # ドライ 93 層 Scout パスと再 reset_cache を省き、Phase-0 先読み + 本プリフィル 1 回で
                        # 統計/層間学習と裏スレッド DRAM プリロードを同時完了させる。
                        assert scout_cfg is not None
                        n_p0_loaded, p0_ms, p0_per_layer = run_zero_reset_phase0_prefix_preload(
                            runner=self.runner,
                            suffix_ids=prompt_ids,
                            config=scout_cfg,
                            statistical_prior=stat_prior,
                            neural_link_automaton=link_auto,
                        )
                        single_collector = NeuralScoutCollector(min_score_margin=scout_cfg.min_score_margin)
                        c_loop = getattr(self.runner, "_tp8_c_loop", None)
                        can_bg_overlap = (
                            c_loop is not None
                            and hasattr(c_loop, "set_scout_bg_preload")
                            and hasattr(c_loop, "flush_bg_preload")
                        )
                        bg_enq = 0
                        bg_loaded = 0
                        bg_flush_ms = 0.0
                        t_inc0 = time.monotonic()
                        if can_bg_overlap:
                            c_loop.set_scout_bg_preload(
                                True,
                                max_experts_per_layer=int(scout_cfg.max_experts_per_layer),
                                min_neural_mass=float(scout_cfg.min_neural_mass),
                            )
                        try:
                            pre, _, _ = prefill_tokens_incremental(
                                runner=self.runner,
                                drafter=self.drafter,
                                token_ids=prompt_ids,
                                pos_start=0,
                                layers=self.avail_layers,
                                aux_layer_ids=kOfficialDsparkAuxLayerIds,
                                verify_generation_guard=True,
                                allow_cold_cap=eff_prefill_allow_cold_cap,
                                max_cold_override=eff_prefill_cold_override,
                                neural_scout_collector=single_collector,
                            )
                        finally:
                            if can_bg_overlap:
                                c_loop.set_scout_bg_preload(False)
                                bg_st = c_loop.flush_bg_preload() or {}
                                bg_enq = int(bg_st.get("enqueued", 0))
                                bg_loaded = int(bg_st.get("loaded", 0))
                                bg_flush_ms = float(bg_st.get("flush_wait_ms", 0.0))
                        inc_ms = (time.monotonic() - t_inc0) * 1000.0
                        obs_cov = float(single_collector.hot_coverage_pct) if single_collector.observed_calls > 0 else 100.0
                        if single_collector.observed_calls > 0:
                            top_masses = single_collector.export_layer_top_masses()
                            if top_masses:
                                if stat_prior is not None:
                                    stat_prior.record_observation(prompt_ids, top_masses)
                                if link_auto is not None and hasattr(link_auto, "observe_layer_chain"):
                                    link_auto.observe_layer_chain(top_masses)
                        sp_report = NeuralScoutReport(
                            scout_ms=0.0,
                            preload_ms=p0_ms,
                            prefill_ms=inc_ms,
                            predicted_experts=sum(p0_per_layer.values()),
                            preloaded_experts=n_p0_loaded,
                            hot_coverage_before_pct=obs_cov,
                            hot_coverage_after_pct=obs_cov,
                            passes_executed=1,
                            per_layer_counts=p0_per_layer,
                            skipped_already_hot=True,
                            reused_scout_prefill=True,
                            rollback_mode="single_pass_fused_prefill",
                            stat_preloaded_experts=n_p0_loaded,
                            stat_preload_ms=p0_ms,
                            bg_dram_enqueued=bg_enq,
                            bg_dram_loaded=bg_loaded,
                            bg_dram_flush_wait_ms=bg_flush_ms,
                        )
                        self._record_scout_report(sp_report)
                        scout_seconds = 0.0
                        scout_preload_seconds = p0_ms / 1000.0
                        scout_stat_preload_seconds = p0_ms / 1000.0
                        scout_bg_flush_seconds = bg_flush_ms / 1000.0
                        scout_preloaded_experts = int(n_p0_loaded)
                        scout_stat_preloaded_experts = int(n_p0_loaded)
                        scout_hot_coverage_pct = obs_cov
                        scout_hot_coverage_after_pct = obs_cov
                        scout_reused_prefill = True
                        scout_skipped_already_hot = True
                        scout_rollback_mode = "single_pass_fused_prefill"
                    elif use_neural_scout:
                        assert scout_cfg is not None
                        pre, _, _, scout_report = run_neural_scout_and_preload(
                            runner=self.runner,
                            drafter=self.drafter,
                            prompt_ids=prompt_ids,
                            layers=self.avail_layers,
                            aux_layer_ids=kOfficialDsparkAuxLayerIds,
                            config=scout_cfg,
                            pos_start=0,
                            verify_generation_guard=True,
                            statistical_prior=stat_prior,
                            neural_link_automaton=link_auto,
                        )
                        self._record_scout_report(scout_report)
                        scout_seconds = float(scout_report.scout_ms) / 1000.0
                        scout_preload_seconds = float(scout_report.preload_ms) / 1000.0
                        scout_stat_preload_seconds = float(getattr(scout_report, "stat_preload_ms", 0.0)) / 1000.0
                        scout_bg_flush_seconds = float(getattr(scout_report, "bg_dram_flush_wait_ms", 0.0)) / 1000.0
                        scout_preloaded_experts = int(scout_report.preloaded_experts)
                        scout_stat_preloaded_experts = int(getattr(scout_report, "stat_preloaded_experts", 0))
                        scout_hot_coverage_pct = float(scout_report.hot_coverage_before_pct)
                        scout_hot_coverage_after_pct = scout_report.hot_coverage_after_pct
                        scout_reused_prefill = bool(scout_report.reused_scout_prefill)
                        scout_skipped_already_hot = bool(scout_report.skipped_already_hot)
                        scout_rollback_mode = str(scout_report.rollback_mode)
                    else:
                        pre, _, _ = prefill_tokens_incremental(
                            runner=self.runner,
                            drafter=self.drafter,
                            token_ids=prompt_ids,
                            pos_start=0,
                            layers=self.avail_layers,
                            aux_layer_ids=kOfficialDsparkAuxLayerIds,
                            verify_generation_guard=True,
                            allow_cold_cap=eff_prefill_allow_cold_cap,
                            max_cold_override=eff_prefill_cold_override,
                        )
                    prefill_seconds = time.monotonic() - t_pre0

                self.last_prefix_reused_tokens = prefix_reused_tokens
                committed_ids = list(prompt_ids)
                n_ctx = prompt_tokens
                rng = np.random.default_rng(int(seed) if seed is not None else int(time.time_ns() & 0xFFFFFFFF))

                init_logits = pre["logits"][0]
                last_raw_logits = np.array(init_logits, dtype=np.float32, copy=True)
                prod_auto = getattr(self, "_product_automaton", None)
                use_auto_logit_guard = bool(
                    prod_auto is not None and getattr(self, "automaton_logit_guard_enabled", False)
                )
                utf8_dfa = getattr(self, "_utf8_dfa", None) if bool(getattr(self, "utf8_dfa_guard_enabled", False)) else None
                if use_auto_logit_guard:
                    from kimi_v7_product_automaton_bridge import kAutoGuardPolicyDfaBit, kAutoGuardUtf8Bit

                    init_logits = prod_auto.mask_single_logits_1d(
                        init_logits,
                        user_turn_tokens=user_turn_tokens,
                        guard_flags=kAutoGuardUtf8Bit | kAutoGuardPolicyDfaBit,
                    )
                elif utf8_dfa is not None:
                    init_logits = utf8_dfa.mask_logits_1d(init_logits, 0)
                if temp > 0.0:
                    _, p_init = log_softmax_1d(init_logits / max(temp, 1e-6))
                    anchor_tok = int(rng.choice(len(p_init), p=p_init))
                else:
                    anchor_tok = int(np.argmax(init_logits))

                gen_ids: list[int] = []
                verify_rounds = 0
                finish_reason: str | None = None
                last_round_lru_pct = float(prev_lru.get("sq2_hit_pct", 0.0))

                req_tier3_steps = 0
                req_tier3_ms = 0.0
                req_tier3_margin_triggers = 0
                req_anomaly_triggers = 0
                req_corr_v2_checked = 0
                req_corr_v2_triggered = 0
                req_corr_v2_flipped = 0
                req_corr_v2_hyst_steps = 0
                req_corr_v2_probe_ms = 0.0
                req_corr_v2_exact_ms = 0.0
                corr_v2_hyst_rem = 0

                def _build_metrics(round_lru: dict[str, Any] | None = None) -> dict[str, Any]:
                    elapsed = max(time.monotonic() - t_all0, 1e-6)
                    gen_wall = max(elapsed - prefill_seconds, 1e-6)
                    cur_lru = round_lru or {}
                    return {
                        "tok_per_s": round(len(gen_ids) / elapsed, 3),
                        "decode_tok_per_s": round(len(gen_ids) / gen_wall, 3) if len(gen_ids) > 0 else 0.0,
                        "elapsed_seconds": round(elapsed, 3),
                        "prefill_seconds": round(prefill_seconds, 3),
                        "prefix_reused_tokens": prefix_reused_tokens,
                        "scout_seconds": round(scout_seconds, 3),
                        "scout_preload_seconds": round(scout_preload_seconds, 3),
                        "scout_stat_preload_seconds": round(scout_stat_preload_seconds, 3),
                        "scout_bg_flush_seconds": round(scout_bg_flush_seconds, 3),
                        "scout_preloaded_experts": int(scout_preloaded_experts),
                        "scout_stat_preloaded_experts": int(scout_stat_preloaded_experts),
                        "scout_hot_coverage_pct": round(scout_hot_coverage_pct, 2),
                        "scout_hot_coverage_after_pct": (
                            round(float(scout_hot_coverage_after_pct), 2)
                            if scout_hot_coverage_after_pct is not None
                            else None
                        ),
                        "scout_reused_prefill": bool(scout_reused_prefill),
                        "scout_skipped_already_hot": bool(scout_skipped_already_hot),
                        "scout_rollback_mode": scout_rollback_mode,
                        "prompt_lookup_hits": int(req_prompt_lookup_hits),
                        "prompt_lookup_draft_tokens": int(req_prompt_lookup_draft_tokens),
                        "verify_rounds": verify_rounds,
                        "tau": round(len(gen_ids) / max(verify_rounds, 1), 2),
                        "round_lru_sq2_hit_pct": round(float(cur_lru.get("sq2_hit_pct", last_round_lru_pct)), 2),
                        "cum_lru_sq2_hit_pct": round(float(cur_lru.get("cum_sq2_hit_pct", last_round_lru_pct)), 2),
                        "tier3_reverify_steps": int(req_tier3_steps),
                        "tier3_reverify_ms": round(float(req_tier3_ms), 2),
                        "tier3_margin_triggers": int(req_tier3_margin_triggers),
                        "neuron_anomaly_triggers": int(req_anomaly_triggers),
                        "corr_v2_checked": int(req_corr_v2_checked),
                        "corr_v2_triggered": int(req_corr_v2_triggered),
                        "corr_v2_flipped": int(req_corr_v2_flipped),
                        "corr_v2_probe_ms": round(float(req_corr_v2_probe_ms), 2),
                        "corr_v2_exact_ms": round(float(req_corr_v2_exact_ms), 2),
                        "corr_v2_hyst_steps": int(req_corr_v2_hyst_steps),
                    }

                def _finalize_clean_turn() -> None:
                    nonlocal completed_cleanly
                    cancelled = cancel_event is not None and cancel_event.is_set()
                    if not cancelled:
                        completed_cleanly = True
                        if self.prefix_cache_enabled:
                            assert len(committed_ids) == n_ctx
                            self._cached_ctx_ids = list(committed_ids)
                            self._cached_last_logits = last_raw_logits
                        else:
                            self._invalidate_prefix_cache()
                        if drift_tracker is not None:
                            drift_plan = drift_tracker.drain_preload_plan()
                            if drift_plan:
                                burst_preload_experts(self.runner, drift_plan, skip_already_hot=True)
                        self._save_scout_stat_prior_safe()
                        self._save_hot_snapshot_safe()
                        if (
                            prod_auto is not None
                            and bool(getattr(self, "automaton_hippocampus_enabled", False))
                            and len(gen_ids) >= 4
                        ):
                            # 本番で Kimi が検証採択した確定応答のみを O(1) で WFSA (海馬) へオンライン追記
                            prod_auto.observe_wfsa_tokens(list(gen_ids) + [-1], weight_increment=1)
                            self._automaton_hippocampus_dirty = True
                            mem = getattr(self, "_sam_session_memory_tokens", None)
                            if isinstance(mem, list):
                                mem.extend(gen_ids)
                                mem.append(-1)
                                if len(mem) > 4096:
                                    del mem[:-4096]
                            self._save_automaton_hippocampus_safe()

                # 1) プリフィル直後の初回トークンが既に EOG だった場合は即終了
                if anchor_tok in eog_stop_ids:
                    finish_reason = "stop"
                elif max_new == 1 or n_ctx >= self.max_ctx_len - 2:
                    gen_ids.append(anchor_tok)
                    r_d, c_d, hit_stop = _push_decoded(anchor_tok)
                    r_t, c_t = ("", "") if hit_stop else _flush_decoded()
                    finish_reason = "stop" if hit_stop else "length"
                    metrics = _build_metrics()
                    self._record_request_stats(len(gen_ids), metrics["elapsed_seconds"], last_round_lru_pct)
                    _finalize_clean_turn()
                    yield {
                        "delta": c_d + c_t,
                        "reasoning_delta": r_d + r_t,
                        "finish_reason": finish_reason,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": len(gen_ids),
                        "round_token_ids": [int(anchor_tok)],
                        "metrics": metrics,
                    }
                    return

                # 2) DSpark + Target V7 投機検証メインループ
                tier3_fact_m = int(getattr(self, "fact_reverify_m", 0))
                tier3_layer_m_sched = getattr(self, "fact_reverify_layer_m_schedule", None) or {}
                tier3_fact_k = int(getattr(self, "fact_reverify_k", 16))
                tier3_max_steps = int(getattr(self, "fact_reverify_max_steps", 16))
                tier3_margin_thresh = max(0.0, float(getattr(self, "fact_reverify_margin_thresh", 0.0)))
                tier3_enabled = bool(
                    (tier3_fact_m > 0 or bool(tier3_layer_m_sched)) and tier3_max_steps > 0 and temp == 0.0
                )
                anomaly_guard_on = bool(getattr(self, "neuron_anomaly_guard", False))
                in_tier3_num_mode = False
                force_strict_next_round = False
                id_to_bytes_map = getattr(self.tok, "id_to_bytes", None) or {}

                def _tok_has_digit(tid: int) -> bool:
                    b = id_to_bytes_map.get(int(tid), b"")
                    return any(48 <= ch <= 57 for ch in b)

                def _tok_is_num_punct(tid: int) -> bool:
                    b = id_to_bytes_map.get(int(tid), b"")
                    return bool(b) and all(ch in (46, 44) for ch in b)  # '.' or ','

                def _tok_is_content_for_margin(tid: int) -> bool:
                    b = id_to_bytes_map.get(int(tid), b"")
                    if not b:
                        return False
                    # 空白・改行・Markdown記号のみのトークンはマージン再検証から除外 (実質意味語のみ精査)
                    return any(ch not in b" \t\r\n*`#->:;,.\"'()[]{}" for ch in b)

                def _is_raw_code_prefix(cur_gen: list[int], cur_anc: int) -> bool:
                    head_ids = (cur_gen + [int(cur_anc)])[:8]
                    raw_b = b"".join(id_to_bytes_map.get(int(t), b"") for t in head_ids).lstrip()
                    return raw_b.startswith((b"def ", b"class ", b"import ", b"from ", b"async def "))

                def _run_tier3_single_token(
                    tok_id: int,
                    cur_gen_pfx: list[int],
                ) -> tuple[int, np.ndarray, np.ndarray]:
                    """Tier 3: 怪しい数値/低マージン/異常位置のみ T=1 で k=16, bias=0, 全 3072 + 4-bit Fine を
                    45 GiB Hot Zone 非汚染 (Scratch Tail 専用) でオンデマンド実行。"""
                    nonlocal req_tier3_steps, req_tier3_ms
                    t3_0 = time.monotonic()
                    t3_m = tier3_fact_m if tier3_fact_m > 0 else max(tier3_layer_m_sched.values(), default=256)
                    t3_ver = self.runner.forward_step(
                        [int(tok_id)],
                        self.avail_layers,
                        save_snapshot=False,
                        compute_logits_all_tokens=True,
                        aux_layer_ids=kOfficialDsparkAuxLayerIds,
                        active_k_override=tier3_fact_k,
                        cache_bias_override=0.0,
                        max_cold_override=-1,
                        m_active_override=t3_m,
                        layer_m_schedule_override=(tier3_layer_m_sched if tier3_layer_m_sched else None),
                        sq2_active_neurons_override=0,
                        sq2_layer_schedule_override={},
                        sq2_scratch_only_miss=True,
                        spec_branch_pool_cap_override=0,
                    )
                    t3_raw = np.array(t3_ver["logits"][0], dtype=np.float32, copy=True)
                    t3_logits = t3_raw.copy()
                    if rep_pen != 1.0 and cur_gen_pfx:
                        for gid in set(cur_gen_pfx):
                            if 0 <= gid < t3_logits.shape[0]:
                                v = float(t3_logits[gid])
                                t3_logits[gid] = (v / rep_pen) if v > 0.0 else (v * rep_pen)
                    if use_auto_logit_guard and prod_auto is not None:
                        from kimi_v7_product_automaton_bridge import kAutoGuardAllBits

                        t3_logits = prod_auto.mask_single_logits_1d(
                            t3_logits,
                            generated_prefix_tokens=cur_gen_pfx + [int(tok_id)],
                            user_turn_tokens=user_turn_tokens,
                            guard_flags=kAutoGuardAllBits,
                        )
                    t3_next = int(np.argmax(t3_logits))
                    t3_aux = np.stack([self.runner.copy_aux_hidden_host(0)], axis=0)
                    req_tier3_steps += 1
                    req_tier3_ms += (time.monotonic() - t3_0) * 1000.0
                    return t3_next, t3_raw, t3_aux

                corr_v2_active = bool(self.corr_automaton_enabled and not self.full_sq4_reference)
                corr_v2_start_layer = int(self.corr_automaton_start_layer)
                corr_v2_sub_ff = int(getattr(self, "corr_automaton_sub_ff", 0))
                corr_v2_fine_ff = int(getattr(self, "corr_automaton_fine_ff", 0))
                corr_v2_delta_layers = tuple(getattr(self, "corr_automaton_delta_layers", (1, 92)))
                corr_v2_state2_k_cfg = int(getattr(self, "corr_automaton_state2_k", 16))
                corr_v2_state2_max_cold_cfg = int(getattr(self, "corr_automaton_state2_max_cold", -1))
                corr_v2_hysteresis_cfg = int(getattr(self, "corr_automaton_hysteresis", 0))
                corr_v2_use_strict_full = (corr_v2_fine_ff <= 0) or (corr_v2_fine_ff >= 3072)
                corr_v2_delta_span = max(0, int(corr_v2_delta_layers[1]) - int(corr_v2_delta_layers[0]) + 1)
                corr_v2_want_full_prefetch = bool(corr_v2_use_strict_full and corr_v2_delta_span >= 60)

                def _run_exact_full_sq4_single_token(
                    tok_id: int,
                    cur_gen_pfx: list[int],
                    pass1_k_hint: int | None = None,
                ) -> tuple[int, int, np.ndarray, np.ndarray]:
                    """STATE 2 (CORRECT): 単一トークンをオンデマンド SQ4 (Strict Full / Tiered Fine / 部分層) で再計算する。
                    戻り値: `(sampled_or_greedy_next, exact_argmax, ex_raw_logits, ex_aux_hidden)`。"""
                    nonlocal req_corr_v2_exact_ms
                    tc0 = time.monotonic()
                    if corr_v2_state2_k_cfg == 0:
                        eff_s2_k = (
                            int(pass1_k_hint)
                            if pass1_k_hint is not None and int(pass1_k_hint) > 0
                            else int(getattr(self.runner, "nozo_active_experts", 16))
                        )
                    else:
                        eff_s2_k = corr_v2_state2_k_cfg
                    ex_ver = self.runner.forward_exact_full_sq4_single_token(
                        int(tok_id),
                        self.avail_layers,
                        aux_layer_ids=kOfficialDsparkAuxLayerIds,
                        fine_ff=corr_v2_fine_ff,
                        delta_layer_range=corr_v2_delta_layers,
                        active_k_override=eff_s2_k,
                        cache_bias_override=0.0,
                        max_cold_override=corr_v2_state2_max_cold_cfg,
                    )
                    ex_raw = np.array(ex_ver["logits"][0], dtype=np.float32, copy=True)
                    ex_logits = ex_raw.copy()
                    if rep_pen != 1.0 and cur_gen_pfx:
                        for gid in set(cur_gen_pfx):
                            if 0 <= gid < ex_logits.shape[0]:
                                v = float(ex_logits[gid])
                                ex_logits[gid] = (v / rep_pen) if v > 0.0 else (v * rep_pen)
                    if use_auto_logit_guard and prod_auto is not None:
                        from kimi_v7_product_automaton_bridge import kAutoGuardAllBits

                        ex_logits = prod_auto.mask_single_logits_1d(
                            ex_logits,
                            generated_prefix_tokens=cur_gen_pfx + [int(tok_id)],
                            user_turn_tokens=user_turn_tokens,
                            guard_flags=kAutoGuardAllBits,
                        )
                    elif utf8_dfa is not None:
                        ex_utf8_st = utf8_dfa.compute_sequence_state(cur_gen_pfx + [int(tok_id)])
                        ex_logits = utf8_dfa.mask_logits_1d(ex_logits, ex_utf8_st)
                    ex_argmax = int(np.argmax(ex_logits))
                    if temp > 0.0:
                        _, p_ex = log_softmax_1d(ex_logits / max(temp, 1e-6))
                        ex_next = int(rng.choice(len(p_ex), p=p_ex))
                    else:
                        ex_next = ex_argmax
                    ex_aux = np.stack([self.runner.copy_aux_hidden_host(0)], axis=0)
                    req_corr_v2_exact_ms += (time.monotonic() - tc0) * 1000.0
                    return ex_next, ex_argmax, ex_raw, ex_aux

                while finish_reason is None and len(gen_ids) < max_new and n_ctx < self.max_ctx_len - 2:
                    if cancel_event is not None and cancel_event.is_set():
                        finish_reason = "stop"
                        break

                    verify_rounds += 1
                    remaining_ctx = max(1, self.max_ctx_len - n_ctx - 1)
                    in_code_syntax_pre = False
                    if prod_auto is not None and (getattr(self, "state_adaptive_routing", False) or tier3_enabled):
                        p_st_pre = prod_auto.query_prefix_state(gen_ids, anchor_tok)
                        in_code_syntax_pre = bool(p_st_pre.get("in_code_syntax", 0)) or _is_raw_code_prefix(
                            gen_ids, anchor_tok
                        )

                    if corr_v2_active and corr_v2_hyst_rem > 0:
                        # 反転直後の 1-token 粘着 STATE-2 (Pass-1/STATE-2 振動抑止)
                        ex_next, _ex_am, ex_raw, ex_aux = _run_exact_full_sq4_single_token(anchor_tok, gen_ids)
                        committed = [int(anchor_tok)]
                        n_commit = 1
                        self.drafter.inject_target_aux_hidden(ex_aux, pos_start=n_ctx)
                        bonus_tok = ex_next
                        last_raw_logits = ex_raw
                        corr_v2_hyst_rem -= 1
                        req_corr_v2_hyst_steps += 1
                    elif tier3_enabled and in_tier3_num_mode and (not in_code_syntax_pre) and req_tier3_steps < tier3_max_steps:
                        # 数値列継続中は T=16 投機木を飛ばし直接 T=1 Tier 3 高精度ステップを実行
                        t3_next, t3_raw, t3_aux = _run_tier3_single_token(anchor_tok, gen_ids)
                        committed = [int(anchor_tok)]
                        n_commit = 1
                        self.drafter.inject_target_aux_hidden(t3_aux, pos_start=n_ctx)
                        bonus_tok = t3_next
                        last_raw_logits = t3_raw
                        in_tier3_num_mode = _tok_has_digit(bonus_tok) or (
                            _tok_has_digit(anchor_tok) and _tok_is_num_punct(bonus_tok)
                        )
                    elif self.adaptive_tree and remaining_ctx >= 2:
                        eff_budget = min(self.tree_budget, remaining_ctx)
                        pl_enabled = bool(getattr(self, "prompt_lookup_enabled", False))
                        pl_min_draft = int(
                            getattr(self, "prompt_lookup_min_draft_tokens", kDefaultPromptLookupMinDraftTokens)
                        )
                        sam_enabled = bool(getattr(self, "sam_drafter_enabled", False))
                        auto_drafter_enabled = bool(
                            prod_auto is not None and getattr(self, "automaton_drafter_enabled", False)
                        )
                        ext_client = getattr(self, "_ext_ar_client", None)
                        if ext_client is not None and temp == 0.0:
                            from kimi_v7_external_ar_drafter import (
                                draft_dual_branch_external_ar_and_dspark,
                                format_qwen_chat_prefix,
                            )

                            qwen_pfx = format_qwen_chat_prefix(messages, disable_thinking=not thinking_mode)
                            gen_so_far_text = self.tok.decode(gen_ids) if gen_ids else ""
                            eog_hint = kKimiCloseTagTokenId if not thinking_mode else kKimiEndOfMsgTokenId
                            tree_res = draft_dual_branch_external_ar_and_dspark(
                                ext_client=ext_client,
                                qwen_prompt_prefix=qwen_pfx,
                                generated_text_before_anchor=gen_so_far_text,
                                tok=self.tok,
                                anchor_token_id=anchor_tok,
                                pos0=n_ctx,
                                drafter=self.drafter,
                                global_reader=self.runner._global_reader,
                                tree_budget=eff_budget,
                                ext_max_branch_tokens=int(getattr(self, "external_ar_max_branch_tokens", 11)),
                                eog_token_id=eog_hint,
                                executor=getattr(self, "_ext_ar_executor", None),
                            )
                        elif auto_drafter_enabled:
                            tree_res = prod_auto.draft_tree(
                                context_token_ids=committed_ids + [anchor_tok],
                                anchor_token_id=anchor_tok,
                                pos0=n_ctx,
                                generated_len=len(gen_ids),
                                drafter=self.drafter,
                                global_reader=self.runner._global_reader,
                                tree_budget=eff_budget,
                                temperature=temp,
                                stop_token_ids=eog_stop_ids,
                                session_memory_tokens=getattr(self, "_sam_session_memory_tokens", None),
                                user_turn_tokens=user_turn_tokens,
                                pure_automaton=bool(getattr(self, "automaton_pure_enabled", False)),
                                sam_direct_min_draft_tokens=pl_min_draft,
                            )
                        elif sam_enabled:
                            from kimi_v7_automaton_drafter import fuse_dspark_tree_with_automaton

                            tree_res = fuse_dspark_tree_with_automaton(
                                context_token_ids=committed_ids + [anchor_tok],
                                anchor_token_id=anchor_tok,
                                pos0=n_ctx,
                                drafter=self.drafter,
                                global_reader=self.runner._global_reader,
                                tree_budget=eff_budget,
                                temperature=temp,
                                stop_token_ids=eog_stop_ids,
                                session_memory_tokens=getattr(self, "_sam_session_memory_tokens", None),
                                direct_min_draft_tokens=pl_min_draft,
                            )
                        else:
                            tree_res = draft_with_prompt_lookup_or_dspark(
                                context_token_ids=committed_ids + [anchor_tok],
                                anchor_token_id=anchor_tok,
                                pos0=n_ctx,
                                drafter=self.drafter,
                                global_reader=self.runner._global_reader,
                                tree_budget=eff_budget,
                                temperature=temp,
                                prompt_lookup_enabled=pl_enabled,
                                prompt_lookup_drafter=getattr(self, "prompt_lookup_drafter", None),
                                min_draft_tokens=pl_min_draft,
                                stop_token_ids=eog_stop_ids,
                                use_adaptive_tree=True,
                            )
                        if tree_res.get("source") in (
                            "prompt_lookup",
                            "sam_direct",
                            "dspark_sam_hybrid",
                            "automaton_sam_direct",
                            "automaton_pure",
                            "automaton_dspark_hybrid",
                        ):
                            n_pl_draft = (
                                int(tree_res.get("sam_extended_nodes", 0))
                                if tree_res.get("source") in ("dspark_sam_hybrid", "automaton_dspark_hybrid")
                                else max(0, len(tree_res["token_ids"]) - 1)
                            )
                            if n_pl_draft > 0:
                                req_prompt_lookup_hits += 1
                                req_prompt_lookup_draft_tokens += n_pl_draft
                                self.total_prompt_lookup_hits = int(getattr(self, "total_prompt_lookup_hits", 0)) + 1
                                self.total_prompt_lookup_draft_tokens = (
                                    int(getattr(self, "total_prompt_lookup_draft_tokens", 0)) + n_pl_draft
                                )
                        if drift_tracker is not None:
                            drift_tracker.begin_round()
                        # 常時状態依存ルーティング:
                        #   - CODE_SYNTAX ラウンド: pool_cap=0 + コード専用高精度 (例: k=12, bias=0.05, max_cold=2)
                        #     で Python 専用エキスパートを RDMA 経由で LRU へ取り込み、構文・インデント崩れを根絶。
                        #   - PROSE_BODY / CODE_PROSE ラウンド: 0-Cold + 深さ重み付きプール (pool_cap=16 等) で最高速維持。
                        fwd_state_kwargs: dict[str, Any] = {}
                        prose_layer_sq2_sched = getattr(self, "prose_layer_sq2_schedule", None) or {}
                        if getattr(self, "state_adaptive_routing", False) and prod_auto is not None:
                            p_st = prod_auto.query_prefix_state(gen_ids, anchor_tok)
                            if p_st.get("in_code_syntax", 0) or _is_raw_code_prefix(gen_ids, anchor_tok):
                                fwd_state_kwargs["spec_branch_pool_cap_override"] = 0
                                fwd_state_kwargs["sq2_active_neurons_override"] = 0
                                fwd_state_kwargs["sq2_layer_schedule_override"] = {}
                                c_k = int(getattr(self, "code_active_experts", 0))
                                fwd_state_kwargs["active_k_override"] = (
                                    c_k if c_k > 0 else self.runner.nozo_active_experts
                                )
                                c_bias = float(getattr(self, "code_cache_bias", -1.0))
                                if c_bias >= 0.0:
                                    fwd_state_kwargs["cache_bias_override"] = c_bias
                                c_cold = int(getattr(self, "code_max_cold_experts", -2))
                                if c_cold >= -1:
                                    fwd_state_kwargs["max_cold_override"] = c_cold
                            else:
                                fwd_state_kwargs["spec_branch_pool_cap_override"] = int(
                                    getattr(self, "prose_spec_branch_pool_cap", 0)
                                )
                                fwd_state_kwargs["sq2_active_neurons_override"] = int(
                                    getattr(self, "prose_sq2_active_neurons", 0)
                                )
                                if prose_layer_sq2_sched:
                                    fwd_state_kwargs["sq2_layer_schedule_override"] = prose_layer_sq2_sched
                                p_k = int(getattr(self, "prose_active_experts", 0))
                                fwd_state_kwargs["active_k_override"] = (
                                    p_k if p_k > 0 else self.runner.nozo_active_experts
                                )
                        elif int(getattr(self, "prose_sq2_active_neurons", 0)) > 0 or prose_layer_sq2_sched:
                            fwd_state_kwargs["sq2_active_neurons_override"] = int(
                                getattr(self, "prose_sq2_active_neurons", 0)
                            )
                            if prose_layer_sq2_sched:
                                fwd_state_kwargs["sq2_layer_schedule_override"] = prose_layer_sq2_sched
                        if anomaly_guard_on and hasattr(self.runner.moe, "reset_anomaly_stats"):
                            self.runner.moe.reset_anomaly_stats()
                        want_gpu_auto_zero_d2h = bool(
                            temp == 0.0
                            and rep_pen == 1.0
                            and use_auto_logit_guard
                            and prod_auto is not None
                            and prod_auto.has_gpu_verifier()
                        )
                        if want_gpu_auto_zero_d2h:
                            fwd_state_kwargs["logits_stay_on_gpu"] = True
                        l55_probe = getattr(self, "_l55_prune_probe", None)
                        if l55_probe is not None:
                            fwd_state_kwargs["l55_early_prune_probe"] = l55_probe
                            fwd_state_kwargs["tree_token_ids"] = tree_res["token_ids"]
                            fwd_state_kwargs["tree_parent_idx"] = tree_res["parent_idx"]
                            fwd_state_kwargs["tree_draft_probs"] = tree_res.get("node_draft_probs")
                        if corr_v2_active:
                            self.runner._active_tail_probe_layer = corr_v2_start_layer
                            self.runner.set_tail_probe_capture_layer(corr_v2_start_layer)
                        try:
                            ver = (
                                self.runner.forward_step(
                                    [],
                                    self.avail_layers,
                                    aux_layer_ids=kOfficialDsparkAuxLayerIds,
                                    tree_plan=tree_res["plan"],
                                    neural_scout_collector=drift_tracker,
                                    **fwd_state_kwargs,
                                )
                                if drift_tracker is not None
                                else self.runner.forward_step(
                                    [],
                                    self.avail_layers,
                                    aux_layer_ids=kOfficialDsparkAuxLayerIds,
                                    tree_plan=tree_res["plan"],
                                    **fwd_state_kwargs,
                                )
                            )
                        finally:
                            if corr_v2_active:
                                self.runner.set_tail_probe_capture_layer(-1)
                                self.runner._active_tail_probe_layer = -1
                        if drift_tracker is not None:
                            drift_tracker.end_round()
                        l55_pm = ver.get("l55_prune_meta")
                        if isinstance(l55_pm, dict) and l55_pm.get("pruned"):
                            eff_tree_toks = l55_pm["compact_token_ids"]
                            eff_tree_parents = l55_pm["compact_parent_idx"]
                            eff_tree_probs = l55_pm["compact_draft_probs"]
                            raw_sm = tree_res.get("node_strict_mask")
                            eff_strict_mask = (
                                [raw_sm[i] for i in l55_pm["keep_indices"]] if raw_sm is not None else None
                            )
                            l55_keep_idx = l55_pm["keep_indices"]
                            l55_split_l = int(l55_pm["split_layer"])

                            def _commit_tree_winners(post_win: list[int], new_anc: int) -> None:
                                pre_win = [int(l55_keep_idx[w]) for w in post_win]
                                self.runner.commit_tree_path_split(
                                    l55_split_l, pre_win, post_win, new_anchor_token_id=new_anc
                                )
                        else:
                            eff_tree_toks = tree_res["token_ids"]
                            eff_tree_parents = tree_res["parent_idx"]
                            eff_tree_probs = tree_res.get("node_draft_probs")
                            eff_strict_mask = tree_res.get("node_strict_mask")

                            def _commit_tree_winners(post_win: list[int], new_anc: int) -> None:
                                self.runner.commit_tree_path(post_win, new_anchor_token_id=new_anc)

                        used_gpu_zero_d2h = bool(
                            want_gpu_auto_zero_d2h and ("d_logits_ptr" in ver) and int(ver["d_logits_ptr"]) != 0
                        )
                        if not used_gpu_zero_d2h:
                            ver_logits = apply_tree_repetition_penalty(
                                ver["logits"],
                                eff_tree_toks,
                                eff_tree_parents,
                                gen_ids,
                                rep_pen,
                            )
                        else:
                            ver_logits = np.empty((0, 0), dtype=np.float32)
                        if temp > 0.0:
                            if use_auto_logit_guard:
                                ver_logits, _ = prod_auto.mask_tree_logits(
                                    ver_logits,
                                    eff_tree_toks,
                                    eff_tree_parents,
                                    generated_prefix_tokens=gen_ids,
                                    user_turn_tokens=user_turn_tokens,
                                )
                            elif utf8_dfa is not None:
                                base_utf8_st = utf8_dfa.compute_sequence_state(gen_ids)
                                ver_logits = utf8_dfa.mask_tree_logits_2d(
                                    ver_logits,
                                    eff_tree_toks,
                                    eff_tree_parents,
                                    base_state=base_utf8_st,
                                )
                            winner_nodes, bonus_tok = verify_tree_specinfer_stochastic(
                                eff_tree_toks,
                                eff_tree_parents,
                                eff_tree_probs,
                                ver_logits,
                                temperature=temp,
                                rng=rng,
                            )
                        else:
                            is_prompt_lookup_draft = tree_res.get("source") in (
                                "prompt_lookup",
                                "sam_direct",
                                "automaton_sam_direct",
                                "automaton_pure",
                            )
                            eff_cw_margin = (
                                0.0 if (is_prompt_lookup_draft or force_strict_next_round) else self.crossword_margin
                            )
                            eff_cw_min_prob_ratio = (
                                0.0
                                if (is_prompt_lookup_draft or force_strict_next_round)
                                else self.crossword_min_prob_ratio
                            )
                            force_strict_next_round = False
                            round_anomaly_triggered = False
                            if anomaly_guard_on and hasattr(self.runner.moe, "get_anomaly_stats"):
                                anom_st = self.runner.moe.get_anomaly_stats()
                                if int(anom_st.get("spike_rows", 0)) > 0 or int(anom_st.get("collapse_rows", 0)) > 0:
                                    round_anomaly_triggered = True
                                    req_anomaly_triggers += 1
                                    eff_cw_margin = 0.0
                                    eff_cw_min_prob_ratio = 0.0
                                    force_strict_next_round = True
                            verify_meta: dict[str, Any] = {}
                            if use_auto_logit_guard:
                                raw_code_m = float(getattr(self, "crossword_code_margin", -1.0))
                                eff_code_margin = (
                                    eff_cw_margin if raw_code_m < 0.0 else (0.0 if is_prompt_lookup_draft else raw_code_m)
                                )
                                eff_code_prob = eff_cw_min_prob_ratio if eff_code_margin > 0.0 else 0.0
                                if used_gpu_zero_d2h:
                                    d_rows, d_vocab = ver["d_logits_shape"]
                                    winner_nodes, bonus_tok, verify_meta = prod_auto.guard_and_verify_tree_gpu(
                                        int(ver["d_logits_ptr"]),
                                        int(ver["d_logits_stream"]),
                                        int(d_rows),
                                        int(d_vocab),
                                        eff_tree_toks,
                                        eff_tree_parents,
                                        node_strict_mask=eff_strict_mask,
                                        generated_prefix_tokens=gen_ids,
                                        user_turn_tokens=user_turn_tokens,
                                        eog_token_ids=crossword_protect_ids | eog_stop_ids,
                                        prose_margin=eff_cw_margin,
                                        prose_min_prob_ratio=eff_cw_min_prob_ratio,
                                        code_margin=eff_code_margin,
                                        code_min_prob_ratio=eff_code_prob,
                                        protect_first_n_gen_tokens=int(getattr(self, "crossword_protect_first_n_gen", 0)),
                                        protect_digits_and_units=self.crossword_protect_digits,
                                    )
                                else:
                                    winner_nodes, bonus_tok, verify_meta = prod_auto.guard_and_verify_tree(
                                        ver_logits,
                                        eff_tree_toks,
                                        eff_tree_parents,
                                        node_strict_mask=eff_strict_mask,
                                        generated_prefix_tokens=gen_ids,
                                        user_turn_tokens=user_turn_tokens,
                                        eog_token_ids=crossword_protect_ids | eog_stop_ids,
                                        prose_margin=eff_cw_margin,
                                        prose_min_prob_ratio=eff_cw_min_prob_ratio,
                                        code_margin=eff_code_margin,
                                        code_min_prob_ratio=eff_code_prob,
                                        protect_first_n_gen_tokens=int(getattr(self, "crossword_protect_first_n_gen", 0)),
                                        protect_digits_and_units=self.crossword_protect_digits,
                                        in_place=True,
                                    )
                            else:
                                if utf8_dfa is not None:
                                    base_utf8_st = utf8_dfa.compute_sequence_state(gen_ids)
                                    ver_logits = utf8_dfa.mask_tree_logits_2d(
                                        ver_logits,
                                        eff_tree_toks,
                                        eff_tree_parents,
                                        base_state=base_utf8_st,
                                    )
                                winner_nodes, bonus_tok = verify_tree_greedy(
                                    eff_tree_toks,
                                    eff_tree_parents,
                                    ver_logits,
                                    crossword_margin=eff_cw_margin,
                                    crossword_min_prob_ratio=eff_cw_min_prob_ratio,
                                    tok=self.tok,
                                    eog_ids=crossword_protect_ids | eog_stop_ids,
                                    protect_digits=self.crossword_protect_digits,
                                    node_strict_mask=eff_strict_mask,
                                    crossword_protect_first_n_gen=int(getattr(self, "crossword_protect_first_n_gen", 0)),
                                    gen_tokens_so_far=len(gen_ids),
                                )
                        # Tier 3 割り込み検査:
                        #   (1) 数字トークン (FACT_LOCK)
                        #   (2) Item 1: GPU オートマトン算出の Top-1/Top-2 マージン狭小 (漢字/専門用語の迷い検知)
                        #   (3) Item 9: GPU ニューロン異常スパイク/崩壊検知
                        # ================================================================
                        # パラメータゼロ・単一変調補正オートマトン v2 (PROBE -> ACCEPT / CORRECT)
                        #   - 浮動小数点の確率閾値 (p1 / margin / KL) を一切使わない。
                        #   - ドラフタ一致スキップ禁止: 全トークン (winner_nodes 全長 + bonus_tok) を照合する。
                        #   - STATE 1 (PROBE): L{start}..92 のみを Tier-0 遮断 + 非破壊読取専用で 1 回バッチ実行。
                        #   - STATE 2 (CORRECT): p1_toks[src] != t_q の位置のみ Pass-1 先読み + Full-SQ4 ビット厳密補正。
                        # ================================================================
                        corr_v2_handled = False
                        if corr_v2_active and len(winner_nodes) > 0:
                            tp0 = time.monotonic()
                            corr_mode = str(getattr(self, "corr_automaton_mode", "pm6_single"))
                            corr_theta = float(getattr(self, "corr_automaton_theta", 0.60))
                            if corr_mode == "am":
                                probe_cfgs = [(True, 0.0)]
                            elif corr_mode == "pm6_conj":
                                probe_cfgs = [(False, +corr_theta), (False, -corr_theta)]
                            else:
                                probe_cfgs = [(False, +corr_theta)]
                            probe_tok_lists: list[list[int]] = []
                            for p_t0, p_th in probe_cfgs:
                                p_lg = self.runner.forward_tail_probe_tier0_drop(
                                    corr_v2_start_layer,
                                    len(eff_tree_toks),
                                    int(eff_tree_toks[0]),
                                    tree_plan=tree_res["plan"],
                                    active_k_override=fwd_state_kwargs.get("active_k_override"),
                                    cache_bias_override=fwd_state_kwargs.get("cache_bias_override"),
                                    max_cold_override=fwd_state_kwargs.get("max_cold_override"),
                                    spec_branch_pool_cap_override=fwd_state_kwargs.get("spec_branch_pool_cap_override"),
                                    tier0_drop=p_t0,
                                    phase_theta_rad=p_th,
                                    sub_ff=corr_v2_sub_ff,
                                )
                                if rep_pen != 1.0:
                                    p_lg = apply_tree_repetition_penalty(
                                        p_lg, eff_tree_toks, eff_tree_parents, gen_ids, rep_pen
                                    )
                                if use_auto_logit_guard and prod_auto is not None:
                                    p_lg, _ = prod_auto.mask_tree_logits(
                                        p_lg,
                                        eff_tree_toks,
                                        eff_tree_parents,
                                        generated_prefix_tokens=gen_ids,
                                        user_turn_tokens=user_turn_tokens,
                                    )
                                elif utf8_dfa is not None:
                                    base_utf8_st_p = utf8_dfa.compute_sequence_state(gen_ids)
                                    p_lg = utf8_dfa.mask_tree_logits_2d(
                                        p_lg, eff_tree_toks, eff_tree_parents, base_state=base_utf8_st_p
                                    )
                                probe_tok_lists.append([int(x) for x in np.argmax(p_lg, axis=1).tolist()])
                            req_corr_v2_probe_ms += (time.monotonic() - tp0) * 1000.0

                            # Pass-1 の厳密 argmax 予測列と変調 argmax を全トークン照合する (スキップ禁止):
                            #   - temperature > 0.0 時は確率サンプルではなく必ず `argmax(ver_logits[src_node])` と
                            #     `argmax(probe_logits[src_node])` を比較し、チャット時の誤トリガ・反復ループを根絶する。
                            if temp > 0.0 and ver_logits.shape[0] > 0:
                                pred_seq_v2 = [int(np.argmax(ver_logits[int(w)])) for w in winner_nodes]
                            else:
                                pred_seq_v2 = [int(eff_tree_toks[w]) for w in winner_nodes[1:]] + [int(bonus_tok)]
                            corr_first_j: int | None = None
                            corr_orig_tq = -1
                            corr_src_node = 0
                            for p_idx, t_q in enumerate(pred_seq_v2):
                                if len(gen_ids) + 1 + p_idx >= max_new:
                                    break
                                src_node = int(winner_nodes[p_idx])
                                req_corr_v2_checked += 1
                                if any(pt[src_node] != int(t_q) for pt in probe_tok_lists):
                                    corr_first_j = p_idx + 1  # 1..len(winner_nodes)
                                    corr_orig_tq = int(t_q)
                                    corr_src_node = src_node
                                    break

                            if corr_first_j is not None:
                                if cancel_event is not None and cancel_event.is_set():
                                    finish_reason = "stop"
                                    break
                                req_corr_v2_triggered += 1
                                if corr_v2_want_full_prefetch:
                                    self.runner.prefetch_full_sq4_token(corr_src_node)
                                pass1_k_hint = fwd_state_kwargs.get("active_k_override")
                                if corr_first_j == 1:
                                    prev_anc = int(committed_ids[-1]) if committed_ids else -1
                                    self.runner.rollback(n_ctx, new_anchor_token_id=prev_anc)
                                    ex_next, ex_argmax, ex_raw, ex_aux = _run_exact_full_sq4_single_token(
                                        anchor_tok, gen_ids, pass1_k_hint=pass1_k_hint
                                    )
                                    if ex_argmax != corr_orig_tq:
                                        req_corr_v2_flipped += 1
                                        if corr_v2_hysteresis_cfg > 0:
                                            corr_v2_hyst_rem = corr_v2_hysteresis_cfg
                                    committed = [int(anchor_tok)]
                                    n_commit = 1
                                    self.drafter.inject_target_aux_hidden(ex_aux, pos_start=n_ctx)
                                    bonus_tok = ex_next
                                    last_raw_logits = ex_raw
                                else:
                                    safe_win = winner_nodes[: corr_first_j - 1]
                                    safe_committed = [int(eff_tree_toks[w]) for w in safe_win]
                                    reverify_tok = int(eff_tree_toks[winner_nodes[corr_first_j - 1]])
                                    safe_aux = np.stack(
                                        [self.runner.copy_aux_hidden_host(int(w)) for w in safe_win], axis=0
                                    )
                                    _commit_tree_winners(safe_win, safe_committed[-1])
                                    self.drafter.inject_target_aux_hidden(safe_aux, pos_start=n_ctx)
                                    ex_next, ex_argmax, ex_raw, ex_aux = _run_exact_full_sq4_single_token(
                                        reverify_tok, gen_ids + safe_committed, pass1_k_hint=pass1_k_hint
                                    )
                                    if ex_argmax != corr_orig_tq:
                                        req_corr_v2_flipped += 1
                                        if corr_v2_hysteresis_cfg > 0:
                                            corr_v2_hyst_rem = corr_v2_hysteresis_cfg
                                    self.drafter.inject_target_aux_hidden(
                                        ex_aux, pos_start=n_ctx + len(safe_committed)
                                    )
                                    committed = safe_committed + [reverify_tok]
                                    n_commit = len(committed)
                                    bonus_tok = ex_next
                                    last_raw_logits = ex_raw
                                in_tier3_num_mode = False
                                corr_v2_handled = True

                        tier3_first_j: int | None = None
                        if (not corr_v2_handled) and tier3_enabled and (not in_code_syntax_pre) and req_tier3_steps < tier3_max_steps:
                            pred_seq = [int(eff_tree_toks[w]) for w in winner_nodes[1:]] + [int(bonus_tok)]
                            node_margins = verify_meta.get("node_top1_margin") if isinstance(verify_meta, dict) else None
                            for p_idx, p_tok in enumerate(pred_seq):
                                if p_tok in eog_stop_ids or (len(gen_ids) + 1 + p_idx >= max_new):
                                    break
                                if _tok_has_digit(p_tok):
                                    tier3_first_j = p_idx + 1  # 1..len(winner_nodes)
                                    break
                                if tier3_margin_thresh > 0.0 and node_margins is not None:
                                    src_node = int(winner_nodes[p_idx])
                                    if (
                                        0 <= src_node < len(node_margins)
                                        and float(node_margins[src_node]) < tier3_margin_thresh
                                        and _tok_is_content_for_margin(p_tok)
                                    ):
                                        tier3_first_j = p_idx + 1
                                        req_tier3_margin_triggers += 1
                                        break
                                if round_anomaly_triggered and p_idx == 0 and _tok_is_content_for_margin(p_tok):
                                    tier3_first_j = 1
                                    break
                        if corr_v2_handled:
                            pass
                        elif tier3_first_j is not None:
                            if tier3_first_j == 1:
                                prev_anc = int(committed_ids[-1]) if committed_ids else -1
                                self.runner.rollback(n_ctx, new_anchor_token_id=prev_anc)
                                t3_next, t3_raw, t3_aux = _run_tier3_single_token(anchor_tok, gen_ids)
                                committed = [int(anchor_tok)]
                                n_commit = 1
                                self.drafter.inject_target_aux_hidden(t3_aux, pos_start=n_ctx)
                                bonus_tok = t3_next
                                last_raw_logits = t3_raw
                            else:
                                safe_win = winner_nodes[: tier3_first_j - 1]
                                safe_committed = [int(eff_tree_toks[w]) for w in safe_win]
                                reverify_tok = int(eff_tree_toks[winner_nodes[tier3_first_j - 1]])
                                _commit_tree_winners(safe_win, safe_committed[-1])
                                safe_aux = np.stack(
                                    [self.runner.copy_aux_hidden_host(j) for j in range(len(safe_committed))], axis=0
                                )
                                self.drafter.inject_target_aux_hidden(safe_aux, pos_start=n_ctx)
                                t3_next, t3_raw, t3_aux = _run_tier3_single_token(
                                    reverify_tok, gen_ids + safe_committed
                                )
                                self.drafter.inject_target_aux_hidden(t3_aux, pos_start=n_ctx + len(safe_committed))
                                committed = safe_committed + [reverify_tok]
                                n_commit = len(committed)
                                bonus_tok = t3_next
                                last_raw_logits = t3_raw
                            in_tier3_num_mode = _tok_has_digit(bonus_tok) or (
                                _tok_has_digit(committed[-1]) and _tok_is_num_punct(bonus_tok)
                            )
                        else:
                            committed = [int(eff_tree_toks[w]) for w in winner_nodes]
                            n_commit = len(committed)
                            if n_commit == 0:
                                raise RuntimeError(
                                    f"Empty winner_nodes from verifier: used_gpu_zero_d2h={used_gpu_zero_d2h} "
                                    f"use_auto_logit_guard={use_auto_logit_guard} d_logits_shape={ver.get('d_logits_shape')} "
                                    f"n_tree={len(eff_tree_toks)} bonus_tok={bonus_tok} verify_meta={verify_meta}"
                                )
                            # Async Overlap: read d_aux_hidden[winner_nodes] BEFORE commit_tree_path
                            # so 69L KDA + 24L DSA commit runs asynchronously on Spine GPUs (4,7)
                            # in parallel with DFlash2 inject+draft on GPU 5! (Bitwise identical!)
                            if l55_probe is None:
                                acc_aux = np.stack([self.runner.copy_aux_hidden_host(int(w)) for w in winner_nodes], axis=0)
                                _commit_tree_winners(winner_nodes, committed[-1])
                            else:
                                _commit_tree_winners(winner_nodes, committed[-1])
                                acc_aux = np.stack([self.runner.copy_aux_hidden_host(j) for j in range(n_commit)], axis=0)
                            self.drafter.inject_target_aux_hidden(acc_aux, pos_start=n_ctx)
                            if used_gpu_zero_d2h:
                                _, d_vocab = ver["d_logits_shape"]
                                last_raw_logits = self.runner.dspark_fast.copy_y_row_host(
                                    int(winner_nodes[-1]), int(d_vocab)
                                )
                            else:
                                last_raw_logits = np.array(ver["logits"][winner_nodes[-1]], dtype=np.float32, copy=True)
                            in_tier3_num_mode = False
                    else:
                        draft_res = self.drafter.draft_block(
                            anchor_tok,
                            pos0=n_ctx,
                            global_reader=self.runner._global_reader,
                            p_min=self.p_min,
                        )
                        max_draft = max(0, min(len(draft_res["draft_tokens"]), remaining_ctx - 1))
                        draft_toks = [int(t) for t in draft_res["draft_tokens"][:max_draft]]
                        verify_blk = [anchor_tok] + draft_toks
                        if drift_tracker is not None:
                            drift_tracker.begin_round()
                        ver = (
                            self.runner.forward_step(
                                verify_blk,
                                self.avail_layers,
                                save_snapshot=True,
                                compute_logits_all_tokens=True,
                                aux_layer_ids=kOfficialDsparkAuxLayerIds,
                                neural_scout_collector=drift_tracker,
                            )
                            if drift_tracker is not None
                            else self.runner.forward_step(
                                verify_blk,
                                self.avail_layers,
                                save_snapshot=True,
                                compute_logits_all_tokens=True,
                                aux_layer_ids=kOfficialDsparkAuxLayerIds,
                            )
                        )
                        if drift_tracker is not None:
                            drift_tracker.end_round()
                        chain_parents = [-1] + list(range(len(draft_toks)))
                        ver_logits = apply_tree_repetition_penalty(
                            ver["logits"],
                            verify_blk,
                            chain_parents,
                            gen_ids,
                            rep_pen,
                        )
                        winner_nodes, bonus_tok = verify_tree_greedy(
                            verify_blk,
                            chain_parents,
                            ver_logits,
                            crossword_margin=self.crossword_margin,
                            crossword_min_prob_ratio=self.crossword_min_prob_ratio,
                            tok=self.tok,
                            eog_ids=crossword_protect_ids,
                            protect_digits=self.crossword_protect_digits,
                        )
                        n_commit = len(winner_nodes)
                        committed = verify_blk[:n_commit]
                        acc_aux = np.stack([self.runner.copy_aux_hidden_host(j) for j in range(n_commit)], axis=0)
                        self.runner.rollback(n_ctx + n_commit, new_anchor_token_id=committed[-1])
                        self.drafter.inject_target_aux_hidden(acc_aux, pos_start=n_ctx)
                        last_raw_logits = np.array(ver["logits"][n_commit - 1], dtype=np.float32, copy=True)

                    # runner と drafter の双方へ厳密コミット完了した位置でのみ committed_ids / n_ctx を同期前進
                    committed_ids.extend(committed)
                    n_ctx += n_commit
                    anchor_tok = int(bonus_tok)

                    cur_lru = self.runner.moe.get_lru_summary()
                    round_lru = compute_round_moe_lru_delta(prev_lru, cur_lru)
                    prev_lru = cur_lru
                    if round_lru.get("enabled", False):
                        last_round_lru_pct = float(round_lru.get("sq2_hit_pct", last_round_lru_pct))

                    # 確定済みトークン列を 1 件ずつ EOG / 構造タグ / stop / max_tokens 境界検査しながら安全デコード
                    round_content_parts: list[str] = []
                    round_reasoning_parts: list[str] = []
                    round_emitted_tids: list[int] = []
                    for tid in committed:
                        if tid in eog_stop_ids:
                            finish_reason = "stop"
                            break
                        gen_ids.append(tid)
                        round_emitted_tids.append(int(tid))
                        r_piece, c_piece, hit_stop = _push_decoded(tid)
                        if r_piece:
                            round_reasoning_parts.append(r_piece)
                        if c_piece:
                            round_content_parts.append(c_piece)
                        if hit_stop:
                            finish_reason = "stop"
                            break
                        if len(gen_ids) >= max_new:
                            finish_reason = "length"
                            break

                    # Target 検証済みの次トークン `bonus_tok` が既に EOG なら余分な 1 ラウンドを回さず即終了
                    if finish_reason is None and anchor_tok in eog_stop_ids:
                        finish_reason = "stop"
                    elif finish_reason is None and (
                        think_parser is not None
                        and think_parser.state == "response"
                        and anchor_tok == kKimiCloseTagTokenId
                    ):
                        finish_reason = "stop"
                    elif finish_reason is None and len(gen_ids) + 1 == max_new:
                        gen_ids.append(anchor_tok)
                        round_emitted_tids.append(int(anchor_tok))
                        r_piece, c_piece, hit_stop = _push_decoded(anchor_tok)
                        if r_piece:
                            round_reasoning_parts.append(r_piece)
                        if c_piece:
                            round_content_parts.append(c_piece)
                        finish_reason = "stop" if hit_stop else "length"
                    elif finish_reason is None and n_ctx >= self.max_ctx_len - 2:
                        finish_reason = "length"

                    round_content = "".join(round_content_parts)
                    round_reasoning = "".join(round_reasoning_parts)
                    if finish_reason is not None:
                        r_tail, c_tail = _flush_decoded()
                        metrics = _build_metrics(round_lru)
                        self._record_request_stats(len(gen_ids), metrics["elapsed_seconds"], last_round_lru_pct)
                        _finalize_clean_turn()
                        yield {
                            "delta": round_content + c_tail,
                            "reasoning_delta": round_reasoning + r_tail,
                            "finish_reason": finish_reason,
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": len(gen_ids),
                            "round_token_ids": round_emitted_tids,
                            "metrics": metrics,
                        }
                        return

                    if round_content or round_reasoning:
                        yield {
                            "delta": round_content,
                            "reasoning_delta": round_reasoning,
                            "finish_reason": None,
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": len(gen_ids),
                            "round_token_ids": round_emitted_tids,
                            "metrics": _build_metrics(round_lru),
                        }

                # ループが cancel または初回 EOG で抜けた場合の最終チャンク確定
                r_tail, c_tail = _flush_decoded()
                final_reason = finish_reason or "length"
                metrics = _build_metrics()
                self._record_request_stats(len(gen_ids), metrics["elapsed_seconds"], last_round_lru_pct)
                if cancel_event is None or not cancel_event.is_set():
                    _finalize_clean_turn()
                yield {
                    "delta": c_tail,
                    "reasoning_delta": r_tail,
                    "finish_reason": final_reason,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": len(gen_ids),
                    "round_token_ids": [],
                    "metrics": metrics,
                }
            finally:
                # 途中キャンセル・クライアント切断 (GeneratorExit)・例外発生時は必ずキャッシュ無効化
                if not completed_cleanly:
                    self._invalidate_prefix_cache()

    def _record_request_stats(self, completion_tokens: int, elapsed_s: float, lru_sq2_pct: float) -> None:
        self.total_requests += 1
        self.last_completion_tokens = int(completion_tokens)
        self.last_elapsed_seconds = float(elapsed_s)
        self.last_tok_per_s = float(completion_tokens) / max(float(elapsed_s), 1e-6)
        self.last_lru_sq2_hit_pct = float(lru_sq2_pct)


# ---- 1 ファイル完結・おたく向け＆開発者向けローカル Web チャット UI (既定画像ゼロ・任意 /avatar 対応) ----
kWebUiHtml = r"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Kimi 3.1 Pro Nozo Local Chat</title>
<style>
  :root {
    --bg: #0f111a;
    --panel: #171a26;
    --panel2: #1e2233;
    --border: #2c324a;
    --text: #e8ecf7;
    --muted: #93a0c2;
    --accent: #7c6cff;
    --accent2: #ff6cb5;
    --ok: #3ad29f;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Hiragino Sans", "Noto Sans JP", sans-serif;
    background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column;
  }
  header {
    background: var(--panel); border-bottom: 1px solid var(--border);
    padding: 10px 16px; display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
  }
  .brand { font-weight: 700; font-size: 15px; display: flex; align-items: center; gap: 9px; }
  .avatar-badge {
    width: 30px; height: 30px; border-radius: 50%; display: inline-flex; align-items: center; justify-content: center;
    background: linear-gradient(135deg, var(--accent), var(--accent2)); color: #fff; font-weight: 700; font-size: 14px;
    overflow: hidden; flex-shrink: 0; border: 1px solid var(--border);
  }
  .avatar-badge img { width: 100%; height: 100%; object-fit: cover; display: block; }
  .pill {
    font-size: 12px; padding: 3px 9px; border-radius: 999px;
    background: var(--panel2); border: 1px solid var(--border); color: var(--muted);
  }
  .pill strong { color: var(--ok); }
  .layout { flex: 1; display: grid; grid-template-columns: 310px 1fr; min-height: 0; }
  @media (max-width: 860px) { .layout { grid-template-columns: 1fr; } aside { max-height: 36vh; } }
  aside {
    background: var(--panel); border-right: 1px solid var(--border);
    padding: 14px; overflow-y: auto; display: flex; flex-direction: column; gap: 12px;
  }
  label { font-size: 12px; color: var(--muted); display: block; margin-bottom: 4px; font-weight: 600; }
  select, textarea, input[type="number"] {
    width: 100%; background: var(--panel2); color: var(--text);
    border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font-size: 13px;
  }
  textarea { resize: vertical; line-height: 1.5; font-family: inherit; }
  .row2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .chk { display: flex; align-items: center; gap: 8px; font-size: 13px; cursor: pointer; }
  .chk input { width: 16px; height: 16px; accent-color: var(--accent); }
  button {
    border: none; border-radius: 8px; padding: 9px 14px; font-size: 13px; font-weight: 600;
    cursor: pointer; transition: opacity 0.15s;
  }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  .btn-primary { background: linear-gradient(135deg, var(--accent), var(--accent2)); color: #fff; }
  .btn-ghost { background: var(--panel2); color: var(--text); border: 1px solid var(--border); }
  .btn-danger { background: #c93b5b; color: #fff; }
  main { display: flex; flex-direction: column; min-height: 0; }
  #chatLog { flex: 1; overflow-y: auto; padding: 18px 20px; display: flex; flex-direction: column; gap: 14px; }
  .msg { max-width: 860px; padding: 12px 15px; border-radius: 12px; line-height: 1.65; white-space: pre-wrap; word-break: break-word; font-size: 14px; }
  .msg.user { align-self: flex-end; background: #262c47; border: 1px solid #3a4470; }
  .msg.assistant { align-self: flex-start; background: var(--panel); border: 1px solid var(--border); width: 100%; }
  .msg .role-row { display: flex; align-items: center; gap: 8px; margin-bottom: 6px; }
  .msg .role { font-size: 11px; color: var(--muted); font-weight: 700; letter-spacing: 0.04em; }
  .msg .meta { font-size: 11px; color: var(--muted); margin-top: 8px; padding-top: 6px; border-top: 1px dashed var(--border); }
  .think-box { background: #121520; border-left: 3px solid var(--accent); padding: 8px 10px; margin-bottom: 8px; color: var(--muted); font-size: 12.5px; border-radius: 4px; display: none; }
  .chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
  .chip {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 999px; padding: 7px 13px; font-size: 13px; font-weight: 600;
    cursor: pointer; transition: border-color 0.15s, background 0.15s, transform 0.1s;
  }
  .chip:hover:not(:disabled) { border-color: var(--accent); background: #262b42; transform: translateY(-1px); }
  .chip.active { border-color: var(--ok); background: #1c2e2b; color: var(--ok); }
  .chip-shuffle {
    background: transparent; color: var(--muted); border: 1px dashed var(--border);
    border-radius: 999px; padding: 6px 11px; font-size: 12px; font-weight: 500;
  }
  .chip-shuffle:hover:not(:disabled) { color: var(--text); border-color: var(--muted); }
  .preload-pill { display: none; border-color: var(--accent); color: var(--text); }
  .preload-pill.done { border-color: var(--ok); }
  .composer {
    border-top: 1px solid var(--border); background: var(--panel);
    padding: 12px 16px; display: flex; gap: 10px; align-items: flex-end;
  }
  #userInput { flex: 1; min-height: 54px; max-height: 180px; }
  .stats-bar { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span class="avatar-badge" id="headerAvatar">K</span>
    <span>Kimi 3.1 Pro Nozo</span>
    <span class="pill" id="healthBadge">接続確認中...</span>
    <span class="pill preload-pill" id="preloadStatusPill"></span>
  </div>
  <div class="stats-bar">
    <span class="pill">速度: <strong id="statTps">-</strong> tok/s</span>
    <span class="pill">LRU SQ2: <strong id="statLru">-</strong>%</span>
    <span class="pill">τ: <strong id="statTau">-</strong></span>
    <span class="pill">経過: <strong id="statSec">-</strong>s</span>
  </div>
</header>
<div class="layout">
  <aside>
    <div>
      <label for="presetSelect">人格プリセット</label>
      <select id="presetSelect">
        <option value="default" selected>通常アシスタント（簡潔・高速）</option>
        <option value="otaku">おたく向け元気系AIアシスタント（編集可）</option>
        <option value="coding">コーディング＆エージェント (OpenClaw向け)</option>
      </select>
    </div>
    <div>
      <label for="systemPrompt">システムプロンプト（自由編集OK）</label>
      <textarea id="systemPrompt" rows="8"></textarea>
    </div>
    <label class="chk">
      <input type="checkbox" id="enableThinking" />
      <span>enable_thinking（思考過程 reasoning_content を有効化）</span>
    </label>
    <label class="chk">
      <input type="checkbox" id="enableTypingPreload" checked />
      <span>入力中先読み (Typing Preload)</span>
    </label>
    <div class="row2">
      <div>
        <label for="maxTokens">max_tokens</label>
        <input type="number" id="maxTokens" value="512" min="16" max="4096" step="32" />
      </div>
      <div>
        <label for="temperature">temperature</label>
        <input type="number" id="temperature" value="0.0" min="0.0" max="2.0" step="0.1" />
      </div>
    </div>
    <div>
      <label for="repPenalty">repetition_penalty (1.0=無効)</label>
      <input type="number" id="repPenalty" value="1.05" min="1.0" max="1.5" step="0.01" />
    </div>
    <button class="btn-ghost" id="clearBtn" type="button">会話をリセット</button>
    <div style="font-size:11px;color:var(--muted);line-height:1.5;">
      OpenAI 互換 API:<br />
      <code>POST /v1/chat/completions</code><br />
      <code>POST /v1/nozo/preload</code><br />
      <code>GET /v1/models</code> / <code>GET /health</code>
    </div>
  </aside>
  <main>
    <div id="chatLog"></div>
    <div class="composer">
      <textarea id="userInput" placeholder="メッセージを入力（Enter で送信 / Shift+Enter で改行）"></textarea>
      <button class="btn-primary" id="sendBtn" type="button">送信</button>
      <button class="btn-danger" id="stopBtn" type="button" style="display:none;">停止</button>
    </div>
  </main>
</div>
<script>
const PRESETS = {
  default: "正確かつ簡潔に日本語で回答してください。",
  otaku: "あなたは明るく親しみやすいオタク気質のAI相棒です。正確な事実と簡潔な元気系の日本語（「〜だよ！」「〜だね！」など）でテンポよく答えてください。",
  coding: "You are a senior systems & software engineering agent. Be concise, accurate, and code-first."
};

const AGENT_TOPIC_POOL = [
  {
    id: "coding",
    label: "💻 コーディング・デバッグ",
    followup: "了解！コーディングやデバッグだね。言語やエラー内容、作りたいものを教えて！",
    placeholder: "例: Python の非同期処理やバグの原因を一緒に調べたい...",
    seed: "Python C++ CUDA TypeScript のアルゴリズム実装、バグ修正、型エラー、非同期処理、ユニットテスト設計について詳しく解説・コード作成してください。"
  },
  {
    id: "quantum_science",
    label: "🔬 科学・量子・物理",
    followup: "了解！科学や物理・量子の話だね。気になる現象や原理を教えて！",
    placeholder: "例: 量子もつれや熱力学の仕組みをわかりやすく教えて...",
    seed: "物理学、量子力学、熱力学、分子生物学、化学反応のメカニズムと実験的根拠を数式と直感の両面から正確に解説してください。"
  },
  {
    id: "math",
    label: "📐 数学・確率・証明",
    followup: "了解！数学や確率・証明だね。解きたい問題や定理を貼ってね！",
    placeholder: "例: 線形代数の固有値分解やベイズ統計をステップごとに解説して...",
    seed: "線形代数、微積分、確率統計、ベイズ推定、整数論、グラフ理論の定理証明と具体例を厳密かつ分かりやすく解説してください。"
  },
  {
    id: "history",
    label: "🏛️ 歴史・世界史・日本史",
    followup: "了解！歴史の話だね。どの時代や人物・出来事が気になってる？",
    placeholder: "例: 戦国時代の物流やルネサンスの背景を教えて...",
    seed: "日本史、世界史、古代文明、中世・近世の政治経済、産業革命、科学史の背景と因果関係を史実に基づいて解説してください。"
  },
  {
    id: "writing",
    label: "📝 ドキュメント作成・要約",
    followup: "了解！ドキュメント作成や要約だね。素材テキストや目的を教えて！",
    placeholder: "例: 技術設計書を箇条書きで要約・推敲してほしい...",
    seed: "技術仕様書、ビジネス文書、論文要約、構成案作成、日本語の文章推敲、論理的で読みやすいドキュメント設計を行ってください。"
  },
  {
    id: "ai_gpu",
    label: "⚡ AI・GPU・LLM アーキテクチャ",
    followup: "了解！AI や GPU アーキテクチャの話だね。どの仕組みを深掘りする？",
    placeholder: "例: MoE ルーティングや Tensor Core・KV キャッシュ最適化について教えて...",
    seed: "大規模言語モデル LLM、Transformer、Mixture of Experts (MoE)、KV キャッシュ量子化、CUDA Tensor Core WMMA、投機的デコードの仕組みを詳しく解説してください。"
  },
  {
    id: "astronomy",
    label: "🌌 宇宙・天文学",
    followup: "了解！宇宙や天文学だね。ブラックホールでも系外惑星でも何でも聞いて！",
    placeholder: "例: ブラックホールの事象の地平面や重力波の観測方法を教えて...",
    seed: "宇宙論、恒星進化、ブラックホール、系外惑星、重力波天文学、ジェイムズ・ウェッブ宇宙望遠鏡の観測成果を科学的に解説してください。"
  },
  {
    id: "daily_cooking",
    label: "🍳 料理・暮らしの知恵",
    followup: "了解！料理や暮らしのアイデアだね。食材や気になっていることを教えて！",
    placeholder: "例: 鶏むね肉をしっとり仕上げるコツや時短レシピを教えて...",
    seed: "家庭料理のレシピ、調理科学（メイラード反応・低温調理）、栄養バランス、掃除や整理術など毎日の暮らしに役立つ実践的なコツを教えてください。"
  },
  {
    id: "anime_creative",
    label: "🎨 創作・アニメ・ゲーム談義",
    followup: "了解！創作やアニメ・ゲームの話だね！世界観づくりでも雑談でも気軽に投げてね！",
    placeholder: "例: SF 世界の設定アイデアや面白いストーリー構成を一緒に考えたい...",
    seed: "アニメ、ゲームデザイン、小説のプロット構成、キャラクター設定、SF・ファンタジーの世界観構築や創作アイデアを楽しく具体的に提案してください。"
  },
  {
    id: "english_lang",
    label: "🌐 英語・翻訳・語学",
    followup: "了解！英語や翻訳・語学だね。訳したい文やニュアンスの違いを教えて！",
    placeholder: "例: 自然な英語のビジネスメール表現やニュアンスの違いを教えて...",
    seed: "英語と日本語の自然な翻訳、技術英語の表現、文法ニュアンスの比較、論文やメールで使える洗練された言い回しを例文付きで解説してください。"
  },
  {
    id: "infra_linux",
    label: "🐧 Linux・ネットワーク・インフラ",
    followup: "了解！Linux やネットワーク・インフラだね。構成やエラー状況を教えて！",
    placeholder: "例: systemd サービス設計や TCP ボトルネック調査のコマンドを教えて...",
    seed: "Linux カーネル、systemd、Docker、SSH、TCP/IP ネットワーク、PCIe / NVMe I/O チューニング、パフォーマンスプロファイリングの実践コマンドを解説してください。"
  },
  {
    id: "economics",
    label: "📊 経済・金融・データ分析",
    followup: "了解！経済や金融・データ分析だね。知りたい指標やトピックを教えて！",
    placeholder: "例: 金利と為替の関係や時系列データの分析手法をわかりやすく教えて...",
    seed: "マクロ経済学、金融市場、金利・インフレ・為替の仕組み、財務指標の読み方、統計的データ分析と可視化の基本をわかりやすく解説してください。"
  }
];
const kGreetingChipCount = 3;
const kTypingPreloadDebounceMs = 400;
const kTypingPreloadMinChars = 8;

const presetSelect = document.getElementById("presetSelect");
const systemPromptEl = document.getElementById("systemPrompt");
const enableThinkingEl = document.getElementById("enableThinking");
const enableTypingPreloadEl = document.getElementById("enableTypingPreload");
const maxTokensEl = document.getElementById("maxTokens");
const temperatureEl = document.getElementById("temperature");
const repPenaltyEl = document.getElementById("repPenalty");
const chatLogEl = document.getElementById("chatLog");
const userInputEl = document.getElementById("userInput");
const sendBtn = document.getElementById("sendBtn");
const stopBtn = document.getElementById("stopBtn");
const clearBtn = document.getElementById("clearBtn");
const healthBadge = document.getElementById("healthBadge");
const preloadStatusPill = document.getElementById("preloadStatusPill");
const headerAvatar = document.getElementById("headerAvatar");
const statTps = document.getElementById("statTps");
const statLru = document.getElementById("statLru");
const statTau = document.getElementById("statTau");
const statSec = document.getElementById("statSec");

let history = [];
let activeController = null;
let preloadController = null;
let typingPreloadController = null;
let typingPreloadTimer = null;
let lastTypingPreloadText = "";
let preloadReqSeq = 0;
let lastPreloadReady = false;
let hasCustomAvatar = false;

systemPromptEl.value = PRESETS[presetSelect.value];
presetSelect.addEventListener("change", () => {
  systemPromptEl.value = PRESETS[presetSelect.value] || PRESETS.default;
});

function populateAvatarBadge(badgeEl) {
  badgeEl.innerHTML = "";
  if (hasCustomAvatar) {
    const img = document.createElement("img");
    img.src = "/avatar";
    img.alt = "AI";
    badgeEl.appendChild(img);
  } else {
    badgeEl.textContent = "K";
  }
}

async function refreshHealth() {
  try {
    const res = await fetch("/health");
    const data = await res.json();
    hasCustomAvatar = Boolean(data.has_avatar);
    populateAvatarBadge(headerAvatar);
    const cap = data.moe_lru ? data.moe_lru.sq2_total_cap_experts : 0;
    const cumLru = data.moe_lru ? data.moe_lru.cum_sq2_hit_pct : 0;
    healthBadge.innerHTML = `<strong>${data.status.toUpperCase()}</strong> | ${data.model} | LRU ${cap} exp (${cumLru.toFixed(1)}%)`;
  } catch (err) {
    healthBadge.textContent = "オフライン";
  }
}
refreshHealth();

function appendBubble(role, text) {
  const wrap = document.createElement("div");
  wrap.className = "msg " + role;
  const roleRow = document.createElement("div");
  roleRow.className = "role-row";
  if (role === "assistant") {
    const av = document.createElement("span");
    av.className = "avatar-badge";
    av.style.width = "22px";
    av.style.height = "22px";
    av.style.fontSize = "11px";
    populateAvatarBadge(av);
    roleRow.appendChild(av);
  }
  const rEl = document.createElement("div");
  rEl.className = "role";
  rEl.textContent = role === "user" ? "USER" : "KIMI 3.1 PRO NOZO";
  roleRow.appendChild(rEl);

  const thinkEl = document.createElement("div");
  thinkEl.className = "think-box";
  const bodyEl = document.createElement("div");
  bodyEl.textContent = text;
  const metaEl = document.createElement("div");
  metaEl.className = "meta";
  metaEl.style.display = "none";

  wrap.appendChild(roleRow);
  if (role === "assistant") wrap.appendChild(thinkEl);
  wrap.appendChild(bodyEl);
  wrap.appendChild(metaEl);
  chatLogEl.appendChild(wrap);
  chatLogEl.scrollTop = chatLogEl.scrollHeight;
  return { wrap, thinkEl, bodyEl, metaEl };
}

function sampleRandomTopics(count, excludeIds) {
  const excl = new Set(excludeIds || []);
  let pool = AGENT_TOPIC_POOL.filter((t) => !excl.has(t.id));
  if (pool.length < count) pool = AGENT_TOPIC_POOL.slice();
  const copy = pool.slice();
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    const tmp = copy[i];
    copy[i] = copy[j];
    copy[j] = tmp;
  }
  return copy.slice(0, count);
}

async function triggerTopicPreload(topicHint) {
  if (!topicHint || activeController) return;
  if (preloadController) preloadController.abort();
  const ctrl = new AbortController();
  preloadController = ctrl;
  const seq = ++preloadReqSeq;
  lastPreloadReady = false;

  preloadStatusPill.style.display = "inline-block";
  preloadStatusPill.classList.remove("done");
  preloadStatusPill.textContent = "🧠 知識を先読み中...";
  try {
    const res = await fetch("/v1/nozo/preload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: ctrl.signal,
      body: JSON.stringify({ topic_hint: topicHint })
    });
    if (!res.ok) throw new Error("HTTP " + res.status);
    const data = await res.json();
    if (seq !== preloadReqSeq) return;
    lastPreloadReady = true;
    const totalSec = (Number(data.scout_seconds || 0) + Number(data.preload_seconds || 0)).toFixed(2);
    const nPre = Number(data.preloaded_experts || 0);
    const cov = Number(data.hot_coverage_before_pct || 0).toFixed(1);
    preloadStatusPill.classList.add("done");
    preloadStatusPill.textContent = nPre > 0
      ? `✅ 先読み完了 (${nPre} experts / ${totalSec}s)`
      : `✅ 知識常駐済み (${cov}% / ${totalSec}s)`;
    refreshHealth();
  } catch (err) {
    if (err.name === "AbortError" || seq !== preloadReqSeq) return;
    preloadStatusPill.classList.remove("done");
    preloadStatusPill.textContent = "先読みスキップ";
  } finally {
    if (preloadController === ctrl) preloadController = null;
  }
}

let currentGreetingTopicIds = [];
function renderAgentGreeting() {
  chatLogEl.innerHTML = "";
  const chosen = sampleRandomTopics(kGreetingChipCount, currentGreetingTopicIds);
  currentGreetingTopicIds = chosen.map((t) => t.id);

  const greeting = appendBubble("assistant", "いまなにがしりたい？");
  const chipsRow = document.createElement("div");
  chipsRow.className = "chips";

  chosen.forEach((topic) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chip";
    btn.textContent = topic.label;
    btn.addEventListener("click", () => {
      chipsRow.querySelectorAll(".chip").forEach((el) => el.classList.remove("active"));
      btn.classList.add("active");
      appendBubble("assistant", topic.followup);
      userInputEl.placeholder = topic.placeholder;
      userInputEl.focus();
      if (!lastPreloadReady && !preloadController) {
        triggerTopicPreload(topic.seed);
      }
    });
    chipsRow.appendChild(btn);
  });

  const shuffleBtn = document.createElement("button");
  shuffleBtn.type = "button";
  shuffleBtn.className = "chip-shuffle";
  shuffleBtn.textContent = "🔀 別の候補";
  shuffleBtn.addEventListener("click", () => {
    if (history.length === 0 && !activeController) {
      renderAgentGreeting();
    }
  });
  chipsRow.appendChild(shuffleBtn);

  greeting.bodyEl.appendChild(chipsRow);
  chatLogEl.scrollTop = chatLogEl.scrollHeight;

  // 表示した 3 候補のシードを 1 回の背景 Neural Scout で自動先読みし、クリック前に VRAM 常駐させる
  const combinedHint = chosen.map((t) => `${t.label}: ${t.seed}`).join("\n");
  triggerTopicPreload(combinedHint);
}

function cancelTypingPreload() {
  if (typingPreloadTimer) {
    clearTimeout(typingPreloadTimer);
    typingPreloadTimer = null;
  }
  if (typingPreloadController) {
    typingPreloadController.abort();
    typingPreloadController = null;
  }
}

async function triggerTypingPreload(text) {
  if (!enableTypingPreloadEl || !enableTypingPreloadEl.checked || activeController) return;
  const trimmed = String(text || "").trim();
  if (trimmed.length < kTypingPreloadMinChars || trimmed === lastTypingPreloadText) return;
  lastTypingPreloadText = trimmed;
  if (typingPreloadController) typingPreloadController.abort();
  const ctrl = new AbortController();
  typingPreloadController = ctrl;
  try {
    const res = await fetch("/v1/nozo/preload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: ctrl.signal,
      body: JSON.stringify({ topic_hint: trimmed, fast_phase0_only: true })
    });
    if (!res.ok) return;
    const data = await res.json();
    const nPre = Number(data.preloaded_experts || 0);
    if (nPre > 0 && !activeController) {
      const dtSec = Number(data.preload_seconds || 0).toFixed(2);
      preloadStatusPill.style.display = "inline-block";
      preloadStatusPill.classList.add("done");
      preloadStatusPill.textContent = `⚡ 入力中先読み (+${nPre} exp / ${dtSec}s)`;
    }
  } catch (err) {
    // AbortError や一時通信失敗は入力体験を妨げないよう静かに無視
  } finally {
    if (typingPreloadController === ctrl) typingPreloadController = null;
  }
}

userInputEl.addEventListener("input", () => {
  if (typingPreloadTimer) {
    clearTimeout(typingPreloadTimer);
    typingPreloadTimer = null;
  }
  if (!enableTypingPreloadEl || !enableTypingPreloadEl.checked || activeController) return;
  const text = userInputEl.value.trim();
  if (text.length < kTypingPreloadMinChars || text === lastTypingPreloadText) return;
  typingPreloadTimer = setTimeout(() => {
    typingPreloadTimer = null;
    triggerTypingPreload(userInputEl.value);
  }, kTypingPreloadDebounceMs);
});

clearBtn.addEventListener("click", () => {
  cancelTypingPreload();
  lastTypingPreloadText = "";
  if (activeController) activeController.abort();
  history = [];
  userInputEl.placeholder = "メッセージを入力（Enter で送信 / Shift+Enter で改行）";
  renderAgentGreeting();
});

renderAgentGreeting();

stopBtn.addEventListener("click", () => {
  if (activeController) activeController.abort();
});

async function sendMessage() {
  cancelTypingPreload();
  const text = userInputEl.value.trim();
  if (!text || activeController) return;
  lastTypingPreloadText = "";
  userInputEl.value = "";
  appendBubble("user", text);
  history.push({ role: "user", content: text });

  const messages = [];
  const sys = systemPromptEl.value.trim();
  if (sys) messages.push({ role: "system", content: sys });
  for (const m of history) messages.push(m);

  const assistantBubble = appendBubble("assistant", "");
  let accReasoning = "";
  let accText = "";
  const t0 = performance.now();
  activeController = new AbortController();
  sendBtn.disabled = true;
  stopBtn.style.display = "inline-block";

  try {
    const res = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: activeController.signal,
      body: JSON.stringify({
        model: "kimi-3.1-pro-nozo",
        messages,
        stream: true,
        max_tokens: parseInt(maxTokensEl.value || "512", 10),
        temperature: parseFloat(temperatureEl.value || "0.0"),
        repetition_penalty: parseFloat(repPenaltyEl.value || "1.05"),
        extra_body: { enable_thinking: Boolean(enableThinkingEl.checked) }
      })
    });
    if (!res.ok) {
      const errTxt = await res.text();
      throw new Error(`HTTP ${res.status}: ${errTxt}`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buf = "";
    let lastMetrics = null;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const parts = buf.split("\n\n");
      buf = parts.pop() || "";
      for (const part of parts) {
        for (const line of part.split("\n")) {
          if (!line.startsWith("data:")) continue;
          const payload = line.slice(5).trim();
          if (!payload || payload === "[DONE]") continue;
          const ev = JSON.parse(payload);
          const ch = (ev.choices && ev.choices[0]) || {};
          const rDelta = (ch.delta && ch.delta.reasoning_content) || "";
          const cDelta = (ch.delta && ch.delta.content) || "";
          if (rDelta) {
            accReasoning += rDelta;
            assistantBubble.thinkEl.style.display = "block";
            assistantBubble.thinkEl.textContent = "[思考]\n" + accReasoning;
            chatLogEl.scrollTop = chatLogEl.scrollHeight;
          }
          if (cDelta) {
            accText += cDelta;
            assistantBubble.bodyEl.textContent = accText;
            chatLogEl.scrollTop = chatLogEl.scrollHeight;
          }
          if (ev.nozo_metrics) {
            lastMetrics = ev.nozo_metrics;
            statTps.textContent = Number(lastMetrics.tok_per_s || 0).toFixed(2);
            statLru.textContent = Number(lastMetrics.round_lru_sq2_hit_pct || 0).toFixed(1);
            statTau.textContent = Number(lastMetrics.tau || 0).toFixed(2);
            statSec.textContent = Number(lastMetrics.elapsed_seconds || 0).toFixed(2);
          }
        }
      }
    }
    history.push({ role: "assistant", content: accText });
    const dt = ((performance.now() - t0) / 1000).toFixed(2);
    assistantBubble.metaEl.style.display = "block";
    if (lastMetrics) {
      const scoutSuffix = Number(lastMetrics.scout_preloaded_experts || 0) > 0
        ? ` | Scout +${lastMetrics.scout_preloaded_experts} exp (${Number(lastMetrics.scout_hot_coverage_pct || 0).toFixed(1)}%)`
        : "";
      assistantBubble.metaEl.textContent =
        `${lastMetrics.tok_per_s.toFixed(2)} tok/s | LRU SQ2 ${lastMetrics.round_lru_sq2_hit_pct.toFixed(1)}% ` +
        `(cum ${lastMetrics.cum_lru_sq2_hit_pct.toFixed(1)}%) | τ=${lastMetrics.tau.toFixed(2)}${scoutSuffix} | ${dt}s`;
    } else {
      assistantBubble.metaEl.textContent = `完了 (${dt}s)`;
    }
    refreshHealth();
  } catch (err) {
    if (err.name === "AbortError") {
      if (accText) history.push({ role: "assistant", content: accText });
      assistantBubble.metaEl.style.display = "block";
      assistantBubble.metaEl.textContent = "ユーザーにより停止";
    } else {
      assistantBubble.bodyEl.textContent = "エラー: " + err.message;
    }
  } finally {
    activeController = null;
    sendBtn.disabled = false;
    stopBtn.style.display = "none";
  }
}

sendBtn.addEventListener("click", sendMessage);
userInputEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    sendMessage();
  }
});
</script>
</body>
</html>
"""


class KimiNozoHttpServer(ThreadingHTTPServer):
    """スレッド並列接続受付 + 推論ロック直列化対応の軽量 HTTP サーバ。"""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], engine: Any) -> None:
        self.engine = engine
        super().__init__(server_address, KimiNozoRequestHandler)


class KimiNozoRequestHandler(BaseHTTPRequestHandler):
    """OpenAI 互換エンドポイント (`/v1/chat/completions`, `/v1/models`, `/health`, `/avatar`, `/`) ハンドラ。"""

    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        ts = time.strftime("%H:%M:%S")
        print(f"[NOZO-HTTP {ts}] {self.address_string()} {fmt % args}", flush=True)

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, status: int, message: str, err_type: str = "invalid_request_error") -> None:
        self._send_json(status, {"error": {"message": message, "type": err_type, "code": status}})

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        engine = self.server.engine  # type: ignore[attr-defined]
        if path in ("/", "/index.html"):
            body = kWebUiHtml.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self._send_cors_headers()
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/avatar":
            av_bytes = getattr(engine, "avatar_bytes", None)
            av_mime = getattr(engine, "avatar_mime", None)
            if not av_bytes or not av_mime:
                self._send_error_json(HTTPStatus.NOT_FOUND, "No avatar configured", err_type="not_found_error")
                return
            self.send_response(HTTPStatus.OK)
            self._send_cors_headers()
            self.send_header("Content-Type", str(av_mime))
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(av_bytes)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(av_bytes)
            return
        if path == "/health":
            self._send_json(HTTPStatus.OK, engine.get_health_dict())
            return
        if path == "/v1/models":
            model_id = str(getattr(engine, "model_id", kDefaultModelId))
            created_ts = int(getattr(engine, "started_at", time.time()))
            self._send_json(
                HTTPStatus.OK,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": model_id,
                            "object": "model",
                            "created": created_ts,
                            "owned_by": "kimi-nozo-local",
                            "max_model_len": int(getattr(engine, "max_ctx_len", kDefaultMaxCtxLen)),
                        }
                    ],
                },
            )
            return
        self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {path}", err_type="not_found_error")

    def _read_json_object_body(self) -> dict[str, Any] | None:
        content_len = int(self.headers.get("Content-Length", "0") or "0")
        if content_len <= 0 or content_len > kMaxRequestBodyBytes:
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                f"Invalid Content-Length: {content_len} (allowed 1..{kMaxRequestBodyBytes})",
            )
            return None
        raw_body = self.rfile.read(content_len)
        try:
            req = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, f"Invalid JSON body: {exc}")
            return None
        if not isinstance(req, dict):
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Request body must be a JSON object")
            return None
        return req

    def _handle_nozo_preload(self) -> None:
        req = self._read_json_object_body()
        if req is None:
            return
        engine = self.server.engine  # type: ignore[attr-defined]
        preload_fn = getattr(engine, "preload_for_topic", None)
        if preload_fn is None:
            self._send_error_json(
                HTTPStatus.NOT_IMPLEMENTED,
                "Engine does not implement preload_for_topic",
                err_type="not_implemented_error",
            )
            return
        topic_hint = req.get("topic_hint")
        messages = req.get("messages")
        raw_max_exp = req.get("max_experts_per_layer")
        raw_passes = req.get("passes")
        fast_phase0_only = bool(req.get("fast_phase0_only", False))
        try:
            call_kwargs: dict[str, Any] = {
                "topic_hint": str(topic_hint) if topic_hint is not None else None,
                "messages": messages if isinstance(messages, list) else None,
                "max_experts_per_layer": int(raw_max_exp) if raw_max_exp is not None else None,
                "passes": int(raw_passes) if raw_passes is not None else None,
            }
            try:
                p_params = inspect.signature(preload_fn).parameters
                if "fast_phase0_only" in p_params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in p_params.values()
                ):
                    call_kwargs["fast_phase0_only"] = fast_phase0_only
            except (TypeError, ValueError):
                pass
            result = preload_fn(**call_kwargs)
            self._send_json(HTTPStatus.OK, result)
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc), err_type="server_error")

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/v1/nozo/preload":
            self._handle_nozo_preload()
            return
        if path != "/v1/chat/completions":
            self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {path}", err_type="not_found_error")
            return

        req = self._read_json_object_body()
        if req is None:
            return

        messages = req.get("messages")
        if not isinstance(messages, list) or len(messages) == 0:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Field 'messages' must be a non-empty list")
            return

        engine = self.server.engine  # type: ignore[attr-defined]
        model_id = str(req.get("model") or getattr(engine, "model_id", kDefaultModelId))
        stream = bool(req.get("stream", False))
        raw_max_toks = req.get("max_tokens", req.get("max_completion_tokens"))
        max_tokens = int(raw_max_toks) if raw_max_toks is not None else None
        temperature = float(req.get("temperature", 0.0) or 0.0)
        stop_list = _normalize_stop_param(req.get("stop"))
        seed = int(req["seed"]) if req.get("seed") is not None else None

        extra_body = req.get("extra_body") if isinstance(req.get("extra_body"), dict) else {}
        enable_thinking = bool(req.get("enable_thinking", extra_body.get("enable_thinking", False)))
        raw_rep_pen = req.get("repetition_penalty", extra_body.get("repetition_penalty"))
        repetition_penalty = float(raw_rep_pen) if raw_rep_pen is not None else None

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created_ts = int(time.time())

        if not stream:
            try:
                text_parts: list[str] = []
                reasoning_parts: list[str] = []
                last_ev: dict[str, Any] = {}
                for ev in engine.generate_stream(
                    messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    stop=stop_list,
                    enable_thinking=enable_thinking,
                    repetition_penalty=repetition_penalty,
                    seed=seed,
                ):
                    if ev.get("reasoning_delta"):
                        reasoning_parts.append(str(ev["reasoning_delta"]))
                    if ev.get("delta"):
                        text_parts.append(str(ev["delta"]))
                    last_ev = ev
                prompt_toks = int(last_ev.get("prompt_tokens", 0))
                comp_toks = int(last_ev.get("completion_tokens", 0))
                msg_obj: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts)}
                if enable_thinking or reasoning_parts:
                    msg_obj["reasoning_content"] = "".join(reasoning_parts)
                payload: dict[str, Any] = {
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": created_ts,
                    "model": model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": msg_obj,
                            "finish_reason": last_ev.get("finish_reason") or "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": comp_toks,
                        "total_tokens": prompt_toks + comp_toks,
                    },
                    "nozo_metrics": last_ev.get("metrics", {}),
                }
                self._send_json(HTTPStatus.OK, payload)
            except ValueError as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            except Exception as exc:
                self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc), err_type="server_error")
            return

        # ---- SSE ストリーミング応答 (`stream=true`) ----
        cancel_event = threading.Event()
        gen = engine.generate_stream(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stop=stop_list,
            enable_thinking=enable_thinking,
            repetition_penalty=repetition_penalty,
            seed=seed,
            cancel_event=cancel_event,
        )
        headers_sent = False

        def _write_sse_line(data_str: str) -> None:
            self.wfile.write(f"data: {data_str}\n\n".encode("utf-8"))
            self.wfile.flush()

        def _ensure_sse_headers() -> None:
            nonlocal headers_sent
            if headers_sent:
                return
            self.send_response(HTTPStatus.OK)
            self._send_cors_headers()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()
            headers_sent = True
            init_chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created_ts,
                "model": model_id,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
            }
            _write_sse_line(json.dumps(init_chunk, ensure_ascii=False))

        try:
            for ev in gen:
                _ensure_sse_headers()
                reasoning_text = str(ev.get("reasoning_delta") or "")
                delta_text = str(ev.get("delta") or "")
                finish_reason = ev.get("finish_reason")
                metrics = ev.get("metrics", {})

                if reasoning_text:
                    r_chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {"reasoning_content": reasoning_text}, "finish_reason": None}],
                        "nozo_metrics": metrics,
                    }
                    _write_sse_line(json.dumps(r_chunk, ensure_ascii=False))

                if delta_text:
                    chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {"content": delta_text}, "finish_reason": None}],
                        "nozo_metrics": metrics,
                    }
                    _write_sse_line(json.dumps(chunk, ensure_ascii=False))

                if finish_reason is not None:
                    prompt_toks = int(ev.get("prompt_tokens", 0))
                    comp_toks = int(ev.get("completion_tokens", 0))
                    end_chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        "usage": {
                            "prompt_tokens": prompt_toks,
                            "completion_tokens": comp_toks,
                            "total_tokens": prompt_toks + comp_toks,
                        },
                        "nozo_metrics": metrics,
                    }
                    _write_sse_line(json.dumps(end_chunk, ensure_ascii=False))
                    break

            _ensure_sse_headers()
            _write_sse_line("[DONE]")
        except (BrokenPipeError, ConnectionResetError, OSError):
            cancel_event.set()
        except ValueError as exc:
            if not headers_sent:
                self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            else:
                _write_sse_line(json.dumps({"error": {"message": str(exc)}}, ensure_ascii=False))
                _write_sse_line("[DONE]")
        except Exception as exc:
            if not headers_sent:
                self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc), err_type="server_error")
            else:
                try:
                    _write_sse_line(json.dumps({"error": {"message": str(exc)}}, ensure_ascii=False))
                    _write_sse_line("[DONE]")
                except (BrokenPipeError, ConnectionResetError, OSError):
                    cancel_event.set()


def create_http_server(engine: Any, host: str = kDefaultServerHost, port: int = kDefaultServerPort) -> KimiNozoHttpServer:
    """注入済みエンジン (本番 `KimiNozoEngine` または Gate-1 モック) を接続した HTTP サーバを生成する。"""
    return KimiNozoHttpServer((host, int(port)), engine)


def build_arg_parser() -> argparse.ArgumentParser:
    """Orchestra 10-GPU スイートスポットを 1 コマンド既定値とする CLI パーサを構築する。"""
    ap = argparse.ArgumentParser(
        description="Kimi 3.1 Pro Nozo Patch — OpenAI-Compatible Local Server & Web Chat UI"
    )
    ap.add_argument("--host", default=kDefaultServerHost, help="Bind host (default: 0.0.0.0)")
    ap.add_argument("--port", type=int, default=kDefaultServerPort, help="Bind port (default: 18450)")
    ap.add_argument("--model-id", default=kDefaultModelId, help="Public OpenAI model id")
    ap.add_argument(
        "--avatar-path",
        type=Path,
        default=None,
        help="Optional local image file served at GET /avatar for the WebUI badge (default: none / badge only)",
    )
    ap.add_argument("--store-root", type=Path, default=kDefaultStoreRoot)
    ap.add_argument("--tok-model", type=Path, default=kDefaultTokModel)
    ap.add_argument("--fast-lib", type=Path, default=kDefaultFastEngineLibPath)
    ap.add_argument("--moe-lib", type=Path, default=kDefaultMoeLibPath)
    ap.add_argument("--dspark-dir", type=Path, default=kDefaultDsparkDir)
    ap.add_argument("--m-active", type=int, default=256)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--max-ctx-len", type=int, default=kDefaultMaxCtxLen)
    ap.add_argument("--default-max-tokens", type=int, default=kDefaultMaxTokens)

    # 10-GPU 常駐 Spine + MoE LRU + DSpark スイートスポット既定値 (Wave V4 `--spine-tp8` はオプトイン)
    ap.add_argument("--spine-gpu-idx", type=int, default=0)
    ap.add_argument("--spine-gpu-indices", type=str, default=kDefaultSpineGpuIndices)
    ap.add_argument(
        "--spine-tp8",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in Wave V4: run all 93 Spine layers in 1/N Full-Mesh TP via libkimi_v7_v100_spine_tp8.so",
    )
    ap.add_argument(
        "--spine-tp8-lib",
        type=Path,
        default=kDefaultSpineTp8LibPath,
        help="Path to libkimi_v7_v100_spine_tp8.so (used when --spine-tp8 is enabled)",
    )
    ap.add_argument(
        "--tp8-spine-quant-profile",
        choices=kValidCliSpineQuantProfiles,
        default="none",
        help="Opt-in Wave V7-A (#2): TP8 Spine quantization profile (none|option_a|balanced|maxspeed, default: none)",
    )
    ap.add_argument(
        "--tp8-c-loop",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in Wave V7-B (#1): run all 93 TP8 layers in 1 C++ call via libkimi_v7_tp8_loop.so",
    )
    ap.add_argument(
        "--tp8-c-loop-lib",
        type=Path,
        default=kDefaultTp8LoopLibPath,
        help="Path to libkimi_v7_tp8_loop.so (used when --tp8-c-loop or --single-gpu-c-loop is enabled)",
    )
    ap.add_argument(
        "--single-gpu-c-loop",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in Wave V7.3 Track 1: run all 93 single-GPU resident Spine layers (GB10 etc.) in 1 C++ call",
    )
    ap.add_argument(
        "--spine-quant-profile",
        choices=kValidCliSpineQuantProfiles,
        default="none",
        help="Opt-in single-GPU (GB10) Spine quantization profile (none|option_a|balanced|maxspeed, default: none)",
    )
    ap.add_argument(
        "--gb10-l2-pin-mib",
        type=int,
        default=0,
        help="Opt-in GB10 persisting L2 cache pin size in MiB (0 = disabled)",
    )
    ap.add_argument("--resident-spine", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--spine-min-free-mib", type=int, default=kDefaultMinFreeMib)
    ap.add_argument("--moe-gpu-idx", type=int, default=0)
    ap.add_argument("--moe-gpu-indices", type=str, default=kDefaultMoeGpuIndices)
    ap.add_argument("--moe-gpu-weights", type=str, default=kDefaultMoeGpuWeights)
    ap.add_argument("--moe-min-free-mib", type=int, default=kDefaultMinFreeMib)
    ap.add_argument("--moe-lru-sq2-slots", type=int, default=-1)
    ap.add_argument("--moe-lru-fine-neurons", type=int, default=0)
    ap.add_argument("--moe-batch-staging-slots", type=int, default=0)
    ap.add_argument(
        "--moe-dram-sq2-slots",
        type=int,
        default=0,
        help="Opt-in Wave V7-C: Host DRAM SQ2 cache capacity in experts (0 = disabled)",
    )
    ap.add_argument(
        "--moe-full-sq4-reference",
        action="store_true",
        default=False,
        help="Opt-in: HBM2/GDDR6X-resident Full 4-bit Nested H64-SQ4 (all 3,072 neurons) reference mode",
    )
    ap.add_argument(
        "--moe-dram-full-sq4-slots",
        type=int,
        default=0,
        help="Opt-in: Host DRAM Full-SQ4 cache capacity in experts (16.734 MiB/exp, 0 = disabled)",
    )
    ap.add_argument(
        "--moe-rdma-host",
        type=str,
        default="",
        help="Opt-in GB10+RDMA: Orchestra RDMA server host (empty = local NVMe)",
    )
    ap.add_argument("--moe-rdma-port", type=int, default=kDefaultMoeRdmaPort)
    ap.add_argument("--moe-rdma-dev", type=str, default=kDefaultMoeRdmaDev)
    ap.add_argument("--moe-rdma-gid", type=int, default=kDefaultMoeRdmaGidIndex)
    ap.add_argument("--moe-rdma-staging-mib", type=int, default=kDefaultMoeRdmaStagingMib)
    ap.add_argument("--moe-rdma-tcp-only", action="store_true", default=False)
    ap.add_argument("--dspark-gpu-idx", type=int, default=kDefaultDsparkGpuIdx)
    ap.add_argument("--resident-int8", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--overlap-shared-moe", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--spec-prefetch", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--preattn-prefetch", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--moe-evict-pagecache", action=argparse.BooleanOptionalAction, default=False)

    # Kimi-Nozo Anchor-Only Score-Gated Cold 救済 + Crossword + Adaptive Tree スイートスポット
    ap.add_argument("--nozo-active-experts", type=int, default=kDefaultNozoActiveExperts)
    ap.add_argument("--nozo-cache-bias", type=float, default=kDefaultNozoCacheBias)
    ap.add_argument("--nozo-max-cold-experts", type=int, default=kDefaultNozoMaxColdExperts)
    ap.add_argument("--nozo-cold-anchor-only", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--nozo-cold-score-margin", type=float, default=kDefaultNozoColdScoreMargin)
    ap.add_argument("--nozo-layer-m-schedule", type=str, default=kDefaultNozoLayerMSchedule)
    ap.add_argument("--crossword-margin", type=float, default=kDefaultCrosswordMargin)
    ap.add_argument("--crossword-min-prob-ratio", type=float, default=kDefaultCrosswordMinProbRatio)
    ap.add_argument(
        "--crossword-code-margin",
        type=float,
        default=-1.0,
        help="Opt-in Wave V7.5: separate Crossword logit margin inside ``` code fences (-1.0 = inherit --crossword-margin, 0.0 = strict code)",
    )
    ap.add_argument("--crossword-no-protect-digits", action="store_true")
    ap.add_argument(
        "--crossword-protect-first-n-gen",
        type=int,
        default=0,
        help="Opt-in Wave V7.5: keep first N generated tokens 100%% Strict Top-1 under Crossword (prevents token-0 monologue drift)",
    )
    ap.add_argument("--adaptive-tree", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--tree-budget",
        type=int,
        default=kDefaultTreeBudget,
        help=f"Adaptive Tree / Prompt Lookup verify node budget in [{kMinTreeBudget}, {kMaxTreeBudget}] (default: {kDefaultTreeBudget})",
    )
    ap.add_argument(
        "--prompt-lookup",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in Wave V7.3: zero-cost CPU Prompt Lookup hybrid drafter (T<=16 linear chain before DSpark fallback)",
    )
    ap.add_argument(
        "--prompt-lookup-min-draft",
        type=int,
        default=kDefaultPromptLookupMinDraftTokens,
        help=f"Min matched continuation tokens to trigger Prompt Lookup over DSpark (default: {kDefaultPromptLookupMinDraftTokens})",
    )
    ap.add_argument(
        "--sam-drafter",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in Wave V7.4: Online Suffix Automaton (SAM) + DSpark hybrid leaf-extension drafter",
    )
    ap.add_argument(
        "--automaton-drafter",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in Wave V7.5: C++ Product Automaton Drafter (Static/Hippocampus Kimi-WFSA + Dynamic SAM + DSpark guided fusion, 0 GPU VRAM)",
    )
    ap.add_argument(
        "--automaton-pure",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in Wave V7.5: pure CPU Product Automaton mode without DSpark GPU calls (requires --automaton-drafter)",
    )
    ap.add_argument(
        "--automaton-lib",
        type=str,
        default="",
        help="Optional explicit path to libkimi_v7_automaton_drafter.so/.dylib",
    )
    ap.add_argument(
        "--automaton-wfsa-path",
        type=str,
        default="",
        help="Opt-in Wave V7.5: path to precompiled Kimi-distilled Static WFSA binary (.kwfsa)",
    )
    ap.add_argument(
        "--automaton-hippocampus",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in Wave V7.5: online Hippocampus continual learning (O(1) insert verified Kimi outputs into WFSA)",
    )
    ap.add_argument(
        "--automaton-logit-guard",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in Wave V7.5: apply C++ Product Guard Automaton (UTF-8 x Anti-Echo x Cycle-Breaker x Syntax-PDA x Policy-DFA) to Kimi verify logits",
    )
    ap.add_argument(
        "--automaton-policy-pattern",
        type=str,
        action="append",
        default=[],
        help="Opt-in Wave V7.5: forbidden UTF-8/byte phrase for Aho-Corasick Policy DFA (repeatable)",
    )
    ap.add_argument(
        "--spec-branch-pool-cap",
        type=int,
        default=0,
        help="Opt-in Wave V7.4: cap unique routed MoE experts across speculative tree branches (0=off, 8=anchor pool, 12=anchor+4)",
    )
    ap.add_argument(
        "--dspark-sparse-markov-topk",
        type=int,
        default=0,
        help="Opt-in Wave V7.6: CPU INT8 sparse Top-K markov_w2 projection in draft_adaptive_tree (0=legacy full 163840 GPU, 256=recommended fast)",
    )
    ap.add_argument(
        "--state-adaptive-routing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in Wave V7.6: switch MoE routing per round by Automaton state (CODE_SYNTAX -> pool_cap=0 & full k; PROSE/CODE_PROSE -> prose pool/k)",
    )
    ap.add_argument(
        "--prose-spec-branch-pool-cap",
        type=int,
        default=0,
        help="Opt-in Wave V7.6: depth-weighted speculative branch pool cap used during PROSE/CODE_PROSE rounds when --state-adaptive-routing is on",
    )
    ap.add_argument(
        "--prose-active-experts",
        type=int,
        default=0,
        help="Opt-in Wave V7.6: active MoE experts k used during PROSE/CODE_PROSE rounds when --state-adaptive-routing is on (0=same as --nozo-active-experts)",
    )
    ap.add_argument(
        "--gpu-automaton-lib",
        type=str,
        default="",
        help="Opt-in: path to libkimi_v7_gpu_automaton.so for zero-D2H GPU Product Automaton verification",
    )
    ap.add_argument(
        "--prose-sq2-active-neurons",
        type=int,
        default=0,
        help="Opt-in: subtractive sparse SQ2 active neurons during PROSE/CODE_PROSE rounds (0=Dense 3072, e.g. 512/768/1024)",
    )
    ap.add_argument(
        "--prose-layer-sq2-schedule",
        type=str,
        default="",
        help="Opt-in Item 2: layer-wise sparse SQ2 schedule for PROSE (e.g. '1-8:0,9-75:768,76-92:0')",
    )
    ap.add_argument(
        "--corr-automaton",
        action="store_true",
        default=False,
        help="Opt-in: Zero-Param Single-Probe Tail Tier-0 Drop Modulation Correction Automaton (v2) + Full-SQ4",
    )
    ap.add_argument(
        "--corr-automaton-start-layer",
        type=int,
        default=70,
        help="Start MoE layer for tail probe (default 70 -> L70..92 = final 25%% of 92 MoE layers)",
    )
    ap.add_argument(
        "--corr-automaton-mode",
        type=str,
        default="pm6_single",
        choices=["pm6_single", "pm6_conj", "am"],
        help="Modulation probe mode: pm6_single (FWHT-64 Givens +theta), pm6_conj (+/-theta), am (Tier-0 drop)",
    )
    ap.add_argument(
        "--corr-automaton-theta",
        type=float,
        default=0.60,
        help="Phase modulation angle in radians for pm6_single/pm6_conj (default 0.60 rad)",
    )
    ap.add_argument(
        "--corr-automaton-sub-ff",
        type=int,
        default=0,
        help="Opt-in V9 Reduced-Matrix probe: compute only top N importance-ranked neurons in probe (0=full, e.g. 512/1024/1536)",
    )
    ap.add_argument(
        "--corr-automaton-fine-ff",
        type=int,
        default=0,
        help="Opt-in V9 Fast Tiered STATE-2: 0 or 3072=Strict Full-SQ4; 1..3071 (e.g. 512/1024)=Hybrid Resident-V8MB + Top-N Fine SQ4",
    )
    ap.add_argument(
        "--corr-automaton-delta-layers",
        type=str,
        default="0-91",
        help="Opt-in V9 Partial-Layer STATE-2: 0-based MoE layer range 'start-end' (default '0-91' -> L1..L92, e.g. '0-59', '0-45')",
    )
    ap.add_argument(
        "--corr-automaton-state2-k",
        type=int,
        default=16,
        help="STATE-2 routing top-k (default 16; 0=match Pass-1 active_k, or explicit 8/16)",
    )
    ap.add_argument(
        "--corr-automaton-state2-max-cold",
        type=int,
        default=-1,
        help="STATE-2 max cold experts per layer (-1=unlimited strict, 0=cached Full-SQ4 only for 0 QLC NVMe stalls, 1=allow 1 cold/layer)",
    )
    ap.add_argument(
        "--corr-automaton-hysteresis",
        type=int,
        default=0,
        help="Opt-in V9 anti-oscillation: sticky STATE-2 tokens after a flip (0=off, 1=recommended for math/proofs)",
    )
    ap.add_argument(
        "--corr-automaton-state2-gpus",
        type=str,
        default="",
        help="Opt-in Heterogeneous STATE-2 Coprocessor GPU indices (e.g. '4,7' for 2x RTX 3090 PCIe Gen4 GDDR6X Full-SQ4 cache; 0 V100 evictions)",
    )
    ap.add_argument(
        "--corr-automaton-state2-cache-slots",
        type=int,
        default=105,
        help="Per-GPU Full-SQ4 GDDR6X LRU cache slots on STATE-2 coprocessor GPUs (default 105 slots/GPU = ~1.72 GiB/GPU)",
    )
    ap.add_argument(
        "--fact-reverify-m",
        type=int,
        default=0,
        help="Opt-in Tier 3: 4-bit Fine residual M for selective T=1 re-verification on FACT_LOCK digit tokens (0=off, e.g. 128/256)",
    )
    ap.add_argument(
        "--fact-reverify-layer-m-schedule",
        type=str,
        default="",
        help="Opt-in Item 2+Tier 3: layer-wise 4-bit Fine M schedule during Tier 3 (e.g. '1-16:256,17-75:64,76-92:256')",
    )
    ap.add_argument(
        "--fact-reverify-k",
        type=int,
        default=16,
        help="Opt-in Tier 3: active MoE experts k used during selective T=1 FACT_LOCK re-verification (default 16)",
    )
    ap.add_argument(
        "--fact-reverify-max-steps",
        type=int,
        default=16,
        help="Opt-in Tier 3: maximum selective T=1 FACT_LOCK re-verification steps per response (default 16)",
    )
    ap.add_argument(
        "--fact-reverify-margin-thresh",
        type=float,
        default=0.0,
        help="Opt-in Item 1: GPU Automaton Top-1/Top-2 logit margin threshold below which Tier 3 triggers on content tokens (0=digit-only)",
    )
    ap.add_argument(
        "--neuron-anomaly-guard",
        action="store_true",
        default=False,
        help="Opt-in Item 9: monitor GPU MoE neuron activation spikes/collapse and force Strict/Tier-3 stabilization",
    )
    ap.add_argument(
        "--neuron-anomaly-spike-thresh",
        type=float,
        default=0.08,
        help="Opt-in Item 9: single-neuron top1 energy dominance ratio threshold for anomaly guard (default 0.08)",
    )
    ap.add_argument(
        "--rdma-fine-coalesce-gap",
        type=int,
        default=24,
        help="RDMA Fine span coalescing max neuron gap (<=0 disables coalescing for Gate-1 comparison; default 24)",
    )
    ap.add_argument(
        "--v8mb-overlay-dir",
        type=str,
        default="",
        help="Opt-in V8 (Items 7 & 8): directory containing layer_XX_v8mb.bin Candidate-D calibrated mixed-bit hot experts",
    )
    ap.add_argument(
        "--no-gpu-stream-chain",
        action="store_true",
        help="LOO ablation toggle: disable V8 Item 6 zero-sync finalize->lm_head GPU stream chain",
    )
    ap.add_argument(
        "--l55-early-prune-npz",
        type=str,
        default="",
        help="Opt-in V8 (Item 4): path to l55_early_prune_probe.npz for mid-layer L55 early tree pruning",
    )
    ap.add_argument(
        "--l55-early-prune-thresh",
        type=float,
        default=0.0,
        help="Opt-in V8 (Item 4): override acceptance prob threshold for L55 pruning (<=0 uses calibrated 0.5%% FPR tau)",
    )
    ap.add_argument(
        "--rdma-fine-coalesce-span",
        type=int,
        default=512,
        help="RDMA Fine span coalescing max span width in neurons (default 512)",
    )
    ap.add_argument(
        "--code-active-experts",
        type=int,
        default=0,
        help="Opt-in Wave V7.6: active MoE experts k used during CODE_SYNTAX rounds when --state-adaptive-routing is on (0=same as --nozo-active-experts)",
    )
    ap.add_argument(
        "--code-cache-bias",
        type=float,
        default=-1.0,
        help="Opt-in Wave V7.6: hot-cache routing bias used during CODE_SYNTAX rounds (-1.0=inherit --nozo-cache-bias)",
    )
    ap.add_argument(
        "--code-max-cold-experts",
        type=int,
        default=-2,
        help="Opt-in Wave V7.6: max cold experts/layer during CODE_SYNTAX rounds (-2=inherit --nozo-max-cold-experts, -1=unlimited, >=0=cap)",
    )
    ap.add_argument(
        "--utf8-dfa-guard",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in Wave V7.4: 8-state RFC-3629 UTF-8 byte DFA logit guard (0%% U+FFFD mojibake guarantee)",
    )
    ap.add_argument(
        "--external-ar-url",
        type=str,
        default="",
        help="Opt-in Wave V7.4: local co-resident llama-server URL (e.g. http://127.0.0.1:18451 for Qwen4-35B-A3B+DFlash2) for dual-branch cross-vocab drafting",
    )
    ap.add_argument(
        "--external-ar-max-branch-tokens",
        type=int,
        default=11,
        help="Max Kimi tokens allocated to external AR branch inside T<=16 dual-branch tree (default: 11)",
    )
    ap.add_argument("--p-min", type=float, default=0.0)
    ap.add_argument("--repetition-penalty", type=float, default=kDefaultRepetitionPenalty)
    ap.add_argument(
        "--topic-decay-shift",
        type=int,
        default=kDefaultTopicDecayShiftBits,
        help="W-TinyLFU right-shift bits on new conversation reset_cache (-1 to disable)",
    )
    # Wave V6 Move #1 + #2: 起動ホットエキスパート並列プレウォーム + マルチターン厳密接頭辞 KV/KDA キャッシュ
    ap.add_argument(
        "--hot-experts-snapshot",
        type=str,
        default="",
        help="Opt-in JSON path to persist & reload hot VRAM SQ2 expert IDs across restarts (default: disabled)",
    )
    ap.add_argument(
        "--prewarm-max-experts-per-layer",
        type=int,
        default=kDefaultPrewarmMaxExpertsPerLayer,
        help="Max hot experts per MoE layer to prewarm at startup (auto-capped to 90%% of sq2_total_cap/92)",
    )
    ap.add_argument(
        "--prewarm-prompts",
        action="store_true",
        default=False,
        help="Opt-in: if snapshot does not exist yet, run 2 tiny JP+EN/Python seed prefills and save snapshot",
    )
    ap.add_argument(
        "--prefix-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Exact multi-turn prefix KV/KDA/DSpark cache reuse (default: enabled; --no-prefix-cache to disable)",
    )
    ap.add_argument(
        "--prefill-cold-cap",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Apply nozo_max_cold_experts during interactive user prefill (eliminates 10-60s SSD TTFT stalls once prewarmed)",
    )
    ap.add_argument(
        "--prefill-max-cold-experts",
        type=int,
        default=kDefaultPrefillMaxColdExperts,
        help=f"Opt-in Wave V7.3 Part D: cap synchronous cold experts per layer during prefill ({kDefaultPrefillMaxColdExperts} = unlimited)",
    )
    # Track 2: Neural Scout Preload (オプトイン — 無バイアス実ニューラルルータによる知識エキスパート先読み)
    ap.add_argument(
        "--neural-scout",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in: run fast 0-SSD Neural Scout prefill pass to predict & burst-preload needed knowledge experts",
    )
    ap.add_argument(
        "--scout-single-pass-prefill",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in Wave V7.3 Part D: fuse Phase-0 preload + single real prefill pass (eliminates dry 93L Scout pass)",
    )
    ap.add_argument(
        "--scout-max-experts-per-layer",
        type=int,
        default=kDefaultScoutMaxExpertsPerLayer,
        help=f"Max cold knowledge experts preloaded per MoE layer by Neural Scout (default: {kDefaultScoutMaxExpertsPerLayer})",
    )
    ap.add_argument(
        "--scout-min-margin",
        type=float,
        default=kDefaultScoutMinScoreMargin,
        help=f"Min unbiased score margin above hot Top-K (in sel_std units) for Neural Scout (default: {kDefaultScoutMinScoreMargin})",
    )
    ap.add_argument(
        "--scout-min-mass",
        type=float,
        default=kDefaultScoutMinNeuralMass,
        help=f"Min accumulated unbiased router mass across prompt tokens for Neural Scout (default: {kDefaultScoutMinNeuralMass})",
    )
    ap.add_argument(
        "--scout-passes",
        type=int,
        default=kDefaultScoutPasses,
        help=f"Number of Neural Scout prediction passes before final prefill (default: {kDefaultScoutPasses})",
    )
    ap.add_argument(
        "--scout-max-total-experts",
        type=int,
        default=kDefaultScoutMaxTotalExperts,
        help=f"Global cap on total preloaded experts per request across 92 layers (default: {kDefaultScoutMaxTotalExperts}; <=0 unlimited)",
    )
    ap.add_argument(
        "--scout-skip-hot-pct",
        type=float,
        default=kDefaultScoutSkipHotCoveragePct,
        help=f"Short-circuit preload & reuse Phase 1 prefill when hot coverage >= pct (default: {kDefaultScoutSkipHotCoveragePct})",
    )
    ap.add_argument(
        "--scout-decode-drift",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in Phase 4: track recurring high-margin cold experts during 0-cold decode and preload at turn end",
    )
    ap.add_argument(
        "--scout-stats-path",
        type=str,
        default="",
        help="Opt-in Wave V7-C: JSON path for persistent Hybrid Statistical+Neural Scout prior (empty = disabled)",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    with KimiNozoEngine(args) as engine:
        server = create_http_server(engine, host=args.host, port=args.port)

        def _handle_sig(_signum: int, _frame: Any) -> None:
            threading.Thread(target=server.shutdown, daemon=True).start()

        signal.signal(signal.SIGINT, _handle_sig)
        signal.signal(signal.SIGTERM, _handle_sig)
        print(
            f"[NOZO-SERVER] Listening on http://{args.host}:{args.port} "
            f"(WebUI: /, Health: /health, OpenAI API: /v1/chat/completions)",
            flush=True,
        )
        try:
            server.serve_forever()
        finally:
            server.server_close()
            print("[NOZO-SERVER] Clean shutdown complete.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
